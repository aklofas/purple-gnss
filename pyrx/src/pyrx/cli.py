"""Command-line entry points."""

import argparse
import json
import os
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime
from math import degrees, inf, nan
from pathlib import Path

import numpy as np
import pymap3d as pm

from pyrx.acquisition import DEFAULT_WINDOW, DETECT_THRESHOLD, acquire_l1ca, acquire_signal
from pyrx.channels import TRIAL, track_prns
from pyrx.gpstime import WEEK_S, gps_datetime
from pyrx.models import Station, geodetic
from pyrx.navdecode import decode_lnav, ephemerides_by_prn, ephemerides_with_tow, ionosphere_of
from pyrx.observables import joint_observables, l1_observables, prepare
from pyrx.plots import plot_acquisition, plot_cn0, plot_tracking, write_track_log
from pyrx.pvt import ELEVATION_MASK, WEIGHTS, solve
from pyrx.rinex import (
    observation_lines,
    read_rinex_header,
    read_rinex_nav,
    read_rinex_obs,
    read_rinex_observations,
    signal_strength_unit,
    write_rinex_nav,
    write_rinex_obs,
    write_rinex_observations,
)
from pyrx.rtk import RtkOptions, solve_rtk
from pyrx.samples import SampleFile, read_samples
from pyrx.signals import FREQUENCY
from pyrx.signalspec import SIGNALS
from pyrx.tracking import TrackResult

NO_DETECTION = (
    f"no PRN detected in any {DEFAULT_WINDOW * 1e3:.0f} ms acquisition window: "
    "check --fs, --f-if and --iq"
)


def parse_prns(s: str, last: int = 32) -> list[int]:
    """'1-3,7' -> [1, 2, 3, 7]; repeats are dropped, PRNs outside 1-`last` are an argument
    error."""
    prns: list[int] = []
    try:
        for part in s.split(","):
            lo, hi = part.split("-") if "-" in part else (part, part)
            if not 1 <= int(lo) <= int(hi) <= last:
                raise ValueError
            prns.extend(p for p in range(int(lo), int(hi) + 1) if p not in prns)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"{s!r}: PRNs 1-{last} as e.g. 1-{last} or 1,5,7"
        ) from None
    return prns


def _add_sample_arguments(p: argparse.ArgumentParser, signal: bool = False) -> None:
    """The recording and the PRNs: what every signal-chain command takes first. With
    `signal` the command also takes the signal, and `_signal_prns` settles the PRNs."""
    p.add_argument("file")
    p.add_argument("--fs", type=float, required=True, help="sample rate (Hz)")
    p.add_argument("--f-if", type=float, default=0.0, help="intermediate frequency (Hz)")
    p.add_argument("--iq", action="store_true", help="file holds interleaved I/Q bytes")
    if signal:
        p.add_argument(
            "--signal",
            choices=list(SIGNALS),
            default="L1CA",
            help="signal to search: GPS L1 C/A, or the pilot of GPS L5, Galileo E5a or "
            "Galileo E1 (default L1CA)",
        )
        p.add_argument(
            "--prn", default=None, help="PRNs, e.g. 1-32 or 1,5,7 (default: all of the signal's)"
        )
    else:
        p.add_argument("--prn", type=parse_prns, default="1-32", help="PRNs, e.g. 1-32 or 1,5,7")
    p.add_argument("--t-start", type=float, default=0.0, help="start offset in the file (s)")


def _signal_prns(p: argparse.ArgumentParser, args) -> None:
    """Turn `args.prn` into the list of PRNs of `args.signal`; a PRN outside the signal's
    set is a usage error."""
    prns = SIGNALS[args.signal].prns
    if args.prn is None:
        args.prn = list(prns)
        return
    try:
        args.prn = parse_prns(args.prn, prns[-1])
    except argparse.ArgumentTypeError as e:
        p.error(f"argument --prn: {e}")


def _acquire_and_track(args) -> tuple[list[TrackResult], float] | None:
    """Track every segment of the requested PRNs, re-acquiring where they are not tracked.

    Returns the segments (PRNs in the requested order, each PRN's segments in time
    order) and the instant the work started, or None after a message on stderr when
    no PRN was tracked anywhere in the run: no acquisition window fits the requested
    span, nothing was detected, or every detection failed its trial (the data-bit edges
    for L1 C/A, the secondary code for a pilot).
    """
    duration = args.duration if args.duration > 0 else None
    t0 = time.perf_counter()
    rejected: list[tuple[int, float]] = []
    signal = getattr(args, "signal", "L1CA")
    tracks = track_prns(
        args.file, args.fs, args.iq, args.f_if, args.prn,
        t_start=args.t_start, duration=duration, rejected=rejected,
        **({} if signal == "L1CA" else {"signal": signal}),
    )  # fmt: skip
    if not tracks:
        print(_nothing_tracked(args, duration, rejected), file=sys.stderr)
        return None
    return tracks, t0


def _data_end(path, fs: float, iq: bool, t_start: float, duration: float | None) -> float:
    """Seconds into the recording at which the requested span ends."""
    end = SampleFile(path, fs, iq).n_samples / fs
    return end if duration is None else min(end, t_start + duration)


def _trial_seconds(rejected: list[tuple[int, float]], end: float) -> float:
    """The longest trial the rejected detections were given: TRIAL, less where the data ended
    before it."""
    return max(min(TRIAL, end - t) for _, t in rejected)


def _nothing_tracked(args, duration: float | None, rejected: list[tuple[int, float]]) -> str:
    end = _data_end(args.file, args.fs, args.iq, args.t_start, duration)
    if args.t_start + DEFAULT_WINDOW > end:
        return (
            f"no {DEFAULT_WINDOW * 1e3:.0f} ms acquisition window fits between --t-start "
            f"{args.t_start:g} s and the end of the data at {end:g} s"
        )
    if rejected:
        where = ", ".join(f"PRN {prn} at {t:g} s" for prn, t in rejected[:5])
        more = f" and {len(rejected) - 5} more" if len(rejected) > 5 else ""
        trial = "secondary-code" if SIGNALS[getattr(args, "signal", "L1CA")].pilot else "bit-sync"
        return (
            f"no PRN tracked: every detection failed the {_trial_seconds(rejected, end):.3g} s "
            f"{trial} trial "
            f"({where}{more}): check --fs, --f-if and --iq"
        )
    return NO_DETECTION


def _segment_label(tracks: list[TrackResult], i: int) -> str:
    """`PRN nn` for a PRN's first segment, `PRN nn from t s` for the ones after it."""
    r = tracks[i]
    if any(tr.prn == r.prn for tr in tracks[:i]):
        return f"PRN {r.prn:2d} from {r.t[0]:.1f} s"
    return f"PRN {r.prn:2d}"


def _last_pli(r: TrackResult) -> str:
    """The phase-lock indicator of the last window that has one, ` --` when none has."""
    finite = r.phase_lock[np.isfinite(r.phase_lock)]
    return f"{finite[-1]:.2f}" if len(finite) else " --"


def _in_segment(t_file: float, r: TrackResult, t_end: float | None) -> bool:
    """Whether an observation at `t_file` seconds into the recording belongs to segment `r`,
    which ends where the PRN's next segment starts (`t_end`, None for the last one)."""
    return r.t[0] <= t_file and (t_end is None or t_file < t_end)


def _print_segments(segments: list[TrackResult], prefix: str, rx0: float, rows) -> None:
    """One line per track segment: its observations among `rows(segment)`, the (time of week,
    pseudorange, Doppler) of its satellite's signal, counted, with the first one's values;
    `no time tag` for a segment without."""
    for i, r in enumerate(segments):
        label = f"{prefix}{_segment_label(segments, i)}"
        later = i + 1 < len(segments) and segments[i + 1].prn == r.prn
        t_end = segments[i + 1].t[0] if later else None
        mine = [(p, d) for tow, p, d in rows(r) if _in_segment((tow - rx0) % WEEK_S, r, t_end)]
        if not mine:
            print(f"{label}  no time tag")
            continue
        first_p, first_d = mine[0]
        print(f"{label}  epochs {len(mine)}  P {first_p / 1e3:.1f} km  D {first_d:.1f} Hz")


def _plot_name(tracks: list[TrackResult], i: int, prefix: str) -> str:
    """`prefix_prnNN.png` for a PRN's first segment, `prefix_prnNN_k.png` for its k-th."""
    k = sum(tr.prn == tracks[i].prn for tr in tracks[: i + 1])
    return f"{prefix}_prn{tracks[i].prn:02d}{'' if k == 1 else f'_{k}'}.png"


def acq_main(argv: list[str] | None = None) -> int:
    """Acquire the PRNs of a signal in a recording and print one line per PRN."""
    p = argparse.ArgumentParser(prog="pyrx-acq", description=acq_main.__doc__)
    _add_sample_arguments(p, signal=True)
    p.add_argument(
        "--duration",
        type=float,
        default=DEFAULT_WINDOW,
        help=f"length to integrate (s), 0 for the whole file (default {DEFAULT_WINDOW}); the "
        "sums do not follow the code of a satellite with Doppler, whose peak fades in a "
        "window of more than a few tenths of a second on L1 and a few hundredths on L5",
    )
    p.add_argument("--plot", default=None, help="directory for cn0.png and acq_prnNN.png")
    args = p.parse_args(argv)
    _signal_prns(p, args)
    spec = SIGNALS[args.signal]

    duration = args.duration if args.duration > 0 else None
    try:
        samples = read_samples(args.file, args.fs, args.iq, args.t_start, duration)
        t0 = time.perf_counter()
        if spec.pilot:
            results = [acquire_signal(samples, args.fs, args.f_if, spec, prn) for prn in args.prn]
        else:
            results = [acquire_l1ca(samples, args.fs, args.f_if, prn) for prn in args.prn]
    except ValueError as e:  # fewer samples than the window, or than one block of the search
        print(e, file=sys.stderr)
        return 2
    elapsed = time.perf_counter() - t0
    for r in results:
        print(
            f"SIG= {spec.name:<4s}, PRN= {r.prn:3d}, COFF= {r.code_offset * 1e3:8.5f} ms, "
            f"DOP= {r.doppler:5.0f} Hz, C/N0= {r.cn0:4.1f} dB-Hz"
        )
    print(f"TIME = {elapsed:.3f} s")
    if args.plot is not None:
        out = Path(args.plot)
        out.mkdir(parents=True, exist_ok=True)
        plot_cn0(results, DETECT_THRESHOLD, out / "cn0.png")
        for r in results:
            if r.detected:
                plot_acquisition(r, args.fs, out / f"acq_prn{r.prn:02d}.png", spec)
    return 0


def trk_main(argv: list[str] | None = None) -> int:
    """Acquire and track the PRNs of a signal in a recording; print one line per track
    segment."""
    p = argparse.ArgumentParser(prog="pyrx-trk", description=trk_main.__doc__)
    _add_sample_arguments(p, signal=True)
    p.add_argument("--duration", type=float, default=0.0, help="length to track (s), 0 = all")
    p.add_argument("--log", default=None, help="CSV of channel state every 0.1 s")
    p.add_argument("--plot", default=None, help="directory for trk_prnNN.png")
    args = p.parse_args(argv)
    _signal_prns(p, args)
    _keep_inputs(p, {"--log": args.log}, [args.file])

    tracked = _acquire_and_track(args)
    if tracked is None:
        return 2
    results, t0 = tracked
    elapsed = time.perf_counter() - t0
    for i, r in enumerate(results):
        state = "LOCK" if r.locked else f"LOST at {r.lost_at:.1f} s"
        label = _segment_label(results, i)
        sync = ""
        if r.data_prompt is not None:  # a pilot: when its secondary code was found
            found = "none" if r.sec_sync is None else f"{r.t[r.sec_sync] - r.t[0]:.1f} s"
            sync = f"SYNC {found}  "
        print(
            f"{label}  C/N0 {r.cn0[-1]:4.1f} dB-Hz  PLI {_last_pli(r)}  "
            f"DOP {r.doppler[-1]:7.1f} Hz  {sync}{state}"
        )
    print(f"TIME = {elapsed:.3f} s")
    if args.log is not None:
        write_track_log(results, args.log)
    if args.plot is not None:
        out = Path(args.plot)
        out.mkdir(parents=True, exist_ok=True)
        for i, r in enumerate(results):
            plot_tracking(r, out / _plot_name(results, i, "trk"))
    return 0


def nav_main(argv: list[str] | None = None) -> int:
    """Acquire, track and decode the navigation message of GPS L1 C/A PRNs in a recording."""
    p = argparse.ArgumentParser(prog="pyrx-nav", description=nav_main.__doc__)
    _add_sample_arguments(p)
    p.add_argument("--duration", type=float, default=0.0, help="length to decode (s), 0 = all")
    p.add_argument("--json", default=None, help="write decoded ephemerides and ionosphere here")
    args = p.parse_args(argv)
    _keep_inputs(p, {"--json": args.json}, [args.file])

    tracked = _acquire_and_track(args)
    if tracked is None:
        return 2
    tracks, t0 = tracked
    results = [decode_lnav(r) for r in tracks]
    ephemerides = ephemerides_by_prn(results)
    elapsed = time.perf_counter() - t0
    for i, res in enumerate(results):
        bits = "sync" if res.stream is not None else "none"
        sfs = ",".join(f"{sf.sf_id}@{sf.tow_s}" for sf in res.subframes) or "none"
        e = ephemerides.get(res.prn)
        eph = f"IODE {e.iode} toe {e.toe:.0f}" if e is not None else "incomplete"
        print(f"{_segment_label(tracks, i)}  bits {bits}  subframes {sfs}  ephemeris {eph}")
    print(f"TIME = {elapsed:.3f} s")
    if args.json is not None:
        iono = ionosphere_of(results)
        data = {
            # (less the transmission time, which a record put together from subframes
            # does not have: the subframes listed above carry theirs)
            "ephemeris": {
                str(prn): {k: v for k, v in asdict(e).items() if k != "ttr"}
                for prn, e in ephemerides.items()
            },
            "ionosphere": None if iono is None else {"alpha": iono.alpha, "beta": iono.beta},
        }
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(data, indent=1))
    return 0


def _text(width: int):
    """An argument type: text of at most `width` characters, the size of its RINEX field."""

    def parse(value: str) -> str:
        if len(value) > width:
            raise argparse.ArgumentTypeError(f"longer than {width} characters: {value!r}")
        return value

    return parse


def _count(value: str) -> int:
    """An argument type: a whole number, 0 or more."""
    n = int(value)
    if n < 0:
        raise argparse.ArgumentTypeError(f"must be 0 or more: {value}")
    return n


def _length(value: str) -> float:
    """An argument type: a length in m, 0 or more."""
    x = float(value)
    if not x >= 0.0:
        raise argparse.ArgumentTypeError(f"must be 0 or more: {value}")
    return x


def _interval(value: str) -> float:
    """An argument type: a time step in s, a millisecond at least. The files give an epoch
    its time to a fraction of that, and epochs closer together would run into one."""
    x = float(value)
    if not 1e-3 <= x < inf:
        raise argparse.ArgumentTypeError(f"must be 0.001 or more: {value}")
    return x


def _keep_inputs(p: argparse.ArgumentParser, outputs: dict, inputs: list) -> None:
    """A usage error when an output (by option, None when not asked for) is one of the
    input files: the same file under any name, a link to it included. Writing it would
    destroy the input."""
    for option, out in outputs.items():
        for source in inputs:
            try:
                same = out is not None and source is not None and os.path.samefile(out, source)
            except OSError:  # one of the two is not there
                same = False
            if same:
                p.error(f"argument {option}: {out} is an input and would be written over")


def _instant(value: str) -> datetime:
    """An argument type: a date and time."""
    try:
        t = datetime.fromisoformat(value)
    except ValueError as e:
        text = f"not a time 'YYYY-MM-DD HH:MM:SS': {value!r} ({e})"
        raise argparse.ArgumentTypeError(text) from None
    if t.tzinfo is not None:  # the epochs are GPS time and carry no zone to compare with
        raise argparse.ArgumentTypeError(f"a GPS time takes no time zone: {value!r}")
    return t


def rinex_main(argv: list[str] | None = None) -> int:
    """Acquire, track and decode GPS L1 C/A PRNs; write RINEX observation and navigation
    files. With --l5, also track the GPS L5 pilots in a second recording of the same
    instants and write their observations beside L1's; with --galileo, the Galileo E1
    pilots in FILE and the Galileo E5a pilots in that recording too."""
    p = argparse.ArgumentParser(prog="pyrx-rinex", description=rinex_main.__doc__)
    _add_sample_arguments(p)
    p.add_argument("--duration", type=float, default=0.0, help="length to process (s), 0 = all")
    p.add_argument("--interval", type=_interval, default=1.0, help="observation epoch interval (s)")
    p.add_argument(
        "--week", type=int, default=None,
        help="GPS week of the observations (needed without subframe 1; a navigation record "
        "carries the week of its own subframe 1)",
    )  # fmt: skip
    p.add_argument("--marker", type=_text(60), default="PYRX", help="RINEX marker name")
    p.add_argument(
        "--marker-type",
        type=_text(20),
        default=None,
        help="RINEX marker type, e.g. GROUND_CRAFT for a receiver on a vehicle; omitted by default",
    )
    p.add_argument("--obs", required=True, help="RINEX observation file to write")
    p.add_argument("--nav", default=None, help="RINEX navigation file to write")
    p.add_argument(
        "--l5",
        default=None,
        help="I/Q recording of the L5 band made with the same sample clock and rate, sample "
        "for sample alongside FILE: adds the GPS L5 pilot observations C5Q L5Q D5Q S5Q",
    )
    p.add_argument(
        "--l5-f-if", type=float, default=0.0, help="intermediate frequency of the --l5 file (Hz)"
    )
    p.add_argument(
        "--galileo",
        action="store_true",
        help="with --l5: also track the Galileo E1 pilots in FILE and the Galileo E5a pilots "
        "in the --l5 recording and write their observations C1C L1C D1C S1C and C5Q L5Q D5Q "
        "S5Q, on the receiver's GPS time",
    )
    args = p.parse_args(argv)
    _keep_inputs(p, {"--obs": args.obs, "--nav": args.nav}, [args.file, args.l5])
    if args.galileo and args.l5 is None:
        print("--galileo needs --l5: the recording that holds the E5a band", file=sys.stderr)
        return 2
    if args.l5 is not None and not (Path(args.l5).is_file() and Path(args.l5).stat().st_size):
        print(f"--l5 {args.l5}: no such recording, or an empty one", file=sys.stderr)
        return 2

    tracked = _acquire_and_track(args)
    if tracked is None:
        return 2
    tracks, t0 = tracked
    lnavs = [decode_lnav(r) for r in tracks]
    try:
        run = prepare(tracks, lnavs, args.interval)
    except ValueError as e:  # channels that contradict each other on the time or the week
        print(f"{e}, nothing written", file=sys.stderr)
        return 2
    epochs = [] if run is None else l1_observables(run, args.week)
    elapsed = time.perf_counter() - t0
    rx0 = run.rx0 if epochs else 0.0
    _print_segments(
        tracks,
        "",
        rx0,
        lambda r: [
            (e.tow, o.pseudorange, o.doppler) for e in epochs for o in e.obs if o.prn == r.prn
        ],
    )
    if not epochs or epochs[0].week is None:
        what = "no observations" if not epochs else "week unknown (no subframe 1); give --week"
        print(f"{what}, nothing written", file=sys.stderr)
        return 2
    week = epochs[0].week
    if args.l5 is None:
        write_rinex_obs(args.obs, epochs, args.marker, marker_type=args.marker_type)
    else:
        # the pilots of the satellites L1 gave a time to, on that time
        prns = sorted({o.prn for e in epochs for o in e.obs})
        duration = args.duration if args.duration > 0 else None
        turned_down: list[tuple[int, float]] = []
        pilots = track_prns(
            args.l5, args.fs, True, args.l5_f_if, prns,
            t_start=args.t_start, duration=duration, signal="L5", rejected=turned_down,
        )  # fmt: skip
        if not pilots:
            n = len(turned_down)
            why = "nothing detected"
            if n:
                end = _data_end(args.l5, args.fs, True, args.t_start, duration)
                why = (
                    f"{n} detection{'' if n == 1 else 's'} failed the "
                    f"{_trial_seconds(turned_down, end):.3g} s secondary-code trial"
                )
            print(
                f"--l5 {args.l5}: no L5 pilot tracked ({why}): check --l5-f-if, --fs and "
                "that the file is the L5 band of the same capture",
                file=sys.stderr,
            )
        e1, e5a = [], []
        if args.galileo:
            # a Galileo pilot times itself, so every satellite's is looked for, in each band
            e1 = track_prns(
                args.file, args.fs, args.iq, args.f_if, list(SIGNALS["E1"].prns),
                t_start=args.t_start, duration=duration, signal="E1",
            )  # fmt: skip
            if not e1:
                print(f"--galileo: no E1 pilot tracked in {args.file}", file=sys.stderr)
            e5a = track_prns(
                args.l5, args.fs, True, args.l5_f_if, list(SIGNALS["E5A"].prns),
                t_start=args.t_start, duration=duration, signal="E5A",
            )  # fmt: skip
            if not e5a:
                print(f"--galileo: no E5a pilot tracked in {args.l5}", file=sys.stderr)
        names = ("L5", "E1", "E5A") if args.galileo else ("L5",)
        joint = joint_observables(run, epochs, [*pilots, *e1, *e5a], names)
        elapsed = time.perf_counter() - t0

        def rows_of(name):
            signal = SIGNALS[name].rinex
            j = joint[0].signals.index(signal)

            def rows(r):
                sat = f"{signal[0]}{r.prn:02d}"
                at = [(e, e.sats.index(sat)) for e in joint if sat in e.sats]
                at = [(e, i) for e, i in at if np.isfinite(e.pseudorange[i, j])]  # where it has it
                return [(e.tow, e.pseudorange[i, j], e.doppler[i, j]) for e, i in at]

            return rows

        _print_segments(pilots, "G5Q ", rx0, rows_of("L5"))
        if args.galileo:
            _print_segments(e1, "E1C ", rx0, rows_of("E1"))
            _print_segments(e5a, "E5Q ", rx0, rows_of("E5A"))
        write_rinex_observations(args.obs, joint, args.marker, marker_type=args.marker_type)
    print(
        f"EPOCHS {len(epochs)}  from {gps_datetime(week, epochs[0].tow)} "
        f"to {gps_datetime(week, epochs[-1].tow)}"
    )
    if args.nav is not None:
        sets = ephemerides_with_tow(lnavs)
        if sets:
            ephs, tows = zip(*sets, strict=True)
            write_rinex_nav(args.nav, list(ephs), list(tows), ionosphere_of(lnavs))
        else:
            print("no ephemeris decoded, navigation file not written")
    print(f"TIME = {elapsed:.3f} s")
    return 0


def _add_positioning_arguments(p: argparse.ArgumentParser) -> None:
    """Mask, time window and output: what the positioning commands take last."""
    p.add_argument("--mask", type=float, default=ELEVATION_MASK, help="elevation mask (deg)")
    when = "GPS time 'YYYY-MM-DD HH:MM:SS'"
    p.add_argument("--ts", type=_instant, default=None, help=f"first epoch, {when}")
    p.add_argument("--te", type=_instant, default=None, help=f"last epoch, {when}")
    p.add_argument("-o", "--out", default=None, help="write one line per solved epoch here")
    p.add_argument("-v", "--verbose", action="store_true", help="print one line per epoch")


def _time_limits(ts: datetime | None, te: datetime | None):
    if ts is None and te is None:
        return None
    return (ts or datetime(1980, 1, 6), te or datetime(2100, 1, 1))


def _write_rows(path, header: str, rows: list[str]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join([header, *rows]) + "\n")


def _solution_line(sol) -> str:
    lat, lon, h = geodetic(sol.position)
    v = sol.velocity if sol.velocity is not None else (nan, nan, nan)
    ddtr = sol.clock_drift if sol.clock_drift is not None else nan
    return (
        f"{sol.week} {sol.tow:.3f} {degrees(lat):.9f} {degrees(lon):.9f} {h:.4f} "
        f"{sol.clock_bias:.12f} {len(sol.prns)} {sol.gdop:.2f} "
        f"{v[0]:.4f} {v[1]:.4f} {v[2]:.4f} {ddtr:.12f}"
    )


def _refusal(e: Exception) -> str:
    """The line for a file a reader refuses (a file outside the profile the readers
    accept; `_named` puts its path there) or cannot open, which names the path."""
    if isinstance(e, OSError) and e.filename is not None and e.strerror:
        return f"{e.filename}: {e.strerror}"
    return str(e)


@contextmanager
def _named(path):
    """Puts the file's name in front of a reader's refusal that lacks it: a command reads
    several files, and a line number alone does not say which."""
    try:
        yield
    except ValueError as e:
        if str(e).startswith(f"{path}: "):
            raise
        raise ValueError(f"{path}: {e}") from None


def _station_file(path, delta, signals, tlim):
    """The antenna offset (`delta` when given, else the header's) and the epochs of one
    observation file, from one expansion of it."""
    with _named(path):
        lines = observation_lines(path)
        delta = delta or read_rinex_header(path, lines).delta_enu
        return delta, read_rinex_observations(path, signals, tlim, lines)


def pvt_main(argv: list[str] | None = None) -> int:
    """Standalone position, clock and velocity per epoch from RINEX observation and navigation files."""
    p = argparse.ArgumentParser(prog="pyrx-pvt", description=pvt_main.__doc__)
    p.add_argument("obs", help="RINEX observation file (plain, .gz or Hatanaka)")
    p.add_argument("nav", help="RINEX navigation file")
    p.add_argument(
        "--weights", choices=WEIGHTS[::-1], default="cn0",
        help="pseudorange weights: RTKLIB's single-point variance plus a C/N0 term (cn0, "
        "the default) or RTKLIB's alone (rtklib)",
    )  # fmt: skip
    _add_positioning_arguments(p)
    args = p.parse_args(argv)
    _keep_inputs(p, {"-o/--out": args.out}, [args.obs, args.nav])

    tlim = _time_limits(args.ts, args.te)
    t0 = time.perf_counter()
    try:
        with _named(args.obs):
            lines = observation_lines(args.obs)  # header and epochs from one expansion
            epochs = read_rinex_obs(args.obs, tlim, lines)
            unit = signal_strength_unit(args.obs, lines)
            del lines
        with _named(args.nav):
            ephs, iono = read_rinex_nav(args.nav)
    except (ValueError, OSError) as e:
        print(_refusal(e), file=sys.stderr)
        return 2
    weights = args.weights
    if weights == "cn0" and unit not in ("", "DBHZ"):  # the C/N0 term takes S1C as dB-Hz
        print(f"{args.obs}: SIGNAL STRENGTH UNIT {unit}, not DBHZ: rtklib weights", file=sys.stderr)
        weights = "rtklib"
    sols = solve(epochs, ephs, iono, args.mask, weights)
    elapsed = time.perf_counter() - t0
    if args.verbose:
        for sol in sols:
            print(_solution_line(sol))
    if not sols:
        print(f"no epoch solved of {len(epochs)} read", file=sys.stderr)
        return 2
    llh = np.array([geodetic(s.position) for s in sols])
    lat, lon, h = llh.mean(axis=0)
    clock_ms = 1e3 * float(np.mean([s.clock_bias for s in sols]))
    print(
        f"EPOCHS {len(sols)} of {len(epochs)}  mean lat {degrees(lat):.7f} "
        f"lon {degrees(lon):.7f} height {h:.2f}  clock {clock_ms:.3f} ms"
    )
    if args.out is not None:
        header = "% week tow lat lon height clock_s ns gdop vx vy vz ddtr"
        _write_rows(args.out, header, [_solution_line(s) for s in sols])
    print(f"TIME = {elapsed:.3f} s")
    return 0


def _navigation(paths: list[str]):
    """Ephemerides and ionosphere of navigation files in the order given: every system from
    the first file that has it, the ionosphere from the first that has one with a nonzero
    coefficient (a model of zeros only when no file has another). A file that repeats a
    system therefore changes nothing about it."""
    ephs, iono, zeros, systems = [], None, None, set()
    for path in paths:
        with _named(path):
            more, more_iono = read_rinex_nav(path)
        new = {e.system for e in more} - systems
        ephs += [e for e in more if e.system in new]
        systems |= new
        if iono is None and more_iono is not None:
            if any((*more_iono.alpha, *more_iono.beta)):
                iono = more_iono
            elif zeros is None:
                zeros = more_iono
    return ephs, iono if iono is not None else zeros


def rtk_main(argv: list[str] | None = None) -> int:
    """RTK baseline per epoch from rover and base RINEX observation files and a navigation file."""
    p = argparse.ArgumentParser(prog="pyrx-rtk", description=rtk_main.__doc__)
    p.add_argument("rover", help="rover RINEX observation file (plain, .gz or Hatanaka)")
    p.add_argument("base", help="base RINEX observation file")
    p.add_argument("nav", help="RINEX navigation file")
    p.add_argument(
        "--nav-add", action="append", default=[], metavar="FILE",
        help="a further navigation file for the systems the files before it lack, e.g. a "
        "public file with Galileo beside the rover's decoded GPS (may be repeated)",
    )  # fmt: skip
    p.add_argument("--base-xyz", type=float, nargs=3, required=True, metavar=("X", "Y", "Z"))
    p.add_argument(
        "--base-delta", type=float, nargs=3, default=None, metavar=("E", "N", "U"),
        help="base marker to antenna reference point (m); default from the file header",
    )  # fmt: skip
    p.add_argument(
        "--rover-delta", type=float, nargs=3, default=None, metavar=("E", "N", "U"),
        help="rover marker to antenna reference point (m); default from the file header",
    )  # fmt: skip
    p.add_argument("--signals", default="G1C,G2W", help="signals to use, e.g. G1C,G2W,E1C,E5Q")
    p.add_argument("--mode", choices=("kinematic", "static"), default="kinematic")
    p.add_argument(
        "--slips", choices=("check", "restart"), default="check",
        help="a phase the rover flags as a possible slip: looked at before its ambiguity "
        "restarts (default), or restarted outright as RTKLIB does",
    )  # fmt: skip
    p.add_argument(
        "--min-lock", type=_count, default=5, metavar="N",
        help="updates a new ambiguity waits before the integer search, RTKLIB's "
        "pos2-arlockcnt (default 5; RTKLIB 0)",
    )  # fmt: skip
    p.add_argument(
        "--fix-sats",
        type=_count,
        default=5,
        metavar="N",
        help="satellites the integer search must span for a fix (default 5; RTKLIB 0)",
    )
    p.add_argument(
        "--change-limit", type=_length, default=0.03, metavar="M",
        help="with --slips check, a flagged phase is not taken for continuous on the word of "
        "its satellite's other signal when either of the two changed by more than this (m) "
        "against the other satellites since the previous epoch (default 0.03; 0: no limit)",
    )  # fmt: skip
    p.add_argument(
        "--backward", action="store_true", help="run the filter from the last epoch to the first"
    )
    _add_positioning_arguments(p)
    args = p.parse_args(argv)
    _keep_inputs(p, {"-o/--out": args.out}, [args.rover, args.base, args.nav, *args.nav_add])

    signals = tuple(args.signals.split(","))
    for sig in signals:
        if len(sig) != 3 or sig[:2] not in FREQUENCY:
            bands = ", ".join(sorted(FREQUENCY))
            p.error(f"argument --signals: {sig!r} is no signal of a band in use ({bands})")
    for n, sig in enumerate(signals):
        if sig[:2] in [other[:2] for other in signals[:n]]:
            p.error(f"argument --signals: {sig!r} is a second signal of band {sig[:2]}")
    if not any(sig[0] == "G" for sig in signals):
        p.error("argument --signals: a GPS signal is needed, for the single-point seed")
    tlim = _time_limits(args.ts, args.te)
    t0 = time.perf_counter()
    try:
        rover_delta, rover = _station_file(args.rover, args.rover_delta, signals, tlim)
        base_delta, base = _station_file(args.base, args.base_delta, signals, tlim)
        ephs, iono = _navigation([args.nav, *args.nav_add])
    except (ValueError, OSError) as e:
        print(_refusal(e), file=sys.stderr)
        return 2
    for system, name in (("G", "GPS"), ("E", "Galileo")):
        if any(sig[0] == system for sig in signals) and not any(e.system == system for e in ephs):
            print(
                f"no {name} ephemeris in the navigation files: its signals take no part "
                "(--nav-add names a further file)",
                file=sys.stderr,
            )
    station = Station(np.array(args.base_xyz), np.asarray(base_delta, dtype=float))
    fixes = solve_rtk(
        rover, base, ephs, station, np.asarray(rover_delta, dtype=float),
        RtkOptions(
            mode=args.mode, mask_deg=args.mask, slips=args.slips, min_lock=args.min_lock,
            min_fix_sats=args.fix_sats, backward=args.backward, change_limit=args.change_limit,
        ),
        iono,
    )  # fmt: skip
    elapsed = time.perf_counter() - t0

    def line(f):
        q = 1 if f.status == "fix" else 2
        x, y, z = f.position
        return f"{f.week} {f.tow:.3f} {x:.4f} {y:.4f} {z:.4f} {q} {f.ns} {f.ratio:.1f} {f.age:.2f}"

    if args.verbose:
        for f in fixes:
            print(line(f))
    if not fixes:
        print(f"no epoch solved of {len(rover)} rover epochs read", file=sys.stderr)
        return 2
    fixed = [f for f in fixes if f.status == "fix"]
    lat, lon, h = geodetic(station.marker)
    if fixed:
        enu = np.array([pm.ecef2enu(*f.position, lat, lon, h, deg=False) for f in fixed])
        e, n, u = enu.mean(axis=0)
        ratio = float(np.median([f.ratio for f in fixed]))
    else:
        e = n = u = ratio = nan
    print(
        f"EPOCHS {len(fixed)} fixed {len(fixes) - len(fixed)} float of {len(rover)}  "
        f"mean fixed baseline E {e:.4f} N {n:.4f} U {u:.4f} m  ratio median {ratio:.1f}"
    )
    if args.out is not None:
        _write_rows(args.out, "% week tow x y z Q ns ratio age", list(map(line, fixes)))
    print(f"TIME = {elapsed:.3f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(acq_main())
