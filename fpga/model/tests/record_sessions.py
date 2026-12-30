"""Record the sessions the receiver's rules are held to: every loop track of a set run
again on the model channel, with a measurement strobe on the session's samples.

    python fpga/model/tests/record_sessions.py OUT [--only NAME ...] [--workers N]
    python fpga/model/tests/record_sessions.py OUT --logs

A session is a set at a grid (`parked-1s`, `parked-100ms`, `drive-1s`, `drive-100ms`).
Its strobes run free at the grid's interval, the first one interval into the slice, until
one finds an L1 C/A slot with its time: the receiver sets its clock there, and from there
on a strobe falls where the clock reads a multiple of the interval. Which strobe that is,
is read off the streams of record; one short run of the L1 C/A tracks to that strobe gives
its latches and with them the clock; a run of every track then gives the latches of every
strobe. Each run is checked to give the dumps of the track's stream of record again.

With `--logs` nothing is recorded: the session files in OUT are run through the rules and
each one's log is written beside it, the log of record a receiver in another language is
held to. The warm session (`parked-1s-warm`) is made there too: the cold `parked-1s`
session with the flag that says its receiver starts with data sets, which are the ones
the cold session's log holds as blocks.

Needs `PYRX_CAPTURES`. The sample codes (4.3 GB for both sets) are written to `--work`
(default `OUT/work`, removed at the end; a folder given is kept and used again).
"""

import argparse
import multiprocessing
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from fpgamodel import obslog, session, stream
from fpgamodel.channel import Measurement
from fpgamodel.loop import track_model
from fpgamodel.nav import NAV_EV_TAG, Decoder
from fpgamodel.obs import WEEK_MS
from fpgamodel.store import DataSet, Store

REPO = Path(__file__).resolve().parents[3]
sys.path.append(str(REPO / "pyrx" / "tests"))  # the sets' table and the baseline files

import baseline
import freeze_set
import record_streams
from freeze import captures
from freeze_set import BAND, FS
from freeze_streams import quantize

GRIDS = {"1s": 1000, "100ms": 100}
NAMES = tuple(f"{set_name}-{grid}" for set_name in freeze_set.SETS for grid in GRIDS)
COLD, WARM = "parked-1s", "parked-1s-warm"
OF_RECORD = (*NAMES, WARM)  # the cold session before the warm one, which needs its log
RECORD = "loops/record"
FROZEN = "loops/frozen"
P = round(FS / 1000)  # samples a millisecond
RINEX = {"L1CA": "G1C", "L5": "G5Q", "E5A": "E5Q"}


def parse(name: str) -> tuple[str, int]:
    """(Set, grid in ms) of a session's name."""
    if name not in OF_RECORD:
        raise ValueError(f"{name} is no session of the sets")
    set_name, grid = name.split("-")[:2]
    return set_name, GRIDS[grid]


HERE = Path(__file__).parent
STREAMS, SESSIONS, LOGS = (
    baseline.listed(HERE / f"{kind}_of_record.sha256") for kind in ("streams", "sessions", "logs")
)
OBS = baseline.listed(Path(baseline.__file__).parent / "golden" / "obs_baselines.sha256")


def acquisition(set_name: str) -> dict:
    """A set's frozen acquisition results, of the listed file."""
    return baseline.read(baseline.frozen(captures(), f"acq/{set_name}.acq"))


def track_names(set_name: str) -> list[str]:
    """A set's loop tracks, in the order of its acquisition file."""
    return freeze_set.tracks(set_name, acquisition(set_name), loops_only=True)


def stream_file(name: str) -> Path:
    """Where a stream of record is kept, its bytes the listed ones."""
    return baseline.kept(captures() / RECORD / f"{name}.stream", STREAMS[f"{name}.stream"])


def streams_of(set_name: str) -> dict[str, tuple[stream.Header, np.ndarray]]:
    """A set's streams of record, by track."""
    return {name: stream.read(stream_file(name)) for name in track_names(set_name)}


def session_file(name: str) -> Path:
    """Where a session of record is kept, its bytes the listed ones."""
    return baseline.kept(captures() / RECORD / "sessions" / f"{name}.session", SESSIONS[f"{name}.session"])


def log_file(name: str) -> Path:
    """Where a session's log of record is kept, its bytes the listed ones."""
    return baseline.kept(captures() / RECORD / "logs" / f"{name}.log", LOGS[f"{name}.log"])


def data_sets(log: bytes) -> tuple[DataSet, ...]:
    """The data sets a receiver holds after the blocks of a log, in the order it came to
    hold them."""
    store = Store()
    for _, block in obslog.blocks(obslog.parse(log)[0]):
        store.block(block)
    return tuple(store.current.values())


def log_of(name: str, folder: Path | None = None) -> bytes:
    """The model's log of a session: of the session file in `folder`, or of the session
    of record. A warm session starts with the data sets of the cold one's log, which is
    read from the same place."""
    at = (lambda n, kind: folder / f"{n}.{kind}") if folder else None
    header, sets = session.read(at(name, "session") if at else session_file(name))
    warm = ()
    if header.warm:
        warm = data_sets((at(COLD, "log") if at else log_file(COLD)).read_bytes())
    records = session.run(header, sets, streams_of(parse(name)[0]), warm)
    return session.log(header, records)


def frozen_tracks(set_name: str) -> dict:
    """A set's reference tracks of `pyrx`, by track."""
    return {
        name: baseline.to_track(baseline.read(baseline.frozen(captures(), f"tracks/{name}.track")))
        for name in track_names(set_name)
    }


def baseline_cells(name: str) -> tuple[int, dict]:
    """(The clock at sample 0 in ms of the week, the cells) of `pyrx`'s reference
    observations of a set at a grid: (satellite, RINEX signal, ms of the week) to
    (pseudorange, phase, Doppler, C/N0, loss-of-lock indicator)."""
    b = baseline.read(baseline.kept(captures() / FROZEN / f"obs/{name}.obsb", OBS[f"obs/{name}.obsb"]))
    signals = [s.decode() for s in b["signals"]]
    cells, row = {}, 0
    for e, tow in enumerate(b["joint_tow"]):
        ms = round((float(tow) + int(b["weeks_on"]) * (WEEK_MS // 1000)) * 1000) % WEEK_MS
        for _ in range(int(b["joint_count"][e])):
            sat = b["joint_sats"][row].decode()
            for j, signal in enumerate(signals):
                if not np.isnan(b["joint_pseudorange"][row, j]):
                    values = (b[f"joint_{v}"][row, j] for v in freeze_values())
                    cells[sat, signal, ms] = tuple(float(v) for v in values)
            row += 1
    return round(float(b["rx0"]) * 1000), cells


def freeze_values() -> tuple[str, ...]:
    return ("pseudorange", "carrier_phase", "doppler", "cn0", "lli")


def header_of(name: str, clock_ms: int, clock_sample: int, digests: dict[str, str]):
    """A session's header with its clock: free strobes from one interval into the slice."""
    set_name, grid = parse(name)
    first = freeze_set.first_sample(set_name) + grid * P
    tracks = tuple((n, digests.get(n, "00" * 32)) for n in track_names(set_name))
    return session.Header(
        set_name, grid, False, round(FS), 1, clock_ms, clock_sample, first, grid * P, tracks
    )


def dump_under_way(records: np.ndarray, skip: int, sample: int) -> int | None:
    """The dump whose period holds the sample count `sample`; None when the stream has no
    record of it (before its first whole dump, or past its last)."""
    done = int(np.searchsorted(records["sample"], sample, side="right"))
    return done - skip if skip <= done < len(records) else None


def first_tagged_strobe(name: str, streams: dict) -> int:
    """The first free strobe of a session at which an L1 C/A slot has its time."""
    set_name, grid = parse(name)
    tagged = {}
    for track, (h, records) in streams.items():
        if h.signal != "L1CA":
            continue
        decoder = Decoder(h.prn)
        for record in records[int(h.skip_first) :]:
            n = int(record["epoch"]) - 1
            if decoder.dump(n, int(record["sums"][2])).events & NAV_EV_TAG:
                tagged[track] = n
                break
    sample = freeze_set.first_sample(set_name)
    end = max(int(records["sample"][-1]) for _, records in streams.values())
    while (sample := sample + grid * P) < end:
        for track, at in tagged.items():
            h, records = streams[track]
            n = dump_under_way(records, int(h.skip_first), sample)
            if n is not None and n > at:
                return sample
    raise SystemExit(f"{name}: no strobe finds a slot with its time")


def _job(job):
    """One track run to `limit` samples of its slice with strobes on the slice's sample
    indexes `at`: (track, the latches as rows of five words, the count of dumps)."""
    name, at, limit, work = job
    set_name, signal, _ = freeze_set.parse(name)
    acq = acquisition(set_name)
    codes = np.load(Path(work) / f"{set_name}_{BAND[signal]}.npy", mmap_mode="r")
    ch, tracker = record_streams.started(name, acq)
    recorder = record_streams.Recorder(ch, tracker, freeze_set.first_sample(set_name))
    latched: list[Measurement] = []
    track_model(ch, recorder, codes[:limit], strobes=tuple(at), latched=latched)
    rows = recorder.records()
    _, want = stream.read(stream_file(name))
    if len(rows) > len(want) or stream.first_difference(rows, want[: len(rows)]) is not None:
        raise SystemExit(f"{name}: the run does not give the stream of record's dumps again")
    if [m.sample for m in latched] != list(at[: len(latched)]):
        raise SystemExit(f"{name}: a strobe did not latch on the sample asked for")
    words = [(m.carr_phase, m.code_frac, m.chip_q, m.epoch, m.sample) for m in latched]
    return name, words, len(rows)


def latch_sets(name: str, samples: list[int], tracks: list[str], limit, run, work, streams):
    """The latch sets of the strobes at the sample counts `samples`, of `tracks` run to
    `limit` samples of the slice (None: all of it). A slot is in a set when its channel
    was running at the strobe and its stream has the dump under way."""
    set_name, _ = parse(name)
    first = freeze_set.first_sample(set_name)
    at = [s - first for s in samples]
    order = [n for n, _ in header_of(name, 0, 0, {}).tracks]
    jobs = [(t, at, limit, str(work)) for t in tracks]
    got = {track: words for track, words, _ in run(_job, jobs)}
    sets = []
    for i, sample in enumerate(samples):
        slots = {}
        for track in tracks:
            h, records = streams[track]
            if (
                i < len(got[track])
                and dump_under_way(records, int(h.skip_first), sample) is not None
            ):
                slots[order.index(track)] = Measurement(*got[track][i])
        sets.append(session.LatchSet(i % 2**32, sample % 2**48, slots))
    return sets


def record(name: str, work: Path, run) -> tuple[session.Header, list[session.LatchSet]]:
    """A session: its header with the clock the receiver sets, and its latch sets. `run`
    maps a function over jobs, in order."""
    set_name, _ = parse(name)
    streams = streams_of(set_name)
    digests = {t: STREAMS[f"{t}.stream"] for t in streams}
    first = freeze_set.first_sample(set_name)
    l1 = [t for t, (h, _) in streams.items() if h.signal == "L1CA"]
    at = first_tagged_strobe(name, streams)
    # the clock: the free strobes to that one, on the L1 C/A tracks
    trial = header_of(name, 0, at, digests)
    free = session.strobes(trial, at + 1)
    sets = latch_sets(name, free, l1, at - first + 2 * P, run, work, streams)
    clock = session.clock_of(trial, sets, streams)
    if clock is None or clock.sample != at:
        raise SystemExit(f"{name}: the strobe at sample {at} does not set the clock")
    header = header_of(name, clock.ms, clock.sample, digests)
    end = max(int(records["sample"][-1]) for _, records in streams.values())
    samples = session.strobes(header, end)
    sets = latch_sets(name, samples, list(streams), None, run, work, streams)
    again = session.clock_of(header, sets, streams)
    if again != header.clock:
        raise SystemExit(f"{name}: the whole session sets another clock than its first strobes")
    return header, sets


def write_logs(out: Path, names) -> None:
    """Write the log of each session file in `out` beside it, the warm session first
    made from the cold one."""
    for name in names:
        parse(name)
        if name == WARM:
            header, sets = session.read(out / f"{COLD}.session")
            session.write(out / f"{WARM}.session", replace(header, warm=True), sets)
        log = log_of(name, out)
        (out / f"{name}.log").write_bytes(log)
        records = obslog.parse(log)[0]
        kinds = [kind for kind, _ in records]
        fixes = sum(f.status == 0 for f in obslog.fixes(records))
        print(
            f"{name}: {len(log)} bytes, {kinds.count(obslog.REC_EPOCH)} epochs, "
            f"{kinds.count(obslog.REC_BLOCK)} blocks, {fixes} fixes, "
            f"{kinds.count(obslog.REC_EVENT)} events",
            flush=True,
        )


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    p.add_argument("--only", nargs="+", default=None, metavar="NAME", help="these sessions only")
    p.add_argument("--work", type=Path, default=None, help="a folder of sample codes to keep")
    p.add_argument("--logs", action="store_true", help="write the logs of the sessions in OUT")
    args = p.parse_args(argv)
    if args.logs:
        return write_logs(args.out, OF_RECORD if args.only is None else args.only)
    names = list(NAMES if args.only is None else args.only)
    for name in names:
        parse(name)
    args.out.mkdir(parents=True, exist_ok=True)
    work = args.work or args.out / "work"
    work.mkdir(parents=True, exist_ok=True)
    for set_name in sorted({parse(name)[0] for name in names}):
        for band in ("L1", "L5"):
            if not (work / f"{set_name}_{band}.npy").exists():
                quantize(set_name, band, work)
                print(f"{set_name} {band}: quantized", flush=True)
    pool = None
    if args.workers > 1:
        ctx = multiprocessing.get_context("spawn")
        pool = ProcessPoolExecutor(args.workers, mp_context=ctx)
    run = (
        (lambda f, jobs: list(pool.map(f, jobs)))
        if pool
        else (lambda f, jobs: [f(j) for j in jobs])
    )
    for name in names:
        t0 = time.time()
        header, sets = record(name, work, run)
        session.write(args.out / f"{name}.session", header, sets)
        held = sum(len(s.slots) for s in sets)
        print(
            f"{name}: clock {header.clock_ms} ms of the week at sample {header.clock_sample}, "
            f"{len(sets)} strobes, {held} latches, {time.time() - t0:.0f} s",
            flush=True,
        )
    if pool:
        pool.shutdown()
    if args.work is None:
        shutil.rmtree(work)


if __name__ == "__main__":
    sys.exit(main())
