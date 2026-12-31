"""log2rinex.py LOG --obs OUT.obs --nav OUT.nav [--marker NAME]: the RINEX observation
and navigation files of a receiver's log.

LOG is a log file or a console capture with the program's text lines between the records
(fpgamodel.obslog has the format). The observation file holds every epoch of the log,
written by pyrx's writer: a satellite's pseudorange, phase, Doppler and C/N0 on each of its
signals, the phase left blank where the receiver gave none, the receiver's two indicator
bits after a phase that is there (the writer leaves the indicator blank beside a blank
phase, so the half-cycle bit, which the receiver carries only where it gives no phase,
reaches no file). An epoch logged before the week was known is written in the week the next
record names (the clock is not moved between them), and in the week of the last one
before it where none follows. The navigation file holds the GPS data sets the log's
decoded blocks complete, satellites ascending, and the ionosphere parameters the log has
last. When the blocks complete none there is no navigation file: none is written, and a
file that is at the --nav path from before is removed, so that the two paths never hold
the files of two logs.

Both files are written whole or not at all: each under its name with `.part` behind it,
renamed when both are written.

Frames the capture has damaged or cut short are left out and named on the error output
with their offsets and the bytes that went with them; the status stays 0 (a capture's
ends are always cut). Exit status 2,
with one line that says why behind those, and nothing written or removed, for:

- a capture without a whole record, a log of another format, a log that names no week;
- a log whose first record is not its header, and a file of more than one log: a second
  header, or an epoch whose sample count is not past the one before it;
- content no receiver logs: a cell of a system or signal the format does not have, a
  block whose words do not decode, a value that is not a number, two cells of one
  satellite and signal in an epoch;
- what the files cannot hold: a satellite number that is not 1 to 99, a value too wide
  for its field, a marker name too long; and a file that cannot be read or written.

A second log without its header whose epochs begin later than the first one's end is not
told from the first.
"""

import argparse
import itertools
import os
import sys
from math import isfinite

import numpy as np
from pyrx.ephemeris import Ionosphere
from pyrx.gpstime import WEEK_S
from pyrx.lnav import IONO_PAGE_SV_ID, assemble_ephemerides_with_tow, decode_subframe
from pyrx.observations import Observations
from pyrx.rinex import write_rinex_nav, write_rinex_observations
from pyrx.signalspec import SIGNALS

from fpgamodel import obslog

ORDER = ("L1CA", "L5", "E1", "E5A")  # the columns of the file, of the signals the log has
WEEK_MS = 1000 * WEEK_S


def weeks(epochs) -> list[int]:
    """The week of each epoch: its own, or the one the nearest epoch that names a week
    gives it, the next one before the last one. ValueError when none names one."""
    named = [i for i, e in enumerate(epochs) if e.week is not None]
    if not named:
        raise ValueError("the log names no week")
    out = []
    for i, e in enumerate(epochs):
        if e.week is not None:
            out.append(e.week)
            continue
        other = epochs[next((k for k in named if k > i), named[-1])]
        # less than half a week apart: across the week's end the week before or after
        out.append(other.week + round((other.ms - e.ms) / WEEK_MS))
    return out


def observations(epochs) -> list[Observations]:
    """The log's epochs as pyrx's writer takes them. ValueError for a cell the file cannot
    hold or no receiver logs: a satellite number that is not 1 to 99, a value that is not
    a number, a second cell of one satellite and signal in its epoch."""
    names = {c.signal for e in epochs for c in e.cells}
    signals = tuple(SIGNALS[name].rinex for name in ORDER if name in names)
    out = []
    for e, week in zip(epochs, weeks(epochs), strict=True):
        for c in e.cells:
            if not 1 <= c.prn <= 99:
                raise ValueError(f"epoch {e.seq}: a satellite number of {c.prn}")
            given = (c.pseudorange, c.doppler, c.cn0, *(() if c.phase is None else (c.phase,)))
            if not all(isfinite(v) for v in given):
                raise ValueError(
                    f"epoch {e.seq}: {c.system}{c.prn:02d} {c.signal} has a value that is not a number"
                )
        sats = tuple(sorted({f"{c.system}{c.prn:02d}" for c in e.cells}))
        values = np.full((4, len(sats), len(signals)), np.nan)
        lli = np.zeros((len(sats), len(signals)), dtype=int)
        filled = set()
        for c in e.cells:
            i, j = sats.index(f"{c.system}{c.prn:02d}"), signals.index(SIGNALS[c.signal].rinex)
            if (i, j) in filled:
                raise ValueError(f"epoch {e.seq}: two cells of {sats[i]} {c.signal}")
            filled.add((i, j))
            values[:, i, j] = (
                c.pseudorange,
                np.nan if c.phase is None else c.phase,
                c.doppler,
                c.cn0,
            )
            lli[i, j] = c.lli
        out.append(Observations(week, e.ms / 1000.0, sats, signals, *values, lli))
    return out


def navigation(blocks):
    """The data sets the blocks complete as (ephemeris, time of week of its subframe 1),
    satellites ascending and a satellite's sets in their order, and the ionosphere
    parameters of the last block that carries them."""
    subframes, iono = {}, None
    for _, b in blocks:
        sf = decode_subframe(b.bits, b.d29, b.d30, b.prn)
        subframes.setdefault(b.prn, []).append(sf)
        if sf.sf_id == 4 and sf.fields.get("page_sv_id") == IONO_PAGE_SV_ID:
            f = sf.fields
            iono = Ionosphere(
                tuple(f[f"alpha{i}"] for i in range(4)), tuple(f[f"beta{i}"] for i in range(4))
            )
    sets = [
        pair for prn in sorted(subframes) for pair in assemble_ephemerides_with_tow(subframes[prn])
    ]
    return sets, iono


def write_files(args, written, sets, iono) -> bool:
    """The two files, each written under its name with .part behind it and renamed when
    both are whole; without a data set no navigation file, and one that is there from
    before is removed (True then). When a step fails nothing of this run is left."""
    parts = {args.obs: f"{args.obs}.part"} | ({args.nav: f"{args.nav}.part"} if sets else {})
    done = []
    try:
        write_rinex_observations(parts[args.obs], written, args.marker)
        if sets:
            ephs, tows = zip(*sets, strict=True)
            write_rinex_nav(parts[args.nav], list(ephs), list(tows), iono)
        for path, part in parts.items():
            os.replace(part, path)
            done.append(path)
        removed = not sets and os.path.exists(args.nav)
        if removed:
            os.remove(args.nav)
    except BaseException:
        for path in (*parts.values(), *done):
            if os.path.exists(path):
                os.remove(path)
        raise
    return removed


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Write RINEX observation and navigation files from a receiver's log.",
        epilog="A log that completes no data set has no navigation file: a file at the --nav "
        "path is then removed. Exit status 2, and nothing written or removed, for a log that "
        "is refused.",
    )
    p.add_argument("log", help="the log, or a console capture that holds it")
    p.add_argument("--obs", required=True, help="the observation file to write")
    p.add_argument("--nav", required=True, help="the navigation file to write")
    p.add_argument("--marker", default="PURPLE", help="the observation file's marker name")
    args = p.parse_args(argv)
    try:
        with open(args.log, "rb") as f:
            data = f.read()
        records, _, dropped = obslog.parse(data)
        for offset, reason, count in dropped:
            print(f"{args.log}: offset {offset}: {reason}, {count} bytes dropped", file=sys.stderr)
        if not records:
            raise ValueError("no whole record")
        if obslog.header(records) is None:
            raise ValueError("a log with no header")
        logs = sum(kind == obslog.REC_HEADER for kind, _ in records)
        if logs > 1:  # their epochs would follow each other in one file
            raise ValueError(f"{logs} logs in one file, a header at the head of each")
        if records[0][0] != obslog.REC_HEADER:
            raise ValueError("a record before the log's header: the end of another log")
        epochs = obslog.epochs(records)
        if any(b.sample <= a.sample for a, b in itertools.pairwise(epochs)):
            raise ValueError("an epoch that is not after the one before it: more than one log")
        written = observations(epochs)
        sets, iono = navigation(obslog.blocks(records))
        removed = write_files(args, written, sets, iono)
    except (ValueError, OSError) as e:
        print(f"{args.log}: {e}", file=sys.stderr)
        return 2
    undated = sum(e.week is None for e in epochs)
    print(f"EPOCHS {len(epochs)}, {undated} of them logged without a week")
    if sets:
        print(f"DATA SETS {len(sets)}")
    else:
        print(
            "no data set in the log: no navigation file"
            + removed * f" (the one at {args.nav} is removed)"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
