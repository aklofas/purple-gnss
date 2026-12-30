"""log2rinex.py LOG --obs OUT.obs --nav OUT.nav [--marker NAME]: the RINEX observation
and navigation files of a receiver's log.

LOG is a log file or a console capture with the program's text lines between the records
(fpgamodel.obslog has the format). The observation file holds every epoch of the log,
written by pyrx's writer: a satellite's pseudorange, phase, Doppler and C/N0 on each of its
signals, the phase left blank where the receiver gave none, the receiver's two indicator
bits after it. An epoch logged before the week was known is written in the week the next
record names (the clock is not moved between them), and in the week of the last one
before it where none follows. The navigation file holds the GPS data sets the log's
decoded blocks complete, satellites ascending, and the ionosphere parameters the log has
last; it is not written when the blocks complete none.

Frames the capture has damaged or cut short are left out and named on the error output
with their offsets. Exit status 2, with one line that says why, for a capture without a
whole record, a log without a header or of another format, a log that names no week,
and a file of more than one log: a second header, or an epoch whose sample count is not
past the one before it. A second log without its header whose epochs begin later than
the first one's end is not told from the first.
"""

import argparse
import itertools
import sys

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
    """The log's epochs as pyrx's writer takes them."""
    names = {c.signal for e in epochs for c in e.cells}
    signals = tuple(SIGNALS[name].rinex for name in ORDER if name in names)
    out = []
    for e, week in zip(epochs, weeks(epochs), strict=True):
        sats = tuple(sorted({f"{c.system}{c.prn:02d}" for c in e.cells}))
        values = np.full((4, len(sats), len(signals)), np.nan)
        lli = np.zeros((len(sats), len(signals)), dtype=int)
        for c in e.cells:
            i, j = sats.index(f"{c.system}{c.prn:02d}"), signals.index(SIGNALS[c.signal].rinex)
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


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Write RINEX observation and navigation files from a receiver's log."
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
        if not records:
            raise ValueError("no whole record")
        if obslog.header(records) is None:
            raise ValueError("a log with no header")
        logs = sum(kind == obslog.REC_HEADER for kind, _ in records)
        if logs > 1:  # their epochs would follow each other in one file
            raise ValueError(f"{logs} logs in one file, a header at the head of each")
        epochs = obslog.epochs(records)
        if any(b.sample <= a.sample for a, b in itertools.pairwise(epochs)):
            raise ValueError("an epoch that is not after the one before it: more than one log")
        written = observations(epochs)
    except (ValueError, OSError) as e:
        print(f"{args.log}: {e}", file=sys.stderr)
        return 2
    for offset, reason in dropped:
        left = f", {len(data) - offset} bytes left" if reason == "cut short" else ""
        print(f"{args.log}: offset {offset}: {reason}{left}", file=sys.stderr)
    write_rinex_observations(args.obs, written, args.marker)
    undated = sum(e.week is None for e in epochs)
    print(f"EPOCHS {len(epochs)}, {undated} of them logged without a week")
    sets, iono = navigation(obslog.blocks(records))
    if sets:
        ephs, tows = zip(*sets, strict=True)
        write_rinex_nav(args.nav, list(ephs), list(tows), iono)
        print(f"DATA SETS {len(sets)}")
    else:
        print("no data set in the log: no navigation file")
    return 0


if __name__ == "__main__":
    sys.exit(main())
