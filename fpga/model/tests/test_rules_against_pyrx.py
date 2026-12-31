"""Rules against rules: the rules of a receiver that runs (`fpgamodel.obs`), driven by
`pyrx`'s own reference tracks, against the observations `pyrx`'s builder makes of the same
tracks, cell by cell (satellite, signal, epoch) on both sets and both grids.

Where both give a value it is the same one: phase, Doppler and C/N0 bit for bit, the
pseudorange within the rounding of `pyrx`'s time of the week in seconds. Where they
differ in what they give, the cell falls in a named class, and the count of each class is
pinned:

- `before`: `pyrx` gives an observation before the receiver's clock is set or the slot has
  its time (it carries a time back to a track's first epochs). The receiver is asked at
  every such strobe which of the two it lacked, and a cell it withheld with both is no
  cell of this class;
- `window-start`, `window-shift`, `window-tail`: `pyrx` judges an epoch by the lock window
  it lies in, the receiver by the last one that closed (none has in a track's first
  second; the last window of a track never closes for `pyrx`);
- `half-cycle`: the receiver withholds an L1 phase whose half cycle is open, where `pyrx`
  gives it with bit 1 or, knowing the subframes to come, as it is; and the slip bit that
  the two then put on different phases;
- `fade-flag`: both give an L1 phase and only `pyrx`'s carries the slip bit, its fade flag
  having been up since its phase before. The flag stays up for as long as the last 500
  epochs hold 50 held ones; the receiver's event is the fade's held dumps, and its bit is
  on the first phase after them;
- `first-phase`: the receiver's first phase of a slot carries the bit, `pyrx`'s first
  came earlier;
- `other`, which is empty.

A cell is of a class only when it has the shape the class's rule gives it: in a window
class each side gives the phase by its own window and by nothing else, and in `half-cycle`
the receiver's cell without a phase says so. The recordings have cells of `before`,
`window-tail` and `first-phase` in every session that has a second window, of `half-cycle`
and `fade-flag` on the drive at 100 ms alone, and none of `window-start` or
`window-shift`, which cells made by hand hold.
"""

from collections import Counter
from functools import cache
from typing import ClassVar

import freeze_set
import numpy as np
import pytest
import record_sessions
from pyrx._obsquality import _faded
from pyrx.gpstime import C_LIGHT
from pyrx.observables import PLI_LOCKED, code_starts

from fpgamodel import session
from fpgamodel.obs import CAUSE_FIRST, LLI_HALF_CYCLE, LLI_SLIP, WEEK_MS, Clock, Receiver

pytestmark = pytest.mark.needs_captures

P = record_sessions.P
WINDOW = session.WINDOW_DUMPS

# Per session and signal: the cells and the phases the rules give, the cells that are the
# same on both sides, and the classes of those that are not
TABLE = {
    "parked-1s": {
        "L1CA": {"cells": 126, "phases": 126, "same": 119, "before": 70, "first-phase": 7},
        "L5": {"cells": 72, "phases": 72, "same": 68, "before": 40, "first-phase": 4},
        "E5A": {"cells": 126, "phases": 126, "same": 119, "before": 70, "first-phase": 7},
    },
    "parked-100ms": {
        "L1CA": {"cells": 1302, "phases": 1302, "same": 1274, "before": 714, "window-tail": 21, "first-phase": 7},
        "L5": {"cells": 744, "phases": 744, "same": 728, "before": 408, "window-tail": 12, "first-phase": 4},
        "E5A": {"cells": 1302, "phases": 1302, "same": 1274, "before": 713, "window-tail": 21, "first-phase": 7},
    },
    "drive-1s": {
        "L1CA": {"cells": 152, "phases": 152, "same": 145, "before": 80, "window-tail": 4, "first-phase": 3},
        "L5": {"cells": 79, "phases": 79, "same": 75, "before": 37, "window-tail": 2, "first-phase": 2},
        "E5A": {"cells": 280, "phases": 280, "same": 267, "before": 126, "window-tail": 6, "first-phase": 7},
    },
    "drive-100ms": {
        "L1CA": {"cells": 1552, "phases": 1542, "same": 1496, "before": 788, "half-cycle": 11, "fade-flag": 2, "window-tail": 40, "first-phase": 3},
        "L5": {"cells": 806, "phases": 806, "same": 784, "before": 364, "window-tail": 20, "first-phase": 2},
        "E5A": {"cells": 2863, "phases": 2863, "same": 2796, "before": 1232, "window-tail": 60, "first-phase": 7},
    },
}  # fmt: skip
# Of the cells of `before`, those at a strobe where the clock was set and the slot had not
# its time; every other one came before the clock
UNTIMED = {"drive-1s": {"L1CA": 8, "L5": 1}, "drive-100ms": {"L1CA": 84, "L5": 12}}


class Watched(Receiver):
    """A receiver that notes, for every strobe on a whole millisecond and every slot the
    strobe holds, what the slot lacked for a cell once the strobe was taken: "clock" (the
    clock is not set), "time" (an L1 slot that no tag has reached, a pilot that has had no
    time) or "" (neither)."""

    by: ClassVar[Clock | None] = None  # the clock that names the strobes: the header's
    lacked: ClassVar[dict] = {}  # (slot, ms of the week) to what it lacked

    def strobe(self, seq, sample, sampled, late=False):
        out = super().strobe(seq, sample, sampled, late)
        ms, part = self.by.at(sample)
        if part == 0:
            for slot, sm in sampled.items():
                x = self.slots[slot]
                if self.clock is None:
                    lacks = "clock"
                elif x.signal == "L1CA":
                    lacks = "" if x.rules.state(sm.n).tags else "time"
                else:
                    lacks = "" if x.was_named else "time"
                self.lacked[slot, ms % WEEK_MS] = lacks
        return out


def classify(
    a,
    c,
    lock: np.ndarray,
    k: int,
    earlier_differs: bool,
    started: bool,
    flag: bool = False,
    lacks: str | None = "clock",
) -> str:
    """The class of a cell the two sides do not give alike. `a` is `pyrx`'s (pseudorange,
    phase, Doppler, C/N0, indicator) or None, `c` the rules' cell or None, `lock` the
    track's lock value by epoch, `k` the epoch under way; `earlier_differs` says that
    the phases before this one were not given at the same epochs, `started` that the
    rules have given a cell of this slot before, `flag` that `pyrx`'s fade flag was up at
    an epoch from its phase before to this one, `lacks` what the receiver's slot lacked
    at the strobe (`Watched`; None when no strobe held the slot)."""
    if a is None or (c is None and started):
        return "other"
    if c is None:
        return "before" if lacks else "other"
    closed = k // WINDOW * WINDOW - 1  # the last epoch of the last window that has closed
    in_window = bool(lock[k] >= PLI_LOCKED)
    by_closed = closed >= 0 and bool(lock[closed] >= PLI_LOCKED)
    a_phase, a_lli = not np.isnan(a[1]), int(a[4])
    if in_window != by_closed:
        # each side gives the phase by its own window, and by nothing else
        if a_phase != in_window or (c.phase is not None) != by_closed:
            return "other"
        if closed < 0:
            return "window-start"
        return "window-tail" if np.isnan(lock[k]) else "window-shift"
    if c.lli & LLI_HALF_CYCLE:
        # the receiver withholds the phase and says so, where `pyrx` gives it
        return "half-cycle" if c.phase is None and a_phase else "other"
    if a_lli & LLI_HALF_CYCLE:
        return "other" if c.phase is not None else "half-cycle"
    if a_phase and c.phase is not None and (a_lli ^ c.lli) == LLI_SLIP:
        if c.causes == CAUSE_FIRST:
            return "first-phase"
        if earlier_differs:
            return "half-cycle"
        if flag and c.lli == 0:
            return "fade-flag"
    return "other"


@cache
def compared(name: str):
    """(The counts by signal, the cells in `other`, the largest pseudorange difference in
    units of the rounding of `pyrx`'s time, the header and the epochs, the cells of
    `before` whose slot lacked its time alone by signal) of a session's comparison."""
    set_name, grid = record_sessions.parse(name)
    rx0_ms, cells = record_sessions.baseline_cells(name)
    tracks = record_sessions.frozen_tracks(set_name)
    first = freeze_set.first_sample(set_name) + grid * P
    header = record_sessions.header_of(name, rx0_ms + first // P, first, {})
    Watched.by, Watched.lacked = header.clock, {}
    real, session.Receiver = session.Receiver, Watched
    try:
        epochs = session.from_tracks(header, tracks)
    finally:
        session.Receiver = real
    lacked, slot_of = Watched.lacked, {t: slot for slot, (t, _) in enumerate(header.tracks)}
    untimed = Counter()
    mine = {}
    for e in epochs:
        for c in e.cells:
            mine[f"{c.system}{c.prn:02d}", record_sessions.RINEX[c.signal], e.ms] = c
    counts, other, worst = {}, [], 0.0
    rx0, interval = rx0_ms / 1000, grid / 1000
    for track, tr in tracks.items():
        signal = tr.signal
        sat, code = f"{'E' if signal == 'E5A' else 'G'}{tr.prn:02d}", record_sessions.RINEX[signal]
        count = counts.setdefault(signal, Counter())
        starts = code_starts(tr)
        a_last = c_last = None  # the epoch of each side's last phase
        faded = _faded(tr) if signal == "L1CA" else None
        a_last_k = 0  # the epoch number of pyrx's last phase
        started = False
        times = sorted(ms for s, g, ms in set(cells) | set(mine) if (s, g) == (sat, code))
        for ms in times:
            a, c = cells.get((sat, code, ms)), mine.get((sat, code, ms))
            k = int(np.searchsorted(starts, (ms // grid) * interval - rx0, side="right")) - 1
            if c is not None:
                count["cells"] += 1
                count["phases"] += c.phase is not None
            if a is not None and c is not None:
                # what both give is the same value
                assert (a[2], a[3]) == (c.doppler, c.cn0), (track, ms)
                unit = float(np.spacing(ms / 1000)) * C_LIGHT
                worst = max(worst, abs(a[0] - c.pseudorange) / unit)
                if c.phase is not None and not np.isnan(a[1]):
                    assert a[1] == c.phase, (track, ms)
            same = (
                a is not None
                and c is not None
                and (c.phase is not None) == (not np.isnan(a[1]))
                and int(a[4]) == c.lli
            )
            if same:
                count["same"] += 1
            else:
                flag = faded is not None and bool(faded[a_last_k:k].any())
                lacks = lacked.get((slot_of[track], ms))
                kind = classify(a, c, tr.phase_lock, k, a_last != c_last, started, flag, lacks)
                count[kind] += 1
                untimed[signal] += kind == "before" and lacks == "time"
                if kind == "other":
                    other.append((track, ms, a, c))
            if a is not None and not np.isnan(a[1]):
                a_last, a_last_k = ms, k
            if c is not None and c.phase is not None:
                c_last = ms
            started = started or c is not None
    return counts, other, worst, (header, epochs), +untimed


@pytest.mark.parametrize("name", record_sessions.NAMES)
def test_every_cell_is_the_same_or_of_a_named_class(captures, name):
    counts, other, worst, _, untimed = compared(name)
    for signal, count in counts.items():
        print(f"{name} {signal}: " + ", ".join(f"{k} {v}" for k, v in sorted(count.items())))
    print(f"{name}: pseudoranges apart by at most {worst:.2f} roundings of pyrx's time")
    assert other == []
    assert {signal: dict(count) for signal, count in counts.items()} == TABLE[name]
    assert dict(untimed) == UNTIMED.get(name, {})
    assert worst <= 3.0


@pytest.mark.parametrize("name", record_sessions.NAMES)
def test_the_clock_the_rules_set_is_pyrx_s(captures, name):
    # every epoch's time is the header's clock at its strobe, and the header's is pyrx's
    # (`compared` makes the header from `pyrx`'s clock at sample 0)
    header, epochs = compared(name)[3]
    assert epochs and all(e.ms == header.clock.at(e.sample)[0] % WEEK_MS for e in epochs)
    assert all(e.ms % header.grid_ms == 0 for e in epochs)


def test_the_classes_by_made_cells():
    lock = np.r_[np.full(1000, 0.9), np.full(1000, 0.1), np.full(1000, 0.9), np.full(500, np.nan)]

    class Cell:
        def __init__(self, phase, lli, causes=0):
            self.phase, self.lli, self.causes = phase, lli, causes

    given, held = (1.0, 2.0, 3.0, 4.0, 0), (1.0, np.nan, 3.0, 4.0, 1)
    assert classify(given, None, lock, 500, False, False) == "before"
    assert classify(given, None, lock, 500, False, False, lacks="time") == "before"
    # withheld with the clock set and the slot's time there, or at no strobe: no class
    assert classify(given, None, lock, 500, False, False, lacks="") == "other"
    assert classify(given, None, lock, 500, False, False, lacks=None) == "other"
    assert classify(given, None, lock, 500, False, True) == "other"
    assert classify(None, Cell(2.0, 0), lock, 500, False, False) == "other"
    assert classify(given, Cell(None, 0), lock, 500, False, False) == "window-start"
    assert classify(held, Cell(2.0, 0), lock, 1500, False, False) == "window-shift"
    assert classify(given, Cell(None, 0), lock, 2500, False, False) == "window-shift"
    assert classify(held, Cell(2.0, 0), lock, 3200, False, False) == "window-tail"
    # in a window class each side gives its phase by its own window: not both, not
    # neither, not the other way about
    assert classify(given, Cell(2.0, 0), lock, 500, False, False) == "other"
    assert classify(held, Cell(None, 0), lock, 1500, False, False) == "other"
    assert classify(given, Cell(None, 0), lock, 1500, False, False) == "other"
    assert classify(given, Cell(2.0, LLI_SLIP), lock, 3200, False, False) == "other"
    lock[:] = 0.9
    assert classify(given, Cell(None, LLI_HALF_CYCLE), lock, 1500, False, False) == "half-cycle"
    # the half-cycle bit on a phase that is given, or where `pyrx` gives none: no class
    assert classify(given, Cell(2.0, LLI_HALF_CYCLE), lock, 1500, False, False) == "other"
    assert classify(held, Cell(None, LLI_HALF_CYCLE), lock, 1500, False, False) == "other"
    assert (
        classify((1.0, np.nan, 3.0, 4.0, 2), Cell(None, 0), lock, 1500, False, False)
        == "half-cycle"
    )
    assert classify((1.0, 2.0, 3.0, 4.0, 2), Cell(2.0, 0), lock, 1500, False, False) == "other"
    assert (
        classify(given, Cell(2.0, LLI_SLIP, CAUSE_FIRST), lock, 1500, False, False) == "first-phase"
    )
    assert classify(given, Cell(2.0, LLI_SLIP, 4), lock, 1500, True, False) == "half-cycle"
    assert classify(given, Cell(2.0, LLI_SLIP, 4), lock, 1500, False, False) == "other"
    slipped = (1.0, 2.0, 3.0, 4.0, 1)
    assert classify(slipped, Cell(2.0, 0), lock, 1500, False, False, True) == "fade-flag"
    assert classify(slipped, Cell(2.0, 0), lock, 1500, False, False, False) == "other"
    assert classify(given, Cell(2.0, LLI_SLIP, 4), lock, 1500, False, False, True) == "other"
    assert classify(given, Cell(None, 0), lock, 1500, False, False) == "other"
