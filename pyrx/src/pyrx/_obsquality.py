"""Quality marks of the observations: the data polarity and the loss-of-lock bits a
subframe sequence earns, fades from the carrier loop's integrator hold, a pilot's coasted
sums and sums near the wrap, windows without phase lock, and where they leave the half
cycle open. `pyrx.observables` holds the account of the rules and re-exports every name
here."""

import numpy as np

from pyrx.bitsync import EPOCHS_PER_BIT
from pyrx.codes import CA_PERIOD
from pyrx.lnav import SUBFRAME_BITS
from pyrx.navdecode import LnavResult
from pyrx.tracking import PLI_LOCKED, T_PILOT_COH, TrackResult

SUBFRAME_EPOCHS = SUBFRAME_BITS * EPOCHS_PER_BIT
FADE_SLIP = 0.050  # s of integrator hold within FADE_SPAN after which a phase is flagged
FADE_SPAN = 0.5  # s
LLI_SLIP = 1  # RINEX loss-of-lock indicator bits
LLI_HALF_CYCLE = 2
# epochs from the one completing a pilot's coasted sum to the one completing the next sum,
# whose update is in the phases after it
COAST_RETURN = round(T_PILOT_COH / CA_PERIOD)
# cycles: a pilot's coherent sum whose phase against the NCO is this large or larger is near
# the wrap of the four-quadrant discriminator at half a cycle, 0.15 cycle from it at most.
# The whole-cycle slips of the car-roof captures passed sums of 0.41 to 0.46 cycle; a steady
# signal has none over 0.35 down to 24 dB-Hz
NEAR_WRAP = 0.35


def _carrier_state(ln: LnavResult, polarity, k: int, last_k: int) -> tuple[bool, int]:
    """Data polarity in effect at epoch k and the loss-of-lock bits it earns.

    The polarity is that of the latest subframe begun at or before k (frame sync's
    before the first). A subframe of the other polarity means the Costas loop
    slipped half a cycle somewhere between the end of the previous subframe and
    the start of that one: the epochs in between may be half a cycle off, and the
    first observation after any such change since the channel's previous
    observation (at epoch `last_k`, -1 for none) is a slip.
    """
    starts, flipped = polarity
    j = int(np.searchsorted(starts, k, side="right")) - 1
    if j < 0:
        return bool(ln.stream.inverted), LLI_HALF_CYCLE
    lli = 0
    if j + 1 < len(starts) and flipped[j + 1] != flipped[j] and k >= starts[j] + SUBFRAME_EPOCHS:
        lli |= LLI_HALF_CYCLE
    if last_k >= 0:
        j_prev = int(np.searchsorted(starts, last_k, side="right")) - 1
        before = flipped[j_prev] if j_prev >= 0 else False
        if np.any(flipped[j_prev + 1 : j + 1] != before):
            lli |= LLI_SLIP
    return bool(ln.stream.inverted) != bool(flipped[j]), lli


def _faded(tr: TrackResult) -> np.ndarray | None:
    """Per epoch, whether the carrier loop's integrator was held for FADE_SLIP or more of the
    FADE_SPAN ending with it; None for a track without the record."""
    if tr.held is None:
        return None
    count = np.cumsum(tr.held)
    span = round(FADE_SPAN / CA_PERIOD)
    count[span:] -= count[:-span].copy()
    return count >= round(FADE_SLIP / CA_PERIOD)


def _coasting(tr: TrackResult) -> np.ndarray | None:
    """Per epoch of a pilot, whether a coasted sum completed at it or within the
    COAST_RETURN epochs before it, so that its phase may not hold the loop's return yet;
    None for a track without the record."""
    if tr.held is None:
        return None
    count = np.cumsum(tr.held)
    count[COAST_RETURN + 1 :] -= count[: -COAST_RETURN - 1].copy()
    return count > 0


def _near_wrap(tr: TrackResult) -> np.ndarray:
    """Per epoch of a pilot, whether it completes a coherent sum the loop took whose phase
    against the NCO is NEAR_WRAP or more in size. Up to the epoch of the secondary sync the
    record holds other discriminators, and a sum the loop coasted on has no phase."""
    marks = np.zeros(len(tr.t), dtype=bool)
    if tr.sec_sync is not None:
        sums = tr.carrier_error[tr.sec_sync + 1 :]
        marks[tr.sec_sync + 1 :] = np.abs(sums) >= NEAR_WRAP
    return marks


def _fades(tr: TrackResult, faded: np.ndarray | None) -> list[tuple[int, int, int]]:
    """The fades of a track as (first held, last held, last flagged) epochs: every run of
    epochs its fade mask `faded` (`_faded`) marks, begun at the first held epoch of the span
    that made it. A slip in a fade lies between its first and last held epoch; the flag
    outlasts the hold."""
    if faded is None or not faded.any():
        return []
    edges = np.flatnonzero(np.diff(np.concatenate(([False], faded, [False]))))
    span = round(FADE_SPAN / CA_PERIOD)
    out = []
    for a, b in zip(edges[::2], edges[1::2] - 1, strict=True):
        lo = max(int(a) - span + 1, 0)
        held = lo + np.flatnonzero(tr.held[lo : b + 1])
        out.append((int(held[0]), int(held[-1]), int(b)))
    return out


def _unlocked(tr: TrackResult) -> tuple[list[tuple[int, int, int]], np.ndarray]:
    """The runs of epochs whose window is not phase-locked, in the form of `_fades` (first,
    last, last), and the epochs themselves: the Costas loop that locks again after one has
    settled on either half cycle, as after a fade."""
    off = tr.phase_lock < PLI_LOCKED  # a window not yet judged (nan) is not one
    edges = np.flatnonzero(np.diff(np.concatenate(([False], off, [False]))))
    return [(int(a), int(b), int(b)) for a, b in zip(edges[::2], edges[1::2] - 1, strict=True)], off


def _half_cycle_open(tr: TrackResult, polarity, faded: np.ndarray | None) -> np.ndarray:
    """Per epoch, whether fades and windows without phase lock leave the half cycle of its
    phase open. `faded` is the track's fade mask (`_faded`), which the slip flag reads too.
    A track without the hold record has no fades; its windows count.

    A slip of half a cycle in a fade shows as a subframe of the other polarity, which
    `_carrier_state` reads. Two such slips between two decoded subframes do not: the
    polarity is back where it was, and the phases between the slips are half a cycle off.
    So where fades lie between the end of one subframe and the start of the next of the
    same polarity, the half cycle is open from the epoch after the first held epoch of the
    first fade (a held epoch counts for the phases after its own) to the latest end of
    those fades' flags (one long fade can hold both slips); and from a fade
    after the last subframe to the end of the track, for nothing decoded after it says
    where the loop settled. A subframe that decoded held its polarity throughout, so a
    fade whose held epochs all lie under decoded subframes is a slip of whole cycles at
    most. A run of windows without phase lock is the same kind of event with nothing held:
    its phases are withheld, and the first one after it is half a cycle either way from
    the last one before.
    """
    starts, flipped = polarity
    is_open = np.zeros(len(tr.t), dtype=bool)
    runs, off = _unlocked(tr)
    events = [(f, tr.held) for f in _fades(tr, faded)] + [(u, off) for u in runs]
    events.sort(key=lambda event: event[0])
    for j in range(len(starts)):
        lo = starts[j] + SUBFRAME_EPOCHS  # the first epoch after subframe j
        last = j + 1 == len(starts)
        hi = len(tr.t) if last else starts[j + 1]
        # the events with a held or unlocked epoch in the gap, which is empty between
        # subframes decoded back to back
        between = [f for f, at in events if at[max(f[0], lo) : min(f[1] + 1, hi)].any()]
        if last and between:
            is_open[between[0][0] + 1 :] = True
        elif not last and flipped[j + 1] == flipped[j] and between:
            is_open[between[0][0] + 1 : max(f[2] for f in between) + 1] = True
    return is_open
