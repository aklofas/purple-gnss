"""Bit and frame synchronization of a tracked GPS L1 C/A channel.

Bit sync finds which of the 20 one-millisecond epochs in a 20 ms data bit
carries the bit edge, by counting prompt sign changes at each epoch phase:
noise flips the prompt sign at any phase, data bits only at the edge phase,
so the edge phase is accepted when its count stands out against the others.
The counts are judged over 2 s windows: a window is clear when one phase
stands out in it, the edge phase is the one with the most edges over all clear
windows together, and the bits start at the first clear window whose own
strongest phase it is. So a weak stretch later (a satellite setting) does not
undo a clear one before it, but clear windows that disagree can leave no phase
at all. The bits run on to the end of the data, where parity sorts them.
Frame sync then looks for the TLM preamble
repeating one subframe later with
consistent parity, subframe ID and TOW, and decodes every parity-clean
subframe from there on. Received polarity is unknown until the preamble is
matched, so both polarities are tried.
"""

from dataclasses import dataclass, replace

import numpy as np

from pyrx.gpstime import WEEK_S
from pyrx.lnav import (
    PREAMBLE,
    SUBFRAME_BITS,
    SUBFRAME_S,
    WORD_BITS,
    Subframe,
    decode_how,
    decode_subframe,
)

EPOCHS_PER_BIT = 20
TOW_COUNTS = WEEK_S // SUBFRAME_S  # the HOW count wraps to 0 at the week boundary
SYNC_WINDOW = 2000  # epochs over which the edge phase must stand out
MIN_EDGE_CONTRAST = 3.0  # winning phase count over the mean count of the other phases
MIN_EDGES = 5


@dataclass
class BitStream:
    """50 bps bits recovered from prompt correlations.

    bits: 0/1 as received (1 where the 20 ms prompt I sum is negative); the
        polarity is resolved later by frame sync.
    epoch: tracking epoch index of each bit's first millisecond.
    phase: epoch index modulo 20 of the bit edges, counted from the start of
        the slice given to `bit_sync` (`epoch[0]` is the first absolute one).
    score: fraction of the sign changes in the windows that synced that fell
        on that phase.
    inverted: set by frame sync: True when the received bits had to be
        complemented to match the preamble, None until a frame start is found.
    """

    bits: np.ndarray
    epoch: np.ndarray
    phase: int
    score: float
    inverted: bool | None = None


def window_clear(counts: np.ndarray) -> bool:
    """Whether one phase stands out in a window's sign changes, counted per epoch phase:
    its count is at least `MIN_EDGES` and at least `MIN_EDGE_CONTRAST` times the mean count
    of the other phases."""
    peak = counts.max()
    others = (counts.sum() - peak) / (EPOCHS_PER_BIT - 1)
    return bool(peak >= MIN_EDGES and peak >= MIN_EDGE_CONTRAST * others)


def bit_sync(prompt_i: np.ndarray, start_epoch: int) -> BitStream | None:
    """Bits from per-epoch prompt I starting at epoch `start_epoch`.

    The edge phase is the one with the most sign changes over all 2 s windows in which
    one phase stands out (the last window takes the remainder of the data). The bits
    start at the first of those windows whose own strongest phase it is and run to the
    end of the data. None when no window is clear, or when none of the clear windows has
    the winning phase as its own.
    """
    p = np.asarray(prompt_i, dtype=np.float64)
    if len(p) < 2 * EPOCHS_PER_BIT:
        return None
    s = np.sign(p)
    # epoch index where the sign is opposite to the last; a prompt of zero has no sign
    edges = np.nonzero(s[1:] * s[:-1] < 0)[0] + 1
    n_win = max(1, len(p) // SYNC_WINDOW)  # the last window takes the remainder
    counts = np.zeros((n_win, EPOCHS_PER_BIT), dtype=int)
    np.add.at(counts, (np.minimum(edges // SYNC_WINDOW, n_win - 1), edges % EPOCHS_PER_BIT), 1)
    clear = np.array([window_clear(window) for window in counts])
    if not clear.any():
        return None
    phase = int(counts[clear].sum(axis=0).argmax())
    clear &= counts.argmax(axis=1) == phase  # a window synced on another phase did not sync
    if not clear.any():
        return None
    total = counts[clear].sum(axis=0)
    score = total[phase] / total.sum()
    first = int(clear.argmax()) * SYNC_WINDOW
    start = first + (phase - first) % EPOCHS_PER_BIT
    n_bits = (len(p) - start) // EPOCHS_PER_BIT
    sums = p[start : start + n_bits * EPOCHS_PER_BIT].reshape(n_bits, EPOCHS_PER_BIT).sum(axis=1)
    epoch = start_epoch + start + EPOCHS_PER_BIT * np.arange(n_bits)
    return BitStream((sums < 0).astype(np.uint8), epoch, phase, float(score))


def _preamble_at(b: np.ndarray, p: int) -> bool:
    return bool(np.array_equal(b[p : p + len(PREAMBLE)], PREAMBLE))


def header_pair(b: np.ndarray, p: int) -> tuple[int, int, int, int] | None:
    """A subframe start at bit `p` of `b`, verified in the polarity of `b`, as (D29*, D30*,
    TOW count, subframe ID): the two bits before it, which the parity of its first word
    chains from (zeros where `b` does not hold them), and what its HOW says. None unless
    the preamble stands there and one subframe later, the TLM and HOW words of both pass
    parity, the ID is valid, the TOW count is one of a week's (a HOW has room for more)
    and the second is the first plus one, and where `b` does not hold the second TLM and
    HOW in full."""
    q = p + SUBFRAME_BITS
    if p < 0 or q + 2 * WORD_BITS > len(b):
        return None
    if not (_preamble_at(b, p) and _preamble_at(b, q)):
        return None
    d29, d30 = (int(b[p - 2]), int(b[p - 1])) if p >= 2 else (0, 0)
    how = decode_how(b[p : p + 30], b[p + 30 : p + 60], d29, d30)
    how_next = decode_how(b[q : q + 30], b[q + 30 : q + 60], int(b[q - 2]), int(b[q - 1]))
    if how is None or how_next is None:
        return None
    if not 1 <= how[1] <= 5 or how[0] >= TOW_COUNTS:
        return None
    if how_next[0] != (how[0] + 1) % TOW_COUNTS:
        return None
    return d29, d30, how[0], how[1]


def decode_block(b, p: int, d29: int, d30: int, prn: int, count: int) -> Subframe | None:
    """The subframe in the 300 bits of `b` from bit `p`, whose first word's parity chains
    from `d29` and `d30`; None when `decode_subframe` refuses the block, when its TOW count
    is not `count`, the one its place in the sequence requires, and where `b` does not hold
    the block in full."""
    if p < 0 or p + SUBFRAME_BITS > len(b):
        return None
    sf = decode_subframe(b[p : p + SUBFRAME_BITS], d29, d30, prn)
    if sf is None:
        return None
    # parity is a weak code: a block can pass it with a changed count. The count itself is
    # compared, not its time: a HOW can hold a count past the week's last, which names
    # the time of a count a week of counts lower
    how = decode_how(b[p : p + WORD_BITS], b[p + WORD_BITS : p + 2 * WORD_BITS], d29, d30)
    return sf if how[0] == count else None


def frame_sync(stream: BitStream, prn: int = 0) -> list[Subframe]:
    """Subframes in order from the earliest verified subframe start; empty when none is found.

    A start is verified by the preamble appearing there and one subframe later,
    the TLM and HOW words passing parity, a valid subframe ID, and the TOW
    counts of the two subframes differing by one. From there every 300-bit
    block that `decode_subframe` accepts (parity of all ten words, the preamble
    in either polarity) and whose TOW count is the one its
    position in the sequence requires is returned; a block it refuses or one
    with another count is dropped on its own. Both polarities of the bits
    are tried at every position, earliest position first: the Costas loop locks
    on either data sign and can slip half a cycle mid-stream, so a later stretch
    may verify in the other polarity; a verified start whose blocks all fail is
    passed over rather than ending the search.
    """
    n = len(stream.bits)
    polarities = (stream.bits, stream.bits ^ 1)
    # the candidate's second subframe must hold its TLM and HOW words in full
    for p in range(n - SUBFRAME_BITS - 2 * WORD_BITS + 1):
        for invert, b in enumerate(polarities):
            pair = header_pair(b, p)
            if pair is None:
                continue
            d29, d30, count, _ = pair
            subframes = _decode_from(b, p, d29, d30, stream.epoch, prn, count)
            if not subframes:
                continue
            stream.inverted = bool(invert)
            return subframes
    return []


def _decode_from(b, p, d29, d30, epoch, prn, count) -> list[Subframe]:
    out = []
    while p + SUBFRAME_BITS <= len(b):
        sf = decode_block(b, p, d29, d30, prn, count)
        if sf is not None:
            out.append(replace(sf, epoch=int(epoch[p])))
        d29, d30 = int(b[p + SUBFRAME_BITS - 2]), int(b[p + SUBFRAME_BITS - 1])
        p += SUBFRAME_BITS
        count = (count + 1) % TOW_COUNTS
    return out
