"""Inputs made by hand for the tests of the receiver's rules, which need no recording: the
prompts of a channel that carries navigation data, each an integer as a channel's sum is."""

import numpy as np
from pyrx.bitsync import EPOCHS_PER_BIT, TOW_COUNTS
from pyrx.lnav import SUBFRAME_BITS, encode_subframe
from pyrx.synth import SF1, SF2, SF3

PAGE = {"page_sv_id": 1}  # a subframe 4 or 5 that carries no ionosphere parameters
FIELDS = {1: SF1, 2: SF2, 3: SF3, 4: PAGE, 5: PAGE}
SPOILED_BIT = 100  # in the fourth word: the TLM and the HOW of a spoiled block still verify


def subframes(count: int, n: int, sf_id: int = 1, **changes) -> list[tuple[int, int, dict]]:
    """`n` subframes in the order a satellite sends them, as (ID, TOW count, fields): the
    first has the ID `sf_id` and the count `count`, the count the HOW of that subframe
    carries (the time of the next subframe's start, in units of 6 s). `changes` replace
    fields of the subframes that have them."""
    out = []
    for i in range(n):
        this = (sf_id - 1 + i) % 5 + 1
        fields = {k: changes.get(k, v) for k, v in FIELDS[this].items()}
        out.append((this, (count + i) % TOW_COUNTS, fields))
    return out


def lnav_bits(frames, spoil=()) -> np.ndarray:
    """The bits of the subframes `frames` one after the other, the parity of each chained
    from the one before; the subframes whose index is in `spoil` have one data bit turned,
    so that their fourth word fails parity and nothing else does."""
    out, d29, d30 = [], 0, 0
    for i, (sf_id, count, fields) in enumerate(frames):
        bits = encode_subframe(sf_id, count, fields, d29, d30)
        d29, d30 = int(bits[-2]), int(bits[-1])
        if i in spoil:
            bits = bits.copy()
            bits[SPOILED_BIT] ^= 1
        out.append(bits)
    return np.concatenate(out) if out else np.zeros(0, dtype=np.uint8)


def bit_prompts(bits, first: int, amplitude: int = 1000, seed: int = 1) -> np.ndarray:
    """The prompts of dumps 0 to the last dump of `bits`, whose first bit begins at the
    dump `first`: a bit 1 is 20 prompts of `-amplitude`. The dumps before `first` carry
    bits drawn from `seed` on the same bit edges, so that the edges stand out from the
    channel's first dump on; the last two of them are zeros, as the two bits before a
    subframe are."""
    lead = -(-first // EPOCHS_PER_BIT)  # bits that begin before `first`, the first one cut
    filler = np.random.default_rng(seed).integers(0, 2, lead)
    filler[-2:] = 0
    stream = np.concatenate([filler, np.asarray(bits)]).astype(np.int64)
    prompts = np.repeat(amplitude * (1 - 2 * stream), EPOCHS_PER_BIT)
    return prompts[lead * EPOCHS_PER_BIT - first :]


def lnav_prompts(
    frames, phase: int, start: int, amplitude: int = 1000, invert_from=None, spoil=()
) -> np.ndarray:
    """The prompts of a channel whose subframes `frames` begin at the dump `start`, with
    the bit edges at the dumps that are `phase` modulo 20 (`start` must be one). From the
    dump `invert_from` on the signs are turned, as after a slip of half a cycle; the
    subframes in `spoil` fail parity in their fourth word."""
    if start % EPOCHS_PER_BIT != phase:
        raise ValueError(f"a subframe that begins at dump {start} has no bit edge at phase {phase}")
    prompts = bit_prompts(lnav_bits(frames, spoil), start, amplitude)
    if invert_from is not None:
        prompts[invert_from:] *= -1
    return prompts


def first_dump(start: int, index: int) -> int:
    """The first dump of the subframe `index` of a stream whose first begins at `start`."""
    return start + index * SUBFRAME_BITS * EPOCHS_PER_BIT
