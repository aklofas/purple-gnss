"""Inputs made by hand for the tests of the receiver's rules, which need no recording: the
prompts of a channel that carries navigation data, each an integer as a channel's sum is,
and the results of loops and decodes with marks at chosen dumps."""

import numpy as np
from pyrx.bitsync import EPOCHS_PER_BIT, TOW_COUNTS
from pyrx.lnav import SUBFRAME_BITS, encode_subframe
from pyrx.synth import SF1, SF2, SF3

from fpgamodel.loop import (
    ENDED_LOCK,
    ENDED_NO,
    EV_COAST,
    EV_GAP,
    EV_LATE,
    EV_SUM,
    EV_SYNC,
    EV_SYNC_DROPPED,
    EV_WINDOW,
    StepResult,
)
from fpgamodel.nav import NAV_EV_BLOCK, NAV_EV_TAG, NAV_EV_TAG_DROPPED, Block, NavStep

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


# What a loop and a decode give, dump by dump, with marks at chosen dumps


def results(
    n: int,
    signal: str = "L1CA",
    *,
    first: int = 0,
    held=(),
    unlocked=(),
    late=(),
    gaps=None,
    syncs=(),
    dropped=(),
    coast=(),
    errors=None,
    ended=None,
) -> dict[int, StepResult]:
    """The results of the dumps `first` to `first + n - 1` of a loop, by dump number (a
    result's `epoch` is one more). A lock window closes every 1,000 dumps from `first` and
    is locked unless its last dump is in `unlocked`. `held`: dumps of an L1 loop whose
    integrator is held. `late`: dumps with EV_LATE. `gaps`: {dump: dumps lost before it},
    which then have no result. Of a pilot: `syncs` as (dump, origin, polarity), each with
    a coherent sum every 20 dumps from its origin on; `dropped`: dumps at which the sync
    is dropped; `coast`: dumps whose sum is coasted; `errors`: {dump: the phase error of
    its sum}. `ended`: the dump whose result ends the track."""
    gaps, errors = gaps or {}, errors or {}
    lost = {g - i for g, count in gaps.items() for i in range(1, count + 1)}
    out, lock, origin, polarity = {}, (0.0, False), None, 0
    for d in range(first, first + n):
        events, error, valid = 0, 0.0, signal == "L1CA"
        if (d - first) % 1000 == 999:
            events |= EV_WINDOW
            lock = (0.1 if d in unlocked else 0.9, True)
        for at, o, pol in syncs:
            if d == at:
                events |= EV_SYNC
                origin, polarity = o, pol
        if origin is not None and (d - origin) % 20 == 19 and not events & EV_SYNC:
            events |= EV_SUM | (EV_COAST if d in coast else 0)
            valid, error = d not in coast, errors.get(d, 0.01)
        if d in dropped:
            events |= EV_SYNC_DROPPED
            origin = None
        events |= (EV_LATE if d in late else 0) | (EV_GAP if d in gaps else 0)
        if d in lost:
            continue
        out[d] = StepResult(
            epoch=d + 1,
            carr_step=0,
            code_step=0,
            doppler=1000.0 + (d - first) % 4096,
            ended=ENDED_LOCK if d == ended else ENDED_NO,
            events=events,
            sync_origin=origin or 0,
            sync_polarity=polarity,
            gap=gaps.get(d, 0),
            phase_error=error if valid else 0.0,
            phase_valid=valid,
            fading=d in held,
            cn0=40.0 + (d - first) % 8,
            phase_lock=lock[0],
            lock_valid=lock[1],
        )
        if d == ended:
            break
    return out


def nav_steps(n: int, tags=(), blocks=None, drops=(), prn: int = 4, fails=()) -> dict[int, NavStep]:
    """What a decode gives at the dumps 0 to `n - 1`: `tags` as (dump, tag_dump, tag_ms),
    the dump at which a tag comes and what it names; `blocks` as {dump: inverted}, the
    last dumps of decoded blocks and the data polarity each names; `drops`: dumps at which
    the tag is dropped. A tag comes with the block that ended 1,200 dumps before it.

    The words of 30 bits end every 600 dumps, the tag's dump being one such end, and all
    pass parity but the ones whose last dump is in `fails`. The chain of words stands from
    the tag; a word that fails breaks it until the next subframe's first word that passes.
    The polarity a block names is read at the end of its first word."""
    blocks = dict(blocks or {})
    out, tagged, inverted, tag = {}, False, False, (0, 0)
    words, chain, chain_end = 0, False, -1  # `words`: a dump at which a word ends
    for d in range(n):
        events, block = 0, None
        for at, tag_dump, tag_ms in tags:
            if d == at:
                events |= NAV_EV_TAG | NAV_EV_BLOCK
                tagged, tag = True, (tag_dump, tag_ms)
                block = Block(prn, d - 7199, 1, 0, 0, 0, None)
                words, chain, chain_end = d, True, d
        if tagged and d > words and (d - words) % 600 == 0:
            if (d - words) % 6000 == 5400:  # the first word of a subframe ends
                chain = d not in fails
                if chain:
                    inverted = blocks.get(d + 5400, inverted)
            elif d in fails:
                chain = False
            if chain:
                chain_end = d
        if d in blocks and tagged:
            events |= NAV_EV_BLOCK
            block = Block(prn, d - 5999, 1, 0, 0, 0, None)
        if d in drops:
            events |= NAV_EV_TAG_DROPPED
            tagged, inverted, chain, chain_end = False, False, False, -1
        out[d] = NavStep(
            events, 7, tagged, inverted, *(tag if tagged else (0, 0)), block, chain_end
        )
    return out
