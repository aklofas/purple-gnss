"""The navigation data of a GPS L1 C/A channel decoded as its dumps arrive: the bit phase,
the bits, the frame, a time tag and every subframe that passes parity.

This is the decode of a receiver that runs. `pyrx.navdecode` holds a whole track before it
decides anything; here every decision is made at the dump that completes its evidence and
the state is bounded. The tests of a window, of a pair of headers and of a block are
`pyrx.bitsync`'s own functions, so the two decodes cannot drift apart in what they accept.
The rules, in the order they act ("A bit" and "A frame and a time tag" of the rules page,
`docs/receiver-rules.md`):

- A dump is one code period of 1 ms, numbered from 0 at the channel's first whole dump (a
  loop's `epoch` less one). Dumps come in order; numbers that are missing are dumps that
  were lost, and their prompts count as zeros, which have no sign and carry no edge.
- Sign changes of the prompt are counted per dump number modulo 20 over windows of
  `SYNC_WINDOW` dumps, from dump `BIT_START` on. The first window that is clear
  (`window_clear`) commits the bit phase, its strongest phase. That window's prompts are
  kept, so the bits begin at the first bit edge inside it. A bit is 20 prompts summed, 1
  where the sum is negative.
- The counting goes on. `BIT_DROP_WINDOWS` clear windows in a row that name another phase
  than the committed one (a window that is not clear neither counts nor breaks the row)
  drop the bit phase, the frame and the tag, and the count starts over at the next dump.
- At every bit the two headers that end with it are tested in both polarities
  (`header_pair`). Without a frame, a pair that verifies names one: where the subframes
  begin and which count each carries. Its blocks of 300 bits are decoded as they complete
  (`decode_block`), the first one at once.
- The time tag exists from the first block of the frame that decodes, and so from the
  later of the second header's last bit and that block's end. It says at what time of the
  week the first sample of a dump was transmitted; a dump later is a millisecond later.
  With it comes the data polarity, which every decoded block names anew.
- A pair of headers that verifies off the frame, or on it with another count, drops the
  frame and the tag; the next pair names a frame again. A block that fails is dropped
  alone.
- With a frame, every word of 30 bits is checked as it ends, and the words that pass make
  a chain. A subframe's first word that passes parity and begins with the preamble, in
  either polarity, reads the data polarity and begins the chain or carries it on; a later
  word that passes carries it on; a word that fails breaks it until the next first word
  that passes. A turn of the loop by half a cycle fails the parity of the first word in
  which a bit reads turned, wherever in the word that bit lies (the two bits before a
  word are part of its check), so while the chain stands the polarity it read still
  holds. A turn and a turn back inside one word are the exception: over bits 8 to 27 or
  bits 12 to 25 of a word they pass its parity whatever the data, and the chain goes on. At the naming of a frame the chain is formed from the words received since the
  first of the two headers.

More than `GAP_LIMIT` dumps lost in a row end a loop's track, so a decoder that meets such
a gap starts over at the dump after it.
"""

from dataclasses import dataclass

import numpy as np
from pyrx.bitsync import (
    EPOCHS_PER_BIT,
    SYNC_WINDOW,
    TOW_COUNTS,
    decode_block,
    header_pair,
    window_clear,
)
from pyrx.gpstime import WEEK_S
from pyrx.lnav import PREAMBLE, SUBFRAME_BITS, SUBFRAME_S, WORD_BITS, parity_ok

from fpgamodel.loop import GAP_LIMIT

BIT_START = 1500  # the dump at which the count of sign changes begins: 1.5 s into a track
BIT_DROP_WINDOWS = 3  # clear windows in a row naming another phase that drop the bit phase
# the bits kept: two before a subframe, the subframe, and the two words after it
HISTORY_BITS = 2 + SUBFRAME_BITS + 2 * WORD_BITS
WEEK_MS = 1000 * WEEK_S
SUBFRAME_DUMPS = SUBFRAME_BITS * EPOCHS_PER_BIT

# What happened at one dump: the bit phase was committed; the time tag came to exist; a
# block decoded; the tag was dropped by a pair of headers that contradicts it; the bit
# phase, the frame and the tag were dropped and the decoder started over
NAV_EV_PHASE, NAV_EV_TAG, NAV_EV_BLOCK, NAV_EV_TAG_DROPPED, NAV_EV_RESTART = 1, 2, 4, 8, 16

_PREAMBLE = tuple(int(b) for b in PREAMBLE)
_COMPLEMENT = tuple(1 - b for b in _PREAMBLE)


@dataclass(frozen=True)
class Block:
    """One subframe that passed parity. `first_dump` is the dump of its first bit's first
    prompt, `tow_count` the count its place in the frame gives it, which is its HOW's.
    `bits` are its 300 bits with the data
    polarity applied (it begins with the preamble), `d29` and `d30` the two bits before it
    in that polarity, from which the parity of its first word chains: `decode_subframe`
    takes the three as they are."""

    prn: int
    first_dump: int
    sf_id: int
    tow_count: int
    d29: int
    d30: int
    bits: np.ndarray


@dataclass(frozen=True)
class NavStep:
    """The decoder after one dump. `events` are the NAV_EV_ bits of this dump alone.
    `phase` is the committed bit phase, the dump number modulo 20 at which a bit begins,
    None before one is committed. With `tagged`, the first sample of dump `tag_dump` was
    transmitted `tag_ms` milliseconds into the week, and `inverted` says that the prompt
    carries the data with its sign turned. `block` is the block that decoded at this dump.
    `chain_end` is the last dump of the last word taken into the chain of words that pass
    parity (-1 while the frame has none): the polarity stood at least to there."""

    events: int = 0
    phase: int | None = None
    tagged: bool = False
    inverted: bool = False
    tag_dump: int = 0
    tag_ms: int = 0
    block: Block | None = None
    chain_end: int = -1


class Decoder:
    """The navigation data decode of one GPS L1 C/A channel."""

    def __init__(self, prn: int):
        self.prn = prn
        self.last: int | None = None  # the last dump taken
        self.block: Block | None = None  # the block that decoded at the dump under way
        self._start_over(BIT_START)

    def _start_over(self, start: int) -> None:
        self.start = start  # the dump the windows are counted from
        self.prev = 0  # the sign of the prompt before
        self.counts = [0] * EPOCHS_PER_BIT
        self.kept = [0] * SYNC_WINDOW  # the window's prompts, until the phase is committed
        self.phase: int | None = None  # the committed phase, counted from `start`
        self.others = 0  # clear windows in a row that named another phase
        self.bit0 = 0  # the first dump of the first bit
        self.acc = 0  # the bit under way
        self.hist: list[int] = []  # the last HISTORY_BITS bits, as received
        self.nbits = 0
        self.frame: tuple[int, int, int] | None = (
            None  # bit of a subframe start, its count, polarity
        )
        self.tagged = False
        self.inverted = False
        self.tag_dump = 0
        self.tag_ms = 0
        self.chain = False  # the chain of words stands
        self.chain_end = -1

    def dump(self, n: int, prompt_i) -> NavStep:
        """Take the in-phase prompt of dump `n` (a channel's integer sum, or a real one of
        a track of pyrx's) and say what the decoder holds after it. The last dump's
        number again (a loop that has ended gives its last result again) is not taken:
        the answer is what the decoder holds, with no event and no block."""
        if self.last is not None and n < self.last:
            raise ValueError(f"dump {n} after dump {self.last}: dumps are taken in order")
        events = 0
        self.block = None
        if n != self.last:
            if n >= self.start:
                first = (
                    self.start if self.last is None or self.last < self.start else self.last + 1
                )
                if n - first > GAP_LIMIT:
                    if self.phase is not None:
                        events |= NAV_EV_RESTART
                    self._start_over(n)
                else:
                    for lost in range(first, n):
                        events |= self._take(lost, 0)
                events |= self._take(n, prompt_i)
            self.last = n
        phase = None if self.phase is None else self.bit0 % EPOCHS_PER_BIT
        return NavStep(
            events,
            phase,
            self.tagged,
            self.inverted,
            self.tag_dump,
            self.tag_ms,
            self.block,
            self.chain_end,
        )

    def transmit_ms(self, n: int) -> int:
        """The time of the week, in ms, at which the first sample of dump `n` was
        transmitted."""
        if not self.tagged:
            raise ValueError("no time tag")
        return (self.tag_ms + n - self.tag_dump) % WEEK_MS

    def _take(self, n: int, prompt) -> int:
        at = n - self.start
        sign = (prompt > 0) - (prompt < 0)
        if sign * self.prev < 0:
            self.counts[at % EPOCHS_PER_BIT] += 1
        self.prev = sign
        events = 0
        if self.phase is None:
            self.kept[at % SYNC_WINDOW] = prompt
        else:
            events |= self._prompt(n, prompt)
        if at % SYNC_WINDOW == SYNC_WINDOW - 1:
            events |= self._window(n)
        return events

    def _window(self, n: int) -> int:
        """Close the window that ends with dump `n`."""
        counts, self.counts = self.counts, [0] * EPOCHS_PER_BIT
        clear = window_clear(np.array(counts))
        named = counts.index(max(counts))
        if self.phase is None:
            if not clear:
                return 0
            self.phase = named
            first = n - (SYNC_WINDOW - 1)
            self.bit0 = first + named
            events = NAV_EV_PHASE
            for i in range(named, SYNC_WINDOW):
                events |= self._prompt(first + i, self.kept[i])
            return events
        if clear and named != self.phase:
            self.others += 1
            if self.others == BIT_DROP_WINDOWS:
                self._start_over(n + 1)
                return NAV_EV_RESTART
        elif clear:
            self.others = 0
        return 0

    def _prompt(self, n: int, prompt) -> int:
        self.acc += prompt
        if (n - self.bit0) % EPOCHS_PER_BIT != EPOCHS_PER_BIT - 1:
            return 0
        bit, self.acc = int(self.acc < 0), 0
        return self._bit(bit, n)

    def _bit(self, bit: int, n: int) -> int:
        self.hist.append(bit)
        if len(self.hist) > HISTORY_BITS:
            del self.hist[0]
        self.nbits += 1
        events = 0
        if self.frame is not None:
            start, count, _ = self.frame
            if self.nbits > start and (self.nbits - start) % WORD_BITS == 0:
                self._word(self.nbits - WORD_BITS, n)
            if self.nbits > start and (self.nbits - start) % SUBFRAME_BITS == 0:
                index = (self.nbits - start) // SUBFRAME_BITS - 1
                events |= self._decode(self.nbits - SUBFRAME_BITS, (count + index) % TOW_COUNTS)
        p = self.nbits - SUBFRAME_BITS - 2 * WORD_BITS  # the pair of headers that ends here
        if p < 0:
            return events
        at = p - (self.nbits - len(self.hist))
        for inv, preamble in enumerate((_PREAMBLE, _COMPLEMENT)):
            if tuple(self.hist[at : at + 8]) != preamble:
                continue
            if tuple(self.hist[at + SUBFRAME_BITS : at + SUBFRAME_BITS + 8]) != preamble:
                continue
            pair = header_pair(np.array(self.hist, dtype=np.uint8) ^ inv, at)
            if pair is None:
                continue
            count = pair[2]
            if self.frame is None:
                self.frame = (p, count, inv)
                events |= self._decode(p, count)
                for b in range(p, self.nbits - WORD_BITS + 1, WORD_BITS):
                    self._word(b, self.bit0 + (b + WORD_BITS) * EPOCHS_PER_BIT - 1)
            else:
                start, count0, _ = self.frame
                index, off = divmod(p - start, SUBFRAME_BITS)
                if off or count != (count0 + index) % TOW_COUNTS:
                    if self.tagged:
                        events |= NAV_EV_TAG_DROPPED
                    self.frame, self.tagged, self.inverted = None, False, False
                    self.chain, self.chain_end = False, -1
            break
        return events

    def _word(self, b: int, end: int) -> None:
        """Take the word that begins at bit `b` of the stream, whose last dump is `end`,
        into the chain or break the chain on it."""
        at = b - (self.nbits - len(self.hist))
        word = self.hist[at : at + WORD_BITS]
        d29, d30 = (self.hist[at - 2], self.hist[at - 1]) if b >= 2 else (0, 0)
        passes = parity_ok(np.array(word, dtype=np.uint8), d29, d30)
        if (b - self.frame[0]) % SUBFRAME_BITS == 0:
            head = tuple(word[:8])
            self.chain = passes and head in (_PREAMBLE, _COMPLEMENT)
            if self.chain:
                self.inverted = head == _COMPLEMENT
        elif not passes:
            self.chain = False
        if self.chain:
            self.chain_end = end

    def _decode(self, p: int, count: int) -> int:
        """Decode the block that begins at bit `p` of the stream and must carry `count`."""
        start, count0, inv = self.frame
        at = p - (self.nbits - len(self.hist))
        b = np.array(self.hist, dtype=np.uint8) ^ inv
        d29, d30 = (int(b[at - 2]), int(b[at - 1])) if p >= 2 else (0, 0)
        sf = decode_block(b, at, d29, d30, self.prn, count)
        if sf is None:
            return 0
        turned = int(b[at]) != _PREAMBLE[0]  # against the polarity the frame was found in
        self.block = Block(
            self.prn,
            self.bit0 + p * EPOCHS_PER_BIT,
            sf.sf_id,
            count,
            d29 ^ turned,
            d30 ^ turned,
            b[at : at + SUBFRAME_BITS] ^ turned,
        )
        self.inverted = bool(inv) != turned
        if self.tagged:
            return NAV_EV_BLOCK
        self.tagged = True
        self.tag_dump = self.bit0 + start * EPOCHS_PER_BIT
        self.tag_ms = 1000 * ((count0 * SUBFRAME_S - SUBFRAME_S) % WEEK_S)
        return NAV_EV_BLOCK | NAV_EV_TAG
