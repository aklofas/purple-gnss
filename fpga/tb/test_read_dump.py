"""The dump service: one burst and one acknowledgment by count, and no dump lost unseen or
taken twice."""

import asyncio
import itertools

import pytest

from fpgamodel import regmap as R
from fpgamodel.channel import Dump
from tb.support import DUMP_READS, SEQ_READS, TORN_READS, read_dump, read_dumps_now, read_event

K = 1
SUMS = {R.IE: 1, R.QE: -2, R.IP: 3, R.QP: -4, R.IL: 5, R.QL: -6}
PILOT_SUMS = SUMS | {R.IPD: 7, R.QPD: -8}  # a build with the data code: eight sums
BURST = [("burst", R.ch(K, R.DUMP_BURST) + i) for i in range(R.dump_burst_words(6))]
PILOT_BURST = [("burst", R.ch(K, R.DUMP_BURST) + i) for i in range(R.dump_burst_words(8))]
PENDING = ("read", R.DUMP_PENDING)
SET, CLEAR = 1 << K, 0b101  # DUMP_PENDING words with slot K's bit set, and with others' only


def ack(count: int) -> tuple:
    return ("ack", R.dump_ack(K), count)


def whole(count: int) -> tuple[int, int]:
    """(DUMP_HEAD, DUMP_TAIL) of a burst no dump landed in."""
    return count, R.dump_tail_word(K, count)


class FakeBus:
    """Slot K's dump block on a script: each burst returns the next (head, tail) pair of
    `bursts` around the sums, each read of DUMP_PENDING the next word of `pending`; every
    access is logged in sequence, a word of a burst apart from a single read."""

    def __init__(self, bursts, pending=(), sums: dict[int, int] = SUMS):
        self.bursts = list(bursts)
        self.pending = list(pending)
        self.sums = sums
        self.log: list[tuple] = []

    async def read(self, addr: int, kind: str = "read") -> int:
        self.log.append((kind, addr))
        if addr == R.DUMP_PENDING:
            return self.pending.pop(0)
        offset = addr - R.ch(K, 0)
        if offset in self.sums:
            return self.sums[offset] & 0xFFFF_FFFF
        if offset == R.DUMP_HEAD:
            self.head, self.tail = self.bursts.pop(0)
            return self.head
        assert offset == R.dump_tail(len(self.sums)), hex(offset)
        return self.tail

    async def read_words(self, addr: int, n: int) -> list[int]:
        return [await self.read(addr + i, "burst") for i in range(n)]

    async def write(self, addr: int, data: int) -> None:
        self.log.append(("ack", addr, data))


def dump(count):
    return Dump(count, 1, -2, 3, -4, 5, -6, -1)


def test_a_whole_burst_is_acknowledged_once_with_the_head_s_count():
    bus = FakeBus([whole(7)])
    assert asyncio.run(read_dump(bus, K, n_sums=6)) == dump(7)
    assert bus.log == [*BURST, ack(7)]
    # the tail carries the count's low half only: the acknowledgment is the whole count
    bus = FakeBus([whole(0x0003_0007)])
    assert asyncio.run(read_dump(bus, K, n_sums=6)) == dump(0x0003_0007)
    assert bus.log == [*BURST, ack(0x0003_0007)]


def test_a_torn_burst_is_not_acknowledged():
    bus = FakeBus([(7, R.dump_tail_word(K, 8))])  # a dump landed between head and tail
    assert asyncio.run(read_dump(bus, K, n_sums=6)) is None
    assert bus.log == BURST


OTHER_TAILS = [
    R.dump_tail_word(K + 1, 7),
    R.dump_tail_word(0, 7),
    R.dump_tail_word(K, 7) | 0x0001_0000,
    R.dump_tail_word(K, 7) | 0x0080_0000,
]


@pytest.mark.parametrize("tail", OTHER_TAILS)
def test_a_tail_that_does_not_name_the_slot_is_not_taken(tail):
    # the count agrees, but the words are another slot's, or bits 23:16 are not zero
    bus = FakeBus([(7, tail)])
    assert asyncio.run(read_dump(bus, K, n_sums=6)) is None
    assert bus.log == BURST


def test_read_dumps_now_reads_while_the_slot_is_pending():
    bus = FakeBus([], [CLEAR])  # nothing pending for this slot: no burst at all
    assert asyncio.run(read_dumps_now(bus, K, n_sums=6)) == []
    assert bus.log == [PENDING]
    bus = FakeBus([(7, R.dump_tail_word(K, 8)), whole(8)], [SET, SET, CLEAR])  # torn once
    assert asyncio.run(read_dumps_now(bus, K, n_sums=6)) == [dump(8)]
    assert bus.log == [PENDING, *BURST, PENDING, *BURST, ack(8), PENDING]


def test_a_dump_between_the_burst_and_the_acknowledgment_is_read_next():
    # the acknowledgment of 7 matched nothing, so the slot is still pending and holds 8
    bus = FakeBus([whole(7), whole(8)], [SET, SET, CLEAR])
    assert asyncio.run(read_dumps_now(bus, K, n_sums=6)) == [dump(7), dump(8)]
    assert bus.log == [PENDING, *BURST, ack(7), PENDING, *BURST, ack(8), PENDING]


def test_a_count_already_taken_is_dropped_and_acknowledged_again():
    # an acknowledgment that did not arrive: the slot shows the same dump again
    bus = FakeBus([whole(7), whole(7), whole(8)], [SET, SET, SET, CLEAR])
    assert asyncio.run(read_dumps_now(bus, K, n_sums=6)) == [dump(7), dump(8)]
    assert [entry for entry in bus.log if entry[0] == "ack"] == [ack(7), ack(7), ack(8)]
    # and the one the caller took in an earlier service
    bus = FakeBus([whole(7), whole(8)], [SET, SET, CLEAR])
    assert asyncio.run(read_dumps_now(bus, K, n_sums=6, last=7)) == [dump(8)]
    assert bus.log == [PENDING, *BURST, ack(7), PENDING, *BURST, ack(8), PENDING]


def test_the_burst_is_the_head_the_six_sums_and_the_tail():
    offsets = [addr - R.ch(K, 0) for _, addr in BURST]
    assert offsets == [R.DUMP_HEAD, R.IE, R.QE, R.IP, R.QP, R.IL, R.QL, R.dump_tail(6)]
    assert offsets == list(range(0x0F, 0x17))  # the eight words of a build with six sums


def pilot_dump(count):
    return Dump(count, 1, -2, 3, -4, 5, -6, -1, 7, -8)


def test_a_build_with_eight_sums_is_read_as_one_burst_of_ten_words():
    bus = FakeBus([whole(7)], sums=PILOT_SUMS)
    assert asyncio.run(read_dump(bus, K, n_sums=8)) == pilot_dump(7)
    assert bus.log == [*PILOT_BURST, ack(7)]
    offsets = [addr - R.ch(K, 0) for _, addr in PILOT_BURST]
    assert offsets == [R.DUMP_HEAD, R.IE, R.QE, R.IP, R.QP, R.IL, R.QL, R.IPD, R.QPD, 0x18]


@pytest.mark.parametrize("n_sums", [0, 5, 7, 9])
def test_a_sum_count_no_build_has_is_refused_before_anything_is_read(n_sums):
    bus = FakeBus([whole(7)], sums=PILOT_SUMS)
    with pytest.raises(ValueError, match="6 or 8 sums"):
        asyncio.run(read_dump(bus, K, n_sums))
    assert bus.log == []  # no burst, and above all no acknowledgment


def test_a_torn_read_of_ten_words_is_discarded_and_not_acknowledged():
    bus = FakeBus([(7, R.dump_tail_word(K, 8))], sums=PILOT_SUMS)
    assert asyncio.run(read_dump(bus, K, n_sums=8)) is None
    assert bus.log == PILOT_BURST
    bus = FakeBus([(7, R.dump_tail_word(K, 8)), whole(8)], [SET, SET, CLEAR], PILOT_SUMS)
    assert asyncio.run(read_dumps_now(bus, K, n_sums=8)) == [pilot_dump(8)]


def test_a_dump_block_that_never_reads_whole_fails_the_read():
    # a broken tail: head and tail differ in every burst
    bursts = [(n, R.dump_tail_word(K, n + 1)) for n in range(TORN_READS)]
    bus = FakeBus(bursts, [SET] * TORN_READS)
    with pytest.raises(AssertionError, match=f"{TORN_READS} dump reads in a row"):
        asyncio.run(read_dumps_now(bus, K, n_sums=6))
    assert bus.log == [PENDING, *BURST] * TORN_READS and not bus.bursts


def test_a_slot_that_stays_pending_without_end_fails_the_read():
    # a pending bit no acknowledgment clears: every read is whole and the next one is asked for
    bus = FakeBus([whole(n + 1) for n in range(DUMP_READS)], [SET] * DUMP_READS)
    with pytest.raises(AssertionError, match=f"after {DUMP_READS} dump reads"):
        asyncio.run(read_dumps_now(bus, K, n_sums=6))


class CountingBus:
    """Every read returns one more than the read before it."""

    def __init__(self):
        self.count = itertools.count()

    async def read(self, addr: int) -> int:
        return next(self.count)


def test_a_sequence_word_that_changes_under_every_read_fails_the_read():
    bus = CountingBus()
    with pytest.raises(AssertionError, match=f"across {SEQ_READS} reads in a row"):
        asyncio.run(read_event(bus))
    assert next(bus.count) == 4 * SEQ_READS
