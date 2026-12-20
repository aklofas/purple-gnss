"""The dump read protocol: a dump that lands during or around the read is never lost unseen."""

import asyncio
import itertools

import pytest

from fpgamodel import regmap as R
from fpgamodel.channel import Dump
from tb.support import DUMP_READS, SEQ_READS, TORN_READS, read_dump, read_dumps_now, read_event

K = 1
SUMS = {R.IE: 1, R.QE: -2, R.IP: 3, R.QP: -4, R.IL: 5, R.QL: -6}
PILOT_SUMS = SUMS | {R.IPD: 7, R.QPD: -8}  # a build with the data code: eight sums
EPOCH = ("read", R.ch(K, R.EPOCH))
BURST = [("burst", R.ch(K, R.DUMP_BURST) + i) for i in range(R.dump_burst_words(6))]
PILOT_BURST = [("burst", R.ch(K, R.DUMP_BURST) + i) for i in range(R.dump_burst_words(8))]
CLEAR = ("write", R.DUMP_CLEAR)
FULL = [*BURST, CLEAR, EPOCH]  # a read with nothing landing on it
TORN = BURST  # a dump replaced the registers: no clear


class FakeBus:
    """Returns scripted EPOCH values in order and logs every access in sequence, a word of a
    burst apart from a single read; every offset of the dump block that holds none of the
    build's sums reads EPOCH."""

    def __init__(self, epochs: list[int], sums: dict[int, int] = SUMS):
        self.epochs = list(epochs)
        self.sums = sums
        self.log: list[tuple[str, int]] = []

    async def read(self, addr: int, kind: str = "read") -> int:
        self.log.append((kind, addr))
        offset = addr - R.ch(K, 0)
        if offset in self.sums:
            return self.sums[offset] & 0xFFFF_FFFF
        assert offset == R.EPOCH or R.EPOCH_HEAD <= offset <= R.DUMP_BLOCK_END, hex(offset)
        return self.epochs.pop(0)

    async def read_words(self, addr: int, n: int) -> list[int]:
        return [await self.read(addr + i, "burst") for i in range(n)]

    async def write(self, addr: int, data: int) -> None:
        self.log.append(("write", addr))
        assert (addr, data) == (R.DUMP_CLEAR, 1 << K)


def dump(epoch):
    return Dump(epoch, 1, -2, 3, -4, 5, -6, -1)


def test_quiet_read_returns_the_dump_once():
    bus = FakeBus([7, 7, 7])
    assert asyncio.run(read_dump(bus, K, n_sums=6)) == (dump(7), False)
    assert bus.log == FULL


def test_dump_landing_during_the_read_discards_it_and_does_not_clear():
    bus = FakeBus([7, 8])
    assert asyncio.run(read_dump(bus, K, n_sums=6)) == (None, True)
    assert bus.log == TORN  # the new dump stays pending, DUMP_MISSED counted the lost one


def test_dump_landing_around_the_clear_keeps_the_read_and_asks_for_another():
    bus = FakeBus([7, 7, 8])
    assert asyncio.run(read_dump(bus, K, n_sums=6)) == (dump(7), True)
    assert bus.log == FULL


def test_read_dumps_now_collects_until_the_registers_are_quiet():
    bus = FakeBus([7, 8, 8, 8, 8])  # torn once, then a clean read of the newer dump
    assert asyncio.run(read_dumps_now(bus, K, n_sums=6)) == [dump(8)]
    assert bus.log == TORN + FULL
    bus = FakeBus([7, 7, 8, 8, 8, 8])  # a dump around the clear: both come back
    assert asyncio.run(read_dumps_now(bus, K, n_sums=6)) == [dump(7), dump(8)]
    assert bus.log == FULL + FULL


def test_the_burst_is_epoch_the_six_sums_and_epoch():
    offsets = [addr - R.ch(K, 0) for _, addr in BURST]
    assert offsets == [R.EPOCH_HEAD, R.IE, R.QE, R.IP, R.QP, R.IL, R.QL, R.epoch_tail(6)]
    assert offsets == list(range(0x0F, 0x17))  # the eight words of a build with six sums


def pilot_dump(epoch):
    return Dump(epoch, 1, -2, 3, -4, 5, -6, -1, 7, -8)


def test_a_build_with_eight_sums_is_read_as_one_burst_of_ten_words():
    bus = FakeBus([7, 7, 7], PILOT_SUMS)
    assert asyncio.run(read_dump(bus, K, n_sums=8)) == (pilot_dump(7), False)
    assert bus.log == [*PILOT_BURST, CLEAR, EPOCH]
    offsets = [addr - R.ch(K, 0) for _, addr in PILOT_BURST]
    assert offsets == [R.EPOCH_HEAD, R.IE, R.QE, R.IP, R.QP, R.IL, R.QL, R.IPD, R.QPD, 0x18]


def test_a_torn_read_of_ten_words_is_discarded_and_not_cleared():
    bus = FakeBus([7, 8], PILOT_SUMS)
    assert asyncio.run(read_dump(bus, K, n_sums=8)) == (None, True)
    assert bus.log == PILOT_BURST
    bus = FakeBus([7, 8, 8, 8, 8], PILOT_SUMS)
    assert asyncio.run(read_dumps_now(bus, K, n_sums=8)) == [pilot_dump(8)]


def test_a_dump_block_that_never_reads_whole_fails_the_read():
    # a broken dump tail: EPOCH differs at the two ends of every burst
    bus = FakeBus(list(range(2 * TORN_READS)))
    with pytest.raises(AssertionError, match=f"{TORN_READS} dump reads in a row"):
        asyncio.run(read_dumps_now(bus, K, n_sums=6))
    assert bus.log == TORN * TORN_READS and not bus.epochs


def test_a_channel_that_always_asks_for_another_read_fails_the_read():
    # EPOCH moves around every clear without end: every read is whole and asks for the next
    bus = FakeBus([e for n in range(DUMP_READS) for e in (n, n, n + 1)])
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
