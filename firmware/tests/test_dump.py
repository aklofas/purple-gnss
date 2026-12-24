"""Taking a dump: handed out once, by its count, and acknowledged only when it is whole."""

from ctypes import byref

import pytest

from fpgamodel import regmap as R
from linklib import (
    BAD_ARG,
    BAD_CLOSE,
    BAD_CRC,
    GAP,
    OK,
    SEEN,
    SESSION_OVER,
    TIMEOUT,
    TORN,
    Link,
    Registers,
    slot_cfg,
)  # fmt: skip

FILL = 0x77
SUMS = [-1, 2, 3, -4, 5, 6, 7, -8]


def serving(quad: bool = False, n_sums: int = 8) -> tuple[Link, Registers, int]:
    fpga = Registers()
    fpga.regs[R.N_SUMS] = n_sums
    link = Link(fpga, quad=quad)
    link.serve()
    return link, fpga, len(link.frames)


def burst(k: int, count: int, sums=SUMS, tail: int | None = None) -> list[int]:
    """The words of a dump burst: the count, the sums, the tail."""
    tail = R.dump_tail_word(k, count) if tail is None else tail
    return [count, *(s & 0xFFFFFFFF for s in sums), tail]


def untouched(d, lost) -> bool:
    return d.count == FILL and list(d.sums) == [FILL] * 8 and lost == FILL


def test_a_new_dump_is_handed_out_and_acknowledged_by_its_count():
    link, fpga, start = serving(quad=True)
    fpga.reply(burst(2, 5)).write()
    status, d, lost = link.take_dump(2)
    assert (status, d.count, list(d.sums), lost) == (OK, 5, SUMS, 0)
    read, ack = link.frames[start:]
    # one burst from the slot's dump block, then one one-word frame with the whole count
    assert (read.write, read.addr, read.n, read.incr) == (False, R.ch(2, R.DUMP_BURST), 10, True)
    assert (ack.write, ack.addr, ack.words, ack.incr) == (True, R.dump_ack(2), [5], False)
    fpga.done()


def test_the_acknowledgment_carries_the_whole_count_and_the_tail_its_low_half():
    link, fpga, _ = serving()
    fpga.reply(burst(0, 0x00012345)).write()
    status, d, _ = link.take_dump(0)
    assert status == OK and d.count == 0x00012345
    assert link.frames[-2].head[1:3] == bytes([0x10, 0x0F])  # slot 0's burst, as the map has it
    assert link.frames[-1].words == [0x00012345]
    # a slot in the map's second half
    link, fpga, _ = serving()
    fpga.regs[R.N_CHANNELS] = 32
    link.serve()
    fpga.reply(burst(17, 3)).write()
    assert link.take_dump(17)[0] == OK
    assert [f.addr for f in link.frames[-2:]] == [0x210F, 0x0051]


@pytest.mark.parametrize(
    "tail",
    [
        R.dump_tail_word(2, 6),  # the next dump landed inside the burst
        R.dump_tail_word(3, 5),  # another slot's
        R.dump_tail_word(2, 5) | 0x00010000,  # bits 23:16 are zero in a tail
        0,
    ],
)
def test_a_torn_burst_is_not_acknowledged(tail):
    link, fpga, start = serving()
    fpga.reply(burst(2, 5, tail=tail))
    status, d, lost = link.take_dump(2)
    assert status == TORN and untouched(d, lost)
    assert len(link.frames) == start + 1
    # the next read is whole: the dump is new, nothing was lost
    fpga.reply(burst(2, 5)).write()
    assert link.take_dump(2)[0] == OK
    fpga.done()


def test_a_seen_count_is_acknowledged_again_and_not_handed_out():
    link, fpga, _ = serving()
    fpga.reply(burst(2, 5)).write()
    assert link.take_dump(2)[0] == OK
    # its acknowledgment did not land: the same dump comes again
    fpga.reply(burst(2, 5)).write()
    status, d, lost = link.take_dump(2)
    assert status == SEEN and untouched(d, lost)
    assert link.frames[-1].write and link.frames[-1].words == [5]
    fpga.done()


def test_a_gap_reports_the_dumps_lost():
    link, fpga, _ = serving()
    fpga.reply(burst(1, 7)).write().reply(burst(1, 9)).write().reply(burst(1, 10)).write()
    assert link.take_dump(1)[0] == OK
    status, d, lost = link.take_dump(1)
    assert (status, d.count, lost) == (GAP, 9, 1) and list(d.sums) == SUMS
    assert link.frames[-1].words == [9]  # handed out and acknowledged all the same
    assert link.take_dump(1)[::2] == (OK, 0)
    # a count that went back is a gap of nearly 2^32, never a dump taken for new
    fpga.reply(burst(1, 4)).write()
    status, _, lost = link.take_dump(1)
    assert status == GAP and lost == (4 - 10 - 1) % 2**32


def test_a_count_passing_2_32_is_the_next_dump():
    link, fpga, _ = serving()
    fpga.reply(burst(1, 0xFFFFFFFF)).write().reply(burst(1, 0)).write().reply(burst(1, 0)).write()
    assert link.take_dump(1)[0] == OK
    status, d, lost = link.take_dump(1)
    assert (status, d.count, lost) == (OK, 0, 0)
    # and 0 is a count like any other: it is not taken for "none yet"
    assert link.take_dump(1)[0] == SEEN


def test_a_gap_across_2_32_counts_the_dumps_lost():
    # the counts 0xFFFFFFFE and then 1: the two between them, 0xFFFFFFFF and 0, were lost
    link, fpga, _ = serving()
    fpga.reply(burst(1, 0xFFFFFFFE)).write().reply(burst(1, 1)).write().reply(burst(1, 2)).write()
    assert link.take_dump(1)[0] == OK
    status, d, lost = link.take_dump(1)
    assert (status, d.count, lost) == (GAP, 1, 2)
    assert link.take_dump(1)[::2] == (OK, 0)


def test_the_first_dump_of_a_slot_is_new_whatever_its_count():
    for count in (1, 0, 5, 0xFFFFFFFF):
        link, fpga, _ = serving()
        fpga.reply(burst(4, count)).write()
        assert link.take_dump(4)[::2] == (OK, 0)
    # each slot has its own last count
    link, fpga, _ = serving()
    fpga.reply(burst(4, 6)).write().reply(burst(5, 6)).write().reply(burst(4, 7)).write()
    assert [link.take_dump(k)[0] for k in (4, 5, 4)] == [OK, OK, OK]


def test_a_count_kept_from_the_last_session_is_void():
    link, fpga, _ = serving()
    fpga.reply(burst(2, 40)).write()
    assert link.take_dump(2)[0] == OK
    # the FPGA is loaded again and counts from 1: neither a gap nor a dump seen before
    link.serve()
    fpga.reply(burst(2, 1)).write().reply(burst(2, 40)).write()
    assert link.take_dump(2)[::2] == (OK, 0)
    # the new session's own count 40 follows count 1 with 38 lost, and is not "seen"
    assert link.take_dump(2)[::2] == (GAP, 38)


def test_a_session_the_service_was_not_reset_for_serves_nothing():
    link, fpga, _ = serving()
    fpga.reply(burst(2, 40)).write()
    assert link.take_dump(2)[0] == OK
    assert link.open()[0] == OK  # a new session, and the service still holds the old one's counts
    n = len(link.frames)
    status, d, lost = link.take_dump(2)
    assert status == SESSION_OVER and untouched(d, lost) and len(link.frames) == n
    assert link.lib.link_commit(2, 1, 2) == SESSION_OVER and len(link.frames) == n
    # and before any session there is nothing to serve
    link = Link(Registers())
    assert link.take_dump(0)[0] == SESSION_OVER and not link.frames


def test_programming_a_slot_voids_its_last_count():
    link, fpga, _ = serving()
    fpga.reply(burst(2, 40)).write().reply(burst(3, 40)).write()
    assert link.take_dump(2)[0] == OK and link.take_dump(3)[0] == OK
    cfg = slot_cfg([0] * 32, code_len=1023, integ=1)
    assert link.lib.link_slot_program(2, byref(cfg)) == OK
    fpga.reply(burst(2, 40)).write().reply(burst(3, 40)).write()
    assert link.take_dump(2)[0] == OK  # the slot's counts begin again
    assert link.take_dump(3)[0] == SEEN  # the others keep theirs


@pytest.mark.parametrize(
    ("kind", "status"), [("no_answer", BAD_CLOSE), ("bad_crc", BAD_CRC), ("hang", TIMEOUT)]
)
def test_a_failed_burst_acknowledges_nothing(kind, status):
    link, fpga, start = serving()
    for _ in range(4):
        getattr(fpga, kind)(*([burst(2, 5)] if kind == "bad_crc" else []))
    got, d, lost = link.take_dump(2)
    assert got == status and untouched(d, lost)
    assert not any(f.write for f in link.frames[start:])
    # a burst damaged once is read again and taken
    link, fpga, start = serving()
    fpga.reply(burst(2, 5), damage=(1, 4)).reply(burst(2, 5)).write()
    assert link.take_dump(2)[0] == OK and len(link.frames) == start + 3


def test_a_burst_held_past_its_timeout_is_no_dump():
    # a frame may take 1 ms and 20 us a word: a read that is held longer is given up, so its
    # head and tail are never 65,536 dumps apart with the sums of two dumps between them
    link, fpga, start = serving()
    for _ in range(4):
        fpga.hang()
    status, d, lost = link.take_dump(2)
    assert status == TIMEOUT and untouched(d, lost)
    assert [f.timeout for f in link.frames[start:]] == [1000 + 20 * 10] * 4
    assert not any(f.write for f in link.frames[start:])


def test_an_acknowledgment_that_did_not_go_out_hands_nothing_out():
    link, fpga, _ = serving()
    fpga.reply(burst(2, 5)).hang()
    status, d, lost = link.take_dump(2)
    assert status == TIMEOUT and untouched(d, lost)
    # the dump is still pending and comes again: it is new
    fpga.reply(burst(2, 5)).write()
    assert link.take_dump(2)[::2] == (OK, 0)


def test_six_and_eight_sums_have_their_burst_length():
    link, fpga, _ = serving(n_sums=8)
    fpga.reply(burst(1, 9)).write()
    status, d, _ = link.take_dump(1)
    assert status == OK and link.frames[-2].n == 10 and list(d.sums) == SUMS
    # the tenth word is the tail, whatever the sums hold: here QPD is what the tail of count
    # 9 would be, which a check on the ninth word would take for it
    fpga.reply([9, 1, 2, 3, 4, 5, 6, 7, R.dump_tail_word(1, 9), R.dump_tail_word(1, 10)])
    assert link.take_dump(1)[0] == TORN
    # six sums: a burst of eight, and the data code's sums read as zero
    link, fpga, _ = serving(n_sums=6)
    fpga.reply(burst(1, 9, SUMS[:6])).write()
    status, d, _ = link.take_dump(1)
    assert status == OK and link.frames[-2].n == 8 and list(d.sums) == [*SUMS[:6], 0, 0]


def test_a_slot_the_image_does_not_have_is_refused():
    link, _, start = serving()
    for k in (-1, 10, 32):
        assert link.take_dump(k)[0] == BAD_ARG
        assert link.lib.link_commit(k, 1, 2) == BAD_ARG
    assert len(link.frames) == start


def test_pending_is_one_read_with_a_status():
    link, fpga, start = serving()
    fpga.regs[R.DUMP_PENDING] = 0x205
    assert link.pending() == (OK, 0x205)
    assert [(f.addr, f.n, f.incr) for f in link.frames[start:]] == [(R.DUMP_PENDING, 1, False)]
    for _ in range(4):
        fpga.no_answer()
    assert link.pending() == (BAD_CLOSE, 0xA5A5A5A5)  # never "nothing pending"


def test_a_commit_is_one_frame_of_two_words_ending_on_code_step():
    link, _, start = serving(quad=True)
    assert link.lib.link_commit(3, 0x40000000, 0x2BA5E354) == OK
    (f,) = link.frames[start:]
    assert (f.write, f.addr, f.incr, f.words) == (True, R.ch(3, R.CARR_STEP), True, [0x40000000, 0x2BA5E354])
    assert f.addr + 1 == R.ch(3, R.CODE_STEP)


def test_the_time_of_a_commit_is_kept_for_slots_only():
    link, fpga, _ = serving()
    fpga.clock = 5000
    assert link.lib.link_commit(0, 1, 2) == OK
    assert link.lib.link_commit_time(0) == fpga.clock == 5100
    for k in (-1, 32, 33):
        assert link.lib.link_commit_time(k) == 0


def test_the_first_slots_count_is_void_in_a_new_session_too():
    link, fpga, _ = serving()
    fpga.reply(burst(0, 40)).write()
    assert link.take_dump(0)[0] == OK
    link.serve()
    fpga.reply(burst(0, 40)).write()
    status, d, lost = link.take_dump(0)
    assert (status, d.count, lost) == (OK, 40, 0)
