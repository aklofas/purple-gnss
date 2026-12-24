"""Confirming writes: a write frame has no answer, so the link's counters say whether one
was lost, and what can be sent again without harm is sent again once."""

from ctypes import byref

import pytest

from fpgamodel import regmap as R
from linklib import (
    BAD_CLOSE,
    BAD_CRC,
    MOVED,
    OK,
    SESSION_OVER,
    Link,
    Registers,
    Step,
    slot_cfg,
    status_words,
)  # fmt: skip

FILL = 0xA5A5A5A5
COUNTER_READS = [("R", R.LINK_STATUS, 1), ("R", R.LINK_STATUS2, 1)]


def serving(**limits) -> tuple[Link, Registers]:
    fpga = Registers()
    link = Link(fpga, **limits)
    link.serve()
    return link, fpga


def take(link: Link, k: int, count: int) -> None:
    """Slot k's dump of that count is taken; its acknowledgment lands in the registers."""
    link.script.reply([count, *range(8), R.dump_tail_word(k, count)])
    assert link.take_dump(k)[0] == OK


def move(fpga: Registers, **counters) -> None:
    fpga.regs[R.LINK_STATUS], fpga.regs[R.LINK_STATUS2] = status_words(**counters)


def sent(link: Link, start: int) -> list[tuple]:
    return [("W", f.addr, f.words) if f.write else ("R", f.addr, f.n) for f in link.frames[start:]]


def pair(k: int, carr: int, code: int) -> tuple:
    return ("W", R.ch(k, R.CARR_STEP), [carr, code])


def ack(k: int, count: int) -> tuple:
    return ("W", R.dump_ack(k), [count])


def test_unmoved_counters_send_nothing():
    link, fpga = serving()
    take(link, 2, 5)
    assert link.lib.link_commit(2, 10, 20) == OK
    start = len(link.frames)
    assert link.check_writes() == (OK, 0, 0)
    assert sent(link, start) == COUNTER_READS
    # read underruns say nothing about a write
    take(link, 2, 6)
    move(fpga, underruns=3)
    start = len(link.frames)
    assert link.check_writes() == (OK, 0, 0)
    assert sent(link, start) == COUNTER_READS


@pytest.mark.parametrize("counter", ["rejected", "overruns", "lost"])
def test_a_lost_acknowledgment_is_repeated_by_its_count(counter):
    link, fpga = serving()
    take(link, 2, 0x00012345)
    move(fpga, **{counter: 1})
    start = len(link.frames)
    # no pair was sent, so none is repeated
    assert link.check_writes() == (MOVED, 0, 0)
    assert sent(link, start) == [*COUNTER_READS, ack(2, 0x00012345)]


def test_an_acknowledgment_sent_again_for_a_seen_dump_is_repeated_too():
    link, fpga = serving()
    take(link, 2, 5)
    assert link.check_writes()[0] == OK
    link.script.reply([5, *range(8), R.dump_tail_word(2, 5)])
    assert link.take_dump(2)[0] != OK  # seen
    move(fpga, lost=1)
    start = len(link.frames)
    assert link.check_writes() == (MOVED, 0, 0)
    assert sent(link, start) == [*COUNTER_READS, ack(2, 5)]


def test_a_lost_pair_is_repeated_as_its_whole_frame_with_the_newest_values():
    link, fpga = serving(quad=True)
    assert link.lib.link_commit(3, 1, 2) == OK
    assert link.check_writes() == (OK, 0, 0)
    assert link.lib.link_commit(3, 0x40000000, 0x2BA5E354) == OK
    first = link.frames[-1]
    assert link.lib.link_commit_time(3) == first.end
    move(fpga, rejected=1)
    start = len(link.frames)
    assert link.check_writes() == (MOVED, 1 << 3, 0)
    assert sent(link, start) == [*COUNTER_READS, pair(3, 0x40000000, 0x2BA5E354)]
    again = link.frames[-1]
    assert again.incr and again.quad and again.head == first.head
    # the slot is judged by when the repeat finished
    assert link.lib.link_commit_time(3) == again.end > first.end


def test_slots_that_wrote_nothing_since_the_last_check_get_nothing():
    link, fpga = serving()
    for k in (1, 2, 7):
        take(link, k, 4)
        assert link.lib.link_commit(k, k, 100 + k) == OK
    assert link.check_writes() == (OK, 0, 0)
    take(link, 7, 5)
    assert link.lib.link_commit(7, 70, 71) == OK
    take(link, 2, 5)
    assert link.lib.link_commit(2, 20, 21) == OK
    take(link, 1, 5)  # acknowledged, and its pair not yet sent
    move(fpga, overruns=1)
    start = len(link.frames)
    assert link.check_writes() == (MOVED, (1 << 2) | (1 << 7), 0)
    # the pairs first, which have a deadline, then the acknowledgments
    assert sent(link, start) == [*COUNTER_READS, pair(2, 20, 21), pair(7, 70, 71), ack(1, 5), ack(2, 5), ack(7, 5)]


@pytest.mark.parametrize("word", [0, 1])
def test_a_failed_counter_read_repeats_nothing_and_is_retried(word):
    link, fpga = serving()
    take(link, 2, 5)
    assert link.lib.link_commit(2, 10, 20) == OK
    move(fpga, rejected=1)
    start = len(link.frames)
    fpga.faults = {start + word + i: Step("bad_crc", [0]) for i in range(4)}
    assert link.check_writes() == (BAD_CRC, FILL, FILL)
    assert not any(f.write for f in link.frames[start:])
    start = len(link.frames)
    assert link.check_writes() == (MOVED, 1 << 2, 0)
    assert sent(link, start) == [*COUNTER_READS, pair(2, 10, 20), ack(2, 5)]


def test_the_baseline_moves_so_one_fault_is_repeated_once():
    link, fpga = serving()
    take(link, 2, 5)
    assert link.lib.link_commit(2, 10, 20) == OK
    move(fpga, rejected=1)
    assert link.check_writes() == (MOVED, 1 << 2, 0)
    start = len(link.frames)
    assert link.check_writes() == (OK, 0, 0)
    assert sent(link, start) == COUNTER_READS
    # the next fault finds nothing written since: reported, and nothing to send
    move(fpga, rejected=2)
    start = len(link.frames)
    assert link.check_writes() == (MOVED, 0, 0)
    assert sent(link, start) == COUNTER_READS


def test_a_fault_on_the_repeats_repeats_them_again():
    link, fpga = serving()
    take(link, 2, 5)
    assert link.lib.link_commit(2, 10, 20) == OK
    move(fpga, rejected=1)
    assert link.check_writes() == (MOVED, 1 << 2, 0)
    move(fpga, rejected=2)  # while the repeats went out
    start = len(link.frames)
    # the repeat is the slot's one uncovered pair: it can still be judged by its time
    assert link.check_writes() == (MOVED, 1 << 2, 0)
    assert sent(link, start) == [*COUNTER_READS, pair(2, 10, 20), ack(2, 5)]
    assert link.check_writes() == (OK, 0, 0)


def test_a_counter_that_wrapped_has_moved():
    link, fpga = serving()
    move(fpga, rejected=0xFFFF, overruns=0xFF, lost=0xFFFF)
    assert link.check_writes()[0] == MOVED
    assert link.lib.link_commit(2, 10, 20) == OK
    move(fpga, rejected=0, overruns=0xFF, lost=0xFFFF)
    assert link.check_writes() == (MOVED, 1 << 2, 0)


def test_a_slot_with_two_uncovered_commits_is_reported_unknown():
    link, fpga = serving()
    assert link.lib.link_commit(3, 1, 2) == OK
    assert link.lib.link_commit(3, 3, 4) == OK
    assert link.lib.link_commit(4, 5, 6) == OK
    move(fpga, lost=1)
    start = len(link.frames)
    # which of slot 3's two pairs was lost cannot be told: the first may have been late
    assert link.check_writes() == (MOVED, (1 << 3) | (1 << 4), 1 << 3)
    assert sent(link, start) == [*COUNTER_READS, pair(3, 3, 4), pair(4, 5, 6)]


def test_a_repeat_that_fails_leaves_the_slot_unknown():
    link, fpga = serving()
    assert link.lib.link_commit(3, 1, 2) == OK
    assert link.lib.link_commit(4, 5, 6) == OK
    before = link.lib.link_commit_time(3)
    move(fpga, lost=1)
    start = len(link.frames)
    fpga.faults = {start + 2: Step("hang")}
    assert link.check_writes() == (MOVED, 1 << 4, 1 << 3)
    assert sent(link, start) == [*COUNTER_READS, pair(3, 1, 2), pair(4, 5, 6)]
    assert link.lib.link_commit_time(3) == before
    # the repeat is owed: the next check sends everything again, moved or not
    start = len(link.frames)
    assert link.check_writes() == (MOVED, (1 << 3) | (1 << 4), 0)
    assert sent(link, start) == [*COUNTER_READS, pair(3, 1, 2), pair(4, 5, 6)]
    assert link.check_writes() == (OK, 0, 0)


def test_a_write_request_under_moved_counters_is_reported_not_repeated():
    link, fpga = serving()
    assert link.write(R.MEAS_PERIOD, [38400]) == OK
    assert link.write(R.ch(5, R.CH_INTEG), [20]) == OK
    move(fpga, rejected=1)
    start = len(link.frames)
    # the caller hears that a frame was lost; what a request wrote is its requester's to
    # make good
    assert link.check_writes() == (MOVED, 0, 0)
    assert sent(link, start) == COUNTER_READS


def test_a_fifth_uncovered_commit_forces_a_check():
    link, fpga = serving()
    start = len(link.frames)
    for i in range(4):
        assert link.lib.link_commit(3, i, 100 + i) == OK
    assert sent(link, start) == [pair(3, i, 100 + i) for i in range(4)]
    start = len(link.frames)
    assert link.lib.link_commit(3, 4, 104) == OK
    assert sent(link, start) == [*COUNTER_READS, pair(3, 4, 104)]
    # the four are covered: the slot holds one pair again
    move(fpga, lost=1)
    assert link.check_writes() == (MOVED, 1 << 3, 0)
    # another slot's count does not force it
    link, fpga = serving()
    for i in range(4):
        assert link.lib.link_commit(3, i, i) == OK
    start = len(link.frames)
    assert link.lib.link_commit(4, 9, 9) == OK
    assert sent(link, start) == [pair(4, 9, 9)]


def test_a_forced_check_that_repeats_is_reported_by_the_next_check():
    link, fpga = serving(uncovered_max=2)
    take(link, 3, 8)
    assert link.lib.link_commit(3, 1, 101) == OK
    assert link.lib.link_commit(3, 2, 102) == OK
    move(fpga, rejected=1)
    start = len(link.frames)
    assert link.lib.link_commit(3, 3, 103) == OK
    assert sent(link, start) == [*COUNTER_READS, pair(3, 2, 102), ack(3, 8), pair(3, 3, 103)]
    # nothing moved since, and the caller still hears of the repeat
    start = len(link.frames)
    assert link.check_writes() == (MOVED, 1 << 3, 1 << 3)
    assert sent(link, start) == COUNTER_READS
    assert link.check_writes() == (OK, 0, 0)


def test_a_forced_check_that_fails_does_not_hold_the_commit_back():
    link, fpga = serving(uncovered_max=2)
    assert link.lib.link_commit(3, 1, 101) == OK
    assert link.lib.link_commit(3, 2, 102) == OK
    start = len(link.frames)
    fpga.faults = {start + i: Step("bad_crc", [0]) for i in range(4)}
    assert link.lib.link_commit(3, 3, 103) == OK
    assert sent(link, start)[-1] == pair(3, 3, 103)
    move(fpga, rejected=1)
    assert link.check_writes() == (MOVED, 1 << 3, 1 << 3)
    assert link.frames[-1].words == [3, 103]


def test_a_commit_that_timed_out_is_repeated_like_one_that_went_out():
    link, fpga = serving()
    fpga.hang()
    assert link.lib.link_commit(3, 1, 2) != OK
    move(fpga, rejected=1)
    start = len(link.frames)
    assert link.check_writes() == (MOVED, 1 << 3, 0)
    assert sent(link, start) == [*COUNTER_READS, pair(3, 1, 2)]


def test_a_new_session_starts_from_its_own_counters_and_repeats_nothing_old():
    fpga = Registers()
    move(fpga, rejected=7, lost=2)
    link = Link(fpga)
    link.serve()
    assert link.check_writes() == (OK, 0, 0)
    take(link, 2, 5)
    assert link.lib.link_commit(2, 10, 20) == OK
    link.serve()
    move(fpga, rejected=8, lost=2)
    start = len(link.frames)
    assert link.check_writes() == (MOVED, 0, 0)
    assert sent(link, start) == COUNTER_READS


def test_programming_a_slot_drops_what_was_written_to_it_before():
    link, fpga = serving()
    take(link, 2, 5)
    assert link.lib.link_commit(2, 10, 20) == OK
    cfg = slot_cfg([0] * 32, code_len=1023, integ=1)
    assert link.lib.link_slot_program(2, byref(cfg)) == OK
    move(fpga, lost=1)
    start = len(link.frames)
    # a repeat of the old pair would put the old steps over the ones just programmed
    assert link.check_writes() == (MOVED, 0, 0)
    assert sent(link, start) == COUNTER_READS


def test_without_the_session_nothing_is_checked():
    link, fpga = serving()
    assert link.open()[0] == OK
    n = len(link.frames)
    assert link.check_writes() == (SESSION_OVER, FILL, FILL)
    assert len(link.frames) == n
    # the FPGA goes away under the check
    link, fpga = serving()
    assert link.lib.link_commit(2, 10, 20) == OK
    fpga.silent = True
    assert link.check_writes() == (BAD_CLOSE, FILL, FILL)


def test_the_first_and_the_last_slot_are_repeated_like_any_other():
    fpga = Registers()
    fpga.regs[R.N_CHANNELS] = 32
    link = Link(fpga)
    link.serve()
    take(link, 0, 5)
    take(link, 31, 6)
    assert link.lib.link_commit(0, 10, 20) == OK
    assert link.lib.link_commit(31, 30, 40) == OK
    move(fpga, lost=1)
    start = len(link.frames)
    assert link.check_writes() == (MOVED, 1 | 1 << 31, 0)
    assert sent(link, start) == [*COUNTER_READS, pair(0, 10, 20), pair(31, 30, 40), ack(0, 5), ack(31, 6)]


def test_a_check_that_found_nothing_covers_the_first_slot_too():
    link, fpga = serving()
    take(link, 0, 5)
    assert link.lib.link_commit(0, 10, 20) == OK
    assert link.check_writes() == (OK, 0, 0)
    move(fpga, lost=1)
    start = len(link.frames)
    assert link.check_writes() == (MOVED, 0, 0)
    assert sent(link, start) == COUNTER_READS


def test_a_repeat_is_one_commit_for_the_next_check():
    link, fpga = serving()
    take(link, 2, 5)
    assert link.lib.link_commit(2, 10, 20) == OK
    assert link.lib.link_commit(2, 11, 21) == OK
    move(fpga, lost=1)
    assert link.check_writes() == (MOVED, 1 << 2, 1 << 2)
    # the repeat went out once since: lost again, it is repeated and nothing is unknown
    move(fpga, lost=2)
    start = len(link.frames)
    assert link.check_writes() == (MOVED, 1 << 2, 0)
    assert sent(link, start) == [*COUNTER_READS, pair(2, 11, 21), ack(2, 5)]


def test_an_acknowledgment_that_did_not_go_out_again_is_owed():
    link, fpga = serving()
    take(link, 2, 5)
    move(fpga, lost=1)
    start = len(link.frames)
    fpga.faults = {start + 2: Step("hang")}  # the two counter words, then the acknowledgment
    assert link.check_writes() == (MOVED, 0, 0)
    # the reading was not taken as the new baseline: the same counters send it again
    start = len(link.frames)
    assert link.check_writes() == (MOVED, 0, 0)
    assert sent(link, start) == [*COUNTER_READS, ack(2, 5)]
    assert not link.frames[-1].incr  # one word: no incrementing address is asked for
    start = len(link.frames)
    assert link.check_writes() == (OK, 0, 0)
    assert sent(link, start) == COUNTER_READS


def test_a_new_session_forgets_a_finding_nobody_was_told():
    fpga = Registers()
    link = Link(fpga, uncovered_max=1)
    link.serve()
    take(link, 0, 5)
    assert link.lib.link_commit(0, 10, 20) == OK
    move(fpga, lost=1)
    start = len(link.frames)
    assert link.lib.link_commit(0, 11, 21) == OK  # its check finds the counters moved
    assert sent(link, start)[:2] == COUNTER_READS
    link.serve()
    start = len(link.frames)
    assert link.check_writes() == (OK, 0, 0)
    assert sent(link, start) == COUNTER_READS
    # nor is the old session's commit to the first slot sent in the new one
    move(fpga, lost=1)
    start = len(link.frames)
    assert link.check_writes() == (MOVED, 0, 0)
    assert sent(link, start) == COUNTER_READS
