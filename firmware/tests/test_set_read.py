"""Reading a measurement set: every named slot's latch from one strobe, or nothing."""

from ctypes import byref

import pytest

from fpgamodel import regmap as R
from linklib import (
    BAD_ARG,
    BAD_CLOSE,
    BAD_CRC,
    BUSY,
    MOVED,
    OK,
    SESSION_OVER,
    Link,
    Registers,
    SetJob,
)  # fmt: skip

SLOTS = (1, 4, 9)
MASK = sum(1 << k for k in SLOTS)
SEQ = ("R", R.MEAS_SEQ, 1, False)


def serving(quad: bool = False, **limits) -> tuple[Link, Registers, int]:
    fpga = Registers()
    link = Link(fpga, quad=quad, **limits)
    link.serve()
    return link, fpga, len(link.frames)


def latch(k: int, round_: int = 0) -> list[int]:
    """Six words no two of which are alike, the sample count's low word with its top bit set."""
    base = 0x1000 * (k + 1) + 0x100000 * round_
    return [base + 1, base + 2, base + 3, base + 4, 0x80000000 | base, base + 6]


def meas(k: int, round_: int = 0) -> tuple:
    w = latch(k, round_)
    return (w[0], w[1], w[2], w[3], (w[5] << 32) | w[4])


def burst(k: int) -> tuple:
    return ("R", R.ch(k, R.MEAS_BURST), 6, True)


def sent(link: Link, start: int) -> list[tuple]:
    assert not any(f.write for f in link.frames[start:])
    return [("R", f.addr, f.n, f.incr) for f in link.frames[start:]]


def a_round(fpga: Registers, before: int | None, after: int, round_: int = 0, slots=SLOTS) -> None:
    if before is not None:
        fpga.reply([before])
    for k in slots:
        fpga.reply(latch(k, round_))
    fpga.reply([after])


@pytest.mark.parametrize("quad", [False, True])
def test_a_still_sequence_publishes_the_set(quad):
    link, fpga, start = serving(quad)
    a_round(fpga, 7, 7)
    status, out, seq = link.read_set(MASK)
    assert (status, seq) == (OK, 7)
    assert sent(link, start) == [SEQ, *(burst(k) for k in SLOTS), SEQ]
    assert all(f.quad == quad for f in link.frames[start:])
    for k in range(32):
        assert out[k] == (meas(k) if k in SLOTS else link.UNTOUCHED), k
    fpga.done()


def test_a_sequence_of_zero_is_a_sequence():
    link, fpga, _ = serving()
    a_round(fpga, 0, 0, slots=(0,))
    status, out, seq = link.read_set(1)
    assert (status, seq, out[0]) == (OK, 0, meas(0))
    # and one that wrapped between the reads has moved
    a_round(fpga, 0xFFFFFFFF, 0, slots=(0,))
    a_round(fpga, None, 0, 1, slots=(0,))
    status, out, seq = link.read_set(1)
    assert (status, seq, out[0]) == (OK, 0, meas(0, 1))


def test_a_moved_sequence_reads_the_set_again():
    link, fpga, start = serving()
    a_round(fpga, 7, 8, 0)  # a strobe landed among the bursts: they are of two strobes
    a_round(fpga, None, 8, 1)  # the closing read opens the next round
    status, out, seq = link.read_set(MASK)
    assert (status, seq) == (OK, 8)
    assert sent(link, start) == [SEQ, *(burst(k) for k in SLOTS), SEQ, *(burst(k) for k in SLOTS), SEQ]
    assert [out[k] for k in SLOTS] == [meas(k, 1) for k in SLOTS]
    fpga.done()


def test_a_sequence_that_never_holds_publishes_nothing():
    link, fpga, start = serving()
    a_round(fpga, 1, 2)
    for i in range(3):  # read again set_tries times, and no more
        a_round(fpga, None, 3 + i, 1 + i)
    status, out, seq = link.read_set(MASK)
    assert status == MOVED and seq == link.UNTOUCHED_SEQ
    assert all(m == link.UNTOUCHED for m in out)
    assert len(link.frames) == start + 1 + 4 * (len(SLOTS) + 1)
    fpga.done()
    # the limit is the configuration's
    link, fpga, start = serving(set_tries=0)
    a_round(fpga, 1, 2)
    assert link.read_set(MASK)[0] == MOVED
    assert len(link.frames) == start + 2 + len(SLOTS)


def test_a_third_burst_that_fails_publishes_nothing():
    link, fpga, start = serving()
    fpga.reply([7]).reply(latch(1)).reply(latch(4))
    for _ in range(4):
        fpga.bad_crc(latch(9))
    status, out, seq = link.read_set(MASK)
    assert status == BAD_CRC and seq == link.UNTOUCHED_SEQ
    # the first two slots, read whole, are not handed out either
    assert all(m == link.UNTOUCHED for m in out)
    assert sent(link, start) == [SEQ, burst(1), burst(4), *[burst(9)] * 4]
    fpga.done()


def test_a_burst_damaged_once_is_read_again_within_the_set():
    link, fpga, _ = serving()
    fpga.reply([7]).reply(latch(1), damage=(2, 3)).reply(latch(1)).reply(latch(4)).reply(latch(9)).reply([7])
    status, out, _ = link.read_set(MASK)
    assert status == OK and [out[k] for k in SLOTS] == [meas(k) for k in SLOTS]
    fpga.done()


def test_every_burst_failing_publishes_nothing():
    link, fpga, start = serving()
    fpga.reply([7])
    for _ in range(4):
        fpga.bad_crc(latch(1))
    status, out, _ = link.read_set(MASK)
    assert status == BAD_CRC and all(m == link.UNTOUCHED for m in out)
    assert sent(link, start) == [SEQ, *[burst(1)] * 4]


def test_a_failed_sequence_read_is_a_status_not_zero():
    # the opening read
    link, fpga, start = serving()
    for _ in range(4):
        fpga.no_answer()
    status, out, seq = link.read_set(MASK)
    assert status == BAD_CLOSE and seq == link.UNTOUCHED_SEQ
    assert sent(link, start) == [SEQ] * 4  # no burst is read against a count that is not known
    # the closing read: the bursts are whole, and whether a strobe landed among them is not known
    link, fpga, start = serving()
    fpga.reply([0])
    for k in SLOTS:
        fpga.reply(latch(k))
    for _ in range(4):
        fpga.bad_crc([0])
    status, out, seq = link.read_set(MASK)
    assert status == BAD_CRC and seq == link.UNTOUCHED_SEQ
    assert all(m == link.UNTOUCHED for m in out)


def test_no_frame_writes_meas_trig():
    link, fpga, start = serving()
    a_round(fpga, 7, 8, 0)
    a_round(fpga, None, 8, 1)
    assert link.read_set(MASK)[0] == OK
    a_round(fpga, 8, 9)
    for i in range(3):
        a_round(fpga, None, 10 + i)
    assert link.read_set(MASK)[0] == MOVED
    # the strobe is the periodic one: a trigger written here and repeated would be two strobes
    assert not any(f.write for f in link.frames[start:])
    assert R.MEAS_TRIG not in {f.addr for f in link.frames[start:]}


def test_the_stepper_sends_one_frame_per_call():
    link, fpga, start = serving()
    a_round(fpga, 7, 8, 0)
    a_round(fpga, None, 8, 1)
    out = link.meas_array()
    job = SetJob()
    link.lib.link_set_begin(byref(job), MASK, out)
    assert len(link.frames) == start  # beginning sends nothing
    statuses = []
    while not statuses or statuses[-1] == BUSY:
        assert all(link.meas_tuple(m) == link.UNTOUCHED for m in out)  # nothing before the end
        before = len(link.frames)
        statuses.append(link.lib.link_set_step(byref(job)))
        assert len(link.frames) == before + 1
    assert statuses == [BUSY] * (2 * len(SLOTS) + 2) + [OK]
    assert job.seq == 8 and [link.meas_tuple(out[k]) for k in SLOTS] == [meas(k, 1) for k in SLOTS]
    # a finished job stays finished and sends nothing
    n = len(link.frames)
    assert link.lib.link_set_step(byref(job)) == OK and len(link.frames) == n
    fpga.done()


def test_a_failed_step_ends_the_job():
    link, fpga, start = serving()
    fpga.reply([7])
    for _ in range(4):
        fpga.bad_crc(latch(1))
    out = link.meas_array()
    job = SetJob()
    link.lib.link_set_begin(byref(job), MASK, out)
    assert [link.lib.link_set_step(byref(job)) for _ in range(4)] == [BUSY, BAD_CRC, BAD_CRC, BAD_CRC]
    assert len(link.frames) == start + 5


@pytest.mark.parametrize("mask", [0, 1 << 10, MASK | (1 << 31)])
def test_a_slot_the_image_does_not_have_is_refused(mask):
    link, _, start = serving()
    status, out, seq = link.read_set(mask)
    assert status == BAD_ARG and len(link.frames) == start and seq == link.UNTOUCHED_SEQ
    assert all(m == link.UNTOUCHED for m in out)


def test_every_slot_of_the_largest_image_has_room():
    link, fpga, _ = serving()
    fpga.regs[R.N_CHANNELS] = 32
    link.serve()
    start = len(link.frames)
    a_round(fpga, 5, 5, slots=range(32))
    status, out, seq = link.read_set(0xFFFFFFFF)
    assert (status, seq) == (OK, 5) and out == [meas(k) for k in range(32)]
    assert sent(link, start)[-2] == ("R", 0x2F30, 6, True)  # slot 31's latch, as the map has it


def test_without_the_session_nothing_is_read():
    link, _, _ = serving()
    assert link.open()[0] == OK
    n = len(link.frames)
    assert link.read_set(MASK)[0] == SESSION_OVER and len(link.frames) == n


def test_an_image_of_31_slots_has_no_slot_31():
    link, fpga, _ = serving()
    fpga.regs[R.N_CHANNELS] = 31
    link.serve()
    start = len(link.frames)
    assert link.read_set(1 << 31)[0] == BAD_ARG and len(link.frames) == start


def test_a_refused_job_stays_refused():
    link = Link(Registers())
    out = link.meas_array()
    job = SetJob()
    link.lib.link_set_begin(byref(job), MASK, out)
    assert link.lib.link_set_step(byref(job)) == SESSION_OVER
    link.serve()  # a session opens: the job was refused before it
    start = len(link.frames)
    assert link.lib.link_set_step(byref(job)) == SESSION_OVER and len(link.frames) == start


@pytest.mark.parametrize("served", [False, True])
def test_a_job_of_another_session_ends_and_reads_nothing(served):
    link, fpga, _ = serving()
    out = link.meas_array()
    job = SetJob()
    link.lib.link_set_begin(byref(job), MASK, out)
    fpga.reply([7])
    fpga.reply(latch(SLOTS[0]))
    assert [link.lib.link_set_step(byref(job)) for _ in range(2)] == [BUSY, BUSY]
    # another session: the burst the job holds is of the core before its reset
    if served:
        link.serve()
    else:
        assert link.open()[0] == OK
    start = len(link.frames)
    assert [link.lib.link_set_step(byref(job)) for _ in range(3)] == [SESSION_OVER] * 3
    assert len(link.frames) == start
    assert [link.meas_tuple(m) for m in out] == [Link.UNTOUCHED] * 32
