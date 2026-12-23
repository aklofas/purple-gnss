"""Reading a dump: the burst by the build's sum count, the tail's check, the acknowledgment
by count."""

import ctypes
from ctypes import POINTER, Structure, c_int, c_int32, c_uint32

import pytest

from linklib import Link, Script

DUMP_OK, DUMP_TORN, DUMP_SEEN, DUMP_BAD_SUMS, DUMP_LINK = range(5)
SUMS = ("ie", "qe", "ip", "qp", "il", "ql", "ipd", "qpd")


class Dump(Structure):
    _fields_ = [("count", c_uint32), *((name, c_int32) for name in SUMS)]


def read_dump(link: Link, k: int, n_sums: int, last: int, count: int = 77):
    link.lib.link_read_dump.argtypes = [c_int, c_uint32, c_uint32, POINTER(Dump)]
    d = Dump(count=count)
    status = link.lib.link_read_dump(k, n_sums, last, ctypes.byref(d))
    return status, d


def calls(link: Link) -> list[tuple]:
    return [(f.cmd, f.addr, f.n) for f in link.frames]


def test_a_quiet_dump_of_six_sums_is_one_burst_and_the_acknowledgment():
    # channel 2: eight words from 0x120F (the count, the sums, the tail: slot 2 and the
    # count's low half), then the count written to 0x0042
    link = Link(Script().reply([5, 0xFFFFFFFF, 2, 3, 0xFFFFFFFC, 5, 6, 0x02000005]).write(), quad=True)
    status, d = read_dump(link, 2, 6, 4)
    assert status == DUMP_OK and calls(link) == [(0x61, 0x120F, 8), (0xA1, 0x0042, 1)]
    assert link.frames[1].words == [5]
    assert [d.count, d.ie, d.qe, d.ip, d.qp, d.il, d.ql, d.ipd, d.qpd] == [5, -1, 2, 3, -4, 5, 6, 0, 0]
    link.script.done()


def test_a_burst_that_fails_its_check_once_is_read_again():
    words = [5, 0xFFFFFFFF, 2, 3, 0xFFFFFFFC, 5, 6, 0x02000005]
    link = Link(Script().reply(words, damage=(1, 4)).reply(words).write(), quad=True)
    status, d = read_dump(link, 2, 6, 4)
    assert status == DUMP_OK and (d.count, d.ie) == (5, -1)
    assert calls(link)[2] == (0xA1, 0x0042, 1)


def test_a_burst_that_never_passes_is_no_dump_and_nothing_is_acknowledged():
    link = Link(Script().no_answer().no_answer().no_answer().no_answer())
    status, d = read_dump(link, 2, 6, 4)
    assert status == DUMP_LINK and d.count == 77 and len(link.frames) == 4
    link.script.done()


@pytest.mark.parametrize("tail", [0x02000006, 0x03000005, 0x02010005])
def test_a_tail_of_another_count_or_slot_is_torn_and_not_acknowledged(tail):
    link = Link(Script().reply([5, 1, 2, 3, 4, 5, 6, tail]))
    assert read_dump(link, 2, 6, 4)[0] == DUMP_TORN
    assert len(link.frames) == 1


def test_the_tail_carries_the_low_half_and_the_acknowledgment_the_whole_count():
    link = Link(Script().reply([0x00012345, 1, 2, 3, 4, 5, 6, 0x00002345]).write())
    status, d = read_dump(link, 0, 6, 0x00012344)
    assert status == DUMP_OK and d.count == 0x00012345
    assert calls(link) == [(0x41, 0x100F, 8), (0x81, 0x0040, 1)] and link.frames[1].words == [0x00012345]


def test_the_count_taken_last_is_acknowledged_again_and_not_handed_out():
    link = Link(Script().reply([5, 1, 2, 3, 4, 5, 6, 0x02000005]).write())
    status, d = read_dump(link, 2, 6, 5)
    assert status == DUMP_SEEN and d.count == 77
    assert len(link.frames) == 2 and link.frames[1].words == [5]


def test_eight_sums_are_a_burst_of_ten():
    link = Link(Script().reply([9, 1, 2, 3, 4, 5, 6, 7, 0xFFFFFFF8, 0x01000009]).write())
    status, d = read_dump(link, 1, 8, 8)
    assert status == DUMP_OK and calls(link) == [(0x41, 0x110F, 10), (0x81, 0x0041, 1)]
    assert (d.count, d.ie, d.ql, d.ipd, d.qpd) == (9, 1, 6, 7, -8)
    # the tenth word is the tail, whatever the sums hold: here QPD is what the tail of count
    # 9 would be, which a check on the ninth word would take for it
    link = Link(Script().reply([9, 1, 2, 3, 4, 5, 6, 7, 0x01000009, 0x0100000A]))
    assert read_dump(link, 1, 8, 8)[0] == DUMP_TORN and len(link.frames) == 1


def test_a_slot_in_the_maps_second_half():
    link = Link(Script().reply([3, 1, 2, 3, 4, 5, 6, 7, 8, 0x11000003]).write())
    assert read_dump(link, 17, 8, 2)[0] == DUMP_OK
    assert calls(link) == [(0x41, 0x210F, 10), (0x81, 0x0051, 1)]


@pytest.mark.parametrize("n_sums", [0, 7, 0xFFFFFFFF])
def test_a_sum_count_no_build_has_reads_nothing(n_sums):
    link = Link(Script())
    assert read_dump(link, 1, n_sums, 0)[0] == DUMP_BAD_SUMS
    assert not link.frames
