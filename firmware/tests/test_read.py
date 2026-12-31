"""A register read returns a status: what failed, after how many tries, and never a value
made up for a failure."""

from ctypes import c_uint32

import pytest
from conftest import FIRMWARE

from fpgamodel import regmap as R
from linklib import BAD_ARG, BAD_CLOSE, BAD_CRC, OK, TIMEOUT, Link, Script

PATTERN = 0xA5A5A5A5


def failing(kind: str, times: int, **kw) -> Script:
    script = Script()
    for _ in range(times):
        getattr(script, kind)(*([[0]] if kind == "bad_crc" else []), **kw)
    return script


@pytest.mark.parametrize(
    ("kind", "status"), [("no_answer", BAD_CLOSE), ("bad_crc", BAD_CRC), ("hang", TIMEOUT)]
)
def test_each_failure_has_its_status(kind, status):
    link = Link(failing(kind, 4))
    assert link.read(R.ID, 1)[0] == status
    link.script.done()


def test_a_failed_frame_is_sent_again_up_to_the_try_count():
    link = Link(failing("no_answer", 4))
    assert link.read(R.ID, 1)[0] == BAD_CLOSE and len(link.frames) == 4
    link = Link(failing("no_answer", 2), read_tries=2)
    assert link.read(R.ID, 1)[0] == BAD_CLOSE and len(link.frames) == 2
    # the last try passes: its words are the read's
    link = Link(failing("no_answer", 3).reply([R.ID_VALUE]))
    assert link.read(R.ID, 1) == (OK, [R.ID_VALUE]) and len(link.frames) == 4
    link.script.done()


def test_the_tries_stop_at_the_time_budget():
    # four frames that hang use the budget of four timeouts to the tick: there is no fifth
    script = failing("hang", 4)
    link = Link(script)
    assert link.read(R.ID, 1)[0] == TIMEOUT
    assert len(link.frames) == 4 and script.clock == 4 * 1020
    # a mover that returns late (its abort took long) uses the budget in fewer tries
    script = failing("no_answer", 2, duration=2550)
    link = Link(script)
    assert link.read(R.ID, 1)[0] == BAD_CLOSE and len(link.frames) == 2
    # and the budget is counted across the clock's wrap
    script = Script(clock=0xFFFFFF00)
    for _ in range(4):
        script.no_answer(duration=1000)
    link = Link(script)
    assert link.read(R.ID, 1)[0] == BAD_CLOSE and len(link.frames) == 4
    script.done()


def test_words_are_untouched_on_failure():
    for kind in ("no_answer", "bad_crc", "hang"):
        link = Link(failing(kind, 4))
        assert link.read(R.ID, 1)[1] == [PATTERN]
    # a damaged word: the frame's words are not handed out, not even the good ones
    script = Script()
    for _ in range(4):
        script.reply([1, 2, 3], damage=(9, 0))
    assert Link(script).read(R.ID, 3, incr=True) == (BAD_CRC, [PATTERN] * 3)
    # a burst of several frames: from the frame that failed on, nothing is set
    words = list(range(1, 257))
    script = Script().reply(words)
    for _ in range(4):
        script.no_answer()
    status, got = Link(script).read(0x2000, 300, incr=True)
    assert status == BAD_CLOSE and got == words + [PATTERN] * 44


def test_zero_is_data():
    link = Link(Script().reply([0]))
    assert link.read(R.DUMP_PENDING, 1) == (OK, [0])
    assert link.read_failures() == 0


def test_a_burst_past_0xFFFF_is_refused_before_its_first_frame():
    link = Link(Script())
    assert link.read(0xFFFF, 2, incr=True) == (BAD_ARG, [PATTERN] * 2)
    assert link.read(0xFF00, 257, incr=True)[0] == BAD_ARG
    assert link.read(R.ID, 0)[0] == BAD_ARG
    # a count whose sum with the address wraps 32 bits is past the last address too
    words = (c_uint32 * 256)()
    for addr, n in ((0xFFFF, 0xFFFFFFFF), (0xFFFF, 0xFFFF0002), (1, 0xFFFFFFFF), (0x0100, 0xFFFFFF00)):
        assert link.lib.link_read(addr, words, n, 1) == BAD_ARG
    assert not link.frames
    # the last address itself can be read, and a fixed address never moves
    link = Link(Script().reply([7]).reply([8, 9]))
    assert link.read(0xFFFF, 1, incr=True) == (OK, [7])
    assert link.read(0xFFFF, 2) == (OK, [8, 9])
    link.script.done()


def test_the_failure_count_covers_every_read_frame():
    script = Script().no_answer().bad_crc([0]).hang().reply([5])
    link = Link(script)
    assert link.read(R.ID, 1) == (OK, [5]) and link.read_failures() == 3
    # a frame sent once counts as well, and a passed frame counts nothing
    script.reply([1], damage=(1, 4)).hang().reply([6])
    assert link.diag_read_frame(R.ID, 1)[0] == BAD_CRC and link.read_failures() == 4
    assert link.diag_read_frame(R.ID, 1)[0] == TIMEOUT and link.read_failures() == 5
    assert link.diag_read_frame(R.ID, 1) == (OK, [6]) and link.read_failures() == 5
    script.done()


def test_the_layer_has_no_read_that_returns_a_bare_value():
    assert "link_read1" not in (FIRMWARE / "link" / "fpga_link.h").read_text()


def test_the_budget_is_used_up_at_its_last_tick():
    # four tries of 1020 ticks: a frame that came back at tick 4080 was the last
    link = Link(Script().no_answer(duration=4080).reply([R.ID_VALUE]))
    assert link.read(R.ID, 1)[0] == BAD_CLOSE and len(link.frames) == 1
    link = Link(Script().no_answer(duration=4079).reply([R.ID_VALUE]))
    assert link.read(R.ID, 1) == (OK, [R.ID_VALUE]) and len(link.frames) == 2
