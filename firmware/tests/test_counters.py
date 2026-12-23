"""The link's counters: read with a status, compared field by field at each field's width."""

from conftest import FIRMWARE

from fpgamodel import regmap as R
from linklib import BAD_CLOSE, OK, Counters, Link, Script, status_words


def moved(link: Link, before: dict, after: dict) -> int:
    return link.lib.link_counters_moved(Counters(**before), Counters(**after))


def test_both_words_are_read_with_a_status():
    s1, s2 = status_words(rejected=0x1234, overruns=0x56, underruns=0x78, lost=0x9ABC)
    link = Link(Script().reply([s1]).reply([s2]), quad=True)
    status, c = link.counters()
    assert status == OK
    assert (c.rejected, c.overruns, c.underruns, c.write_lost) == (0x1234, 0x56, 0x78, 0x9ABC)
    assert [(f.addr, f.n) for f in link.frames] == [(R.LINK_STATUS, 1), (R.LINK_STATUS2, 1)]
    link.script.done()


def test_a_failed_counter_read_is_not_nothing_moved():
    # the second word fails on every try: the status is the failure, and nothing of the
    # first word is handed out either
    script = Script().reply([status_words(rejected=1)[0]])
    for _ in range(4):
        script.no_answer()
    link = Link(script)
    status, c = link.counters(fill=0x77)
    assert status == BAD_CLOSE
    assert (c.rejected, c.overruns, c.underruns, c.write_lost) == (0x77, 0x77, 0x77, 0x77)
    # the first word failing: the second is not read
    link = Link(Script().no_answer().no_answer().no_answer().no_answer())
    assert link.counters()[0] == BAD_CLOSE and len(link.frames) == 4
    link.script.done()


def test_a_counter_that_wrapped_has_moved():
    link = Link()
    zero = {"rejected": 0, "overruns": 0, "underruns": 0, "write_lost": 0}
    assert moved(link, zero, zero) == 0
    assert moved(link, zero | {"rejected": 0xFFFF}, zero) == 1
    assert moved(link, zero | {"overruns": 0xFF}, zero) == 1
    assert moved(link, zero | {"write_lost": 0xFFFF}, zero) == 1
    for name in ("rejected", "overruns", "write_lost"):
        assert moved(link, zero, zero | {name: 1}) == 1
        assert moved(link, zero | {name: 5}, zero | {name: 5}) == 0


def test_underruns_alone_have_not_moved():
    # a read that underran failed its own check and was sent again: no write was lost
    link = Link()
    zero = {"rejected": 0, "overruns": 0, "underruns": 0, "write_lost": 0}
    assert moved(link, zero, zero | {"underruns": 3}) == 0
    assert moved(link, zero | {"underruns": 0xFF}, zero) == 0


def test_the_layer_has_no_counter_read_without_a_status():
    text = (FIRMWARE / "link" / "fpga_link.h").read_text()
    assert "link_status(" not in text and "link_status2(" not in text
