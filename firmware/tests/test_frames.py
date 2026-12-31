"""The register layer's frames against the model's reference frame code, and the bound on a
frame's time."""

import random
import subprocess

import pytest
from conftest import FIRMWARE, script_errors_end_a_test

import linklib
from fpgamodel import frame
from fpgamodel import regmap as R
from hostcc import host_cc
from linklib import BAD_CLOSE, BAD_CRC, BUSY, OK, TIMEOUT, Config, Link, Script


def long_words(n: int) -> list[int]:
    return [(i * 2654435761 + 0x12345678) & 0xFFFFFFFF for i in range(n)]


def test_crc8_and_crc16_check_values():
    lib = linklib.load()
    assert lib.link_crc8(b"123456789", 9) == frame.crc8(b"123456789") == 0xFB
    assert lib.link_crc16(0xFFFF, b"123456789", 9) == frame.crc16(b"123456789") == 0x29B1


def test_table_crcs_equal_the_reference():
    lib, rng = linklib.load(), random.Random(1)
    for _ in range(1000):
        data = rng.randbytes(rng.randrange(0, 300))
        assert lib.link_crc8(data, len(data)) == frame.crc8(data)
        assert lib.link_crc16(0xFFFF, data, len(data)) == frame.crc16(data)
    # the CRC-16 continues from a value: header and words are fed in two calls
    head, body = rng.randbytes(5), rng.randbytes(64)
    assert lib.link_crc16(lib.link_crc16(0xFFFF, head, 5), body, 64) == frame.crc16(head + body)


WRITES = [
    (R.CMD_WRITE, R.ch(0, R.CODE_STEP_HI), [1]),
    (R.CMD_WRITE | R.CMD_INCR, R.ch(0, R.CARR_STEP), [0x40000000, 0x2BA5E354]),
    (R.CMD_WRITE | R.CMD_QUAD, 0x0100, [0xABCD]),
    (R.CMD_WRITE | R.CMD_INCR | R.CMD_QUAD, 0x0101, [1, 2, 3]),
    (R.CMD_WRITE, R.dump_ack(17), [0xFFFFFFFF]),
    (R.CMD_WRITE, 0x0101, long_words(256)),  # the count byte is 0
]


@pytest.mark.parametrize(("cmd", "addr", "words"), WRITES)
def test_write_frames_are_the_reference_bytes(cmd, addr, words):
    link = Link(Script().write(), quad=bool(cmd & R.CMD_QUAD))
    link.write(addr, words, incr=bool(cmd & R.CMD_INCR))
    link.script.done()
    (f,) = link.frames
    assert f.head + f.data == frame.write_frame(cmd, addr, words)
    assert f.n_bytes == 4 * len(words) + 2


READS = [
    (R.CMD_READ, R.ID, [R.ID_VALUE]),
    (R.CMD_READ | R.CMD_INCR, R.ID, [R.ID_VALUE, R.VERSION_ALL]),
    (R.CMD_READ | R.CMD_INCR | R.CMD_QUAD, 0x120F, [5, 0xFFFFFFFF, 2, 3, 0xFFFFFFFC, 5, 6, 0x02000005]),
    (R.CMD_READ, 0x0101, long_words(256)),
]


@pytest.mark.parametrize(("cmd", "addr", "words"), READS)
def test_read_frames_are_the_reference_bytes(cmd, addr, words):
    link = Link(Script().reply(words), quad=bool(cmd & R.CMD_QUAD))
    status, got = link.diag_read_frame(addr, len(words), incr=bool(cmd & R.CMD_INCR))
    link.script.done()
    assert (status, got) == (OK, words)
    (f,) = link.frames
    assert f.head == frame.header(cmd, addr, len(words)) and f.n_bytes == 4 * len(words) + 3


def test_an_underrun_mark_is_a_crc_failure_with_a_closing_byte_that_passes():
    link = Link(Script().bad_crc([0]))
    assert link.diag_read_frame(R.ID, 1)[0] == BAD_CRC


def test_lanes_at_rest_fail_on_the_closing_byte():
    for level in (0x00, 0x88):  # one lane pulled down; four lanes while the FPGA is in reset
        link = Link(Script().no_answer(level))
        assert link.diag_read_frame(R.ID, 1)[0] == BAD_CLOSE


def test_long_bursts_go_as_frames_of_at_most_256_words():
    big = long_words(600)
    link = Link(Script().write().write().write())
    link.write(0x0101, big)  # a fixed address: every frame to the same one
    assert [(f.cmd, f.addr, f.n) for f in link.frames] == [(0x81, 0x0101, 256)] * 2 + [(0x81, 0x0101, 88)]
    assert [f.words[0] for f in link.frames] == [big[0], big[256], big[512]]
    link = Link(Script().write().write())
    link.write(0x0040, big[:257], incr=True)  # auto-increment: 256 further on
    assert [(f.cmd, f.addr, f.n) for f in link.frames] == [(0xC1, 0x0040, 256), (0xC1, 0x0140, 1)]
    assert link.frames[1].words == [big[256]]
    link = Link(Script().reply(big[:256]).reply(big[256:512]).reply(big[512:]))
    assert link.read(0x2000, 600, incr=True) == (OK, big)
    assert [(f.cmd, f.addr, f.n) for f in link.frames] == [
        (0x41, 0x2000, 256), (0x41, 0x2100, 256), (0x41, 0x2200, 88),
    ]  # fmt: skip
    assert link.read_failures() == 0
    link.script.done()


def test_a_read_nobody_answers_fails_on_every_try():
    link = Link(Script().no_answer().no_answer().no_answer().no_answer())
    status, words = link.read(R.ID, 1, fill=77)
    assert (status, words) == (BAD_CLOSE, [77])
    assert len(link.frames) == 4 and link.read_failures() == 4
    link.script.done()


def test_a_damaged_frame_is_sent_again_and_passes():
    words = [R.ID_VALUE, R.VERSION_ALL]
    link = Link(Script().reply(words, damage=(1, 4)).bad_crc([0, 0]).reply(words), quad=True)
    assert link.read(R.ID, 2, incr=True) == (OK, words)
    assert len(link.frames) == 3 and link.read_failures() == 2
    link.script.done()


def test_command_bytes():
    cases = [  # quad, incr, write -> command
        (False, True, False, 0x41), (False, False, False, 0x01), (False, False, True, 0x81),
        (False, True, True, 0xC1), (True, True, False, 0x61), (True, False, True, 0xA1),
    ]  # fmt: skip
    for quad, incr, write, cmd in cases:
        link = Link(Script().write() if write else Script().reply([7]), quad=quad)
        if write:
            link.write(0x0100, [0xABCD], incr=incr)
        else:
            link.read(0x0100, 1, incr=incr)
        assert link.frames[0].cmd == cmd


# ---- the bound on a frame ----


def test_a_hung_frame_returns_timeout_and_the_link_stays_usable():
    link = Link(Script().hang().reply([R.ID_VALUE]))
    assert link.diag_read_frame(R.ID, 1)[0] == TIMEOUT
    assert link.diag_read_frame(R.ID, 1) == (OK, [R.ID_VALUE])
    link.script.done()


def test_the_timeout_grows_with_the_frame():
    # 1 ms and 20 us a word, in ticks of the transport's clock
    for ticks_per_ms in (1000, 64000, 260000):
        link = Link(Script().reply([0]).reply([0] * 256).write(), ticks_per_ms=ticks_per_ms)
        link.diag_read_frame(R.ID, 1)
        link.diag_read_frame(R.ID, 256)
        link.write(R.PLAYBACK_LEN, [0] * 10)
        assert [f.timeout for f in link.frames] == [
            ticks_per_ms * us // 1000 for us in (1020, 1000 + 20 * 256, 1200)
        ]


def test_a_timeout_spans_the_wrap():
    # the clock passes 2^32 while the frame hangs; the next frame still gets its whole bound
    script = Script(clock=0xFFFFFF00).hang().reply([5])
    link = Link(script)
    assert link.diag_read_frame(R.ID, 1)[0] == TIMEOUT
    assert script.clock > 0xFFFFFFFF and script._now() < 0x1000
    assert link.diag_read_frame(R.ID, 1) == (OK, [5])
    assert [f.timeout for f in link.frames] == [1020, 1020]


def test_a_second_entry_stops_a_debug_build():
    link = Link(Script().reply([1]))
    nested = []
    link.script.on_start = lambda f: nested.append(link.diag_read_frame(R.VERSION, 1)[0])
    assert link.diag_read_frame(R.ID, 1) == (OK, [1])
    # the frame begun inside the first never reached the script
    assert nested == [BUSY] and len(link.frames) == 1
    assert len(link.stops) == 1 and "one owner" in link.stops[0]
    link.script.done()


def test_a_release_build_has_no_guard(tmp_path):
    obj = tmp_path / "fpga_link.o"
    host_cc("-O2", "-c", FIRMWARE / "link" / "fpga_link.c", "-o", obj)
    symbols = subprocess.run(["nm", str(obj)], check=True, capture_output=True, text=True).stdout
    assert "link_crc16" in symbols and "link_debug_stop" not in symbols


def test_the_fake_holds_the_true_status_width():
    assert linklib.status_words(rejected=0xFFFF, overruns=0xFF, underruns=1, lost=0xFFFF) == (0x01FFFFFF, 0xFFFF)
    for too_wide in ({"rejected": 0x10000}, {"overruns": 0x100}, {"underruns": 0x100}, {"lost": 0x10000}):
        with pytest.raises(ValueError, match="-bit counter"):
            linklib.status_words(**too_wide)


def test_the_wire_reports_a_frame_the_script_did_not_expect():
    link = Link(Script())
    link.diag_read_frame(R.ID, 1)
    with pytest.raises(AssertionError, match="beyond the script"):
        link.script.done()
    link.script.errors.clear()  # seen: every test's script is asked for its errors at the end


def test_a_script_left_with_errors_fails_its_test_unasked():
    # what every test of this folder runs inside, here around a script of its own
    end = script_errors_end_a_test()
    next(end)
    link = Link(Script())
    link.diag_read_frame(R.ID, 1)
    with pytest.raises(AssertionError, match="beyond the script"):
        next(end)
    assert not link.script.errors  # told once


def test_the_default_limits():
    config = Config.in_dll(linklib.load(), "LINK_CONFIG_DEFAULT")
    assert {name: getattr(config, name) for name, _ in Config._fields_} == {
        "read_tries": 4, "frame_base_us": 1000, "frame_word_us": 20, "unanswered_limit": 8,
        "open_timeout_ms": 2000, "torn_tries": 3, "set_tries": 3, "uncovered_max": 4,
    }  # fmt: skip
