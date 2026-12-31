"""A register write returns a status, and the frames a caller builds byte by byte live in a
diagnostics header that checks their size."""

import random
from ctypes import c_uint8, c_uint32

import pytest
from conftest import FIRMWARE

from fpgamodel import frame
from fpgamodel import regmap as R
from linklib import BAD_ARG, BAD_CLOSE, BAD_CRC, FRAME_BYTES, OK, TIMEOUT, Link, Script


def test_a_write_of_zero_or_257_words_in_one_frame_is_refused():
    link = Link(Script())
    assert link.write(R.PLAYBACK_LEN, []) == BAD_ARG
    for n in (0, 257, 0xFFFFFFFF):
        assert link.diag_header(R.CMD_WRITE, R.PLAYBACK_LEN, n)[0] == BAD_ARG
    assert not link.frames
    # 256 is a frame: its count byte is 0
    status, head = link.diag_header(R.CMD_WRITE, 0x0101, 256)
    assert status == OK and head == frame.header(R.CMD_WRITE, 0x0101, 256) and head[3] == 0


def test_a_burst_past_0xFFFF_writes_nothing():
    link = Link(Script())
    assert link.write(0xFFFF, [1, 2], incr=True) == BAD_ARG
    assert link.write(0xFF00, [0] * 257, incr=True) == BAD_ARG
    assert not link.frames
    # a count whose sum with the address wraps 32 bits is past the last address too (were
    # one taken, its first frame would hang, and the call end there)
    words = (c_uint32 * 256)()
    for addr, n in ((0xFFFF, 0xFFFFFFFF), (0xFFFF, 0xFFFF0002), (1, 0xFFFFFFFF), (0x0100, 0xFFFFFF00)):
        link = Link(Script().hang())
        assert link.lib.link_write(addr, words, n, 1) == BAD_ARG
        assert not link.frames
    link = Link(Script().write().write())
    assert link.write(0xFFFF, [1], incr=True) == OK
    assert link.write(0xFFFF, [1, 2]) == OK  # a fixed address never moves
    link.script.done()


def test_a_fixed_address_write_of_300_words_is_two_frames_at_one_address():
    words = list(range(300))
    link = Link(Script().write().write())
    assert link.write(R.pb_data(0), words) == OK
    assert [(f.addr, f.n, f.incr) for f in link.frames] == [(R.pb_data(0), 256, False), (R.pb_data(0), 44, False)]
    assert link.frames[0].words + link.frames[1].words == words
    link.script.done()


def test_a_hung_write_returns_timeout():
    link = Link(Script().hang().write())
    assert link.write(R.PLAYBACK_LEN, [5]) == TIMEOUT
    assert link.frames[0].timeout == 1020
    assert link.write(R.PLAYBACK_LEN, [5]) == OK  # the link stays usable
    # a burst stops at the frame that hung: what follows it is not sent out of order
    link = Link(Script().write().hang())
    assert link.write(R.pb_data(0), [0] * 600) == TIMEOUT and len(link.frames) == 2
    link.script.done()


def test_an_interior_byte_of_a_long_write_is_on_the_wire():
    rng = random.Random(7)
    words = [rng.getrandbits(32) for _ in range(256)]
    link = Link(Script().write(), quad=True)
    assert link.write(0x0101, words) == OK
    (f,) = link.frames
    sent, want = f.head + f.data, frame.write_frame(R.CMD_WRITE | R.CMD_QUAD, 0x0101, words)
    assert len(sent) == len(want) == 5 + 1024 + 2
    assert [i for i in range(len(want)) if sent[i] != want[i]] == []


def test_the_closing_byte_is_checked_before_the_crc():
    # the CRC passes and the closing byte does not: nobody answered
    link = Link(Script().reply([R.ID_VALUE], damage=(6, 0)))
    assert link.diag_read_frame(R.ID, 1)[0] == BAD_CLOSE
    # the CRC fails and the closing byte passes: a damaged frame
    link = Link(Script().reply([R.ID_VALUE], damage=(0, 0)))
    assert link.diag_read_frame(R.ID, 1)[0] == BAD_CRC
    # both fail, as with lanes at rest: nobody answered
    link = Link(Script().no_answer(0x00))
    assert link.diag_read_frame(R.ID, 1)[0] == BAD_CLOSE


def test_the_diagnostics_frames_check_their_count():
    link = Link(Script())
    for n in (0, 257):
        assert link.diag_read_frame(R.ID, n)[0] == BAD_ARG
    head = frame.header(R.CMD_WRITE, R.PLAYBACK_LEN, 1)
    assert link.diag_raw(head, b"", write=True)[0] == BAD_ARG
    assert link.diag_raw(head, bytes(FRAME_BYTES + 1), write=True)[0] == BAD_ARG
    assert link.diag_raw(head, FRAME_BYTES + 1, write=False)[0] == BAD_ARG
    assert not link.frames


def test_a_raw_frame_goes_out_as_its_bytes():
    # a write whose check byte is wrong, cut short in its CRC: no frame the layer would send
    head = bytearray(frame.header(R.CMD_WRITE, R.PLAYBACK_LEN, 1))
    head[4] ^= 0x01
    link = Link(Script().raw().raw(level=0x88).raw())
    assert link.diag_raw(bytes(head), b"\xba\xd0\x00\x01\x55", write=True) == (OK, b"")
    f = link.frames[0]
    assert (f.write, f.head, f.data) == (True, bytes(head), b"\xba\xd0\x00\x01\x55")
    # a raw read hands back what the lanes held
    assert link.diag_raw(bytes(head), 7, write=False) == (OK, b"\x88" * 7)
    # the longest frame fits
    assert link.diag_raw(bytes(head), bytes(FRAME_BYTES), write=True)[0] == OK
    link.script.done()


@pytest.mark.parametrize("name", ["link_header", "link_read_frame", "link_write1", "link_diag"])
def test_the_public_header_names_no_raw_frame(name):
    assert name not in (FIRMWARE / "link" / "fpga_link.h").read_text()
    assert "link_diag_raw" in (FIRMWARE / "link" / "fpga_link_diag.h").read_text()


def test_the_smallest_diagnostics_frames_are_frames():
    link = Link(Script().raw().raw(level=0x5A))
    status, head = link.diag_header(R.CMD_READ, R.ID, 1)
    assert status == OK and head == frame.header(R.CMD_READ, R.ID, 1)
    assert link.diag_raw(head, b"\x77", write=True) == (OK, b"")
    assert link.diag_raw(head, 1, write=False) == (OK, b"\x5a")
    assert [f.n_bytes for f in link.frames] == [1, 1]


def test_a_raw_frame_has_the_time_of_its_words():
    # the bytes count as the words they are part of, rounded up
    head = frame.header(R.CMD_WRITE, R.PLAYBACK_LEN, 1)
    sizes = {1: 1, 4: 1, 5: 2, 8: 2, 9: 3, 12: 3, 13: 4}
    link = Link(Script())
    for n in sizes:
        link.script.raw()
        assert link.diag_raw(head, bytes(n), write=True)[0] == OK
    assert [f.timeout for f in link.frames] == [1000 + 20 * words for words in sizes.values()]


def test_a_raw_read_fills_its_bytes_and_no_more():
    head = frame.header(R.CMD_READ, R.ID, 1)
    link = Link(Script().raw(level=0x11).raw(level=0x22))
    assert link.diag_raw(head, 40, write=False) == (OK, b"\x11" * 40)  # the frame holds 0x11 past byte 7
    buf = (c_uint8 * 8)(*([0xEE] * 8))
    assert link.lib.link_diag_raw(head, buf, 7, 0) == OK
    assert bytes(buf) == b"\x22" * 7 + b"\xee"
