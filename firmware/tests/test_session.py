"""A session with the FPGA: opened by the readiness procedure, ended by silence."""

import itertools

import pytest

from fpgamodel import frame
from fpgamodel import regmap as R
from linklib import (
    BAD_ARG,
    BAD_CLOSE,
    IMAGE,
    NOT_READY,
    OK,
    RESET_TO_ZERO,
    SESSION_OVER,
    STATE,
    Link,
    Registers,
    Step,
    status_words,
)  # fmt: skip


def opened(quad: bool = False, **limits) -> tuple[Link, Registers]:
    fpga = Registers()
    link = Link(fpga, quad=quad, **limits)
    status, session = link.open()
    assert status == OK and session.number == 1
    return link, fpga


@pytest.mark.parametrize("quad", [False, True])
def test_open_follows_the_readiness_procedure(quad):
    fpga = Registers()
    link = Link(fpga, quad=quad)
    status, s = link.open()
    assert status == OK
    lanes = R.CMD_QUAD if quad else 0
    read, write = R.CMD_READ | lanes, R.CMD_WRITE | lanes
    frames = [(f.cmd, f.addr, f.words if f.write else f.n) for f in link.frames]
    probe = frames[2][2][0]
    assert probe != 0
    assert frames == [
        # the identity, on one lane whatever the build: the two frames that are safe to
        # send to an FPGA coming out of reset
        (R.CMD_READ, R.ID, 1),
        (R.CMD_READ, R.VERSION, 1),
        # a soft reset that is known to have landed
        (write, R.PLAYBACK_LEN, [probe]),
        (read, R.PLAYBACK_LEN, 1),
        (write, R.CTRL, [R.CTRL_RESET]),
        (read, R.PLAYBACK_LEN, 1),
        (read, R.CTRL, 1),
        # the image's dimensions
        (read, R.N_CHANNELS, 1),
        (read, R.N_SUMS, 1),
        (read, R.N_INPUTS, 1),
        (read, R.CODE_LEN_MAX, 1),
        (read, R.CODE_EPOCHS, 1),
        (read, R.BUILD_ID, 1),
        (read, R.INPUT_FMT, 1),
        # the counters' baseline
        (read, R.LINK_STATUS, 1),
        (read, R.LINK_STATUS2, 1),
    ]
    assert link.frames[0].head == bytes.fromhex("01000001C0") == frame.header(R.CMD_READ, R.ID, 1)
    assert link.frames[1].head == bytes.fromhex("01000101D5")
    assert fpga.resets == 1
    assert (s.n_channels, s.n_sums, s.n_inputs, s.code_len_max, s.build_id, s.input_fmt) == (
        10, 8, 2, 10230, 0x1B859A70, 0,
    )  # fmt: skip
    b = s.baseline
    assert (b.rejected, b.overruns, b.underruns, b.write_lost) == (0, 0, 0, 0)
    assert link.lib.link_session_over() == 0


def test_open_waits_for_the_identity_and_gives_up():
    fpga = Registers()
    fpga.regs[R.VERSION] = R.VERSION_ALL ^ 0x100  # an image of another map
    link = Link(fpga)
    status, s = link.open()
    assert status == NOT_READY and s.number == 0
    # two seconds of polls, ten milliseconds apart, and not one write
    assert 2_000_000 <= fpga.clock < 2_050_000
    assert not any(f.write for f in link.frames)
    assert {(f.cmd, f.addr) for f in link.frames} == {(R.CMD_READ, R.ID), (R.CMD_READ, R.VERSION)}
    polls = [f.start for f in link.frames if f.addr == R.ID]
    assert 150 <= len(polls) <= 201
    assert all(9_000 <= b - a <= 12_000 for a, b in itertools.pairwise(polls))
    assert link.lib.link_session_over() == 1


FEATURES = (
    R.VERSION_LATCH, R.VERSION_START_SAMPLE, R.VERSION_QUAD_LINK, R.VERSION_EVENT_STAMP,
    R.VERSION_CHECKED_FRAMES,
)  # fmt: skip


@pytest.mark.parametrize(
    ("register", "value"),
    [
        # a word that is not the receiver's, by one bit at either end and by all of them
        (R.ID, R.ID_VALUE ^ 1),
        (R.ID, R.ID_VALUE ^ 0x80000000),
        (R.ID, 0),
        (R.ID, R.VERSION_ALL),
        # each feature this code uses, missing from the image; one it does not know, there
        *((R.VERSION, R.VERSION_ALL & ~bit) for bit in FEATURES),
        (R.VERSION, R.VERSION_ALL | 1 << 21),
        (R.VERSION, R.VERSION_BASE),
        # another map with every feature
        (R.VERSION, R.VERSION_ALL ^ 0x100),
        (R.VERSION, R.VERSION_ALL ^ 1),
        (R.VERSION, R.ID_VALUE),
    ],
)
def test_no_other_identity_is_taken(register, value):
    fpga = Registers()
    fpga.regs[register] = value
    link = Link(fpga, open_timeout_ms=30)
    status, s = link.open()
    assert status == NOT_READY and s.number == 0
    assert not any(f.write for f in link.frames)
    assert {(f.cmd, f.addr) for f in link.frames} == {(R.CMD_READ, R.ID), (R.CMD_READ, R.VERSION)}
    assert link.lib.link_session_over() == 1


def test_the_identity_is_the_two_words_whole():
    assert R.VERSION_ALL == R.VERSION_BASE | sum(FEATURES) == 0x001F0500
    assert R.ID_VALUE == int.from_bytes(b"PGNS", "big")


def test_open_takes_an_identity_that_comes_late():
    # the FPGA is being configured for the first 300 ms: nobody answers, and then it does
    fpga = Registers()
    fpga.silent = True
    link = Link(fpga)
    fpga.on_start = lambda f: setattr(fpga, "silent", fpga.clock < 300_000)
    status, s = link.open()
    assert status == OK and s.number == 1 and fpga.clock >= 300_000
    assert link.read(R.ID, 1) == (OK, [R.ID_VALUE])


def test_a_reset_that_did_not_land_is_reported():
    fpga = Registers()
    fpga.reset_to_zero = ()  # the reset frame was cut: the register keeps its value
    link = Link(fpga)
    assert link.open()[0] == STATE and fpga.resets == 1
    assert link.lib.link_session_over() == 1
    # the probe value did not land either: the same status, and no reset was written
    fpga = Registers()
    fpga.stuck = {R.PLAYBACK_LEN}
    link = Link(fpga)
    assert link.open()[0] == STATE and fpga.resets == 0
    # CTRL not zero after the reset
    fpga = Registers()
    fpga.stuck = {R.CTRL}
    fpga.regs[R.CTRL] = R.CTRL_ENABLE
    assert Link(fpga).open()[0] == STATE


@pytest.mark.parametrize(
    ("register", "value"),
    [(R.N_CHANNELS, 0), (R.N_CHANNELS, 33), (R.N_SUMS, 7), (R.N_SUMS, 0), (R.N_INPUTS, 3), (R.N_INPUTS, 0),
     (R.CODE_LEN_MAX, 3), (R.CODE_LEN_MAX, 16353), (R.CODE_LEN_MAX, 0xFFFFFFFF),
     (R.CODE_EPOCHS, 0), (R.CODE_EPOCHS, 2), (R.CODE_EPOCHS, 4)],
)  # fmt: skip
def test_an_unsupported_shape_is_refused(register, value):
    fpga = Registers()
    fpga.regs[register] = value
    link = Link(fpga)
    status, s = link.open()
    assert status == BAD_ARG and s.number == 0
    assert link.lib.link_session_over() == 1


@pytest.mark.parametrize(
    ("register", "value"),
    [(R.N_CHANNELS, 1), (R.N_CHANNELS, 32), (R.N_SUMS, 6), (R.N_INPUTS, 1), (R.CODE_LEN_MAX, R.CH_CODE_LEN_MIN),
     (R.CODE_LEN_MAX, 16352)],
)  # fmt: skip
def test_the_shapes_at_the_edges_are_taken(register, value):
    fpga = Registers()
    fpga.regs[register] = value
    assert Link(fpga).open()[0] == OK


def test_a_read_that_fails_inside_open_is_its_status():
    fpga = Registers()
    fpga.faults = {7 + i: Step("no_answer") for i in range(4)}  # N_CHANNELS, on every try
    link = Link(fpga)
    assert link.open()[0] == BAD_CLOSE
    assert link.lib.link_session_over() == 1


def test_the_session_number_counts():
    link, fpga = opened()
    for number in (2, 3):
        status, s = link.open()
        assert status == OK and s.number == number
    # a failed open takes no number
    fpga.regs[R.N_SUMS] = 7
    assert link.open()[0] == BAD_ARG
    fpga.regs[R.N_SUMS] = 8
    assert link.open()[1].number == 4


def test_the_baseline_is_the_reading_after_the_reset():
    fpga = Registers()
    fpga.reset_to_zero = tuple(a for a in RESET_TO_ZERO if a != R.LINK_STATUS)
    fpga.regs[R.LINK_STATUS] = status_words(underruns=3)[0]
    status, s = Link(fpga).open()
    assert status == OK and s.baseline.underruns == 3


def test_eight_unanswered_frames_end_the_session():
    link, fpga = opened()
    fpga.silent = True
    assert link.read(R.DUMP_PENDING, 1)[0] == BAD_CLOSE  # four frames
    assert link.lib.link_session_over() == 0
    assert link.diag_read_frame(R.DUMP_PENDING, 1)[0] == BAD_CLOSE  # seven
    assert link.diag_read_frame(R.DUMP_PENDING, 1)[0] == BAD_CLOSE
    assert link.diag_read_frame(R.DUMP_PENDING, 1)[0] == BAD_CLOSE
    assert link.lib.link_session_over() == 0
    n = len(link.frames)
    # the eighth ends it, in the middle of a read's tries
    assert link.read(R.DUMP_PENDING, 1)[0] == SESSION_OVER
    assert len(link.frames) == n + 1 and link.lib.link_session_over() == 1
    # and then no call sends a frame
    assert link.read(R.ID, 1)[0] == SESSION_OVER
    assert link.write(R.PLAYBACK_LEN, [1]) == SESSION_OVER
    assert link.counters()[0] == SESSION_OVER
    assert len(link.frames) == n + 1


def test_frames_that_time_out_are_unanswered_too():
    link, fpga = opened(unanswered_limit=3)
    fpga.faults = {len(link.frames) + i: Step("hang") for i in range(3)}
    assert link.read(R.ID, 1)[0] == SESSION_OVER
    assert link.lib.link_session_over() == 1


def test_a_reload_ends_the_session():
    link, fpga = opened()
    fpga.silent = True
    assert link.read(R.DUMP_PENDING, 1)[0] == BAD_CLOSE
    assert link.read(R.DUMP_PENDING, 1)[0] == SESSION_OVER
    # the new image answers, with its registers as a configuration leaves them
    fpga.silent = False
    fpga.regs = dict(IMAGE)
    n = len(link.frames)
    assert link.read(R.ID, 1)[0] == SESSION_OVER
    assert link.write(R.CTRL, [R.CTRL_ENABLE]) == SESSION_OVER
    assert len(link.frames) == n
    status, s = link.open()
    assert status == OK and s.number == 2 and link.lib.link_session_over() == 0
    assert link.read(R.ID, 1) == (OK, [R.ID_VALUE])


def test_an_answered_frame_restarts_the_count():
    link, fpga = opened()
    for _ in range(5):
        fpga.silent = True
        for _ in range(7):
            assert link.diag_read_frame(R.ID, 1)[0] == BAD_CLOSE
        fpga.silent = False
        assert link.diag_read_frame(R.ID, 1)[0] == OK
    assert link.lib.link_session_over() == 0
    # a frame that failed its CRC was answered: somebody is there
    for _ in range(3):
        fpga.silent = True
        for _ in range(7):
            assert link.diag_read_frame(R.ID, 1)[0] == BAD_CLOSE
        fpga.silent = False
        fpga.faults = {len(link.frames): Step("bad_crc", [0])}
        link.diag_read_frame(R.ID, 1)
    assert link.lib.link_session_over() == 0


def test_the_polls_and_the_timeout_are_kept_to_the_tick():
    # 100 ticks a millisecond; a poll is two frames of 100 ticks and a wait of 10 ms, and
    # the time is looked at after the frames: at 200, 1400, 2600, 3800 and 5000 ticks
    fpga = Registers()
    fpga.spin_ticks = 1
    fpga.regs[R.VERSION] = R.VERSION_ALL ^ 0x100
    link = Link(fpga, ticks_per_ms=100, open_timeout_ms=50)
    assert link.open()[0] == NOT_READY
    polls = [f for f in link.frames if f.addr == R.ID]
    assert [f.start for f in polls] == [1200 * i for i in range(5)]
    # one tick more of patience is one more poll
    fpga = Registers()
    fpga.spin_ticks = 1
    fpga.regs[R.VERSION] = R.VERSION_ALL ^ 0x100
    link = Link(fpga, ticks_per_ms=100, open_timeout_ms=50)
    link.script.clock = 0
    fpga.frame_ticks = 99  # the fifth look comes at 4990 ticks
    assert link.open()[0] == NOT_READY
    assert len([f for f in link.frames if f.addr == R.ID]) == 6


def test_starting_the_link_again_forgets_the_silence_and_the_end():
    link, fpga = opened()
    fpga.silent = True
    for _ in range(7):
        assert link.diag_read_frame(R.DUMP_PENDING, 1)[0] == BAD_CLOSE
    # seven frames without an answer are behind it: a link started again has eight to go
    fpga = Registers()
    fpga.silent = True
    link = Link(fpga)
    for _ in range(7):
        assert link.diag_read_frame(R.DUMP_PENDING, 1)[0] == BAD_CLOSE
    assert link.lib.link_session_over() == 0
    assert link.diag_read_frame(R.DUMP_PENDING, 1)[0] == BAD_CLOSE
    assert link.lib.link_session_over() == 1
    # and a link started after a session ended is not over
    assert Link(Registers()).lib.link_session_over() == 0


def test_a_new_session_counts_its_silence_from_nothing():
    link, fpga = opened(read_tries=8)
    fpga.silent = True
    for _ in range(7):
        assert link.diag_read_frame(R.DUMP_PENDING, 1)[0] == BAD_CLOSE
    fpga.silent = False
    # the open's first counted read (after the two identity reads and the probe's write)
    # goes unanswered seven times and passes on its eighth try: one short of the limit
    n = len(link.frames)
    fpga.faults = {n + 3 + i: Step("no_answer") for i in range(7)}
    status, s = link.open()
    assert status == OK and s.number == 2 and not fpga.faults


# the longest frame of the defaults is 1,000 + 256 * 20 us
FRAME_US = 6120
HALF = 1 << 31


@pytest.mark.parametrize(
    ("ticks_per_ms", "config", "taken"),
    [
        (1000, {"read_tries": 0}, False),
        (1000, {"read_tries": 1}, True),
        (0, {}, False),  # a clock that does not count
        (1, {}, True),
        # the open timeout, at the two tick rates of the board's timer: the last that fits
        # under half the counter's range and the first that does not
        (260_000, {"open_timeout_ms": 8259}, True),
        (260_000, {"open_timeout_ms": 8260}, False),
        (64_000, {"open_timeout_ms": 33554}, True),
        (64_000, {"open_timeout_ms": 33555}, False),
        (260_000, {"open_timeout_ms": 16520}, False),  # past the whole range: 232,704 ticks are left
        # the longest frame's own time
        (260_000, {"frame_base_us": 8_259_552, "frame_word_us": 0, "read_tries": 1}, True),
        (260_000, {"frame_base_us": 8_259_553, "frame_word_us": 0, "read_tries": 1}, False),
        (260_000, {"frame_base_us": 0, "frame_word_us": 32_263, "read_tries": 1}, True),
        (260_000, {"frame_base_us": 0, "frame_word_us": 32_264, "read_tries": 1}, False),
        (260_000, {"frame_base_us": 9_000_000}, False),
        # the tries of a read, each a frame's time
        (260_000, {"read_tries": 1349}, True),
        (260_000, {"read_tries": 1350}, False),
        (64_000, {"read_tries": 5482}, True),
        (64_000, {"read_tries": 5483}, False),
        (1000, {"read_tries": 0xFFFFFFFF}, False),
        (1000, {"read_tries": 1 << 29}, False),  # 765 * 2^32 ticks: the low word alone is 0
        # nothing here overflows on the way to the answer
        (0xFFFFFFFF, {"frame_base_us": 0xFFFFFFFF, "frame_word_us": 0xFFFFFFFF}, False),
        (0xFFFFFFFF, {"open_timeout_ms": 0xFFFFFFFF}, False),
        (0xFFFFFFFF, {"open_timeout_ms": 0, "frame_base_us": 0, "frame_word_us": 0}, True),
    ],
)
def test_a_configuration_the_link_cannot_keep_is_refused(ticks_per_ms, config, taken):
    # the figures are the bounds themselves, made here in whole numbers
    c = {"read_tries": 4, "frame_base_us": 1000, "frame_word_us": 20, "open_timeout_ms": 2000} | config
    frame = (c["frame_base_us"] + 256 * c["frame_word_us"]) * ticks_per_ms // 1000
    fits = max(frame, c["read_tries"] * frame, c["open_timeout_ms"] * ticks_per_ms) < HALF
    assert taken == (fits and c["read_tries"] > 0 and ticks_per_ms > 0)
    fpga = Registers()
    link = Link(fpga, ticks_per_ms=ticks_per_ms, **config)
    assert link.init_status == (OK if taken else BAD_ARG)
    if taken:
        return
    # nothing goes out: a read or a write finds no session, and the open refuses
    assert link.lib.link_session_over() == 1
    assert link.read(R.ID, 1) == (SESSION_OVER, [0xA5A5A5A5])
    assert link.write(R.PLAYBACK_LEN, [1]) == SESSION_OVER
    status, counters = link.counters(fill=0x55)
    assert status == SESSION_OVER and counters.rejected == 0x55
    status, s = link.open()
    assert status == BAD_ARG and s.number == 0
    assert not link.frames and link.lib.link_session_over() == 1
    # the same link started with a configuration it can keep
    link.transport.ticks_per_ms = 1000
    link.config.read_tries, link.config.frame_base_us, link.config.frame_word_us = 4, 1000, 20
    link.config.open_timeout_ms = 2000
    assert link.init() == OK and link.open()[0] == OK


def test_the_defaults_fit_the_board_s_clocks():
    for ticks_per_ms in (1000, 64_000, 260_000):
        assert Link(Registers(), ticks_per_ms=ticks_per_ms).init_status == OK
    assert FRAME_US * 260_000 // 1000 == 1_591_200
