"""Programming a slot: the documented order, every step that can be checked is checked, and
nothing is enabled on a doubt."""

from ctypes import byref

import pytest

from fpgamodel import regmap as R
from linklib import (
    BAD_ARG,
    BAD_CLOSE,
    BUSY,
    MOVED,
    OK,
    SESSION_OVER,
    STATE,
    Link,
    Registers,
    SlotJob,
    Step,
    slot_cfg,
    status_words,
)  # fmt: skip

L5_WORDS = 320  # 10,230 chips, 32 a word


def words(n: int, seed: int) -> list[int]:
    return [(i * 2654435761 + seed) & 0xFFFFFFFF for i in range(n)]


def l5_cfg(**changes):
    fields = {
        "input": 1, "code_len": 10230, "code_step_hi": 1, "carr_step": 0x40000000,
        "code_step": 0x2BA5E354, "carr_phase": 0x11111111, "code_frac": 0x22222222,
        "code_chip": 0x333, "integ": 1,
    } | changes  # fmt: skip
    return slot_cfg(words(L5_WORDS, 1), words(L5_WORDS, 2), **fields)


def ca_cfg(**changes):
    fields = {"input": 0, "code_len": 1023, "carr_step": 5, "code_step": 6, "integ": 20} | changes
    return slot_cfg(words(32, 3), **fields)


def opened(quad: bool = False, image: dict | None = None) -> tuple[Link, Registers, int]:
    fpga = Registers()
    fpga.regs |= image or {}
    link = Link(fpga, quad=quad)
    assert link.open()[0] == OK
    return link, fpga, len(link.frames)


def sent(link: Link, start: int) -> list[tuple]:
    """The frames from `start` on: W or R, the address, a write's words or a read's count,
    auto-increment."""
    return [
        ("W" if f.write else "R", f.addr, f.words if f.write else f.n, f.incr) for f in link.frames[start:]
    ]


def expected_frames(k: int, code, data, cfg, block: int = 256) -> list[tuple]:
    def ch(offset):
        return R.ch(k, offset)

    def load(base, code_words):
        # the address written and read back, then each block with the address read after it
        frames = [("W", ch(R.CODE_WR_ADDR), [base], False), ("R", ch(R.CODE_WR_ADDR), 1, False)]
        for i in range(0, len(code_words), block):
            frames += [
                ("W", ch(R.CODE_WR_DATA), code_words[i : i + block], False),
                ("R", ch(R.CODE_WR_ADDR), 1, False),
            ]
        return frames

    counters = [("R", R.LINK_STATUS, 1, False), ("R", R.LINK_STATUS2, 1, False)]
    return [
        *counters,
        ("R", ch(R.CH_CTRL), 1, False),
        ("W", ch(R.CH_CODE_LEN), [cfg.code_len], False),
        ("R", ch(R.CH_CODE_LEN), 1, False),
        *load(0, code),
        *(load(R.CODE_WR_DATA_CODE, data) if data else []),
        ("W", ch(R.CODE_STEP_HI), [cfg.code_step_hi], False),
        ("W", ch(R.CARR_STEP), [cfg.carr_step, cfg.code_step], True),
        ("W", ch(R.CARR_PHASE), [cfg.carr_phase, cfg.code_frac, cfg.code_chip], True),
        ("W", ch(R.CH_INTEG), [cfg.integ], False),
        ("R", ch(R.CH_INTEG), 1, False),
        *counters,
        ("W", ch(R.CH_CTRL), [R.ch_ctrl(True, cfg.input)], False),
        ("R", ch(R.CH_CTRL), 1, False),
    ]


@pytest.mark.parametrize("quad", [False, True])
def test_the_frames_are_the_readmes_order(quad):
    link, fpga, start = opened(quad)
    cfg = l5_cfg()
    assert link.lib.link_slot_program(9, byref(cfg)) == OK
    assert sent(link, start) == expected_frames(9, words(L5_WORDS, 1), words(L5_WORDS, 2), cfg)
    assert all(f.quad == quad for f in link.frames[start:])
    # the enable carries the input: bits 3:2 of CH_CTRL
    assert fpga.regs[R.ch(9, R.CH_CTRL)] == 0b0101
    # a slot without a data code, in the map's first slot
    start = len(link.frames)
    cfg = ca_cfg()
    assert link.lib.link_slot_program(0, byref(cfg)) == OK
    assert sent(link, start) == expected_frames(0, words(32, 3), None, cfg)
    assert fpga.regs[R.ch(0, R.CH_CTRL)] == 0b0001
    link.script.done()


def test_an_enabled_slot_is_not_programmed():
    link, fpga, start = opened()
    fpga.regs[R.ch(2, R.CH_CTRL)] = R.ch_ctrl(True, 0)
    cfg = ca_cfg()
    assert link.lib.link_slot_program(2, byref(cfg)) == STATE
    assert not any(f.write for f in link.frames[start:])
    assert link.frames[-1].addr == R.ch(2, R.CH_CTRL)


@pytest.mark.parametrize(
    ("k", "changes", "image"),
    [
        (0, {"input": 2}, {}),
        (0, {"input": 1}, {R.N_INPUTS: 1}),
        (10, {}, {}),
        (-1, {}, {}),
        (0, {"code_len": 3}, {}),
        (0, {"code_len": 10231}, {}),
        (0, {"integ": 0}, {}),
        (0, {"integ": 21}, {}),
        (0, {}, {R.N_SUMS: 6}),  # a data code in a build that has none
    ],
)
def test_an_input_past_n_inputs_is_refused_before_any_frame(k, changes, image):
    link, _, start = opened(image=image)
    cfg = l5_cfg(**changes)
    assert link.lib.link_slot_program(k, byref(cfg)) == BAD_ARG
    assert len(link.frames) == start


def test_the_last_slot_and_the_edges_are_taken():
    link, _, _ = opened(image={R.N_CHANNELS: 32, R.N_SUMS: 6})
    for changes in ({"code_len": 4}, {"code_len": 10230, "integ": 1}, {"integ": 20}):
        cfg = slot_cfg(words(L5_WORDS, 1), **({"code_len": 1023, "integ": 1} | changes))
        assert link.lib.link_slot_program(31, byref(cfg)) == OK
        link.script.regs[R.ch(31, R.CH_CTRL)] = 0  # as after a session's reset


def test_a_code_takes_the_words_of_its_length():
    # 4 chips are one word, 33 are two, 1023 are 32
    link, _, _ = opened()
    for code_len, n in ((4, 1), (32, 1), (33, 2), (1023, 32)):
        start = len(link.frames)
        cfg = slot_cfg(words(L5_WORDS, 1), code_len=code_len, integ=1)
        assert link.lib.link_slot_program(3, byref(cfg)) == OK
        data = [f for f in link.frames[start:] if f.write and f.addr == R.ch(3, R.CODE_WR_DATA)]
        assert [len(f.words) for f in data] == [n]
        link.script.regs[R.ch(3, R.CH_CTRL)] = 0


def test_counters_that_moved_leave_the_slot_disabled():
    for moved in ({"rejected": 1}, {"overruns": 1}, {"lost": 1}):
        link, fpga, start = opened()
        # the count moves while the slot's words go out
        def on_start(f, fpga=fpga, moved=moved):
            if f.write and f.addr == R.ch(4, R.CH_INTEG):
                fpga.regs[R.LINK_STATUS], fpga.regs[R.LINK_STATUS2] = status_words(**moved)

        fpga.on_start = on_start
        cfg = ca_cfg()
        assert link.lib.link_slot_program(4, byref(cfg)) == MOVED
        assert not any(f.addr == R.ch(4, R.CH_CTRL) and f.write for f in link.frames[start:])
        assert fpga.regs.get(R.ch(4, R.CH_CTRL), 0) == 0
    # read underruns alone are no doubt about a write
    link, fpga, _ = opened()
    fpga.on_start = lambda f: fpga.regs.__setitem__(R.LINK_STATUS, status_words(underruns=2)[0])
    cfg = ca_cfg()
    assert link.lib.link_slot_program(4, byref(cfg)) == OK


def test_an_enable_that_did_not_land_is_reported_and_not_repeated():
    link, fpga, start = opened()
    fpga.stuck = {R.ch(5, R.CH_CTRL)}
    cfg = ca_cfg()
    assert link.lib.link_slot_program(5, byref(cfg)) == STATE
    enables = [f for f in link.frames[start:] if f.write and f.addr == R.ch(5, R.CH_CTRL)]
    assert len(enables) == 1
    # enabled on another input than asked for is not what was written either
    link, fpga, _ = opened()
    fpga.stuck = {R.ch(5, R.CH_CTRL)}
    fpga.on_start = lambda f: (
        fpga.regs.__setitem__(R.ch(5, R.CH_CTRL), R.ch_ctrl(True, 0))
        if f.write and f.addr == R.ch(5, R.CH_CTRL) else None
    )  # fmt: skip
    cfg = l5_cfg()
    assert link.lib.link_slot_program(5, byref(cfg)) == STATE


def test_a_write_address_that_did_not_land_stops_the_load():
    link, fpga, start = opened()
    fpga.stuck = {R.ch(6, R.CODE_WR_ADDR)}
    fpga.regs[R.ch(6, R.CODE_WR_ADDR)] = 7
    cfg = ca_cfg()
    assert link.lib.link_slot_program(6, byref(cfg)) == STATE
    assert not any(f.addr == R.ch(6, R.CODE_WR_DATA) for f in link.frames[start:])


def test_a_read_that_fails_is_the_status_and_nothing_is_enabled():
    link, fpga, start = opened()
    fpga.faults = {start + 2 + i: Step("bad_crc", [0]) for i in range(4)}  # CH_CTRL, every try
    cfg = ca_cfg()
    assert link.lib.link_slot_program(6, byref(cfg)) != OK
    assert not any(f.write for f in link.frames[start:])
    # the FPGA goes away in the middle
    link, fpga, start = opened()
    fpga.on_start = lambda f: setattr(fpga, "silent", fpga.silent or (f.write and f.addr == R.ch(6, R.CH_INTEG)))
    assert link.lib.link_slot_program(6, byref(cfg)) == BAD_CLOSE
    assert link.lib.link_slot_program(6, byref(cfg)) == SESSION_OVER


def test_without_a_session_nothing_is_programmed():
    link = Link(Registers())
    cfg = ca_cfg()
    assert link.lib.link_slot_program(0, byref(cfg)) == SESSION_OVER
    assert not link.frames


def test_the_stepper_sends_one_frame_per_call_of_at_most_words_max():
    link, fpga, start = opened()
    cfg = l5_cfg()
    job = SlotJob()
    link.lib.link_slot_begin(byref(job), 7, byref(cfg))
    assert len(link.frames) == start  # beginning sends nothing
    statuses = []
    for _ in range(200):
        before = len(link.frames)
        statuses.append(link.lib.link_slot_step(byref(job), 64))
        assert len(link.frames) == before + 1
        if statuses[-1] != BUSY:
            break
    assert statuses[-1] == OK and set(statuses[:-1]) == {BUSY}
    assert sent(link, start) == expected_frames(7, words(L5_WORDS, 1), words(L5_WORDS, 2), cfg, block=64)
    assert max(len(f.words) for f in link.frames[start:] if f.write) == 64
    # a finished job stays finished and sends nothing
    assert link.lib.link_slot_step(byref(job), 64) == OK and len(link.frames) == start + len(statuses)
    assert fpga.regs[R.ch(7, R.CH_CTRL)] == R.ch_ctrl(True, 1)


def test_a_stepper_block_is_never_longer_than_a_frame():
    link, _, start = opened()
    cfg = l5_cfg()
    job = SlotJob()
    link.lib.link_slot_begin(byref(job), 7, byref(cfg))
    while link.lib.link_slot_step(byref(job), 100_000) == BUSY:
        pass
    assert max(len(f.words) for f in link.frames[start:] if f.write) == 256
    # and a block of no words is refused, not sent
    link.lib.link_slot_begin(byref(job), 8, byref(cfg))
    n = len(link.frames)
    assert link.lib.link_slot_step(byref(job), 0) == BAD_ARG and len(link.frames) == n


def test_program_and_stepper_send_the_same_frames():
    link, _, start = opened(quad=True)
    cfg = l5_cfg()
    assert link.lib.link_slot_program(1, byref(cfg)) == OK
    whole = sent(link, start)
    link, _, start = opened(quad=True)
    job = SlotJob()
    link.lib.link_slot_begin(byref(job), 1, byref(cfg))
    while link.lib.link_slot_step(byref(job), 256) == BUSY:
        pass
    assert sent(link, start) == whole


def test_a_failed_step_ends_the_job():
    link, fpga, start = opened()
    fpga.regs[R.ch(2, R.CH_CTRL)] = 1
    cfg = ca_cfg()
    job = SlotJob()
    link.lib.link_slot_begin(byref(job), 2, byref(cfg))
    statuses = [link.lib.link_slot_step(byref(job), 64) for _ in range(5)]
    assert statuses == [BUSY, BUSY, STATE, STATE, STATE]
    assert len(link.frames) == start + 3


def enabled(fpga: Registers, k: int) -> int:
    return fpga.regs.get(R.ch(k, R.CH_CTRL), 0) & R.CH_CTRL_ENABLE


def test_a_code_lands_in_the_memory_the_address_names():
    link, fpga, _ = opened()
    cfg = l5_cfg()
    assert link.lib.link_slot_program(9, byref(cfg)) == OK
    assert [fpga.codes[9, i] for i in range(L5_WORDS)] == words(L5_WORDS, 1)
    assert [fpga.codes[9, R.CODE_WR_DATA_CODE + i] for i in range(L5_WORDS)] == words(L5_WORDS, 2)
    assert len(fpga.codes) == 2 * L5_WORDS


@pytest.mark.parametrize(
    ("offset", "nth"),
    [
        (R.CH_CODE_LEN, 1),
        (R.CH_INTEG, 1),
        (R.CODE_WR_DATA, 1),  # a block of the code
        (R.CODE_WR_DATA, 3),  # its last, a short one
        (R.CODE_WR_DATA, 4),  # the data code's first
        (R.CODE_WR_DATA, 6),
    ],
)
def test_a_write_lost_without_a_count_leaves_the_slot_disabled(offset, nth):
    # a frame cut in its header is no frame to the core: no counter moves for it
    link, fpga, start = opened()
    fpga.lose(R.ch(4, offset), nth)
    cfg = l5_cfg()
    job = SlotJob()
    link.lib.link_slot_begin(byref(job), 4, byref(cfg))
    while (status := link.lib.link_slot_step(byref(job), 128)) == BUSY:
        pass
    assert status == STATE
    assert not enabled(fpga, 4)
    assert not any(f.write and f.addr == R.ch(4, R.CH_CTRL) for f in link.frames[start:])
    # the read that showed it is the job's last frame: nothing was written after the loss
    lost = [i for i, f in enumerate(link.frames) if f.write and f.addr == R.ch(4, offset)][nth - 1]
    assert [f.write for f in link.frames[lost + 1 :]] == [False]


@pytest.mark.parametrize("short", [1, 31])
def test_a_block_that_landed_short_leaves_the_slot_disabled(short):
    link, fpga, start = opened()
    cfg = ca_cfg()
    fpga.lost_words[start + 7] = short  # the frame of the code's 32 words
    assert link.frames[start - 1].addr != R.ch(4, R.CODE_WR_DATA)
    assert link.lib.link_slot_program(4, byref(cfg)) == STATE
    assert link.frames[start + 7].addr == R.ch(4, R.CODE_WR_DATA) and len(link.frames[start + 7].words) == 32
    assert not enabled(fpga, 4)


def test_the_longest_code_ends_at_the_memory_s_last_word_but_one():
    # 16,352 chips are 511 words: the address after the data code's last is the highest
    link, fpga, _ = opened(image={R.CODE_LEN_MAX: 16352})
    cfg = slot_cfg(words(511, 1), words(511, 2), code_len=16352, integ=1)
    assert link.lib.link_slot_program(0, byref(cfg)) == OK
    assert fpga.regs[R.ch(0, R.CODE_WR_ADDR)] == 0x3FF


@pytest.mark.parametrize(
    ("changes", "status"),
    [
        ({"code_chip": 4 * 1023}, BAD_ARG),  # the first quarter chip past the code
        ({"code_chip": 4 * 1023 - 1}, OK),
        ({"code_chip": 0x80000000}, BAD_ARG),  # every bit of the word counts
        ({"code_step_hi": 4}, BAD_ARG),  # a bit the core has no place for
        ({"code_step_hi": 3}, OK),
        ({"code_step_hi": 0x80000001}, BAD_ARG),
    ],
)
def test_words_the_core_would_drop_are_refused_before_any_frame(changes, status):
    link, _, start = opened()
    cfg = ca_cfg(**changes)
    assert link.lib.link_slot_program(3, byref(cfg)) == status
    assert (len(link.frames) == start) == (status == BAD_ARG)


def step_until(link: Link, job: SlotJob, offset: int, k: int) -> None:
    """Step the job to its write of a slot's register."""
    while True:
        assert link.lib.link_slot_step(byref(job), 256) == BUSY
        f = link.frames[-1]
        if f.write and f.addr == R.ch(k, offset):
            return


@pytest.mark.parametrize("at", [R.CH_CODE_LEN, R.CODE_WR_DATA, R.CARR_PHASE, R.CH_INTEG])
def test_a_job_of_another_session_ends_and_sends_nothing(at):
    link, fpga, _ = opened()
    cfg = ca_cfg()
    job = SlotJob()
    link.lib.link_slot_begin(byref(job), 2, byref(cfg))
    step_until(link, job, at, 2)
    assert link.open()[0] == OK  # the core is reset: what the job wrote is gone
    start = len(link.frames)
    assert [link.lib.link_slot_step(byref(job), 256) for _ in range(3)] == [SESSION_OVER] * 3
    assert len(link.frames) == start and not enabled(fpga, 2)
    # the slot is programmed by a job of the session that is open
    assert link.lib.link_slot_program(2, byref(cfg)) == OK


def test_a_job_begun_before_an_open_is_of_the_session_it_first_steps_in():
    link, fpga, _ = opened()
    cfg = ca_cfg()
    job = SlotJob()
    link.lib.link_slot_begin(byref(job), 2, byref(cfg))
    assert link.open()[0] == OK
    while (status := link.lib.link_slot_step(byref(job), 256)) == BUSY:
        pass
    assert status == OK and enabled(fpga, 2)


def test_a_check_between_the_steps_and_the_enable_repeats_no_older_pair():
    # a pair sent to the slot before it is programmed again is no longer owed to it: a check
    # that finds a counter moved would send it over the steps the job has just written
    fpga = Registers()
    link = Link(fpga)
    link.serve()
    pair = R.ch(2, R.CARR_STEP)
    assert link.lib.link_commit(2, 10, 20) == OK
    assert link.lib.link_commit(3, 30, 40) == OK
    fpga.regs[R.LINK_STATUS], fpga.regs[R.LINK_STATUS2] = status_words(rejected=1)
    cfg = ca_cfg(carr_step=0x111, code_step=0x222)
    job = SlotJob()
    link.lib.link_slot_begin(byref(job), 2, byref(cfg))
    step_until(link, job, R.CARR_STEP, 2)
    status, repeated, unknown = link.check_writes()
    assert (status, repeated, unknown) == (MOVED, 1 << 3, 0)  # the other slot's pair is repeated
    while (status := link.lib.link_slot_step(byref(job), 256)) == BUSY:
        pass
    assert status == OK and enabled(fpga, 2)
    assert [f.words for f in link.frames if f.write and f.addr == pair] == [[10, 20], [0x111, 0x222]]
    assert fpga.written[pair] == 0x111 and fpga.written[pair + 1] == 0x222
