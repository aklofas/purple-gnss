"""The service pass over a core of several slots: the order of service, what ends a pass,
and where a request's frames go."""

from ctypes import byref, c_uint32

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
    TIMEOUT,
    Link,
    Step,
    slot_cfg,
    status_words,
)  # fmt: skip
from servicelib import BURST, REQ_READ, REQ_WRITE, Core, Request, Service, allowed

SLOTS = (2, 5, 7)
FT = 100
CHECK = 50_000


def far(_k, _count):
    """Steps whose period leaves any deadline far off."""
    return (1, 2, 100_000)


def serving(slots=SLOTS, check_period: int = CHECK, **kw) -> tuple[Core, Service]:
    core = Core(frame_ticks=FT, clock=10_000)
    core.spin_ticks = 0
    return core, Service(Link(core), sum(1 << k for k in slots), check_period=check_period, **kw)


def run(core: Core, svc: Service, status: int = OK) -> list[str]:
    n = len(core.frames)
    assert svc.run() == status
    return core.tags(n)


def service(k: int) -> list[str]:
    return [f"B{k}", f"A{k}", f"C{k}"]


def first_dumps(core: Core, svc: Service, slots=SLOTS) -> int:
    """Serve each slot once, then a read that finds every bit clear; the start of that
    read."""
    for k in slots:
        core.land(k)
    run(core, svc)
    core.clock += 1000
    start = core.clock
    assert run(core, svc) == ["P"]
    return start


def test_the_pass_ends_when_pending_reads_zero():
    core, svc = serving()
    core.land(2)
    core.land(7)
    assert run(core, svc) == ["P", *service(2), *service(7), "P"]
    assert [(k, count, lost) for k, count, _, lost in svc.dumps] == [(2, 1, 0), (7, 1, 0)]
    assert svc.dumps[1][2] == Core.sums(7, 1)
    assert core.commits == [(2, [0x1002, 0x2001]), (7, [0x1007, 0x2001])]
    assert core.frames[-1].addr == R.DUMP_PENDING and not core.pending
    # a dump that lands while another is served is served by the same call
    core.land(2)
    core.on_start = lambda f: core.land(5) if f.write and f.addr == R.ch(2, R.CARR_STEP) else None
    assert run(core, svc) == ["P", *service(2), "P", *service(5), "P"]
    # nothing pending: one read
    core.on_start = None
    assert run(core, svc) == ["P"]


def test_a_pass_past_its_bound_returns_with_dumps_pending():
    # slot 2's dumps land faster than one is served: pending never reads zero
    core, svc = serving(slots=(2,), steps=far, pass_max=2000)
    core.every[2] = [300, core.clock]
    for _ in range(2):  # the next call goes on, for as long again
        start = core.clock
        rounds = [t for t in run(core, svc, BUSY) if t != "S"]
        # whole rounds of a read and a service, 400 ticks each, and a check among them
        assert rounds == ["P", *service(2)] * (len(rounds) // 4)
        assert 2000 <= core.clock - start < 2000 + 400 + 200
        assert core.pending == {2}
    # with nothing more landing the pass ends as ever
    core.every.clear()
    assert run(core, svc) == ["P", *service(2), "P"]


def test_the_oldest_evidence_is_served_first():
    core, svc = serving()
    assert run(core, svc) == ["P"]
    # slot 5's dump lands and is torn four times; slot 2's lands meanwhile, after a read
    # that showed its bit clear: slot 5 has waited longer, whatever the slots' numbers
    core.land(5)
    core.torn[5] = 4
    core.on_start = lambda f: core.land(2) if f.addr in BURST and not core.count.get(2) else None
    core.clock += 500
    assert run(core, svc) == ["P", *["B5"] * 4, "P", *service(5), *service(2), "P"]
    assert [d[0] for d in svc.dumps] == [5, 2]


def test_a_slot_whose_evidence_is_not_known_is_served_first():
    core, svc = serving()
    core.land(7)  # there at the first read: no evidence
    core.on_start = lambda f: core.land(2) if f.addr in BURST and not core.count.get(2) else None
    core.torn[7] = 4
    assert run(core, svc) == ["P", *["B7"] * 4, "P", *service(7), *service(2), "P"]


def test_a_slot_past_its_deadline_is_marked_served_and_counted():
    core, svc = serving(slots=(2,))
    e = first_dumps(core, svc, (2,))
    core.land(2)
    core.clock = e + allowed(1000) + 50
    assert run(core, svc) == ["P", *service(2), "P"]
    assert svc.counts["overloads"] == 1 and svc.dumps[-1][:2] == (2, 2)
    # a commit that only finishes late is marked, and no overload: its service began in time
    core.clock += 3000
    e = core.clock
    assert run(core, svc) == ["P"]
    core.land(2)
    core.clock = e + allowed(1000) - 3 * FT
    assert run(core, svc) == ["P", *service(2), "P"]
    assert svc.counts["overloads"] == 1
    core.clock += CHECK
    run(core, svc)
    assert [v[:3] for v in svc.verdicts] == [(2, 1, 0), (2, 2, 0), (2, 3, 0)]


def test_a_torn_dump_is_read_again_in_the_same_pass_at_most_three_times():
    core, svc = serving(slots=(2,))
    core.land(2)
    core.torn[2] = 10
    # read, and again three times; nothing is acknowledged and the bit stays, so the next
    # round of the pass reads it again
    assert run(core, svc) == ["P", *["B2"] * 4, "P", *["B2"] * 4, "P", "B2", "B2", *service(2), "P"]
    assert svc.counts["torn"] == 10 and len(svc.dumps) == 1 and core.acks == [(2, 1)]


def test_a_seen_dump_is_counted_and_not_handed_out():
    core, svc = serving(slots=(2,))
    core.land(2)
    core.faults = {len(core.frames) + 2: Step("write")}  # the acknowledgment does not arrive
    assert run(core, svc) == ["P", *service(2), "P", "B2", "A2", "P"]
    assert svc.counts["seen"] == 1 and len(svc.dumps) == 1 and len(core.commits) == 1


def test_a_gap_marks_the_slot():
    core, svc = serving(slots=(2,))
    e = first_dumps(core, svc, (2,))
    core.land(2, n=3)  # two dumps were replaced before they were read
    core.clock = e + 500
    run(core, svc)
    assert svc.dumps[-1] == (2, 4, Core.sums(2, 4), 2)
    core.clock += CHECK
    run(core, svc)
    # in time by the clock, and marked: the loop's stream has a hole
    assert svc.verdicts[-1] == (2, 4, 0, 500 + 4 * FT)


def test_four_uncovered_commits_bring_the_check():
    core, svc = serving(slots=(2,), check_period=10**9)
    for count in range(1, 5):
        core.land(2)
        tags = run(core, svc)
        assert ("S" in tags) == (count == 4), count
    assert [v[1] for v in svc.verdicts] == [1, 2, 3, 4]
    assert run(core, svc) == ["P"]


def test_at_most_one_request_frame_between_two_slots():
    core, svc = serving(steps=far, period0=100_000)
    first_dumps(core, svc)
    r = svc.read(R.BUILD_ID, 300)
    for k in SLOTS:
        core.land(k)
    core.clock += 500
    req = f"R{R.BUILD_ID:04X}x64"
    assert run(core, svc) == [
        "P", *service(2), req, *service(5), req, *service(7),
        "P", req, "P", req, "P", f"R{R.BUILD_ID:04X}x44", "P",
    ]  # fmt: skip
    assert svc.finished == [(r, OK)]
    assert list(r.buffer) == [core.regs[R.BUILD_ID]] * 300


def test_no_request_frame_when_the_deadline_leaves_no_room():
    core, svc = serving()  # a period of 1000 samples: under 2000 ticks to a deadline
    e = first_dumps(core, svc)
    svc.read(R.BUILD_ID, 128)
    for k in SLOTS:
        core.land(k)
    core.clock = e + 300
    # how long a request frame takes has not been seen: its timeout is the bound, and no
    # deadline is that far
    req = f"R{R.BUILD_ID:04X}x64"
    assert run(core, svc) == ["P", *service(2), *service(5), *service(7), "P", req, "P", req, "P"]
    # now it has been seen, and one fits before the nearest deadline
    core.clock += 3000
    e = core.clock
    assert run(core, svc) == ["P"]
    svc.read(R.BUILD_ID, 64)
    for k in SLOTS:
        core.land(k)
    core.clock = e + 300
    assert run(core, svc) == ["P", *service(2), req, *service(5), *service(7), "P"]
    # and none when the nearest deadline is nearer than a request frame and a service
    core.clock += 3000
    e = core.clock
    assert run(core, svc) == ["P"]
    svc.read(R.BUILD_ID, 64)
    for k in SLOTS:
        core.land(k)
    # after slot 2's service 300 ticks are left, a request frame takes 100 and a service 300
    # (each slot's fourth commit since a check: the check follows the services)
    core.clock = e + allowed(1000) - 7 * FT
    assert run(core, svc) == ["P", *service(2), *service(5), *service(7), "S", "P", req, "P"]
    # one tick more than the two take is room
    core.clock += 3000
    e = core.clock
    assert run(core, svc) == ["P"]
    svc.read(R.BUILD_ID, 64)
    for k in SLOTS:
        core.land(k)
    core.clock = e + allowed(1000) - 8 * FT - 1
    assert run(core, svc)[:5] == ["P", *service(2), req]


def test_no_request_frame_before_a_slot_whose_deadline_is_not_known():
    core, svc = serving(steps=far, period0=100_000)
    svc.read(R.BUILD_ID, 64)
    for k in SLOTS:
        core.land(k)  # there at the first read: when they landed is not known
    req = f"R{R.BUILD_ID:04X}x64"
    assert run(core, svc) == ["P", *service(2), *service(5), *service(7), "P", req, "P"]


def test_a_request_larger_than_the_bound_is_cut_into_frames():
    core, svc = serving()
    for i in range(150):
        core.regs[0x4000 + i] = 0x1000 + i
    r = svc.read(0x4000, 150, incr=True)
    assert run(core, svc) == ["P", "R4000x64", "P", "R4040x64", "P", "R4080x22", "P"]
    assert svc.finished == [(r, OK)] and list(r.buffer) == [0x1000 + i for i in range(150)]
    # without auto-increment every frame is at the one address
    r = svc.read(0x4000, 70)
    assert run(core, svc) == ["P", "R4000x64", "P", "R4000x6", "P"]
    assert list(r.buffer) == [0x1000] * 70
    # the bound is the configuration's
    core, svc = serving(request_words_max=16)
    svc.read(0x4000, 40, incr=True)
    assert run(core, svc) == ["P", "R4000x16", "P", "R4010x16", "P", "R4020x8", "P"]


def test_the_frames_of_requests_are_counted():
    core, svc = serving()
    assert svc.counts["frames"] == 0
    svc.read(0x4000, 150, incr=True)
    svc.write(0x4000, list(range(70)))
    assert len([t for t in run(core, svc) if t[0] in "RW"]) == 5 and svc.counts["frames"] == 5
    assert run(core, svc) == ["P"] and svc.counts["frames"] == 5
    # a request refused whole sends none
    core, svc = serving()
    r = svc.read(0xFFC0, 65, incr=True)
    run(core, svc)
    assert svc.finished == [(r, BAD_ARG)] and svc.counts["frames"] == 0
    # nor does a pass that takes a request and holds its first frame back: the line is
    # high for a slot that is not served
    core, svc = serving(irq=True)
    core.land(6)
    svc.read(R.BUILD_ID, 100)
    assert run(core, svc) == ["P"] and svc.counts["frames"] == 0
    run(core, svc)
    assert svc.counts["frames"] == 2
    # a service begun anew counts from nothing
    core, svc = serving()
    assert svc.counts["frames"] == 0


def test_a_write_request_is_done_when_a_check_has_covered_it():
    core, svc = serving()
    r = svc.write(0x4000, list(range(150)), incr=True)
    later = svc.read(R.BUILD_ID, 1)
    # the request behind it waits: one write request at a time is in doubt
    assert run(core, svc) == ["P", "W4000x64", "P", "W4040x64", "P", "W4080x22", "P"]
    assert svc.finished == [] and [core.regs[0x4000 + i] for i in range(150)] == list(range(150))
    core.clock += CHECK
    assert run(core, svc) == ["P", "S", f"R{R.BUILD_ID:04X}x1", "P"]
    assert svc.finished == [(r, OK), (later, OK)]


def test_a_write_request_under_moved_counters_is_reported_not_repeated():
    core, svc = serving()
    r = svc.write(0x4000, [1, 2, 3], incr=True)
    assert run(core, svc) == ["P", "W4000x3", "P"]
    core.regs[R.LINK_STATUS], core.regs[R.LINK_STATUS2] = status_words(rejected=1)
    core.clock += CHECK
    assert run(core, svc) == ["P", "S"]
    assert svc.finished == [(r, MOVED)]
    # a write under way when the counters move ends there
    core, svc = serving(check_period=250)
    r = svc.write(0x4000, list(range(150)), incr=True)

    def lose_a_frame(f):
        if f.write and f.addr == 0x4000:
            core.regs[R.LINK_STATUS], core.regs[R.LINK_STATUS2] = status_words(lost=1)

    core.on_start = lose_a_frame
    # a check is due at once (the slots' programming took longer than its period) and
    # finds nothing; the next one comes two frames into the write
    assert run(core, svc) == ["P", "S", "W4000x64", "P", "W4040x64", "P", "S"]
    assert svc.finished == [(r, MOVED)]


def test_requests_run_while_the_line_is_low():
    core, svc = serving(irq=True)
    svc.read(R.BUILD_ID, 200)
    req = f"R{R.BUILD_ID:04X}x64"
    n = len(core.frames)
    # slot 2's dump lands during the second request frame: it is served before the third
    core.on_start = lambda f: core.land(2) if len(core.frames) == n + 4 else None
    assert run(core, svc) == ["P", req, "P", req, "P", *service(2), "P", req, "P", f"R{R.BUILD_ID:04X}x8", "P"]
    assert svc.calls["level"] == 4
    # a dump that lands after the read that found nothing: the line is high, the request
    # waits, and the pass returns to be called for the dump
    core, svc = serving(irq=True)
    svc.read(R.BUILD_ID, 64)
    n = len(core.frames)
    core.on_start = lambda f: core.land(2) if len(core.frames) == n + 1 else None
    assert run(core, svc) == ["P"]
    assert run(core, svc) == ["P", *service(2), "P", req, "P"]


def test_a_line_that_stays_high_with_nothing_pending_holds_a_request_back_once():
    # slot 6 is not served and its dump keeps the line high
    core, svc = serving(irq=True)
    core.land(6)
    r = svc.read(R.BUILD_ID, 100)
    req = f"R{R.BUILD_ID:04X}x"
    # high after a read that found nothing: a dump may have landed since, and the pass
    # returns to be called for it
    assert run(core, svc) == ["P"]
    # the next read finds nothing again: the line is not a served slot's, and requests run
    assert run(core, svc) == ["P", req + "64", "P", req + "36", "P"]
    assert svc.finished == [(r, OK)]
    # a served slot's dump is still served first, and the line holds the next request back
    # once more
    r = svc.read(R.BUILD_ID, 1)
    core.land(2)
    assert run(core, svc) == ["P", *service(2), "P"]
    assert run(core, svc) == ["P", req + "1", "P"]
    assert svc.finished[1:] == [(r, OK)]


def test_a_new_run_holds_a_request_back_once_again():
    # what a run learned about the line does not carry into the next
    core, svc = serving(irq=True)
    core.land(6)
    svc.read(R.BUILD_ID, 1)
    assert run(core, svc) == ["P"]
    core, svc = serving(irq=True)
    core.land(6)
    svc.read(R.BUILD_ID, 1)
    assert run(core, svc) == ["P"]


def test_a_rise_after_a_read_that_showed_a_bit_is_not_evidence():
    # Only a read that found nothing says the line was low. Here slot 5's dump lands while
    # slot 2 is served, after the acknowledgment let the line fall: the line rises, and the
    # pass does not know that it was low.
    core, svc = serving(slots=(2, 5), irq=True)
    assert run(core, svc) == ["P"]
    core.clock += 500
    core.land(2)
    core.clock += 200
    core.on_start = lambda f: core.land(5) if f.write and f.addr == R.ch(2, R.CARR_STEP) else None
    n = len(core.frames)
    assert run(core, svc) == ["P", *service(2), "P", *service(5), "P"]
    read, pair5 = core.frames[n], core.frames[n + 7]
    assert core.rise > read.start
    core.clock += CHECK
    run(core, svc)
    # slot 5's evidence is the read that showed its bit clear, not the later rise
    assert svc.verdicts[1] == (5, 1, 1, pair5.end - read.start)


def test_a_polled_build_never_calls_the_irq_hooks():
    core, svc = serving()  # no hooks: both are null
    svc.read(R.BUILD_ID, 64)
    core.land(5)
    assert run(core, svc) == ["P", *service(5), "P", f"R{R.BUILD_ID:04X}x64", "P"]
    assert svc.calls == {"level": 0, "capture": 0}


def test_a_set_and_a_slot_programming_run_through_the_pass():
    core, svc = serving(request_words_max=16)
    core.regs[R.MEAS_SEQ] = 41
    for i in range(6):
        core.regs[R.ch(5, R.MEAS_BURST) + i] = 0x50 + i
    r = svc.set((1 << 2) | (1 << 5))
    tags = run(core, svc)
    assert [t for t in tags if t != "P"] == [
        f"R{R.MEAS_SEQ:04X}x1", f"R{R.ch(2, R.MEAS_BURST):04X}x6", f"R{R.ch(5, R.MEAS_BURST):04X}x6",
        f"R{R.MEAS_SEQ:04X}x1",
    ]  # fmt: skip
    assert tags[::2] == ["P"] * 5  # a pending read between any two request frames
    assert svc.finished == [(r, OK)] and r.set.seq == 41
    assert (r.out[5].code_frac, r.out[5].dump_cnt, r.out[5].sample) == (0x50, 0x53, (0x55 << 32) | 0x54)
    cfg = slot_cfg(list(range(32)), code_len=1023, integ=1, carr_step=7)
    r = svc.slot(4, cfg)
    tags = run(core, svc)
    assert svc.finished[-1] == (r, OK) and core.regs[R.ch(4, R.CH_CTRL)] == R.ch_ctrl(True, 0)
    code = [f for f in core.frames if f.write and f.addr == R.ch(4, R.CODE_WR_DATA)]
    assert [f.n for f in code] == [16, 16]
    assert byref(cfg) is not None


def test_only_the_slots_served_are_served():
    core, svc = serving(slots=(2,))
    core.land(9)
    assert run(core, svc) == ["P"]
    core.land(2)
    assert run(core, svc) == ["P", *service(2), "P"]
    assert [d[0] for d in svc.dumps] == [2]


def test_a_failed_pending_read_ends_the_pass_with_its_status():
    core, svc = serving()
    core.land(2)
    core.faults = {len(core.frames) + i: Step("bad_crc", [0]) for i in range(4)}
    assert run(core, svc, BAD_CRC) == ["P"] * 4
    assert run(core, svc) == ["P", *service(2), "P"]


def test_a_session_over_ends_the_pass():
    core, svc = serving()
    r = svc.read(R.BUILD_ID, 200)
    n = len(core.frames)

    def go_silent(f):
        if len(core.frames) == n + 2:  # the first request frame is the last one answered
            core.silent = True

    core.on_start = go_silent
    assert run(core, svc, BAD_CLOSE)[:2] == ["P", f"R{R.BUILD_ID:04X}x64"]
    assert svc.finished == []
    assert run(core, svc, SESSION_OVER) == ["P"] * 4
    # the requester is not left waiting
    assert svc.finished == [(r, SESSION_OVER)]
    assert run(core, svc, SESSION_OVER) == []


def test_a_new_session_begins_with_nothing_kept():
    core = Core(frame_ticks=FT, clock=10_000)
    core.spin_ticks = 0
    link = Link(core)
    svc = Service(link, 1 << 2, check_period=CHECK)
    core.land(2)
    svc.run()
    core.count, core.pending = {}, set()  # the FPGA was loaded again
    svc = Service(link, 1 << 2, check_period=CHECK)
    assert svc.counts == {"overloads": 0, "repeats": 0, "torn": 0, "seen": 0, "frames": 0}
    core.land(2)
    assert run(core, svc) == ["P", *service(2), "P"]
    core.clock += CHECK
    run(core, svc)
    assert svc.verdicts == [(2, 1, 0, 0)] and svc.dumps == [(2, 1, Core.sums(2, 1), 0)]


def serving_with(slots=SLOTS, channels: int = 10, check_period: int = CHECK, limits=None, **kw):
    """The same on an image of `channels` slots and a link with its own limits."""
    core = Core(frame_ticks=FT, clock=10_000)
    core.spin_ticks = 0
    core.regs[R.N_CHANNELS] = channels
    link = Link(core, **(limits or {}))
    return core, Service(link, sum(1 << k for k in slots), check_period=check_period, **kw)


def test_the_first_and_the_last_slot_of_the_largest_image_are_served():
    core, svc = serving_with(slots=(0, 31), channels=32, irq=True)
    first_dumps(core, svc, (0, 31))
    core.clock += CHECK
    e = core.clock
    assert run(core, svc) == ["P", "S"]  # the first commits are covered
    core.clock = e + 500
    core.land(0)
    core.land(31)
    core.clock = e + 900
    r = svc.read(R.BUILD_ID, 1)  # waits: slot 31's deadline is nearer than a frame's bound
    assert run(core, svc) == ["P", *service(0), *service(31), "P", f"R{R.BUILD_ID:04X}x1", "P"]
    assert svc.finished == [(r, OK)]
    core.regs[R.LINK_STATUS], core.regs[R.LINK_STATUS2] = status_words(lost=1)
    core.clock += CHECK
    assert run(core, svc) == ["P", "S", "C0", "C31", "A0", "A31"]
    # the line rose at e + 500 for both; each pair landed for sure with its repeat
    done = core.frames[-4].end, core.frames[-3].end
    assert [v for v in svc.verdicts if v[1] == 2] == [
        (0, 2, 0, done[0] - (e + 500)), (31, 2, 0, done[1] - (e + 500))
    ]  # fmt: skip
    assert svc.counts["repeats"] == 2


def test_a_request_frame_goes_between_the_first_and_the_last_slot():
    core, svc = serving_with(slots=(0, 31), channels=32, steps=far, period0=100_000)
    first_dumps(core, svc, (0, 31))
    r = svc.read(R.BUILD_ID, 1)
    core.land(0)
    core.land(31)
    core.clock += 500
    assert run(core, svc) == ["P", *service(0), f"R{R.BUILD_ID:04X}x1", *service(31), "P"]
    assert svc.finished == [(r, OK)]


def test_the_first_slots_commits_bring_the_check_like_any_others():
    core, svc = serving(slots=(0,), check_period=10**9)
    for count in range(1, 5):
        core.land(0)
        assert ("S" in run(core, svc)) == (count == 4), count
    assert [v[:2] for v in svc.verdicts] == [(0, count) for count in range(1, 5)]


def test_the_check_comes_with_the_fewer_of_the_two_limits():
    # four commits of a slot can wait for a check, whatever the link's own limit says
    core, svc = serving_with(slots=(2,), check_period=10**9, limits={"uncovered_max": 8})
    for count in range(1, 9):
        core.land(2)
        assert ("S" in run(core, svc)) == (count % 4 == 0), count
    core, svc = serving_with(slots=(2,), check_period=10**9, limits={"uncovered_max": 2})
    for count in range(1, 5):
        core.land(2)
        assert ("S" in run(core, svc)) == (count % 2 == 0), count


def test_the_first_slots_deadline_holds_a_request_back():
    core, svc = serving(slots=(0, 5))
    first_dumps(core, svc, (0, 5))
    # slot 5 is pending at a read that shows slot 0 clear, and the pass ends on a failed
    # read: slot 0's evidence is the newer one
    core.clock += 1000
    core.land(5)
    n = len(core.frames)
    core.faults = {n + 4 + i: Step("bad_crc", [0]) for i in range(4)}
    assert run(core, svc, BAD_CRC) == ["P", *service(5), "P", "P", "P", "P"]
    # both pending: slot 5 first, and no request frame goes before slot 0, whose deadline
    # is nearer than the bound of a frame not yet seen
    svc.read(R.BUILD_ID, 64)
    core.land(0)
    core.land(5)
    req = f"R{R.BUILD_ID:04X}x64"
    assert run(core, svc) == ["P", *service(5), *service(0), "P", req, "P"]


def test_a_request_frame_needs_more_than_its_time_and_a_services():
    core, svc = serving()
    first_dumps(core, svc)
    req = f"R{R.BUILD_ID:04X}x64"
    svc.read(R.BUILD_ID, 64)
    assert run(core, svc) == ["P", req, "P"]  # seen: a request frame takes 100 ticks
    core.clock += 3000
    e = core.clock
    assert run(core, svc) == ["P"]
    svc.read(R.BUILD_ID, 64)
    for k in SLOTS:
        core.land(k)
    # after slot 2's service 400 ticks are left to the nearest deadline: a frame and a
    # service take 400, and that is not room
    core.clock = e + allowed(1000) - 8 * FT
    assert run(core, svc) == ["P", *service(2), *service(5), *service(7), "P", req, "P"]


def test_a_service_begun_on_the_deadline_is_an_overload():
    for early, overloads in ((0, 1), (1, 0)):
        core, svc = serving(slots=(2,))
        e = first_dumps(core, svc, (2,))
        core.land(2)
        core.clock = e + allowed(1000) - FT - early  # the service begins after the read
        assert run(core, svc) == ["P", *service(2), "P"]
        assert svc.counts["overloads"] == overloads, early


def test_a_burst_that_fails_is_not_handed_out_and_the_pass_goes_on():
    core, svc = serving(slots=(2, 5))
    core.land(2)
    core.land(5)
    n = len(core.frames)
    core.faults = {n + 1 + i: Step("bad_crc", [0] * 10) for i in range(4)}
    assert run(core, svc) == ["P", "B2", "B2", "B2", "B2", *service(5), "P", *service(2), "P"]
    assert [d[:2] for d in svc.dumps] == [(5, 1), (2, 1)]
    assert len(core.commits) == 2


def test_a_check_that_ends_the_session_ends_the_pass():
    core, svc = serving_with(limits={"unanswered_limit": 4})
    core.clock += CHECK

    def go_silent(f):
        core.silent = True  # the pending read is the last frame answered

    core.on_start = go_silent
    assert run(core, svc, SESSION_OVER) == ["P", "S", "S", "S", "S"]


def test_a_write_in_doubt_is_reported_once_when_the_session_ends():
    core, svc = serving()
    r = svc.write(0x4000, [1, 2, 3], incr=True)
    assert run(core, svc) == ["P", "W4000x3", "P"]
    assert svc.finished == []
    core.silent = True
    assert run(core, svc, BAD_CLOSE) == ["P"] * 4
    assert run(core, svc, SESSION_OVER) == ["P"] * 4
    assert svc.finished == [(r, SESSION_OVER)]
    assert run(core, svc, SESSION_OVER) == []
    assert svc.finished == [(r, SESSION_OVER)]


def test_a_request_under_way_is_reported_once_when_the_session_ends():
    core, svc = serving()
    r = svc.read(R.BUILD_ID, 200)
    n = len(core.frames)
    core.on_start = lambda f: setattr(core, "silent", len(core.frames) >= n + 2)
    run(core, svc, BAD_CLOSE)
    run(core, svc, SESSION_OVER)
    for _ in range(3):
        assert run(core, svc, SESSION_OVER) == []
    assert svc.finished == [(r, SESSION_OVER)]


def test_a_new_session_does_not_carry_a_request_on():
    core = Core(frame_ticks=FT, clock=10_000)
    core.spin_ticks = 0
    link = Link(core)
    svc = Service(link, 1 << 2, check_period=CHECK)
    old = svc.read(R.BUILD_ID, 200)
    n = len(core.frames)
    core.faults = {n + 2 + i: Step("bad_crc", [0]) for i in range(4)}
    req = f"R{R.BUILD_ID:04X}x64"
    assert run(core, svc, BAD_CRC) == ["P", req, "P", "P", "P", "P"]  # one frame of four is done
    svc2 = Service(link, 1 << 2, check_period=CHECK)
    assert run(core, svc2) == ["P"]
    assert svc.finished == [] and svc2.finished == [] and old.done == 64


def test_stopping_the_service_reports_the_requests_it_holds():
    # a write in doubt, and a read of four frames with one sent
    for held in ("in doubt", "under way"):
        core, svc = serving()
        if held == "in doubt":
            r = svc.write(R.PB_ADDR0, [0])
            assert run(core, svc) == ["P", f"W{R.PB_ADDR0:04X}x1", "P"]
        else:
            r = svc.read(R.BUILD_ID, 200)
            core.faults = {len(core.frames) + 2 + i: Step("bad_crc", [0]) for i in range(4)}
            run(core, svc, BAD_CRC)
        assert svc.finished == []
        svc.lib.link_service_stop()
        assert svc.finished == [(r, SESSION_OVER)]
        # once, and the pass does nothing more until it is set up again
        svc.lib.link_service_stop()
        core.land(2)
        assert run(core, svc, SESSION_OVER) == []
        assert svc.finished == [(r, SESSION_OVER)]
        svc2 = Service(svc.link, 1 << 2, check_period=CHECK)
        assert run(core, svc2) == ["P", *service(2), "P"]
        assert svc2.finished == []


def test_the_pass_needs_the_session_it_was_set_up_for():
    core, svc = serving()
    core.land(2)
    assert svc.link.open()[0] == OK  # a new session, and the service holds the old one's state
    assert run(core, svc, SESSION_OVER) == []
    svc.link.serve()  # the state is reset for the session; nobody has set the pass up
    assert run(core, svc, SESSION_OVER) == []
    assert svc.dumps == []


def test_a_write_that_timed_out_is_in_doubt_like_one_that_went_out():
    for moved, status in ((False, TIMEOUT), (True, MOVED)):
        core, svc = serving()
        r = svc.write(0x4000, [1, 2, 3], incr=True)
        core.faults = {len(core.frames) + 1: Step("hang")}
        assert run(core, svc) == ["P", "W4000x3", "P"]
        assert svc.finished == []  # part of the frame may have gone out
        if moved:
            core.regs[R.LINK_STATUS], core.regs[R.LINK_STATUS2] = status_words(rejected=1)
        core.clock += CHECK
        assert run(core, svc) == ["P", "S"]
        assert svc.finished == [(r, status)]


def test_a_request_that_would_pass_the_last_address_is_refused_whole():
    core, svc = serving()
    w = svc.write(0xFFC0, list(range(1, 129)), incr=True)
    r = svc.read(0xFFC0, 65, incr=True)
    assert run(core, svc) == ["P", "P", "P"]  # no frame of either
    assert svc.finished == [(w, BAD_ARG), (r, BAD_ARG)]
    # up to the last address, and past it without counting up
    a = svc.read(0xFFC0, 64, incr=True)
    b = svc.read(0xFFFF, 100)
    assert [t for t in run(core, svc) if t != "P"] == ["RFFC0x64", "RFFFFx64", "RFFFFx36"]
    assert svc.finished[2:] == [(a, OK), (b, OK)]
    # a count whose sum with the address wraps 32 bits is past the last address too: its
    # first block would fit (were it taken, the core going silent would end the pass)
    for kind in (REQ_READ, REQ_WRITE):
        core, svc = serving()
        r = Request(kind=kind, addr=0xFFC0, n=0xFFFF0041, incr=1)
        r.buffer = (c_uint32 * 1024)()  # room for the blocks of eight frames
        r.words = r.buffer
        svc.queue.append(r)
        start = len(core.frames)
        core.on_start = lambda f, core=core, start=start: setattr(core, "silent", len(core.frames) > start + 8)
        svc.run()
        assert set(core.tags(start)) == {"P"} and svc.finished == [(r, BAD_ARG)]


def test_a_request_of_no_known_kind_is_refused():
    core, svc = serving()
    r = Request(kind=9)
    svc.queue.append(r)
    assert run(core, svc) == ["P", "P"]
    assert svc.finished == [(r, BAD_ARG)]


def test_a_request_begins_with_nothing_written():
    # whatever its structure held before: a check that finds the counters moved ends a
    # request only for frames it wrote
    core, svc = serving(check_period=250)
    r = svc.read(R.BUILD_ID, 200)
    r.wrote = 1
    req = f"R{R.BUILD_ID:04X}x64"

    def lose_a_frame(f):
        if f.addr == R.BUILD_ID:
            core.regs[R.LINK_STATUS], core.regs[R.LINK_STATUS2] = status_words(lost=1)

    core.on_start = lose_a_frame
    assert run(core, svc) == ["P", "S", req, "P", req, "P", "S", req, "P", f"R{R.BUILD_ID:04X}x8", "P", "S"]
    assert svc.finished == [(r, OK)]


def test_frames_a_check_covered_are_not_held_against_a_request():
    core, svc = serving(slots=(2,), check_period=250, irq=True, steps=far, period0=100_000)
    r = svc.write(0x4000, list(range(150)), incr=True)
    n = len(core.frames)

    def land_under_the_check(f):
        # a dump lands under the second check: the line is high, and the pass ends
        if f.addr == R.LINK_STATUS2 and sum(1 for g in core.frames[n:] if g.addr == R.LINK_STATUS2) == 2:
            core.land(2)

    core.on_start = land_under_the_check
    assert run(core, svc) == ["P", "S", "W4000x64", "P", "W4040x64", "P", "S"]
    # the dump's acknowledgment or pair is lost; the request's two frames were covered
    core.on_start = None
    core.regs[R.LINK_STATUS], core.regs[R.LINK_STATUS2] = status_words(lost=1)
    tags = run(core, svc)
    assert tags[:5] == ["P", *service(2), "S"] and "W4080x22" in tags  # and the request goes on
    core.clock += 1000
    run(core, svc)
    assert svc.finished == [(r, OK)]
    assert [core.regs[0x4000 + i] for i in range(150)] == list(range(150))


def test_a_slot_without_evidence_goes_first_whatever_its_old_stamp_says():
    core = Core(frame_ticks=FT, clock=10_000)
    core.spin_ticks = 0
    link = Link(core)
    svc = Service(link, 1 << 2 | 1 << 5, check_period=10**9)
    e = first_dumps(core, svc, (2, 5))
    # a new session after a turn of the clock: slot 5's stamp of the old one looks recent
    core.clock = e + 2**32 - 10_000
    svc = Service(link, 1 << 2 | 1 << 5, check_period=10**9)
    core.count, core.pending = {}, set()
    assert core.clock < e + 2**32 - 100
    core.clock = e + 2**32 - 100
    core.land(5)
    core.torn[5] = 4
    core.on_start = lambda f: core.land(2) if f.addr == R.ch(5, R.DUMP_BURST) and 2 not in core.count else None
    # slot 2 was clear at the first read and has evidence; slot 5, there from the start,
    # has none and is served first
    assert run(core, svc) == ["P", "B5", "B5", "B5", "B5", "P", *service(5), *service(2), "P"]


def test_a_slot_programmed_in_another_session_tells_nothing_of_the_one_before():
    # commits wait for their check when a new session is opened and nobody has taken the
    # service up again: what the service holds is of a core that was reset, and a slot's
    # programming neither tells it to the handler nor changes it
    core, svc = serving()
    first_dumps(core, svc)
    assert svc.verdicts == []
    assert svc.link.open()[0] == OK
    cfg = slot_cfg(list(range(32)), code_len=1023, integ=1, carr_step=7)
    assert svc.lib.link_slot_program(2, byref(cfg)) == OK
    assert svc.verdicts == []
    # nor after the link was started anew, whose first session has the same number
    core, svc = serving()
    first_dumps(core, svc)
    assert svc.link.init() == OK and svc.link.open()[0] == OK
    assert svc.lib.link_slot_program(2, byref(cfg)) == OK
    assert svc.verdicts == [] and svc.run() == SESSION_OVER
    # in the session it serves, the programming tells them, as not shown
    core, svc = serving()
    first_dumps(core, svc)
    core.regs[R.ch(2, R.CH_CTRL)] = 0
    assert svc.lib.link_slot_program(2, byref(cfg)) == OK
    assert svc.verdicts == [(2, 1, 0, svc.verdicts[0][3])]


@pytest.mark.parametrize("slots", [1 << 10, 1 << 31, 0xFFFFFFFF, (1 << 2) | (1 << 17)])
def test_a_slot_the_image_does_not_have_is_not_served(slots):
    core = Core(frame_ticks=FT, clock=10_000)
    svc = Service(Link(core), slots, period0=None)
    assert svc.init_status == BAD_ARG
    # a core that showed such a slot's bit would have the pass serve a slot past the last
    for k in range(32):
        core.land(k)
    n = len(core.frames)
    assert svc.run() == SESSION_OVER and len(core.frames) == n


def test_every_slot_of_the_image_can_be_served():
    core = Core(frame_ticks=FT, clock=10_000)
    assert Service(Link(core), 0x3FF, period0=None).init_status == OK
    core = Core(frame_ticks=FT, clock=10_000)
    core.regs[R.N_CHANNELS] = 32
    assert Service(Link(core), 0xFFFFFFFF, period0=None).init_status == OK


def test_the_pass_s_own_calls_are_refused_while_a_pass_is_set_up():
    core, svc = serving()
    first_dumps(core, svc)
    core.land(2)
    n = len(core.frames)
    assert svc.link.take_dump(2)[0] == BUSY
    assert svc.lib.link_commit(2, 1, 2) == BUSY
    assert svc.link.check_writes()[0] == BUSY
    assert len(core.frames) == n
    assert run(core, svc) == ["P", *service(2), "P"]
    # they are a program's again once the service has stopped
    svc.lib.link_service_stop()
    core.land(2)
    status, d, _ = svc.link.take_dump(2)
    assert (status, d.count) == (OK, 3)
    assert svc.lib.link_commit(2, 1, 2) == OK and svc.link.check_writes() == (OK, 0, 0)
    # and a pass whose session is over holds nothing back: the calls say what it would
    core, svc = serving()
    assert svc.link.open()[0] == OK
    n = len(core.frames)
    assert svc.link.take_dump(2)[0] == svc.lib.link_commit(2, 1, 2) == svc.link.check_writes()[0] == SESSION_OVER
    assert len(core.frames) == n


def test_a_check_beside_the_pass_does_not_take_the_pass_s_findings():
    core, svc = serving(slots=(3,), check_period=CHECK)
    assert run(core, svc) == ["P"]
    e = core.clock - FT
    core.land(3)
    core.clock = e + 500
    run(core, svc)
    core.regs[R.LINK_STATUS], core.regs[R.LINK_STATUS2] = status_words(lost=1)  # the pair's frame was lost
    # the owner asks two code periods later: a check of its own would send the pair again
    # and take the report that the pass's check judges the commit by
    core.clock = e + 2 * allowed(1000)
    n = len(core.frames)
    assert svc.link.check_writes()[0] == BUSY and len(core.frames) == n
    core.clock += CHECK
    assert run(core, svc)[:3] == ["P", "S", "C3"] and svc.counts["repeats"] == 1
    core.clock += CHECK
    run(core, svc)
    assert [v[:3] for v in svc.verdicts] == [(3, 1, 0)]


def test_a_check_that_failed_is_made_again_at_the_next_pass():
    core, svc = serving(slots=(2,))
    first_dumps(core, svc, slots=(2,))
    core.clock += CHECK
    n = len(core.frames)
    core.faults = {n + 1 + i: Step("bad_crc", [0]) for i in range(4)}
    assert run(core, svc) == ["P", "S", "S", "S", "S"] and svc.verdicts == []
    # it is still due: the commits and a write request in doubt do not wait a period more
    core.clock += 1
    assert run(core, svc) == ["P", "S"] and [v[:2] for v in svc.verdicts] == [(2, 1)]
