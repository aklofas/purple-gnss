"""The service pass over a core of several slots: the order of service, what ends a pass,
and where a request's frames go."""

from ctypes import byref

from servicelib import BURST, Core, Service, allowed

from fpgamodel import regmap as R
from linklib import BAD_CLOSE, BAD_CRC, MOVED, OK, SESSION_OVER, Link, Step, slot_cfg, status_words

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
    assert svc.counts == {"overloads": 0, "repeats": 0, "torn": 0, "seen": 0}
    core.land(2)
    assert run(core, svc) == ["P", *service(2), "P"]
    core.clock += CHECK
    run(core, svc)
    assert svc.verdicts == [(2, 1, 0, 0)] and svc.dumps == [(2, 1, Core.sums(2, 1), 0)]
