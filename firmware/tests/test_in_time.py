"""The in-time rule alone: one slot, a clock that moves only on the wire and where the test
puts it, and a commit placed to the tick."""

from ctypes import byref

import pytest

from fpgamodel import regmap as R
from linklib import BUSY, OK, SESSION_OVER, Link, Step, slot_cfg, status_words
from servicelib import Core, Service, allowed, steps_of_period

K = 3
FT = 100  # the ticks a frame takes
SERVICE = 4 * FT  # the pending read, the burst, the acknowledgment and the pair
CHECK = 50_000


def serving(check_period: int = CHECK, **kw) -> tuple[Core, Service]:
    core = Core(frame_ticks=FT, clock=10_000)
    core.spin_ticks = 0
    return core, Service(Link(core), 1 << K, check_period=check_period, **kw)


def idle(core: Core, svc: Service, at: int | None = None) -> int:
    """A pass that finds nothing pending; the start of its pending read."""
    core.clock = core.clock if at is None else at
    start, n = core.clock, len(core.frames)
    assert svc.run() == OK
    assert core.tags(n)[0] == "P" and f"B{K}" not in core.tags(n)
    return start


def serve(core: Core, svc: Service, at: int) -> int:
    """A pass that begins at `at` and serves the slot's pending dump; when its pair finished."""
    core.clock = at
    n = len(core.frames)
    assert svc.run() == OK
    assert core.tags(n)[:4] == ["P", f"B{K}", f"A{K}", f"C{K}"]
    return core.frames[n + 3].end


def settle(core: Core, svc: Service) -> list[tuple]:
    """Let the check's period pass, so a check covers what was committed."""
    core.clock += CHECK
    assert svc.run() == OK
    return svc.verdicts


def test_evidence_is_the_start_of_the_last_read_that_showed_the_bit_clear():
    core, svc = serving()
    idle(core, svc)
    e = idle(core, svc, at=core.clock + 700)
    core.land(K)
    finished = serve(core, svc, e + 600)
    # from the last clear read, and from its start: the bit was read somewhere inside it.
    # The serving pass's own read showed the bit set and is no evidence.
    assert settle(core, svc) == [(K, 1, 1, finished - e)]
    assert finished - e == 600 + SERVICE


def test_after_a_zero_read_the_capture_is_the_evidence():
    core, svc = serving(irq=True)
    e = idle(core, svc)
    core.land(K, at=e + 900)  # the line rises as the dump lands
    finished = serve(core, svc, e + 1500)
    assert settle(core, svc) == [(K, 1, 1, finished - (e + 900))]
    # the evidence a capture gave is kept for the verdict: one tick inside, one outside
    for late, in_time in ((-1, 1), (0, 0)):
        core, svc = serving(irq=True)
        e = idle(core, svc)
        core.land(K, at=e + 900)
        lat = allowed(1000) + late
        serve(core, svc, e + 900 + lat - SERVICE)
        assert settle(core, svc) == [(K, 1, in_time, lat)]


@pytest.mark.parametrize("stale", [-1, -100_000, 300 - 2**32, None])
def test_a_capture_older_than_the_zero_read_is_not_evidence(stale):
    # A line that is not wired, or is stuck, captures nothing new: what the timer holds is
    # some old rise, which after a turn of the clock looks like one of a moment ago.
    core, svc = serving(irq=True)
    e = core.clock
    if stale is not None:
        core.rise, core.rise_unread = e + stale, True
    idle(core, svc)
    core.line_stuck = True
    core.land(K)
    finished = serve(core, svc, e + 600)
    assert settle(core, svc) == [(K, 1, 1, finished - e)]


def test_a_capture_is_evidence_once():
    core, svc = serving(irq=True)
    e = idle(core, svc)
    core.land(K, at=e + 900)
    finished = serve(core, svc, e + 1500)
    assert settle(core, svc) == [(K, 1, 1, finished - (e + 900))]
    # the next dump's rise does not reach the pin: the old capture is not read again
    e = idle(core, svc, at=core.clock + 3000)
    core.line_stuck = True
    core.land(K)
    finished = serve(core, svc, e + 600)
    assert settle(core, svc)[-1] == (K, 2, 1, finished - e)


def test_a_repeat_that_did_not_go_out_marks_the_commit():
    core, svc = serving()
    e = idle(core, svc)
    core.land(K)
    serve(core, svc, e + 500)
    core.regs[R.LINK_STATUS], core.regs[R.LINK_STATUS2] = status_words(lost=1)
    core.clock += CHECK
    n = len(core.frames)
    core.faults = {n + 3: Step("hang")}  # the pending read, the two counter words, the pair
    assert svc.run() == OK
    assert core.tags(n)[:3] == ["P", "S", f"C{K}"]
    # whether the first frame landed is not known, and the second did not go out
    assert svc.verdicts == [(K, 1, 0, 500 + SERVICE)]


@pytest.mark.parametrize(("late", "in_time"), [(-1, 1), (0, 0), (1, 0)])
def test_one_tick_inside_the_margin_is_in_time_and_one_outside_is_marked(late, in_time):
    core, svc = serving()
    e = idle(core, svc)
    core.land(K)
    lat = allowed(1000) + late
    assert serve(core, svc, e + lat - SERVICE) == e + lat
    assert settle(core, svc) == [(K, 1, in_time, lat)]


def test_the_margin_is_the_configurations():
    # 1000 samples at 2 ticks a sample: 12 samples, 4 ticks and 50 parts per million off
    assert allowed(1000) == (1000 - 1 - 12) * 2 - 4 - 1
    for margin in ((0, 0, 0), (100, 0, 0), (12, 300, 0), (12, 4, 100_000)):
        for late, in_time in ((-1, 1), (0, 0)):
            core, svc = serving(margin=margin)
            e = idle(core, svc)
            core.land(K)
            lat = allowed(1000, margin=margin) + late
            serve(core, svc, e + lat - SERVICE)
            assert settle(core, svc) == [(K, 1, in_time, lat)], margin


def test_the_ratio_turns_samples_into_ticks():
    for ratio in (1.0, 6.770833333, 0.75):
        for late, in_time in ((-1, 1), (0, 0)):
            core, svc = serving(ratio=ratio)
            e = idle(core, svc)
            core.land(K)
            lat = allowed(1000, ratio=ratio) + late
            serve(core, svc, e + lat - SERVICE)
            assert settle(core, svc) == [(K, 1, in_time, lat)], ratio


# what the handler returns with each dump's pair, after 1000 samples as programmed
PERIODS = {1: 1000, 2: 1200, 3: 900, 4: 2000, 5: 1500, 6: 700}
# While the commit after dump n is under way, the steps in effect are those of the pair
# sent after dump n - 1, or, if that one has not landed yet, of the pair before it: the
# smaller period of those two is the time there is. The pair being committed is not one
# of them.
BEFORE = [1000, 1000, 1000, 900, 900, 1500]


@pytest.mark.parametrize(("late", "in_time"), [(-1, 1), (0, 0)])
def test_the_period_is_the_smaller_of_the_last_two_pairs_less_a_sample(late, in_time):
    core, svc = serving(steps=lambda k, count: (1, 2, PERIODS[count]))
    for period in BEFORE:
        e = idle(core, svc, at=core.clock + 3000)
        core.land(K)
        serve(core, svc, e + allowed(period) + late - SERVICE)
    want = [(K, count, in_time, allowed(period) + late) for count, period in enumerate(BEFORE, 1)]
    assert settle(core, svc) == want


@pytest.mark.parametrize(("late", "in_time"), [(-1, 1), (0, 0)])
def test_a_pair_whose_frame_timed_out_does_not_push_out_the_pair_in_effect(late, in_time):
    # The third pair's frame hangs. If it never reached the far end, the second pair's
    # steps stay in effect until a later pair lands, which the commit after the next cannot
    # count on: the second pair's period still bounds that commit.
    periods = {1: 700, 2: 700, 3: 4000, 4: 4000, 5: 4000, 6: 4000}
    core, svc = serving(steps=lambda k, count: (1, 2, periods[count]))

    def dump(lat: int, hang: bool = False) -> None:
        e = idle(core, svc, at=core.clock + 3000)
        core.land(K)
        if not hang:
            serve(core, svc, e + lat - SERVICE)
            return
        core.clock, n = e + lat - SERVICE, len(core.frames)
        core.faults = {n + 3: Step("hang")}  # the pending read, the burst, the acknowledgment, the pair
        assert svc.run() == OK
        assert core.tags(n)[:4] == ["P", f"B{K}", f"A{K}", f"C{K}"] and len(core.commits) == 2

    dump(500)
    dump(500)
    dump(500, hang=True)
    dump(500)
    dump(allowed(700) + late)
    # two pairs have gone out since the one that hung: the second pair is behind them
    dump(allowed(4000) - 1)
    v = settle(core, svc)
    assert [x[:3] for x in v[:4]] == [(K, 1, 1), (K, 2, 1), (K, 3, 0), (K, 4, 1)]
    assert v[4:] == [(K, 5, in_time, allowed(700) + late), (K, 6, 1, allowed(4000) - 1)]


def test_the_first_commit_has_the_period_the_slot_was_programmed_with():
    for period0 in (700, 4000):
        for late, in_time in ((-1, 1), (0, 0)):
            core, svc = serving(period0=period0, steps=lambda k, count: (1, 2, 123_456))
            e = idle(core, svc)
            core.land(K)
            lat = allowed(period0) + late
            serve(core, svc, e + lat - SERVICE)
            assert settle(core, svc) == [(K, 1, in_time, lat)]


def test_a_slot_whose_programming_the_service_did_not_see_is_marked():
    # programmed before the service was set up: the period of its steps is not known
    core, svc = serving(period0=None)
    for count in (1, 2):
        e = idle(core, svc, at=core.clock + 3000)
        core.land(K)
        serve(core, svc, e + 100)
    # the second commit has one pair before it, and that one is in effect or the unknown one
    assert settle(core, svc) == [(K, 1, 0, 100 + SERVICE), (K, 2, 0, 100 + SERVICE)]
    e = idle(core, svc, at=core.clock + 3000)
    core.land(K)
    serve(core, svc, e + 100)
    assert settle(core, svc)[-1] == (K, 3, 1, 100 + SERVICE)


def test_a_period_no_longer_than_the_margin_is_never_in_time():
    core, svc = serving(steps=lambda k, count: (1, 2, 13))
    for _ in (1, 2):
        e = idle(core, svc, at=core.clock + 3000)
        core.land(K)
        serve(core, svc, e + 100)
    # the first by the programmed period, the second by the 13 samples of the first's pair
    assert settle(core, svc) == [(K, 1, 1, 100 + SERVICE), (K, 2, 0, 100 + SERVICE)]


@pytest.mark.parametrize("irq", [False, True])
def test_a_slot_without_evidence_is_marked(irq):
    # the dump is there at the first read: when it landed is not known, capture or not
    core, svc = serving(irq=irq)
    core.land(K)
    serve(core, svc, core.clock)
    assert settle(core, svc) == [(K, 1, 0, 0)]


def test_no_ratio_marks_every_commit():
    core, svc = serving(ratio=None)
    for count in (1, 2):
        e = idle(core, svc, at=core.clock + 3000)
        core.land(K)
        serve(core, svc, e + 100)
    assert settle(core, svc) == [(K, count, 0, 100 + SERVICE) for count in (1, 2)]


@pytest.mark.parametrize(("late", "in_time"), [(-1, 1), (0, 0)])
def test_the_rule_holds_across_the_timer_wrap(late, in_time):
    core, svc = serving()
    e = idle(core, svc, at=2**32 - 1000)
    core.land(K)
    lat = allowed(1000) + late
    finished = serve(core, svc, e + lat - SERVICE)
    assert e < 2**32 < finished
    assert settle(core, svc) == [(K, 1, in_time, lat)]
    # a read after the wrap that shows the bit clear is later evidence than one before it
    core, svc = serving()
    idle(core, svc, at=2**32 - 3000)
    e = idle(core, svc, at=2**32 + 500)
    core.land(K)
    serve(core, svc, e + lat - SERVICE)
    assert settle(core, svc) == [(K, 1, in_time, lat)]
    # and with the capture as evidence, taken before the wrap
    core, svc = serving(irq=True)
    e = idle(core, svc, at=2**32 - 2000)
    core.land(K, at=2**32 - 500)
    serve(core, svc, 2**32 - 500 + lat - SERVICE)
    assert settle(core, svc) == [(K, 1, in_time, lat)]


def test_a_repeated_pair_is_judged_by_the_repeat():
    # the check comes at once and the repeat is inside the time allowed: in time, by the
    # repeat's finish
    core, svc = serving(check_period=300)
    e = idle(core, svc)
    core.land(K)
    core.regs[R.LINK_STATUS], core.regs[R.LINK_STATUS2] = status_words(rejected=1)
    core.clock = e + 500
    n = len(core.frames)
    assert svc.run() == OK
    assert core.tags(n) == ["P", f"B{K}", f"A{K}", f"C{K}", "S", f"C{K}", f"A{K}", "P"]
    repeat = core.frames[n + 6]
    assert repeat.end - e == 500 + 7 * FT and svc.counts["repeats"] == 1
    # no check has covered the repeat: the next one does, and the handler hears then
    assert svc.verdicts == []
    core.clock += 300
    assert svc.run() == OK
    assert svc.verdicts == [(K, 1, 1, repeat.end - e)]
    # the check comes a period later: the pair had landed in time or it had not, and the
    # repeat is far too late to show it
    core, svc = serving()
    e = idle(core, svc)
    core.land(K)
    serve(core, svc, e + 500)
    core.regs[R.LINK_STATUS], core.regs[R.LINK_STATUS2] = status_words(lost=1)
    n = len(core.frames)
    settle(core, svc)
    assert core.tags(n) == ["P", "S", f"C{K}", f"A{K}"]
    assert svc.verdicts == [(K, 1, 0, core.frames[n + 3].end - e)]


@pytest.mark.parametrize(("gap", "in_time"), [(300, 1), (1000, 0)])
def test_a_repeat_that_is_lost_too_is_judged_by_the_next(gap, in_time):
    core, svc = serving(check_period=300)
    e = idle(core, svc)
    core.land(K)
    core.regs[R.LINK_STATUS], core.regs[R.LINK_STATUS2] = status_words(rejected=1)
    core.clock = e + 100
    assert svc.run() == OK
    # the repeat did not land either: the pair that lands is the second repeat's
    core.regs[R.LINK_STATUS], core.regs[R.LINK_STATUS2] = status_words(rejected=2)
    core.clock += gap
    n = len(core.frames)
    assert svc.run() == OK
    assert core.tags(n) == ["P", "S", f"C{K}", f"A{K}"]
    second = core.frames[n + 3]
    assert (second.end - e < allowed(1000)) == bool(in_time)
    if not in_time:
        # past the time allowed whatever the next check finds
        assert svc.verdicts == [(K, 1, 0, second.end - e)]
        return
    assert svc.verdicts == []
    core.clock += 300
    assert svc.run() == OK
    assert svc.verdicts == [(K, 1, 1, second.end - e)] and svc.counts["repeats"] == 2


def test_a_dump_served_after_a_repeat_keeps_both_verdicts():
    core, svc = serving(check_period=300)
    e = idle(core, svc)
    core.land(K)
    core.regs[R.LINK_STATUS], core.regs[R.LINK_STATUS2] = status_words(rejected=1)
    core.clock = e + 500
    n = len(core.frames)
    assert svc.run() == OK
    repeat = core.frames[n + 6]
    assert svc.verdicts == []
    # the next dump is served, and the check after it covers the repeat and the new pair
    core.land(K)
    n = len(core.frames)
    assert svc.run() == OK
    assert core.tags(n)[:5] == ["P", f"B{K}", f"A{K}", f"C{K}", "S"]
    assert [v[:3] for v in svc.verdicts] == [(K, 1, 1), (K, 2, 1)]
    assert svc.verdicts[0][3] == repeat.end - e


def test_two_commits_under_one_moved_check_are_both_marked():
    core, svc = serving()
    for _ in range(2):
        e = idle(core, svc, at=core.clock + 3000)
        core.land(K)
        serve(core, svc, e + 500)
    core.regs[R.LINK_STATUS], core.regs[R.LINK_STATUS2] = status_words(overruns=1)
    # which of the two frames was lost is not known: neither pair can be placed in time
    assert [v[:3] for v in settle(core, svc)] == [(K, 1, 0), (K, 2, 0)]


def test_the_verdict_comes_after_the_check_that_covered_it():
    core, svc = serving()
    e = idle(core, svc)
    core.land(K)
    serve(core, svc, e + 500)
    assert svc.verdicts == []
    # a check whose counters cannot be read covers nothing
    core.clock += CHECK
    n = len(core.frames)
    core.faults = {n + 1 + i: Step("bad_crc", [0]) for i in range(4)}
    assert svc.run() == OK
    assert core.tags(n) == ["P", "S", "S", "S", "S"] and svc.verdicts == []
    assert settle(core, svc) == [(K, 1, 1, 500 + SERVICE)]
    # and it comes once
    assert settle(core, svc) == [(K, 1, 1, 500 + SERVICE)]


def test_the_first_slot_has_no_evidence_before_a_read_either():
    core = Core(frame_ticks=FT, clock=10_000)
    core.spin_ticks = 0
    svc = Service(Link(core), 1, check_period=CHECK, irq=True)
    core.land(0)
    svc.run()
    core.clock += CHECK
    svc.run()
    assert svc.verdicts == [(0, 1, 0, 0)]
    # and its capture is evidence like any other slot's
    e = core.clock
    assert svc.run() == OK
    core.land(0, at=e + 900)
    core.clock = e + 1500
    n = len(core.frames)
    svc.run()
    core.clock += CHECK
    svc.run()
    assert svc.verdicts[-1] == (0, 2, 1, core.frames[n + 3].end - (e + 900))


def test_a_capture_one_tick_after_the_zero_read_is_the_evidence():
    core, svc = serving(irq=True)
    e = idle(core, svc)
    core.land(K, at=e + 1)
    finished = serve(core, svc, e + 1500)
    assert settle(core, svc) == [(K, 1, 1, finished - (e + 1))]


def test_a_capture_from_before_the_zero_read_does_not_replace_it():
    # the timer holds a rise that the pass has not read and that is older than the read
    # which showed the bit clear
    core, svc = serving(irq=True)
    e = idle(core, svc)
    core.line_stuck = True
    core.land(K)
    core.rise, core.rise_unread = e - 50, True
    finished = serve(core, svc, e + 600)
    assert settle(core, svc) == [(K, 1, 1, finished - e)]


def third_commit(late: int, *, period: int, ratio: float, margin, want: int):
    """Two commits, then one whose period is the handler's: it finishes `want + late`
    ticks after its evidence. What the handler was told of it."""
    core, svc = serving(ratio=ratio, margin=margin, steps=lambda k, count: (1, 2, period))
    for _ in (1, 2):
        e = idle(core, svc, at=core.clock + 3000)
        core.land(K)
        serve(core, svc, e + 100)
    e = idle(core, svc, at=core.clock + 3000)
    core.land(K)
    serve(core, svc, e + want + late - SERVICE)
    return settle(core, svc)[-1]


@pytest.mark.parametrize(
    ("period", "ratio", "margin", "want"),
    [
        (14, 1000.0, (12, 4, 50), 995),  # one sample is left of the period
        (1_000_002, 1.0, (0, 0, 1), 999_999),  # 1,000,001 ticks less one part in a million, rounded up
        (0x60000001, 1.0, (0, 0, 0), 0x3FFFFFFF),  # no more than half the range a difference is good for
        (0x40000001, 1.0, (0, 0, 0), 0x3FFFFFFF),
    ],
)
def test_the_allowed_time_at_its_edges(period, ratio, margin, want):
    assert third_commit(-1, period=period, ratio=ratio, margin=margin, want=want) == (K, 3, 1, want - 1)
    assert third_commit(0, period=period, ratio=ratio, margin=margin, want=want) == (K, 3, 0, want)


@pytest.mark.parametrize(
    ("ratio", "margin"),
    [(None, (12, 4, 50)), (2.0, (12, 5000, 50)), (2.0, (12, 1974, 0)), (2.0, (12, 4, 1_000_000))],
)
def test_a_slot_that_can_never_be_in_time_has_no_deadline(ratio, margin):
    # no ratio yet, a margin as long as the period, or one of all of it: the commit is
    # not shown in time, and its service is not counted as begun too late
    core, svc = serving(ratio=ratio, margin=margin)
    e = idle(core, svc)
    core.land(K)
    serve(core, svc, e + 100)
    assert settle(core, svc) == [(K, 1, 0, 100 + SERVICE)]
    assert svc.counts["overloads"] == 0


def test_the_period_is_read_from_all_of_the_code_step():
    # 64 chips in 200 samples: the step's high word is 1
    for late, in_time in ((-1, 1), (0, 0)):
        core, svc = serving(period0=200, ratio=8.0)
        e = idle(core, svc)
        core.land(K)
        lat = allowed(200, ratio=8.0) + late
        serve(core, svc, e + lat - SERVICE)
        assert settle(core, svc) == [(K, 1, in_time, lat)]


def test_a_check_is_due_on_the_tick_of_its_period():
    for early, tags in ((0, ["P", "S"]), (1, ["P"])):
        core, svc = serving(check_period=1500)
        core.clock += 5000
        a = core.clock
        n = len(core.frames)
        assert svc.run() == OK and core.tags(n) == ["P", "S"]  # the last check ended at a + 300
        core.clock = a + 300 + 1500 - FT - early  # the pass looks at the time after its read
        n = len(core.frames)
        assert svc.run() == OK and core.tags(n) == tags


@pytest.mark.parametrize(("late", "in_time"), [(-1, 1), (0, 0)])
def test_a_repeat_on_the_last_tick_is_not_in_time(late, in_time):
    core, svc = serving(check_period=1500)
    core.clock += 5000
    a = idle(core, svc)  # with a check, which ends at a + 300
    e = idle(core, svc, at=a + 400)
    core.land(K)
    assert serve(core, svc, e + 100) == e + 500
    core.regs[R.LINK_STATUS], core.regs[R.LINK_STATUS2] = status_words(lost=1)
    # the read, the two counter words and the pair again: it lands 400 ticks into the pass
    core.clock = e + allowed(1000) + late - 4 * FT
    n = len(core.frames)
    assert svc.run() == OK and core.tags(n)[:3] == ["P", "S", f"C{K}"]
    if in_time:
        assert svc.verdicts == []  # until a check has covered the repeat
        settle(core, svc)
    assert svc.verdicts == [(K, 1, in_time, allowed(1000) + late)]


def test_programming_a_slot_tells_the_commits_that_wait_for_a_check_as_not_shown():
    core, svc = serving()
    for _ in range(2):
        e = idle(core, svc, at=core.clock + 3000)
        core.land(K)
        serve(core, svc, e + 500)
    assert svc.verdicts == []
    del core.regs[R.ch(K, R.CH_CTRL)]  # disabled, as a slot is before it is programmed
    cfg = slot_cfg([0, 0], code_len=64, integ=1)
    assert svc.lib.link_slot_program(K, byref(cfg)) == OK
    # no check covered them, and none will: the slot's counts begin again. The handler
    # hears of each once, in their order
    told = [(K, 1, 0, 500 + SERVICE), (K, 2, 0, 500 + SERVICE)]
    assert svc.verdicts == told
    assert settle(core, svc) == told
    # and of the commits after the programming as ever
    e = idle(core, svc, at=core.clock + 3000)
    core.count[K] = 0
    core.land(K)
    serve(core, svc, e + 500)
    assert [v[:2] for v in settle(core, svc)] == [(K, 1), (K, 2), (K, 1)]


def spoil_counters(core: Core) -> None:
    """While `core.spoiled`, the reads of the link counters fail their CRC."""
    plain = core.registers
    core.spoiled = False

    def registers(f):
        if core.spoiled and not f.write and f.addr in (R.LINK_STATUS, R.LINK_STATUS2):
            return Step("bad_crc", [0])
        return plain(f)

    core.registers = registers


def test_a_fifth_commit_without_a_check_tells_the_oldest_as_not_shown():
    core, svc = serving(check_period=10**9)
    spoil_counters(core)
    core.spoiled = True
    for count in range(1, 7):
        e = idle(core, svc, at=core.clock + 3000)
        core.land(K)
        core.clock = e + 500
        assert svc.run() == OK
        # four commits wait at most: from the fifth on the oldest is told, as not shown
        assert [v[:3] for v in svc.verdicts] == [(K, c, 0) for c in range(1, count - 3)], count
    core.spoiled = False
    core.clock += 3000
    assert svc.run() == OK
    assert [v[:3] for v in svc.verdicts] == [(K, 1, 0), (K, 2, 0), (K, 3, 1), (K, 4, 1), (K, 5, 1), (K, 6, 1)]


def test_of_a_repeated_slot_only_the_last_commit_can_be_shown():
    core = Core(frame_ticks=FT, clock=10_000)
    core.spin_ticks = 0
    svc = Service(Link(core, uncovered_max=2), 1 << K, check_period=10**9)
    spoil_counters(core)
    e = idle(core, svc)
    core.land(K)
    serve(core, svc, e + 500)
    # the second commit brings a check, whose reads fail: two commits wait
    core.spoiled = True
    e = idle(core, svc, at=core.clock + 3000)
    core.land(K)
    serve(core, svc, e + 500)
    assert svc.verdicts == []
    # the third commit's own check finds nothing; then a frame is lost, and the check
    # after the commit repeats the pair
    e = idle(core, svc, at=core.clock + 3000)
    core.spoiled = False
    core.land(K)

    def lose_the_pair(f):
        if f.write and f.addr == R.ch(K, R.CARR_STEP):
            core.regs[R.LINK_STATUS], core.regs[R.LINK_STATUS2] = status_words(lost=1)

    core.on_start = lose_the_pair
    core.clock = e + 500
    n = len(core.frames)
    assert svc.run() == OK
    assert core.tags(n)[:7] == ["P", f"B{K}", f"A{K}", "S", f"C{K}", "S", f"C{K}"]
    assert [v[:3] for v in svc.verdicts] == [(K, 1, 0), (K, 2, 0)]
    svc.cfg.check_period = 1  # the check that covers the repeat
    assert svc.run() == OK
    assert [v[:3] for v in svc.verdicts] == [(K, 1, 0), (K, 2, 0), (K, 3, 1)]


OLD = 2**31  # ticks after which evidence is none: half a turn of the clock


def late_every_time() -> tuple[Core, Service, int]:
    """A slot whose bit is set at every read: its next dump lands while the pair of the one
    before is written, so every commit is late and the one piece of evidence, the first
    read's, is never renewed."""
    core, svc = serving(check_period=1, pass_max=1)
    e = idle(core, svc)
    core.land(K)

    def on_start(f):
        if f.write and f.incr and f.addr == R.ch(K, R.CARR_STEP):
            core.land(K)

    core.on_start = on_start
    return core, svc, e


def test_evidence_a_turn_of_the_clock_old_shows_nothing_in_time():
    core, svc, e = late_every_time()
    # the pass is called as a program calls it, and the evidence grows older than the clock
    # can tell: a whole turn later it would look a hundred ticks old
    ages = (3000, OLD - 1000, OLD + 5000, 2**32 - 3000, 2**32 + 100, 2**32 + 1500, 2**32 + 5000)
    for age in ages:
        core.clock = e + age
        assert svc.run() == BUSY
    # judged by it while it is evidence, and without evidence after: never in time
    assert svc.verdicts == [(K, 1, 0, 3000 + SERVICE), (K, 2, 0, OLD - 1000 + SERVICE)] + [
        (K, count, 0, 0) for count in range(3, len(ages) + 1)
    ]
    # a slot without evidence has no deadline to begin after
    assert svc.counts["overloads"] == 2


@pytest.mark.parametrize(("age", "kept"), [(OLD - 1, True), (OLD, False)])
def test_evidence_is_none_from_half_a_turn_on(age, kept):
    core, svc, e = late_every_time()
    core.clock = e + age
    assert svc.run() == BUSY
    assert svc.verdicts == [(K, 1, 0, age + SERVICE if kept else 0)]
    assert svc.counts["overloads"] == int(kept)


def test_a_clear_read_after_old_evidence_is_evidence():
    core, svc = serving()
    idle(core, svc)
    # by the clock's signed difference the old evidence would be the later one of the two
    e = idle(core, svc, at=core.clock + OLD + 5000)
    core.land(K)
    serve(core, svc, e + 500)
    assert settle(core, svc) == [(K, 1, 1, 500 + SERVICE)]


def doubted(periods: list[int]):
    """Three pairs that a check shows landed, then pair 4 lost with a count, pair 5, and a
    check that finds the counter moved and sends pair 5 again: the core, the service and
    a dump served so that its commit finishes `lat` ticks after its evidence."""
    core, svc = serving(period0=periods[0], steps=lambda k, count: (1, 2, periods[count - 1]))

    def dump(lat: int = 500) -> None:
        e = idle(core, svc, at=core.clock + 3000)
        core.land(K)
        serve(core, svc, e + lat - SERVICE)

    for _ in range(3):
        dump()
    assert [v[:3] for v in settle(core, svc)] == [(K, 1, 1), (K, 2, 1), (K, 3, 1)]
    dump()
    core.regs[R.LINK_STATUS], core.regs[R.LINK_STATUS2] = status_words(lost=1)
    dump()
    assert [v[:3] for v in settle(core, svc)[3:]] == [(K, 4, 0), (K, 5, 0)] and svc.counts["repeats"] == 1
    return core, svc, dump


@pytest.mark.parametrize(("late", "in_time"), [(-1, 1), (0, 0)])
def test_a_pair_that_may_not_have_landed_keeps_the_one_before_it_in_effect(late, in_time):
    # Until the repeat the steps in effect may have been pair 3's, whose period is the
    # shorter one, and a dump that landed meanwhile has it.
    core, svc, dump = doubted([900, 900, 900, 1000, 1000, 1000, 1000])
    dump(allowed(900) + late)
    # the check that covers the repeat shows every pair landed: the last two are all again
    assert settle(core, svc)[5:] == [(K, 6, in_time, allowed(900) + late)]
    dump(allowed(1000) + late)
    assert settle(core, svc)[6:] == [(K, 7, in_time, allowed(1000) + late)]


@pytest.mark.parametrize(("late", "in_time"), [(-1, 1), (0, 0)])
def test_a_pair_in_doubt_counts_until_a_check_shows_the_pairs_after_it_landed(late, in_time):
    # pair 4 is the short one, and it may be the one that landed: with pairs 5 and 6 sent
    # after it, it is no longer one of the last two
    core, svc, dump = doubted([1000, 1000, 1000, 800, 1000, 1000, 1000])
    dump()
    dump(allowed(800) + late)
    assert settle(core, svc)[5:] == [(K, 6, 1, 500), (K, 7, in_time, allowed(800) + late)]


def test_a_check_that_shows_the_pairs_landed_ends_the_doubt():
    periods = [1000, 1000, 1000, 1000, 1000, 1000, 800, 1000, 1000, 1000, 1000, 1000, 1000]
    core, svc, dump = doubted(periods)
    dump()
    assert settle(core, svc)[5:] == [(K, 6, 1, 500)]
    # no pair is in doubt: a short pair that two later ones have followed bounds nothing
    for _ in (7, 8, 9):
        dump()
    dump(allowed(1000) - 1)
    assert [v[2] for v in settle(core, svc)[6:]] == [1, 1, 1, 1]
    # and a counter that moves later puts in doubt the pairs since that check, no older one
    dump()
    core.regs[R.LINK_STATUS], core.regs[R.LINK_STATUS2] = status_words(lost=2)
    dump()
    assert [v[:3] for v in settle(core, svc)[10:]] == [(K, 11, 0), (K, 12, 0)]
    dump(allowed(1000) - 1)
    assert settle(core, svc)[12:] == [(K, 13, 1, allowed(1000) - 1)]


def test_a_dump_that_came_a_second_time_is_no_overload():
    core, svc = serving()
    e = idle(core, svc)
    core.land(K)
    n = len(core.frames)
    core.faults = {n + 2: Step("write")}  # the acknowledgment does not arrive
    core.clock = e + 500
    assert svc.run() == OK
    assert svc.counts == {"overloads": 0, "repeats": 0, "torn": 0, "seen": 1, "frames": 0}
    # the dump is still held long after the deadline, and has been handed out: nothing is
    # served late
    core.land(K, n=0)
    core.clock = e + 50_000
    assert svc.run() == OK
    assert svc.counts == {"overloads": 0, "repeats": 0, "torn": 0, "seen": 2, "frames": 0} and len(svc.dumps) == 1


def test_a_dump_after_lost_ones_is_marked_and_no_overload():
    core, svc = serving()
    e = idle(core, svc)
    core.land(K)
    serve(core, svc, e + 500)
    e = idle(core, svc, at=core.clock + 3000)
    core.land(K, n=3)
    serve(core, svc, e + 500)
    assert settle(core, svc) == [(K, 1, 1, 500 + SERVICE), (K, 4, 0, 500 + SERVICE)] and svc.dumps[1][3] == 2
    assert svc.counts["overloads"] == 0


@pytest.mark.parametrize(("late", "in_time"), [(-1, 1), (0, 0)])
def test_the_pair_a_slot_was_programmed_with_is_one_that_may_be_in_effect(late, in_time):
    # no check has shown a pair landed since the programming when the counter moves
    periods = {1: 1000, 2: 1000, 3: 1000}
    core, svc = serving(period0=800, steps=lambda k, count: (1, 2, periods[count]))
    for _ in (1, 2):
        e = idle(core, svc, at=core.clock + 3000)
        core.land(K)
        serve(core, svc, e + 500)
    core.regs[R.LINK_STATUS], core.regs[R.LINK_STATUS2] = status_words(lost=1)
    assert [v[:3] for v in settle(core, svc)] == [(K, 1, 0), (K, 2, 0)]
    e = idle(core, svc, at=core.clock + 3000)
    core.land(K)
    serve(core, svc, e + allowed(800) + late - SERVICE)
    assert settle(core, svc)[2:] == [(K, 3, in_time, allowed(800) + late)]


def test_programming_a_slot_ends_its_doubt():
    periods = [1000] * 5
    core, svc, dump = doubted(periods)
    del core.regs[R.ch(K, R.CH_CTRL)]  # disabled, as a slot is before it is programmed
    cfg = slot_cfg([0, 0], code_len=64, integ=1, **steps_of_period(800))
    assert svc.lib.link_slot_program(K, byref(cfg)) == OK
    core.count[K] = 0
    periods[:] = [2000] * 3
    # the programmed steps were read back: two pairs later they bound nothing
    dump()
    dump()
    dump(allowed(2000) - 1)
    assert [v[:3] for v in settle(core, svc)[5:]] == [(K, 1, 1), (K, 2, 1), (K, 3, 1)]


def test_a_check_asked_for_tells_what_the_next_one_would():
    core, svc = serving()
    e = idle(core, svc)
    core.land(K)
    serve(core, svc, e + allowed(1000) - SERVICE)  # finished on the deadline
    assert svc.verdicts == []
    n = len(core.frames)
    assert svc.lib.link_service_check() == OK
    assert core.tags(n) == ["S"] and svc.verdicts == [(K, 1, 0, allowed(1000))]
    # once, and a commit that no check covered before the stop is told to nobody
    n = len(core.frames)
    assert svc.lib.link_service_check() == OK and core.tags(n) == ["S"] and len(svc.verdicts) == 1
    e = idle(core, svc, at=core.clock + 3000)
    core.land(K)
    serve(core, svc, e + 500)
    n = len(core.frames)
    svc.lib.link_service_stop()
    assert svc.lib.link_service_check() == SESSION_OVER
    assert len(core.frames) == n and len(svc.verdicts) == 1
    # nor is anything checked for a service whose session is over
    core, svc = serving()
    assert svc.link.open()[0] == OK
    n = len(core.frames)
    assert svc.lib.link_service_check() == SESSION_OVER and len(core.frames) == n
