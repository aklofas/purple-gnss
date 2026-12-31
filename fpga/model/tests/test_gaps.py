"""Lost dumps and late commits: what the loops make of dumps that never came, on dumps made
by hand where every event can be worked out, and on the parked recordings with dumps
withheld."""

from dataclasses import replace
from functools import cache
from math import inf, log10, nan, pi, sqrt

import baseline
import freeze_set
import make_vectors
import numpy as np
import pytest
import record_streams
import scripted
from conftest import capture_file
from freeze_set import BAND
from pyrx.codes import CA_CHIP_RATE
from pyrx.samples import SampleFile
from pyrx.signalspec import SIGNALS
from pyrx.tracking import T_DLL, dll_update

from fpgamodel.channel import Dump
from fpgamodel.loop import (
    ENDED_GAP,
    ENDED_LOCK,
    ENDED_NO,
    ENDED_SUM,
    EV_GAP,
    EV_LATE,
    EV_SUM,
    EV_SYMBOL,
    EV_SYNC,
    EV_WINDOW,
    GAP_LIMIT,
    SUM_LIMIT,
    PilotTracker,
    Tracker,
    track_model,
)
from fpgamodel.quantize import to_iq_sign, to_sign_mag

L5, E5A = SIGNALS["L5"], SIGNALS["E5A"]
FS, F_IF = 24e6, 6.0e6
FROZEN = "loops/frozen"
ORIGIN = 7  # where the scripted secondary code starts
SYNC = 1507  # the epoch that then completes the first alignment from epoch 1500 on
TURN = 2 * pi * 0.02  # radians a dump: each difference of two prompts reads 0.02 cycle


def _l1() -> Tracker:
    return Tracker(FS, F_IF, 100.0)


def _pilot() -> PilotTracker:
    return PilotTracker(L5, 18, FS, 0.0, 100.0)


LOOPS = pytest.mark.parametrize("make", [_l1, _pilot])


def _coded(dumps) -> list[Dump]:
    """The dumps under the L5 pilot's secondary code from ORIGIN: the pilot loop syncs at SYNC."""
    return scripted.with_secondary(dumps, L5.secondary(18), ORIGIN)


def _without(dumps, first: int, last: int) -> list:
    """The dumps, counted from epoch 1, with the epochs `first` to `last` lost."""
    return scripted.gap(dumps, first - 1, last - first + 1)


def _run(loop, pairs) -> dict:
    """The results by their epoch of a loop given (dump, dumps lost before it) pairs."""
    return {r.epoch: r for r in [loop.update(d, lost) for d, lost in pairs]}


def test_the_limit():
    assert GAP_LIMIT == 100


@LOOPS
def test_one_lost_dump_moves_the_epoch_and_is_reported_once(make):
    dumps = scripted.tone(400, size=1_000_000, turn=TURN)
    r = _run(make(), _without(dumps, 301, 301))
    assert sorted(r) == [*range(1, 301), *range(302, 401)]
    assert [(e, x.gap) for e, x in r.items() if x.events & EV_GAP] == [(302, 1)]
    assert all(x.gap == 0 for e, x in r.items() if e != 302)
    # the gap itself moves no word: the pull-in takes no difference across it, where one
    # would read the turn of two dumps; the next difference is of two prompts in a row
    assert r[300].doppler - r[299].doppler == pytest.approx(20 * 0.02, rel=1e-4)
    assert r[302].doppler == r[300].doppler and r[302].steps == r[300].steps
    assert r[303].doppler - r[302].doppler == pytest.approx(20 * 0.02, rel=1e-4)


@pytest.mark.parametrize("kind", ["l1", "pilot before its sync", "pilot after it"])
def test_a_gap_drops_the_hold_s_window_in_progress(kind):
    # six dumps lost of the ten of the window 1601 to 1610: its four are under half the
    # running mean, a fade if they were judged. The window is void; the next one starts on
    # its grid without the two dumps left over, and its ten at 0.45 of the power are a fade
    dumps = scripted.tone(1610) + scripted.tone(10, size=670, first=1611)
    dumps += scripted.tone(80, first=1621)
    loop = _l1() if kind == "l1" else _pilot()
    if kind == "pilot after it":
        dumps = _coded(dumps)
    r = _run(loop, _without(dumps, 1603, 1608))
    assert (r[1700].sync_polarity != 0) == (kind == "pilot after it")
    assert [e for e, x in r.items() if x.fading] == list(range(1620, 1630))
    # without the gap the same dumps: the fade alone
    whole = _run(_l1() if kind == "l1" else _pilot(), [(d, 0) for d in dumps])
    assert [e for e, x in whole.items() if x.fading] == list(range(1620, 1630))
    # a gap to the window's end: the next window is whole, without the two dumps before
    # the gap
    r = _run(_l1() if kind == "l1" else _pilot(), _without(dumps, 1603, 1610))
    assert [e for e, x in r.items() if x.fading] == list(range(1620, 1630))


@LOOPS
def test_a_gap_drops_the_dll_s_sum_in_progress(make):
    # early and late equal to 1602; six dumps lost; the two left of that window have three
    # times the early power, and the next window's ten 1.2 times
    dumps = scripted.tone(1608, early=1000, late=1000)
    dumps += scripted.tone(2, early=3000, late=1000, first=1609)
    dumps += scripted.tone(10, early=1200, late=1000, first=1611)
    dumps += scripted.tone(20, early=1000, late=1000, first=1621)
    loop = make()
    r = _run(loop, _without(dumps, 1603, 1608))
    # the void window moves nothing at its close
    assert all(r[e].rate_offset == 0.0 for e in (*range(1500, 1603), 1609, 1610, 1619))
    # the next is its own ten dumps and no more
    if isinstance(loop, Tracker):
        want = dll_update(12000.0, 10000.0)[1] * CA_CHIP_RATE / T_DLL
    else:
        want = dll_update(12000.0, 10000.0, 10230, L5.dll_slope)[1] * L5.chip_rate / T_DLL
    assert want > 0.0 and all(r[e].rate_offset == want for e in range(1620, 1630))
    assert r[1630].rate_offset == 0.0
    # a gap to the window's end, the two dumps before it with three times the early power:
    # the next window is whole and its own
    dumps = scripted.tone(1600, early=1000, late=1000)
    dumps += scripted.tone(2, early=3000, late=1000, first=1601)
    dumps += scripted.tone(8, first=1603)
    dumps += scripted.tone(10, early=1200, late=1000, first=1611)
    r = _run(make(), _without(dumps, 1603, 1610))
    assert r[1602].rate_offset == 0.0 and r[1619].rate_offset == 0.0
    assert r[1620].rate_offset == want


def test_a_gap_drops_the_pilot_s_sum_in_progress():
    # the sums end 20, 40, ... epochs after the sync. One dump lost of the second: it is no
    # sum, and the third is whole, on the sync's grid
    dumps = _coded(scripted.tone(1700))
    r = _run(_pilot(), _without(dumps, SYNC + 35, SYNC + 35))
    sums = [e for e, x in r.items() if x.events & EV_SUM]
    assert sums == [SYNC + 20, *range(SYNC + 60, 1701, 20)]
    assert all(r[e].phase_valid and r[e].phase_error == 0.0 and not r[e].coasting for e in sums)
    assert not r[SYNC + 40].phase_valid and r[SYNC + 40].doppler == r[SYNC + 20].doppler
    # a gap of one whole sum loses that sum and nothing else
    r = _run(_pilot(), _without(dumps, SYNC + 21, SYNC + 40))
    assert [e for e, x in r.items() if x.events & EV_SUM] == [SYNC + 20, *range(SYNC + 60, 1701, 20)]


def test_a_gap_drops_the_data_symbol_in_progress():
    bits = [0, 1, 1, 0, 1, 0, 0, 1]
    dumps = scripted.with_data(_coded(scripted.tone(1600)), L5.data_secondary(18), SYNC, 1, bits, 10, 1j)
    # the symbols end 10, 20, ... epochs after the sync; a dump lost of the third
    r = _run(_pilot(), _without(dumps, SYNC + 24, SYNC + 24))
    ended = {e: x.symbol for e, x in r.items() if x.events & EV_SYMBOL}
    assert list(ended) == [SYNC + 10, SYNC + 20, *range(SYNC + 40, 1601, 10)]
    assert [ended[SYNC + 10 * n] for n in (1, 2, 4, 5, 6, 7, 8)] == [
        5000.0, -5000.0, 5000.0, -5000.0, 5000.0, 5000.0, -5000.0,
    ]  # fmt: skip


def test_a_gap_empties_the_search_s_ring():
    # the code from epoch 0 is whole at every twentieth epoch and would be taken at 1500.
    # After a lost dump the search waits for 100 prompts in a row: with 1460 lost the
    # hundredth is 1560, with 1461 lost it is 1561 and the next whole code ends at 1580
    dumps = scripted.with_secondary(scripted.tone(1600), L5.secondary(18), 0)
    for lost, sync in ((1460, 1560), (1461, 1580)):
        r = _run(_pilot(), _without(dumps, lost, lost))
        assert [e for e, x in r.items() if x.events & EV_SYNC] == [sync]
        assert r[1600].sync_origin == sync - 20


@LOOPS
def test_a_gap_across_the_stage_change(make):
    dumps = scripted.tone(1100, size=1_000_000, turn=TURN)
    r = _run(make(), _without(dumps, 498, 502))
    moves = {e: r[e].doppler - r[e - 1].doppler for e in r if e - 1 in r}
    assert moves[497] == pytest.approx(20 * 0.02, rel=1e-4)  # 5 Hz
    assert r[503].doppler == r[497].doppler  # no difference across the gap
    assert moves[504] == pytest.approx(8 * 0.02, rel=1e-4)  # 2 Hz, the stage of epoch 504
    # across the pull-in's end: the Costas loop on the first dump after it
    r = _run(make(), _without(dumps, 995, 1004))
    assert not r[994].phase_valid and r[1005].phase_valid
    assert r[1005].events == EV_GAP | EV_WINDOW and r[1005].gap == 10


def test_a_gap_across_a_sum_s_boundary():
    # the last three dumps of the second sum and the first three of the third: neither is
    # a sum, the fourth is the next
    dumps = _coded(scripted.tone(1700))
    r = _run(_pilot(), _without(dumps, SYNC + 38, SYNC + 43))
    assert [e for e, x in r.items() if x.events & EV_SUM] == [SYNC + 20, *range(SYNC + 80, 1701, 20)]


def _cn0(cn0: float, powers: list[float]) -> float:
    """The C/N0 estimate after a window of prompts of these powers."""
    m2 = m4 = 0.0
    for p in powers:
        m2, m4 = m2 + p, m4 + p * p
    m2, m4 = m2 / len(powers), m4 / len(powers)
    s = sqrt(2.0 * m2 * m2 - m4)
    return cn0 + 0.5 * (10.0 * log10(s / (m2 - s) / 1e-3) - cn0)


@LOOPS
def test_a_window_closes_at_the_first_dump_at_or_after_its_close(make):
    # prompts of two sizes in turn, so that a window's moments depend on which dumps it saw
    dumps = [Dump(k, 0, 0, 900 if k % 3 else 1100, 0, 0, 0, 0) for k in range(1, 3001)]
    power = {d.epoch: float(d.ip * d.ip) for d in dumps}
    r = _run(make(), _without(dumps, 1990, 2010))
    # the second window's close fell in the gap: it closes at the first dump after it, with
    # that dump in it, and the third on its schedule
    assert [e for e, x in r.items() if x.events & EV_WINDOW] == [1000, 2011, 3000]
    first = _cn0(45.0, [power[e] for e in range(1, 1001)])
    second = _cn0(first, [power[e] for e in (*range(1001, 1990), 2011)])
    third = _cn0(second, [power[e] for e in range(2012, 3001)])
    assert 45.5 < first < 47.0 and len({first, second, third}) == 3
    assert (r[1000].cn0, r[2011].cn0, r[3000].cn0) == (first, second, third)
    assert r[1989].cn0 == first and r[2999].cn0 == second
    assert all(r[e].lock_valid and r[e].phase_lock == 1.0 for e in (1000, 2011, 3000))
    # a gap that ends on the close: the window closes there, on schedule
    r = _run(make(), _without(dumps, 1990, 1999))
    assert [e for e, x in r.items() if x.events & EV_WINDOW] == [1000, 2000, 3000]
    assert r[2000].cn0 == _cn0(first, [power[e] for e in (*range(1001, 1990), 2000)])


@LOOPS
def test_the_pull_in_s_window_is_the_first_whenever_it_closes(make):
    # a prompt that turns for good is bad on phase in every window. The first closes late,
    # after a gap across epoch 1000, and is still the pull-in's: the track ends on the two
    # after it
    dumps = scripted.tone(3100, turn=TURN)
    loop = make()
    results = [loop.update(d, lost) for d, lost in _without(dumps, 995, 1005)]
    windows = [x for x in results if x.events & EV_WINDOW]
    assert [x.epoch for x in windows] == [1006, 2000, 3000]
    assert [x.ended for x in windows] == [ENDED_NO, ENDED_NO, ENDED_LOCK]


@LOOPS
def test_100_lost_dumps_ride_through_and_101_end_the_track(make):
    dumps = scripted.tone(2400, size=1_000_000, turn=TURN)
    for lost in (1, 100):
        loop = make()
        r = _run(loop, _without(dumps, 201, 200 + lost))
        assert r[201 + lost].events == EV_GAP and r[201 + lost].gap == lost
        assert r[2400].ended == ENDED_NO and loop.locked and loop.epoch == 2400
    loop = make()
    pairs = _without(dumps, 201, 301)
    results = [loop.update(d, lost) for d, lost in pairs[:230]]
    before, at, after = results[199], results[200], results[201:]
    # the track ends at the dump that reports 101: nothing is taken from it, the words and
    # the epoch are the last ones
    assert (at.ended, at.events, at.gap) == (ENDED_GAP, EV_GAP, 101)
    assert at == replace(before, ended=ENDED_GAP, events=EV_GAP, gap=101)
    assert not loop.locked and loop.epoch == 200
    assert all(x == replace(at, events=0) for x in after)


@LOOPS
def test_a_gap_at_the_first_dump(make):
    dumps = scripted.tone(40, size=1_000_000, turn=TURN)
    # five dumps lost before the first one given
    loop = make()
    r = [loop.update(d, lost) for d, lost in _without(dumps, 1, 5)]
    assert [x.epoch for x in r] == list(range(6, 41))
    assert (r[0].events, r[0].gap, r[0].doppler) == (EV_GAP, 5, 100.0)
    assert r[1].doppler - 100.0 == pytest.approx(20 * 0.02, rel=1e-4) and r[1].events == 0
    # the same reported with the first dump of a loop that skips one: that dump is skipped,
    # its result has the count of the lost ones, and the epochs go on from there
    loop = Tracker(FS, F_IF, 100.0, skip_first=True)
    if make is _pilot:
        loop = PilotTracker(L5, 18, FS, 0.0, 100.0, skip_first=True)
    r = [loop.update(d, lost) for d, lost in _without(dumps, 1, 5)]
    assert [x.epoch for x in r] == [5, *range(6, 40)]
    assert (r[0].events, r[0].gap, r[0].doppler) == (EV_GAP, 5, 100.0)
    assert r[1].doppler == 100.0 and r[1].events == 0  # the first prompt taken has no predecessor
    assert r[2].doppler - 100.0 == pytest.approx(20 * 0.02, rel=1e-4)


@LOOPS
def test_a_lost_count_of_all_ones_ends_the_track(make):
    dumps = scripted.tone(12, size=1_000_000, turn=TURN)
    loop = make()
    for d in dumps[:10]:
        last = loop.update(d)
    ended = loop.update(Dump(11 + 0xFFFFFFFF, 0, 0, 1000, 0, 0, 0, 0), 0xFFFFFFFF)
    assert ended == replace(last, ended=ENDED_GAP, events=EV_GAP, gap=0xFFFFFFFF)
    assert loop.epoch == 10 and not loop.locked  # no count moved
    # and as the first thing a loop is told
    loop = make()
    ended = loop.update(dumps[0], 0xFFFFFFFF)
    assert (ended.epoch, ended.ended, ended.gap, ended.doppler) == (0, ENDED_GAP, 0xFFFFFFFF, 100.0)
    assert ended.steps == make().steps() and loop.epoch == 0


def test_a_sum_lost_to_a_gap_is_not_one_of_the_ten():
    # the sums of the first 200 ms after a sync, the fourth lost to a gap: nine events
    dumps = _coded(scripted.tone(SYNC + 200))
    r = _run(_pilot(), _without(dumps, SYNC + 61, SYNC + 61))
    assert len([e for e, x in r.items() if x.events & EV_SUM]) == 9
    assert EV_SUM & r[SYNC + 60].events and not EV_SUM & r[SYNC + 80].events


@LOOPS
def test_a_late_commit_is_one_event_and_changes_no_arithmetic(make):
    rng = np.random.default_rng(5)
    dumps = [
        Dump(d.epoch, *(int(x) for x in rng.integers(-40, 40, 6) + (0, 0, d.ip, d.qp, 0, 0)), 0)
        for d in scripted.tone(1300, turn=TURN / 20)
    ]
    plain, late = make(), make()
    after = {17, 500, 501, 999, 1200}  # the dumps after which a commit was late
    for d in dumps:
        a, b = plain.update(d), late.update(d)
        assert a == replace(b, events=b.events & ~EV_LATE), d.epoch
        assert bool(b.events & EV_LATE) == (d.epoch - 1 in after), d.epoch
        if d.epoch in after:
            late.late_commit()
            late.late_commit()  # told twice: one event
    # a loop that has ended has no events to give
    ended = make()
    ended.update(dumps[0], GAP_LIMIT + 1)
    ended.late_commit()
    assert ended.update(dumps[1]).events == 0
    # a commit late before the gap that ends the track is told with that gap
    ending = make()
    ending.update(dumps[0])
    ending.late_commit()
    last = ending.update(dumps[1], GAP_LIMIT + 1)
    assert (last.ended, last.events) == (ENDED_GAP, EV_LATE | EV_GAP)


@LOOPS
def test_a_sum_past_the_channel_s_limit_ends_the_track(make):
    dumps = scripted.tone(230, size=1_000_000, turn=TURN)

    def results(field, value):
        loop = make()
        return loop, [loop.update(replace(d, **{field: value}) if d.epoch == 201 else d) for d in dumps]

    for field in ("ie", "qe", "ip", "qp", "il", "ql", "ipd", "qpd"):
        for sign in (1, -1):
            # a sum at the limit is taken
            loop, r = results(field, sign * SUM_LIMIT)
            assert all(x.ended == ENDED_NO for x in r) and loop.epoch == 230, (field, sign)
            # one count past it ends the track: nothing is taken from the dump, the words
            # and the epoch are the last ones
            loop, r = results(field, sign * (SUM_LIMIT + 1))
            before, at, after = r[199], r[200], r[201:]
            assert before.events == 0 and at == replace(before, ended=ENDED_SUM), (field, sign)
            assert not loop.locked and loop.epoch == 200
            assert all(x == replace(at, events=0) for x in after)


@LOOPS
def test_a_sum_past_the_limit_is_told_with_what_came_before_it(make):
    # a late commit and three lost dumps before the dump that ends the track: both are
    # told, and the lost dumps move no count
    dumps = scripted.tone(230, size=1_000_000, turn=TURN)
    loop = make()
    r = [loop.update(d) for d in dumps[:200]]
    loop.late_commit()
    at = loop.update(replace(dumps[203], qp=-SUM_LIMIT - 1), 3)
    assert at == replace(r[-1], ended=ENDED_SUM, events=EV_LATE | EV_GAP, gap=3)
    assert loop.epoch == 200
    # and the limit of the lost dumps is looked at first
    loop = make()
    r = [loop.update(d) for d in dumps[:200]]
    at = loop.update(replace(dumps[203], qp=-SUM_LIMIT - 1), GAP_LIMIT + 1)
    assert (at.ended, at.gap) == (ENDED_GAP, GAP_LIMIT + 1)


@LOOPS
def test_a_dump_must_follow_by_the_lost_count(make):
    dumps = scripted.tone(10)
    loop = make()
    loop.update(dumps[0])
    for dump, lost in ((dumps[2], 0), (dumps[2], 2), (dumps[0], 0), (dumps[1], 1)):
        with pytest.raises(ValueError, match="dump epoch"):
            loop.update(dump, lost)
    assert loop.update(dumps[2], 1).epoch == 3 and loop.update(dumps[3]).epoch == 4


TAPS = ("ie", "qe", "ip", "qp", "il", "ql", "ipd", "qpd")


@LOOPS
def test_a_sum_that_is_no_number_ends_the_track(make):
    # as a sum past the limit does: nothing is taken from the dump, whichever tap it is
    dumps = scripted.tone(230, size=1_000_000, turn=TURN)
    for field in TAPS:
        for value in (nan, inf, -inf):
            loop = make()
            r = [loop.update(replace(d, **{field: value}) if d.epoch == 201 else d) for d in dumps]
            before, at, after = r[199], r[200], r[201:]
            assert at == replace(before, ended=ENDED_SUM), (field, value)
            assert not loop.locked and loop.epoch == 200
            assert all(x == replace(at, events=0) for x in after)
    # the partial first dump is looked at too, as it is for the limit
    for loop in (Tracker(FS, F_IF, 100.0, skip_first=True), PilotTracker(L5, 18, FS, 0.0, 100.0, skip_first=True)):
        assert loop.update(replace(dumps[0], ql=nan)).ended == ENDED_SUM


def _as(kind, dump: Dump) -> Dump:
    """The dump with its sums in a NumPy integer type."""
    return replace(dump, **{field: kind(getattr(dump, field)) for field in TAPS})


@pytest.mark.parametrize("kind", [np.int32, np.int64])
def test_an_integer_of_any_integer_type_is_taken_as_the_integer(kind):
    # the vector whose 20 ms sum has a power the doubles get wrong in the last place: its
    # dumps in a NumPy type give the results of the Python integers, the lock value too
    v = make_vectors.MAKERS["l5-sum-power"]()
    own = PilotTracker(SIGNALS[v.signal], v.prn, v.fs, v.f_if, v.doppler, v.cn0, v.skip_first)
    other = PilotTracker(SIGNALS[v.signal], v.prn, v.fs, v.f_if, v.doppler, v.cn0, v.skip_first)
    for dump, lost, _ in v.told:
        assert own.update(dump, lost) == other.update(_as(kind, dump), lost), dump.epoch
    assert own.locked and own.result.lock_valid


@LOOPS
@pytest.mark.parametrize("kind", [np.int32, np.int64])
def test_the_limit_holds_at_the_end_of_an_integer_type(make, kind):
    # where the size of the number is no number of the type
    dump = scripted.tone(1, size=1_000_000)[0]
    for value in (kind(-(2**31)), kind(SUM_LIMIT + 1), kind(-SUM_LIMIT - 1)):
        loop = make()
        assert loop.update(replace(dump, qe=value)).ended == ENDED_SUM
    loop = make()
    assert loop.update(replace(dump, qe=kind(-SUM_LIMIT), il=kind(SUM_LIMIT))).ended == ENDED_NO


@LOOPS
def test_a_lost_count_that_is_no_count_is_refused(make):
    dumps = scripted.tone(14, turn=TURN)
    loop, twin = make(), make()
    for d in dumps[:10]:
        loop.update(d)
        twin.update(d)
    loop.late_commit()
    twin.late_commit()
    # a dump again or an earlier one under a negative count, a part of a dump, a real
    # number even when it is whole, a count the 32 bits of the wire do not hold
    refused = [(dumps[9], -1), (dumps[8], -2), (dumps[10], 0.5), (dumps[10], 0.0), (dumps[11], 1.0),
               (dumps[10], nan), (dumps[10], None), (dumps[10], "1"), (dumps[10], 2**32),
               (Dump(11 + 2**40, 0, 0, 1000, 0, 0, 0, 0), 2**40), (dumps[10], -(2**40))]  # fmt: skip
    for dump, lost in refused:
        with pytest.raises(ValueError, match="count of lost dumps"):
            loop.update(dump, lost)
    # and nothing has changed: the next result is the one of a loop not asked, the late
    # commit in it
    at = loop.update(dumps[10])
    assert at == twin.update(dumps[10]) and at.events == EV_LATE
    # a count in another integer type is that count
    at = loop.update(dumps[12], np.uint32(1))
    assert at == twin.update(dumps[12], 1) and type(at.gap) is int and type(at.epoch) is int
    assert loop.update(dumps[13], False) == twin.update(dumps[13])
    # as the first thing a loop is told
    loop = make()
    with pytest.raises(ValueError, match="count of lost dumps"):
        loop.update(dumps[0], 0.5)
    assert loop.update(dumps[0]) == make().update(dumps[0])
    # a loop that has ended looks at nothing it is given
    ended = make()
    last = ended.update(dumps[0], GAP_LIMIT + 1)
    assert ended.update(dumps[1], -1) == replace(last, events=0)


@LOOPS
def test_a_refused_update_keeps_the_late_commit_for_the_next_result(make):
    dumps = scripted.tone(14, turn=TURN)
    loop = make()
    for d in dumps[:10]:
        loop.update(d)
    loop.late_commit()
    with pytest.raises(ValueError, match="dump epoch"):
        loop.update(dumps[11])
    with pytest.raises(ValueError, match="count of lost dumps"):
        loop.update(dumps[11], -1)
    # told once, with the result that is given
    assert loop.update(dumps[11], 1).events == EV_LATE | EV_GAP
    assert loop.update(dumps[12]).events == 0


# On the recordings: one parked satellite of each signal through the model channel, from
# the acquisition, with dumps withheld from the loop.
TRACKS = ["parked-L1CA-29", "parked-L5-18", "parked-E5A-11"]
SECONDS = 4.2


class _Withheld:
    """A tracker that is not given the dumps of the epochs `first` to `first + n - 1` and is
    told so with the next one. `doppler_by_dump` is the Doppler in force after each dump the
    channel gave: while dumps are withheld the channel keeps the words it has."""

    def __init__(self, tracker, first: int = 0, n: int = 0):
        self.t, self.first, self.n = tracker, first, n
        self.results, self.doppler_by_dump = [], []
        self._last = None

    def __getattr__(self, name):
        return getattr(self.t, name)

    def update(self, dump):
        epoch = len(self.doppler_by_dump)  # the first dump is the partial one, epoch 0
        if not self.first <= epoch < self.first + self.n:
            lost = self.n if self.n and epoch == self.first + self.n else 0
            self._last = self.t.update(dump, lost)
            self.results.append(self._last)
        self.doppler_by_dump.append(self._last.doppler)
        return self._last


@cache
def _codes(captures, set_name: str, band: str) -> np.ndarray:
    rec = freeze_set.source(set_name, band)
    samples = SampleFile(capture_file(captures, rec.name), FS, rec.iq)
    x = samples.read(freeze_set.first_sample(set_name), round(SECONDS * FS))
    return to_iq_sign(x) if rec.iq else to_sign_mag(x.real)


@cache
def _withheld(captures, name: str, first: int = 0, n: int = 0) -> _Withheld:
    """The loop of a track run from the set's acquisition on SECONDS of its recording."""
    set_name, signal, _ = freeze_set.parse(name)
    acq = baseline.read(capture_file(captures, f"{FROZEN}/acq/{set_name}.acq"))
    ch, tracker = record_streams.started(name, acq)
    run = _Withheld(tracker, first, n)
    track_model(ch, run, _codes(captures, set_name, BAND[signal]))
    return run


NEEDS = pytest.mark.needs_captures(
    FROZEN, freeze_set.source("parked", "L1").name, freeze_set.source("parked", "L5").name
)


@NEEDS
@pytest.mark.parametrize("n", [1, 20, 100])
@pytest.mark.parametrize("name", TRACKS)
def test_a_gap_after_lock_keeps_the_carrier_phase(name, n, captures):
    whole = _withheld(captures, name)
    first = 2500  # a second after the pilots' sync
    run = _withheld(captures, name, first, n)
    assert not run.results[-1].ended and run.results[-1].epoch > 4100
    assert [(r.epoch, r.gap) for r in run.results if r.events & EV_GAP] == [(first + n, n)]
    # the carrier phase is the sum of the Doppler in force: its difference from the run
    # without the gap, from the gap's first dump to a second after its last
    doppler = np.array(run.doppler_by_dump) - np.array(whole.doppler_by_dump)
    assert not doppler[:first].any()
    moved = float(np.sum(doppler[first : first + n + 1000])) * 1e-3
    print(f"{name}: {n} dumps withheld, the phase a second later {moved:+.4f} cycle")
    assert abs(moved) < 0.01


@NEEDS
@pytest.mark.parametrize("first, n", [(300, 100), (480, 100), (950, 100), (1450, 100), (480, 1), (1450, 20)])
@pytest.mark.parametrize("name", TRACKS)
def test_a_gap_before_lock_leaves_the_track_locked_on_the_true_alignment(name, first, n, captures):
    run = _withheld(captures, name, first, n)
    last = run.results[-1]
    assert not last.ended and last.epoch > 4100 and last.lock_valid and last.phase_lock > 0.5
    if "L1CA" in name:
        return
    whole = _withheld(captures, name).results[-1]
    length = len(SIGNALS[freeze_set.parse(name)[1]].secondary(freeze_set.parse(name)[2]))
    print(f"{name}: {n} withheld from {first}: origin {last.sync_origin}, without {whole.sync_origin}")
    assert last.sync_polarity and (last.sync_origin - whole.sync_origin) % length == 0


@NEEDS
@pytest.mark.parametrize("n", [1, 20, 100])
@pytest.mark.parametrize("name", TRACKS[1:])
def test_a_gap_around_the_sync_leaves_it_on_the_true_alignment(name, n, captures):
    whole = _withheld(captures, name)
    sync = next(r.epoch for r in whole.results if r.events & EV_SYNC)
    length = len(SIGNALS[freeze_set.parse(name)[1]].secondary(freeze_set.parse(name)[2]))
    for first in (sync - 5, sync + 6):
        last = _withheld(captures, name, first, n).results[-1]
        assert not last.ended and last.lock_valid and last.phase_lock > 0.5
        assert last.sync_polarity and (last.sync_origin - whole.results[-1].sync_origin) % length == 0
