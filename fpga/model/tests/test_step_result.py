"""The record a loop's update returns: the step words with what made them, the events of
that dump alone, the levels, and the values of the last lock window. A reader needs no
state of the loop beside it."""

import dataclasses
import math
from math import atan, atan2, cos, pi, sin

import numpy as np
import pytest
import scripted
from pyrx.codes import CA_CHIP_RATE, gps_ca
from pyrx.signals import L1_FREQ
from pyrx.signalspec import L5, SIGNALS

from fpgamodel import stream
from fpgamodel.channel import Channel, Dump, code_step, nco_step
from fpgamodel.loop import (
    ENDED_CODE_HIGH,
    ENDED_LOCK,
    ENDED_NO,
    ENDED_SUM,
    EV_COAST,
    EV_SUM,
    EV_SYMBOL,
    EV_SYNC,
    EV_WINDOW,
    PilotTracker,
    StepResult,
    Tracker,
    track_model,
)
from fpgamodel.quantize import code_bits

FS, F_IF = 24e6, 6.0e6
PRN = 18
SEC = L5.secondary(PRN)
OTHER = ~EV_SYMBOL  # every event but a data symbol's end, which a pilot gives every 10 ms
K0 = 4000  # where a synced pilot loop is taken: a 1 s window and a 20 ms sum start here


def _dump(k, ip=1000, qp=0, ie=0, il=0):
    return Dump(k, ie, 0, ip, qp, il, 0, 0)


def _turning(k, turn):
    return _dump(k, round(1000 * cos(k * turn)), round(1000 * sin(k * turn)))


def _pilot(cn0=40.0, doppler=100.0, fs=FS):
    return scripted.synced_pilot(L5, PRN, fs, doppler, cn0, epochs=K0)


def _pilot_dump(tr, size=1000, phase=0.0):
    """The next dump of a pilot loop: its prompt carries the secondary chip of its epoch."""
    k = tr.epoch
    chip = int(SEC[k % len(SEC)])
    return _dump(k + 1, round(size * chip * cos(phase)), round(size * chip * sin(phase)), 100, 100)


def test_the_result_carries_the_words_and_what_made_them():
    tracker = Tracker(FS, F_IF, 250.0)
    for k in range(1, 1300):
        r = tracker.update(_turning(k, 0.02) if k <= 1000 else _dump(k, 1000, 30, 300, 100))
        assert isinstance(r, StepResult) and r.epoch == k == tracker.epoch
        assert (r.carr_step, r.code_step) == tracker.steps()
        assert (r.doppler, r.rate_offset) == (tracker.doppler, tracker.rate_offset)
        # the words are those of the result's own doubles
        assert r.carr_step == nco_step(F_IF + r.doppler, FS)
        chip_rate = CA_CHIP_RATE * (1.0 + r.doppler / L1_FREQ) + r.rate_offset
        assert r.code_step == code_step(chip_rate, FS)
        assert (r.ended, r.gap, r.symbol, r.sync_origin, r.sync_polarity) == (ENDED_NO, 0, 0.0, 0, 0)
        assert r.fading == tracker.fading and not r.coasting
    assert r.doppler != 250.0 and r.rate_offset > 0.0


def test_a_window_s_close_is_one_dump_s_event():
    tracker = Tracker(FS, F_IF, 0.0, cn0=41.0)
    results = {}
    for k in range(1, 2501):
        # magnitudes 2 % apart: a C/N0 far above the seed's
        results[k] = tracker.update(_dump(k, 1020 if k % 2 else 980, 100))
    assert [k for k, r in results.items() if r.events & EV_WINDOW] == [1000, 2000]
    assert all(r.events in (0, EV_WINDOW) for r in results.values())
    # before the first close: the seed's C/N0, and no lock value
    first = results[999]
    assert (first.cn0, first.phase_lock, first.lock_valid, first.no_power) == (41.0, 0.0, False, 0)
    # at a close and until the next: that window's values
    for close in (1000, 2000):
        at = results[close]
        assert at.lock_valid and at.phase_lock == pytest.approx((1 - 0.01) / (1 + 0.01), rel=1e-3)
        assert at.cn0 > 41.0 and (close == 1000 or at.cn0 == tracker.cn0)
        for k in range(close, min(close + 1000, 2501)):
            r = results[k]
            assert (r.cn0, r.phase_lock, r.lock_valid) == (at.cn0, at.phase_lock, at.lock_valid)
    assert results[2000].cn0 > results[1000].cn0 > 41.0
    assert tracker.phase_lock == results[2500].phase_lock


def test_a_window_without_power_has_no_lock_value():
    tracker = Tracker(FS, F_IF, 0.0)
    for k in range(1, 2001):
        r = tracker.update(_dump(k, 0, 0) if k > 1000 else _dump(k))
        if k == 1000:
            assert r.lock_valid and r.phase_lock == 1.0
    assert r.events == EV_WINDOW and not r.lock_valid and r.phase_lock == 0.0
    assert math.isnan(tracker.phase_lock) and r.ended == ENDED_NO  # not bad on phase


def _l1_from_the_start():
    return Tracker(FS, F_IF, 250.0)


def _pilot_from_the_start():
    return PilotTracker(L5, PRN, FS, 0.0, 250.0)


@pytest.mark.parametrize("make", [_l1_from_the_start, _pilot_from_the_start])
def test_windows_without_power_are_counted_and_never_bad(make):
    # three seconds of signal (a pilot's sync has stood by then), three of nothing, one of
    # signal again
    dumps = scripted.with_secondary(scripted.tone(7000), SEC, 0)
    dumps = [_dump(d.epoch, 0, 0) if 3000 < d.epoch <= 6000 else d for d in dumps]
    loop = make()
    r = {d.epoch: loop.update(d) for d in dumps}
    closes = [k for k, x in r.items() if x.events & EV_WINDOW]
    assert closes == [*range(1000, 7001, 1000)]
    # the count is of windows in a row whose lock value has no denominator, and falls to
    # zero with the next window that has one
    assert [r[k].no_power for k in closes] == [0, 0, 0, 1, 2, 3, 0]
    assert [r[k].lock_valid for k in closes] == [True, True, True, False, False, False, True]
    assert all(r[k].phase_lock == 0.0 for k in (4000, 5000, 6000)) and r[7000].phase_lock == 1.0
    # between the closes it stands
    assert all(r[k].no_power == 3 for k in range(6000, 7000)) and r[3999].no_power == 0
    # no window was bad: the estimate of C/N0 stands without power, and a window without
    # a lock value is not bad on phase
    assert r[6000].cn0 == r[3000].cn0 and r[7000].ended == ENDED_NO


@pytest.mark.parametrize("make", [_l1_from_the_start, _pilot_from_the_start])
def test_zeros_from_the_first_dump(make):
    # a dead input: every sum zero for five seconds
    loop = make()
    start = loop.steps()
    results = [loop.update(Dump(k, 0, 0, 0, 0, 0, 0, 0)) for k in range(1, 5001)]
    for k, r in enumerate(results, 1):
        assert all(math.isfinite(v) for v in dataclasses.astuple(r) if isinstance(v, float))
        # nothing moves: not the pull-in, not the carrier loop, not the DLL
        assert (r.carr_step, r.code_step, r.doppler, r.rate_offset) == (*start, 250.0, 0.0)
        assert not r.phase_valid and r.cn0 == 45.0 and not r.lock_valid and r.phase_lock == 0.0
        assert r.events == (EV_WINDOW if k % 1000 == 0 else 0)
        assert r.no_power == k // 1000
        assert not r.events & (EV_SYNC | EV_SUM) and r.sync_polarity == 0
    assert results[-1].ended == ENDED_NO and results[-1].no_power == 5


def test_the_phase_error_is_valid_only_for_a_taken_update():
    tracker = Tracker(FS, F_IF, 0.0)
    for k in range(1, 1001):  # the pull-in measures a turn between dumps, not a phase
        r = tracker.update(_turning(k, 0.01))
        assert not r.phase_valid and r.phase_error == 0.0
    r = tracker.update(_dump(1001, 1000, 250))
    assert r.phase_valid and r.phase_error == atan(250 / 1000) / (2.0 * pi)
    r = tracker.update(_dump(1002, 0, 1000))  # no in-phase part: the angle is undefined
    assert not r.phase_valid and r.phase_error == 0.0
    r = tracker.update(_dump(1003, -1000, 100))
    assert r.phase_valid and r.phase_error == atan(100 / -1000) / (2.0 * pi)

    pilot = _pilot()
    for n in range(40):
        r = pilot.update(_pilot_dump(pilot, phase=2.0))
        if (n + 1) % 20:
            assert not r.phase_valid and r.phase_error == 0.0 and r.events & OTHER == 0
        else:  # the dump that completes a sum: the four-quadrant phase of the sum
            assert r.events & OTHER == EV_SUM and r.phase_valid
            assert r.phase_error == pytest.approx(2.0 / (2.0 * pi), abs=1e-3)
            i, q = 20 * round(1000 * cos(2.0)), 20 * round(1000 * sin(2.0))
            assert r.phase_error == atan2(q, i) / (2.0 * pi)


def test_a_coast_is_an_event_and_coasting_a_level():
    # three sums taken, two that cancel (a sign that turns every dump), two taken
    pilot = _pilot()
    events, levels, valid = [], [], []
    for n in range(140):
        cancels = 60 <= n < 100
        size = -1000 if cancels and n % 2 else 1000
        r = pilot.update(_pilot_dump(pilot, size))
        events.append(r.events & OTHER)
        levels.append(r.coasting)
        valid.append(r.phase_valid)
        assert r.coasting == pilot.coasting
    ends = list(range(19, 140, 20))
    assert [n for n, e in enumerate(events) if e] == ends
    assert [events[n] for n in ends] == [EV_SUM] * 3 + [EV_SUM | EV_COAST] * 2 + [EV_SUM] * 2
    # the level: from the dump that completes the first coasted sum to the one before the
    # next taken sum's last
    assert [n for n, level in enumerate(levels) if level] == list(range(79, 119))
    assert [valid[n] for n in ends] == [True] * 3 + [False] * 2 + [True] * 2


def test_a_code_word_off_its_high_part_ends_the_track():
    # at 4.092 MHz a C/A chip is a quarter of a sample: the code word is 2^32 at no Doppler,
    # its high part 1 above it and 0 below
    fs = 4 * CA_CHIP_RATE
    # prompts that turn 0.6 rad a dump move the Doppler by 1.9 Hz a dump, the way they turn:
    # from 20 Hz above zero to below it, or from 20 Hz below to above
    for start, turn, high in ((20.0, -0.6, 1), (-20.0, 0.6, 0)):
        tracker = Tracker(fs, 1.0e6, start)
        assert tracker.steps()[1] >> 32 == high
        results = [tracker.update(_turning(k, turn)) for k in range(1, 40)]
        ended = next(r.epoch for r in results if r.ended)
        assert 10 < ended < 15
        for r in results[: ended - 1]:
            assert r.ended == ENDED_NO and r.code_step >> 32 == high and r.doppler * start > 0.0
        last = results[ended - 1]
        # the result that ends the track holds the words as the Doppler made them
        assert last.ended == ENDED_CODE_HIGH and last.code_step >> 32 == 1 - high
        assert last.doppler * start < 0.0 and last.events == 0
        assert not tracker.locked and tracker.ended == ENDED_CODE_HIGH
    # a pilot loop the same: at four samples a chip, 1 Hz above zero, a sum a fifth of a
    # cycle behind takes the Doppler 3 Hz down
    pilot = _pilot(doppler=1.0, fs=4 * L5.chip_rate)
    assert pilot.steps()[1] >> 32 == 1
    results = [pilot.update(_pilot_dump(pilot, phase=-0.4 * pi)) for _ in range(25)]
    assert [r.ended for r in results] == [ENDED_NO] * 19 + [ENDED_CODE_HIGH] * 6
    assert results[19].events & OTHER == EV_SUM
    assert results[19].doppler < 0.0 < results[18].doppler
    assert results[19].code_step >> 32 == 0 and results[20].events == 0


def _state(tracker):
    state = dict(vars(tracker))
    for name in ("_pll", "_pull"):
        if name in state:
            state[name] = dict(vars(state[name]))
    return state


@pytest.mark.parametrize("signal", ["L1CA", "L5", "E5A"])
def test_the_lock_lost_on_a_dump_whose_rate_no_word_says_ends_the_track_for_the_lock(signal):
    # prompts of one count at a C/N0 of 4 dB-Hz lose the lock at the second window's close,
    # and one early count on that dump adds half a chip a second: at a sample rate 0.3 Hz
    # above the chip rate no word says the new rate. The track has ended for its lock, and
    # the result keeps the last words beside the rate offset that has none
    spec = SIGNALS[signal]
    fs = spec.chip_rate + 0.3

    def loop():
        return PilotTracker(spec, 1, fs, 0.0, 0.0, 4.0) if spec.pilot else Tracker(fs, 0.0, 0.0, 4.0)

    tracker = loop()
    results = [tracker.update(Dump(k, int(k == 2000), 0, 1, 0, 0, 0, 0, 0, 0)) for k in range(1, 2003)]
    before, end = results[1998], results[1999]
    assert (before.ended, end.ended, end.epoch) == (ENDED_NO, ENDED_LOCK, 2000)
    assert before.rate_offset == 0.0 and 0.5 <= end.rate_offset < 0.51
    assert spec.chip_rate + end.rate_offset > fs
    assert (end.carr_step, end.code_step) == (before.carr_step, before.code_step)
    assert results[2000:] == [dataclasses.replace(end, events=0)] * 2
    # while the track goes on such a rate is still refused: the same early count a window
    # sooner, where the lock is not yet judged lost
    tracker = loop()
    for k in range(1, 1000):
        tracker.update(Dump(k, 0, 0, 1, 0, 0, 0, 0, 0, 0))
    with pytest.raises(ValueError, match="cannot be stepped"):
        tracker.update(Dump(1000, 1, 0, 1, 0, 0, 0, 0, 0, 0))
    assert tracker.ended == ENDED_NO


@pytest.mark.parametrize("reason", [ENDED_LOCK, ENDED_CODE_HIGH, ENDED_SUM])
def test_an_ended_loop_stays_ended(reason):
    if reason == ENDED_LOCK:
        tracker = Tracker(FS, F_IF, 0.0, cn0=4.0)  # noiseless dumps leave the seed: two bad windows
        dumps = (_dump(k) for k in range(1, 5000))
        last = 2000
    elif reason == ENDED_SUM:
        tracker = Tracker(FS, F_IF, 0.0)
        dumps = (_dump(k, il=2**24 + 1 if k == 701 else 0) for k in range(1, 5000))
        last = 700
    else:
        tracker = Tracker(4 * CA_CHIP_RATE, 1.0e6, 20.0)
        dumps = (_turning(k, -0.6) for k in range(1, 5000))
        last = None
    for d in dumps:
        r = tracker.update(d)
        if r.ended:
            break
    assert r.ended == reason and (last is None or r.epoch == last)
    assert (r.events & EV_WINDOW != 0) == (reason == ENDED_LOCK)
    assert not tracker.locked
    before = _state(tracker)
    for n in range(1, 2500):  # past another window's close
        again = tracker.update(_dump(d.epoch + n, 777, 777, 50, 20))
        assert again == dataclasses.replace(r, events=0)
        assert _state(tracker) == before
    # not even the order of the dumps is looked at any more
    assert tracker.update(_dump(1)) == dataclasses.replace(r, events=0)


def test_a_result_s_fields_are_plain_numbers():
    # every field an int, a float or a bool, and no float a not-a-number, on noise with
    # dumps of nothing among it. These inputs reach no lost dump, no late commit, no
    # dropped sync and no window without a lock value: the edge vectors do, and
    # `test_vectors.py` holds every double of theirs to be a number
    rng = np.random.default_rng(8)
    trackers = [Tracker(FS, F_IF, 0.0), _pilot(), Tracker(FS, F_IF, 0.0, skip_first=True)]
    for tracker in trackers:
        for n in range(3500):
            if rng.random() < 0.2 or 1500 <= n < 2600:
                sums = [0] * 6  # zeros: single, and for 1,100 dumps across a close
            else:
                sums = [int(x) for x in rng.integers(-2000, 2000, 6)]
            k = tracker._last_epoch + 1 if tracker._last_epoch else (tracker.epoch + 1)
            r = tracker.update(Dump(k, *sums, 0))
            for field in dataclasses.fields(r):
                value = getattr(r, field.name)
                assert not (isinstance(value, float) and math.isnan(value)), field.name
                assert type(value) in (int, float, bool), field.name
            if r.ended:
                break


def test_a_result_of_the_words_alone_says_nothing_else():
    # what a tracker that gives only its words returns: no event, no end, nothing valid,
    # every value zero
    r = StepResult(7, 0x1234, 0x56789)
    rest = {f.name: getattr(r, f.name) for f in dataclasses.fields(r)[3:]}
    assert rest == {
        "doppler": 0.0,
        "rate_offset": 0.0,
        "ended": ENDED_NO,
        "events": 0,
        "sync_origin": 0,
        "sync_polarity": 0,
        "gap": 0,
        "phase_error": 0.0,
        "phase_valid": False,
        "fading": False,
        "coasting": False,
        "cn0": 0.0,
        "phase_lock": 0.0,
        "lock_valid": False,
        "no_power": 0,
        "symbol": 0.0,
    }


@pytest.mark.parametrize("make", [_l1_from_the_start, _pilot_from_the_start])
def test_a_loop_has_no_result_before_its_first_dump(make):
    tracker = make()
    assert tracker.result is None
    assert tracker.locked and tracker.ended == ENDED_NO


def test_a_skipped_first_dump_gives_the_words_of_the_start():
    tracker = Tracker(FS, F_IF, 250.0, cn0=38.0, skip_first=True)
    r = tracker.update(_dump(1, 5, 5))
    assert (r.epoch, r.events, r.ended) == (0, 0, ENDED_NO)
    assert (r.carr_step, r.code_step) == tracker.steps()
    assert (r.doppler, r.cn0, r.phase_valid, r.lock_valid) == (250.0, 38.0, False, False)
    assert tracker.update(_dump(2)).epoch == 1


class Stepping:
    """The least a loop must be for `track_model`: it returns words and says when it ends."""

    doppler = 0.0
    locked = True

    def __init__(self, words, ends_at=None):
        self.words, self.ends_at, self.seen = words, ends_at, []

    def steps(self):
        return self.words

    def update(self, dump):
        self.seen.append(dump.epoch)
        ended = ENDED_LOCK if len(self.seen) == self.ends_at else ENDED_NO
        return StepResult(len(self.seen), *self.words, doppler=-3.5, ended=ended)


def test_any_tracker_of_the_protocol_runs():
    fs = 5e6
    words = (nco_step(1.25e6, fs), code_step(CA_CHIP_RATE, fs))
    codes = np.zeros(int(fs * 0.0125), dtype=np.uint8)

    def channel():
        ch = Channel(code_bits(gps_ca(7)))
        ch.set_steps(*words)  # before the enable: a running channel takes them a period on
        ch.enabled = True
        return ch

    loop = Stepping(words)
    history = track_model(channel(), loop, codes)
    assert loop.seen == list(range(1, 13)) and len(history) == 12
    assert {e.doppler for e in history} == {-3.5}  # the result's, not the attribute
    # the run ends with the dump whose result says so
    loop = Stepping(words, ends_at=5)
    assert len(track_model(channel(), loop, codes)) == 5 and loop.seen == [1, 2, 3, 4, 5]


def test_a_result_goes_through_a_record_unchanged():
    results = []
    tracker = Tracker(FS, F_IF, -1234.5)
    for k in range(1, 1200):
        results.append(tracker.update(_turning(k, 0.01) if k < 1100 else _dump(k, 0, 5)))
    pilot = _pilot()
    for n in range(1100):
        size = -1000 if 300 <= n < 400 and n % 2 else 1000
        results.append(pilot.update(_pilot_dump(pilot, size, phase=0.4)))
    extremes = StepResult(
        epoch=2**32 - 1, carr_step=2**32 - 1, code_step=2**34 - 1, doppler=-0.0,
        rate_offset=5e-324, ended=3, events=0xFFFF, sync_origin=-(2**31), sync_polarity=-1,
        gap=2**32 - 1, phase_error=-0.5, phase_valid=True, fading=True, coasting=True,
        cn0=1.7976931348623157e308, phase_lock=-1.0, lock_valid=True, no_power=2**32 - 1,
        symbol=-1e300,
    )  # fmt: skip
    results.append(extremes)
    assert {r.events & OTHER for r in results} >= {0, EV_WINDOW, EV_SUM, EV_SUM | EV_COAST}
    assert any(r.events & EV_SYMBOL for r in results)
    records = np.zeros(len(results), dtype=stream.RECORD_V2)
    for n, r in enumerate(results):
        records[n] = stream.result_record(r)
    assert not records["count"].any() and not records["sums"].any()  # the caller's to fill
    back = [stream.result_of(record) for record in np.frombuffer(records.tobytes(), stream.RECORD_V2)]
    assert back == results
    assert math.copysign(1.0, back[-1].doppler) == -1.0  # the bytes, not the value
    for field in dataclasses.fields(StepResult):
        assert type(getattr(back[0], field.name)) is type(getattr(results[0], field.name))
    assert stream.RECORD_V2.itemsize == 145 and stream.RECORDS[2] is stream.RECORD_V2
    # the layout a reader in another language is written against: every field's offset
    assert {name: stream.RECORD_V2.fields[name][1] for name in stream.RECORD_V2.names} == {
        "count": 0, "sample": 8, "chip_q": 16, "code_frac": 20, "sums": 24, "lost": 56, "late": 60,
        "epoch": 61, "carr_step": 65, "code_lo": 69, "code_hi": 73, "ended": 74, "events": 75,
        "sync_origin": 77, "sync_polarity": 81, "phase_valid": 82, "fading": 83, "coasting": 84,
        "lock_valid": 85, "pad": 86, "gap": 89, "no_power": 93, "doppler": 97, "rate_offset": 105,
        "phase_error": 113, "cn0": 121, "phase_lock": 129, "symbol": 137,
    }  # fmt: skip
