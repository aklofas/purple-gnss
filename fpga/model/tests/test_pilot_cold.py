"""The pilot loop from the acquisition on: its sequence on dumps made by hand, where every
event can be worked out, its sync on the parked recordings against pyrx's, and the whole
loop on pyrx's own sums against pyrx."""

from dataclasses import replace
from math import inf, isnan, nan, pi
from pathlib import Path

import baseline
import freeze_set
import numpy as np
import pytest
import record_streams
import scripted
from conftest import capture_file
from freeze_set import BAND
from pyrx.samples import SampleFile
from pyrx.signalspec import SIGNALS
from pyrx.tracking import PILOT_PULL_IN, SEC_SEARCH_FROM, PullIn

from fpgamodel.channel import Dump
from fpgamodel.loop import (
    ENDED_LOCK,
    ENDED_NO,
    EV_COAST,
    EV_SUM,
    EV_SYMBOL,
    EV_SYNC,
    EV_SYNC_DROPPED,
    EV_WINDOW,
    PilotTracker,
    Tracker,
    track_model,
)
from fpgamodel.quantize import to_iq_sign

L5, E5A = SIGNALS["L5"], SIGNALS["E5A"]
FS = 24e6
FROZEN = "loops/frozen"
ORIGIN = 7  # where the scripted secondary codes start
SYNC = 1507  # the epoch that then completes the first alignment from SEC_SEARCH_FROM on
SIGNAL = [(L5, 18), (E5A, 8)]


def _loop(spec=L5, prn=18, doppler=100.0) -> PilotTracker:
    return PilotTracker(spec, prn, FS, 0.0, doppler)


def _run(loop, dumps) -> list:
    return [loop.update(d) for d in dumps]


def _coded(spec, prn, n, polarity=1, origin=ORIGIN, **tone) -> list[Dump]:
    """A steady prompt under the signal's secondary code."""
    return scripted.with_secondary(scripted.tone(n, **tone), spec.secondary(prn), origin, polarity)


def test_the_scripted_sync_epoch():
    # the secondary codes' lengths divide 100: the alignment that starts at ORIGIN is whole
    # at the epochs ORIGIN + a multiple of the length, and SYNC is the first from 1500 on
    assert SEC_SEARCH_FROM == 1500
    for spec, prn in SIGNAL:
        length = len(spec.secondary(prn))
        assert (SYNC - ORIGIN) % length == 0 and SYNC - length < SEC_SEARCH_FROM <= SYNC


def test_the_pull_in_is_pyrx_s_pilot_schedule():
    # a prompt that turns 0.02 cycle a dump: every difference of two prompts reads that turn
    # and moves the Doppler by the stage's bandwidth over 0.25 times it
    dumps = scripted.tone(1001, size=1_000_000, turn=2 * pi * 0.02)
    results = _run(_loop(), dumps)
    moves = np.diff([100.0] + [r.doppler for r in results])
    assert moves[0] == 0.0  # the first prompt has no predecessor
    np.testing.assert_allclose(moves[1:500], 20 * 0.02, rtol=1e-4)  # 5 Hz to the 500th epoch
    assert moves[500] == 0.0  # 501 starts afresh: no difference against 500
    np.testing.assert_allclose(moves[501:1000], 8 * 0.02, rtol=1e-4)  # 2 Hz from 502 on
    assert not any(r.phase_valid for r in results[:1000])
    assert results[1000].phase_valid  # the Costas loop from 1001
    # pyrx's schedule on the same prompts, to the bit
    ref, doppler = PullIn(PILOT_PULL_IN), 100.0
    for d, r in zip(dumps[:1000], results):
        doppler += ref.step(d.epoch, float(d.ip), float(d.qp))[0]
        assert r.doppler == doppler, d.epoch


@pytest.mark.parametrize("polarity", [1, -1])
@pytest.mark.parametrize("spec, prn", SIGNAL)
def test_the_search_opens_at_1500_on_a_ring_of_100(spec, prn, polarity):
    length = len(spec.secondary(prn))
    # the code from epoch 0: its alignment is whole at every multiple of its length, 1400
    # among them, and is taken at 1500, the first epoch searched
    results = _run(_loop(spec, prn), _coded(spec, prn, 1600, polarity, origin=0))
    assert [r.epoch for r in results if r.events & EV_SYNC] == [1500]
    assert all((r.sync_origin, r.sync_polarity) == (0, 0) for r in results[:1499])
    # the origin is the epoch index, from 0, of the code's first chip in the window
    assert all((r.sync_origin, r.sync_polarity) == (1500 - length, polarity) for r in results[1499:])
    # from another origin: at the first epoch from 1500 on that completes the code
    results = _run(_loop(spec, prn), _coded(spec, prn, 1600, polarity))
    assert [r.epoch for r in results if r.events & EV_SYNC] == [SYNC]
    assert (results[-1].sync_origin, results[-1].sync_polarity) == (SYNC - length, polarity)


@pytest.mark.parametrize("lost", [None, 1437])
def test_the_search_s_lock_sums_run_in_the_order_of_the_dumps(lost):
    # real prompts, as pyrx's: the oldest four of the hundred are three of size one in
    # phase and one in quadrature, the 96 after them are small with twice the size in
    # quadrature. Summed in the dumps' order no small term moves the sums of 2 and 4, and
    # I^2 - Q^2 is half the power exactly; summed newest first the small terms add up
    # before the large ones and it is under half. The ring is full at 1500, or 100 dumps
    # after a lost one, with its oldest prompt then in the middle of the list.
    first = 1401 if lost is None else lost + 1
    code = L5.secondary(18)
    dumps = scripted.tone(first + 99)
    for n in range(100):
        ip, qp = ((1.0, 0.0), (1.0, 0.0), (1.0, 0.0), (0.0, 1.0))[n] if n < 4 else (2.0**-28, 2.0**-27)
        if n >= 80:
            ip *= int(code[n - 80])
        dumps[first - 1 + n] = Dump(first + n, 0, 0, ip, qp, 0, 0, 0)
    loop = _loop()
    results = [loop.update(d, int(d.epoch == first and lost is not None)) for d in dumps if d.epoch != lost]
    assert [r.epoch for r in results if r.events & EV_SYNC] == [first + 99]
    assert (results[-1].sync_origin, results[-1].sync_polarity) == (first + 79, 1)
    assert loop._ring_at == (0 if lost is None else (first + 99 - 1) % 100)


def test_the_search_asks_phase_lock_of_the_last_100_prompts():
    # the prompts of the epochs 1401 to 1486 in quadrature, but for 1461: the code matches
    # at 1520 and 1540, but of the last 100 prompts 35 and 55 are in phase, so that
    # I^2 - Q^2 over them is -0.3 and 0.1 of their power; at 1560 the 75 of the epochs
    # 1461 to 1560 make it one half exactly, which is enough, and 1461 is one of them
    dumps = _coded(L5, 18, 1600, origin=0)
    for n in range(1400, 1486):
        if n == 1460:
            continue
        d = dumps[n]
        dumps[n] = Dump(d.epoch, 0, 0, 0, d.ip, 0, 0, 0)
    results = _run(_loop(), dumps)
    assert [r.epoch for r in results if r.events & EV_SYNC] == [1560]
    # a zero in-phase prompt among the code's twenty is no evidence of its chip: no sync
    # while one is among them
    dumps = _coded(L5, 18, 1600, origin=0)
    d = dumps[1519]
    dumps[1519] = Dump(d.epoch, 0, 0, 0, 0, 0, 0, 0)
    dumps[1499] = Dump(1500, 0, 0, 0, 0, 0, 0, 0)
    results = _run(_loop(), dumps)
    assert [r.epoch for r in results if r.events & EV_SYNC] == [1540]


@pytest.mark.parametrize("polarity", [1, -1])
@pytest.mark.parametrize("spec, prn", SIGNAL)
def test_the_chip_is_removed_from_the_epoch_after_the_sync(spec, prn, polarity):
    results = _run(_loop(spec, prn), _coded(spec, prn, 1700, polarity))
    sums = [r for r in results if r.events & EV_SUM]
    assert len(sums) == 9
    # with its chips and the polarity removed a sum is the steady prompt twenty times: it
    # is taken, and its error is zero. Left on, the chips would leave under a fifth of it
    assert not any(r.events & EV_COAST or r.coasting for r in sums)
    assert all(r.phase_valid and r.phase_error == 0.0 for r in sums)
    assert results[-1].doppler == 100.0


@pytest.mark.parametrize("spec, prn", SIGNAL)
def test_the_first_sum_starts_the_epoch_after_the_sync(spec, prn):
    results = _run(_loop(spec, prn), _coded(spec, prn, 1700))
    # the sync's own epoch is still a single prompt; the sums count from the next one, so
    # they end 20, 40, ... epochs after the sync and not at multiples of 20
    assert results[SYNC - 1].phase_valid and not results[SYNC - 1].events & EV_SUM
    assert [r.epoch for r in results if r.events & EV_SUM] == list(range(SYNC + 20, 1701, 20))
    assert [r.epoch for r in results[SYNC:] if r.phase_valid] == list(range(SYNC + 20, 1701, 20))
    assert all(r.phase_valid for r in results[1000:SYNC])


@pytest.mark.parametrize("polarity", [1, -1])
def test_the_lock_value_is_from_prompts_before_the_sync_and_sums_after(polarity):
    # the prompt 0.3 rad off from the epoch after the sync on: single prompts before it
    # read cos 0 and the sums after it cos 0.6
    code = L5.secondary(18)
    dumps = scripted.tone(SYNC) + scripted.tone(3000 - SYNC, phase=0.3, first=SYNC + 1)
    dumps = scripted.with_secondary(dumps, code, ORIGIN, polarity)
    results = _run(_loop(), dumps)
    assert [r.epoch for r in results if r.events & EV_WINDOW] == [1000, 2000, 3000]

    def prompts(first, last):  # of the epochs first..last: (sum of I^2 - Q^2, of I^2 + Q^2)
        span = dumps[first - 1 : last]
        d = sum(x.ip * x.ip - x.qp * x.qp for x in span)
        return d, sum(x.ip * x.ip + x.qp * x.qp for x in span)

    def sums(first, last):  # the same of the 20 ms sums that end in the epochs first..last
        d = p = 0
        for end in range(SYNC + 20, last + 1, 20):
            if end < first:
                continue
            i = q = 0
            for x in dumps[end - 20 : end]:
                chip = int(code[(x.epoch - 1 - ORIGIN) % 20]) * polarity
                i, q = i + chip * x.ip, q + chip * x.qp
            d, p = d + i * i - q * q, p + i * i + q * q
        return d, p

    def value(*parts):
        return sum(d for d, _ in parts) / sum(p for _, p in parts)

    assert results[999].lock_valid and results[999].phase_lock == value(prompts(1, 1000)) == 1.0
    # the second window: prompts to the sync, then the 24 sums that end in it
    second = value(prompts(1001, SYNC), sums(SYNC + 1, 2000))
    assert results[1999].phase_lock == second
    assert 0.83 < second < 0.84  # 507 prompts of power 1e6 at cos 0, 24 sums of 4e8 at cos 0.6
    # the third: 50 sums and nothing else, the sum under way at a close going to the next
    third = value(sums(2001, 3000))
    assert results[2999].phase_lock == third
    assert abs(third - np.cos(0.6)) < 1e-3


@pytest.mark.parametrize("polarity", [1, -1])
@pytest.mark.parametrize("spec, prn, axis, epochs", [(L5, 18, 1j, 10), (E5A, 8, -1j, 20)])
def test_symbols_are_formed_in_the_loop(spec, prn, axis, epochs, polarity):
    # the data component beside the pilot: a symbol 0 stands at +j of the pilot for L5 and
    # at -j for E5a, 500 a dump, under the data component's secondary code and the pilot's
    # polarity; the first symbol starts the epoch after the sync
    assert spec.data_axis == axis and spec.symbol_epochs == epochs
    bits = [0, 1, 1, 0, 1, 0, 0, 1]
    dumps = scripted.with_data(
        _coded(spec, prn, 1900, polarity), spec.data_secondary(prn), SYNC, polarity, bits, epochs, axis
    )
    loop = _loop(spec, prn)
    results = _run(loop, dumps)
    ended = [r for r in results if r.events & EV_SYMBOL]
    assert [r.epoch for r in ended] == list(range(SYNC + epochs, 1901, epochs))
    size = 500.0 * epochs
    assert [r.symbol for r in ended[:8]] == [size, -size, -size, size, -size, size, size, -size]
    assert all(r.symbol == 0.0 for r in ended[8:])  # no data component after them
    assert all(r.symbol == 0.0 for r in results if not r.events & EV_SYMBOL)
    assert not hasattr(loop, "data_prompts")  # a running sum, no history


def test_two_bad_windows_end_the_track_and_the_pull_in_s_is_not_one():
    # a prompt that turns for good: its I^2 - Q^2 sums to nothing over a window, in the
    # pull-in's window as in the next two. The first is not judged, so the track ends on
    # the second and third
    loop = _loop()
    results = _run(loop, scripted.tone(3100, turn=2 * pi * 0.02))
    windows = [r for r in results if r.events & EV_WINDOW]
    assert [r.epoch for r in windows] == [1000, 2000, 3000]
    assert all(r.lock_valid and abs(r.phase_lock) < 0.01 for r in windows)
    assert [r.ended for r in windows] == [ENDED_NO, ENDED_NO, ENDED_LOCK]
    assert not loop.locked and not any(r.events & EV_SYNC for r in results)
    assert results[3099] == replace(results[2999], events=0)


def test_a_start_the_loop_cannot_take_is_refused():
    for doppler, cn0 in ((nan, 45.0), (inf, 45.0), (100.0, nan), (100.0, -inf)):
        with pytest.raises(ValueError, match="finite"):
            Tracker(FS, 6e6, doppler, cn0)
        with pytest.raises(ValueError, match="finite"):
            PilotTracker(L5, 18, FS, 0.0, doppler, cn0)
    # a sample rate without end, under which every carrier would be inside the half
    with pytest.raises(ValueError, match="finite sample rate"):
        Tracker(inf, 6e6, 100.0)
    with pytest.raises(ValueError, match="finite sample rate"):
        PilotTracker(L5, 18, inf, 0.0, 100.0)
    # a carrier at or past half the sample rate, either way
    for f_if, doppler in ((12e6, 0.0), (11.9e6, 0.2e6), (-11.9e6, -0.1e6)):
        with pytest.raises(ValueError, match="half the sample rate"):
            Tracker(FS, f_if, doppler)
        with pytest.raises(ValueError, match="half the sample rate"):
            PilotTracker(L5, 18, FS, f_if, doppler)
    for loop in (lambda: Tracker(FS, 11.9e6, 0.2e6), lambda: PilotTracker(L5, 18, FS, 11.9e6, 0.2e6)):
        with pytest.raises(ValueError, match=r"a carrier at 12100000\.0 Hz"):  # the sum
            loop()
    assert Tracker(FS, 11.9e6, 0.0).steps()[0] == round(11.9e6 / FS * 2**32)
    assert PilotTracker(L5, 18, FS, -11.9e6, 0.0).steps()[0] == round(-11.9e6 / FS * 2**32) % 2**32
    # a pilot loop runs on dumps of one code period: E1's period is four
    with pytest.raises(ValueError, match="code period"):
        PilotTracker(SIGNALS["E1"], 1, FS, 0.0, 100.0)


class _Results:
    """A tracker that keeps every result it gives."""

    def __init__(self, tracker):
        self.t, self.results = tracker, []

    def __getattr__(self, name):
        return getattr(self.t, name)

    def update(self, dump):
        self.results.append(self.t.update(dump))
        return self.results[-1]


def from_the_acquisition(captures, name: str, seconds: float) -> list:
    """The results of a pilot's loop on the first `seconds` of its set's recording, through
    the model channel, started from the set's acquisition as the L1 loops are: the channel
    in mid-period at the first sample, the partial first dump skipped."""
    set_name, signal, _ = freeze_set.parse(name)
    rec = freeze_set.source(set_name, BAND[signal])
    acq = baseline.read(capture_file(captures, f"{FROZEN}/acq/{set_name}.acq"))
    samples = SampleFile(capture_file(captures, rec.name), FS, rec.iq)
    codes = to_iq_sign(samples.read(freeze_set.first_sample(set_name), round(seconds * FS)))
    ch, tracker = record_streams.started(name, acq)
    tracker = _Results(tracker)
    track_model(ch, tracker, codes)
    return tracker.results


@pytest.mark.needs_captures(FROZEN, freeze_set.source("parked", "L5").name)
@pytest.mark.parametrize("name", ["parked-L5-18", "parked-E5A-08"])
def test_the_sync_is_on_pyrx_s_epoch(name, captures):
    ref = baseline.to_track(baseline.read(capture_file(captures, f"{FROZEN}/tracks/{name}.track")))
    results = from_the_acquisition(captures, name, 3.0)
    assert results[0].epoch == 0 and results[1].epoch == 1  # the partial dump, then pyrx's epochs
    synced = [r for r in results if r.events & EV_SYNC]
    assert len(synced) == 1
    print(f"{name}: sync at epoch {synced[0].epoch}, pyrx's at {ref.sec_sync + 1}")
    # the same epoch and the same alignment; the polarity is the half cycle each Costas
    # loop settled on, the loop's own
    assert synced[0].epoch == ref.sec_sync + 1 and synced[0].sync_origin == ref.sec_origin
    assert not results[-1].ended and results[-1].epoch > 2900


_LISTED = (Path(__file__).parent / "streams_of_record.sha256").read_text().split()[1::2]
PILOTS = [Path(name).stem for name in _LISTED if "-L1CA-" not in name]


@pytest.mark.needs_captures(FROZEN)
@pytest.mark.parametrize("name", PILOTS)
def test_on_pyrx_s_own_sums_the_loop_is_pyrx_s(name, captures):
    # the loop from the acquisition's values, fed the sums pyrx itself formed, epoch for
    # epoch from the first: pyrx's arithmetic in pyrx's order on pyrx's numbers
    assert len(PILOTS) == 23
    set_name, signal, prn = freeze_set.parse(name)
    spec = SIGNALS[signal]
    ref = baseline.to_track(baseline.read(capture_file(captures, f"{FROZEN}/tracks/{name}.track")))
    acq = baseline.read(capture_file(captures, f"{FROZEN}/acq/{set_name}.acq"))
    _, doppler, cn0 = freeze_set.seed(acq, signal, prn)
    loop = PilotTracker(spec, prn, FS, 0.0, doppler, cn0)
    results = []
    sums = zip(ref.corr[:, :3].tolist(), ref.data_prompt.tolist(), strict=True)
    for k, ((prompt, early, late), data) in enumerate(sums):
        dump = Dump(k + 1, early.real, early.imag, prompt.real, prompt.imag, late.real, late.imag,
                    0, data.real, data.imag)  # fmt: skip
        results.append(loop.update(dump))
    n, sync = len(results), ref.sec_sync
    # the Doppler of every epoch, to the bit
    assert [r.doppler for r in results] == ref.doppler.tolist()
    # the secondary code: found at pyrx's epoch with pyrx's origin and polarity, and kept
    found = [(k, r.sync_origin, r.sync_polarity) for k, r in enumerate(results) if r.events & EV_SYNC]
    assert found == [(sync, ref.sec_origin, ref.sec_polarity)]
    assert not any(r.events & EV_SYNC_DROPPED for r in results)
    # the hold of every epoch before the sync; a sum every 20 epochs after it, each with
    # pyrx's decision to take it or to coast
    held = ref.held.tolist()
    assert [r.fading for r in results[:sync]] == held[:sync]
    completed = [k for k, r in enumerate(results) if r.events & EV_SUM]
    assert completed == list(range(sync + 20, n, 20))
    assert [bool(results[k].events & EV_COAST) for k in completed] == [held[k] for k in completed]
    # the lock value of every 1 s window: pyrx squares a sum's magnitude where the loop adds
    # the squares of its parts, and the two differ in the last places
    windows = [k for k, r in enumerate(results) if r.events & EV_WINDOW]
    assert windows == list(range(999, n, 1000))
    for k in windows:
        theirs = float(ref.phase_lock[k])
        assert results[k].lock_valid and abs(results[k].phase_lock - theirs) <= 1e-12, k
    # the data symbols, every one on pyrx's grid; pyrx keeps them in single precision
    ended = [(r.epoch, r.symbol) for r in results if r.events & EV_SYMBOL]
    grid = [ref.symbol_epoch + (j + 1) * spec.symbol_epochs for j in range(len(ended))]
    assert [epoch for epoch, _ in ended] == grid and len(ended) == len(ref.symbols)
    np.testing.assert_allclose([s for _, s in ended], ref.symbols, rtol=1e-5, atol=0.01)
    # and the end: where pyrx lost the track, for its reason, and nowhere else
    assert not any(r.ended for r in results[:-1])
    assert results[-1].ended == (ENDED_NO if ref.locked else ENDED_LOCK)
    if not ref.locked:
        assert n % 1000 == 0 and not isnan(ref.lost_at)
