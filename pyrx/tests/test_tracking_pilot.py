"""The pilot stages of the tracker on synthetic L5 and E5a signals: secondary-code sync,
the coherent four-quadrant loop, the data component's symbols."""

import cmath
from math import atan2, cos, pi, sin, sqrt

import numpy as np
import pytest
from loop_reference import ComplexLoop, bits, state
from support import assert_tracks_equal

from pyrx import tracking
from pyrx.acquisition import acquire_signal
from pyrx.channels import _pilot_holds
from pyrx.codes import CA_PERIOD
from pyrx.observables import NEAR_WRAP
from pyrx.samples import ArraySamples, SampleFile
from pyrx.signalspec import E1, E5A, L5
from pyrx.synth import synth_pilot
from pyrx.tracking import (
    B_PLL,
    COAST_COHERENCE,
    PILOT_FLL_STAGES,
    PLI_LOCKED,
    SEC_SYNC_RATIO,
    T_DLL,
    T_FLL_PULLIN,
    T_PILOT_COH,
    T_SEC_SYNC,
    CarrierLoop,
    track,
    track_channels,
)

FS = 12e6
N_COH = round(T_PILOT_COH / CA_PERIOD)
N_DLL = round(T_DLL / CA_PERIOD)
K0 = round(T_FLL_PULLIN / CA_PERIOD)  # the first Costas epoch
W = B_PLL / 0.7845  # the third-order loop's natural frequency
SPECS = {"L5": (L5, 6), "E5A": (E5A, 2), "E1": (E1, 11)}


def _signal(spec, prn, seconds, cn0, doppler=0.0, code_offset=700, **kwargs):
    return synth_pilot(spec, prn, FS, 0.0, doppler, code_offset, int(FS * seconds), cn0, **kwargs)


def _track(x, spec, prn, seed=None, **kwargs):
    """Track from an acquisition on the first 20 ms, or from the given (offset, Doppler, C/N0)."""
    if seed is None:
        acq = acquire_signal(x[: int(FS * 0.02)], FS, 0.0, spec, prn)
        assert acq.detected
        seed = (acq.code_offset, acq.doppler, acq.cn0)
    return track(ArraySamples(x, FS), 0.0, spec, prn, *seed, **kwargs)


def _chips(r, spec, prn):
    """The pilot's secondary chip of every epoch with the sync's polarity, as the tracker wipes it."""
    sec = spec.secondary(prn)
    return sec[(np.arange(len(r.t)) - r.sec_origin) % len(sec)] * r.sec_polarity


def _sum(phase, coherence, power=400.0):
    """A coherent sum of N_COH prompts with the given phase (cycles) and coherence, and the
    prompts' summed power."""
    size = sqrt(coherence * N_COH * power)
    return size * complex(cos(2.0 * pi * phase), sin(2.0 * pi * phase)), power


def _with_fade(spec, prn, seconds, cn0, fade_from, fade_len, depth_db=None, fs=FS, **kwargs):
    """A pilot signal whose amplitude is down by `depth_db` (gone when None) from `fade_from`
    for `fade_len` seconds; the code starts at sample 700 with secondary chip 5 unless
    `sec_index` says otherwise."""
    args = (spec, prn, fs, 0.0, kwargs.pop("doppler", 0.0), 700, int(fs * seconds))
    kwargs.setdefault("sec_index", 5)
    x = synth_pilot(*args, cn0, **kwargs)
    clean = synth_pilot(*args, 300.0, **kwargs)
    a, b = int(fade_from * fs), int((fade_from + fade_len) * fs)
    drop = 1.0 if depth_db is None else 1.0 - 10.0 ** (-depth_db / 20.0)
    x[a:b] -= np.complex64(drop) * clean[a:b]
    return x


def _phase_step(r, doppler, rate, t_from, t_to):
    """The change of the carrier-phase error across (t_from, t_to), in cycles: its median over
    the second that starts 1 s after `t_to` minus that over the second before `t_from`. The
    truth is the Doppler the signal was generated with, `doppler + rate * t`."""
    te = np.append(r.t[1:], r.t[-1] + CA_PERIOD)
    err = r.carrier_phase - (doppler * (te - r.t[0]) + 0.5 * rate * (te**2 - r.t[0] ** 2))
    before = np.median(err[(r.t > t_from - 1.0) & (r.t < t_from - 0.1)])
    after = np.median(err[(r.t > t_to + 1.0) & (r.t < t_to + 2.0)])
    return after - before


def test_pilot_stage_constants():
    assert PILOT_FLL_STAGES == ((0.5, 5.0, 1), (0.5, 2.0, 1))
    assert (T_SEC_SYNC, SEC_SYNC_RATIO, T_PILOT_COH) == (1.5, 0.8, 0.020)


def test_the_pilot_pull_in_changes_stage_after_epoch_500(monkeypatch):
    # prompts that turn an eighth of a cycle per epoch, 125 Hz, from epoch 499 to 503
    # (counted from one). Epoch 500 is the last of the 5 Hz stage and moves the Doppler
    # by 4 x 5 Hz x 1 ms x 125 Hz; the 2 Hz stage starts its differences afresh, so epoch
    # 501 moves nothing and 502 and 503 move it by 4 x 2 Hz x 1 ms x 125 Hz. Pocket SDR's
    # C tracker is narrow from epoch 500 on and keeps the previous prompt: 1 Hz at each of
    # 500 to 503
    from pyrx import tracking

    fs = 6e6
    script = {499: 1, 500: 1 + 1j, 501: 1j, 502: -1 + 1j, 503: -1}
    correlate, calls = tracking.correlate, [0]

    def scripted(*args):
        c = correlate(*args)
        calls[0] += 1
        c[:] = 0
        c[0] = script.get(calls[0], -1 if calls[0] > 503 else 1)
        c[1:3] = 0.5
        return c

    monkeypatch.setattr(tracking, "correlate", scripted)
    x = np.zeros(int(fs * 0.6), dtype=np.complex64)
    r = track(ArraySamples(x, fs), 0.0, L5, 6, 0.0, 0.0, 45.0)
    steps = np.diff(r.doppler)[497:504]  # of epochs 499 to 505
    assert steps.tolist() == pytest.approx([0.0, 2.5, 0.0, 1.0, 1.0, 0.0, 0.0], abs=1e-12)


@pytest.mark.parametrize("name", SPECS)
@pytest.mark.parametrize("cn0", [40.0, 45.0])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_pilot_syncs_and_wipes(name, cn0, seed):
    spec, prn = SPECS[name]
    n_sec = len(spec.secondary(prn))
    sec_index = 7 + 11 * seed
    doppler = (-2000.0, 350.0, 2000.0)[seed]
    x = _signal(spec, prn, 3.2, cn0, doppler, seed=seed, sec_index=sec_index)
    r = _track(x, spec, prn)
    assert r.signal == spec.name and r.locked
    assert r.sec_sync is not None and r.t[r.sec_sync] - r.t[0] <= 2.0
    # epoch 0 begins the code period at the generated offset, which carries chip sec_index
    assert (r.sec_origin + sec_index * spec.epochs) % n_sec == 0
    assert r.sec_origin % spec.epochs == 0  # the secondary chips change with the code period
    assert r.sec_polarity in (1, -1)
    wiped = r.corr[r.sec_sync + 1 :, 0] * _chips(r, spec, prn)[r.sec_sync + 1 :]
    assert np.mean(wiped.real > 0) >= 0.99
    assert abs(r.doppler[-1] - doppler) < 2.0
    assert r.data_prompt.shape == r.t.shape and r.data_prompt.dtype == np.complex64


def test_pilot_loop_update_is_the_third_order_update_on_coherent_sums():
    # rebuilt from the recorded errors in the loop's own order of operations: the Costas
    # update per epoch up to the sync, then the same update with dt = 20 ms on the phase of
    # every 20 wiped prompts, the previous error and the integrated term carried over; a
    # Doppler near zero keeps an ulp of the update from being absorbed into the Doppler
    x = _signal(L5, 6, 3.0, 45.0, sec_index=3)
    r = _track(x, L5, 6, seed=(700 / FS, 3.0, 45.0))
    assert r.sec_sync is not None and r.sec_sync > K0
    chips = _chips(r, L5, 6)
    w = B_PLL / 0.7845
    fd, acc, prev = r.doppler[K0 - 1], 0.0, 0.0
    total, count, updates = 0j, 0, 0
    for k in range(K0, len(r.t)):
        e = r.carrier_error[k]
        if k <= r.sec_sync:
            dt = CA_PERIOD
            assert np.isfinite(e), k
        else:
            total += complex(r.corr[k, 0]) * chips[k]
            count += 1
            if count < N_COH:
                assert np.isnan(e), k
                assert r.doppler[k] == fd, k
                continue
            dt = N_COH * CA_PERIOD
            assert e == atan2(total.imag, total.real) / (2.0 * pi), k
            total, count, updates = 0j, 0, updates + 1
        acc += w * w * w * e * dt
        fd += 2.4 * w * (e - prev) + 1.1 * w * w * e * dt + acc * dt
        prev = e
        assert r.doppler[k] == fd, k
    assert updates > 50


@pytest.mark.parametrize("seed", range(20))
def test_no_false_lock_after_the_sync(seed):
    # the four-quadrant loop on 20 ms sums would stand 25 Hz off with alternating errors of
    # a quarter cycle (cos 2 phi = -1); the handover from the Costas loop must never put it there
    rng = np.random.default_rng(100 + seed)
    spec, prn = (L5, 6) if seed % 2 else (E5A, 2)
    doppler = float(rng.uniform(-3000.0, 3000.0))
    code_offset = int(rng.integers(0, 12000))
    x = _signal(spec, prn, 5.0, 43.0, doppler, code_offset, seed=seed, sec_index=int(rng.integers(100)))
    r = _track(x, spec, prn, seed=(code_offset / FS, doppler + float(rng.uniform(-30.0, 30.0)), 43.0))
    assert r.locked and r.sec_sync is not None
    after = r.t >= r.t[r.sec_sync] + 1.0
    assert np.max(np.abs(r.doppler[after] - doppler)) < 2.0
    ends = np.arange(999, len(r.t), 1000)
    windows = r.phase_lock[ends[ends - 999 > r.sec_sync]]  # the complete windows after the sync
    assert len(windows) >= 2 and windows.min() > 0.8


def test_pilot_tracks_a_doppler_ramp():
    # the car profile of the L1 ramp test at the L5 carrier: 8 Hz/s at L1 is 6 Hz/s here
    rate = 8.0 * L5.carrier / 1575.42e6
    x = _signal(L5, 6, 6.2, 40.0, 1000.0, seed=1, doppler_rate=rate)
    r = _track(x, L5, 6, seed=(700 / FS, 1005.0, 40.0))
    assert r.locked and r.sec_sync is not None
    m = r.t >= 4.0
    errors = r.carrier_error[m]
    assert np.sqrt(np.nanmean(errors**2)) < 0.02
    assert abs(np.nanmean(errors)) < 0.005
    assert abs(np.mean(r.doppler[m] - (1000.0 + rate * r.t[m]))) < 0.5


@pytest.mark.parametrize("name", SPECS)
def test_symbols_are_the_generated_ones(name):
    spec, prn = SPECS[name]
    sec_index = 13
    symbols = np.random.default_rng(5).integers(0, 2, size=1000)  # E1 has 250 a second
    x = _signal(spec, prn, 3.2, 45.0, 800.0, seed=2, sec_index=sec_index, symbols=symbols)
    r = _track(x, spec, prn)
    assert r.sec_sync is not None and r.symbol_epoch > r.sec_sync
    assert (r.symbol_epoch - r.sec_origin) % spec.symbol_epochs == 0
    assert len(r.symbols) == (len(r.t) - r.symbol_epoch) // spec.symbol_epochs >= 50
    first = (sec_index * spec.epochs + r.symbol_epoch) // spec.symbol_epochs
    assert np.array_equal(r.symbols < 0, symbols[first : first + len(r.symbols)] == 1)
    # the data component lies on the axis the specification gives it, not in phase with the pilot
    dsec = spec.data_secondary(prn)
    k = np.arange(r.symbol_epoch, len(r.t))
    data = r.data_prompt[k] * dsec[(k - r.sec_origin) % len(dsec)] * r.sec_polarity
    along = (data * np.conj(spec.data_axis)).real
    assert np.sum(along**2) >= 0.9 * np.sum(np.abs(data) ** 2)
    # as strong as the pilot
    ratio = np.mean(np.abs(r.data_prompt[k]) ** 2) / np.mean(np.abs(r.corr[k, 0]) ** 2)
    assert abs(10 * np.log10(ratio)) < 0.5


def test_weak_pilot_never_syncs():
    # 28 dB-Hz: the Costas loop does not phase-lock, so no alignment of the secondary code is
    # accepted, and the track ends by the loss rule
    x = _signal(L5, 6, 4.2, 28.0, 500.0, seed=3)
    r = _track(x, L5, 6, seed=(700 / FS, 500.0, 28.0))
    assert r.sec_sync is None and r.symbols is None and r.symbol_epoch is None
    assert r.sec_polarity == 0
    assert not r.locked and r.lost_at <= 3.1
    assert np.all(np.isfinite(r.carrier_error[K0:]))  # the Costas loop ran to the end


def test_pilot_track_shorter_than_the_secondary_code():
    x = _signal(E5A, 2, 0.06, 45.0)
    r = _track(x, E5A, 2, seed=(700 / FS, 0.0, 45.0))
    assert 50 <= len(r.t) < 100 and r.sec_sync is None and r.symbols is None and r.locked


def test_noise_does_not_sync():
    # without the phase-lock condition the 20-chip code matches noise within a second
    x = _signal(L5, 6, 4.2, 45.0, seed=4)
    r = _track(x, L5, 11, seed=(700 / FS, 0.0, 33.0))  # another PRN's signal: noise to PRN 11
    assert r.sec_sync is None


def test_a_window_without_signal_is_not_a_sync():
    # exact zeros over the prompts the first search reads: no correlation against no size
    # passes a ratio test, and so does one prompt among zeros an epoch later; either would
    # fix an origin and a polarity on nothing, so the search waits for a whole window
    x = _signal(L5, 6, 2.5, 45.0, seed=1, sec_index=7)
    seed = (700 / FS, 0.0, 45.0)
    clean = _track(x, L5, 6, seed=seed)
    n = round(FS * CA_PERIOD)
    first = round(T_SEC_SYNC / CA_PERIOD)  # the epoch count at the first search
    x[700 + (first - 20) * n : 700 + first * n] = 0
    r = _track(x, L5, 6, seed=seed)
    assert r.sec_sync is not None and r.sec_sync >= first + 19
    assert (r.sec_origin - clean.sec_origin) % 20 == 0 and r.sec_polarity == clean.sec_polarity
    assert r.locked


def test_a_window_without_in_phase_prompts_is_not_a_sync(monkeypatch):
    # the ratio reads the in-phase part of the prompts alone: twenty prompts with a
    # quadrature part and an in-phase part of exactly zero are no correlation against no
    # size as well, and must not fix an origin and a polarity
    from pyrx import tracking

    x = _signal(L5, 6, 2.5, 45.0, seed=1, sec_index=7)
    seed = (700 / FS, 0.0, 45.0)
    clean = _track(x, L5, 6, seed=seed)
    first = round(T_SEC_SYNC / CA_PERIOD)
    correlate, calls = tracking.correlate, [0]

    def quadrature_only(*args):
        c = correlate(*args)
        calls[0] += 1
        if first - 20 < calls[0] <= first:
            c[0] = 1e-3j * abs(c[0])
        return c

    monkeypatch.setattr(tracking, "correlate", quadrature_only)
    r = _track(x, L5, 6, seed=seed)
    assert r.sec_sync is not None and r.sec_sync >= first + 19
    assert (r.sec_origin - clean.sec_origin) % 20 == 0 and r.sec_polarity == clean.sec_polarity
    assert r.locked


def test_incoherent_sum_coasts():
    # a sum whose prompts do not add up carries no signal: the loop takes nothing from it,
    # gives back the proportional term of the last error and runs on at its Doppler rate
    loop = CarrierLoop(err_phase_prev=0.1, phase_acc=2.0)
    increment, err = loop.update_coherent(*_sum(0.3, 0.19), T_PILOT_COH)
    assert increment == pytest.approx(-2.4 * W * 0.1 + 2.0 * T_PILOT_COH, rel=1e-12)
    assert np.isnan(err) and loop.coasting
    assert (loop.err_phase_prev, loop.phase_acc) == (0.0, 2.0)


def test_coherence_at_the_threshold_is_good():
    assert COAST_COHERENCE == 0.20
    loop = CarrierLoop()
    _, err = loop.update_coherent(*_sum(0.0, COAST_COHERENCE), T_PILOT_COH)
    assert err == 0.0 and not loop.coasting


def test_first_good_sum_after_a_coast_adds_its_phase_term_to_the_carried_rate():
    # the integrated terms take a sum's error only when the sum before it was good too, so
    # a lone noise sum over the threshold leaves nothing behind: the frequency moves by the
    # sum's phase term and the rate the loop carried through the coast, and no more
    dt = T_PILOT_COH
    loop = CarrierLoop(err_phase_prev=0.1, phase_acc=2.0)
    loop.update_coherent(*_sum(0.3, 0.05), dt)
    increment, err = loop.update_coherent(*_sum(0.05, 0.9), dt)
    assert err == pytest.approx(0.05, rel=1e-12) and not loop.coasting
    assert increment == pytest.approx(2.4 * W * 0.05 + 2.0 * dt, rel=1e-12)
    assert loop.phase_acc == 2.0 and loop.err_phase_prev == err
    increment, err = loop.update_coherent(*_sum(0.03, 0.9), dt)
    acc = 2.0 + W**3 * 0.03 * dt
    assert loop.phase_acc == pytest.approx(acc, rel=1e-12)
    full = 2.4 * W * (0.03 - 0.05) + 1.1 * W * W * 0.03 * dt + acc * dt
    assert increment == pytest.approx(full, rel=1e-12)


def test_zero_power_sum_coasts():
    loop = CarrierLoop(err_phase_prev=0.1, phase_acc=2.0)
    increment, err = loop.update_coherent(0j, 0.0, T_PILOT_COH)
    assert increment == pytest.approx(-2.4 * W * 0.1 + 2.0 * T_PILOT_COH, rel=1e-12)
    assert np.isnan(err) and loop.coasting


def test_coherent_update_holds_the_integrator_in_a_fade():
    # the integrator hold runs on after the sync: a sum taken while the prompt power is below
    # half its recent mean moves the Doppler and leaves the rate estimate alone
    dt = T_PILOT_COH
    loop = CarrierLoop(err_phase_prev=0.01, phase_acc=2.0, fading=True)
    increment, err = loop.update_coherent(*_sum(0.02, 0.9), dt)
    assert err == pytest.approx(0.02, rel=1e-12) and not loop.coasting
    assert loop.phase_acc == 2.0
    full = 2.4 * W * (0.02 - 0.01) + 1.1 * W * W * 0.02 * dt + 2.0 * dt
    assert increment == pytest.approx(full, rel=1e-12)


def test_bad_first_sum_after_the_sync_takes_the_proportional_term_back():
    loop = CarrierLoop()
    for _ in range(5):
        loop.update(complex(1.0, 0.3), False)
    prev, acc = loop.err_phase_prev, loop.phase_acc
    assert prev > 0.04 and acc > 0.0
    increment, _ = loop.update_coherent(*_sum(0.0, 0.1), T_PILOT_COH)
    assert increment == pytest.approx(-2.4 * W * prev + acc * T_PILOT_COH, rel=1e-12)
    assert loop.coasting and loop.phase_acc == acc


@pytest.mark.parametrize(
    ("depth_db", "sec_index", "on_close", "expected"),
    [
        (None, 5, False, {"full", "coasted", "phase term"}),
        (10.0, 5, False, {"full", "integrator held"}),
        (4.0, 0, True, {"full", "integrator held"}),
    ],
)
def test_coherent_loop_is_rebuilt_from_the_prompts(depth_db, sec_index, on_close, expected):
    # the Doppler of every epoch from the recorded prompts, by the loop's rules restated: a
    # sum is good when its coherence reaches COAST_COHERENCE; a sum that is not is coasted
    # (the last error's proportional term taken back, the integrated term still steering);
    # the first good sum after a coasted one moves the Doppler by its proportional term
    # and the carried rate, not by the terms that integrate its error; a good sum completed while the fade window holds the integrator does not move
    # the integrated term. The signal is gone for 0.4 s, or 10 dB down for as long, or 4 dB
    # down with the sync falling so that every sum ends on the epoch that closes a fade
    # window: there the window is closed first and the sum reads the new flag. All three
    # settle on the inverted pilot, so the rules are seen to work on the wiped prompts
    x = _with_fade(L5, 6, 4.5, 45.0, 3.0, 0.4, depth_db, seed=7, sec_index=sec_index)
    r = _track(x, L5, 6, seed=(700 / FS, 3.0, 45.0))
    assert r.locked and r.sec_sync is not None and r.sec_polarity == -1
    assert ((r.sec_sync + 1) % N_DLL == 0) == on_close
    chips = _chips(r, L5, 6)
    loop, fd = CarrierLoop(), r.doppler[K0 - 1]
    dt = T_PILOT_COH
    total, power, count, coasted, kinds = 0j, 0.0, 0, False, set()
    for k in range(K0, len(r.t)):
        prompt = complex(r.corr[k, 0])
        if k <= r.sec_sync:
            fd += loop.update(prompt, (k + 1) % N_DLL == 0)[0]
            prev, acc = loop.err_phase_prev, loop.phase_acc
        else:
            loop.fade_window(prompt, (k + 1) % N_DLL == 0)
            total += prompt * chips[k]
            power += abs(prompt) ** 2
            count += 1
            if count < N_COH:
                assert not r.held[k], k
            else:
                if power > 0.0 and abs(total) ** 2 >= COAST_COHERENCE * N_COH * power:
                    e = atan2(total.imag, total.real) / (2.0 * pi)
                    if coasted:
                        fd += 2.4 * W * (e - prev) + acc * dt
                        kinds.add("phase term")
                    else:
                        if not loop.fading:
                            acc += W * W * W * e * dt
                        fd += 2.4 * W * (e - prev) + 1.1 * W * W * e * dt + acc * dt
                        kinds.add("integrator held" if loop.fading else "full")
                    prev, coasted = e, False
                else:
                    fd += -2.4 * W * prev + acc * dt
                    prev, coasted = 0.0, True
                    kinds.add("coasted")
                assert r.held[k] == coasted, k
                total, power, count = 0j, 0.0, 0
        assert r.doppler[k] == fd, k
    assert kinds >= expected and (depth_db is None or "coasted" not in kinds)
    assert r.held.dtype == bool and not r.held[: r.sec_sync + 1].any()
    if depth_db is None:
        # the window's indicator stays above the lock threshold through the outage (the
        # track is still locked), and the coasted sums are what marks the stretch
        marked = r.t[r.held]
        assert len(marked) >= 15 and 3.0 <= marked.min() < 3.05 and marked.max() < 3.45


@pytest.mark.parametrize("name", SPECS)
def test_pilot_returns_on_the_same_cycle_after_an_outage(name):
    # the signal gone for 0.8 s under a 3 Hz/s ramp. A loop that keeps updating on the noise
    # comes back whole cycles away (three on this seed, on both signals); one that coasts at
    # constant Doppler is a cycle off by the ramp alone
    spec, prn = SPECS[name]
    x = _with_fade(spec, prn, 6.0, 45.0, 3.0, 0.8, doppler=100.0, doppler_rate=3.0, seed=2)
    r = _track(x, spec, prn, seed=(700 / FS, 100.0, 45.0))
    assert r.locked and r.sec_sync is not None
    assert abs(_phase_step(r, 100.0, 3.0, 3.0, 3.8)) < 0.1


def test_a_lone_noise_sum_in_an_outage_leaves_the_estimates_alone():
    # 1.5 s without signal at 38 dB-Hz, from 5 s so that the rate estimate has settled: one
    # noise sum in seventy reads coherent enough to pass the gate, and on this seed one
    # does. Were its error to reach the integrated terms, the loop would return a cycle
    # away
    fs = 6e6
    x = _with_fade(L5, 6, 8.7, 38.0, 5.0, 1.5, fs=fs, doppler=100.0, doppler_rate=0.6, seed=6)
    r = track(ArraySamples(x, fs), 0.0, L5, 6, 700 / fs, 100.0, 38.0)
    assert r.sec_sync is not None
    sums = np.arange(r.sec_sync + N_COH, len(r.t), N_COH)  # the epochs completing a sum
    inside = sums[(r.t[sums] > 5.05) & (r.t[sums] < 6.45)]
    assert np.sum(~r.held[inside]) == 1
    assert abs(_phase_step(r, 100.0, 0.6, 5.0, 6.5)) < 0.1


def test_a_fade_the_loop_can_follow_is_not_coasted():
    # 10 dB down for 1.5 s under the ramp: 35 dB-Hz is a signal the 20 ms loop tracks, and
    # its sums stay far above the gate
    x = _with_fade(L5, 6, 6.7, 45.0, 3.0, 1.5, 10.0, doppler=100.0, doppler_rate=3.0, seed=1)
    r = _track(x, L5, 6, seed=(700 / FS, 100.0, 45.0))
    assert r.locked and not r.held.any()
    assert abs(_phase_step(r, 100.0, 3.0, 3.0, 4.5)) < 0.05


def test_a_long_outage_still_ends_the_track():
    # coasting does not keep a channel alive: two windows without signal end it as before
    x = _with_fade(L5, 6, 6.2, 45.0, 3.0, 3.2, doppler=100.0, seed=1)
    r = _track(x, L5, 6, seed=(700 / FS, 100.0, 45.0))
    assert not r.locked and 4.0 < r.lost_at < 6.0


def test_a_steady_pilot_has_no_coasted_sum():
    steady = _track(_signal(L5, 6, 4.5, 45.0, seed=7, sec_index=5), L5, 6, seed=(700 / FS, 3.0, 45.0))
    assert steady.held is not None and not steady.held.any()


def test_track_channels_takes_the_signal(tmp_path):
    seconds = 2.2
    x = _signal(L5, 6, seconds, 48.0, 1234.0, 700, seed=1) + _signal(L5, 11, seconds, 48.0, -500.0, 2500, seed=2)
    raw = np.empty(2 * len(x), dtype=np.int8)
    raw[0::2] = (x.real / 2).clip(-127, 127)
    raw[1::2] = (-x.imag / 2).clip(-127, 127)
    path = tmp_path / "two.bin"
    raw.tofile(path)
    seeds = [(6, 700 / FS, 1234.0, 45.0), (11, 2500 / FS, -500.0, 45.0)]
    results = track_channels(path, FS, True, 0.0, seeds, workers=2, signal="L5")
    assert [r.prn for r in results] == [6, 11]
    for r, (prn, coff, dop, cn0) in zip(results, seeds):
        assert_tracks_equal(r, track(SampleFile(path, FS, True), 0.0, L5, prn, coff, dop, cn0))
        assert r.signal == "L5" and r.sec_sync is not None and abs(r.doppler[-1] - dop) < 2.0
        assert np.nanmin(r.phase_lock[r.sec_sync :]) > PLI_LOCKED


def _loop_through_a_fade(cn0, seed, fade=None, seconds=6.0):
    """The pilot's carrier loop on synthetic prompts after its secondary sync: the direct
    path (amplitude 1, phase 0) and noise for `cn0`, 1 ms prompts, coherent sums of
    T_PILOT_COH, the NCO integrating the Doppler the loop sets. With `fade` = (depth, length,
    reflection, rate) the direct path is down to `depth` for `length` s from 2 s on (50 ms
    raised-cosine edges) beside a reflection of that amplitude whose phase turns at `rate`
    Hz: while it is the stronger path the received phase follows it. Returns the whole
    cycles the NCO ends from the direct path, the number of sums the loop coasted on and
    the phases of the sums it took."""
    rng = np.random.default_rng(seed)
    n = round(seconds / CA_PERIOD)
    t = (np.arange(n) + 0.5) * CA_PERIOD
    signal = np.ones(n, dtype=complex)
    if fade is not None:
        depth, length, reflection, rate = fade
        ramp = np.clip((t - 2.0) / 0.05, 0, 1) * np.clip((2.1 + length - t) / 0.05, 0, 1)
        signal = 1.0 - (1.0 - depth) * 0.5 * (1.0 - np.cos(pi * ramp))
        signal = signal + reflection * np.exp(2j * pi * (rate * (t - 2.0) + rng.uniform()))
    sigma = sqrt(1.0 / (2.0 * 10.0 ** (cn0 / 10.0) * CA_PERIOD))
    noise = sigma * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    loop, fd, nco = CarrierLoop(), 0.0, 0.0
    total, power, coasted, phases = 0j, 0.0, 0, []
    for k in range(n):
        prompt = complex(signal[k] * np.exp(-2j * pi * (nco + 0.5 * fd * CA_PERIOD)) + noise[k])
        loop.fade_window(prompt, (k + 1) % N_DLL == 0)
        total += prompt
        power += abs(prompt) ** 2
        nco += fd * CA_PERIOD
        if (k + 1) % N_COH == 0:
            increment, phase = loop.update_coherent(total, power, T_PILOT_COH)
            fd += increment
            if np.isfinite(phase):
                phases.append(phase)
            else:
                coasted += 1
            total, power = 0j, 0.0
    return round(nco), coasted, np.array(phases)


@pytest.mark.parametrize("cn0", [26.0, 30.0, 40.0])
def test_a_steady_pilot_has_no_sum_near_the_wrap(cn0):
    # the flag for a sum near the discriminator's wrap must not fire on a signal that does
    # nothing, down to where the loss rule ends the track: at 26 dB-Hz the loop coasts on
    # one sum in seven, and the largest phase of a sum it takes in a minute is 0.17 cycle
    # (0.11 at 30 dB-Hz, 0.03 at 40)
    slip, coasted, phases = _loop_through_a_fade(cn0, seed=3, seconds=60.0)
    assert slip == 0 and len(phases) + coasted == 3000
    assert np.abs(phases).max() < NEAR_WRAP - 0.1, np.abs(phases).max()


def _fades(cn0, fade, trials=40):
    """Per trial with a slip: (the loop coasted, a taken sum was near the wrap)."""
    runs = [_loop_through_a_fade(cn0, seed, fade) for seed in range(trials)]
    return [(c > 0, bool((np.abs(p) >= NEAR_WRAP).any())) for slip, c, p in runs if slip != 0]


def test_a_sum_near_the_wrap_marks_most_slips_the_loop_does_not_coast_through():
    # a strong signal whose direct path is down to a tenth for 0.3 s beside a reflection of
    # 0.3 turning at 5 Hz: the received phase follows the reflection and comes back whole
    # cycles from the direct path, and the sums stay coherent, so the loop takes them and
    # nothing is flagged for coasting. Most of those slips pass a sum near the wrap: all 40
    # trials slip, the loop coasts in one, and 37 of the other 39 have such a sum.
    slips = _fades(45.0, (0.1, 0.3, 0.3, 5.0))
    assert len(slips) >= 36
    quiet = [near for coasted, near in slips if not coasted]
    assert len(quiet) >= 30 and sum(quiet) >= 0.8 * len(quiet), (len(quiet), sum(quiet))


def test_a_slip_the_loop_follows_seldom_passes_a_sum_near_the_wrap():
    # what the flag cannot see: with the direct path gone for 0.3 s and the same reflection
    # turning at 2 Hz the loop follows the received phase all the way round with a small
    # error: 27 of the 40 trials slip, 24 of them without a coasted sum, and 5 of the 24
    # pass a sum near the wrap. Nothing in one channel tells such a slip from the antenna's
    # motion.
    slips = _fades(45.0, (0.0, 0.3, 0.3, 2.0))
    quiet = [near for coasted, near in slips if not coasted]
    assert len(quiet) >= 10 and sum(quiet) <= 0.5 * len(quiet), (len(quiet), sum(quiet))


def test_the_coherent_function_is_the_loop_s_arithmetic():
    # sums as the tracker forms them after a sync, a numpy complex of twenty prompts with
    # their chips removed and the prompts' summed power; some add up, some are noise, some
    # are nothing. The function of real inputs and the class that calls it against the
    # arithmetic written out on complex sums, in every bit
    rng = np.random.default_rng(3)
    reference, wrapped, direct = ComplexLoop(), CarrierLoop(), CarrierLoop()
    for loop in (reference, wrapped, direct):
        for _ in range(5):
            loop.update(complex(1.0, 0.3), False)
    seen = set()
    for k in range(4000):
        kind = k % 7
        size = 10.0 ** rng.uniform(-1.0, 3.0)
        phases = rng.uniform(0.0, 1.0, N_COH) if kind in (2, 3) else rng.normal(0.1, 0.03, N_COH)
        chips = np.where(np.arange(N_COH) % 3, 1, -1)
        prompts = size * np.exp(2j * np.pi * phases) * chips * (0.0 if kind == 5 else 1.0)
        total, power = np.complex128(0), 0.0
        for i, prompt in enumerate(complex(v) for v in prompts.astype(np.complex64)):
            closes = (i + 1) % N_DLL == 0
            reference.fade_window(prompt, closes)
            wrapped.fade_window(prompt, closes)
            tracking.fade_window(direct, abs(prompt) ** 2, closes)
            total += prompt * chips[i]
            power += abs(prompt) ** 2
        assert type(total) is np.complex128  # numpy's abs, not the C library's hypot
        was_coasting = reference.coasting
        want = reference.update_coherent(total, power, T_PILOT_COH)
        assert bits(*wrapped.update_coherent(total, power, T_PILOT_COH)) == bits(*want), k
        got = tracking.coherent_update(
            direct, total.real, total.imag, abs(total) ** 2, power, T_PILOT_COH
        )
        assert bits(*got) == bits(*want), k
        assert state(wrapped) == state(reference) == state(direct), k
        seen.add((was_coasting, reference.coasting, reference.fading))
    # taken after taken and after a coast, coasted, each with the hold up and down
    assert seen == {(a, b, c) for a in (False, True) for b in (False, True) for c in (False, True)}


@pytest.mark.parametrize("name", ["L5", "E5A"])
@pytest.mark.parametrize("polarity", [1, -1])
def test_a_symbol_is_the_sum_of_its_terms(name, polarity):
    # the tracker forms a track's symbols at its end, in single precision; a receiver that
    # runs on dumps adds one term an epoch. The same sums, to single precision
    spec, prn = SPECS[name]
    rng = np.random.default_rng(4)
    n, sync, origin = 437, 57, 38
    chips = spec.data_secondary(prn)
    # known symbols on the data axis under the chips, the symbols starting where the
    # secondary code does, and noise on both axes
    k = np.arange(n)
    sent = rng.choice([1, -1], n // spec.symbol_epochs + 2)[(k - origin) // spec.symbol_epochs]
    data = 300.0 * spec.data_axis * sent * chips[(k - origin) % len(chips)] * polarity
    data = (data + 100.0 * (rng.normal(size=n) + 1j * rng.normal(size=n))).astype(np.complex64)
    symbols, first = tracking._symbols(spec, prn, data, sync, origin, polarity)
    assert len(symbols) == (n - first) // spec.symbol_epochs > 15
    assert np.sign(symbols).tolist() == sent[first :: spec.symbol_epochs][: len(symbols)].tolist()
    for i, symbol in enumerate(symbols):
        terms = [
            tracking.symbol_term(
                spec,
                float(data[k].real),
                float(data[k].imag),
                int(chips[(k - origin) % len(chips)]) * polarity,
            )
            for k in range(first + i * spec.symbol_epochs, first + (i + 1) * spec.symbol_epochs)
        ]
        assert symbol == pytest.approx(sum(terms), rel=1e-5)


def test_secondary_sync_takes_what_track_took():
    sync = tracking.secondary_sync
    # the code's correlation with the last in-phase prompts, their mean size, cos 2 phi of the
    # last hundred prompts as a sum and their power, and whether every prompt had an
    # in-phase part: the polarity, or 0 for no sync
    assert sync(1.0, 1.0, 90.0, 100.0, True) == 1 and sync(-1.0, 1.0, 90.0, 100.0, True) == -1
    assert sync(0.8, 1.0, 50.0, 100.0, True) == 1  # both thresholds are met at equality
    assert sync(0.7, 1.0, 90.0, 100.0, True) == 0  # three chips of twenty against the code
    assert sync(1.0, 1.0, 49.0, 100.0, True) == 0  # not phase-locked
    assert sync(1.0, 1.0, 90.0, 100.0, False) == 0  # a prompt without an in-phase part

    # on a track: no sync at any search before the one the tracker took, and its polarity there
    x = _signal(L5, 6, 2.0, 45.0, seed=1, sec_index=7)
    r = _track(x, L5, 6, seed=(700 / FS, 0.0, 45.0))
    sec = L5.secondary(6)
    took = []
    for epoch in range(tracking.SEC_SEARCH_FROM, r.sec_sync + 2):
        last = r.corr[epoch - len(sec) : epoch, 0].real.astype(np.float64)
        recent = r.corr[epoch - 100 : epoch, 0].astype(np.complex128)
        took.append(
            sync(
                float(np.dot(last, sec)) / len(sec),
                float(np.mean(np.abs(last))),
                float(np.sum(recent.real**2 - recent.imag**2)),
                float(np.sum(np.abs(recent) ** 2)),
                bool(np.all(last != 0)),
            )
        )
    assert took[-1] == r.sec_polarity != 0 and not any(took[:-1])
    assert len(took) > 1  # at least one search before it found nothing


# A sync on a wrong alignment, on correlator sums given by script. The pilot's secondary
# code runs from epoch 1472 (epochs counted from zero here, as the result's fields are),
# while the first search, at epoch 1499, tests the alignment that starts at 1480. The code
# and itself eight chips on agree in twelve chips of twenty. Where the prompts of the other
# eight are a tenth of the size, the wrong alignment passes the search's ratio; once the
# prompts are of one size again its coherent sums cancel to a fifth of their size or less.
NH20 = L5.secondary(1).astype(float)
TRUE_ORIGIN, WRONG_ORIGIN = 1472, 1480


def _wrong_first(k, unequal=((1400, 1500),)):
    """The prompt of epoch `k`: the code from TRUE_ORIGIN, at a tenth of its size during the
    spans of `unequal` where it differs from the code from WRONG_ORIGIN."""
    chip = NH20[(k - TRUE_ORIGIN) % 20]
    weak = chip != NH20[(k - WRONG_ORIGIN) % 20] and any(a <= k < b for a, b in unequal)
    return chip * (0.1 if weak else 1.0)


def _scripted_pilot(monkeypatch, prompt, seconds=3.0, duration=None):
    """An L5 track whose prompt of epoch k is `prompt(k)`: early and late equal, a small
    noise tap, no data prompt. Nothing is read from the source."""

    class NoSamples:
        fs = 24e6
        n_samples = int(24e6 * seconds)

        def read(self, start, n):
            return None

    calls = [0]

    def scripted(*args):
        calls[0] += 1
        return np.array([prompt(calls[0] - 1), 0.5, 0.5, 0.1, 0.0], dtype=np.complex64)

    monkeypatch.setattr(tracking, "correlate", scripted)
    return track(NoSamples(), 0.0, L5, 1, 0.0, 0.0, 45.0, duration=duration)


def _coasted(r):
    return np.flatnonzero(r.held).tolist()


def test_the_wrong_alignment_of_these_cases_passes_the_search_and_then_cancels():
    agree = NH20 == np.roll(NH20, TRUE_ORIGIN - WRONG_ORIGIN)
    assert agree.sum() == 12
    last = np.array([_wrong_first(k) for k in range(1480, 1500)])
    assert abs(np.dot(last, NH20)) / 20 >= SEC_SYNC_RATIO * np.mean(np.abs(last))
    equal = np.array([_wrong_first(k) for k in range(1500, 1520)])
    assert np.dot(equal, NH20) ** 2 < COAST_COHERENCE * 20 * np.sum(equal**2)


def test_a_sync_whose_first_ten_sums_all_coast_is_dropped(monkeypatch):
    r = _scripted_pilot(monkeypatch, _wrong_first)
    # the wrong sync at epoch 1499 is gone with its tenth coasted sum, at 1699; the search
    # goes on and takes the code where it is, at the first epoch that ends a period of it
    assert (r.sec_sync, r.sec_origin, r.sec_polarity) == (1711, 1692, 1)
    assert (r.sec_origin - TRUE_ORIGIN) % 20 == 0
    # the ten sums stay marked: their phase was not tracked
    assert _coasted(r) == [*range(1519, 1700, 20)]
    # between the drop and the new sync the loop works on single prompts again
    assert np.isfinite(r.carrier_error[1700:1712]).all()
    after = np.flatnonzero(np.isfinite(r.carrier_error[1712:])) + 1712
    assert after.tolist() == [*range(1731, 3000, 20)]
    # the symbols count from the sync that stands
    assert r.symbol_epoch == 1712 and len(r.symbols) == (3000 - 1712) // 10
    assert r.locked and len(r.t) == 3000 and r.phase_lock[[999, 1999, 2999]].tolist() == [1, 1, 1]


def test_a_track_that_ends_after_a_drop_has_no_sync(monkeypatch):
    # the track ends between the drop, at epoch 1699, and the sync that would follow, at
    # 1711: it reports no sync, and nothing of the one it dropped
    r = _scripted_pilot(monkeypatch, _wrong_first, duration=1.7055)
    assert len(r.t) == 1705 and _coasted(r) == [*range(1519, 1700, 20)]
    assert (r.sec_sync, r.sec_origin, r.sec_polarity) == (None, 0, 0)
    assert r.symbols is None and r.symbol_epoch is None


def test_a_drop_clears_the_coast_state(monkeypatch):
    # the first sum after the new sync stands 0.02 cycle off. A loop that still remembered
    # the ten coasted sums would treat it as the first sum after a coast and move the
    # Doppler by its proportional term alone; it is a first sum, and takes the whole update
    def prompt(k):
        return _wrong_first(k) * (cmath.exp(2j * pi * 0.02) if k >= 1712 else 1.0)

    r = _scripted_pilot(monkeypatch, prompt)
    assert r.sec_sync == 1711 and r.carrier_error[1731] == pytest.approx(0.02, rel=1e-6)
    assert r.doppler[1730] == 0.0  # nothing has moved the loop until then
    dt, e = T_PILOT_COH, float(r.carrier_error[1731])
    whole = 2.4 * W * e + 1.1 * W * W * e * dt + (W**3 * e * dt) * dt
    assert r.doppler[1731] == pytest.approx(whole, rel=1e-12)
    assert whole > 1.05 * 2.4 * W * e


def test_the_search_does_not_run_on_the_epoch_of_a_drop(monkeypatch):
    # the epoch that completes the tenth sum of a sync is the one at which that very
    # alignment ends a period of the code again. Here its last twenty prompts pass the search
    # once more (their in-phase parts are unequal again) and still coast as a sum (they carry
    # twice that power on the other axis, where it cancels): the sync is dropped, and not
    # taken again on the spot
    def prompt(k):
        z = _wrong_first(k, unequal=((1400, 1500), (1680, 1700)))
        if 1680 <= k < 1700:
            z += 1.1j * NH20[(k - WRONG_ORIGIN) % 20] * (1 if k % 2 else -1)
        return z

    r = _scripted_pilot(monkeypatch, prompt)
    assert _coasted(r)[:10] == [*range(1519, 1700, 20)]
    assert (r.sec_sync, r.sec_origin) == (1711, 1692)


def test_a_second_wrong_sync_is_dropped_as_the_first(monkeypatch):
    # after the drop the same wrong alignment passes the search again, the prompts being
    # unequal once more (and the true alignment's first window holding a prompt without an
    # in-phase part): the ten sums are counted afresh from each sync
    def prompt(k):
        return 0.0 if k == 1695 else _wrong_first(k, unequal=((1400, 1500), (1700, 1720)))

    r = _scripted_pilot(monkeypatch, prompt)
    assert _coasted(r) == [*range(1519, 1700, 20), *range(1739, 1920, 20)]
    assert (r.sec_sync, r.sec_origin, r.sec_polarity) == (1931, 1912, 1)


def test_a_weak_correct_sync_is_kept(monkeypatch):
    # the right alignment, whose sums do not add up for nine sums after the sync (a sign
    # that turns every epoch) and do from the tenth: nine coasted sums of ten are no drop
    def prompt(k):
        chip = NH20[(k - WRONG_ORIGIN) % 20]
        return chip * (-1 if 1500 <= k < 1680 and k % 2 else 1)

    r = _scripted_pilot(monkeypatch, prompt)
    assert (r.sec_sync, r.sec_origin, r.sec_polarity) == (1499, 1480, 1)
    assert _coasted(r) == [*range(1519, 1680, 20)] and np.isfinite(r.carrier_error[1699])


def test_an_outage_after_the_tenth_sum_coasts_as_before(monkeypatch):
    # ten sums taken, then nothing for 0.4 s: every sum of the outage coasts and the sync
    # stands; only the first ten sums after a sync are counted
    def prompt(k):
        return 0.0 if 1700 <= k < 2100 else NH20[(k - WRONG_ORIGIN) % 20]

    r = _scripted_pilot(monkeypatch, prompt)
    assert (r.sec_sync, r.sec_origin) == (1499, 1480) and r.locked
    assert _coasted(r) == [*range(1719, 2100, 20)]


@pytest.mark.parametrize(
    ("unequal", "coasted"),
    [
        (((1400, 10**9),), []),  # unequal for good: every sum adds up on the wrong alignment
        (((1400, 1500), (1690, 1790)), [*range(1519, 1680, 20), *range(1799, 3000, 20)]),
    ],
)
def test_a_wrong_sync_with_one_taken_sum_stands(monkeypatch, unequal, coasted):
    # what the rule leaves: a wrong alignment one of whose first ten sums is taken, here
    # the tenth, is kept for the track
    r = _scripted_pilot(monkeypatch, lambda k: _wrong_first(k, unequal))
    assert (r.sec_sync, r.sec_origin) == (1499, 1480)
    assert (r.sec_origin - TRUE_ORIGIN) % 20 != 0
    assert _coasted(r) == coasted and r.locked


def test_a_trial_that_ends_within_ten_sums_is_judged_as_before(monkeypatch):
    # a track that ends seven sums after a wrong sync still reports that sync, and a trial
    # of that length holds as it did: its one whole window is phase-locked
    r = _scripted_pilot(monkeypatch, _wrong_first, duration=1.6505)
    assert len(r.t) == 1650 and (r.sec_sync, r.sec_origin) == (1499, 1480)
    assert _coasted(r) == [*range(1519, 1650, 20)] and _pilot_holds(r)
