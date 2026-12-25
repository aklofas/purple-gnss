import cmath
from math import atan, ceil, isnan, pi
from types import SimpleNamespace

import numpy as np
import pytest
from loop_reference import ComplexLoop, bits, state
from support import assert_tracks_equal, synth_l1ca_faded, synth_l1ca_ramp

from pyrx import tracking
from pyrx.acquisition import acquire_l1ca
from pyrx.codes import CA_CHIP_RATE, CA_PERIOD
from pyrx.observables import code_starts
from pyrx.samples import ArraySamples, SampleFile
from pyrx.synth import synth_l1ca
from pyrx.tracking import (
    B_PLL,
    CN0_LOST,
    FADE_HOLD,
    FADE_REF_GAIN,
    FLL_STAGES,
    PILOT_FLL_STAGES,
    PLI_LOCKED,
    T_CN0,
    T_DLL,
    T_FLL_PULLIN,
    T_SEC_SYNC,
    CarrierLoop,
    track_channels,
    track_l1ca,
)

FS = 4e6


def _src(
    prn=7,
    doppler=1234.0,
    code_offset=1000,
    cn0=45.0,
    seconds=3.0,
    f_if=0.0,
    iq=True,
    fs=FS,
    seed=0,
    data_bits=True,
):
    n = int(fs * seconds)
    x = synth_l1ca(prn, fs, f_if, doppler, code_offset, n, cn0, iq, seed=seed, data_bits=data_bits)
    return ArraySamples(x, fs)


def _steady(r, t0=2.0):
    m = r.t >= t0
    return r.doppler[m], r.code_offset[m], r.cn0[m]


def test_track_synthetic_with_data_bits():
    r = track_l1ca(_src(), 0.0, 7, 1000 / FS, 1234.0, 45.0)
    dop, coff, cn0 = _steady(r)
    assert r.locked and r.lost_at is None
    assert r.corr.shape == (len(r.t), 4)
    assert abs(dop.mean() - 1234.0) < 1.0
    assert np.std(dop) < 2.0
    # true code offset at time t: 1000/FS - t * 1234/1575.42e6 (code Doppler), mod T
    truth = (1000 / FS - r.t[r.t >= 2.0] * 1234.0 / 1575.42e6) % CA_PERIOD
    assert np.max(np.abs(coff - truth)) * CA_CHIP_RATE < 0.05  # chips
    assert abs(cn0[-1] - 45.0) < 2.0


def test_track_pulls_in_from_coarse_seed():
    # half a sample of code offset and 100 Hz of Doppler off: inside the ±125 Hz fold of the
    # 2 ms sums of the first FLL stage (a weak satellite's acquisition peak can be 100 Hz off)
    r = track_l1ca(_src(), 0.0, 7, (1000 + 0.5) / FS, 1234.0 + 100.0, 45.0)
    dop, _, _ = _steady(r)
    assert r.locked and abs(dop.mean() - 1234.0) < 1.0


def test_track_real_if():
    fs, f_if = 8e6, 2.0e6
    r = track_l1ca(
        _src(f_if=f_if, iq=False, fs=fs, code_offset=3000, doppler=-2000.0),
        f_if,
        7,
        3000 / fs,
        -2000.0,
        45.0,
    )
    dop, _, cn0 = _steady(r)
    assert r.locked and abs(dop.mean() + 2000.0) < 1.0 and abs(cn0[-1] - 45.0) < 2.0


def test_track_phase_lock_is_the_windows_indicator():
    r = track_l1ca(_src(seconds=3.5), 0.0, 7, 1000 / FS, 1234.0, 45.0)
    assert r.locked and r.phase_lock.shape == r.t.shape
    w1, w2, w3 = r.phase_lock[500], r.phase_lock[1500], r.phase_lock[2500]
    assert np.all(r.phase_lock[:1000] == w1) and np.all(r.phase_lock[1000:2000] == w2)
    assert np.all(r.phase_lock[2000:3000] == w3)
    assert w2 > 0.8 and w3 > 0.9  # 45 dB-Hz: rho/(1+rho) = 0.97; the PLL settles inside window 2
    assert np.isfinite(w1)  # the pull-in window is recorded too
    assert np.all(np.isnan(r.phase_lock[3000:]))  # incomplete last window


def test_track_shorter_than_a_window_has_no_indicator_and_no_loss():
    r = track_l1ca(_src(seconds=0.8), 0.0, 7, 1000 / FS, 1234.0, 45.0)
    assert r.locked and r.lost_at is None and np.all(np.isnan(r.phase_lock))


def test_track_declares_loss():
    # Track PRN 9 where only PRN 7 is present: two bad windows after the pull-in window.
    r = track_l1ca(_src(prn=7, seconds=4.0), 0.0, 9, 1000 / FS, 1234.0, 45.0)
    assert not r.locked and r.lost_at is not None and 2.95 <= r.lost_at <= 3.05
    assert r.cn0[-1] < CN0_LOST
    assert r.phase_lock[1500] < PLI_LOCKED and r.phase_lock[2500] < PLI_LOCKED
    assert len(r.t) == 3000  # the losing epoch kept, nothing after it
    assert r.carrier_error.shape == r.code_error.shape == r.t.shape
    assert np.isfinite(r.carrier_error[-1])


def test_one_bad_cn0_window_is_not_a_loss():
    # seed 4 dB-Hz on a 45 dB-Hz signal: the first window updates C/N0 to 24.5 (bad),
    # the second to 34.75 (good); the seed alone must not end the track
    r = track_l1ca(_src(seconds=4.0), 0.0, 7, 1000 / FS, 1234.0, 4.0)
    assert r.locked and r.cn0[999] < CN0_LOST < r.cn0[1999]
    assert r.cn0[-1] > 38.0  # climbing toward 45 by half the gap per window


def test_phase_lock_rule_drops_a_spinning_carrier_at_full_cn0(monkeypatch):
    # a correlator double whose prompt rotates 0.3 cycle per epoch whatever the NCO does:
    # prompt power stays high, so C/N0 is high, while I**2 - Q**2 averages to zero
    from pyrx import tracking

    k = 0

    def spinning(samples, fs, fc, phi, code, chip_rate, residual, taps):
        nonlocal k
        k += 1
        p = 1000.0 * np.exp(2j * np.pi * 0.3 * k)
        return np.array([p, 500.0, 500.0, 1.0], dtype=np.complex64)

    monkeypatch.setattr(tracking, "correlate", spinning)
    r = track_l1ca(_src(seconds=5.0), 0.0, 7, 1000 / FS, 1234.0, 45.0)
    assert not r.locked and 2.95 <= r.lost_at <= 3.05
    assert r.cn0[-1] > 60.0 and abs(r.phase_lock[2500]) < PLI_LOCKED


def test_track_stops_at_end_of_data():
    r = track_l1ca(_src(seconds=0.5), 0.0, 7, 1000 / FS, 1234.0, 45.0)
    assert 495 <= len(r.t) <= 500 and r.locked
    r2 = track_l1ca(_src(seconds=0.5), 0.0, 7, 1000 / FS, 1234.0, 45.0, duration=0.2)
    assert 195 <= len(r2.t) <= 200
    for x in (r, r2):
        assert x.carrier_error.shape == x.code_error.shape == x.t.shape


def test_track_cn0_held_between_updates():
    r = track_l1ca(_src(seconds=2.5), 0.0, 7, 1000 / FS, 1234.0, 45.0)
    assert np.all(r.cn0[:999] == 45.0)  # seeded value until the first 1 s update
    assert r.cn0[1000] != 45.0 or r.cn0[1999] != 45.0


def test_track_cn0_is_the_smoothed_estimate_of_completed_windows():
    # the value at an epoch uses the window the epoch is in only at that window's last
    # epoch: it is the seed during the first window, then from the last epoch of each 1 s
    # window on the previous value moved halfway to that window's estimate from the prompt
    # and noise sums, held for the next 1000 epochs. Seeded 5 dB high, it closes half of
    # the gap per window
    r = track_l1ca(_src(cn0=40.0, seconds=4.5), 0.0, 7, 1000 / FS, 1234.0, 45.0)
    held, gaps = 45.0, []
    for w in range(1, 5):
        window = r.corr[(w - 1) * 1000 : w * 1000].astype(np.complex128)
        p, n = np.sum(np.abs(window[:, 0]) ** 2), np.sum(np.abs(window[:, 3]) ** 2)
        estimate = 10.0 * np.log10((p - n) / n / 1e-3)
        assert np.all(r.cn0[(w - 1) * 1000 : w * 1000 - 1] == r.cn0[(w - 1) * 1000])
        assert r.cn0[(w - 1) * 1000] == pytest.approx(held, abs=1e-4)
        held += 0.5 * (estimate - held)
        assert r.cn0[w * 1000 - 1] == pytest.approx(held, abs=1e-4)
        gaps.append(r.cn0[w * 1000 - 1] - estimate)
    assert 1.5 < gaps[0] < 3.5 and abs(gaps[3]) < 0.6


def test_track_channels_matches_sequential(tmp_path):
    fs = FS
    x7 = synth_l1ca(7, fs, 0.0, 1234.0, 1000, int(fs * 1.5), 48.0, True, seed=1, data_bits=True)
    x9 = synth_l1ca(9, fs, 0.0, -500.0, 2500, int(fs * 1.5), 48.0, True, seed=2, data_bits=True)
    x = x7 + x9
    raw = np.empty(2 * len(x), dtype=np.int8)
    raw[0::2] = (x.real / 2).clip(-127, 127)
    raw[1::2] = (-x.imag / 2).clip(-127, 127)
    path = tmp_path / "two.bin"
    raw.tofile(path)
    seeds = [(7, 1000 / fs, 1234.0, 45.0), (9, 2500 / fs, -500.0, 45.0)]
    results = track_channels(path, fs, True, 0.0, seeds, workers=2)
    assert [r.prn for r in results] == [7, 9]
    for r, (prn, coff, dop, cn0) in zip(results, seeds):
        single = track_l1ca(SampleFile(path, fs, True), 0.0, prn, coff, dop, cn0)
        assert_tracks_equal(r, single)
        assert r.locked and abs(r.doppler[-1] - dop) < 2.0


def test_track_carrier_phase_integrates_doppler_over_epoch_spacing():
    # carrier_phase[k] is the Doppler phase at the end of epoch k, so it must equal
    # the sum of doppler * actual epoch spacing, not doppler * nominal 1 ms
    r = track_l1ca(_src(doppler=4000.0, data_bits=False), 0.0, 7, 1000 / FS, 4000.0, 45.0)
    expected = np.cumsum(r.doppler[:-1] * np.diff(r.t))
    assert abs(r.carrier_phase[-2] - expected[-1]) < 0.01  # cycles, over 3 s
    # step by step: epoch k runs at doppler[k - 1], the Doppler set at the end of the epoch
    # before, and lasts 1 ms of code at the Doppler it ends with. Paired with doppler[k] the
    # sum above is the same to a millicycle, and the steps are not
    spacing = CA_PERIOD * (1.0 - r.doppler[1:] / 1575.42e6)
    steps = np.diff(r.carrier_phase)
    np.testing.assert_allclose(steps, r.doppler[:-1] * spacing, rtol=0, atol=1e-9)
    assert np.abs(steps - r.doppler[1:] * spacing).max() > 1e-4  # the pull-in moves the Doppler


def test_track_code_offset_is_this_epochs_code_start():
    r = track_l1ca(_src(data_bits=False), 0.0, 7, 1000 / FS, 1234.0, 45.0)
    # the window start t[k] is the code start rounded to a sample: the two differ by
    # less than half a sample once code_offset is unwrapped around t[k]
    residual = (r.code_offset - r.t + 0.5 * CA_PERIOD) % CA_PERIOD - 0.5 * CA_PERIOD
    assert np.max(np.abs(residual)) <= 0.5 / FS + 1e-12
    truth = (1000 / FS - r.t * 1234.0 / 1575.42e6) % CA_PERIOD
    m = r.t >= 2.0
    assert np.max(np.abs(r.code_offset[m] - truth[m])) * CA_CHIP_RATE < 0.05


def test_track_float32_seed_matches_float64():
    # same seed values either way (rounded to float32 once); only the dtype differs
    src = _src(seconds=1.5)
    f_if, coff, dop, cn0 = (np.float32(v) for v in (0.0, 1000 / FS, 1234.0, 45.0))
    a = track_l1ca(src, float(f_if), 7, float(coff), float(dop), float(cn0))
    b = track_l1ca(src, f_if, 7, coff, dop, cn0)
    np.testing.assert_array_equal(a.code_offset, b.code_offset)
    np.testing.assert_array_equal(a.doppler, b.doppler)


def test_track_result_phase_is_nco_phase_at_window_start():
    fs, f_if = 8e6, 2.0001e6  # 2000.1 cycles per code period: the origin is not a whole cycle
    src = _src(f_if=f_if, iq=False, fs=fs, code_offset=3000, doppler=-2000.0, seconds=1.5)
    r = track_l1ca(src, f_if, 7, 3000 / fs, -2000.0, 45.0)
    assert r.phase.shape == r.t.shape and np.all((0 <= r.phase) & (r.phase < 1))
    assert r.phase[0] == pytest.approx((f_if * r.t[0]) % 1.0, abs=1e-9)
    # from one window start to the next the NCO advances (f_if + doppler) cycles per second,
    # with the Doppler in force during that epoch (doppler[k] applies from epoch k+1 on)
    adv = (f_if + r.doppler[:-2]) * np.diff(r.t)[1:]
    step = r.phase[2:] - r.phase[1:-1]
    np.testing.assert_allclose((step - adv + 0.5) % 1.0 - 0.5, 0, atol=1e-6)


def test_carrier_phase_origin_common_across_start_times():
    # the same signal tracked from its first code period and from the next one: with a
    # common origin the accumulated Doppler phases agree to a fraction of a cycle (mod 0.5,
    # Costas); with a per-channel origin they differ by frac(f_if * 1 ms) = 0.1 cycles.
    # Compared from 4 s: the third-order loop rings for 2 to 4 s after the handover (the two
    # starts differ by 0.059 cycle over 2 to 3 s, 0.006 from 4 s)
    fs, f_if = 8e6, 2.0001e6
    src = _src(f_if=f_if, iq=False, fs=fs, code_offset=3000, doppler=-2000.0, seconds=5.0)
    a = track_l1ca(src, f_if, 7, 3000 / fs, -2000.0, 45.0)
    b = track_l1ca(src, f_if, 7, 3000 / fs, -2000.0, 45.0, t_start=CA_PERIOD)
    assert b.t[0] == pytest.approx(a.t[1], abs=1 / fs)
    ta, tb = a.t[1:], b.t[1:]  # carrier_phase[k] is the phase at the end of epoch k
    k = slice(4000, 4980)
    pb = np.interp(ta[k], tb, b.carrier_phase[1:])
    d = (a.carrier_phase[1:][k] - pb + 0.25) % 0.5 - 0.25
    assert np.abs(d).max() < 0.03


def test_carrier_phase_is_the_nco_doppler_phase():
    # a seed Doppler 200 Hz off: once locked, the accumulated Doppler phase at a code start
    # must equal the NCO phase there minus the IF phase, else every channel carries a
    # fractional bias of (seed error) x 1 ms cycles
    fs, f_if = 8e6, 2.0001e6
    src = _src(f_if=f_if, iq=False, fs=fs, code_offset=3000, doppler=-2000.0)
    r = track_l1ca(src, f_if, 7, 3000 / fs, -1800.0, 45.0)
    k = np.arange(2000, len(r.t))
    d = (r.phase[k] - (f_if * r.t[k]) % 1.0 - r.carrier_phase[k - 1] + 0.5) % 1.0 - 0.5
    assert np.abs(d).max() < 1e-3


def test_discriminators_are_recorded_and_settle():
    fs, doppler, offset = 2.5e6, 800.0, 500
    x = synth_l1ca(4, fs, 0.0, doppler, offset, int(fs * 3.0), 45.0, True)
    track = track_l1ca(ArraySamples(x, fs), 0.0, 4, offset / fs, doppler, 45.0)
    n = len(track.doppler)
    assert track.locked
    assert track.carrier_error.shape == track.code_error.shape == (n,)
    assert np.isnan(track.carrier_error[0])
    # each recorded value is the discriminator of the recorded correlator sums
    p = track.corr[:, 0].astype(np.complex128)
    n_pullin = round(T_FLL_PULLIN / CA_PERIOD)
    k0 = 0
    finite = []
    for seconds, _, n_sum in FLL_STAGES:
        n_stage = round(seconds / CA_PERIOD)
        sums = p[k0 : k0 + n_stage].reshape(-1, n_sum).sum(axis=1)
        fll = k0 + np.arange(2 * n_sum - 1, n_stage, n_sum)  # sums with a predecessor
        dot = (sums[1:] * sums[:-1].conj()).real
        cross = (sums[:-1] * sums[1:].conj()).imag
        np.testing.assert_allclose(track.carrier_error[fll], np.arctan(cross / dot) / (2 * np.pi))
        finite.extend(fll)
        k0 += n_stage
    assert k0 == n_pullin
    others = np.setdiff1d(np.arange(n_pullin), finite)  # first sums, between updates
    assert np.isnan(track.carrier_error[others]).all()
    pll = np.arange(n_pullin, n)
    np.testing.assert_allclose(
        track.carrier_error[pll], np.arctan(p[pll].imag / p[pll].real) / (2 * np.pi)
    )
    n_dll = round(T_DLL / CA_PERIOD)
    updates = np.arange(n_dll - 1, n, n_dll)
    np.testing.assert_array_equal(np.flatnonzero(np.isfinite(track.code_error)), updates)
    mag = np.abs(track.corr[: len(updates) * n_dll].astype(np.complex128))
    e, lt = mag.reshape(len(updates), n_dll, 4).sum(axis=1)[:, 1:3].T
    np.testing.assert_allclose(
        track.code_error[updates], (e - lt) / (e + lt) / 2.0 * CA_PERIOD / 1023
    )
    late = track.t > track.t[0] + 2.0
    assert np.nanmean(np.abs(track.carrier_error[late])) < 0.02  # cycles
    assert np.nanmean(np.abs(track.code_error[late])) < 0.1 / CA_CHIP_RATE  # a tenth of a chip


def test_loop_timing_constants_keep_their_relations():
    # pinned here as well as checked at import: the loss rule exempts only the first C/N0
    # window from the phase-lock test (the pull-in lies within it) and the first fade sum
    # after the handover is a whole DLL period (the pull-in ends on a DLL boundary)
    n_pullin = round(T_FLL_PULLIN / CA_PERIOD)
    assert sum(round(s / CA_PERIOD) for s, _, _ in FLL_STAGES) == n_pullin
    assert n_pullin <= round(T_CN0 / CA_PERIOD)
    assert n_pullin % round(T_DLL / CA_PERIOD) == 0


def test_pull_in_doppler_follows_the_fll_update_exactly():
    # rebuilt from the recorded prompts in the loop's own order of operations: per stage the
    # sums of its epochs, the dot/cross of consecutive sums, one update per completed sum,
    # the sums restarted at each stage; a Doppler near zero keeps an ulp of the update from
    # being absorbed into the Doppler
    fs, seed = 2.5e6, 4.0
    x = synth_l1ca(4, fs, 0.0, 0.0, 500, int(fs * 1.2), 45.0, True)
    track = track_l1ca(ArraySamples(x, fs), 0.0, 4, 500 / fs, seed, 45.0)
    fd = seed
    k = 0
    checked = 0
    for seconds, b, n_sum in FLL_STAGES:
        acc, prev, n_in = 0j, None, 0
        for _ in range(round(seconds / CA_PERIOD)):
            acc += complex(track.corr[k, 0])
            n_in += 1
            if n_in == n_sum:
                if prev is not None:
                    dot = acc.real * prev.real + acc.imag * prev.imag
                    cross = acc.real * prev.imag - acc.imag * prev.real
                    if dot != 0.0:
                        fd -= b / 0.25 * atan(cross / dot) / (2.0 * pi)
                prev, acc, n_in = acc, 0j, 0
            assert track.doppler[k] == fd, k
            checked = k
            k += 1
    assert checked == round(T_FLL_PULLIN / CA_PERIOD) - 1  # the whole pull-in was checked
    assert track.doppler[k] != fd  # the Costas loop takes over on the next epoch


def test_weak_signal_locks_after_the_pull_in():
    # 30 dB-Hz with data bits and a seed 10 Hz off, and 33 dB-Hz with a seed 90 Hz off (a weak
    # satellite's acquisition peak can be that biased): phase-locked by 3 s with the Doppler
    # right. The 1 ms two-stage FLL this replaces handed the 30 dB-Hz seeds 1 and 2 over 9.9
    # and 4.1 Hz off and they never locked (seed 0 handed over 0.4 Hz off and locked)
    for cn0, seed_error in ((30.0, 10.0), (33.0, 90.0)):
        for seed in (0, 1, 2):
            n = int(FS * 3.2)
            x = synth_l1ca(7, FS, 0.0, 1234.0, 1000, n, cn0, True, seed=seed, data_bits=True)
            r = track_l1ca(ArraySamples(x, FS), 0.0, 7, 1000 / FS, 1234.0 + seed_error, cn0)
            rho = 10 ** (cn0 / 10) * 1e-3
            case = (cn0, seed_error, seed)
            assert r.phase_lock[2999] >= 0.6 * rho / (1 + rho), case  # the window ending at 3 s
            assert abs(r.doppler[2000:3000].mean() - 1234.0) < 1.0, case


def test_seed_from_the_search_edge_pulls_in():
    # the acquisition grid is ±5000 Hz in 500 Hz bins with the peak interpolated between
    # bins, except at the two edge bins, which seed as they are: a signal 90 Hz beyond the
    # edge seeds 5000 Hz (90 Hz off, inside the ±125 Hz fold), one just inside seeds within
    # a bin; both must lock
    from pyrx.acquisition import acquire_l1ca

    for doppler in (5090.0, -4990.0):
        x = synth_l1ca(7, FS, 0.0, doppler, 1000, int(FS * 3.0), 45.0, True, data_bits=True)
        acq = acquire_l1ca(x[: int(FS * 0.020)], FS, 0.0, 7)
        assert acq.detected and abs(acq.doppler) <= 5000.0, doppler
        r = track_l1ca(ArraySamples(x, FS), 0.0, 7, acq.code_offset, acq.doppler, acq.cn0)
        dop, _, _ = _steady(r)
        assert r.locked and abs(dop.mean() - doppler) < 1.0, (doppler, acq.doppler)


def test_track_shorter_than_two_sums_runs_no_fll_update():
    # 3 epochs: one complete 2 ms sum with no predecessor and a partial second; no update
    r = track_l1ca(_src(seconds=0.0035), 0.0, 7, 1000 / FS, 1234.0, 45.0)
    assert 2 <= len(r.t) <= 3 and r.locked
    assert np.all(r.doppler == 1234.0) and np.all(np.isnan(r.carrier_error))


def test_pll_update_is_pocket_sdr_third_order():
    # rebuilt from the recorded Costas errors in the loop's own order of operations: Pocket
    # SDR's C tracker, a3 = 1.1, b3 = 2.4, W = B_PLL / 0.7845, an integrated phase term that
    # starts at zero at the handover; a Doppler near zero keeps an ulp of the update from
    # being absorbed into the Doppler
    fs = 2.5e6
    x = synth_l1ca(4, fs, 0.0, 0.0, 500, int(fs * 2.0), 45.0, True)
    track = track_l1ca(ArraySamples(x, fs), 0.0, 4, 500 / fs, 3.0, 45.0)
    k0 = round(T_FLL_PULLIN / CA_PERIOD)  # the first Costas epoch
    fd = track.doppler[k0 - 1]
    w = B_PLL / 0.7845
    acc, prev = 0.0, 0.0
    for k in range(k0, len(track.t)):
        e = track.carrier_error[k]
        if np.isfinite(e):
            acc += w * w * w * e * CA_PERIOD
            fd += 2.4 * w * (e - prev) + 1.1 * w * w * e * CA_PERIOD + acc * CA_PERIOD
            prev = e
        assert track.doppler[k] == fd, k
    assert k0 < len(track.t) - 100  # the loop ran well past the handover


def test_pll_tracks_a_doppler_ramp_without_lag():
    # a car's Doppler rate reaches 10 Hz/s; a 5 Hz second-order loop lagged that by 0.11
    # cycle and lost the satellite. Third-order: no steady-state lag on a ramp. Judged from
    # 4 s, after the handover transient (the loop rings for 2 to 4 s). The second-order loop
    # read a mean error of 0.09 cycle and window indicators of 0.69 here.
    fs, rate = 4e6, 8.0
    x = synth_l1ca_ramp(7, fs, 1000.0, rate, 1000, int(fs * 6.2), 40.0, seed=1)
    r = track_l1ca(ArraySamples(x, fs), 0.0, 7, 1000 / fs, 1005.0, 40.0)
    m = r.t >= 4.0
    assert abs(np.nanmean(r.carrier_error[m])) < 0.01
    windows = r.phase_lock[np.arange(999, len(r.t), 1000)][4:6]  # the windows ending at 5 and 6 s
    assert len(windows) == 2 and windows.min() > 0.8
    truth = 1000.0 + rate * r.t[m]
    assert abs(np.mean(r.doppler[m] - truth)) < 0.5


def _rebuild_third_order(track):
    # the Costas loop's Doppler rebuilt from the recorded prompts and errors in the loop's own order
    # of operations: Pocket SDR's third-order update with the integrator held while the 10 ms prompt
    # power is below FADE_HOLD of its running mean (reference seeded by the first sum after the
    # handover, then FADE_REF_GAIN per sum). Returns the Doppler per epoch and the held-epoch mask.
    k0 = round(T_FLL_PULLIN / CA_PERIOD)
    n_dll = round(T_DLL / CA_PERIOD)
    fd = track.doppler[k0 - 1]
    w = B_PLL / 0.7845
    acc = prev = fade_sum = fade_ref = 0.0
    fading = False
    out, held = np.full(len(track.t), np.nan), np.zeros(len(track.t), bool)
    for k in range(k0, len(track.t)):
        e = track.carrier_error[k]
        # the power window runs on every Costas epoch, a zero prompt included
        fade_sum += abs(complex(track.corr[k, 0])) ** 2
        if (k + 1) % n_dll == 0:
            fading = fade_ref > 0.0 and fade_sum < FADE_HOLD * fade_ref
            fade_ref = (
                fade_sum if fade_ref == 0.0 else fade_ref + FADE_REF_GAIN * (fade_sum - fade_ref)
            )
            fade_sum = 0.0
        held[k] = fading  # reported on every Costas epoch, with an update or without
        if np.isfinite(e):  # the discriminator is undefined on a zero in-phase prompt
            if not fading:
                acc += w * w * w * e * CA_PERIOD
            fd += 2.4 * w * (e - prev) + 1.1 * w * w * e * CA_PERIOD + acc * CA_PERIOD
            prev = e
        out[k] = fd
    return out, held


def test_zero_prompts_skip_the_costas_update_but_not_the_fade_window():
    # 57 ms of zero samples: the prompt is exactly zero there, the Costas discriminator
    # undefined and no carrier update made, while the 10 ms power windows keep their
    # schedule (the model mirrors this on integer dumps, where a zero in-phase sum is routine)
    fs = 2.5e6
    x = synth_l1ca(4, fs, 0.0, 0.0, 500, int(fs * 5.0), 40.0, False, seed=0, data_bits=True)
    x[int(fs * 3.0) : int(fs * 3.057)] = 0.0
    track = track_l1ca(ArraySamples(x, fs), 0.0, 4, 500 / fs, 3.0, 40.0)
    assert track.locked
    zero = (track.t >= 3.0) & (track.t <= 3.0559)  # windows wholly inside the zero stretch
    assert zero.sum() >= 52 and np.isnan(track.carrier_error[zero]).all()
    fd, held = _rebuild_third_order(track)
    k0 = round(T_FLL_PULLIN / CA_PERIOD)
    np.testing.assert_array_equal(track.doppler[k0:], fd[k0:])
    # the tracker's own mask, epoch for epoch: held inside the stretch, where there is no
    # error to update on, and on the first epoch after it
    np.testing.assert_array_equal(track.held, held)
    assert (track.held & zero).sum() >= 40 and np.isnan(track.carrier_error[track.held & zero]).all()
    assert track.held[np.flatnonzero(zero)[-1] + 1]


def test_pll_hold_rule_is_rebuilt_from_the_prompts():
    # a 40 dB-Hz signal with a 10 dB fade for 2 s from 8 s (30 dB-Hz inside it, above the loss rule):
    # the hold triggers inside the fade and releases before it ends (the reference adapts with a
    # 0.5 s time constant); every Costas epoch's Doppler equals the rebuilt rule bit for bit. Without
    # a fade at the same C/N0 the rule never holds.
    fs = 2.5e6
    x = synth_l1ca_faded(4, fs, 0.0, 500, int(fs * 12.0), 40.0, 8.0, 2.0, 10.0, seed=0)
    track = track_l1ca(ArraySamples(x, fs), 0.0, 4, 500 / fs, 3.0, 40.0)
    assert track.locked
    fd, held = _rebuild_third_order(track)
    k0 = round(T_FLL_PULLIN / CA_PERIOD)
    np.testing.assert_array_equal(track.doppler[k0:], fd[k0:])
    np.testing.assert_array_equal(track.held, held)
    # nothing held before the reference is seeded
    assert not held[: k0 + round(T_DLL / CA_PERIOD)].any()
    t_held = track.t[held]
    # set in the fade, released inside it
    assert len(t_held) and 8.0 <= t_held.min() < 8.2 and t_held.max() < 10.0
    y = synth_l1ca(4, fs, 0.0, 0.0, 500, int(fs * 4.0), 40.0, True, seed=0, data_bits=True)
    steady = track_l1ca(ArraySamples(y, fs), 0.0, 4, 500 / fs, 3.0, 40.0)
    _, held_steady = _rebuild_third_order(steady)
    assert not held_steady.any()
    assert steady.held is not None and not steady.held.any()


def test_a_float32_sample_rate_tracks_as_the_same_rate_in_double():
    # a numpy float32 rate turned the sample arithmetic single: at 4 MHz a start beyond
    # sample 2^24 is known to two samples only
    x = synth_l1ca(7, FS, 0.0, 1234.0, 1000, int(FS * 6.0), 45.0, True, seed=1)
    first = 18_000_001
    seed = acquire_l1ca(x[first : first + 80_000], FS, 0.0, 7)
    args = (0.0, 7, seed.code_offset, seed.doppler, seed.cn0)
    a = track_l1ca(ArraySamples(x, FS), *args, t_start=first / FS)
    b = track_l1ca(ArraySamples(x, np.float32(FS)), *args, t_start=first / FS)
    assert a.locked and len(a.t) > 1400
    assert_tracks_equal(a, b)


def _prompts(rng, n):
    """Prompts as a correlator gives them, with what a loop has to take: sizes over six
    decades, so that the hold comes and goes, and exact zeros of either part."""
    z = 10.0 ** rng.uniform(-2.0, 4.0, n) * np.exp(2j * np.pi * rng.uniform(0.0, 1.0, n))
    z[rng.random(n) < 0.02] = 0
    z.real[rng.random(n) < 0.03] = 0
    z.imag[rng.random(n) < 0.03] = 0
    return [complex(v) for v in z.astype(np.complex64)]


def test_the_costas_functions_are_the_loop_s_arithmetic():
    # the functions take a prompt as its two parts and its power; the class forms those from
    # a complex prompt and calls them. Both are held to the arithmetic written out on complex
    # prompts, in every bit of the loop's state and of what an update returns
    rng = np.random.default_rng(1)
    reference, wrapped, direct = ComplexLoop(), CarrierLoop(), CarrierLoop()
    seen = set()
    for k, prompt in enumerate(_prompts(rng, 5000)):
        closes = (k + 1) % 10 == 0
        power = abs(prompt) ** 2
        if k % 3 == 0:  # the power window alone, as on a pilot's epochs after its sync
            want = reference.fade_window(prompt, closes)
            assert wrapped.fade_window(prompt, closes) is want is None
            assert tracking.fade_window(direct, power, closes) is None
        else:
            want = reference.update(prompt, closes)
            assert bits(*wrapped.update(prompt, closes)) == bits(*want), k
            got = tracking.costas_update(direct, prompt.real, prompt.imag, power, closes)
            assert bits(*got) == bits(*want), k
            seen.add((reference.fading, prompt.real == 0.0))
        assert state(wrapped) == state(reference) == state(direct), k
    assert seen == {(False, False), (False, True), (True, False), (True, True)}
    assert reference.phase_acc != 0.0 and reference.fade_ref > 0.0


def test_fll_update_is_the_pull_in_s_arithmetic():
    # against the pull-in as the tracker had it inline: the dot and the cross product of two
    # consecutive sums, the Doppler moved back by four bandwidths times their angle, and
    # nothing moved where the two are at a right angle
    rng = np.random.default_rng(2)
    sums = _prompts(rng, 4001)
    fd_inline = fd = 3.0
    updates = 0
    for acc, prev in zip(sums[1:], sums[:-1], strict=True):
        b = (5.0, 2.0)[updates % 2]
        dot = acc.real * prev.real + acc.imag * prev.imag
        cross = acc.real * prev.imag - acc.imag * prev.real
        error_inline = np.nan
        if dot != 0.0:
            angle = atan(cross / dot)
            error_inline = angle / (2.0 * pi)
            fd_inline -= b / 0.25 * angle / (2.0 * pi)
            updates += 1
        increment, error = tracking.fll_update(acc.real, acc.imag, prev.real, prev.imag, b)
        fd += increment
        assert bits(fd, error) == bits(fd_inline, error_inline)
        assert dot != 0.0 or bits(increment) == bits(0.0)
    assert 3000 < updates < 4000  # both sides of the zero dot were met


def _updates(stages):
    """The epochs of a pull-in that move the Doppler, each with (bandwidth, epochs a sum):
    prompts that turn a hundredth of a cycle an epoch are put through the schedule, so the
    discriminator reads minus a hundredth of a cycle for each epoch of a sum."""
    pull_in = tracking.PullIn(stages)
    out = {}
    for epoch in range(1, stages[-1][0] + 1):
        z = cmath.exp(2j * pi * 0.01 * epoch)
        increment, error = pull_in.step(epoch, z.real, z.imag)
        if not isnan(error):
            out[epoch] = (round(-increment / error / 4.0, 9), round(-error / 0.01, 9))
        else:
            assert bits(increment) == bits(0.0)
    return out


def test_the_three_schedules_are_stated_once():
    # (last epoch, bandwidth, epochs a sum, whether the differences start afresh)
    assert tracking.L1_PULL_IN == ((300, 5.0, 2, True), (1000, 2.0, 5, True))
    assert tracking.PILOT_PULL_IN == ((500, 5.0, 1, True), (1000, 2.0, 1, True))
    assert tracking.MODEL_L1_PULL_IN == ((499, 5.0, 1, False), (1000, 2.0, 1, False))
    assert tracking.SEC_SEARCH_FROM == 1500

    # this receiver's L1: sums of 2 to epoch 300, the first of them without a predecessor;
    # sums of 5 from 301, started afresh, so 305 completes the first and 310 moves first
    l1 = _updates(tracking.L1_PULL_IN)
    assert sorted(l1) == [*range(4, 301, 2), *range(310, 1001, 5)]
    assert {l1[e] for e in range(4, 301, 2)} == {(5.0, 2.0)}
    assert {l1[e] for e in range(310, 1001, 5)} == {(2.0, 5.0)}

    # a pilot before its sync: single epochs, 500 the last at 5 Hz, 501 moving nothing
    pilot = _updates(tracking.PILOT_PULL_IN)
    assert sorted(pilot) == [*range(2, 501), *range(502, 1001)]
    assert {pilot[e] for e in range(2, 501)} == {(5.0, 1.0)}
    assert {pilot[e] for e in range(502, 1001)} == {(2.0, 1.0)}

    # the hardware channel's L1 loop: single epochs, 2 Hz from epoch 500 on, and 500 takes
    # its difference against 499
    model = _updates(tracking.MODEL_L1_PULL_IN)
    assert sorted(model) == [*range(2, 1001)]
    assert {model[e] for e in range(2, 500)} == {(5.0, 1.0)}
    assert {model[e] for e in range(500, 1001)} == {(2.0, 1.0)}


def test_a_schedule_of_three_stages_takes_each_in_turn():
    # none of the three schedules has more than two stages: a third follows the second, and
    # the pull-in ends with it
    stages = ((4, 5.0, 1, False), (8, 2.0, 1, False), (12, 1.0, 1, False))
    assert tracking.PullIn(stages).last == 12
    moved = _updates(stages)
    assert sorted(moved) == [*range(2, 13)]
    assert [moved[e][0] for e in range(2, 13)] == [5.0] * 3 + [2.0] * 4 + [1.0] * 4


def test_a_restarted_pull_in_begins_its_sums_and_differences_again():
    pull_in = tracking.PullIn(tracking.L1_PULL_IN)
    moved = []
    for epoch in range(1, 16):
        if epoch == 8:  # inside the sum of epochs 7 and 8
            pull_in.restart()
        z = cmath.exp(2j * pi * 0.01 * epoch)
        moved.append(pull_in.step(epoch, z.real, z.imag)[0] != 0.0)
    # 4 and 6 move; the restart drops epoch 7 and the sums before it: 8 and 9 make the
    # first new sum, 10 and 11 the second, which is the first with a predecessor
    assert [e for e, m in enumerate(moved, 1) if m] == [4, 6, 11, 13, 15]


def test_the_integer_schedules_equal_the_seconds():
    t = CA_PERIOD
    tables = ((tracking.L1_PULL_IN, FLL_STAGES), (tracking.PILOT_PULL_IN, PILOT_FLL_STAGES))
    for table, seconds in tables:
        ends = np.cumsum([round(s / t) for s, _, _ in seconds]).tolist()
        assert [last for last, *_ in table] == ends
        assert [(b, n) for _, b, n, _ in table] == [(b, n) for _, b, n in seconds]
    for epoch in range(1, 5001):
        in_pull_in = epoch * t <= T_FLL_PULLIN
        assert (epoch <= tracking.L1_PULL_IN[-1][0]) == in_pull_in
        assert (epoch <= tracking.PILOT_PULL_IN[-1][0]) == in_pull_in
        assert (epoch <= tracking.MODEL_L1_PULL_IN[-1][0]) == in_pull_in
        assert (epoch <= tracking.MODEL_L1_PULL_IN[0][0]) == (epoch * t < T_FLL_PULLIN / 2)
        assert (epoch >= tracking.SEC_SEARCH_FROM) == (epoch * t >= T_SEC_SYNC)


def test_a_window_s_lock_value_and_the_loss_rule():
    assert tracking.lock_value(30.0, 40.0) == (0.75, True)
    assert tracking.lock_value(0.0, 0.0) == (0.0, False)  # no power: no value
    bad = tracking.window_bad
    assert bad(CN0_LOST - 0.01, False, 1.0, True) and not bad(CN0_LOST, False, 0.0, True)
    assert bad(40.0, True, PLI_LOCKED - 0.01, True) and not bad(40.0, True, PLI_LOCKED, True)
    assert not bad(40.0, False, -1.0, True)  # the first window is the pull-in's
    assert not bad(40.0, True, 0.0, False)  # a window without power is not bad on phase
    assert bad(CN0_LOST - 0.01, True, 0.0, False)


class _Logged:
    """A source that lists what is read from it."""

    def __init__(self, source):
        self.source, self.fs, self.n_samples, self.reads = source, source.fs, source.n_samples, []

    def read(self, start, n):
        self.reads.append((start, n))
        return self.source.read(start, n)


def _scripted(monkeypatch, script):
    """Give the tracker correlator sums by script: `script(epoch, c)` changes the sums of an
    epoch, counted from one, in place (prompt, early, late, noise)."""
    correlate, calls = tracking.correlate, [0]

    def scripted(*args):
        c = correlate(*args)
        calls[0] += 1
        script(calls[0], c)
        return c

    monkeypatch.setattr(tracking, "correlate", scripted)


def _nothing(seconds):
    """Samples for a scripted track: the correlator's sums are replaced, so zeros do."""
    return ArraySamples(np.zeros(int(FS * seconds), dtype=np.complex64), FS)


def test_a_window_that_would_start_before_the_data_ends_the_track():
    # a seed that puts the first window a sample before the data: nothing is read, the track
    # has no epoch, and it is not a loss
    src = _Logged(_src(seconds=0.1))
    r = track_l1ca(src, 0.0, 7, -1 / FS, 1234.0, 45.0)
    assert src.reads == [] and r.locked and r.lost_at is None
    assert r.corr.shape == (0, 4) and r.corr.dtype == np.complex64
    for name in ("t", "code_offset", "doppler", "carrier_phase", "phase", "cn0", "phase_lock"):
        assert getattr(r, name).shape == (0,), name
    assert r.carrier_error.shape == r.code_error.shape == r.held.shape == (0,)
    # a start that rounds to the first sample is taken
    r = track_l1ca(src, 0.0, 7, -0.4 / FS, 1234.0, 45.0)
    assert src.reads[0] == (0, round(FS * CA_PERIOD)) and len(r.t) == len(src.reads) > 90


def test_a_rate_with_a_fraction_of_a_sample_a_millisecond():
    # 4000.2 samples a millisecond: every window is 4000 samples from the sample nearest the
    # code's start, so a window in five begins 4001 samples after the one before, and no read
    # leaves the data. What the loops make of the fifth of a sample left out each epoch is
    # not asserted
    fs, doppler = 4.0002e6, 1234.0
    x = synth_l1ca(7, fs, 0.0, doppler, 1000, int(fs * 0.5), 45.0, True)
    src = _Logged(ArraySamples(x, fs))
    r = track_l1ca(src, 0.0, 7, 1000 / fs, doppler, 45.0)
    starts = np.array([start for start, _ in src.reads])
    assert {n for _, n in src.reads} == {4000} and len(r.t) == len(starts) > 490
    assert starts[0] == 1000 and starts[-1] + 4000 <= len(x) < starts[-1] + 2 * 4000 + 2
    assert set(np.diff(starts).tolist()) == {4000, 4001}
    assert np.mean(np.diff(starts)) == pytest.approx(4000.2 * (1 - doppler / 1575.42e6), abs=0.01)
    assert np.array_equal(r.t, starts / fs)
    # the code's start, as the result documents it, is within half a sample of each window's
    off = (r.code_offset - r.t + CA_PERIOD / 2) % CA_PERIOD - CA_PERIOD / 2
    assert np.max(np.abs(off)) * fs <= 0.5 + 1e-6 and np.max(np.abs(off)) * fs > 0.45


@pytest.mark.parametrize(
    ("prompt", "raw"),
    [(1.0, 10.0), (0.5, 10.0), (1.02**0.5, 13.0103), (2.0**0.5, 30.0)],
)
def test_the_noise_tap_s_floor_holds_the_estimate(monkeypatch, prompt, raw):
    # a prompt power at or below the noise tap's reads as a hundredth of the noise, 10 dB-Hz
    # over a window of a second, however far below it is; above the floor it reads the
    # difference. The estimate moves halfway to each window's reading from the seed

    def script(epoch, c):
        c[:] = (prompt, 0.5, 0.5, 1.0)

    _scripted(monkeypatch, script)
    r = track_l1ca(_nothing(3.2), 0.0, 7, 0.0, 0.0, 44.0)
    want = [44.0]
    for _ in range(3):
        want.append(want[-1] + 0.5 * (raw - want[-1]))
    assert r.cn0[[0, 999, 1999, 2999]].tolist() == pytest.approx(want, abs=1e-4)
    # 27, 18.5 and 14.25 dB-Hz at the floor: the second and third windows are below the loss
    # rule's 25 and end the track; at 30 dB-Hz a window none is
    assert len(r.t) == (3000 if raw < CN0_LOST else 3200) and r.locked is (raw > CN0_LOST)


def test_the_l1_pull_in_s_updates_299_to_306(monkeypatch):
    # sums of two epochs to epoch 300 at 5 Hz, sums of five from 301 at 2 Hz and started
    # afresh. The sum of 299 and 300 stands an eighth of a cycle from the sum of 297 and 298:
    # epoch 300 moves the Doppler by 4 x 5 Hz x 1/8. The sum of 301 to 305 stands an eighth
    # of a cycle further and moves nothing, having no predecessor in its stage; the sum of
    # 306 to 310 another eighth, and epoch 310 moves the Doppler by 4 x 2 Hz x 1/8

    def script(epoch, c):
        c[:] = 0.5
        c[0] = 1 if epoch <= 298 else 1 + 1j if epoch <= 300 else 1j if epoch <= 305 else -1 + 1j

    _scripted(monkeypatch, script)
    r = track_l1ca(_nothing(0.4), 0.0, 7, 0.0, 0.0, 45.0)
    steps = np.diff(r.doppler)
    moved = np.flatnonzero(steps) + 2  # the epochs, counted from one, that moved the Doppler
    assert moved.tolist() == [300, 310]
    assert steps[[298, 308]].tolist() == pytest.approx([2.5, 1.0], abs=1e-12)
    # the discriminator is recorded where a sum has a predecessor: on every second epoch to
    # 300, then not before 310
    recorded = np.flatnonzero(np.isfinite(r.carrier_error[:320])) + 1
    assert recorded.tolist() == [*range(4, 301, 2), 310, 315, 320]
    assert r.carrier_error[[299, 309]].tolist() == pytest.approx([-0.125, -0.125], abs=1e-15)


def test_the_two_code_start_expressions_differ_where_known():
    # the start of an epoch's code from its window's time and its code offset, the half
    # period taken off before the window's time is added (the observations' form) and after
    # (the form a receiver that continues a track from one of its epochs uses). The two agree
    # to a few parts in 10^17 of a second, and where the start lies on a sample that is
    # enough to put the first sample at or after it one sample apart. On these 21 windows,
    # half a second apart at 24 MHz, each a sample past a period's start, it happens at four
    fs = 24e6
    apart = {}
    for n in range(1, 240_000_002, 12_000_000):
        t = n / fs
        offset = t % CA_PERIOD
        track = SimpleNamespace(t=np.array([t]), code_offset=np.array([offset]))
        before = float(code_starts(track)[0])
        after = t + (offset - t + 0.5 * CA_PERIOD) % CA_PERIOD
        after -= 0.5 * CA_PERIOD
        assert abs(before - after) * fs < 1e-6 and abs(before - t) * fs < 1e-6
        if ceil(before * fs) != ceil(after * fs):
            apart[n] = (ceil(before * fs) - n, ceil(after * fs) - n)
    assert apart == {
        12_000_001: (0, 1),
        72_000_001: (1, 0),
        84_000_001: (1, 0),
        96_000_001: (0, 1),
    }
