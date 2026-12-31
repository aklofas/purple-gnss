from fractions import Fraction
from math import cos, inf, nan, pi, sin
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import capture_file
from pyrx.acquisition import acquire_l1ca
from pyrx.codes import CA_CHIP_RATE, CA_PERIOD, gps_ca
from pyrx.samples import ArraySamples, SampleFile, read_samples
from pyrx.signals import L1_FREQ
from pyrx.synth import synth_l1ca
from pyrx.tracking import (
    MODEL_L1_PULL_IN,
    PLI_LOCKED,
    T_CN0,
    T_FLL_PULLIN,
    lock_value,
    track_l1ca,
)

from fpgamodel import stream
from fpgamodel.channel import Channel, Dump, nco_step
from fpgamodel.compare import start_phase
from fpgamodel.loop import Epoch, StepResult, Tracker, compare_with_pyrx, track_model
from fpgamodel.quantize import code_bits, to_sign_mag

FS, F_IF = 24e6, 6.0e6
FS_SYN, F_IF_SYN, DOPPLER_SYN = 5e6, 1.25e6, 1200.0
RECORDING = "L1_20211226_082401_24MHz_I.bin"
DURATION = 3.0
N_CN0 = round(T_CN0 / CA_PERIOD)


def test_tracker_steps_follow_doppler():
    t = Tracker(FS, F_IF, doppler=1000.0)
    carr, code = t.steps()
    assert carr == round((F_IF + 1000.0) / FS * 2**32)
    assert code == round(4 * CA_CHIP_RATE * (1 + 1000.0 / L1_FREQ) / FS * 2**32)


def test_an_update_returns_the_steps_of_the_doppler_it_just_set():
    # prompts that turn by 0.1 rad from each dump to the next: every update of the pull-in
    # after the first raises the Doppler by 5 Hz / 0.25 * 0.1 / 2 pi, about 0.32 Hz or 57
    # carrier step words at 24 MHz. The words an update returns hold its own correction
    turn = 0.1
    t = Tracker(FS, F_IF, doppler=0.0)
    carr = []
    for k in range(1, 5):
        prompt = 1000.0 * cos(k * turn), 1000.0 * sin(k * turn)
        returned = t.update(Dump(k, 0, 0, *prompt, 0, 0, 0)).steps
        assert returned == t.steps()
        carr.append(returned[0])
    per_dump = MODEL_L1_PULL_IN[0][1] / 0.25 * turn / (2.0 * pi)
    expected = [nco_step(F_IF + (k - 1) * per_dump, FS) for k in range(1, 5)]
    assert expected == [2**30, 2**30 + 57, 2**30 + 114, 2**30 + 171]
    assert max(abs(a - b) for a, b in zip(carr, expected, strict=True)) <= 1


class Scripted:
    """A tracker that returns the step words it was given, a pair per dump."""

    doppler = 0.0
    locked = True

    def __init__(self, words):
        self._words = iter(words)

    def update(self, dump):
        return StepResult(0, *next(self._words))


def test_steps_returned_at_a_dump_are_in_force_one_period_later():
    # a code of four chips: a period is 16 samples at the code step 2^32, 8 at 2^33 and 32
    # at 2^31. The words returned at dump k are written during period k + 1 and take effect
    # at its end, as the FPGA's staged step words do: period k + 2 is the first to run on
    # them. The dumps' sample counts say so for the code step, and the carrier phase latched
    # every four samples for the carrier step
    words = [(0x1000_0000, 1 << 33), (0x2000_0000, 1 << 31), (0x3000_0000, 1 << 32)]
    words += [(0, 1 << 32)] * 2
    ch = Channel(np.array([0]), code_len=4)
    ch.set_steps(0, 1 << 32)
    ch.enabled = True
    latched = []
    history = track_model(
        ch, Scripted(words), np.zeros(88, dtype=np.uint8), strobes=tuple(range(0, 88, 4)),
        latched=latched,
    )  # fmt: skip
    assert [e.sample for e in history] == [16, 32, 40, 72, 88]
    phase, expected = 0, []
    for first, last, step in ((0, 32, 0), (32, 40, 0x1000_0000), (40, 72, 0x2000_0000),
                              (72, 88, 0x3000_0000)):  # fmt: skip
        for _ in range(first, last, 4):
            expected.append(phase)
            phase = (phase + 4 * step) & 0xFFFF_FFFF
    assert expected[8:12] == [0, 0x4000_0000, 0x8000_0000, 0]
    assert [m.carr_phase for m in latched] == expected


def _synthetic(cn0, seed=0, duration=2.2, data_bits=True):
    """A data-modulated L1 C/A signal at 5 MHz (1.25 MHz IF), a low rate to keep the tests
    short; float samples for pyrx and 2-bit codes for the channel."""
    n = round(FS_SYN * duration)
    x = synth_l1ca(7, FS_SYN, F_IF_SYN, DOPPLER_SYN, 0, n, cn0, iq=False, seed=seed, data_bits=data_bits)
    return x, to_sign_mag(x.real)


def _track_synthetic(codes, doppler_seed, cn0_seed):
    ch = Channel(code_bits(gps_ca(7)))
    tracker = Tracker(FS_SYN, F_IF_SYN, doppler_seed, cn0_seed)
    ch.set_steps(*tracker.steps())
    ch.enabled = True
    track_model(ch, tracker, codes)
    return tracker


def test_channels_started_apart_read_one_carrier_phase_at_a_common_latch():
    # two channels locked to one signal: the second is enabled 123,457 samples after the
    # first, with 0.6 cycle loaded where the first had 0. At latches common to both, from
    # 1.6 s on, the carrier phase the README builds, MEAS_CARR_PHASE less the IF's phase
    # at MEAS_SAMPLE, is the same in both: within 0.04 cycle measured, held to 0.06, and
    # modulo half a cycle, which is all a loop on a signal with data bits knows. The phase
    # that subtracts each channel's loaded phase and counts from its own start is not: it
    # keeps the IF's phase at the start less the loaded phase, 0.25 - 0.6 cycle here
    _, codes = _synthetic(45.0)
    if_per_sample = Fraction(F_IF_SYN / FS_SYN)  # a quarter cycle, exact
    chip_rate = CA_CHIP_RATE * (1 + DOPPLER_SYN / L1_FREQ)
    strobes = tuple(range(8_000_000, 10_900_000, 50_000))
    from_zero, from_start = [], []
    for start, loaded in ((0, 0), (123_457, round(0.6 * 2**32))):
        ch = Channel(code_bits(gps_ca(7)))
        tracker = Tracker(FS_SYN, F_IF_SYN, DOPPLER_SYN + 30.0, skip_first=start != 0)
        ch.set_steps(*tracker.steps())
        chip_q, frac = start_phase(-start / FS_SYN, chip_rate)  # the code as it stands there
        ch.set_phase(loaded, frac, chip_q)
        ch.enabled = True
        latched = []
        track_model(
            ch, tracker, codes[start:], strobes=tuple(n - start for n in strobes), latched=latched
        )
        assert tracker.locked and tracker.phase_lock > 0.8 and len(latched) == len(strobes)
        phases = [Fraction(m.carr_phase, 2**32) for m in latched]
        # the model's count is the channel's own: MEAS_SAMPLE is that plus its start
        from_zero.append([p - if_per_sample * n for p, n in zip(phases, strobes, strict=True)])
        from_start.append(
            [p - Fraction(loaded, 2**32) - if_per_sample * m.sample
             for p, m in zip(phases, latched, strict=True)]
        )  # fmt: skip

    def apart(a, b):
        """a - b in cycles, within a quarter cycle of a multiple of half a cycle."""
        return [float((x - y + Fraction(1, 4)) % Fraction(1, 2)) - 0.25 for x, y in zip(a, b, strict=True)]

    assert max(abs(d) for d in apart(*from_zero)) < 0.06
    own = apart(*from_start)
    assert max(abs(d + 0.15) for d in own) < 0.06  # 0.6 - 0.25 = 0.35, half a cycle from -0.15


def _mirror(ref, tracker):
    """Feed pyrx's correlator sums to the tracker epoch by epoch. At the handover the tracker's
    Doppler is set to pyrx's, so from there on the two run the same arithmetic on the same
    numbers (the pull-ins differ by design and leave the absolute Dopplers apart, which would
    round the last addition differently). Returns the tracker's Doppler per epoch and whether
    its integrator was held."""
    n_pullin = round(T_FLL_PULLIN / CA_PERIOD)
    dopplers, held = [], []
    for k in range(len(ref.t)):
        if k == n_pullin:
            tracker.doppler = float(ref.doppler[k - 1])
        prompt, early, late = ref.corr[k][:3]
        sums = (early.real, early.imag, prompt.real, prompt.imag, late.real, late.imag)
        tracker.update(Dump(k + 1, *sums, 0))
        dopplers.append(tracker.doppler)
        held.append(tracker.fading)
    return np.array(dopplers), np.array(held)


def test_tracker_matches_pyrx_on_its_correlator_outputs():
    # fed pyrx's own prompt, early and late sums epoch by epoch, the tracker's Costas loop
    # must reproduce pyrx's Doppler bit for bit from the FLL-to-PLL handover on (the same
    # arithmetic on the same sums), and its C/N0 estimate, built without pyrx's noise tap,
    # must agree with pyrx's to the dB
    x, _ = _synthetic(40.0)
    ref = track_l1ca(ArraySamples(x, FS_SYN), F_IF_SYN, 7, 0.0, DOPPLER_SYN + 5.0, 45.0)
    assert ref.locked and len(ref.t) >= 2000
    tracker = Tracker(FS_SYN, F_IF_SYN, DOPPLER_SYN + 5.0, 45.0)
    ours, held = _mirror(ref, tracker)
    n_pullin = round(T_FLL_PULLIN / CA_PERIOD)
    np.testing.assert_array_equal(ours[n_pullin:], ref.doppler[n_pullin:])
    assert not held.any()
    assert abs(tracker.cn0 - ref.cn0[-1]) < 1.0
    assert tracker.locked


def test_tracker_holds_the_integrator_like_pyrx_through_a_fade():
    # the same prompts through a 10 dB fade: the hold must decide on the same sums and epochs as
    # pyrx, else the Dopplers diverge from the first held epoch; and it must actually engage,
    # inside the fade and almost nowhere else (measured 650 of the fade's 2000 epochs, 10 of
    # the 10 000 outside it, the first window after the handover)
    fs, n = FS_SYN, int(FS_SYN * 12.0)
    noisy = synth_l1ca(7, fs, F_IF_SYN, DOPPLER_SYN, 0, n, 36.0, False, seed=0, data_bits=True)
    clean = synth_l1ca(7, fs, F_IF_SYN, DOPPLER_SYN, 0, n, 200.0, False, seed=0, data_bits=True)
    k = np.arange(n) / fs
    x = noisy - clean * (1.0 - 10 ** (-10.0 / 20.0)) * ((k >= 8.0) & (k < 10.0))
    ref = track_l1ca(ArraySamples(x, fs), F_IF_SYN, 7, 0.0, DOPPLER_SYN + 5.0, 36.0)
    assert ref.locked
    tracker = Tracker(fs, F_IF_SYN, DOPPLER_SYN + 5.0, 36.0)
    ours, held = _mirror(ref, tracker)
    n_pullin = round(T_FLL_PULLIN / CA_PERIOD)
    np.testing.assert_array_equal(ours[n_pullin:], ref.doppler[n_pullin:])
    fade = (ref.t >= 8.0) & (ref.t < 10.0)
    assert held[fade].sum() > 400
    assert held[~fade].sum() < 50


def _steady(k, ip=1000, ie=0, il=0):
    return Dump(k, ie, 0, ip, 0, il, 0, 0)


def _through_pull_in(tracker):
    """Feed the pull-in with a steady in-phase prompt; returns the last epoch fed."""
    n = round(T_FLL_PULLIN / CA_PERIOD)
    for k in range(1, n + 1):
        tracker.update(_steady(k))
    return n


def test_an_empty_early_late_window_applies_no_dll_offset():
    # pyrx moves nothing when a 10 ms window has no early or late power; the tracker must
    # not keep applying the previous window's rate offset through it
    tracker = Tracker(FS_SYN, F_IF_SYN, 0.0)
    k = _through_pull_in(tracker)
    for _ in range(10):  # an early-heavy window moves the rate
        k += 1
        tracker.update(_steady(k, ie=300, il=100))
    assert tracker.rate_offset > 0.0
    for _ in range(10):
        k += 1
        tracker.update(_steady(k))
    assert tracker.rate_offset == 0.0


def test_tracker_rejects_a_dump_out_of_sequence():
    # the schedules count epochs and the FLL differences consecutive prompts, so a missed,
    # repeated or reordered dump is an error for the caller to handle (the firmware ends the
    # segment and re-acquires); the first dump may carry any epoch
    tracker = Tracker(FS_SYN, F_IF_SYN, 0.0, skip_first=True)
    tracker.update(_steady(7))
    tracker.update(_steady(8))
    for bad in (8, 10, 7):
        with pytest.raises(ValueError, match="dump epoch"):
            tracker.update(_steady(bad))
    tracker.update(_steady(9))


def test_fade_window_closes_on_schedule_through_a_zero_in_phase_dump():
    # an integer dump with ip == 0 skips the Costas update only: the 10 ms power window still
    # closes on schedule, as pyrx's does, so the reference is seeded and a later window of
    # low power reads as a fade
    tracker = Tracker(FS_SYN, F_IF_SYN, 0.0)
    k = _through_pull_in(tracker)
    for _ in range(9):
        k += 1
        tracker.update(_steady(k))
    k += 1
    tracker.update(Dump(k, 0, 0, 0, 50, 0, 0, 0))  # closes the first window
    assert not tracker.fading
    for _ in range(10):
        k += 1
        tracker.update(Dump(k, 0, 0, 0, 50, 0, 0, 0))
    assert tracker.fading


@pytest.mark.parametrize("cn0", [35.0, 40.0, 45.0])
def test_cn0_estimate_holds_lock_through_data_bits(cn0):
    # seeded 5 Hz and 5 dB off, through pull-in and data bits: the estimate settles within
    # 1.5 dB of the truth and lock is never declared lost
    _, codes = _synthetic(cn0)
    tracker = _track_synthetic(codes, DOPPLER_SYN + 5.0, cn0 + 5.0)
    assert tracker.locked
    assert abs(tracker.cn0 - cn0) < 1.5, tracker.cn0


def test_noise_alone_loses_lock_two_windows_after_pull_in():
    # 5 dB-Hz: the signal is 25 dB under the noise in a 1 ms sum
    _, codes = _synthetic(5.0, duration=3.2)
    ch = Channel(code_bits(gps_ca(7)))
    tracker = Tracker(FS_SYN, F_IF_SYN, DOPPLER_SYN, 45.0)
    ch.set_steps(*tracker.steps())
    ch.enabled = True
    history = track_model(ch, tracker, codes)
    assert not tracker.locked
    assert tracker.cn0 < 25.0 and abs(tracker.phase_lock) < PLI_LOCKED
    # the seed keeps the smoothed estimate above the threshold through the pull-in window
    assert len(history) == 3 * N_CN0


def test_phase_lock_indicator_is_pyrx_window_for_window():
    # on pyrx's own prompts the indicator is pyrx's function of the same two sums in the same
    # order, in every window, the pull-in's included. The power is I*I + Q*Q here; pyrx
    # squares the prompt's magnitude, and its indicator differs in the last places
    x, _ = _synthetic(40.0, duration=4.2)
    ref = track_l1ca(ArraySamples(x, FS_SYN), F_IF_SYN, 7, 0.0, DOPPLER_SYN + 5.0, 45.0)
    tracker = Tracker(FS_SYN, F_IF_SYN, DOPPLER_SYN + 5.0, 45.0)
    assert np.isnan(tracker.phase_lock)
    windows = []
    sum_d = power = 0.0
    for k in range(len(ref.t)):
        prompt, early, late = ref.corr[k][:3]
        tracker.update(Dump(k + 1, early.real, early.imag, prompt.real, prompt.imag, late.real, late.imag, 0))
        re, im = float(prompt.real), float(prompt.imag)
        sum_d += re * re - im * im
        power += re * re + im * im
        if (k + 1) % N_CN0 == 0:
            windows.append(tracker.phase_lock)
            assert tracker.phase_lock == lock_value(sum_d, power)[0]
            assert tracker.phase_lock == pytest.approx(ref.phase_lock[k], abs=1e-12)
            sum_d = power = 0.0
    assert len(windows) == 4 and min(windows[1:]) > 0.8
    assert tracker.locked


def _spinning(k):
    """A prompt of full power rotating 0.3 cycle per epoch: C/N0 reads high, I^2 - Q^2
    averages to zero."""
    p = 1000.0 * np.exp(2j * np.pi * 0.3 * k)
    return Dump(k, 0, 0, round(p.real), round(p.imag), 0, 0, 0)


def _window(tracker, k, dump):
    """Feed one C/N0 window of `dump(k)`; returns the last epoch fed."""
    for _ in range(N_CN0):
        k += 1
        tracker.update(dump(k))
    return k


def test_a_spinning_carrier_at_full_cn0_is_lost_after_two_windows():
    tracker = Tracker(FS_SYN, F_IF_SYN, 0.0)
    k = _through_pull_in(tracker)
    k = _window(tracker, k, _spinning)
    assert tracker.locked and abs(tracker.phase_lock) < PLI_LOCKED
    _window(tracker, k, _spinning)
    assert not tracker.locked
    assert tracker.cn0 > 40.0  # the C/N0 rule alone would have kept it


def test_one_bad_window_is_not_a_loss():
    tracker = Tracker(FS_SYN, F_IF_SYN, 0.0)
    k = _through_pull_in(tracker)
    for dump in (_spinning, _steady, _spinning, _steady):
        k = _window(tracker, k, dump)
        assert tracker.locked
    assert tracker.phase_lock == 1.0


def test_the_pull_in_window_is_judged_on_cn0_alone():
    # the carrier spins by design while the FLL pulls in, so the indicator does not count there
    tracker = Tracker(FS_SYN, F_IF_SYN, 0.0)
    k = _window(tracker, 0, _spinning)
    k = _window(tracker, k, _spinning)
    assert tracker.locked  # one bad window so far
    _window(tracker, k, _spinning)
    assert not tracker.locked
    # a C/N0 below the threshold does count there, as in pyrx: noiseless dumps leave the
    # estimate at its seed, so the pull-in window and the next are both bad
    tracker = Tracker(FS_SYN, F_IF_SYN, 0.0, cn0=4.0)
    k = _window(tracker, 0, _steady)
    assert tracker.locked
    _window(tracker, k, _steady)
    assert not tracker.locked and tracker.phase_lock == 1.0


def test_the_exempt_window_is_pyrx_first_cn0_window_whatever_the_pull_in_lasts(monkeypatch):
    # pyrx exempts the first C/N0 window; a pull-in shorter than that window must not make
    # the model judge it
    half = round(T_CN0 / CA_PERIOD) // 2
    short = ((half // 2 - 1, 5.0, 1, False), (half, 2.0, 1, False))
    monkeypatch.setattr("fpgamodel.loop.MODEL_L1_PULL_IN", short)
    tracker = Tracker(FS_SYN, F_IF_SYN, 0.0)
    k = _window(tracker, 0, _spinning)
    _window(tracker, k, _spinning)
    assert tracker.locked  # one bad window so far


def test_track_model_rejects_a_disabled_channel():
    ch = Channel(code_bits(gps_ca(7)))
    tracker = Tracker(FS_SYN, F_IF_SYN, 0.0)
    with pytest.raises(ValueError):
        track_model(ch, tracker, np.zeros(1000, dtype=np.uint8))
    ch.enabled = True
    with pytest.raises(ValueError):
        track_model(ch, tracker, np.zeros(1000, dtype=np.uint8), block=0)


def test_track_model_refuses_dumps_of_several_periods():
    # the loops step 1 ms per dump: an integration length above one is refused, at the start
    # and when a length written while the channel runs takes effect at its first dump
    codes = np.zeros(20_000, dtype=np.uint8)
    for when in ("before", "running"):
        ch = Channel(code_bits(gps_ca(7)))
        tracker = Tracker(FS_SYN, F_IF_SYN, 0.0)
        ch.set_steps(*tracker.steps())
        if when == "before":
            ch.set_integ(20)
        ch.enabled = True
        if when == "running":
            ch.set_integ(2)
        with pytest.raises(ValueError, match="one per dump"):
            track_model(ch, tracker, codes)
        # stopped before any sample, or at the first dump: one period at 5 Msps
        assert ch.sample_count == (0 if when == "before" else 5001)


def test_track_model_refuses_a_channel_that_carries_a_period():
    # a channel that ran at two periods per dump, was disabled with one period counted and
    # is then given one period per dump: its next dump would hold two periods, and the
    # loops would take it for one. Refused, until the integration is started again
    codes = np.zeros(12_000, dtype=np.uint8)
    for restarted in (False, True):
        ch = Channel(code_bits(gps_ca(7)))
        tracker = Tracker(FS_SYN, F_IF_SYN, 0.0)
        ch.set_steps(*tracker.steps())
        ch.set_integ(2)
        ch.enabled = True
        assert ch.run(codes[:6000]) == []  # one period of 5 000 samples and a part
        ch.enabled = False
        ch.set_integ(1)
        if restarted:
            ch.restart()
        ch.enabled = True
        if restarted:
            history = track_model(ch, tracker, codes)
            assert history[0].sample == 6000 + 4001  # the rest of the period under way
        else:
            with pytest.raises(ValueError, match="carries"):
                track_model(ch, tracker, codes)
            assert ch.sample_count == 6000


@pytest.mark.needs_captures(RECORDING)
def test_model_loop_tracks_like_pyrx(captures):
    path = capture_file(captures, RECORDING)
    head = read_samples(path, FS, iq=False, duration=0.01)
    results = [acquire_l1ca(head, FS, F_IF, prn) for prn in range(1, 33)]
    best = max(results, key=lambda a: a.cn0 if a.detected else -1.0)
    assert best.detected

    x = read_samples(path, FS, iq=False, duration=DURATION).real
    codes = to_sign_mag(x)
    chip_rate = CA_CHIP_RATE * (1 + best.doppler / L1_FREQ)
    chip_q, frac = start_phase(best.code_offset, chip_rate)
    ch = Channel(code_bits(gps_ca(best.prn)))
    tracker = Tracker(FS, F_IF, best.doppler, best.cn0, skip_first=True)  # starts mid-period
    ch.set_steps(*tracker.steps())
    ch.set_phase(0, frac, chip_q)
    ch.enabled = True
    history = track_model(ch, tracker, codes)
    assert tracker.locked
    assert len(history) >= 2990

    ref = track_l1ca(SampleFile(path, FS, iq=False), F_IF, best.prn, best.code_offset,
                     best.doppler, best.cn0, duration=DURATION)
    assert ref.locked
    # from 2 s: the pull-ins differ by design (pyrx's runs on coherent sums, the tracker keeps
    # the 1 ms two-stage one) and the two loops enter the FLL-to-PLL handover at 1 s from
    # different carrier phases (pyrx starts its NCO at the IF phase of its first window, the
    # channel's ran from sample 0), so the first second after it is a transient
    # the last dump ends the samples: pyrx has no window that starts there
    dopp_rms, code_max_chips = compare_with_pyrx(history[:-1], ref, FS, t_from=2.0)
    print(f"PRN {best.prn}: Doppler RMS {dopp_rms:.3f} Hz, code max {code_max_chips:.4f} chips")
    # measured 0.072 Hz and 0.0005 chips with the third-order loop (0.067 Hz and 0.0006 chips
    # with the second-order one); a PLL gain of x2 gives 0.20 Hz, of x0.5 0.10 Hz,
    # an FLL gain of x2 0.10 Hz, a DLL gain of x2 0.0015 chips and a dead DLL 0.0057 chips
    assert dopp_rms < 0.1
    assert code_max_chips < 0.001
    assert abs(tracker.cn0 - ref.cn0[-1]) < 2.0


def test_comparison_with_pyrx_needs_a_window_for_every_dump():
    # 50 windows of 1 ms and a dump at each window's start: all are compared. A dump past
    # the reference's last window, one before its second, or two at one window would leave
    # part of the run out of the figures, and is an error instead
    t = np.arange(50) * CA_PERIOD
    ref = SimpleNamespace(t=t, code_offset=np.zeros(50), doppler=np.zeros(50))
    per_window = round(CA_PERIOD * FS)
    history = [Epoch(k * per_window, 0.0, 0.0) for k in range(1, 50)]
    for t_from in (0.0, 0.020):
        dopp_rms, code_max_chips = compare_with_pyrx(history, ref, FS, t_from)
        assert dopp_rms == 0.0 and code_max_chips < 1e-9
    for extra in (Epoch(50 * per_window, 0.0, 0.0), Epoch(0, 0.0, 0.0), history[20]):
        with pytest.raises(ValueError, match="no pyrx window of its own"):
            compare_with_pyrx([*history, extra], ref, FS, t_from=0.0)
    # a dump missing from the run, or two exchanged: the figures would be the whole run's
    missing = history[:10] + history[11:]
    exchanged = [*history[:10], history[11], history[10], *history[12:]]
    for broken in (missing, exchanged, history[::-1]):
        for t_from in (0.0, 0.005):
            with pytest.raises(ValueError, match="follow"):
                compare_with_pyrx(broken, ref, FS, t_from)
    assert compare_with_pyrx(missing, ref, FS, t_from=0.012)[0] == 0.0  # after the gap


@pytest.mark.filterwarnings("ignore:invalid value:RuntimeWarning")
def test_comparison_with_pyrx_refuses_a_figure_that_is_no_number():
    # a code start, a Doppler or a time that is no number, in a window that is compared,
    # would leave the largest difference the one of the windows before it
    t = np.arange(50) * CA_PERIOD
    per_window = round(CA_PERIOD * FS)
    history = [Epoch(k * per_window, 0.0, 0.0) for k in range(1, 50)]

    def ref(**changes):
        r = SimpleNamespace(t=t.copy(), code_offset=np.zeros(50), doppler=np.zeros(50))
        for name, (at, value) in changes.items():
            getattr(r, name)[at] = value
        return r

    for bad in (nan, inf):
        for changes in ({"code_offset": (2, bad)}, {"code_offset": (49, bad)}, {"doppler": (30, bad)},
                        {"t": (7, nan)}):  # fmt: skip
            with pytest.raises(ValueError, match="no number"):
                compare_with_pyrx(history, ref(**changes), FS, 0.0)
        with pytest.raises(ValueError, match="no number"):
            compare_with_pyrx([*history[:20], Epoch(21 * per_window, bad, 0.0), *history[21:]], ref(), FS, 0.0)
        # outside what is compared it is nobody's figure
        assert compare_with_pyrx(history, ref(code_offset=(2, bad)), FS, 0.005)[1] < 1e-9
    # the Doppler pyrx set after its last window is no window's
    dopp_rms, code_max_chips = compare_with_pyrx(history, ref(doppler=(49, nan)), FS, 0.0)
    assert dopp_rms == 0.0 and code_max_chips < 1e-9
    # a reference of one window has no window for a dump, and says so
    one = SimpleNamespace(t=t[1:2], code_offset=np.zeros(1), doppler=np.zeros(1))
    with pytest.raises(ValueError, match="no pyrx window of its own"):
        compare_with_pyrx(history[:1], one, FS, 0.0)


def test_comparison_with_pyrx_tells_a_shifted_run_and_keeps_small_residuals():
    # every window with a Doppler of its own: a run one whole window off still has a window
    # for every dump, and its figure says so (each Doppler against its neighbor's)
    t = np.arange(50) * CA_PERIOD
    ref = SimpleNamespace(t=t, code_offset=np.zeros(50), doppler=np.arange(50.0))
    per_window = round(CA_PERIOD * FS)
    history = [Epoch(k * per_window, k - 1.0, 0.0) for k in range(1, 49)]
    dopp_rms, code_max_chips = compare_with_pyrx(history, ref, FS, 0.0)
    assert dopp_rms == 0.0 and code_max_chips < 1e-9
    shifted = [Epoch(e.sample + per_window, e.doppler, 0.0) for e in history]
    dopp_rms, code_max_chips = compare_with_pyrx(shifted, ref, FS, 0.0)
    assert dopp_rms == 1.0 and code_max_chips < 1e-9
    # half a window off, a dump's code starts half a period from the reference's
    half = [Epoch(e.sample + per_window // 2 - 1, e.doppler, 0.0) for e in history]
    assert compare_with_pyrx(half, ref, FS, 0.0)[1] > 511.0
    # a reference start a little before or a little after the dump's: the difference is the
    # little, on either side of the period's wrap, and never a period
    for residual in (1e-9, -1e-9):
        ref = SimpleNamespace(t=t, code_offset=np.full(50, residual), doppler=np.arange(50.0))
        code_max_chips = compare_with_pyrx(history, ref, FS, 0.0)[1]
        assert code_max_chips == pytest.approx(1e-9 * CA_CHIP_RATE, rel=1e-3)


def test_comparison_with_pyrx_takes_a_stream_s_records():
    # the records of a stream hold what an Epoch holds: the sample count, the Doppler and
    # the code phase as its two fields
    rng = np.random.default_rng(5)
    t = np.arange(50) * CA_PERIOD
    ref = SimpleNamespace(t=t, code_offset=np.zeros(50), doppler=rng.normal(0, 1, 50))
    per_window = round(CA_PERIOD * FS)
    records = np.zeros(49, dtype=stream.RECORD_V2)
    records["sample"] = np.arange(1, 50) * per_window
    records["doppler"] = rng.normal(0, 1, 49)
    records["chip_q"] = rng.integers(0, 4, 49)
    records["code_frac"] = rng.integers(0, 2**32, 49)
    history = [
        Epoch(int(r["sample"]), float(r["doppler"]), int(r["chip_q"]) + int(r["code_frac"]) / 2**32)
        for r in records
    ]
    for t_from in (0.0, 0.020):
        got = compare_with_pyrx(records, ref, FS, t_from)
        assert got == compare_with_pyrx(history, ref, FS, t_from) and got[0] > 0.5 and got[1] > 0.1


def test_track_model_does_not_depend_on_block_size():
    # a block may end anywhere in a period (3 000 samples at an 8 000-sample period) or hold
    # several (50 000); the feedback after each dump must still apply before the next sample
    fs, f_if, doppler = 8e6, 2e6, 1200.0
    codes = to_sign_mag(synth_l1ca(7, fs, f_if, doppler, 0, 400_000, 45.0, iq=False).real)
    runs = []
    for block in (12_000, 3_000, 50_000):
        ch = Channel(code_bits(gps_ca(7)))
        tracker = Tracker(fs, f_if, doppler + 40.0)  # start 40 Hz off so the loop has to move
        ch.set_steps(*tracker.steps())
        ch.enabled = True
        runs.append(track_model(ch, tracker, codes, block=block))
    assert len(runs[0]) == 50
    assert runs[0] == runs[1] == runs[2]


def test_track_model_latches_before_the_strobed_samples():
    # a strobe on sample n latches the channel's state after exactly n samples, wherever
    # the blocks end and on either side of a dump, and the loop runs as it does without
    fs, f_if, doppler = 8e6, 2e6, 1200.0
    codes = to_sign_mag(synth_l1ca(7, fs, f_if, doppler, 0, 200_000, 45.0, iq=False).real)

    def run(n=None, block=12_000, **kwargs):
        ch = Channel(code_bits(gps_ca(7)))
        tracker = Tracker(fs, f_if, doppler + 40.0)
        ch.set_steps(*tracker.steps())
        ch.enabled = True
        return ch, track_model(ch, tracker, codes[:n], block=block, **kwargs)

    plain = run()[1]
    dump = plain[3].sample  # samples up to and including the dump's last
    strobes = (0, dump - 1, dump, dump + 1, 100_000, 199_999)
    for block in (12_000, 3_000, 50_000):
        latched = []
        assert run(block=block, strobes=strobes, latched=latched)[1] == plain
        assert [m.sample for m in latched] == list(strobes)
        for n, m in zip(strobes, latched, strict=True):
            assert m == run(n)[0].measurement(), (block, n)
    latched = []
    run(strobes=(200_000, 300_000), latched=latched)  # no sample to latch before
    assert latched == []
    with pytest.raises(ValueError, match="no list"):
        run(strobes=(5,))
    for bad in ((9, 5), (-1, 5)):
        with pytest.raises(ValueError, match="ascending"):
            run(strobes=bad, latched=[])
