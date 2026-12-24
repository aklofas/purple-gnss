"""The steady-state pilot loop against pyrx's pilot tracker on the L5 band recording."""

import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import capture_file
from pyrx.acquisition import acquire_signal
from pyrx.codes import CA_PERIOD
from pyrx.samples import SampleFile, read_samples
from pyrx.signalspec import E5A, L5
from pyrx.tracking import T_PILOT_COH, lock_value, track

from fpgamodel.channel import Channel, Dump, code_step, nco_step
from fpgamodel.loop import (
    EV_COAST,
    EV_SUM,
    EV_SYMBOL,
    Epoch,
    PilotTracker,
    StepResult,
    channel_start,
    code_start_time,
    compare_with_pyrx,
    pilot_seed,
    track_model,
)
from fpgamodel.quantize import code_bits, to_iq_sign

FS = 24e6
RECORDING = "L5_20211226_082401_24MHz_IQ.bin"  # zero IF
# the secondary codes are found 1.5 s in; the loop comparison starts 2 s after that, where
# the loop's rate estimate has settled, and lasts 3 s
TRACK = 6.6  # s
SEED_AFTER_SYNC = 2000  # epochs
LOOP_SECONDS = 3.0
N_COH = round(T_PILOT_COH / CA_PERIOD)
# measured Doppler RMS (Hz) and largest code difference (chips) of the loop on the channel's
# dumps against pyrx's track, and the bounds they are held to (1.5 times the measurement)
MEASURED = {"L5": (0.0408, 0.00100), "E5A": (0.0683, 0.00169)}

_refs = {}


def _ref(captures, spec, prn):
    """pyrx's track of one satellite of the recording, made once for the whole file."""
    if spec.name not in _refs:
        path = capture_file(captures, RECORDING)
        acq = acquire_signal(read_samples(path, FS, True, 0.0, 0.020), FS, 0.0, spec, prn)
        assert acq.detected
        source = SampleFile(path, FS, True)
        ref = track(source, 0.0, spec, prn, acq.code_offset, acq.doppler, acq.cn0, duration=TRACK)
        assert ref.locked and ref.sec_sync is not None
        _refs[spec.name] = ref
    return _refs[spec.name]


def _pyrx_dump(ref, k):
    prompt, early, late = ref.corr[k][:3]
    return Dump(k + 1, early.real, early.imag, prompt.real, prompt.imag, late.real, late.imag, 0)


@pytest.mark.parametrize("spec, prn", [(L5, 18), (E5A, 8)])
@pytest.mark.parametrize("after_sync", [2000, 2007, 2013])
@pytest.mark.needs_captures(RECORDING)
def test_pilot_tracker_matches_pyrx_from_any_seed_epoch(captures, spec, prn, after_sync):
    # fed pyrx's own prompt, early and late sums from the seed epoch on, the tracker is pyrx's
    # arithmetic on pyrx's numbers: the same Doppler to the bit on every epoch, wherever the
    # seed falls in a 20 ms sum and in a 10 ms window
    ref = _ref(captures, spec, prn)
    k0 = ref.sec_sync + after_sync
    tracker = PilotTracker(spec, prn, FS, 0.0, seed=pilot_seed(ref, spec, prn, k0))
    assert tracker.epoch == k0 and tracker.doppler == ref.doppler[k0 - 1]
    ours, coasted = [], []
    for k in range(k0, len(ref.t)):
        tracker.update(_pyrx_dump(ref, k))
        ours.append(tracker.doppler)
        coasted.append(tracker.coasting)
    np.testing.assert_array_equal(ours, ref.doppler[k0:])
    completes = (np.arange(k0, len(ref.t)) - ref.sec_sync) % N_COH == 0
    assert completes.sum() >= 150
    np.testing.assert_array_equal(np.array(coasted)[completes], ref.held[k0:][completes])
    assert tracker.locked and tracker.epoch == len(ref.t)


@pytest.mark.needs_captures(RECORDING)
def test_pilot_tracker_continues_the_partial_sums_of_the_seed(captures):
    # a seed that restarted the 20 ms sum or the 10 ms windows at the seed epoch would leave
    # the Doppler apart from the first completed sum on: the seed carries what pyrx had summed
    ref = _ref(captures, L5, 18)
    k0 = ref.sec_sync + 2007
    seed = pilot_seed(ref, L5, 18, k0)
    assert (seed.coh_n, seed.epoch) == (6, k0)  # the sums count from the epoch after the sync
    assert seed.coh_pow > 0.0 and abs(seed.coh_acc) > 0.0
    assert seed.sum_e > 0.0 and seed.sum_l > 0.0 and seed.carrier.fade_sum > 0.0
    assert pilot_seed(ref, L5, 18, ref.sec_sync + 2001).coh_n == 0
    restarted = PilotTracker(L5, 18, FS, 0.0, seed=replace(seed, coh_acc=0j, coh_pow=0.0, coh_n=0))
    for k in range(k0, k0 + 40):
        restarted.update(_pyrx_dump(ref, k))
    assert restarted.doppler != ref.doppler[k0 + 39]


@pytest.mark.parametrize("spec, prn", [(L5, 18), (E5A, 8)])
@pytest.mark.needs_captures(RECORDING)
def test_seeds_at_different_epochs_continue_the_same_loop(captures, spec, prn):
    # a tracker seeded later holds what one seeded earlier has reached by then, the DLL's
    # window in progress and its rate offset included: on the same dumps the two then agree
    # on every epoch, wherever the later seed falls in a 10 ms window
    ref = _ref(captures, spec, prn)
    k0 = ref.sec_sync + 2000
    for later in (3, 7, 14):
        a = PilotTracker(spec, prn, FS, 0.0, seed=pilot_seed(ref, spec, prn, k0))
        for k in range(k0, k0 + later):
            a.update(_pyrx_dump(ref, k))
        b = PilotTracker(spec, prn, FS, 0.0, seed=pilot_seed(ref, spec, prn, k0 + later))
        assert b.rate_offset == a.rate_offset != 0.0
        offsets = set()
        for k in range(k0 + later, k0 + later + 60):
            ours = [a.update(_pyrx_dump(ref, k)), b.update(_pyrx_dump(ref, k))]
            if k < k0 + later + spec.symbol_epochs:
                # the later loop gives no data symbol it did not see whole
                ours = [replace(r, events=r.events & ~EV_SYMBOL, symbol=0.0) for r in ours]
            assert ours[0] == ours[1]
            assert (a.doppler, a.rate_offset) == (b.doppler, b.rate_offset)
            offsets.add(a.rate_offset)
        assert len(offsets) >= 6  # the DLL moved the rate at each of its updates


@pytest.mark.needs_captures(RECORDING)
def test_a_window_the_tracker_did_not_see_whole_is_not_judged(captures):
    # the seed falls inside one of pyrx's 1 s C/N0 windows: at that window's end the tracker
    # holds only part of it and leaves C/N0 and the phase-lock indicator alone; the next
    # window is whole and is judged
    ref = _ref(captures, L5, 18)
    k0 = ref.sec_sync + 2000  # epoch 3514: the window in progress ends with epoch 4000
    seed = pilot_seed(ref, L5, 18, k0)
    tracker = PilotTracker(L5, 18, FS, 0.0, seed=seed)
    for k in range(k0, 4000):
        tracker.update(_pyrx_dump(ref, k))
    assert tracker.epoch == 4000 and tracker.cn0 == seed.cn0 and np.isnan(tracker.phase_lock)
    for k in range(4000, 5000):
        tracker.update(_pyrx_dump(ref, k))
    assert tracker.cn0 != seed.cn0 and tracker.phase_lock > 0.9
    # the coherent sums' indicator: pyrx's function of the two sums over the 20 ms sums that
    # the window completes, each sum's power being I*I + Q*Q. pyrx squares the sum's
    # magnitude, and its indicator differs in the last places
    sec, sum_d, power = L5.secondary(18), 0.0, 0.0
    ends = [k for k in range(ref.sec_sync + N_COH, 5000, N_COH) if k >= 4000]
    assert len(ends) == 50
    for end in ends:
        re = im = 0.0
        for k in range(end - N_COH + 1, end + 1):
            chip = int(sec[(k - ref.sec_origin) % len(sec)]) * ref.sec_polarity
            re += chip * float(ref.corr[k][0].real)
            im += chip * float(ref.corr[k][0].imag)
        sum_d += re * re - im * im
        power += re * re + im * im
    assert tracker.phase_lock == lock_value(sum_d, power)[0]
    assert tracker.phase_lock == pytest.approx(ref.phase_lock[4999], abs=1e-12)


@pytest.mark.needs_captures(RECORDING)
def test_a_seed_in_another_gain_raises_the_hold_at_the_handover(captures):
    # why the gains must match: the same dumps at half the amplitude, a quarter of the power
    # the seed's fade reference holds, read as a fade from the first whole 10 ms window on
    ref = _ref(captures, L5, 18)
    k0 = ref.sec_sync + SEED_AFTER_SYNC

    def held_epochs(scale):
        tracker = PilotTracker(L5, 18, FS, 0.0, seed=pilot_seed(ref, L5, 18, k0))
        held = []
        for k in range(k0, k0 + 100):
            d = _pyrx_dump(ref, k)
            sums = [float(v) * scale for v in (d.ie, d.qe, d.ip, d.qp, d.il, d.ql)]
            tracker.update(Dump(d.epoch, *sums, 0))
            held.append(tracker.fading)
        return held

    assert not any(held_epochs(1.0))
    halved = held_epochs(0.5)
    assert halved.index(True) < 20 and sum(halved) > 50


@pytest.mark.needs_captures(RECORDING)
def test_pilot_seed_needs_a_sync(captures):
    ref = _ref(captures, L5, 18)
    with pytest.raises(ValueError):
        pilot_seed(replace(ref, sec_sync=None), L5, 18, 3000)
    with pytest.raises(ValueError):
        pilot_seed(ref, L5, 18, ref.sec_sync)  # the sync epoch itself is before the sums
    with pytest.raises(ValueError):
        pilot_seed(ref, L5, 18, len(ref.t) + 1)
    assert pilot_seed(ref, L5, 18, ref.sec_sync + 1).coh_n == 0


def _codes(path, first_sample, seconds, block=0.25):
    """1-bit I/Q codes of pyrx's samples from `first_sample` on, read a block at a time."""
    parts = []
    for i in range(round(seconds / block)):
        x = read_samples(path, FS, True, first_sample / FS + i * block, block)
        parts.append(to_iq_sign(x))
    return np.concatenate(parts)


class _Watched:
    """A tracker that notes, per dump, the prompt's magnitude and power, whether the carrier
    loop's integrator was held, and whether the dump completed a coherent sum the loop
    coasted on; and the data symbols as they end, (epoch, sum)."""

    def __init__(self, tracker, sync):
        self.tracker, self.sync = tracker, sync
        self.magnitude, self.power, self.fading_by_epoch, self.coasted = [], [], [], []
        self.symbols = []

    def __getattr__(self, name):
        return getattr(self.tracker, name)

    def update(self, dump):
        result = self.tracker.update(dump)
        self.magnitude.append(abs(complex(dump.ip, dump.qp)))
        self.power.append(float(dump.ip) ** 2 + float(dump.qp) ** 2)
        self.fading_by_epoch.append(result.fading)
        assert bool(result.events & EV_SUM) == ((result.epoch - 1 - self.sync) % N_COH == 0)
        if result.events & EV_SUM:
            self.coasted.append(bool(result.events & EV_COAST))
        if result.events & EV_SYMBOL:
            self.symbols.append((result.epoch, result.symbol))
        return result


@pytest.mark.parametrize("spec, prn", [(L5, 18), (E5A, 8)])
@pytest.mark.needs_captures(RECORDING)
def test_pilot_loop_on_the_channel_tracks_like_pyrx(captures, spec, prn):
    # the channel's integer arithmetic on 1-bit samples with the loop closed on its 1 ms
    # dumps, started where pyrx stood 2 s after the secondary code's sync
    ref = _ref(captures, spec, prn)
    k0 = ref.sec_sync + SEED_AFTER_SYNC
    first, carr_phase, chip_q, frac = channel_start(ref, spec, k0, FS)
    assert abs(first - ref.t[k0] * FS) <= 1.0
    ch = Channel(
        code_bits(spec.code(prn)),
        code_len=spec.code_length,
        data_bits=code_bits(spec.data_code(prn)),
    )
    ch.sample_iq = True
    tracker = PilotTracker(spec, prn, FS, 0.0, seed=pilot_seed(ref, spec, prn, k0))
    ch.set_steps(*tracker.steps())
    ch.set_phase(carr_phase, frac, chip_q)
    ch.enabled = True
    watched = _Watched(tracker, ref.sec_sync)
    codes = _codes(capture_file(captures, RECORDING), first, LOOP_SECONDS)
    history = track_model(ch, watched, codes)
    n = len(history)
    assert n >= round(LOOP_SECONDS / CA_PERIOD) - 1 and tracker.epoch == k0 + n
    assert tracker.locked and tracker.phase_lock > 0.9
    assert not any(watched.coasted)
    # the seed's sums and fade powers are in the gain of pyrx's correlator and are continued
    # with the channel's dumps: that needs the two gains to be about equal. They are here
    # (measured 0.96 on both satellites), and the integrator hold, which a channel at under
    # 0.7 of pyrx's amplitude would raise at the handover, stays down
    gain = np.mean(watched.magnitude) / np.mean(np.abs(ref.corr[k0 : k0 + n, 0]))
    print(f"{spec.name} PRN {prn}: channel prompt over pyrx's {gain:.3f}")
    assert 0.85 < gain < 1.15
    assert not any(watched.fading_by_epoch) and not ref.held[k0 : k0 + n].any()
    assert abs(tracker.cn0 - ref.cn0[k0 + n - 1]) < 3.0

    in_recording = [replace(e, sample=e.sample + first) for e in history]
    dopp_rms, code_max = compare_with_pyrx(in_recording, ref, FS, t_from=0.0, spec=spec)
    print(
        f"{spec.name} PRN {prn}: Doppler RMS {dopp_rms:.4f} Hz, code max {code_max:.5f} chips, "
        f"C/N0 {tracker.cn0:.1f} dB-Hz (pyrx {ref.cn0[k0 + n - 1]:.1f})"
    )
    dopp_measured, code_measured = MEASURED[spec.name]
    assert dopp_rms < 1.5 * dopp_measured
    assert code_max < 1.5 * code_measured

    # the data component's symbols as the loop forms them from the channel's data prompts:
    # one ends every `symbol_epochs` on pyrx's grid, from the first wholly after k0
    ended = watched.symbols
    index = [(epoch - ref.symbol_epoch) // spec.symbol_epochs - 1 for epoch, _ in ended]
    whole = -((ref.symbol_epoch - k0) // spec.symbol_epochs)
    assert index == list(range(whole, whole + len(ended)))
    assert all((epoch - ref.symbol_epoch) % spec.symbol_epochs == 0 for epoch, _ in ended)
    ours = np.array([symbol for _, symbol in ended])
    theirs = ref.symbols[index]
    clear = np.abs(theirs) > 0.1 * np.median(np.abs(ref.symbols))
    assert clear.sum() > 0.9 * (LOOP_SECONDS / CA_PERIOD / spec.symbol_epochs - 2)
    np.testing.assert_array_equal(np.sign(ours)[clear], np.sign(theirs)[clear])


def test_channel_start_is_the_first_sample_of_the_code_period_with_pyrx_phases():
    # pyrx's window starts on the sample nearest the code start; when that sample lies before
    # the code start the channel starts one sample later, its carrier one sample's turn of
    # IF plus Doppler further and its code phase the rest of that sample into the period
    fs, f_if, doppler, late = 24e6, 6.0e6, 1500.0, 0.25  # the code starts a quarter sample late
    t_window = 96_000 / fs
    ref = SimpleNamespace(
        t=np.array([0.0, t_window]),
        code_offset=np.array([0.0, (t_window + late / fs) % CA_PERIOD]),
        doppler=np.array([doppler, doppler]),
        phase=np.array([0.0, 0.125]),
    )
    first, carr_phase, chip_q, frac = channel_start(ref, L5, 1, fs, f_if)
    assert first == 96_001
    assert carr_phase == round((0.125 + (f_if + doppler) / fs) % 1.0 * 2**32)
    chips = (1.0 - late) / fs * L5.chip_rate * (1.0 + doppler / L5.carrier)
    assert abs((chip_q + frac / 2**32) / 4.0 - chips) < 1e-6 and chip_q == int(4 * chips)
    assert channel_start(ref, L5, 1, fs)[1] == round((0.125 + doppler / fs) % 1.0 * 2**32)
    # a code start on or just before the window's first sample: the channel starts there
    ref.code_offset[1] = (t_window - late / fs) % CA_PERIOD
    first, carr_phase, chip_q, frac = channel_start(ref, L5, 1, fs, f_if)
    assert (first, carr_phase) == (96_000, 1 << 29)
    assert abs((chip_q + frac / 2**32) / 4.0 - late / (1.0 - late) * chips) < 1e-6


def _ref_at(t_code: float, fs: float) -> SimpleNamespace:
    """What pyrx stores for an epoch whose code period starts at `t_code`, at zero Doppler."""
    t = np.array([0.0, round(t_code * fs) / fs])
    offset = np.array([0.0, t_code % CA_PERIOD])
    return SimpleNamespace(t=t, code_offset=offset, doppler=np.zeros(2), phase=np.zeros(2))


@pytest.mark.parametrize(
    "fs, t_code",
    [
        (24e6, 46_080_003 / 24e6),
        (24e6, 5.6328125),  # sample 135,187,500 exactly
        (24e6, math.nextafter(36_000_001 / 24e6, math.inf)),  # the least time after a sample
        (24e6, 96_000_001 / 24e6),
        (38.4e6, 153_600_001 / 38.4e6),
    ],
)
def test_channel_start_on_a_sample_is_that_sample_at_code_phase_zero(fs, t_code):
    # a code period that starts on a sample, to the last bit of the times pyrx stores. The
    # rounding of the start's reconstruction put the third of these one sample early, at the
    # last quarter chip of the period before (a first dump of one sample, which the loop
    # takes for the epoch), and the second, fourth and fifth one sample late
    first, carr_phase, chip_q, frac = channel_start(_ref_at(t_code, fs), L5, 1, fs)
    assert (first, chip_q, frac) == (round(t_code * fs), 0, 0)
    ch = Channel(code_bits(L5.code(18)), code_len=L5.code_length)
    ch.sample_iq = True
    ch.set_steps(nco_step(0.0, fs), code_step(L5.chip_rate, fs))
    ch.set_phase(carr_phase, frac, chip_q)
    ch.enabled = True
    dumps = ch.run(np.zeros(round(2.5 * CA_PERIOD * fs), dtype=np.int64), max_dumps=1)
    assert dumps[0].sample == round(CA_PERIOD * fs)  # the whole period


@pytest.mark.parametrize("fs", [24e6, 38.4e6])
def test_channel_start_is_never_before_its_period_on_a_grid_of_starts(fs):
    # code starts summed in 1 ms steps, as a track at zero Doppler accumulates them: each
    # lies within a millionth of a sample of one or just past that, on either side, and none
    # may begin the channel before its sample or at the end of the period before
    t_code = 0.0
    for _ in range(6599):
        t_code += CA_PERIOD
        first, _, chip_q, _ = channel_start(_ref_at(t_code, fs), L5, 1, fs)
        assert chip_q < 2 and 0 <= first - round(t_code * fs) <= 1, t_code


@pytest.mark.parametrize("spec, prn, coasted_of_50", [(L5, 18, 49), (E5A, 8, 48)])
@pytest.mark.needs_captures(RECORDING)
def test_the_conjugate_sample_convention_makes_the_pilot_loop_coast(
    captures, spec, prn, coasted_of_50
):
    # the I/Q bits are the signs of pyrx's complex sample; taken from the conjugate (the
    # recording's Q byte as it stands) the signal turns the other way, at minus its Doppler:
    # the 1 ms prompts lose most of their power (measured 9.3 and 10.5 dB) and nearly every
    # 20 ms sum carries no signal, so the loop coasts
    ref = _ref(captures, spec, prn)
    k0 = ref.sec_sync + SEED_AFTER_SYNC
    first, carr_phase, chip_q, frac = channel_start(ref, spec, k0, FS)
    x = read_samples(capture_file(captures, RECORDING), FS, True, first / FS, 1.0)
    runs = []
    for samples in (x, np.conj(x)):
        ch = Channel(code_bits(spec.code(prn)), code_len=spec.code_length)
        ch.sample_iq = True
        tracker = PilotTracker(spec, prn, FS, 0.0, seed=pilot_seed(ref, spec, prn, k0))
        ch.set_steps(*tracker.steps())
        ch.set_phase(carr_phase, frac, chip_q)
        ch.enabled = True
        watched = _Watched(tracker, ref.sec_sync)
        track_model(ch, watched, to_iq_sign(samples))
        runs.append(watched)
    right, conjugate = runs
    ratio_db = 10 * np.log10(np.mean(conjugate.power) / np.mean(right.power))
    print(
        f"{spec.name} PRN {prn}: {sum(conjugate.coasted)} of {len(conjugate.coasted)} sums of "
        f"the conjugate run coasted, its prompt power {ratio_db:+.2f} dB"
    )
    assert len(right.coasted) == len(conjugate.coasted) == 50
    assert sum(right.coasted) == 0
    # measured 49 and 48 of 50, 9.3 and 10.5 dB down
    assert abs(sum(conjugate.coasted) - coasted_of_50) <= 3 and ratio_db < -6.0


class _FixedSteps:
    """A stand-in tracker that leaves the NCOs alone."""

    doppler, locked = 0.0, True

    def __init__(self, steps):
        self._steps = steps

    def update(self, dump):
        return StepResult(0, *self._steps)


@pytest.mark.parametrize("step", [round(10.23 / 24 * 2**34), round(10.23 / 38.4 * 2**34), 2**34 - 1])
def test_code_start_includes_the_quarter_chip_index_after_the_wrap(step):
    # above a quarter chip per sample the code NCO stands up to a chip past the code's start
    # at a dump: the start is the dump's sample less the whole phase, quarter chips included
    words = np.random.default_rng(3).integers(0, 2**32, size=320, dtype=np.uint64)
    ch = Channel(words, code_len=10230)
    phase0 = (4 * 9000 + 2) << 32 | 0x1357_9BDF
    ch.set_steps(0, step)
    ch.set_phase(0, phase0 & (2**32 - 1), phase0 >> 32)
    ch.enabled = True
    history = track_model(ch, _FixedSteps((0, step)), np.zeros(130_000, dtype=np.uint8))
    assert len(history) >= 3
    chip_rate = step / 2**34 * FS
    period = 10230 << 34
    assert max(e.code_frac_q for e in history) > 1.0  # the index after the wrap is not 0
    for m, e in enumerate(history, start=1):
        crossed = (m * period - phase0) / step / FS  # s, the closed form's crossing
        assert abs(code_start_time(e, FS, chip_rate) - crossed) < 1e-12
        assert isinstance(e, Epoch) and 0.0 <= e.code_frac_q < 4.0


@pytest.mark.needs_captures(RECORDING)
def test_pilot_tracker_rejects_a_dump_out_of_sequence(captures):
    ref = _ref(captures, L5, 18)
    k0 = ref.sec_sync + 2000
    tracker = PilotTracker(L5, 18, FS, 0.0, seed=pilot_seed(ref, L5, 18, k0), skip_first=True)
    steps = tracker.steps()
    assert tracker.update(_pyrx_dump(ref, k0 - 1)).steps == steps  # the skipped partial period
    assert tracker.epoch == k0
    tracker.update(_pyrx_dump(ref, k0))
    for bad in (k0, k0 + 2, k0 - 1):
        with pytest.raises(ValueError, match="dump epoch"):
            tracker.update(_pyrx_dump(ref, bad))
    tracker.update(_pyrx_dump(ref, k0 + 1))
    assert tracker.epoch == k0 + 2


@pytest.mark.needs_captures(RECORDING)
def test_pilot_tracker_steps_follow_the_signal(captures):
    ref = _ref(captures, E5A, 8)
    seed = pilot_seed(ref, E5A, 8, ref.sec_sync + 2000)
    tracker = PilotTracker(E5A, 8, FS, 0.0, seed=seed)
    carr, code = tracker.steps()
    assert carr == round(seed.doppler / FS * 2**32) % 2**32
    rate = E5A.chip_rate * (1.0 + seed.doppler / E5A.carrier) + seed.rate_offset
    assert code == code_step(rate, FS) and code >> 32 == 1
