import numpy as np
import pytest
from conftest import capture_file
from pyrx.acquisition import acquire_l1ca, acquire_signal
from pyrx.codes import L5_CHIP_RATE
from pyrx.samples import read_samples
from pyrx.signalspec import E5A, L5
from pyrx.synth import synth_l1ca, synth_pilot

from fpgamodel.channel import Channel
from fpgamodel.compare import loss_db, prompt_snr_model, prompt_snr_pyrx, start_phase
from fpgamodel.quantize import to_iq_sign, to_sign_mag

FS, F_IF = 24e6, 6.0e6
N_MS = 100
RECORDING = "L1_20211226_082401_24MHz_I.bin"
PILOT_RECORDING = "L5_20211226_082401_24MHz_IQ.bin"  # zero IF
PILOT_MS = 50
# measured loss in dB of the channel's arithmetic. Over 50 ms the figure scatters by about
# 0.25 dB from one noise realization to the next (1.95 to 2.52 dB over four seeds of the
# synthetic signal, either signal), which is what the margin is for
SYNTHETIC_LOSS = {"L5": 2.37, "E5A": 1.98}
RECORDING_LOSS = {"L5": 1.42, "E5A": 1.69}
LOSS_MARGIN = 0.3


def test_start_phase_splits_quarter_chips():
    chip_q, frac = start_phase(0.0, 1.023e6)
    assert (chip_q, frac) == (0, 0)
    chip_q, frac = start_phase(-1e-3 / 1023 / 8, 1.023e6)  # an eighth of a chip late
    assert (chip_q, frac) == (0, 1 << 31)
    chip_q, frac = start_phase(1e-3 / 1023, 1.023e6)  # one chip early: wraps to 4088
    assert (chip_q, frac) == (4088, 0)


@pytest.mark.parametrize("offset", [1e-20, 1e-17, 1e-3 / 1023 / 2**36])
@pytest.mark.parametrize("code_len", [1023, 10230])
def test_start_phase_of_a_tiny_offset_is_an_index_within_the_code(offset, code_len):
    # an offset too small for the fraction's 32 bits rounds up to the code's end, which is
    # its start: quarter chip 0, not one past the last
    chip_q, frac = start_phase(offset, 1.023e6, code_len=code_len)
    assert (chip_q, frac) == (0, 0)
    Channel(np.zeros(320, dtype=np.uint64), code_len=code_len).set_phase(0, frac, chip_q)


def test_start_phase_takes_the_code_length():
    chip_q, frac = start_phase(0.25e-3, L5_CHIP_RATE, code_len=10230)
    assert chip_q == 3 * 10230 and frac == 0  # a quarter period in: three quarters of the code left
    chip_q, frac = start_phase(1e-3 / 10230, L5_CHIP_RATE, code_len=10230)  # one chip early
    assert (chip_q, frac) == (4 * 10229, 0)


def test_loss_db():
    assert loss_db(2.0, 1.0) == pytest.approx(3.0103, abs=1e-3)


def test_total_loss_on_synthetic_signal():
    prn, wrong, doppler = 5, list(range(6, 14)), 1500.0
    x = synth_l1ca(prn, FS, F_IF, doppler, 0, round(FS * N_MS * 1e-3), 45.0, iq=False).real
    snr_ref = prompt_snr_pyrx(x, FS, F_IF, doppler, 0.0, prn, wrong, N_MS)
    snr_model = prompt_snr_model(to_sign_mag(x), FS, F_IF, doppler, 0.0, prn, wrong, N_MS)
    loss = loss_db(snr_ref, snr_model)
    print(f"total loss on synthetic signal {loss:.2f} dB")
    assert 0.0 < loss <= 1.5


@pytest.mark.needs_captures(RECORDING)
def test_lo_loss_on_recording(captures):
    path = capture_file(captures, RECORDING)
    x = read_samples(path, FS, iq=False, duration=N_MS * 1e-3).real
    results = [acquire_l1ca(x[: round(FS * 0.01)], FS, F_IF, prn) for prn in range(1, 33)]
    best = max(results, key=lambda a: a.cn0 if a.detected else -1.0)
    assert best.detected
    absent = sorted((a for a in results if not a.detected), key=lambda a: a.cn0)
    wrong = [a.prn for a in absent[:8]]  # the eight least signal-like PRNs stand in for noise
    snr_ref = prompt_snr_pyrx(x, FS, F_IF, best.doppler, best.code_offset, best.prn, wrong, N_MS)
    codes = to_sign_mag(x)
    assert np.array_equal(np.abs(x), np.where(codes & 1, 3, 1))  # the recording is 2-bit already
    snr_model = prompt_snr_model(codes, FS, F_IF, best.doppler, best.code_offset, best.prn, wrong, N_MS)
    loss = loss_db(snr_ref, snr_model)
    print(f"PRN {best.prn} at {best.cn0:.1f} dB-Hz: LO loss on the recording {loss:.2f} dB")
    assert 0.0 <= loss <= 0.8


def test_a_prn_below_the_noise_is_rejected():
    from fpgamodel.compare import _ratio

    with pytest.raises(ValueError):
        _ratio({5: 0.9, 6: 1.0, 7: 1.0}, 5, [6, 7])
    assert _ratio({5: 3.0, 6: 1.0, 7: 1.0}, 5, [6, 7]) == pytest.approx(2.0)


@pytest.mark.parametrize("spec, prn", [(L5, 18), (E5A, 8)])
def test_total_loss_on_a_synthetic_pilot(spec, prn):
    # float I/Q samples against their signs: 1-bit quantization and the 3-level LO together
    wrong, doppler = [p for p in range(20, 28)], 1500.0
    x = synth_pilot(spec, prn, FS, 0.0, doppler, 0, round(FS * (PILOT_MS + 1) * 1e-3), 45.0)
    snr_ref = prompt_snr_pyrx(x, FS, 0.0, doppler, 0.0, prn, wrong, PILOT_MS, spec=spec)
    snr_model = prompt_snr_model(
        to_iq_sign(x), FS, 0.0, doppler, 0.0, prn, wrong, PILOT_MS, spec=spec, iq=True
    )
    loss = loss_db(snr_ref, snr_model)
    print(f"{spec.name} PRN {prn}: total loss on a synthetic pilot {loss:.2f} dB")
    assert abs(loss - SYNTHETIC_LOSS[spec.name]) <= LOSS_MARGIN


@pytest.mark.parametrize("spec, prn", [(L5, 18), (E5A, 8)])
@pytest.mark.needs_captures(PILOT_RECORDING)
def test_one_bit_loss_on_the_l5_recording(captures, spec, prn):
    # the recording holds 2-bit samples, so this is the loss of 1-bit against 2-bit samples
    # plus the LO's share
    path = capture_file(captures, PILOT_RECORDING)
    x = read_samples(path, FS, iq=True, duration=(PILOT_MS + 2) * 1e-3)
    for part in (x.real, x.imag):
        assert np.isin(part, (-3.0, -1.0, 1.0, 3.0)).all()
    head = x[: round(FS * 0.020)]
    best = acquire_signal(head, FS, 0.0, spec, prn)
    assert best.detected
    results = [acquire_signal(head, FS, 0.0, spec, p) for p in spec.prns if p != prn]
    absent = sorted((a for a in results if not a.detected), key=lambda a: a.cn0)
    wrong = [a.prn for a in absent[:8]]  # the eight least signal-like PRNs stand in for noise
    args = (FS, 0.0, best.doppler, best.code_offset, prn, wrong, PILOT_MS)
    snr_ref = prompt_snr_pyrx(x, *args, spec=spec)
    snr_model = prompt_snr_model(to_iq_sign(x), *args, spec=spec, iq=True)
    loss = loss_db(snr_ref, snr_model)
    print(
        f"{spec.name} PRN {prn} at {best.cn0:.1f} dB-Hz: loss of 1-bit against 2-bit samples "
        f"on the recording {loss:.2f} dB"
    )
    assert abs(loss - RECORDING_LOSS[spec.name]) <= LOSS_MARGIN


def test_pilot_windows_follow_the_code_periods():
    # the pilot's secondary code changes sign between code periods: windows that straddled
    # them would lose about half the power, so the float correlator's windows start with
    # the code wherever it starts
    spec, prn, wrong, doppler, offset = L5, 18, list(range(20, 28)), 1500.0, 9000
    n = round(FS * 22e-3)
    snr = [
        prompt_snr_pyrx(
            synth_pilot(spec, prn, FS, 0.0, doppler, off, n, 200.0),
            FS, 0.0, doppler, off / FS, prn, wrong, 20, spec=spec,
        )
        for off in (0, offset)
    ]  # fmt: skip
    print(f"prompt SNR with the code at sample 0 and at sample {offset}: {snr}")
    assert snr[1] > 0.75 * snr[0]
