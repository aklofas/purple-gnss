"""The steady-state pilot loop at 38.4 MHz, the board's sample rate, on synthetic GPS L5 in
both sample formats: 1-bit I/Q at zero IF, and 2-bit real at 5.25 MHz, the IF of a local
oscillator 5.25 MHz below L5, and at -6.75 MHz, an oscillator above the band, whose real
samples hold the spectrum inverted. pyrx tracks the quantized samples, the values the channel
takes, as it tracks a 2-bit recording."""

from dataclasses import replace

import numpy as np
import pytest
from pyrx.acquisition import acquire_signal
from pyrx.samples import ArraySamples
from pyrx.signalspec import L5
from pyrx.synth import synth_pilot
from pyrx.tracking import track

from fpgamodel.channel import Channel
from fpgamodel.loop import (
    EV_COAST,
    PilotTracker,
    channel_start,
    compare_with_pyrx,
    pilot_seed,
    track_model,
)
from fpgamodel.quantize import code_bits, iq_values, to_iq_sign, to_sign_mag, values

FS = 38.4e6
PRN, DOPPLER, CN0 = 18, 1500.0, 45.0
SECONDS = 3.1  # the secondary code is found 1.5 s in
SEED_AFTER_SYNC = 500  # epochs
LOOP_SECONDS = 1.05  # past the end of a whole 1 s window of the lock indicators
# format: (IF in Hz; the constant pyrx's input is multiplied by, which brings the channel's
# prompt sums to the size of pyrx's, since the loop's seed carries sums in pyrx's gain;
# measured Doppler RMS in Hz and largest code difference in chips against pyrx, held to 1.5
# times these)
FORMATS = {
    "iq": (0.0, 2.18, 0.0230, 0.00091),
    "real": (5.25e6, 2.17, 0.0278, 0.00107),
    "real-inverted": (-6.75e6, 2.17, 0.0295, 0.00097),
}


@pytest.mark.parametrize("fmt", list(FORMATS))
def test_pilot_loop_at_38m4_tracks_like_pyrx(fmt):
    f_if, scale, dopp_measured, code_measured = FORMATS[fmt]
    n = round(SECONDS * FS)
    x = synth_pilot(L5, PRN, FS, f_if, DOPPLER, 12_345, n, CN0, seed=5)
    quantized = np.empty(n, dtype=np.complex64)
    if fmt == "iq":
        codes = to_iq_sign(x)
        quantized.real, quantized.imag = iq_values(codes)
    else:
        codes = to_sign_mag(x.real)
        quantized[:] = values(codes)
    del x
    quantized *= np.float32(scale)

    acq = acquire_signal(quantized[: round(0.020 * FS)], FS, f_if, L5, PRN)
    assert acq.detected and abs(acq.doppler - DOPPLER) < 50.0
    ref = track(ArraySamples(quantized, FS), f_if, L5, PRN, acq.code_offset, acq.doppler,
                acq.cn0, duration=SECONDS)  # fmt: skip
    assert ref.locked and ref.sec_sync is not None
    k0 = ref.sec_sync + SEED_AFTER_SYNC
    first, carr_phase, chip_q, frac = channel_start(ref, L5, k0, FS, f_if)

    ch = Channel(code_bits(L5.code(PRN)), code_len=L5.code_length, data_bits=code_bits(L5.data_code(PRN)))
    ch.sample_iq = fmt == "iq"
    tracker = PilotTracker(L5, PRN, FS, f_if, seed=pilot_seed(ref, L5, PRN, k0))
    assert tracker.steps()[1] >> 32 == 1  # 10.23 / 38.4 chips per sample: CODE_STEP_HI is 1
    ch.set_steps(*tracker.steps())
    ch.set_phase(carr_phase, frac, chip_q)
    ch.enabled = True
    magnitude, coasted, fading = [], [], []

    class Watched:
        doppler = property(lambda self: tracker.doppler)
        locked = property(lambda self: tracker.locked)

        def update(self, dump):
            magnitude.append(abs(complex(dump.ip, dump.qp)))
            result = tracker.update(dump)
            coasted.append(bool(result.events & EV_COAST))
            fading.append(result.fading)
            return result

    history = track_model(ch, Watched(), codes[first : first + round(LOOP_SECONDS * FS)])
    m = len(history)
    assert m >= round(LOOP_SECONDS * 1e3) - 1 and k0 + m < len(ref.t)
    assert tracker.locked and tracker.phase_lock > 0.9
    assert not any(coasted) and not any(fading) and not ref.held[k0 : k0 + m].any()
    gain = np.mean(magnitude) / np.mean(np.abs(ref.corr[k0 : k0 + m, 0]))
    assert 0.85 < gain < 1.15  # the seed's sums fit the channel's
    assert abs(tracker.cn0 - ref.cn0[k0 + m - 1]) < 3.0

    in_samples = [replace(e, sample=e.sample + first) for e in history]
    dopp_rms, code_max = compare_with_pyrx(in_samples, ref, FS, t_from=0.0, spec=L5)
    print(f"{fmt} at 38.4 MHz: channel prompt over pyrx's {gain:.4f}, Doppler RMS {dopp_rms:.4f} Hz, "
          f"code max {code_max:.5f} chips, C/N0 {tracker.cn0:.1f} dB-Hz")  # fmt: skip
    assert dopp_rms < 1.5 * dopp_measured
    assert code_max < 1.5 * code_measured
