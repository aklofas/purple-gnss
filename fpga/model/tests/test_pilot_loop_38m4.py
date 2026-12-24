"""The pilot loop at 38.4 MHz, the board's sample rate, on synthetic GPS L5 in both sample
formats: 1-bit I/Q at zero IF, and 2-bit real at 5.25 MHz, the IF of a local oscillator
5.25 MHz below L5, and at -6.75 MHz, an oscillator above the band, whose real samples hold
the spectrum inverted. The loop starts from the acquisition and finds the secondary code
itself; pyrx tracks the quantized samples, the values the channel takes, as it tracks a
2-bit recording, and the two are compared once the loop's rate estimate has settled."""

import numpy as np
import pytest
from pyrx.acquisition import acquire_signal
from pyrx.samples import ArraySamples
from pyrx.signalspec import L5
from pyrx.synth import synth_pilot
from pyrx.tracking import track

from fpgamodel.channel import Channel
from fpgamodel.compare import start_phase
from fpgamodel.loop import EV_COAST, EV_SYNC, PilotTracker, compare_with_pyrx, track_model
from fpgamodel.quantize import code_bits, iq_values, to_iq_sign, to_sign_mag, values

FS = 38.4e6
PRN, DOPPLER, CN0 = 18, 1500.0, 45.0
SECONDS = 3.1  # the secondary code is found 1.5 s in
SETTLED = 500  # epochs after the sync: the comparison starts here
# format: (IF in Hz; measured Doppler RMS in Hz and largest code difference in chips against
# pyrx over the 1.1 s from `SETTLED` on, held to 1.5 times these). The two loops pull in on
# schedules of their own and enter the Costas loop apart; what is left of that 2 s in still
# swings by a tenth of a hertz in the third format and decays
FORMATS = {
    "iq": (0.0, 0.0248, 0.00160),
    "real": (5.25e6, 0.0304, 0.00097),
    "real-inverted": (-6.75e6, 0.1098, 0.00196),
}


@pytest.mark.parametrize("fmt", list(FORMATS))
def test_pilot_loop_at_38m4_tracks_like_pyrx(fmt):
    f_if, dopp_measured, code_measured = FORMATS[fmt]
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

    acq = acquire_signal(quantized[: round(0.020 * FS)], FS, f_if, L5, PRN)
    assert acq.detected and abs(acq.doppler - DOPPLER) < 50.0
    ref = track(ArraySamples(quantized, FS), f_if, L5, PRN, acq.code_offset, acq.doppler,
                acq.cn0, duration=SECONDS)  # fmt: skip
    assert ref.locked and ref.sec_sync is not None

    # the channel in mid-period at the first sample, the loop from the acquisition's values
    ch = Channel(code_bits(L5.code(PRN)), code_len=L5.code_length, data_bits=code_bits(L5.data_code(PRN)))
    ch.sample_iq = fmt == "iq"
    tracker = PilotTracker(L5, PRN, FS, f_if, acq.doppler, acq.cn0, skip_first=True)
    assert tracker.steps()[1] >> 32 == 1  # 10.23 / 38.4 chips per sample: CODE_STEP_HI is 1
    chip_rate = L5.chip_rate * (1 + acq.doppler / L5.carrier)
    chip_q, frac = start_phase(acq.code_offset, chip_rate, L5.code_length)
    ch.set_steps(*tracker.steps())
    ch.set_phase(0, frac, chip_q)
    ch.enabled = True
    results = []

    class Watched:
        def update(self, dump):
            results.append(tracker.update(dump))
            return results[-1]

    history = track_model(ch, Watched(), codes)
    assert len(history) == len(results) >= round(SECONDS * 1e3) - 1
    assert tracker.locked and tracker.phase_lock > 0.9
    # the secondary code: found once, at pyrx's epoch with pyrx's alignment
    synced = [r for r in results if r.events & EV_SYNC]
    assert [(r.epoch, r.sync_origin) for r in synced] == [(ref.sec_sync + 1, ref.sec_origin)]
    settled = ref.sec_sync + SETTLED
    after = results[settled:]
    assert len(after) > 1000  # past the end of a whole 1 s window of the lock indicators
    assert not any(r.events & EV_COAST or r.fading for r in after)
    assert not ref.held[settled:].any()
    assert abs(tracker.cn0 - ref.cn0[-1]) < 3.0

    # every dump but the last, whose period pyrx's track did not end
    t_from = float(ref.t[settled])
    dopp_rms, code_max = compare_with_pyrx(history[:-1], ref, FS, t_from=t_from, spec=L5)
    print(f"{fmt} at 38.4 MHz: sync at epoch {synced[0].epoch}, Doppler RMS {dopp_rms:.4f} Hz, "
          f"code max {code_max:.5f} chips, C/N0 {tracker.cn0:.1f} dB-Hz (pyrx {ref.cn0[-1]:.1f})")  # fmt: skip
    assert dopp_rms < 1.5 * dopp_measured
    assert code_max < 1.5 * code_measured
