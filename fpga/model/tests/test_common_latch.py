"""GPS L1 C/A and L5 of one satellite on the two recordings of one front end: each band's loop
closed on its own model channel from the acquisition, both channels latched on the same
samples, and the latched code and carrier phases compared with pyrx's tracks of the two
files."""

from types import SimpleNamespace

import baseline
import freeze_set
import numpy as np
import pytest
import record_streams
from conftest import capture_file
from pyrx.codes import CA_PERIOD
from pyrx.samples import SampleFile
from pyrx.signalspec import L1CA, L5

from fpgamodel.channel import Measurement
from fpgamodel.loop import track_model
from fpgamodel.quantize import to_iq_sign, to_sign_mag

FS, F_IF = 24e6, 6.0e6
FROZEN = "loops/frozen"
L1_RECORDING = freeze_set.source("parked", "L1")
L5_RECORDING = freeze_set.source("parked", "L5")  # zero IF, sample for sample with the L1 one
PRN = 18  # on both bands
TRACK = 4.7  # s
SETTLED = 2000  # epochs after the pilot's sync, 1.5 s in, before the first latch
STROBE = 240_000  # samples between latches, 10 ms
FIRST_STROBE = 86_400_000  # the first latch, 3.6 s in
BLOCK = 6_000_000  # samples
# measured: the largest difference between the bands of the code phase at the latch, as
# time, against pyrx's (ns), and the largest change since the first latch of the
# carrier-phase difference between the bands against pyrx's (cycles); the bounds are 1.5
# times these
MEASURED_NS, MEASURED_CYCLES = 0.802, 0.0049


def against_pyrx(ref, spec, f_if: float, sample: int, m: Measurement) -> tuple[float, float]:
    """A latch taken before sample `sample` against a pyrx track of the signal `spec` at that
    sample: (the code phase less pyrx's, as seconds; the carrier NCO phase less pyrx's, in
    cycles within half a cycle). pyrx's code phase runs from the start of the code period
    the sample is in at the chip rate of the Doppler in force, and its carrier phase from the
    window's first sample at the IF plus that Doppler."""
    t = sample / FS
    start = ref.t + ((ref.code_offset - ref.t + 0.5 * CA_PERIOD) % CA_PERIOD) - 0.5 * CA_PERIOD
    j = int(np.searchsorted(start, t, side="right")) - 1
    rate = spec.chip_rate * (1.0 + ref.doppler[j - 1] / spec.carrier)
    ours = (m.chip_q + m.code_frac / 2**32) / 4.0  # chips
    theirs = (t - start[j]) * rate
    n = spec.code_length
    code = ((ours - theirs + 0.5 * n) % n - 0.5 * n) / rate
    w = int(np.searchsorted(np.round(ref.t * FS), sample, side="right")) - 1
    phase = ref.phase[w] + (f_if + ref.doppler[w - 1]) * (sample - round(ref.t[w] * FS)) / FS
    return code, (m.carr_phase / 2**32 - phase + 0.5) % 1.0 - 0.5


def test_a_latch_of_pyrx_own_state_reads_zero_and_an_offset_reads_true():
    # windows of 1 ms that start 0.3 sample after their first sample, an NCO phase of 0.2
    # cycle at each window's start, and a Doppler that the update after each window raises by
    # 50 Hz: the one in force during window 10 is the row the update after window 9 wrote
    n_win = 20
    t = np.arange(n_win) * CA_PERIOD
    dopplers = 1000.0 + 50.0 * np.arange(n_win)
    doppler = dopplers[9]
    ref = SimpleNamespace(
        t=t, code_offset=(t + 0.3 / FS) % CA_PERIOD, doppler=dopplers,
        phase=np.full(n_win, 0.2),
    )  # fmt: skip
    rate = L5.chip_rate * (1.0 + doppler / L5.carrier)
    sample = 10 * 24_000 + 5_000  # 5,000 samples into window 10
    chips = (5_000 - 0.3) / FS * rate
    carr = (0.2 + doppler * 5_000 / FS) % 1.0

    def latch(chips, carr):
        q = chips * 4.0
        return Measurement(round(carr * 2**32) % 2**32, round((q % 1.0) * 2**32), int(q), 0, sample)

    code, phase = against_pyrx(ref, L5, 0.0, sample, latch(chips, carr))
    assert abs(code) < 1e-13 and abs(phase) < 1e-9
    code, phase = against_pyrx(ref, L5, 0.0, sample, latch(chips + 1.0, carr + 0.25))
    assert abs(code - 1.0 / rate) < 1e-13 and abs(phase - 0.25) < 1e-9
    # a latch just past the code's wrap against a period pyrx has not ended yet
    code, _ = against_pyrx(ref, L5, 0.0, 11 * 24_000, latch(0.002, carr))
    assert abs(code - (0.002 - (24_000 - 0.3) / FS * rate + L5.code_length) / rate) < 1e-13


def _codes(samples, n: int, quantize) -> np.ndarray:
    """The channel's codes of a recording's first `n` samples."""
    blocks = (samples.read(start, min(BLOCK, n - start)) for start in range(0, n, BLOCK))
    return np.concatenate([quantize(x) for x in blocks])


@pytest.mark.needs_captures(FROZEN, L1_RECORDING.name, L5_RECORDING.name)
def test_l1_and_l5_at_common_latches_agree_with_pyrx(captures):
    assert freeze_set.first_sample("parked") == 0  # a sample's index is the recording's
    acq = baseline.read(capture_file(captures, f"{FROZEN}/acq/parked.acq"))
    n = round(TRACK * FS)
    strobes = tuple(range(FIRST_STROBE, n, STROBE))
    assert (strobes[-1] - strobes[0]) / FS >= 1.0
    refs, latches = {}, {}
    # each loop from its acquisition at the recording's first sample: L1 C/A through its
    # pull-in, the pilot through its own and its search for the secondary code
    for signal, rec in (("L1CA", L1_RECORDING), ("L5", L5_RECORDING)):
        name = freeze_set.track_name("parked", signal, PRN)
        track = capture_file(captures, f"{FROZEN}/tracks/{name}.track")
        refs[signal] = baseline.to_track(baseline.read(track))
        samples = SampleFile(capture_file(captures, rec.name), FS, rec.iq)
        quantize = to_iq_sign if rec.iq else (lambda x: to_sign_mag(x.real))
        ch, tracker = record_streams.started(name, acq)
        latches[signal] = []
        track_model(ch, tracker, _codes(samples, n, quantize), strobes=strobes,
                    latched=latches[signal])  # fmt: skip
        assert tracker.locked
        assert [m.sample for m in latches[signal]] == list(strobes)
    # the pilot loop found the secondary code where pyrx did, and the latches start once
    # its rate estimate has settled
    assert (refs["L5"].sec_sync + SETTLED) * CA_PERIOD * FS < FIRST_STROBE

    code, carrier = [], []
    for s, m1, m5 in zip(strobes, latches["L1CA"], latches["L5"], strict=True):
        code1, carr1 = against_pyrx(refs["L1CA"], L1CA, F_IF, s, m1)
        code5, carr5 = against_pyrx(refs["L5"], L5, 0.0, s, m5)
        code.append((code1 - code5) * 1e9)
        carrier.append(carr1 - carr5)
    code_max = float(np.max(np.abs(code)))
    # the carrier difference as a change since the first latch: a Costas loop settles on
    # either half cycle, and each loop pulled in apart from pyrx's
    change = (np.array(carrier) - carrier[0] + 0.5) % 1.0 - 0.5
    carrier_max = float(np.max(np.abs(change)))
    print(f"PRN {PRN}, {len(strobes)} latches: code phases L1 less L5 within {code_max:.3f} ns "
          f"of pyrx's, the carrier phases' change within {carrier_max:.4f} cycles")  # fmt: skip
    assert code_max < 1.5 * MEASURED_NS
    assert carrier_max < 1.5 * MEASURED_CYCLES
