"""GPS L1 C/A and L5 of one satellite on the two recordings of one front end: each band's loop
closed on its own model channel, both channels latched on the same samples, and the latched
code and carrier phases compared with pyrx's tracks of the two files."""

from types import SimpleNamespace

import numpy as np
import pytest
from conftest import capture_file
from pyrx.acquisition import acquire_l1ca, acquire_signal
from pyrx.codes import CA_CHIP_RATE, CA_PERIOD, gps_ca
from pyrx.samples import SampleFile, read_samples
from pyrx.signals import L1_FREQ
from pyrx.signalspec import L1CA, L5
from pyrx.tracking import track, track_l1ca

from fpgamodel.channel import Channel, Measurement
from fpgamodel.compare import start_phase
from fpgamodel.loop import PilotTracker, Tracker, channel_start, pilot_seed, track_model
from fpgamodel.quantize import code_bits, to_iq_sign, to_sign_mag

FS, F_IF = 24e6, 6.0e6
L1_RECORDING = "L1_20211226_082401_24MHz_I.bin"
L5_RECORDING = "L5_20211226_082401_24MHz_IQ.bin"  # zero IF, sample for sample with the L1 one
PRN = 18  # on both bands
TRACK = 4.7  # s: the pilot's secondary code is found 1.5 s in, its loop starts 2 s later
SEED_AFTER_SYNC = 2000  # epochs
STROBE = 240_000  # samples between latches, 10 ms
FIRST_STROBE = 1_200_000  # samples from the pilot channel's start to the first latch, 50 ms
# measured: the largest difference between the bands of the code phase at the latch, as
# time, against pyrx's (ns), and the largest change since the first latch of the
# carrier-phase difference between the bands against pyrx's (cycles); the bounds are 1.5
# times these
MEASURED_NS, MEASURED_CYCLES = 0.980, 0.0038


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


@pytest.mark.needs_captures(L1_RECORDING)
@pytest.mark.needs_captures(L5_RECORDING)
def test_l1_and_l5_at_common_latches_agree_with_pyrx(captures):
    l1 = capture_file(captures, L1_RECORDING)
    l5 = capture_file(captures, L5_RECORDING)
    acq1 = acquire_l1ca(read_samples(l1, FS, False, 0.0, 0.020), FS, F_IF, PRN)
    acq5 = acquire_signal(read_samples(l5, FS, True, 0.0, 0.020), FS, 0.0, L5, PRN)
    assert acq1.detected and acq5.detected
    ref1 = track_l1ca(SampleFile(l1, FS, iq=False), F_IF, PRN, acq1.code_offset, acq1.doppler,
                      acq1.cn0, duration=TRACK)  # fmt: skip
    ref5 = track(SampleFile(l5, FS, True), 0.0, L5, PRN, acq5.code_offset, acq5.doppler,
                 acq5.cn0, duration=TRACK)  # fmt: skip
    assert ref1.locked and ref5.locked and ref5.sec_sync is not None

    # the pilot loop takes over pyrx's track two seconds after the sync; the latches start
    # 50 ms after that and come every 10 ms for more than a second
    k0 = ref5.sec_sync + SEED_AFTER_SYNC
    first, carr_phase, chip_q5, frac5 = channel_start(ref5, L5, k0, FS)
    n = round(TRACK * FS)
    strobes = tuple(range(first + FIRST_STROBE, n, STROBE))
    assert (strobes[-1] - strobes[0]) / FS >= 1.0

    # L1 C/A from the recording's first sample, through its own pull-in
    codes = to_sign_mag(read_samples(l1, FS, False, 0.0, TRACK).real)
    chip_q1, frac1 = start_phase(acq1.code_offset, CA_CHIP_RATE * (1 + acq1.doppler / L1_FREQ))
    ch1 = Channel(code_bits(gps_ca(PRN)))
    tracker1 = Tracker(FS, F_IF, acq1.doppler, acq1.cn0, skip_first=True)
    ch1.set_steps(*tracker1.steps())
    ch1.set_phase(0, frac1, chip_q1)
    ch1.enabled = True
    latched1: list[Measurement] = []
    track_model(ch1, tracker1, codes, strobes=strobes, latched=latched1)

    codes = to_iq_sign(read_samples(l5, FS, True, first / FS, (n - first) / FS))
    ch5 = Channel(code_bits(L5.code(PRN)), code_len=L5.code_length, data_bits=code_bits(L5.data_code(PRN)))
    ch5.sample_iq = True
    tracker5 = PilotTracker(L5, PRN, FS, 0.0, seed=pilot_seed(ref5, L5, PRN, k0))
    ch5.set_steps(*tracker5.steps())
    ch5.set_phase(carr_phase, frac5, chip_q5)
    ch5.enabled = True
    latched5: list[Measurement] = []
    track_model(ch5, tracker5, codes, strobes=tuple(s - first for s in strobes), latched=latched5)
    assert tracker1.locked and tracker5.locked
    assert [m.sample for m in latched1] == list(strobes) == [first + m.sample for m in latched5]

    code, carrier = [], []
    for s, m1, m5 in zip(strobes, latched1, latched5, strict=True):
        code1, carr1 = against_pyrx(ref1, L1CA, F_IF, s, m1)
        code5, carr5 = against_pyrx(ref5, L5, 0.0, s, m5)
        code.append((code1 - code5) * 1e9)
        carrier.append(carr1 - carr5)
    code_max = float(np.max(np.abs(code)))
    # the carrier difference as a change since the first latch: a Costas loop settles on
    # either half cycle, and the two L1 loops pulled in apart
    change = (np.array(carrier) - carrier[0] + 0.5) % 1.0 - 0.5
    carrier_max = float(np.max(np.abs(change)))
    print(f"PRN {PRN}, {len(strobes)} latches: code phases L1 less L5 within {code_max:.3f} ns "
          f"of pyrx's, the carrier phases' change within {carrier_max:.4f} cycles")  # fmt: skip
    assert code_max < 1.5 * MEASURED_NS
    assert carrier_max < 1.5 * MEASURED_CYCLES
