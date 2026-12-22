"""Post-correlation SNR of the model and of pyrx's float correlator on the same samples.

The loss of the hardware arithmetic (2-bit samples, 3-level LO) is measured as the ratio
of two SNRs computed the same way: the prompt power on the tracked PRN, less the noise
power, over the mean prompt power on PRNs that are not in the signal (the noise power),
summed over `n_ms` windows of one code period with a fixed NCO. The ratio is independent of
the correlators' gains; with eight absent PRNs the noise estimate scatters by about 0.1 dB.
pyrx's windows are sample-aligned 1 ms blocks and the model's are its dumps (the first partial
for a nonzero code offset): a misalignment of up to one code period, measured at 0.03 dB or
less on the recording. For a pilot signal, whose secondary code may change sign at every code
period, pyrx's windows start with the code periods instead, as the model's dumps do.
"""

from math import log10

import numpy as np
from pyrx.correlator import correlate
from pyrx.signalspec import L1CA, SignalSpec

from fpgamodel.channel import Channel, code_step, nco_step
from fpgamodel.quantize import code_bits

PROMPT = np.array([0.0])


def start_phase(code_offset_s: float, chip_rate: float, code_len: int = 1023) -> tuple[int, int]:
    """Quarter-chip index and 32-bit fraction of the code phase at sample 0 when a period of
    the `code_len`-chip code starts `code_offset_s` seconds in."""
    n_q = 4 * code_len
    q = (-code_offset_s * 4.0 * chip_rate) % n_q  # n_q itself for a tiny positive offset
    chip_q = int(np.floor(q))
    frac = round((q - chip_q) * 2**32)
    if frac == 2**32:
        chip_q, frac = chip_q + 1, 0
    return chip_q % n_q, frac


def _chip_rate(doppler: float, spec: SignalSpec) -> float:
    return spec.chip_rate * (1.0 + doppler / spec.carrier)


def prompt_snr_pyrx(
    samples, fs, f_if, doppler, code_offset_s, prn, wrong_prns, n_ms, spec: SignalSpec = L1CA
) -> float:
    """pyrx's float prompt correlator with a fixed NCO over `n_ms` one-period windows, on the
    code of `spec`'s tracked component."""
    x = np.asarray(samples).astype(np.complex64)
    fc = f_if + doppler
    chip_rate = _chip_rate(doppler, spec)
    period = spec.code_length / chip_rate
    n = round(fs * spec.code_length / spec.chip_rate)
    power = {}
    for code_prn in (prn, *wrong_prns):
        code = spec.code(code_prn)
        p = 0.0
        for m in range(n_ms):
            start = round((code_offset_s % period + m * period) * fs) if spec.pilot else m * n
            phi = (fc * start / fs) % 1.0
            chips = (start / fs - code_offset_s) * chip_rate
            p += abs(correlate(x[start : start + n], fs, fc, phi, code, chip_rate, chips, PROMPT)[0]) ** 2
        power[code_prn] = p
    return _ratio(power, prn, wrong_prns)


def prompt_snr_model(
    codes, fs, f_if, doppler, code_offset_s, prn, wrong_prns, n_ms, spec: SignalSpec = L1CA,
    iq: bool = False,
) -> float:  # fmt: skip
    """The bit-true channel with a fixed NCO over its first `n_ms` dumps, on the code of
    `spec`'s tracked component; `iq` says the codes are 1-bit I/Q samples."""
    chip_rate = _chip_rate(doppler, spec)
    chip_q, frac = start_phase(code_offset_s, chip_rate, spec.code_length)
    power = {}
    for code_prn in (prn, *wrong_prns):
        ch = Channel(code_bits(spec.code(code_prn)), code_len=spec.code_length)
        ch.sample_iq = iq
        ch.set_steps(nco_step(f_if + doppler, fs), code_step(chip_rate, fs))
        ch.set_phase(0, frac, chip_q)
        ch.enabled = True
        dumps = ch.run(codes)[:n_ms]
        if len(dumps) < n_ms:
            raise ValueError(f"{len(codes)} samples hold only {len(dumps)} code periods")
        power[code_prn] = sum(float(d.ip) ** 2 + float(d.qp) ** 2 for d in dumps)
    return _ratio(power, prn, wrong_prns)


def _ratio(power, prn, wrong_prns) -> float:
    noise = sum(power[w] for w in wrong_prns) / len(wrong_prns)
    snr = power[prn] / noise - 1.0  # the tracked PRN's power holds signal plus noise
    if not noise > 0.0 or not snr > 0.0:
        raise ValueError(f"PRN {prn} is not above the noise of PRNs {wrong_prns}: SNR {snr:.3g}")
    return snr


def loss_db(snr_ref: float, snr_model: float) -> float:
    return 10.0 * log10(snr_ref / snr_model)
