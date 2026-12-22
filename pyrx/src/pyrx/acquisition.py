"""Parallel code-phase search (PCPS) acquisition.

For each Doppler bin the samples are mixed to baseband and circularly correlated
with one code period through the FFT; the squared magnitudes of every whole code
period in the buffer are summed non-coherently. The peak of the resulting
Doppler x code-offset grid gives the signal's code offset and Doppler, and the
ratio of the peak to the grid mean gives a C/N0 estimate. The Doppler is
interpolated between the peak bin and its neighbors; when the peak is in the first
or last bin, the neighbor outside the search is computed for that purpose alone.

A signal with a secondary code changes sign between code periods, and a period that
straddles a sign change cancels part of itself in a circular correlation. Such signals
are searched with two periods of samples against the code padded with zeros to two
periods: the first period of lags then always correlates one whole code period.
"""

from dataclasses import dataclass

import numpy as np
from scipy import fft

from pyrx.codes import CA_CHIP_RATE, CA_PERIOD, gps_ca, sample_code
from pyrx.signalspec import SignalSpec

DEFAULT_WINDOW = 0.020  # s, twice Pocket SDR's default; the threshold below is set for this window
DETECT_THRESHOLD = 36.0  # dB-Hz


@dataclass(frozen=True)
class AcqResult:
    prn: int
    code_offset: float  # seconds from the buffer start to the start of a code period
    doppler: float  # Hz, after quadratic interpolation between bins, within the search
    cn0: float  # dB-Hz
    detected: bool
    grid: np.ndarray  # float32, shape (len(dopplers), samples per period), peak normalized to 1
    dopplers: np.ndarray  # Hz, bin centers


def acquire(
    samples: np.ndarray,
    fs: float,
    f_if: float,
    code: np.ndarray,
    chip_rate: float,
    period: float,
    doppler_max: float = 5000.0,
    doppler_step: float | None = None,
    threshold: float = DETECT_THRESHOLD,
    prn: int = 0,
    two_period: bool = False,
) -> AcqResult:
    """Search `samples` for `code` over Doppler +/- `doppler_max` around `f_if`.

    With `two_period` each block is two code periods of samples, stepped by one period,
    against the code padded with zeros to two periods (for a code under a secondary code).
    """
    n = round(fs * period)
    span = 2 * n if two_period else n  # samples per block
    if len(samples) < span:
        what = "two code periods" if two_period else "one code period"
        raise ValueError(f"need at least {span} samples ({what}), got {len(samples)}")
    if doppler_step is None:
        doppler_step = 0.5 / period
    dopplers = np.arange(-doppler_max, doppler_max + doppler_step / 2, doppler_step)
    replica = sample_code(code, chip_rate, fs, n)
    if two_period:
        replica = np.concatenate([replica, np.zeros(n, dtype=replica.dtype)])
    # one thread, whatever the caller's setting: a transform split over threads sums in
    # another order, and the result's last bits would follow the host's core count
    code_fft = np.conj(fft.fft(replica, workers=1))
    n_blocks = (len(samples) - span) // n + 1
    k = np.arange(span, dtype=np.float64)

    def power(fd: float) -> np.ndarray:
        """The summed power at every code offset for the Doppler `fd`."""
        row = np.zeros(n, dtype=np.float32)
        carrier = np.exp(-2j * np.pi * (f_if + fd) / fs * k).astype(np.complex64)
        for b in range(n_blocks):
            x = samples[b * n : b * n + span] * carrier
            corr = fft.ifft(fft.fft(x, workers=1) * code_fft, workers=1)[:n]
            row += np.abs(corr).astype(np.float32) ** 2
        return row

    grid = np.zeros((len(dopplers), n), dtype=np.float32)
    for i, fd in enumerate(dopplers):
        grid[i] = power(fd)
    bin_idx, col = np.unravel_index(np.argmax(grid), grid.shape)
    p_max = grid[bin_idx, col]
    p_mean = float(np.mean(grid))
    cn0 = 10.0 * np.log10((p_max - p_mean) / p_mean / period) if p_mean > 0 else 0.0
    # a peak in the first or last bin has one neighbor: the other is computed outside the
    # search, at the peak's code offset, and takes no part in the grid or the C/N0
    outside = None
    if len(dopplers) > 1 and bin_idx in (0, len(dopplers) - 1):
        fd = dopplers[bin_idx] + (doppler_step if bin_idx else -doppler_step)
        outside = (fd, power(fd)[col])
    doppler = _fine_doppler(grid[:, col], dopplers, bin_idx, outside)
    return AcqResult(
        prn=prn,
        code_offset=col / fs,
        doppler=float(doppler),
        cn0=float(cn0),
        detected=bool(cn0 >= threshold),
        grid=grid / p_max if p_max > 0 else grid,
        dopplers=dopplers,
    )


def _fine_doppler(
    column: np.ndarray, dopplers: np.ndarray, i: int, outside: tuple[float, float] | None = None
) -> float:
    """Vertex of the parabola through the peak bin and its neighbors.

    In the first or last bin the neighbor the grid lacks is `outside`, its Doppler and
    power; the result then stays within the grid, so a signal beyond the search reads as
    its limit. Without it (a grid of one bin) the bin is returned as it stands.
    """
    if i == 0 or i == len(dopplers) - 1:
        if outside is None:
            return float(dopplers[i])
        inside = i + 1 if i == 0 else i - 1
        x = np.array([dopplers[inside], dopplers[i], outside[0]])
        y = np.array([column[inside], column[i], outside[1]], dtype=np.float64)
        a, b, _ = np.polyfit(x, y, 2)
        vertex = -b / (2.0 * a) if a < 0 else outside[0]  # no maximum: it rises outward
        return float(np.clip(vertex, dopplers[0], dopplers[-1]))
    a, b, _ = np.polyfit(dopplers[i - 1 : i + 2], column[i - 1 : i + 2].astype(np.float64), 2)
    return float(-b / (2.0 * a)) if a != 0 else float(dopplers[i])


def acquire_l1ca(samples: np.ndarray, fs: float, f_if: float, prn: int, **kwargs) -> AcqResult:
    """PCPS acquisition of GPS L1 C/A PRN `prn`."""
    return acquire(samples, fs, f_if, gps_ca(prn), CA_CHIP_RATE, CA_PERIOD, prn=prn, **kwargs)


def acquire_signal(
    samples: np.ndarray, fs: float, f_if: float, spec: SignalSpec, prn: int, **kwargs
) -> AcqResult:
    """PCPS acquisition of PRN `prn` of the signal `spec`, on the component it is tracked on."""
    period = spec.code_length / spec.chip_rate
    return acquire(
        samples, fs, f_if, spec.replica(prn), spec.replica_rate, period,
        prn=prn, two_period=spec.pilot, **kwargs,
    )  # fmt: skip
