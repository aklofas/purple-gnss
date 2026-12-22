"""Track segments of each PRN over a whole recording, re-acquiring where it is not tracked.

A segment is one continuous track (`TrackResult`) of a PRN. For each PRN the
recording is walked in time order: the PRN is searched at the probe instant, a
detection is tracked until the data ends or lock is lost, and the next probe is the
first instant on the grid `t_start + REACQ_INTERVAL * k` at or after the segment's
end (or one grid step after a probe that found nothing). Nothing is probed twice,
so the walk ends after at most one probe per grid instant. A grid instant is taken
at the sample nearest to it: the search reads from that sample, the seed it gives
counts from that sample, and instants and the end of the data are compared as samples.

A detection is accepted only after a trial: the seed is tracked for `TRIAL`
seconds and kept when `bit_sync` finds the data-bit edges in that stretch. The
trial tests a detection beyond the tracker's own loss rule. On noise alone the
tracker's C/N0 estimate falls to 16 to 20 dB-Hz and the track ends after 2 to 3 s, but
in a recording the cross-correlation of strong satellites can hold the estimate of an
absent PRN near 30 dB-Hz, above `CN0_LOST`, until the phase-lock rule ends it; the
data-bit edges are a direct sign of a signal at the probe. They are not proof of the
PRN: a cross-correlation that carries another satellite's bit edges would pass. An
accepted seed is tracked again from
the same seed, so the segment does not depend on the trial. A pilot signal has no data
bits; its trial is passed when the secondary code was found and the last whole
window of the trial is phase-locked, unless the tracker ended the trial beside a
side peak of the replica's correlation (a signal with a subcarrier: E1).

PRNs run in parallel processes; within a PRN everything is sequential, so the
segments do not depend on the worker count.
"""

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from pyrx.acquisition import DEFAULT_WINDOW, acquire_l1ca, acquire_signal
from pyrx.codes import CA_PERIOD
from pyrx.navdecode import settled_bit_stream
from pyrx.samples import SampleFile, read_samples
from pyrx.signalspec import SIGNALS
from pyrx.tracking import PLI_LOCKED, T_CN0, TrackResult, track, track_l1ca

REACQ_INTERVAL = 10.0  # s between probes of a PRN that is not being tracked
TRIAL = 6.0  # s a detection is tracked before its trial decides whether it is real


def _bit_syncs(track: TrackResult) -> bool:
    """True when the data-bit edges stand out once the PLL has settled, as `decode_lnav` judges."""
    return settled_bit_stream(track) is not None


def _pilot_holds(track: TrackResult) -> bool:
    """True when the secondary code was found, the last whole window is phase-locked and
    the trial did not end on a side peak of the replica's correlation.

    The last whole window is counted in epochs from the trial's start. One without an
    indicator (there was no power in it) fails, whatever the window before it read, and
    so does a trial shorter than one window.
    """
    window = round(T_CN0 / CA_PERIOD)  # epochs
    whole = len(track.phase_lock) // window
    last = track.phase_lock[whole * window - 1] if whole else np.nan
    held = track.sec_sync is not None and last >= PLI_LOCKED
    return bool(held) and not track.side_peak


def track_prn(
    path,
    fs: float,
    iq: bool,
    f_if: float,
    prn: int,
    t_start: float = 0.0,
    duration: float | None = None,
    interval: float = REACQ_INTERVAL,
    window: float = DEFAULT_WINDOW,
    rejected: list[tuple[int, float]] | None = None,
    signal: str = "L1CA",
) -> list[TrackResult]:
    """Segments of PRN `prn` of the signal named `signal` in the recording at `path`, in
    time order.

    Probes start at `t_start` and fall on the grid `t_start + interval * k`; each
    integrates `window` seconds. `duration` limits the walk to that many seconds
    from `t_start` (the whole file when None). When `rejected` is given, every
    detection the trial turned down is appended to it as `(prn, probe instant)`. Raises
    ValueError for an `interval` of zero or less, with which the walk would not advance.
    """
    if interval <= 0:
        raise ValueError(f"interval must be positive, got {interval}")
    spec = SIGNALS[signal]
    fs = float(fs)
    source = SampleFile(path, fs, iq)
    end_sample = source.n_samples
    if duration is not None:
        end_sample = min(end_sample, round(fs * (t_start + duration)))
    end = end_sample / fs

    def probe(k: int) -> int:
        """The sample of grid instant `k`."""
        return round(fs * (t_start + interval * k))

    segments: list[TrackResult] = []
    k = 0  # probe index on the grid
    while (first := probe(k)) + round(fs * window) <= end_sample:
        t = first / fs
        samples = read_samples(path, fs, iq, t, window)
        if spec.pilot:
            acq = acquire_signal(samples, fs, f_if, spec, prn)
        else:
            acq = acquire_l1ca(samples, fs, f_if, prn)
        if acq.detected:
            seed = (acq.code_offset, acq.doppler, acq.cn0)

            def run(duration, seed=seed, t=t):
                if spec.pilot:
                    return track(source, f_if, spec, prn, *seed, t_start=t, duration=duration)
                return track_l1ca(source, f_if, prn, *seed, t_start=t, duration=duration)

            trial = run(min(TRIAL, end - t))
            if _pilot_holds(trial) if spec.pilot else _bit_syncs(trial):
                seg = run(end - t)
                segments.append(seg)
                if seg.lost_at is None:
                    break
                # the first grid instant after this one whose sample is the loss's or a
                # later one: as times, two floats of one sample can compare either way
                k = max(k + 1, int((seg.lost_at - t_start) // interval) - 1)
                while probe(k) < round(fs * seg.lost_at):
                    k += 1
                continue
            if rejected is not None:
                rejected.append((prn, t))
        k += 1
    return segments


def _prn_job(args):
    path, fs, iq, f_if, prn, kwargs = args
    rejected: list[tuple[int, float]] = []
    return track_prn(path, fs, iq, f_if, prn, rejected=rejected, **kwargs), rejected


def track_prns(
    path,
    fs: float,
    iq: bool,
    f_if: float,
    prns: list[int],
    workers: int | None = None,
    rejected: list[tuple[int, float]] | None = None,
    **kwargs,
) -> list[TrackResult]:
    """All segments of the given PRNs, PRNs in the given order and segments in time order.

    `kwargs` and `rejected` go to `track_prn`. Each worker process reopens the file,
    so nothing large is pickled in.
    """
    if kwargs.get("interval", REACQ_INTERVAL) <= 0:  # before any worker starts
        raise ValueError(f"interval must be positive, got {kwargs['interval']}")
    jobs = [(os.fspath(path), fs, iq, f_if, prn, kwargs) for prn in prns]
    if workers is None:
        workers = min(len(jobs), os.cpu_count() or 1)
    if workers <= 1 or len(jobs) == 1:
        per_prn = [_prn_job(j) for j in jobs]
    else:
        # spawn, not fork: the parent holds BLAS threads and forking them is unsafe
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
            per_prn = list(pool.map(_prn_job, jobs))
    if rejected is not None:
        rejected.extend(r for _, rej in per_prn for r in rej)
    return [seg for segs, _ in per_prn for seg in segs]
