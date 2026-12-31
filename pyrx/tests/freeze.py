"""Make the reference tracks: the acquisition's results of every set and pyrx's track of every
satellite it finds, each as a baseline file.

    python pyrx/tests/freeze.py OUT [--workers N] [--only NAME ...]

writes `OUT/acq/<set>.acq` and `OUT/tracks/<track>.track`. An acquisition file already in OUT
is read, not made again. PYRX_CAPTURES names the recordings' directory. The files hold the
digests of the source trees that made them and nothing that depends on the run: two runs of
one commit, with any number of workers, give the same bytes.
"""

import argparse
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import baseline
import freeze_set
import numpy as np
from freeze_set import ACQ_WINDOW, BAND, FS, SETS

import pyrx
from pyrx.acquisition import acquire_l1ca, acquire_signal
from pyrx.samples import SampleFile, read_samples
from pyrx.signalspec import SIGNALS
from pyrx.tracking import track

REPO = Path(__file__).resolve().parents[2]
TREES = {"pyrx": REPO / "pyrx" / "src", "fpgamodel": REPO / "fpga" / "model" / "src"}


def foreign_pyrx() -> str | None:
    """A line that says so when the `pyrx` in use is not this checkout's, else None."""
    used = Path(pyrx.__file__).resolve().parents[1]
    if used == TREES["pyrx"]:
        return None
    return f"pyrx is imported from {used}, not from {TREES['pyrx']}: set PYTHONPATH"


def sources() -> dict:
    """The digests of the two source trees, after checking that the `pyrx` in use is this
    checkout's: an installed copy of another checkout would make the files and sign them
    with the wrong digest."""
    foreign = foreign_pyrx()
    if foreign is not None:
        raise SystemExit(foreign)
    return {name: baseline.tree_digest(path) for name, path in TREES.items()}


def captures() -> Path:
    value = os.environ.get("PYRX_CAPTURES")
    if not value or not Path(value).is_dir():
        raise SystemExit("PYRX_CAPTURES does not name the recordings' directory")
    return Path(value)


def _acquire(job):
    set_name, signal, prn = job
    s = SETS[set_name]
    rec = s.recordings[BAND[signal]]
    head = read_samples(captures() / rec.name, FS, rec.iq, s.t_start, ACQ_WINDOW[signal])
    if signal == "L1CA":
        a = acquire_l1ca(head, FS, rec.f_if, prn)
    else:
        a = acquire_signal(head, FS, rec.f_if, SIGNALS[signal], prn)
    return signal, prn, a.detected, a.code_offset, a.doppler, a.cn0


def acquisition(set_name: str, pool) -> dict:
    """The fields of a set's acquisition file: every satellite detected, by signal and PRN."""
    jobs = [(set_name, sig, prn) for sig in SETS[set_name].signals for prn in SIGNALS[sig].prns]
    found = [r for r in pool.map(_acquire, jobs) if r[2]]
    return {
        "signal": np.array([r[0].encode() for r in found], dtype="S4"),
        "prn": np.array([r[1] for r in found], dtype=np.int64),
        "code_offset": np.array([r[3] for r in found], dtype=np.float64),
        "doppler": np.array([r[4] for r in found], dtype=np.float64),
        "cn0": np.array([r[5] for r in found], dtype=np.float64),
    }


def run_track(name: str, acq: dict):
    """pyrx's track of the satellite `name` from its acquisition seed, over the set's slice."""
    set_name, signal, prn = freeze_set.parse(name)
    s = SETS[set_name]
    rec = s.recordings[BAND[signal]]
    return track(
        SampleFile(captures() / rec.name, FS, rec.iq),
        rec.f_if,
        SIGNALS[signal],
        prn,
        *freeze_set.seed(acq, signal, prn),
        t_start=s.t_start,
        duration=s.duration,
    )


def _track(job):
    name, acq, out, src = job
    t0 = time.time()
    r = run_track(name, acq)
    path = Path(out) / "tracks" / f"{name}.track"
    baseline.write(path, baseline.from_track(r), src, baseline.tools())
    lost = "locked" if r.locked else f"lost at {r.lost_at:.3f} s"
    sync = "" if r.sec_sync is None else f", sync at {r.sec_sync}"
    held = int(r.held.sum())
    return f"{name}: {len(r.t)} epochs, {lost}{sync}, {held} held, {time.time() - t0:.0f} s"


class _Serial:
    """One worker: the jobs in this process, in order."""

    def map(self, fn, jobs):
        return map(fn, jobs)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    p.add_argument("--only", nargs="+", default=None, metavar="NAME", help="these tracks only")
    args = p.parse_args(argv)
    src = sources()
    (args.out / "acq").mkdir(parents=True, exist_ok=True)
    (args.out / "tracks").mkdir(exist_ok=True)
    if args.workers > 1:
        # spawn, not fork: the parent holds BLAS threads and forking them is unsafe
        pool = ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn"))
    else:
        pool = _Serial()
    jobs = []
    for set_name, s in SETS.items():
        path = args.out / "acq" / f"{set_name}.acq"
        if path.exists():
            acq = baseline.read(path)
        else:
            acq = acquisition(set_name, pool)
            baseline.write(path, acq, src, baseline.tools())
        found = [sig for sig, _ in freeze_set.satellites(acq)]
        counts = {sig: found.count(sig) for sig in s.signals}
        print(f"{set_name}: {counts}", flush=True)
        for sig, n in s.expected.items():
            if counts[sig] != n:
                print(f"{set_name}: {counts[sig]} satellites on {sig} where {n} were expected")
        jobs += [(name, acq, str(args.out), src) for name in freeze_set.tracks(set_name, acq)]
    if args.only is not None:
        unknown = set(args.only) - {j[0] for j in jobs}
        if unknown:
            raise SystemExit(f"no such track: {sorted(unknown)}")
        jobs = [j for j in jobs if j[0] in args.only]
    for line in pool.map(_track, jobs):
        print(line, flush=True)
    if args.workers > 1:
        pool.shutdown()


if __name__ == "__main__":
    sys.exit(main())
