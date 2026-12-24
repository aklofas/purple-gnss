"""Make the dump streams of the model's L1 loops on the sets' recordings.

    python fpga/model/tests/freeze_streams.py OUT [--workers N] [--only NAME ...]

reads `OUT/acq/` (made by `pyrx/tests/freeze.py`) and writes `OUT/streams/<track>.stream`,
one record per dump the channel gives, for every GPS L1 C/A track: the loop from the
acquisition, the channel started in mid-period at the slice's first sample (so the first
record is the partial dump the loop skips).

The kept streams of GPS L5 and Galileo E5a were made by a pilot loop that took over pyrx's
track 2,000 epochs after its secondary sync, on a channel started where pyrx's NCOs stood.
The loop no longer has that start, and this script does not make those streams.

PYRX_CAPTURES names the recordings' directory. The quantized samples go to `OUT/work/` and
are removed at the end. Two runs of one commit give the same bytes.
"""

import argparse
import multiprocessing
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from pyrx.codes import gps_ca
from pyrx.samples import SampleFile
from pyrx.signalspec import SIGNALS

import fpgamodel
from fpgamodel import stream
from fpgamodel.channel import Channel
from fpgamodel.compare import start_phase
from fpgamodel.loop import Tracker, track_model
from fpgamodel.quantize import code_bits, to_iq_sign, to_sign_mag

REPO = Path(__file__).resolve().parents[3]
sys.path.append(str(REPO / "pyrx" / "tests"))  # the set's table and the baseline files

import baseline
import freeze_set
from freeze import captures, sources
from freeze_set import BAND, FS, SETS

BLOCK = 6_000_000  # samples quantized at a time


def quantize(set_name: str, band: str, work: Path) -> None:
    """A set's slice of one recording as the channel's sample codes, in `work`."""
    s = SETS[set_name]
    rec = s.recordings[band]
    src = SampleFile(captures() / rec.name, FS, rec.iq)
    first = freeze_set.first_sample(set_name)
    n = src.n_samples - first if s.duration is None else round(s.duration * FS)
    out = np.lib.format.open_memmap(work / f"{set_name}_{band}.npy", "w+", np.uint8, (n,))
    for start in range(0, n, BLOCK):
        x = src.read(first + start, min(BLOCK, n - start))
        if rec.iq:
            out[start : start + len(x)] = to_iq_sign(x)
        else:
            # +/-1 and +/-3 only: the quantizer's threshold is then 2 whatever the block
            a = np.abs(x.real)
            if not ((a == 1.0) | (a == 3.0)).all():
                raise SystemExit(f"{rec.name} is not a 2-bit recording")
            out[start : start + len(x)] = to_sign_mag(x.real)
    out.flush()


def channel(signal: str, prn: int, iq: bool) -> Channel:
    """A channel with the codes of a satellite's signal, not yet placed."""
    spec = SIGNALS[signal]
    if spec.pilot:
        ch = Channel(
            code_bits(spec.code(prn)),
            code_len=spec.code_length,
            data_bits=code_bits(spec.data_code(prn)),
        )
    else:
        ch = Channel(code_bits(gps_ca(prn)))
    ch.sample_iq = iq
    return ch


class Recorder:
    """A tracker that keeps one record of every dump it is given: what the channel held at
    the dump and what the loop holds after its update (no L1 loop coasts)."""

    def __init__(self, ch: Channel, tracker, first: int):
        self.ch, self.t, self.first = ch, tracker, first
        self.rows = []

    def __getattr__(self, name):
        return getattr(self.t, name)

    def update(self, dump):
        t, ch = self.t, self.ch
        result = t.update(dump)
        steps = result.steps
        self.rows.append(
            (
                dump.epoch,
                dump.sample + self.first,
                ch.dump_chip_q,
                ch.dump_code_frac,
                (dump.ie, dump.qe, dump.ip, dump.qp, dump.il, dump.ql, dump.ipd, dump.qpd),
                steps[0],
                *stream.split_code(steps[1]),
                t.locked,
                t.fading,
                False,
                t.doppler,
                t.cn0,
                t.rate_offset,
                t.phase_lock,
            )
        )
        return result

    def records(self) -> np.ndarray:
        return np.array(self.rows, dtype=stream.RECORD_V1)


def l1_stream(name: str, acq: dict, codes: np.ndarray):
    """(header values, records) of the L1 loop from the acquisition."""
    set_name, signal, prn = freeze_set.parse(name)
    spec = SIGNALS[signal]
    rec = freeze_set.source(set_name, BAND[signal])
    code_offset, doppler, cn0 = freeze_set.seed(acq, signal, prn)
    chip_rate = spec.chip_rate * (1 + doppler / spec.carrier)
    chip_q, frac = start_phase(code_offset, chip_rate, spec.code_length)
    ch = channel(signal, prn, rec.iq)
    tracker = Tracker(FS, rec.f_if, doppler, cn0, skip_first=True)
    ch.set_steps(*tracker.steps())
    ch.set_phase(0, frac, chip_q)
    ch.enabled = True
    recorder = Recorder(ch, tracker, freeze_set.first_sample(set_name))
    track_model(ch, recorder, codes)
    values = {"f_if": rec.f_if, "doppler0": doppler, "cn0_0": cn0, "skip_first": True}
    return values, recorder.records()


def _job(job):
    name, acq, out, src = job
    out = Path(out)
    t0 = time.time()
    set_name, signal, prn = freeze_set.parse(name)
    codes = np.load(out / "work" / f"{set_name}_{BAND[signal]}.npy", mmap_mode="r")
    values, records = l1_stream(name, acq, codes)
    tools = baseline.tools()
    header = stream.Header(
        version=1,
        signal=signal,
        prn=prn,
        fs=FS,
        sources=(src["pyrx"], src["fpgamodel"]),
        tools=f"python {tools['python']} numpy {tools['numpy']} {tools['libc']}",
        **values,
    )
    stream.write(out / "streams" / f"{name}.stream", header, records)
    locked = "locked" if records["locked"][-1] else f"lost at dump {len(records)}"
    held = int(records["fading"].sum())
    return f"{name}: {len(records)} dumps, {locked}, {held} held, {time.time() - t0:.0f} s"


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    p.add_argument("--only", nargs="+", default=None, metavar="NAME", help="these tracks only")
    args = p.parse_args(argv)
    src = sources()
    used = Path(fpgamodel.__file__).resolve().parents[1]
    if used != REPO / "fpga" / "model" / "src":
        raise SystemExit(f"fpgamodel is imported from {used}, not this checkout: set PYTHONPATH")
    jobs = []
    for set_name in SETS:
        path = args.out / "acq" / f"{set_name}.acq"
        if baseline.read_header(path)["sources"] != src:
            raise SystemExit(f"{path} was made by other sources than this checkout's")
        acq = baseline.read(path)
        names = freeze_set.tracks(set_name, acq, loops_only=True)
        names = [n for n in names if not SIGNALS[freeze_set.parse(n)[1]].pilot]
        jobs += [(n, acq, str(args.out), src) for n in names]
    if args.only is not None:
        unknown = set(args.only) - {j[0] for j in jobs}
        if unknown:
            raise SystemExit(f"no such track: {sorted(unknown)}")
        jobs = [j for j in jobs if j[0] in args.only]
    work = args.out / "work"
    work.mkdir(exist_ok=True)
    (args.out / "streams").mkdir(exist_ok=True)
    parsed = [freeze_set.parse(j[0]) for j in jobs]
    for set_name, band in sorted({(s, BAND[signal]) for s, signal, _ in parsed}):
        quantize(set_name, band, work)
        print(f"{set_name} {band}: quantized", flush=True)
    if args.workers > 1:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(args.workers, mp_context=ctx) as pool:
            for line in pool.map(_job, jobs):
                print(line, flush=True)
    else:
        for job in jobs:
            print(_job(job), flush=True)
    shutil.rmtree(work)


if __name__ == "__main__":
    sys.exit(main())
