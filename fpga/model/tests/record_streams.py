"""Make the streams of record: the dump stream of the model's loop on every track of the
sets, from the acquisition.

    python fpga/model/tests/record_streams.py OUT [--workers N] [--only NAME ...]

reads the frozen acquisition results (`loops/frozen/acq/` of the captures directory) and
writes `OUT/<track>.stream`, one version 2 record per dump the channel gives. Every loop
starts as a receiver starts one: from the acquisition's code offset, Doppler and C/N0, the
channel in mid-period at the slice's first sample, so the first record is the partial dump
the loop skips. No dump is lost and no commit late in these streams.

PYRX_CAPTURES names the recordings' directory. The quantized samples go to `OUT/work/` and
are removed at the end. Two runs of one commit give the same bytes. The streams are kept
under `loops/record/` of the captures directory with their digests in
`streams_of_record.sha256`; they are made again only by a change that alters the model's
loops and says so.
"""

import argparse
import multiprocessing
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
from pyrx.signalspec import SIGNALS

import fpgamodel
from fpgamodel import stream
from fpgamodel.channel import Channel
from fpgamodel.compare import start_phase
from fpgamodel.loop import EV_COAST, PilotTracker, Tracker, track_model

REPO = Path(__file__).resolve().parents[3]
sys.path.append(str(REPO / "pyrx" / "tests"))  # the set's table and the baseline files

import baseline
import freeze_set
from freeze import captures, sources
from freeze_set import BAND, FS, SETS
from freeze_streams import channel, quantize

ACQ = "loops/frozen/acq"


def loop_of(header: stream.Header):
    """The loop a stream's header starts: the signal's, from the header's Doppler and C/N0."""
    spec = SIGNALS[header.signal]
    start = (header.fs, header.f_if, header.doppler0, header.cn0_0, header.skip_first)
    return PilotTracker(spec, header.prn, *start) if spec.pilot else Tracker(*start)


def started(name: str, acq: dict) -> tuple[Channel, Tracker | PilotTracker]:
    """A track's channel and loop as the acquisition results `acq` of its set start them:
    the channel placed in mid-period at the slice's first sample, enabled, with the loop's
    first words; the loop told to skip the partial first dump."""
    set_name, signal, prn = freeze_set.parse(name)
    spec = SIGNALS[signal]
    rec = freeze_set.source(set_name, BAND[signal])
    code_offset, doppler, cn0 = freeze_set.seed(acq, signal, prn)
    chip_rate = spec.chip_rate * (1 + doppler / spec.carrier)
    chip_q, frac = start_phase(code_offset, chip_rate, spec.code_length)
    ch = channel(signal, prn, rec.iq)
    if spec.pilot:
        tracker = PilotTracker(spec, prn, FS, rec.f_if, doppler, cn0, skip_first=True)
    else:
        tracker = Tracker(FS, rec.f_if, doppler, cn0, skip_first=True)
    ch.set_steps(*tracker.steps())
    ch.set_phase(0, frac, chip_q)
    ch.enabled = True
    return ch, tracker


class Recorder:
    """A tracker that keeps one record of every dump it is given: what the channel held at
    the dump and the result of the loop's update."""

    def __init__(self, ch: Channel, tracker, first: int):
        self.ch, self.t, self.first = ch, tracker, first
        self.rows = []

    def __getattr__(self, name):
        return getattr(self.t, name)

    def update(self, dump):
        result = self.t.update(dump)
        record = np.zeros(1, dtype=stream.RECORD_V2)
        record[0] = stream.result_record(result)
        record["count"] = dump.epoch
        record["sample"] = dump.sample + self.first
        record["chip_q"], record["code_frac"] = self.ch.dump_chip_q, self.ch.dump_code_frac
        record["sums"] = (dump.ie, dump.qe, dump.ip, dump.qp, dump.il, dump.ql, dump.ipd, dump.qpd)
        self.rows.append(record)
        return result

    def records(self) -> np.ndarray:
        return np.concatenate(self.rows)


def record(name: str, acq: dict, codes: np.ndarray) -> tuple[stream.Header, np.ndarray]:
    """(The header without its sources and tools, the records) of a track's stream on the
    channel's sample codes `codes` of its set's slice."""
    set_name, signal, prn = freeze_set.parse(name)
    ch, tracker = started(name, acq)
    recorder = Recorder(ch, tracker, freeze_set.first_sample(set_name))
    track_model(ch, recorder, codes)
    header = stream.Header(
        version=2,
        signal=signal,
        prn=prn,
        fs=FS,
        f_if=tracker.f_if,
        doppler0=freeze_set.seed(acq, signal, prn)[1],
        cn0_0=freeze_set.seed(acq, signal, prn)[2],
        skip_first=True,
        sources=("00" * 32, "00" * 32),
        tools="",
    )
    return header, recorder.records()


def _job(job):
    name, acq, out, src = job
    out = Path(out)
    t0 = time.time()
    set_name, signal, _ = freeze_set.parse(name)
    codes = np.load(out / "work" / f"{set_name}_{BAND[signal]}.npy", mmap_mode="r")
    header, records = record(name, acq, codes)
    tools = baseline.tools()
    header = replace(
        header,
        sources=(src["pyrx"], src["fpgamodel"]),
        tools=f"python {tools['python']} numpy {tools['numpy']} {tools['libc']}",
    )
    stream.write(out / f"{name}.stream", header, records)
    last = records[-1]
    ended = f"ended ({int(last['ended'])}) at epoch {int(last['epoch'])}" if last["ended"] else "locked"
    return (
        f"{name}: {len(records)} dumps, {ended}, {int(records['fading'].sum())} held, "
        f"{int(((records['events'] & EV_COAST) != 0).sum())} sums coasted, {time.time() - t0:.0f} s"
    )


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
        acq = baseline.read(captures() / ACQ / f"{set_name}.acq")
        names = freeze_set.tracks(set_name, acq, loops_only=True)
        jobs += [(n, acq, str(args.out), src) for n in names]
    if args.only is not None:
        unknown = set(args.only) - {j[0] for j in jobs}
        if unknown:
            raise SystemExit(f"no such track: {sorted(unknown)}")
        jobs = [j for j in jobs if j[0] in args.only]
    work = args.out / "work"
    work.mkdir(parents=True, exist_ok=True)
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
