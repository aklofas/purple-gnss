"""Make the reference observations: what pyrx's builders give from the reference tracks of a
set, at an epoch interval, as a baseline file.

    python pyrx/tests/freeze_obs.py OUT [--only NAME ...]

writes `OUT/<set>-<grid>.obsb` for the sets of `freeze_set` and the grids `1s` and `100ms`.
PYRX_CAPTURES names the recordings' directory, whose `loops/frozen/` holds the reference
tracks. Nothing is tracked here: the tracks are read, the navigation data decoded from them
and the observations built, so a file is a function of the tracks and of this checkout's
builders. The files hold the digest of the source tree that made them and nothing that
depends on the run.

A file's fields: the receiver clock and the epoch grid (`rx0`, `first`, `last`, `weeks_on`,
`origin_week`); the L1 C/A epochs one after another (`l1_week`, `l1_tow` and `l1_count` per
epoch, then per observation `l1_prn` and the five values); and the joint observations
(`signals`; `joint_week`, `joint_tow` and `joint_count` per epoch; per satellite of an epoch
`joint_sats` and a row of each value, one column a signal).
"""

import argparse
import sys
from functools import cache
from pathlib import Path

import baseline
import freeze
import freeze_set
import numpy as np

from pyrx.navdecode import decode_lnav
from pyrx.observables import joint_observables, l1_observables, prepare

GRIDS = {"1s": 1.0, "100ms": 0.1}
NAMES = tuple(f"{set_name}-{grid}" for set_name in freeze_set.SETS for grid in GRIDS)
VALUES = ("pseudorange", "carrier_phase", "doppler", "cn0", "lli")


def parse(name: str) -> tuple[str, float]:
    """(set, interval in s) of a reference observation file's name."""
    set_name, _, grid = name.partition("-")
    if name not in NAMES:
        raise ValueError(f"{name} is no observation file of the sets")
    return set_name, GRIDS[grid]


@cache
def _decoded(set_name: str):
    """A set's reference tracks by signal, in the order of its acquisition file, and the
    decodes of its L1 C/A tracks."""
    frozen = freeze.captures() / "loops" / "frozen"
    acq = baseline.read(frozen / "acq" / f"{set_name}.acq")
    by: dict[str, list] = {signal: [] for signal in freeze_set.SETS[set_name].signals}
    for name in freeze_set.tracks(set_name, acq):
        track = baseline.to_track(baseline.read(frozen / "tracks" / f"{name}.track"))
        by[freeze_set.parse(name)[1]].append(track)
    return by, [decode_lnav(tr) for tr in by["L1CA"]]


def observations(set_name: str, interval: float):
    """(the prepared run, its L1 C/A epochs, the joint observations with every pilot signal
    of the set) from the set's reference tracks."""
    by, lnavs = _decoded(set_name)
    pilot_signals = tuple(s for s in ("L5", "E5A", "E1") if s in by)
    run = prepare(by["L1CA"], lnavs, interval)
    epochs = l1_observables(run, None)
    pilots = [tr for signal in pilot_signals for tr in by[signal]]
    return run, epochs, joint_observables(run, epochs, pilots, pilot_signals)


def check_joint(joint) -> None:
    """Refuse joint observations that the file's layout would not hold as they are. The file
    names the signals once and a satellite in three characters, and writes the values in
    one type: an epoch with other signals than the first's, a longer label, a matrix of
    another shape or an array of another type than the builders declare (float64, and
    numpy's own integer for the indicator) would be written as if it were the expected one.
    """
    signals = joint[0].signals
    for i, o in enumerate(joint):
        if o.signals != signals:
            raise ValueError(f"epoch {i}: signals {o.signals} where the first has {signals}")
        long = [s for s in (*o.sats, *o.signals) if len(s) != 3]
        if long:
            raise ValueError(f"epoch {i}: {long[0]!r} is no label of three characters")
        for value in VALUES:
            a = getattr(o, value)
            dtype = np.dtype(int if value == "lli" else np.float64)
            if a.shape != (len(o.sats), len(signals)) or a.dtype != dtype:
                raise ValueError(
                    f"epoch {i}: {value} is {a.dtype} of shape {a.shape}, not {dtype} of "
                    f"shape {(len(o.sats), len(signals))}"
                )


def build(set_name: str, interval: float) -> dict:
    """The fields of a set's reference observation file at an epoch interval."""
    run, epochs, joint = observations(set_name, interval)
    check_joint(joint)
    l1 = [o for e in epochs for o in e.obs]
    fields = {
        "rx0": np.float64(run.rx0),
        "first": np.int64(run.first),
        "last": np.int64(run.last),
        "weeks_on": np.int64(run.weeks_on),
        "origin_week": None if run.origin_week is None else np.int64(run.origin_week),
        "l1_week": np.array([e.week for e in epochs], dtype=np.int64),
        "l1_tow": np.array([e.tow for e in epochs], dtype=np.float64),
        "l1_count": np.array([len(e.obs) for e in epochs], dtype=np.int64),
        "l1_prn": np.array([o.prn for o in l1], dtype=np.int64),
    }
    for value in VALUES:
        dtype = np.int64 if value == "lli" else np.float64
        fields[f"l1_{value}"] = np.array([getattr(o, value) for o in l1], dtype=dtype)
    fields["signals"] = np.array([s.encode() for s in joint[0].signals], dtype="S3")
    fields["joint_week"] = np.array([o.week for o in joint], dtype=np.int64)
    fields["joint_tow"] = np.array([o.tow for o in joint], dtype=np.float64)
    fields["joint_count"] = np.array([len(o.sats) for o in joint], dtype=np.int64)
    fields["joint_sats"] = np.array([s.encode() for o in joint for s in o.sats], dtype="S3")
    for value in VALUES:
        dtype = np.int64 if value == "lli" else np.float64
        fields[f"joint_{value}"] = np.concatenate([getattr(o, value) for o in joint]).astype(dtype)
    return fields


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out", type=Path)
    p.add_argument("--only", nargs="+", default=None, metavar="NAME", help="these files only")
    args = p.parse_args(argv)
    names = NAMES if args.only is None else tuple(args.only)
    unknown = set(names) - set(NAMES)
    if unknown:
        raise SystemExit(f"no such observation file: {sorted(unknown)}")
    src = {"pyrx": freeze.sources()["pyrx"]}
    args.out.mkdir(parents=True, exist_ok=True)
    for name in names:
        fields = build(*parse(name))
        baseline.write(args.out / f"{name}.obsb", fields, src, baseline.tools())
        cells = {
            s.decode(): int(np.isfinite(fields["joint_pseudorange"][:, j]).sum())
            for j, s in enumerate(fields["signals"])
        }
        phases = int(np.isfinite(fields["l1_carrier_phase"]).sum())
        print(
            f"{name}: {len(fields['l1_tow'])} epochs, {len(fields['l1_prn'])} L1 observations "
            f"({phases} with a phase), cells {cells}",
            flush=True,
        )


if __name__ == "__main__":
    sys.exit(main())
