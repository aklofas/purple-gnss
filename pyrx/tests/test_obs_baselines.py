"""The observation builders against their reference observations: pyrx at this checkout, run
on the reference tracks, gives every field of every reference observation file byte for byte.

The reference observations were made once (`freeze_obs.py`) from the reference tracks and are
kept beside them, under `loops/frozen/obs/` of the captures directory;
`golden/obs_baselines.sha256` lists their digests. They are never made again to fit a change:
a field that differs here is a change of what the builders give. `PYRX_OBS_BASELINE` names
another directory to read the files from (files made by this checkout and not yet kept);
their digests are then not compared with the list.
"""

import hashlib
import os
from pathlib import Path

import baseline
import freeze_obs
import numpy as np
import pytest
from conftest import capture_file

FROZEN = "loops/frozen/obs"
DIGESTS = Path(__file__).parent / "golden" / "obs_baselines.sha256"
LISTED = dict(reversed(line.split()) for line in DIGESTS.read_text().splitlines())
VALUES = ("pseudorange", "carrier_phase", "doppler", "cn0", "lli")


def _reference(captures, name: str) -> Path:
    override = os.environ.get("PYRX_OBS_BASELINE")
    if override:
        return Path(override) / f"{name}.obsb"
    return capture_file(captures, f"{FROZEN}/{name}.obsb")


@pytest.mark.parametrize("name", freeze_obs.NAMES)
def test_the_observations_are_the_frozen_ones(name, captures):
    path = _reference(captures, name)
    if not os.environ.get("PYRX_OBS_BASELINE"):
        assert hashlib.sha256(path.read_bytes()).hexdigest() == LISTED[f"obs/{name}.obsb"], name
        kept = {p.name for p in path.parent.iterdir()}
        assert kept == {f"{n}.obsb" for n in freeze_obs.NAMES}  # nothing beside the listed files
    difference = baseline.first_difference(
        baseline.read(path), freeze_obs.build(*freeze_obs.parse(name))
    )
    assert difference is None, f"{name}: {difference} (the reference against this checkout)"


def _dropped_epoch(fields: dict, i: int) -> dict:
    """The fields without L1 epoch `i`."""
    out = dict(fields)
    count = fields["l1_count"]
    lo = int(count[:i].sum())
    keep = np.ones(int(count.sum()), dtype=bool)
    keep[lo : lo + int(count[i])] = False
    for name in ("l1_week", "l1_tow", "l1_count"):
        out[name] = np.delete(fields[name], i)
    for name in ("l1_prn", *(f"l1_{v}" for v in VALUES)):
        out[name] = fields[name][keep]
    return out


@pytest.mark.parametrize(
    "control", ["a flag", "a phase withheld", "an epoch dropped", "two signals swapped"]
)
def test_each_kind_of_difference_is_named(control, captures):
    """Each change alone must be reported, by the field it lands in."""
    want = baseline.read(_reference(captures, "drive-1s"))
    got = {name: None if value is None else value.copy() for name, value in want.items()}
    assert baseline.first_difference(want, got) is None
    if control == "a flag":
        got["l1_lli"][40] ^= 1
        assert baseline.first_difference(want, got).startswith("l1_lli[40]")
    elif control == "a phase withheld":
        row, column = np.argwhere(np.isfinite(want["joint_carrier_phase"]))[25]
        got["joint_carrier_phase"][row, column] = np.nan
        found = baseline.first_difference(want, got)
        assert found.startswith(f"joint_carrier_phase[{row}, {column}]"), found
    elif control == "an epoch dropped":
        found = baseline.first_difference(want, _dropped_epoch(want, 3))
        assert found.startswith("l1_week: shape"), found
    else:
        for name in (f"joint_{v}" for v in VALUES):
            got[name][:, [1, 2]] = want[name][:, [2, 1]]
        found = baseline.first_difference(want, got)
        assert found.startswith("joint_pseudorange["), found


@pytest.mark.parametrize("name", freeze_obs.NAMES)
def test_the_baseline_holds_what_the_builders_give(name, captures):
    """Counted over the builders' own output, cell by cell: a flattening that loses a row or
    a column would give other counts."""
    fields = baseline.read(_reference(captures, name))
    run, epochs, joint = freeze_obs.observations(*freeze_obs.parse(name))
    assert (float(fields["rx0"]), int(fields["first"]), int(fields["last"])) == (
        run.rx0,
        run.first,
        run.last,
    )
    assert len(fields["l1_tow"]) == len(epochs) == len(fields["joint_tow"]) == len(joint)
    l1 = [o for e in epochs for o in e.obs]
    assert len(fields["l1_prn"]) == len(l1)
    assert int(np.isfinite(fields["l1_carrier_phase"]).sum()) == sum(
        np.isfinite(o.carrier_phase) for o in l1
    )
    assert int(fields["l1_lli"].sum()) == sum(o.lli for o in l1)
    signals = [s.decode() for s in fields["signals"]]
    assert tuple(signals) == joint[0].signals
    assert len(fields["joint_sats"]) == sum(len(o.sats) for o in joint)
    for j, signal in enumerate(signals):
        for value in VALUES[:4]:
            kept = int(np.isfinite(fields[f"joint_{value}"][:, j]).sum())
            given = sum(int(np.isfinite(getattr(o, value)[:, j]).sum()) for o in joint)
            assert kept == given, (signal, value)
        assert np.isfinite(fields["joint_pseudorange"][:, j]).any(), signal
        assert int(fields["joint_lli"][:, j].sum()) == sum(int(o.lli[:, j].sum()) for o in joint)
