"""The observation builders against their reference observations: pyrx at this checkout, run
on the reference tracks, gives every field of every reference observation file byte for byte.

The reference observations were made once (`freeze_obs.py`) from the reference tracks and are
kept beside them, under `loops/frozen/obs/` of the captures directory;
`golden/obs_baselines.sha256` lists their digests. They are never made again to fit a change:
a field that differs here is a change of what the builders give. `PYRX_OBS_BASELINE` names
another directory to read the files from (files made by this checkout and not yet kept);
their digests are then not compared with the list, so a run under `PYRX_REQUIRE_CAPTURES`
refuses the variable: a gate compares with the recorded files.
"""

import dataclasses
import hashlib
import os
from pathlib import Path

import baseline
import freeze_obs
import freeze_set
import numpy as np
import pytest
from conftest import capture_file, env_switch

pytestmark = pytest.mark.usefixtures("this_checkout")

FROZEN = "loops/frozen/obs"
DIGESTS = Path(__file__).parent / "golden" / "obs_baselines.sha256"
LISTED = dict(reversed(line.split()) for line in DIGESTS.read_text().splitlines())
VALUES = ("pseudorange", "carrier_phase", "doppler", "cn0", "lli")


def _reference(captures, name: str) -> Path:
    override = os.environ.get("PYRX_OBS_BASELINE")
    if override:
        if env_switch("PYRX_REQUIRE_CAPTURES"):
            pytest.fail("PYRX_OBS_BASELINE names other files than the recorded ones")
        return Path(override) / f"{name}.obsb"
    return capture_file(captures, f"{FROZEN}/{name}.obsb")


def _tracks(captures, name: str) -> None:
    """Skip the test, or fail it by the switch, when a reference track the observations are
    built from is not there: the builders' rig opens them by its own paths."""
    set_name = freeze_obs.parse(name)[0]
    acq = capture_file(captures, f"loops/frozen/acq/{set_name}.acq")
    for track in freeze_set.tracks(set_name, baseline.read(acq)):
        capture_file(captures, f"loops/frozen/tracks/{track}.track")


@pytest.mark.parametrize("name", freeze_obs.NAMES)
def test_the_observations_are_the_frozen_ones(name, captures):
    path = _reference(captures, name)
    _tracks(captures, name)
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
    _tracks(captures, name)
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


@pytest.mark.parametrize(
    ("control", "says"),
    [
        ("the signals of the second epoch", "epoch 1: signals"),
        ("a label of four characters", "epoch 1: 'E02X' is no label"),
        ("an indicator of another width", "epoch 1: lli is int32"),
        ("a column short", "epoch 1: doppler is float64 of shape"),
    ],
)
def test_the_file_s_layout_refuses_what_it_would_not_hold(control, says, captures, monkeypatch):
    """The file names the signals once, a satellite in three characters and each value in one
    type: observations that differ in one of these after the first epoch are refused, where
    written out they would equal the reference."""
    name = freeze_obs.NAMES[0]
    _tracks(captures, name)
    run, epochs, joint = freeze_obs.observations(*freeze_obs.parse(name))
    o = joint[1]
    if control == "the signals of the second epoch":
        changed = dataclasses.replace(o, signals=(o.signals[1], o.signals[0], *o.signals[2:]))
    elif control == "a label of four characters":
        changed = dataclasses.replace(o, sats=(o.sats[0] + "X", *o.sats[1:]))
    elif control == "an indicator of another width":
        changed = dataclasses.replace(o, lli=o.lli.astype(np.int32))
    else:
        changed = dataclasses.replace(o, doppler=o.doppler[:, :-1])
    monkeypatch.setattr(
        freeze_obs, "observations", lambda *_: (run, epochs, [joint[0], changed, *joint[2:]])
    )
    with pytest.raises(ValueError, match=says):
        freeze_obs.build(*freeze_obs.parse(name))
    monkeypatch.undo()
    freeze_obs.check_joint(joint)


@pytest.mark.parametrize("required", [False, True])
def test_observations_whose_track_is_missing_skip_or_fail_by_the_switch(
    required, captures, tmp_path, monkeypatch
):
    # a captures directory with the reference observations and one track of the set missing
    name = freeze_obs.NAMES[0]
    set_name = freeze_obs.parse(name)[0]
    acq = baseline.read(capture_file(captures, f"loops/frozen/acq/{set_name}.acq"))
    tracks = [f"tracks/{t}.track" for t in freeze_set.tracks(set_name, acq)]
    kept = [f"acq/{set_name}.acq", *tracks[:-1], *(f"obs/{n}.obsb" for n in freeze_obs.NAMES)]
    for file in kept:
        (tmp_path / "loops/frozen" / file).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "loops/frozen" / file).symlink_to(captures / "loops/frozen" / file)
    monkeypatch.setenv("PYRX_CAPTURES", str(tmp_path))
    monkeypatch.setenv("PYRX_REQUIRE_CAPTURES", "1" if required else "")
    monkeypatch.delenv("PYRX_OBS_BASELINE", raising=False)
    outcome = pytest.fail.Exception if required else pytest.skip.Exception
    with pytest.raises(outcome, match=f"recording loops/frozen/{tracks[-1]} not found"):
        test_the_observations_are_the_frozen_ones(name, tmp_path)


def test_a_gate_run_refuses_other_reference_files(captures, tmp_path, monkeypatch):
    monkeypatch.setenv("PYRX_OBS_BASELINE", str(tmp_path))
    monkeypatch.setenv("PYRX_REQUIRE_CAPTURES", "1")
    with pytest.raises(pytest.fail.Exception, match="PYRX_OBS_BASELINE names other files"):
        _reference(captures, freeze_obs.NAMES[0])
    monkeypatch.setenv("PYRX_REQUIRE_CAPTURES", "")
    assert _reference(captures, freeze_obs.NAMES[0]) == tmp_path / f"{freeze_obs.NAMES[0]}.obsb"
