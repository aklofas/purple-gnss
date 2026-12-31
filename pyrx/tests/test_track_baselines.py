"""The tracker against its reference tracks: pyrx at this checkout, run on the recordings from
the recorded acquisition results, gives every field of every reference track byte for byte.

The reference tracks were made once (`freeze.py`) and are kept beside the recordings, under
`loops/frozen/` of the captures directory; `golden/track_baselines.sha256` lists their
digests. They are never made again to fit a change: a field that differs here is a change of
what the tracker computes. The parked recordings' tracks of the three signals the hardware
channel tracks, and one Galileo E1 track, run by default; the rest (the other E1 tracks and
the minute of the drive) carry the `slow` mark.
"""

import hashlib
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import baseline
import freeze
import freeze_set
import numpy as np
import pytest
from conftest import capture_file

from pyrx.samples import ArraySamples, read_samples
from pyrx.signalspec import SIGNALS
from pyrx.tracking import track

pytestmark = pytest.mark.usefixtures("this_checkout")

FROZEN = "loops/frozen"
DIGESTS = Path(__file__).parent / "golden" / "track_baselines.sha256"
LISTED = dict(reversed(line.split()) for line in DIGESTS.read_text().splitlines())
TRACKS = [Path(name).stem for name in LISTED if name.startswith("tracks/")]


def _by_default(name: str) -> bool:
    set_name, signal, _ = freeze_set.parse(name)
    first_e1 = next(n for n in TRACKS if freeze_set.parse(n)[1] == "E1")
    return set_name == "parked" and (signal != "E1" or name == first_e1)


def _reference(captures, name: str) -> tuple[dict, dict]:
    """(the acquisition results of the track's set, the reference track's fields)."""
    acq = capture_file(captures, f"{FROZEN}/acq/{freeze_set.parse(name)[0]}.acq")
    reference = capture_file(captures, f"{FROZEN}/tracks/{name}.track")
    return baseline.read(acq), baseline.read(reference)


def _recording(captures, name: str) -> None:
    """Skip the test, or fail it by the switch, when the recording a track is run on is not
    there: the tracker opens it by its own path."""
    set_name, signal, _ = freeze_set.parse(name)
    capture_file(captures, freeze_set.source(set_name, freeze_set.BAND[signal]).name)


def test_the_frozen_files_are_the_ones_recorded(captures):
    assert len(TRACKS) == 42 and sum(name.startswith("acq/") for name in LISTED) == 2
    for name, digest in LISTED.items():
        path = capture_file(captures, f"{FROZEN}/{name}")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, name
    kept = {
        p.relative_to(captures / FROZEN).as_posix()
        for folder in ("acq", "tracks")
        for p in (captures / FROZEN / folder).iterdir()
    }
    assert kept == set(LISTED)  # nothing beside the listed files


@pytest.mark.parametrize(
    "name",
    [pytest.param(n, marks=() if _by_default(n) else pytest.mark.slow) for n in TRACKS],
)
def test_the_track_equals_its_baseline(name, captures):
    acq, want = _reference(captures, name)
    _recording(captures, name)
    difference = baseline.first_difference(want, baseline.from_track(freeze.run_track(name, acq)))
    assert difference is None, f"{name}: {difference} (the reference against this checkout)"


def test_the_default_run_holds_the_parked_tracks_and_one_e1_track():
    by_default = [n for n in TRACKS if _by_default(n)]
    signals = [freeze_set.parse(n)[1] for n in by_default]
    assert {s: signals.count(s) for s in set(signals)} == {"L1CA": 7, "L5": 5, "E5A": 7, "E1": 1}
    assert len(TRACKS) - len(by_default) == 22


def _short_track(captures, name: str, turned: int | None = None):
    """pyrx's track of the first 0.2 s of a parked satellite, from the samples in memory;
    with `turned`, the sign of that one sample is turned first."""
    set_name, signal, prn = freeze_set.parse(name)
    rec = freeze_set.source(set_name, freeze_set.BAND[signal])
    x = read_samples(capture_file(captures, rec.name), freeze_set.FS, rec.iq, 0.0, 0.2)
    if turned is not None:
        x[turned] = -x[turned]
    acq = baseline.read(capture_file(captures, f"{FROZEN}/acq/{set_name}.acq"))
    seed = freeze_set.seed(acq, signal, prn)
    return track(ArraySamples(x, freeze_set.FS), rec.f_if, SIGNALS[signal], prn, *seed)


@pytest.mark.parametrize("control", ["a flag", "an input sign", "an array's type"])
def test_the_gate_bites(control, captures):
    """Each change alone must be reported, by the field it lands in."""
    name = TRACKS[0]
    if control == "an input sign":
        # one sample of the recording with its sign turned, in the tracker's own run
        clean = _short_track(captures, name)
        sample = round(clean.t[100] * freeze_set.FS) + 5000  # inside epoch 100
        changed = _short_track(captures, name, turned=sample)
        difference = baseline.first_difference(
            baseline.from_track(clean), baseline.from_track(changed)
        )
        assert difference.startswith("corr[100, 0]"), difference
        return
    want = _reference(captures, name)[1]
    got = dict(want)
    if control == "a flag":
        got["held"] = want["held"].copy()
        got["held"][2500] = not got["held"][2500]
        assert baseline.first_difference(want, got).startswith("held[2500]")
    else:
        got["cn0"] = want["cn0"].astype(np.float32)
        assert baseline.first_difference(want, got).startswith("cn0: type <f8 against <f4")
    assert baseline.first_difference(want, dict(want)) is None


def _difference_of_a_run(job) -> str | None:
    """In the process it is called in: where the track made there differs from the reference."""
    name, acq, want = job
    return baseline.first_difference(want, baseline.from_track(freeze.run_track(name, acq)))


@pytest.mark.slow
def test_two_runs_give_the_same_bytes(captures):
    # one track from two processes at once, each beside the other's load, and once more
    # alone in this process: each against the reference field by field, so that two runs
    # which are wrong in the same way do not pass for being equal
    name = TRACKS[0]
    acq, want = _reference(captures, name)
    _recording(captures, name)
    job = (name, acq, want)
    with ProcessPoolExecutor(2, mp_context=get_context("spawn")) as pool:
        first, second = pool.map(_difference_of_a_run, [job] * 2)
    assert (first, second) == (None, None)
    assert _difference_of_a_run(job) is None


@pytest.mark.parametrize("required", [False, True])
def test_a_track_whose_recording_is_missing_skips_or_fails_by_the_switch(
    required, captures, tmp_path, monkeypatch
):
    # a captures directory with the reference files and without the recording
    name = TRACKS[0]
    for kept in (f"acq/{freeze_set.parse(name)[0]}.acq", f"tracks/{name}.track"):
        (tmp_path / FROZEN / kept).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / FROZEN / kept).symlink_to(capture_file(captures, f"{FROZEN}/{kept}"))
    monkeypatch.setenv("PYRX_CAPTURES", str(tmp_path))
    monkeypatch.setenv("PYRX_REQUIRE_CAPTURES", "1" if required else "")
    outcome = pytest.fail.Exception if required else pytest.skip.Exception
    with pytest.raises(outcome, match="recording .* not found"):
        test_the_track_equals_its_baseline(name, tmp_path)


def test_a_pyrx_of_another_checkout_is_named(monkeypatch):
    assert freeze.foreign_pyrx() is None
    monkeypatch.setattr(freeze.pyrx, "__file__", "/elsewhere/pyrx/src/pyrx/__init__.py")
    assert freeze.foreign_pyrx().startswith("pyrx is imported from /elsewhere/pyrx/src, not from ")
    with pytest.raises(SystemExit, match="/elsewhere/pyrx/src"):
        freeze.sources()
