"""PYRX_REQUIRE_CAPTURES: a gate run must fail, not skip, the tests that need the recording,
and must still run the ones that do not."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

FPGA = Path(__file__).resolve().parents[2]
ON_RECORDING = [
    "model/tests/test_compare.py::test_lo_loss_on_recording",
    "model/tests/test_loop.py::test_model_loop_tracks_like_pyrx",
    "tb/test_channel.py::test_channel[ref-recording_200ms]",
    "tb/test_channel.py::test_channel[ref-recording_l5_100ms]",
]


def _pytest(selection, *options, **env):
    """Run pytest on `selection` with only the given switches set, and without the options
    of the run that started it (a `-k` there would deselect the child's one test)."""
    keep = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("PYRX_") and k not in ("PYTEST_ADDOPTS", "FPGA_SLOW")
    }
    command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *options, selection]
    return subprocess.run(
        command, cwd=FPGA, env=keep | env, capture_output=True, text=True, check=False
    )


@pytest.mark.parametrize("selection", ON_RECORDING)
@pytest.mark.parametrize("gate", [None, "", "0"])
def test_a_missing_recording_skips_without_the_gate(selection, gate):
    run = _pytest(selection, **({} if gate is None else {"PYRX_REQUIRE_CAPTURES": gate}))
    assert run.returncode == 0 and "1 skipped" in run.stdout, run.stdout


@pytest.mark.parametrize("selection", ON_RECORDING)
@pytest.mark.parametrize("captures", [None, "empty"])
def test_a_missing_recording_fails_under_the_gate(selection, captures, tmp_path):
    env = {"PYRX_REQUIRE_CAPTURES": "1"}
    if captures:  # a directory that does not hold the recording
        env["PYRX_CAPTURES"] = str(tmp_path)
    run = _pytest(selection, **env)
    assert run.returncode == 1 and "PYRX_REQUIRE_CAPTURES is set" in run.stdout, run.stdout
    assert "skipped" not in run.stdout


BOTH_RECORDINGS = "tb/test_core.py::test_core[n3-recording_l1_on_input_0_l5_and_e5a_on_input_1]"
RECORDINGS = ("L1_20211226_082401_24MHz_I.bin", "L5_20211226_082401_24MHz_IQ.bin")


@pytest.mark.parametrize("held", [0, 1])
def test_a_case_on_both_recordings_needs_each_of_them(held, tmp_path):
    # a directory with one of the two files: the case names the other one, skipped without
    # the gate and failed under it
    (tmp_path / RECORDINGS[held]).touch()
    run = _pytest(BOTH_RECORDINGS, PYRX_CAPTURES=str(tmp_path))
    assert run.returncode == 0 and "1 skipped" in run.stdout, run.stdout
    run = _pytest(BOTH_RECORDINGS, PYRX_CAPTURES=str(tmp_path), PYRX_REQUIRE_CAPTURES="1")
    assert run.returncode == 1 and "skipped" not in run.stdout, run.stdout
    assert f"the recording {RECORDINGS[1 - held]} (PYRX_REQUIRE_CAPTURES is set)" in run.stdout


@pytest.mark.parametrize("slow", [None, "", "0"])
def test_the_closed_loop_runs_are_skipped_unless_asked_for(slow, tmp_path):
    # with both recordings there (empty here: a run that started would fail on them)
    for name in RECORDINGS:
        (tmp_path / name).touch()
    env = {"PYRX_CAPTURES": str(tmp_path)} | ({} if slow is None else {"FPGA_SLOW": slow})
    run = _pytest("tb/test_loop.py", "-rs", **env)
    assert run.returncode == 0 and "passed" not in run.stdout, run.stdout
    assert "set FPGA_SLOW=1" in run.stdout, run.stdout


def test_every_model_test_on_a_recording_carries_the_mark(request):
    # so that `-m needs_captures` selects them with the benches' cases; the `captures` fixture
    # is what skips or fails them
    here = Path(__file__).parent
    unmarked = [
        item.nodeid
        for item in request.session.items
        if item.path.parent == here
        and "captures" in item.fixturenames
        and "captures" not in getattr(item, "callspec", item).__dict__.get("params", {})
        and not item.get_closest_marker("needs_captures")
    ]
    assert not unmarked


def test_child_runs_do_not_take_the_parent_run_s_options(monkeypatch):
    monkeypatch.setenv("PYTEST_ADDOPTS", "-k no_test_has_this_name")
    run = _pytest("tb/test_build_cache.py")
    assert run.returncode == 0 and "passed" in run.stdout, run.stdout + run.stderr


def test_the_gate_leaves_tests_that_need_no_recording_running():
    run = _pytest("tb/test_regmap.py", PYRX_REQUIRE_CAPTURES="1")
    assert run.returncode == 0 and "passed" in run.stdout, run.stdout + run.stderr
