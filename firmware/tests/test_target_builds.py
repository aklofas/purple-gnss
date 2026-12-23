"""The programs for the NUCLEO-H723ZG build, with each make option, and a generated file is
made again when what it was generated from changes."""

import pytest
from conftest import BUILD, make, needs_captures, needs_cross, needs_submodules

PROGRAMS = ("id", "playback", "playback_l5", "corrupt")


@pytest.mark.parametrize("quad", [0, 1])
@pytest.mark.parametrize("program", PROGRAMS)
def test_every_program_builds_for_the_nucleo(program, quad):
    needs_cross()
    needs_submodules()
    if program.startswith("playback"):
        needs_captures()
    run = make(f"build/{program}.elf", f"QUAD={quad}")
    assert run.returncode == 0, run.stdout + run.stderr
    # linked since the options last changed, so with the lanes asked for
    options = BUILD / "options"
    assert f" {quad} " in options.read_text()
    assert (BUILD / f"{program}.elf").stat().st_mtime >= options.stat().st_mtime


def test_a_changed_generator_input_rebuilds_the_data():
    needs_captures()
    run = make("data", "vectors")
    assert run.returncode == 0, run.stdout + run.stderr
    generators = ("gen_data.py", "gen_data_l5.py", "gen_vectors.py")
    # nothing to do now; with the model's frame code taken as changed, all three run again
    current = make("-n", "data", "vectors")
    assert current.returncode == 0 and not any(g in current.stdout for g in generators), current.stdout
    changed = make("-n", "-W", "../fpga/model/src/fpgamodel/frame.py", "data", "vectors")
    assert changed.returncode == 0, changed.stderr
    assert [g for g in generators if g in changed.stdout] == list(generators), changed.stdout
