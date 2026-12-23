"""The programs for the NUCLEO-H723ZG build, with each make option, and a generated file is
made again when what it was generated from changes."""

import json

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
    assert f" QUAD={quad} " in options.read_text()
    assert (BUILD / f"{program}.elf").stat().st_mtime >= options.stat().st_mtime


@pytest.mark.parametrize("program", PROGRAMS)
def test_every_program_builds_on_the_pll(program):
    needs_cross()
    needs_submodules()
    if program.startswith("playback"):
        needs_captures()
    run = make(f"build/{program}.elf", "CLOCK=pll", "QUAD=1", "PRESCALER=7")
    assert run.returncode == 0, run.stdout + run.stderr
    options = BUILD / "options"
    assert " CLOCK=pll " in options.read_text()
    assert (BUILD / f"{program}.elf").stat().st_mtime >= options.stat().st_mtime


@pytest.mark.parametrize("quad", [0, 1])
@pytest.mark.parametrize("clock", ["hsi", "pll"])
def test_the_service_builds_for_the_nucleo(clock, quad):
    needs_cross()
    needs_submodules()
    run = make("build/service.elf", f"CLOCK={clock}", f"QUAD={quad}")
    assert run.returncode == 0, run.stdout + run.stderr
    options = BUILD / "options"
    assert f" QUAD={quad} " in options.read_text() and f" CLOCK={clock} " in options.read_text()
    elf = BUILD / "service.elf"
    assert elf.stat().st_mtime >= options.stat().st_mtime
    # the program names itself and says that no kernel runs it
    text = elf.read_bytes()
    assert b"nucleo-evn-service" in text and b" KERNEL 0x00000000" in text


def test_the_pll_build_names_its_clock():
    needs_cross()
    needs_submodules()
    # the banner's string in the program: the link clock's source, and the core's on the PLL
    for clock, names, lacks in (
        ("pll", (b"CLK 200 MHz / ", b"core 520 MHz"), (b"CLK 64 MHz / ",)),
        ("hsi", (b"CLK 64 MHz / ",), (b"CLK 200 MHz / ", b"core 520 MHz")),
    ):
        run = make("build/id.elf", f"CLOCK={clock}")
        assert run.returncode == 0, run.stdout + run.stderr
        text = (BUILD / "id.elf").read_bytes()
        assert all(name in text for name in names) and not any(name in text for name in lacks), clock


def test_a_clock_that_is_not_one_of_the_two_is_refused():
    run = make("build/id.elf", "CLOCK=hse")
    assert run.returncode != 0 and "CLOCK" in run.stderr


def test_the_service_is_built_with_the_slots_asked_for():
    needs_cross()
    needs_submodules()
    for period in (40000, 37500):
        run = make("build/service.elf", f"PERIOD_SAMPLES={period}")
        assert run.returncode == 0, run.stdout + run.stderr
        slots = json.loads((BUILD / "service_slots.json").read_text())
        assert slots["period_samples"] == period and len(slots["slots"]) == 10
        assert f"SERVICE_PERIOD_SAMPLES {period}u" in (BUILD / "service_data.h").read_text()
        assert (BUILD / "service.elf").stat().st_mtime >= (BUILD / "service_data.h").stat().st_mtime


def test_a_changed_generator_input_rebuilds_the_data():
    needs_captures()
    run = make("data")
    assert run.returncode == 0, run.stdout + run.stderr
    generators = ("gen_data.py", "gen_data_l5.py")
    # nothing to do now; with the model's frame code taken as changed, both run again
    current = make("-n", "data")
    assert current.returncode == 0 and not any(g in current.stdout for g in generators), current.stdout
    changed = make("-n", "-W", "../fpga/model/src/fpgamodel/frame.py", "data")
    assert changed.returncode == 0, changed.stderr
    assert [g for g in generators if g in changed.stdout] == list(generators), changed.stdout
