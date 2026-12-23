"""The programs for the NUCLEO-H723ZG build, with each make option, and a generated file is
made again when what it was generated from changes."""

import json
import subprocess

import pytest
from conftest import BUILD, FIRMWARE, make, needs_captures, needs_cross, needs_submodules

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


@pytest.mark.parametrize("bulk", [0, 1])
@pytest.mark.parametrize("set_read", [0, 1])
@pytest.mark.parametrize("quad", [0, 1])
@pytest.mark.parametrize("clock", ["hsi", "pll"])
def test_the_service_builds_under_the_kernel(clock, quad, set_read, bulk):
    needs_cross()
    needs_submodules()
    wanted = (f"CLOCK={clock}", f"QUAD={quad}", "KERNEL=1", f"SET_READ={set_read}", f"BULK={bulk}")
    run = make("build/service.elf", *wanted)
    assert run.returncode == 0, run.stdout + run.stderr
    options = BUILD / "options"
    assert all(f" {option} " in options.read_text() for option in wanted)
    elf = BUILD / "service.elf"
    assert elf.stat().st_mtime >= options.stat().st_mtime
    assert b" KERNEL 0x00000001" in elf.read_bytes()
    names = symbols(elf)
    assert {"vTaskStartScheduler", "xQueueReceive", "link_service_pass"} <= names


def symbols(elf) -> set[str]:
    run = subprocess.run(["arm-none-eabi-nm", str(elf)], capture_output=True, text=True, check=True)
    return {line.split()[-1] for line in run.stdout.splitlines()}


def test_the_kernel_build_has_no_heap():
    needs_cross()
    needs_submodules()
    run = make("build/service.elf", "KERNEL=1", "SET_READ=1", "BULK=1")
    assert run.returncode == 0, run.stdout + run.stderr
    # every task, queue and stack is the program's own static memory
    names = symbols(BUILD / "service.elf")
    assert not names & {"malloc", "_malloc_r", "free", "_free_r", "_sbrk", "_sbrk_r", "pvPortMalloc", "vPortFree"}
    assert {"xTaskCreateStatic", "xQueueGenericCreateStatic"} <= names


def test_the_pass_is_the_one_function_in_both_shells():
    needs_cross()
    needs_submodules()
    for kernel, shell in ((0, "service_bare.c"), (1, "service_rtos.c")):
        run = make("build/service.elf", f"KERNEL={kernel}")
        assert run.returncode == 0, run.stdout + run.stderr
        names = symbols(BUILD / "service.elf")
        assert "link_service_pass" in names and ("vTaskStartScheduler" in names) == bool(kernel)
        # a shell runs the pass through the service program and serves no dump itself
        text = (FIRMWARE / "targets" / "nucleo-h723zg" / shell).read_text()
        assert "service_pass()" in text
        for name in ("link_service_pass", "link_pending", "link_take_dump", "link_commit", "link_check_writes"):
            assert name not in text, f"{shell}: {name}"


def test_a_kernel_that_is_not_one_of_the_two_is_refused():
    run = make("build/service.elf", "KERNEL=2")
    assert run.returncode != 0 and "KERNEL is 0 or 1" in run.stderr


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
