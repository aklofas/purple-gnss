"""The programs for the NUCLEO-H723ZG build, with each make option, and a built or generated
file is made again when what it was made from changes."""

import json
import os
import re
import shutil
import subprocess
import sys

import pytest
from conftest import (
    BUILD,
    FIRMWARE,
    make,
    needs_captures,
    needs_cross,
    needs_record,
    needs_submodules,
)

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


@pytest.mark.parametrize(("program", "option", "compiled_with"), [
    ("id", "HEADER_ALT=1", "-DOSPI_HEADER_ALT=1 "),
    ("id", "SSHIFT=1", "-DOSPI_SSHIFT=1 "),
    ("id", "IOSPEED=0", "-DLINK_IO_SPEED=0 "),
    ("id", "IOSPEED=3", "-DLINK_IO_SPEED=3 "),
    ("playback_l5", "PILOT=e5a", None),
    ("service", "SECONDS=120", "-DSERVICE_SECONDS=120 "),
    ("service", "STANDIN=0", "-DSERVICE_STANDIN=0 "),
])  # fmt: skip
def test_a_program_builds_with_each_option_of_the_lanes_and_the_run(program, option, compiled_with):
    needs_cross()
    needs_submodules()
    if program.startswith("playback"):
        needs_captures()
    run = make(f"build/{program}.elf", option)
    assert run.returncode == 0, run.stdout + run.stderr
    # the option reached the compiler (a warning is an error of the build)
    if compiled_with:
        assert compiled_with in (BUILD / "flags").read_text()
    else:
        assert (BUILD / "obj" / "playback_l5.d").read_text().count("build/data_e5a.h") >= 1
    options = BUILD / "options"
    assert f" {option} " in options.read_text()
    assert (BUILD / f"{program}.elf").stat().st_mtime >= options.stat().st_mtime


def test_the_chain_s_bench_row_builds_as_the_readme_writes_it():
    # one row of the bench in full: the chain under the kernel with the DMA mover, the
    # lanes' settings of the board and a run of two minutes
    needs_cross()
    needs_submodules()
    needs_record()
    (row,) = re.findall(r"^O10 (.+)$", (FIRMWARE / "README.md").read_text(), flags=re.MULTILINE)
    assert {"MOVER=dma", "OBS=1", "KERNEL=1", "SSHIFT=1", "IOSPEED=0", "SECONDS=120"} <= set(row.split())
    run = make("build/service.elf", *row.split())
    assert run.returncode == 0, run.stdout + run.stderr
    built = (BUILD / "options").read_text() + f" OBS_HZ={(BUILD / 'session').read_text().strip()} "
    assert [word for word in row.split() if f" {word} " not in built] == []
    assert {"obsx_dump", "vTaskStartScheduler", "MDMA_IRQHandler"} <= symbols(BUILD / "service.elf")
    assert flash(BUILD / "service.elf") < 1024 * 1024


def test_a_program_is_built_again_for_another_console_rate():
    needs_cross()
    needs_submodules()
    options = BUILD / "options"
    images = []
    for rate in ("BAUD=115200", "BAUD=230400"):
        run = make("build/id.elf", rate)
        assert run.returncode == 0, run.stdout + run.stderr
        assert f" {rate} " in options.read_text()
        assert (BUILD / "id.elf").stat().st_mtime >= options.stat().st_mtime
        # the program's OPTIONS line names it, after the link's seven
        assert b" BAUD \0" in (BUILD / "id.elf").read_bytes()
        dump = subprocess.run(["arm-none-eabi-objcopy", "-O", "binary", str(BUILD / "id.elf"), "/dev/stdout"],
                              capture_output=True, check=True)  # fmt: skip
        images.append(dump.stdout)
    # the rate is in the image: the port's divisor is another
    assert len(images[0]) == len(images[1]) and images[0] != images[1]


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


PROBE = """extern unsigned _sdata, _edata;
%s volatile int odd = 0x1234;
volatile int plain = 7;
__attribute__((section(".isr_vector"), used)) const unsigned vectors[2] = {0, 0};
void Reset_Handler(void) { for (;;) { plain += odd; } }
"""


@pytest.mark.parametrize(("section", "links"), [(None, True), (".mydata", False), (".ramdata", False)])
def test_a_section_the_linker_script_does_not_name_fails_the_link(tmp_path, section, links):
    # The linker places a section without a rule by its flags and says nothing: initialized
    # data under another name would lie outside what the start code copies. The programs'
    # link flags make that an error.
    needs_cross()
    needs_submodules()
    assert make("build/id.elf").returncode == 0
    ldflags = (BUILD / "flags").read_text().split("|")[-1].split()
    assert "-Wl,--orphan-handling=error" in ldflags
    source = tmp_path / "probe.c"
    source.write_text(PROBE % (f'__attribute__((section("{section}"), used))' if section else ""))
    arch = [word for word in ldflags if word.startswith("-m")]
    subprocess.run(["arm-none-eabi-gcc", *arch, "-O2", "-std=c11", "-c", source, "-o", tmp_path / "probe.o"], check=True)
    run = subprocess.run(["arm-none-eabi-gcc", tmp_path / "probe.o", *ldflags, "-o", tmp_path / "probe.elf"],
                         cwd=FIRMWARE, capture_output=True, text=True, check=False)  # fmt: skip
    assert (run.returncode == 0) == links, run.stderr
    if not links:
        assert f"unplaced orphan section `{section}'" in run.stderr


@pytest.mark.parametrize("program", ["id", "service"])
def test_a_fault_has_the_board_s_handler_and_its_line(program):
    # the device's start file gives every handler that is not defined one empty loop: a
    # fault would end the console without a word
    needs_cross()
    needs_submodules()
    run = make(f"build/{program}.elf", "KERNEL=1")
    assert run.returncode == 0, run.stdout + run.stderr
    elf = BUILD / f"{program}.elf"
    names = table(elf)
    (hard,), (default,), (bus,) = names["HardFault_Handler"], names["Default_Handler"], names["BusFault_Handler"]
    assert hard[0] != default[0] and bus[0] == default[0] and "fault_report" in names
    assert b"FAULT\0" in elf.read_bytes()
    if program == "service":
        # and the kernel's shell reads each task's stack mark
        assert "uxTaskGetStackHighWaterMark" in names and "service_stacks" in names


def flash(elf) -> int:
    """The bytes of flash a program takes: its code and constants, and its data's first values."""
    run = subprocess.run(["arm-none-eabi-size", str(elf)], capture_output=True, text=True, check=True)
    text, data = run.stdout.splitlines()[1].split()[:2]
    return int(text) + int(data)


@pytest.mark.parametrize("kernel", [0, 1])
def test_the_service_builds_with_the_loops(kernel, capsys):
    needs_cross()
    needs_submodules()
    needs_record()
    elf, row = BUILD / "service.elf", (f"KERNEL={kernel}", "QUAD=1", "CLOCK=pll")
    run = make("build/service.elf", *row)
    assert run.returncode == 0, run.stdout + run.stderr
    # the default build has no loop in it
    assert not symbols(elf) & {"loop_update", "loop_init", "loops_dump", "excerpts"}
    without = flash(elf)
    run = make("build/service.elf", *row, "LOOPS=1")
    assert run.returncode == 0, run.stdout + run.stderr
    assert " LOOPS=1 " in (BUILD / "options").read_text()
    names = symbols(elf)
    assert {"loop_update", "loop_init", "loop_late_commit", "loops_dump", "loops_verdict", "loops_second"} <= names
    assert ("vTaskStartScheduler" in names) == bool(kernel)
    with_loops = flash(elf)
    with capsys.disabled():
        print(f"\nservice with the loops, KERNEL={kernel}: {with_loops} bytes of flash, "
              f"{with_loops - without} more than without")  # fmt: skip
    # three excerpts of 6,900 dumps at 24 bytes, and the loops' code
    assert 3 * 6900 * 24 < with_loops - without < 3 * 6900 * 24 + 40_000
    # a shorter excerpt is a build of its own
    run = make("build/service.elf", *row, "LOOPS=1", "EXCERPT_DUMPS=100")
    assert run.returncode == 0, run.stdout + run.stderr
    assert 3 * 100 * 24 < flash(elf) - without < 3 * 100 * 24 + 40_000


def test_loops_that_are_not_on_or_off_are_refused():
    run = make("build/service.elf", "LOOPS=2")
    assert run.returncode != 0 and "LOOPS is 0 or 1" in run.stderr


OBS_ROW = ("QUAD=1", "CLOCK=pll", "LOOPS=1", "SET_READ=1", "OBS=1")


def sections(elf) -> dict[str, int]:
    """The sizes of a program's sections."""
    run = subprocess.run(["arm-none-eabi-size", "-A", str(elf)], capture_output=True, text=True, check=True)
    rows = (line.split() for line in run.stdout.splitlines()[2:])
    return {row[0]: int(row[1]) for row in rows if len(row) == 3}


@pytest.mark.parametrize("hz", [1, 2, 5, 10])
def test_the_service_builds_with_the_observation_chain(hz, capsys):
    needs_cross()
    needs_submodules()
    needs_record()
    elf = BUILD / "service.elf"
    run = make("build/service.elf", "KERNEL=1", *OBS_ROW, f"OBS_HZ={hz}")
    assert run.returncode == 0, run.stdout + run.stderr
    assert " OBS=1 " in (BUILD / "options").read_text()
    names = symbols(elf)
    assert {"obsx_dump", "obsx_strobe", "obsx_work", "nav_dump", "eph_block", "obs_dump", "obs_epoch_ready",
            "fix_solve", "olog_epoch", "console_frame", "loop_update", "vTaskStartScheduler"} <= names  # fmt: skip
    # the excerpt on the grid asked for, and the model's log of it beside the header
    header = (BUILD / "session.h").read_text()
    assert f"#define SESSION_INTERVAL_MS {1000 // hz}u\n" in header and "#define SESSION_SLOTS 10\n" in header
    assert (BUILD / f"session_{hz}.olog").stat().st_mtime >= (BUILD / "session.h").stat().st_mtime - 1
    # inside the megabyte of flash, with the loops' excerpts cut to 1,000 dumps
    assert "#define EXCERPT_DUMPS 1000u\n" in (BUILD / "excerpt.h").read_text()
    size = sections(elf)
    run = subprocess.run(["arm-none-eabi-nm", "-S", str(elf)], capture_output=True, text=True, check=True)
    sized = {f[3]: int(f[1], 16) for f in map(str.split, run.stdout.splitlines()) if len(f) == 4}
    parts = {part: sum(n for name, n in sized.items() if name.startswith(f"session_{part}"))
             for part in ("l1_", "words_", "marks_", "escapes_", "sets", "slots")}  # fmt: skip
    with capsys.disabled():
        print(f"\nservice with the chain, OBS_HZ={hz}: {flash(elf)} bytes of flash of {1024 * 1024}, "
              f"{size['.bss'] + size['.data']} bytes of the DTCM, {size['.axi']} of the AXI SRAM; "
              f"the session excerpt {sum(parts.values())}: {parts}")  # fmt: skip
    # all 30.2 s of the session's ten tracks: the five GPS L1 C/A slots' dumps at four bytes
    # each, the pilots' word changes and marks, the 303 latch sets
    assert parts["l1_"] == 4 * 5 * 30_220 and parts["sets"] == 303 * 336 and sum(parts.values()) < 800_000
    assert flash(elf) < 1024 * 1024 - 32 * 1024
    # the chain's state, all of it one object, is what the AXI SRAM holds; the rest of what
    # starts at zero is in the DTCM, with the main stack's room above it
    found = table(elf)
    data = {name: address for name, places in found.items() for address, kind in places if kind in "bB"}
    outside = {name: address for name, address in data.items() if not 0x20000000 <= address < 0x20020000}
    assert outside == {"x_": 0x24000000} and 100_000 < size[".axi"] < 320 * 1024
    assert size[".bss"] + size[".data"] < 128 * 1024 - 16 * 1024


def test_the_chain_builds_without_a_kernel_and_the_default_build_has_none():
    needs_cross()
    needs_submodules()
    needs_record()
    run = make("build/service.elf", "KERNEL=0", *OBS_ROW)
    assert run.returncode == 0, run.stdout + run.stderr
    names = symbols(BUILD / "service.elf")
    assert {"obsx_work", "fix_solve"} <= names and "vTaskStartScheduler" not in names
    run = make("build/service.elf", "KERNEL=0", "QUAD=1", "CLOCK=pll", "LOOPS=1", "SET_READ=1")
    assert run.returncode == 0, run.stdout + run.stderr
    assert not symbols(BUILD / "service.elf") & {"obsx_dump", "obsx_work", "fix_solve", "nav_dump", "obs_dump"}
    assert ".axi" not in sections(BUILD / "service.elf")
    assert "#define EXCERPT_DUMPS 6900u\n" in (BUILD / "excerpt.h").read_text()


def test_with_the_chain_the_strobe_comes_every_hundred_code_periods():
    needs_cross()
    needs_submodules()
    strobe = "-DSERVICE_MEAS_SAMPLES=2400000u -DSERVICE_SET_US=5000u"
    run = make("-n", "-B", "build/obj/service.o", "build/obj/service_rtos.o", "KERNEL=1", *OBS_ROW, "PERIOD_SAMPLES=24000")
    assert run.returncode == 0, run.stdout + run.stderr
    compiled = [line for line in run.stdout.splitlines() if "-c targets/nucleo-h723zg/service" in line]
    assert len(compiled) == 2 and all(f"-DSERVICE_OBS=1 {strobe} " in line for line in compiled), compiled
    run = make("-n", "-B", "build/obj/service.o", "KERNEL=1", "LOOPS=1", "SET_READ=1", "PERIOD_SAMPLES=24000")
    assert run.returncode == 0 and "-DSERVICE_OBS=0 " in run.stdout and "SERVICE_MEAS_SAMPLES" not in run.stdout
    make("-n", "build/service.elf")  # the stamps of the default options again


@pytest.mark.parametrize(
    "options, reason",
    [
        (("OBS=2",), "OBS is 0 or 1"),
        (("OBS=1",), "OBS=1 needs LOOPS=1 and SET_READ=1"),
        (("OBS=1", "LOOPS=1"), "OBS=1 needs LOOPS=1 and SET_READ=1"),
        (("OBS=1", "SET_READ=1"), "OBS=1 needs LOOPS=1 and SET_READ=1"),
        (("OBS=1", "LOOPS=1", "SET_READ=1", "OBS_HZ=4"), "OBS_HZ is 1, 2, 5 or 10"),
    ],
)
def test_a_chain_that_cannot_be_built_is_refused(options, reason):
    run = make("build/service.elf", *options)
    assert run.returncode != 0 and reason in run.stderr


@pytest.mark.parametrize("option", [
    "PRESCALER=256", "PRESCALER=-1", "PRESCALER=007", "IOSPEED=4", "QUAD=2", "QUAD=", "SSHIFT=2", "HEADER_ALT=2",
    "BAUD=0", "BAUD=fast", "BAUD=-9600", "BAUD=115200 1", "PILOT=l1", "SET_READ=7", "BULK=x", "STANDIN=2",
    "SECONDS=-1", "SECONDS=0", "SECONDS=1.5",
])  # fmt: skip
def test_an_option_outside_its_values_is_refused_in_one_line(option):
    run = make("-n", "build/id.elf", option)
    name, value = option.split("=", 1)
    assert run.returncode != 0 and " -c " not in run.stdout
    assert run.stderr.count("\n") == 1 and f"*** {name} is " in run.stderr and f", not '{value}'.  Stop." in run.stderr


def test_with_the_loops_the_stand_in_is_left_out_or_refused():
    needs_cross()
    needs_submodules()
    for options, standin in ((("LOOPS=1",), 0), (("LOOPS=1", "STANDIN=0"), 0), ((), 1), (("STANDIN=0",), 0)):
        run = make("-n", "-B", "build/obj/service.o", *options)
        assert run.returncode == 0, run.stdout + run.stderr
        compiled = next(line for line in run.stdout.splitlines() if " -c targets/nucleo-h723zg/service.c" in line)
        assert f" -DSERVICE_STANDIN={standin} " in compiled
    run = make("-n", "build/obj/service.o", "LOOPS=1", "STANDIN=1")
    assert run.returncode != 0 and "STANDIN is 0, not '1'" in run.stderr
    make("-n", "build/service.elf")  # the stamps of the default options again


def test_a_generator_s_missing_needs_are_named_in_one_line(tmp_path):
    out = tmp_path / "build"
    # an interpreter without the packages
    run = make(f"BUILD={out}", f"{out}/service_data.h", "PYTHON=true -S -c pass;false")
    said = (run.stdout + run.stderr).splitlines()
    assert run.returncode != 0 and "Traceback" not in run.stdout + run.stderr
    assert [line for line in said if "PYTHON" in line] == [
        "PYTHON is an interpreter that has pyrx and fpgamodel, not 'true -S -c pass;false': make PYTHON=<interpreter>"
    ]
    assert not (out / "service_data.h").exists()
    # no directory of recordings, and one that is not there
    for named in (None, str(tmp_path / "none")):
        env = {k: v for k, v in os.environ.items() if k != "PYRX_CAPTURES"} | ({"PYRX_CAPTURES": named} if named else {})
        run = subprocess.run(["make", "-C", str(FIRMWARE), f"PYTHON={sys.executable}", f"BUILD={out}", f"{out}/excerpt.h"],
                             capture_output=True, text=True, check=False, env=env)  # fmt: skip
        assert run.returncode != 0 and "Traceback" not in run.stderr
        assert f"PYRX_CAPTURES names the recordings' directory, not '{named or ''}': set it in the environment" in run.stderr
        assert not (out / "excerpt.h").exists()


def test_a_kernel_that_is_not_one_of_the_two_is_refused():
    run = make("build/service.elf", "KERNEL=2")
    assert run.returncode != 0 and "KERNEL is 0 or 1" in run.stderr


def table(elf) -> dict[str, list[tuple[int, str]]]:
    """A program's symbols: for each name, the address and the kind of every symbol."""
    run = subprocess.run(["arm-none-eabi-nm", str(elf)], capture_output=True, text=True, check=True)
    found: dict[str, list[tuple[int, str]]] = {}
    for line in run.stdout.splitlines():
        parts = line.split()
        if len(parts) == 3:
            found.setdefault(parts[2], []).append((int(parts[0], 16), parts[1]))
    return found


@pytest.mark.parametrize("clock", ["hsi", "pll"])
@pytest.mark.parametrize("program", (*PROGRAMS, "service"))
def test_every_program_builds_with_the_dma_mover(program, clock):
    needs_cross()
    needs_submodules()
    if program.startswith("playback"):
        needs_captures()
    run = make(f"build/{program}.elf", "MOVER=dma", f"CLOCK={clock}", "QUAD=1")
    assert run.returncode == 0, run.stdout + run.stderr
    options = BUILD / "options"
    assert " MOVER=dma " in options.read_text()
    assert (BUILD / f"{program}.elf").stat().st_mtime >= options.stat().st_mtime


@pytest.mark.parametrize("set_read", [0, 1])
@pytest.mark.parametrize("clock", ["hsi", "pll"])
def test_the_kernel_service_builds_with_the_dma_mover(clock, set_read):
    needs_cross()
    needs_submodules()
    run = make("build/service.elf", "MOVER=dma", "KERNEL=1", f"CLOCK={clock}", "QUAD=1", f"SET_READ={set_read}")
    assert run.returncode == 0, run.stdout + run.stderr
    assert " MOVER=dma " in (BUILD / "options").read_text()


@pytest.mark.parametrize("mover", ["blocking", "dma"])
@pytest.mark.parametrize("kernel", [0, 1])
def test_the_frame_buffer_is_in_the_dtcm(mover, kernel):
    # the DMA mover's channel reaches the frame through the processor's own memory port,
    # and nothing there is cached: the buffer and the transport's state lie in the DTCM
    needs_cross()
    needs_submodules()
    run = make("build/service.elf", f"MOVER={mover}", f"KERNEL={kernel}", "CLOCK=pll")
    assert run.returncode == 0, run.stdout + run.stderr
    names = table(BUILD / "service.elf")
    assert "frame_" in names
    # every buffer and every variable that starts at zero
    data = {name: address for name, found in names.items() for address, kind in found if kind in "bB"}
    assert len(data) > 50 and "frame_" in data
    outside = {name: hex(address) for name, address in data.items() if not 0x20000000 <= address < 0x20020000}
    assert not outside, outside


def test_both_movers_share_start_and_finish():
    # one transport whatever moves the bytes: the same two calls begin and end a frame,
    # and only the DMA build has handlers for the channel and for the transfer's end
    needs_cross()
    needs_submodules()
    for mover, handler in (("blocking", "W"), ("dma", "T")):
        run = make("build/service.elf", f"MOVER={mover}")
        assert run.returncode == 0, run.stdout + run.stderr
        names = table(BUILD / "service.elf")
        for name in ("board_transport", "ospi_start", "ospi_finish"):
            assert len(names[name]) == 1, f"{mover}: {name}"
        assert [kind for _, kind in names["MDMA_IRQHandler"]] == [handler], mover
        assert [kind for _, kind in names["OCTOSPI1_IRQHandler"]] == [handler], mover


def test_a_mover_that_is_not_one_of_the_two_is_refused():
    run = make("build/id.elf", "MOVER=irq")
    assert run.returncode != 0 and "MOVER is blocking or dma" in run.stderr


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
        # the period reaches the service's objects as a flag: they are built again with it
        assert f" PERIOD_SAMPLES={period} " in (BUILD / "options").read_text()
        assert f"SERVICE_PERIOD_SAMPLES {period}u" in (BUILD / "service_data.h").read_text()
        assert (BUILD / "service.elf").stat().st_mtime >= (BUILD / "service_data.h").stat().st_mtime


def generators_run(*args: str) -> list[str]:
    """The generators a dry run of make would run."""
    run = make("-n", *args)
    assert run.returncode == 0, run.stdout + run.stderr
    return re.findall(r" tools/(gen_\w+\.py)", run.stdout)


def test_a_changed_generator_input_rebuilds_the_data():
    needs_captures()
    run = make("data")
    assert run.returncode == 0, run.stdout + run.stderr
    generators = ["gen_data.py", "gen_data_l5.py"]
    # nothing to do now; with the model's frame code, a source of pyrx or the L1 recording
    # taken as changed, both run again, and with the L5 recording the one that reads it
    assert generators_run("data") == []
    assert generators_run("-W", "../fpga/model/src/fpgamodel/frame.py", "data") == generators
    assert generators_run("-W", "../pyrx/src/pyrx/acquisition.py", "data") == generators
    captures = os.environ["PYRX_CAPTURES"]
    assert generators_run("-W", f"{captures}/L1_20211226_082401_24MHz_I.bin", "data") == generators
    assert generators_run("-W", f"{captures}/L5_20211226_082401_24MHz_IQ.bin", "data") == generators[1:]


def test_a_header_is_made_again_when_the_file_made_beside_it_is_gone():
    needs_captures()
    needs_cross()
    needs_submodules()
    run = make("build/playback.elf", "build/service.elf")
    assert run.returncode == 0, run.stdout + run.stderr
    assert generators_run("build/playback.elf", "build/service.elf") == []
    # what the board's output is judged by: without it the program is not up to date
    for name, generator in (("expected.json", "gen_data.py"), ("service_slots.json", "gen_service.py")):
        kept = (BUILD / name).read_bytes()
        (BUILD / name).unlink()
        try:
            assert generators_run("build/playback.elf", "build/service.elf") == [generator]
        finally:
            (BUILD / name).write_bytes(kept)
    # the slots' header is made from pyrx's codes and the model's packing of them
    for source in ("../pyrx/src/pyrx/codes.py", "../fpga/model/src/fpgamodel/quantize.py"):
        assert generators_run("-W", source, "build/service.elf") == ["gen_service.py"]


def test_a_session_header_made_by_hand_is_made_again_by_make():
    needs_cross()
    needs_submodules()
    needs_record()
    run = make("build/service.elf", *OBS_ROW)
    assert run.returncode == 0, run.stdout + run.stderr
    assert generators_run("build/service.elf", *OBS_ROW) == []
    assert (BUILD / "session").read_text() == "10\n"
    session = f"{os.environ['PYRX_CAPTURES']}/loops/record/sessions/parked-100ms.session"
    tool = [sys.executable, str(FIRMWARE / "tools" / "gen_session.py"), session]
    env = dict(os.environ, FIRMWARE_BUILD=str(BUILD))
    # for another rate, and cut short: the header is newer than all it was made from
    for by_hand in (["--hz", "5"], ["--hz", "10", "--dumps", "13000"]):
        subprocess.run([*tool, *by_hand], env=env, check=True, capture_output=True)
        assert generators_run("build/service.elf", *OBS_ROW) == ["gen_session.py"]
        run = make("build/service.elf", *OBS_ROW)
        assert run.returncode == 0, run.stdout + run.stderr
        assert (BUILD / "session").read_text() == "10\n"
        assert generators_run("build/service.elf", *OBS_ROW) == []
    # the session of record and the list that names it; the streams' list, which the
    # loops' excerpts are read by too
    for source in (session, "../fpga/model/tests/sessions_of_record.sha256"):
        assert generators_run("-W", source, "build/service.elf", *OBS_ROW) == ["gen_session.py"]
    made = generators_run("-W", "../fpga/model/tests/streams_of_record.sha256", "build/service.elf", *OBS_ROW)
    assert made == ["gen_excerpt.py", "gen_session.py"]
    make("-n", "build/service.elf")  # the stamps of the default options again


def compiles(*args: str) -> int:
    """The compiler calls a dry run of make would make."""
    run = make("-n", *args)
    assert run.returncode == 0, run.stdout + run.stderr
    return sum(" -c " in line or " -shared " in line for line in run.stdout.splitlines() if "printf" not in line)


def test_clean_and_a_program_in_one_call(tmp_path):
    needs_cross()
    needs_submodules()
    build = f"BUILD={tmp_path / 'build'}"
    for _ in range(2):  # the second call cleans a directory that holds the stamps
        run = make(build, "clean", f"{tmp_path / 'build'}/id.elf")
        assert run.returncode == 0, run.stdout + run.stderr
        assert (tmp_path / "build" / "id.elf").exists()


def test_a_changed_flag_or_compiler_builds_the_objects_again(tmp_path):
    needs_cross()
    needs_submodules()
    out = tmp_path / "build"
    build, targets = f"BUILD={out}", (f"{out}/obj/board.o", f"{out}/core/loop.o", f"{out}/liblink.so")

    def again(*changed: str) -> int:
        """The compiler calls of a build with something changed, after one without."""
        run = make(build, *targets)
        assert run.returncode == 0, run.stdout + run.stderr
        assert compiles(build, *targets) == 0
        return compiles(build, *targets, *changed)

    # another flag of the board's objects, of the core's, of the host libraries'
    assert again("LDFLAGS=-nostartfiles") == 1
    assert again("CORE_CFLAGS=-O1 -Icore") == 1
    assert again("SANITIZE=-g") == 1
    # the dry run wrote the stamp of the flags it was given: a build without them builds again
    assert compiles(build, *targets) == 1
    # another compiler under the same name: its first version line is another
    for variable, name in (("CC", "arm-none-eabi-gcc"), ("HOST_CC", "cc")):
        other = tmp_path / name
        other.write_text(f'#!/bin/sh\n[ "$1" = --version ] && echo "{name} of another day" || exec {shutil.which(name)} "$@"\n')
        other.chmod(0o755)
        assert again(f"{variable}={other}") == {"CC": 2, "HOST_CC": 1}[variable]
    # and the Makefile itself, where the flags and the recipes are
    assert again("-W", "Makefile") == 3


FLASHED = {"flash-id": "id", "flash-playback": "playback", "flash-playback-l5": "playback_l5",
           "flash-corrupt": "corrupt", "flash-service": "service"}  # fmt: skip


def flash_tool(tmp_path):
    """A stand-in for the flash tool that keeps the arguments it was called with."""
    tool, said = tmp_path / "tool", tmp_path / "said"
    tool.write_text(f'#!/bin/sh\necho "$*" > {said}\n')
    tool.chmod(0o755)
    return tool, said


@pytest.mark.parametrize("target", FLASHED)
def test_a_flash_target_hands_its_program_to_the_flash_tool(target, tmp_path):
    needs_cross()
    needs_submodules()
    needs_captures()
    tool, said = flash_tool(tmp_path)
    run = make(target, f"FLASH_TOOL={tool}")
    assert run.returncode == 0, run.stdout + run.stderr
    assert said.exists(), f"make {target} built the program and did not call the flash tool"
    assert said.read_text().split() == ["-c", "port=SWD", "-w", f"build/{FLASHED[target]}.elf", "-v", "-rst"]


def test_reset_starts_the_board_again_and_writes_nothing(tmp_path):
    tool, said = flash_tool(tmp_path)
    run = make("reset", f"FLASH_TOOL={tool}")
    assert run.returncode == 0, run.stdout + run.stderr
    assert said.read_text().split() == ["-c", "port=SWD", "-rst"]
