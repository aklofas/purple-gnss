"""What the firmware's own files must not carry."""

import re

import pytest
from conftest import FIRMWARE

# a calendar date, a home directory, a throwaway tree: none belongs in a source that others
# build. (Put together from pieces so that this file passes its own test.)
FORBIDDEN = re.compile(r"20\d\d-\d\d-\d\d|/" + "home/|" + "scr" + "atch/|" + "sand" + "box")
SKIPPED = {"third_party", "build", "__pycache__"}


def own_files():
    for path in sorted(FIRMWARE.rglob("*")):
        if path.is_file() and not SKIPPED & set(path.relative_to(FIRMWARE).parts):
            yield path


def test_sources_name_no_date_and_no_private_path():
    found = []
    for path in own_files():
        for number, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
            if FORBIDDEN.search(line):
                found.append(f"{path.relative_to(FIRMWARE)}:{number}: {line.strip()}")
    assert not found, "\n".join(found)


def test_the_scan_reads_the_programs():
    names = {path.name for path in own_files()}
    assert {"fpga_link.c", "id.c", "board.c", "ospi.c", "check.py", "bench.sh", "Makefile"} <= names


TARGET = FIRMWARE / "targets" / "nucleo-h723zg"
PROGRAMS = ("id.c", "playback.c", "playback_l5.c", "corrupt.c", "service.c", "service_bare.c")


def code(path) -> str:
    """A C source without its comments."""
    return re.sub(r"/\*.*?\*/", "", path.read_text(), flags=re.DOTALL)


@pytest.mark.parametrize("program", PROGRAMS)
def test_a_program_reaches_the_board_through_board_h_alone(program):
    # so the same source runs on the Nucleo and, with another board file, on the host
    text = code(TARGET / program)
    assert '#include "board.h"' in text
    for name in ("stm32", "GPIO", "OCTOSPI", "USART", "SysTick", "RCC->", "ospi_", "TIM1", "TIM2", "timebase_"):
        assert name not in text, name


def test_the_portable_code_names_no_microcontroller():
    for path in sorted((FIRMWARE / "link").glob("*.[ch]")):
        text = code(path)
        for name in ("stm32", "OCTOSPI", "GPIO", "TIM2", "FreeRTOS"):
            assert name not in text, f"{path.name}: {name}"


def test_every_wait_of_the_mover_is_bounded():
    # a status flag that never comes must end the frame, not the program: each loop of the
    # OCTOSPI's mover gives up at the frame's deadline
    lines = code(TARGET / "ospi.c").splitlines()
    loops = [i for i, line in enumerate(lines) if re.search(r"\b(while|for)\s*\(", line)]
    waits = [i for i in loops if "while" in lines[i]]
    assert len(waits) >= 5
    for i in waits:
        assert "expired(" in "".join(lines[i : i + 3]), lines[i].strip()


def body(text: str, name: str) -> str:
    """A function's definition, from its name to the brace that closes it at the margin."""
    start = re.search(rf"^\w[\w \*]*\b{name}\(.*\)\n{{", text, flags=re.MULTILINE).start()
    return text[start : text.index("\n}\n", start)]


def test_every_wait_of_the_clock_setup_is_bounded():
    # a regulator or a PLL that never reports ready must end in a line on the console, not
    # in a board that says nothing: the setup waits through one bounded function only
    text = code(TARGET / "board.c")
    setup = body(text, "clock_init")
    assert setup.count("reached(") >= 5
    assert not re.search(r"\b(while|for)\s*\(", setup)
    wait = body(text, "reached")
    assert re.search(r"for \(uint32_t i = 0; i < \w+; i\+\+\)", wait) and "while" not in wait


def test_the_timer_base_is_one_file():
    # the timers are named in timebase.c and nowhere else of the target (the check that
    # the kernel builds has a timer interrupt of its own)
    for path in sorted(TARGET.glob("*.[ch]")):
        if path.name not in ("timebase.c", "kernel_check.c"):
            assert not re.search(r"\bTIM\d", code(path)), path.name
