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
PROGRAMS = ("id.c", "playback.c", "playback_l5.c", "corrupt.c", "service.c", "service_bare.c", "service_rtos.c")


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
    assert len(waits) >= 8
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
    # the timers are named in timebase.c and nowhere else of the target
    for path in sorted(TARGET.glob("*.[ch]")):
        if path.name != "timebase.c":
            assert not re.search(r"\bTIM\d", code(path)), path.name


def test_no_interrupt_above_the_syscall_priority_calls_the_kernel():
    # The kernel masks interrupts up to its syscall priority and no further: a handler more
    # urgent than that (a lower number) must not call it. Every interrupt the target
    # enables is given its priority by name, and each name's value is at the limit or
    # less urgent, so that any of the handlers may notify a task.
    config = (TARGET / "FreeRTOSConfig.h").read_text()
    limit = int(re.search(r"#define configMAX_SYSCALL_INTERRUPT_PRIORITY \((\d+) <<", config).group(1))
    sources = {path.name: code(path) for path in sorted(TARGET.glob("*.[ch]"))}
    everything = "\n".join(sources.values())
    priorities = dict(re.findall(r"NVIC_SetPriority\((\w+)_IRQn, (\w+)\)", everything))
    assert "TIM2" in priorities
    for irq, name in priorities.items():
        value = re.search(rf"#define {name} (\d+)u\b", everything)
        assert value, f"{irq}: the priority {name} is not a named number"
        assert int(value.group(1)) >= limit, f"{irq} at {value.group(1)} may not call the kernel"
    # a handler exists only for an interrupt whose priority is set that way
    handlers = set(re.findall(r"^void (\w+)_IRQHandler\(void\)\n{", everything, flags=re.MULTILINE))
    assert handlers and handlers <= set(priorities)
    # and the shell's functions that run in a handler use the kernel's calls for handlers
    shell = sources["service_rtos.c"]
    for name in re.findall(r"^static void (\w+_from_isr)\(", shell, flags=re.MULTILINE):
        calls = re.findall(r"\b[vx]Task\w+|\bxQueue\w+", body(shell, name))
        assert calls and all(call.endswith("FromISR") for call in calls), name


def test_the_kernel_tick_counts_the_clock_the_board_set():
    # the kernel divides SystemCoreClock for its tick: the board names the core clock it
    # switched to, or a tick under the PLL would be an eighth of a millisecond
    assert "#define configCPU_CLOCK_HZ SystemCoreClock" in code(TARGET / "FreeRTOSConfig.h")
    assert "SystemCoreClock = CORE_HZ;" in body(code(TARGET / "board.c"), "board_init")


def test_the_dma_mover_sleeps_through_the_program_s_wait():
    # the mover waits for its interrupts through a hook: a loop without a kernel polls,
    # the kernel's link task sleeps on a notification entry of its own
    mover = code(TARGET / "ospi.c")
    assert "wait_(" in mover and "wake_()" in mover
    shell = code(TARGET / "service_rtos.c")
    assert "board_link_wait(" in shell
    waits = re.findall(r"ulTaskNotifyTakeIndexed\((\w+),", shell)
    assert set(waits) == {"WORK", "MOVED"} and "#define MOVED 1u" in shell
    # the bare shell installs none
    assert "board_link_wait" not in code(TARGET / "service_bare.c")


def test_a_dma_read_is_in_read_mode_before_its_channel_is_enabled():
    # The channel's request is the FIFO's threshold flag, and in write mode an empty FIFO
    # raises it: a channel enabled before the switch to read mode takes a read's first
    # bytes from a FIFO that has none. The order is: read mode, the flag seen down, the
    # channel, the address that starts the transfer.
    mover = body(code(TARGET / "ospi.c"), "move_by_dma")
    order = [mover.index(step) for step in (
        "OCTOSPI1->CR |= OCTOSPI_CR_FMODE_0;",
        "while (OCTOSPI1->SR & OCTOSPI_SR_FTF)",
        "ch->CCR |= MDMA_CCR_EN;",
        "OCTOSPI1->AR = addr;",
    )]  # fmt: skip
    assert order == sorted(order)


def test_the_mover_changes_the_control_register_under_a_mask_while_its_handlers_can_run():
    # The channel's handler sets a bit of the peripheral's control register, and a short
    # write is done a few cycles after the channel is enabled: from there to the frame's
    # end the mover reads and writes that register only with interrupts masked, or the
    # handler's bit is lost and the frame's end never comes.
    mover = body(code(TARGET / "ospi.c"), "move_by_dma")
    live = mover[mover.index("ch->CCR |= MDMA_CCR_EN;") : mover.index("while (!done_)")]
    changes = [m.start() for m in re.finditer(r"OCTOSPI1->CR\s*(\|=|&=|=)", live)]
    assert changes
    for at in changes:
        before, after = live[:at], live[at:]
        assert before.rfind("__disable_irq();") > before.rfind("__set_PRIMASK("), live[at : at + 40]
        assert "__set_PRIMASK(" in after
    # and the handlers themselves do not interrupt each other: one priority for both
    priorities = re.findall(r"NVIC_SetPriority\((MDMA|OCTOSPI1)_IRQn, (\w+)\)", code(TARGET / "ospi.c"))
    assert len(priorities) == 2 and len({name for _, name in priorities}) == 1
