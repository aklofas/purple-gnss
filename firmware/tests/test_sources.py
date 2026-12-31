"""What the firmware's own files must not carry."""

import re
import tomllib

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


def test_the_linter_knows_the_tree_s_own_modules():
    # the import sorter takes a module it is not told of for another project's
    listed = tomllib.loads((FIRMWARE / "ruff.toml").read_text())["lint"]["isort"]["known-first-party"]
    own = sorted(path.stem for folder in ("tools", "tests/host") for path in (FIRMWARE / folder).glob("*.py"))
    assert len(own) > 20 and listed == ["fpgamodel", "tb", *own]


def test_the_scan_reads_the_programs():
    names = {path.name for path in own_files()}
    assert {"fpga_link.c", "id.c", "board.c", "ospi.c", "check.py", "bench.sh", "Makefile"} <= names


TARGET = FIRMWARE / "targets" / "nucleo-h723zg"
PROGRAMS = ("id.c", "playback.c", "playback_l5.c", "corrupt.c", "service.c", "service_bare.c", "service_rtos.c",
            "service_loops.c", "service_obs.c", "report.c")  # fmt: skip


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


def includes(path) -> set[str]:
    """What a C file includes, every line of it: a header's name, or the macro that names
    one."""
    text = code(path)
    found = re.findall(r'^[ \t]*#[ \t]*include[ \t]*(?:<([^>\n]+)>|"([^"\n]+)"|(\w+))[ \t]*$', text, flags=re.MULTILINE)
    assert len(found) == len(re.findall(r"#\s*include", text)), path.name
    return {a or b or c for a, b, c in found}


STANDARD = {"stdint.h", "stddef.h", "stdbool.h", "string.h", "math.h"}
LINK = {path.name for path in (FIRMWARE / "link").glob("*.h")}
CORE = {path.name for path in (FIRMWARE / "core").glob("*.h")}
# the board's own files: the device's header and the two drivers' are theirs alone
BOARD = {"board.c": {"ospi.h", "timebase.h"}, "ospi.c": {"ospi.h"}, "timebase.c": {"timebase.h"},
         "ospi.h": set(), "timebase.h": set(), "crt.c": set(), "FreeRTOSConfig.h": set()}  # fmt: skip
# what a program is built with beside its sources: the generators' headers, and the name
# the pilot's playback takes its own by
GENERATED = {"data.h", "service_data.h", "excerpt.h", "session.h", "PILOT_DATA_H"}
KERNEL = {"FreeRTOS.h", "queue.h", "task.h"}


def test_the_link_includes_itself_alone():
    # the link is the layer under everything: no header of the core, of a board or of a
    # program reaches into it
    sources = sorted((FIRMWARE / "link").glob("*.[ch]"))
    assert len(sources) >= 11 and "fpga_regs.h" in LINK
    for path in sources:
        assert includes(path) <= {"stdint.h", "stddef.h", "string.h"} | LINK, path.name


def test_the_target_s_files_include_by_layer():
    # a program and its parts stand on board.h, the link, the core and what the generators
    # write; the device's header is the board's files' alone, and the kernel's are the
    # kernel shell's
    portable = {path.name for path in TARGET.glob("*.[ch]")} - set(BOARD)
    assert set(PROGRAMS) < portable and "board.h" in portable
    own = {name for name in portable if name.endswith(".h")}
    for name in sorted(portable):
        allowed = STANDARD | LINK | CORE | GENERATED | own | (KERNEL if name == "service_rtos.c" else set())
        assert includes(TARGET / name) <= allowed, name
    for name, drivers in BOARD.items():
        allowed = STANDARD | LINK | own | drivers | {"stm32h7xx.h"}
        assert includes(TARGET / name) <= allowed, name
    assert "stm32h7xx.h" in includes(TARGET / "board.c") and "board.h" in includes(TARGET / "service_obs.c")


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
        bound = "".join(lines[i : i + 3])
        assert "expired(" in bound or "ospi_ticks_left(deadline_, board_now())" in bound, lines[i].strip()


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


def test_the_kernel_s_shell_starts_no_run_while_a_second_is_being_printed():
    # Text has one writer at a time. Under the kernel two tasks print: the link's the
    # lines before a run's first second, the report's the seconds. The turn is the
    # program's word that a second is being printed, not a pause that the console may
    # outlast.
    shell = code(TARGET / "service_rtos.c")
    link = body(shell, "link_fn")
    turn = link.index("while (service_reporting()) {\n            vTaskDelay(1);\n        }")
    assert turn < link.index("board_options(") < link.index("link_open(") < link.index("service_setup(")
    assert "service_print" not in link and shell.count("service_print()") == 1
    assert "service_print();" in body(shell, "report_fn")
    # and only the report task sends from the queue while tasks run
    assert shell.count("console_drain()") == 1 and "console_drain()" in body(shell, "report_fn")


def test_the_kernel_s_shell_sets_no_run_up_over_the_chain_s_work():
    # The chain's task may be in the middle of a set when a run ends, and a setup clears
    # what it reads. The shell asks the chain, with a bound and a named stop, in the
    # statement that calls the setup: nothing blocks between the answer and the setup.
    shell = code(TARGET / "service_rtos.c")
    work = body(shell, "obs_fn")
    assert re.search(r"chain_at_work_ = 1;\s*while \(obsx_work\(\)\) \{\s*\}\s*chain_at_work_ = 0;", work)
    assert shell.count("obsx_work()") == 1
    rests = body(shell, "chain_rests")
    assert "; chain_at_work_; " in rests and "CHAIN_REST_TICKS" in rests and 'stop("chain", "")' in rests
    assert "vTaskDelay(1);" in rests
    assert re.search(r"else if \(chain_rests\(\)\s*&& service_setup\(", body(shell, "link_fn"))
    assert shell.count("service_setup(") == 1


def test_a_record_the_encoder_gave_no_bytes_for_is_dropped():
    # no build makes one: a frame that does not fit the chain's buffer has length 0, and
    # the console takes nothing as a frame that fits
    text = (TARGET / "service_obs.c").read_text()
    body = re.search(r"static void record\(size_t n\)\n\{(.*?)\n\}", text, re.DOTALL).group(1)
    assert "if (n && console_frame(x_.frame, n)) {\n        x_.now.records++;" in body
    assert "} else {\n        x_.now.dropped++;" in body


def test_the_kernel_s_shares_begin_where_the_run_s_seconds_do():
    # what ran before (the open, the setup, the run before) is no part of the first second
    text = (TARGET / "service_rtos.c").read_text()
    clear = re.search(r"static void shares_begin\(void\)\n\{(.*?)\n\}", text, re.DOTALL).group(1)
    assert "taskENTER_CRITICAL();" in clear and "link_ran_ = busy_ran_ = 0;" in clear
    assert "since_ = board_now();" in clear
    loop = text[text.index("while (!service_done()") : text.index("link_service_stop();")]
    begin = re.search(r"if \(!timed && service_running\(\)\) \{\s+timed = 1;\s+shares_begin\(\);", loop)
    assert begin and loop.index("status = service_pass();") < begin.start() < loop.index("if (service_second())")
    # and each run begins its own
    setup = text.index("&& service_setup(")
    assert text.index("timed = 0;", setup) < text.index("while (!service_done()", setup)


def test_the_kernel_s_link_task_gives_up_a_tick_when_a_pass_gave_up():
    # A pass that returns with dumps pending is called again at once, and the line never
    # falls: without the tick the tasks below never run, and a run that asks too much
    # prints nothing and never ends.
    link = body(code(TARGET / "service_rtos.c"), "link_fn")
    gave_up = re.search(r"if \(status == LINK_BUSY\) \{\s*vTaskDelay\(1\);\s*\}", link)
    assert link.index("status = service_pass();") < gave_up.start() < link.index("if (service_second()) {")


@pytest.mark.parametrize("shell", ["service_rtos.c", "service_bare.c"])
def test_a_run_cut_by_the_session_s_end_prints_its_line(shell):
    text = code(TARGET / shell)
    loop = text.index("while (!service_done() && status != LINK_SESSION_OVER) {")
    stop = text.index("link_service_stop();", loop)
    line = text.index('if (status == LINK_SESSION_OVER) {', stop)
    said = text.index('console_puts("SESSION_OVER ");', line)
    assert said < text.index("console_hex(session.number);", line)
    if shell == "service_rtos.c":
        # text has one writer: after the second that is being printed
        turn = text.index("while (service_reporting()) {", line)
        assert line < turn < said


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
