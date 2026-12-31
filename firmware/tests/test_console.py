"""The console's queue of text and frames (console.c), on a host port that takes bytes as it
is given room, with a second context that runs wherever the queue's lock is free."""

import ctypes
import subprocess
import sys
from ctypes import CFUNCTYPE, POINTER, c_char_p, c_int, c_size_t, c_uint32

import pytest
from conftest import FIRMWARE

from hostcc import host_cc
from linklib import BAD_CRC, NOT_READY

sys.path.insert(0, str(FIRMWARE / "tools"))

import gen_service

TARGET = FIRMWARE / "targets" / "nucleo-h723zg"
KEPT = 16384  # the queue's room in bytes
LINE = 256  # the longest piece of a line set aside at once


class Console:
    def __init__(self, library):
        self.lib = lib = ctypes.CDLL(str(library))
        lib.console_puts.argtypes = [c_char_p]
        lib.console_frame.argtypes, lib.console_frame.restype = [c_char_p, c_size_t], c_int
        lib.console_drain.restype = c_int
        lib.console_host_room.argtypes = [c_uint32, c_uint32]
        lib.console_host_sent.argtypes, lib.console_host_sent.restype = [POINTER(c_uint32)], ctypes.c_void_p
        lib.console_host_lost.restype = c_uint32
        self.other = None

    def room(self, n: int, pace: int = 0) -> None:
        self.lib.console_host_room(n, pace)

    def sent(self) -> bytes:
        n = c_uint32()
        at = self.lib.console_host_sent(ctypes.byref(n))
        assert self.lib.console_host_lost() == 0
        return ctypes.string_at(at, n.value)

    def frame(self, data: bytes) -> int:
        return self.lib.console_frame(data, len(data))

    def beside(self, function) -> None:
        """Run `function` as the second context, at every chance; None ends it."""
        self.other = CFUNCTYPE(None)(function) if function else None
        self.lib.console_host_other(self.other)


@pytest.fixture
def console(tmp_path):
    """A console of its own for each test, its text set aside: a library holds one queue."""
    library = tmp_path / "libconsole.so"
    host_cc("-fPIC", "-shared", f"-I{TARGET}", f"-I{FIRMWARE / 'link'}", "-o", library,
            TARGET / "console.c", FIRMWARE / "tests" / "host" / "console_host.c")  # fmt: skip
    c = Console(library)
    c.lib.console_defer(1)
    return c


def test_text_goes_straight_to_the_port_until_it_is_set_aside(tmp_path, console):
    console.lib.console_defer(0)
    console.room(100)
    console.lib.console_puts(b"one\n")
    console.lib.console_hex(0x12AB)
    assert console.sent() == b"one\r\n0x000012AB"
    assert console.frame(b"\x01\x02") == 1 and console.sent() == b"\x01\x02"
    assert console.lib.console_waits() == 1


def test_text_set_aside_is_sent_as_the_port_takes_it(console):
    console.lib.console_puts(b"0123456789\nabc")
    assert console.sent() == b"" and console.lib.console_drain() == 1
    console.room(5)
    assert console.lib.console_drain() == 1 and console.sent() == b"01234"
    console.room(100)
    # the line under way is not in the queue before its end
    assert console.lib.console_drain() == 0 and console.sent() == b"56789\r\n"
    console.lib.console_puts(b"def\n")
    assert console.lib.console_drain() == 0 and console.sent() == b"abcdef\r\n"
    # the end of the setting aside sends what is left, at the port's pace
    console.lib.console_puts(b"tail\n")
    console.room(0, pace=4)
    console.lib.console_defer(0)
    assert console.sent() == b"tail\r\n"


def test_a_frame_goes_between_two_lines_and_never_into_one(console):
    console.lib.console_puts(b"first\nsec")
    assert console.frame(b"\xa5\x5a\x00") == 1
    console.lib.console_puts(b"ond\n")
    console.room(100)
    assert console.lib.console_drain() == 0 and console.sent() == b"first\r\n\xa5\x5a\x00second\r\n"
    # a line longer than the piece set aside at once is cut there, and a frame can follow the cut
    console.lib.console_puts(b"x" * (LINE + 10))
    assert console.frame(b"\x01") == 1
    console.lib.console_puts(b"\n")
    console.room(1000)
    assert console.lib.console_drain() == 0
    assert console.sent() == b"x" * LINE + b"\x01" + b"x" * 10 + b"\r\n"


def test_a_frame_without_room_is_refused_whole_and_text_waits_for_the_port(console):
    assert console.frame(bytes(KEPT + 1)) == 0
    assert console.frame(b"\x11" * (KEPT - 10)) == 1
    assert console.frame(b"\x22" * 11) == 0  # one byte too many: none of it
    assert console.frame(b"\x33" * 10) == 1 and console.frame(b"\x44") == 0
    # text is never dropped: with the queue full its writer sends until the line fits
    console.room(0, pace=3)
    console.lib.console_puts(b"late\n")
    out = console.sent()
    assert out == b"\x11" * len(out) and len(out) == 6
    console.room(2 * KEPT)
    assert console.lib.console_drain() == 0
    assert console.sent() == b"\x11" * (KEPT - 16) + b"\x33" * 10 + b"late\r\n"


def test_the_queue_wraps_without_a_byte_lost(console):
    told = b""
    for i in range(300):
        line = b"%d %s\n" % (i, bytes([65 + i % 26]) * (i * 7 % 150))
        console.lib.console_puts(line)
        told += line.replace(b"\n", b"\r\n")
        console.room(len(line) + 1 if i % 3 else 40)
        console.lib.console_drain()
    console.room(KEPT)
    assert console.lib.console_drain() == 0 and console.sent() == told and len(told) > KEPT


def parts(out: bytes) -> tuple[bytes, list[bytes]]:
    """A console's bytes as its text and its frames: a frame here is a run of one byte
    above 0x7F, begun where a line ended."""
    text, frames, i = b"", [], 0
    while i < len(out):
        if out[i] < 0x80:
            text += out[i : i + 1]
            i += 1
            continue
        assert text.endswith(b"\n") or not text, (i, out[max(0, i - 20) : i + 20])
        j = i
        while j < len(out) and out[j] == out[i]:
            j += 1
        frames.append(out[i:j])
        i = j
    return text, frames


@pytest.mark.parametrize("pace", [1, 2, 5, 13])
def test_two_contexts_write_and_send_and_every_byte_goes_out_once_in_order(console, pace):
    # One context writes text and frames of its own and sends, as the report task does; the
    # other comes in wherever the queue's lock is free, hands in a frame for each of the
    # first one's lines, at another place each time, and sends too. The port takes a byte
    # at every `pace`-th question for room, so the queue runs full and the text waits.
    given, state = [], {"n": 0, "line": 0, "due": False}

    def other():
        state["n"] += 1
        n = state["n"]
        if state["due"] and n % 7 == state["line"] % 7:
            frame = bytes([0x80 + n % 0x30]) * (1 + n % 40)
            state["due"] = False
            if console.frame(frame):
                given.append(frame)
        if n % 2 == 0:
            console.lib.console_drain()

    console.room(0, pace)
    console.beside(other)
    told, own = b"", []
    for i in range(800):
        state["line"], state["due"] = i, True
        line = b"L%d %s\n" % (i, b"abcdefghij"[: i % 11] * (i % 9))
        console.lib.console_puts(line)
        told += line.replace(b"\n", b"\r\n")
        if i % 4 == 0:
            frame = bytes([0xC0 + i % 0x30]) * (1 + i % 50)
            if console.frame(frame):
                own.append(frame)
        console.lib.console_drain()
    console.beside(None)
    console.room(4 * KEPT)
    assert console.lib.console_drain() == 0
    text, frames = parts(console.sent())
    assert text == told
    # each context's frames whole and in its order; a run of one byte may be two frames
    # of one context side by side
    assert b"".join(f for f in frames if f[0] < 0xC0) == b"".join(given)
    assert b"".join(f for f in frames if f[0] >= 0xC0) == b"".join(own)
    assert len(given) > 150 and len(own) > 50 and len(told) > KEPT


def _bare_shell(tmp_path) -> list[str]:
    """The object of the service program's shell without a kernel, built with the chain as
    bare.o, and the compiler's include options for what is linked with it. The board is
    the host simulation's, which ends a program at its first pause and sends a frame as a
    line on the standard output."""
    gen_service.BUILD = tmp_path
    gen_service.main(["2000", "--short", "2", "--long", "1", "--short-len", "64", "--long-len", "128"])
    include = [f"-I{TARGET}", f"-I{FIRMWARE / 'link'}", f"-I{FIRMWARE / 'core'}", f"-I{tmp_path}"]
    host_cc("-c", "-DSERVICE_OBS=1", *include, "-o", tmp_path / "bare.o", TARGET / "service_bare.c")
    return include


@pytest.mark.parametrize("waits", [1, 0])
def test_the_bare_shell_refuses_the_chain_on_a_board_whose_console_waits(tmp_path, waits):
    # With the chain a second's text is more than the port carries, and text without room
    # waits for the port: in the loop without a kernel that wait would be between two dumps.
    # On a board whose console waits the program says so and opens no session; on one that
    # takes everything at once it runs.
    include = _bare_shell(tmp_path)
    (tmp_path / "chain.c").write_text("int obsx_work(void) { return 0; }\n")
    host_cc(f"-DCOSIM_CONSOLE_WAITS={waits}", *include, "-o", tmp_path / "service", tmp_path / "bare.o",
            tmp_path / "chain.c", TARGET / "service.c", FIRMWARE / "tests" / "cosim" / "board_cosim.c",
            *sorted((FIRMWARE / "link").glob("*.c")), "-lm")  # fmt: skip
    console = tmp_path / "console"
    run = subprocess.run([tmp_path / "service"], env={"COSIM_CONSOLE": str(console)}, stdin=subprocess.DEVNULL,
                         capture_output=True, text=True, check=False)  # fmt: skip
    lines = console.read_text().splitlines() if console.exists() else []
    if waits:
        assert (run.returncode, run.stdout) == (0, "")
        assert lines[1:] == ["OPTIONS nucleo-evn-service host simulation KERNEL 0x00000000", "REFUSED KERNEL 0x00000000"]
    else:
        # the session's first frame, which nothing here answers
        assert run.returncode == 3 and run.stdout.startswith("R ") and "REFUSED" not in " ".join(lines)


# the link and the service of a shell whose session does not open: nothing but the
# opening may be called, and a call of anything else ends the program with 9
NO_SESSION = """
#include <stdlib.h>
#include "board.h"
#include "service.h"
const struct link_config LINK_CONFIG_DEFAULT;
int link_init(const struct link_transport *transport, uint8_t *frame, int quad, const struct link_config *config)
{
    (void)transport, (void)frame, (void)quad, (void)config;
    return LINK_OK;
}
int link_open(struct link_session *s) { (void)s; return OPEN_STATUS; }
int service_setup(const struct link_session *s, int (*irq_level)(void), int (*irq_capture)(link_ticks *t),
                  uint32_t ticks_per_edge)
{
    (void)s, (void)irq_level, (void)irq_capture, (void)ticks_per_edge;
    exit(9);
}
int service_pass(void) { exit(9); }
int service_second(void) { exit(9); }
void service_print(void) { exit(9); }
int service_done(void) { exit(9); }
void link_service_stop(void) { exit(9); }
int obsx_work(void) { exit(9); }
"""


@pytest.mark.parametrize("status", [NOT_READY, BAD_CRC])
def test_the_bare_shell_says_that_no_session_opened(tmp_path, status):
    # a core that does not answer, or answers with another identity: the shell names the
    # status the opening ended with, sets nothing up and tries again after its pause, at
    # which the host's board ends the program
    include = _bare_shell(tmp_path)
    (tmp_path / "none.c").write_text(NO_SESSION)
    host_cc(f"-DOPEN_STATUS={status}", *include, "-o", tmp_path / "service", tmp_path / "bare.o",
            tmp_path / "none.c", FIRMWARE / "tests" / "cosim" / "board_cosim.c")  # fmt: skip
    console = tmp_path / "console"
    run = subprocess.run([tmp_path / "service"], env={"COSIM_CONSOLE": str(console)}, stdin=subprocess.DEVNULL,
                         capture_output=True, text=True, check=False)  # fmt: skip
    assert (run.returncode, run.stdout) == (0, "")
    assert console.read_text().splitlines()[1:] == [
        "OPTIONS nucleo-evn-service host simulation KERNEL 0x00000000",
        f"OPEN_FAILED 0x{status:08X}",
    ]
