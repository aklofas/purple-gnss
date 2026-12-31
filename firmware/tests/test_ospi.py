"""The OCTOSPI mover's arithmetic that needs no register (ospi.h), run on the host, and the
places of the mover that use it, by their text: nothing runs the mover off the board."""

import ctypes
import re

import pytest
from conftest import FIRMWARE
from test_sources import TARGET, body, code

from hostcc import host_cc

TURN = 1 << 32  # the timer's range


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    out = tmp_path_factory.mktemp("ospi")
    (out / "ospi_host.c").write_text(
        '#include "ospi.h"\n'
        "uint32_t left(uint32_t deadline, uint32_t now) { return ospi_ticks_left(deadline, now); }\n"
        "int fits(uint32_t addr, uint32_t n_bytes) { return ospi_frame_fits(addr, n_bytes); }\n"
    )
    host_cc("-fPIC", "-shared", f"-I{TARGET}", f"-I{FIRMWARE / 'link'}", "-o", out / "libospi.so", out / "ospi_host.c")
    lib = ctypes.CDLL(str(out / "libospi.so"))
    lib.left.argtypes = lib.fits.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
    lib.left.restype = ctypes.c_uint32
    return lib


@pytest.mark.parametrize("deadline", [1000, 5, 0, TURN - 1, TURN - 7, 1 << 31])
def test_the_time_left_to_a_deadline_is_never_a_turn_of_the_timer(lib, deadline):
    def left(before: int) -> int:
        return lib.left(deadline, (deadline - before) % TURN)

    assert [left(n) for n in (1, 60, 1000, (1 << 31) - 1)] == [1, 60, 1000, (1 << 31) - 1]
    # at the deadline and past it nothing is left: the difference of the two counts is
    # then nearly a whole turn, which a wait must not be given
    assert [left(-n) for n in (0, 1, 26, 1000, 1 << 30)] == [0] * 5


def test_the_dma_mover_waits_for_what_one_reading_of_the_clock_leaves():
    # the deadline's test and the wait's length come from the same reading: between two
    # readings the deadline can pass, and the second difference is the turn above
    text = code(TARGET / "ospi.c")
    mover = body(text, "move_by_dma")
    loop = mover[mover.index("while (!done_) {") : mover.index("OCTOSPI1->CR &= ~OCTOSPI_CR_DMAEN;")]
    assert [line.strip() for line in loop.splitlines() if line.strip()] == [
        "while (!done_) {",
        "const link_ticks left = ospi_ticks_left(deadline_, board_now());",
        "if (!left) {",
        "return give_up();",
        "}",
        "if (wait_) {",
        "wait_(left);",
        "}",
        "}",
    ]
    assert not re.search(r"deadline_ - \w+\(\)", text)


def test_a_frame_past_the_device_s_size_is_refused_before_it_goes_out(lib):
    # the peripheral raises its error flag for an address and a length that together pass
    # its device size, 2^32 here: with the header's four bytes as the address that is a
    # frame at register 0xFFFF with a count byte near the top
    assert lib.fits(0, 1) and lib.fits(0x0123_0409, 1027) and lib.fits(TURN - 1027, 1027)
    assert not lib.fits(TURN - 1026, 1027) and not lib.fits(TURN - 1, 2)
    assert lib.fits(0xFFFF_FB00, 1027) and not lib.fits(0xFFFF_FC00, 1027)
    finish = body(code(TARGET / "ospi.c"), "ospi_finish")
    refusal = finish.index("if (!ospi_frame_fits(addr, n_bytes)) {\n        return LINK_BAD_ARG;")
    assert refusal < finish.index("deadline_ = ") < finish.index("OCTOSPI1->AR = addr;")


def test_a_frame_that_ends_with_the_error_flag_up_is_given_up():
    text = code(TARGET / "ospi.c")
    # by either mover, where the frame's end is found
    assert "if (failed_ || (OCTOSPI1->SR & (OCTOSPI_SR_TCF | OCTOSPI_SR_TEF)) != OCTOSPI_SR_TCF) {\n        return give_up();" in text
    assert "if (OCTOSPI1->SR & OCTOSPI_SR_TEF) {\n        return give_up();\n    }\n    OCTOSPI1->FCR = OCTOSPI_FCR_CTCF;\n    return LINK_OK;" in text
    assert text.count("return LINK_OK;") == 2


def test_the_abort_comes_after_a_barrier():
    # the reference manual: before ABORT is set the transactions under way are finished
    # "using the synchronization barriers"
    assert "__DSB();\n    OCTOSPI1->CR |= OCTOSPI_CR_ABORT;" in body(code(TARGET / "ospi.c"), "give_up")
