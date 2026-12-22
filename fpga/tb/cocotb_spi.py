"""rx_spi: the SPI slave in front of rx_core, on one data lane and on four (N_CHANNELS = 1,
default RAM)."""

import random
from collections import Counter
from dataclasses import replace

import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.handle import Force, Release
from cocotb.triggers import ClockCycles, FallingEdge, RisingEdge, Timer, with_timeout
from pyrx.acquisition import acquire_l1ca
from pyrx.codes import gps_ca
from pyrx.samples import read_samples
from pyrx.signalspec import L5

from fpgamodel import frame
from fpgamodel import regmap as R
from fpgamodel.channel import Channel, code_step, nco_step, synthetic_codes, synthetic_pilot_codes
from fpgamodel.compare import start_phase
from fpgamodel.quantize import code_bits, pack_words, to_sign_mag
from tb.support import (
    CA_LEN,
    CLK_NS,
    F_IF,
    FS,
    RECORDING,
    SpiMaster,
    assert_dumps_equal,
    captures_dir,
    channel_steps,
    collect_dumps,
    data_words_of,
    program_channel,
    read_dump,
    start_playback,
    watch_bus,
    words_be,
)


async def start(dut, sck_period_ns: float = 82.6, quad: bool = False) -> SpiMaster:
    clock = cocotb.start_soon(Clock(dut.clk, CLK_NS, unit="ns").start())
    dut.pin_valid.value = 0
    dut.pin_sample0.value = 0
    dut.pin_sample1.value = 0
    dut.pll_lock.value = 1
    dut.evt_in.value = 0
    spi = SpiMaster(dut, sck_period_ns, quad)
    spi.fabric = clock  # the stall cases stop the fabric clock
    dut.rst.value = 1
    await ClockCycles(dut.clk, 4)
    dut.rst.value = 0
    await ClockCycles(dut.clk, 2)
    return spi


@cocotb.test()
async def read_id_and_version(dut):
    spi = await start(dut)
    assert await spi.read(R.ID) == R.ID_VALUE
    version = R.VERSION_ALL
    assert await spi.read(R.VERSION) == version
    assert await spi.read_words(R.ID, 2) == [R.ID_VALUE, version]


@cocotb.test()
async def lanes_are_high_impedance_when_idle(dut):
    # with chip select high the slave drives none of the four data lanes
    spi = await start(dut)
    assert int(dut.spi_io_oe.value) == 0
    assert await spi.read(R.ID) == R.ID_VALUE  # the master checks the lanes around the frame
    assert int(dut.spi_io_oe.value) == 0


@cocotb.test()
async def write_then_read_register(dut):
    spi = await start(dut)
    await spi.write(R.MEAS_PERIOD, 0xA5C3F00F)
    assert await spi.read(R.MEAS_PERIOD) == 0xA5C3F00F
    await spi.write(R.PLAYBACK_LEN, 1)
    assert await spi.read(R.PLAYBACK_LEN) == 1


@cocotb.test()
async def burst_auto_increment_write_and_read(dut):
    spi = await start(dut)
    words = [0x11111111, 0x22222222, 0x33333333, 0x44444444, 0x55555555, 0x66666666]
    # PB_ADDR0, then one PB_DATA0 word, then unmapped addresses that swallow the rest
    await spi.write_words(R.PB_ADDR0, [7] + words)
    assert await spi.read(R.PB_ADDR0) == 8
    assert int(dut.core.pb.mem0[7].value) == words[0]
    await spi.write_words(R.ch(0, R.CODE_WR_ADDR), [3])
    await spi.write_words(R.ch(0, R.CODE_WR_DATA), words[:2], increment=False)
    assert await spi.read(R.ch(0, R.CODE_WR_ADDR)) == 5
    # MEAS_PERIOD, N_CHANNELS (read-only), PLAYBACK_CTRL (bit 0 clear: no start), PLAYBACK_LEN
    await spi.write_words(R.MEAS_PERIOD, [10, 20, 30, 40])
    assert await spi.read_words(R.MEAS_PERIOD, 4) == [10, 1, 0, 40]
    # a burst of more than a frame's 256 words goes as several frames, the address of an
    # auto-increment burst moving on with each
    log: list = []
    cocotb.start_soon(watch_bus(dut, log))
    await spi.write_words(0x4000, range(600))
    await ClockCycles(dut.clk, 20)
    assert log == [("w", 0x4000 + i, i) for i in range(600)]
    await spi.write(R.PB_ADDR0, 0)
    await spi.write_words(R.PB_DATA0, range(1000, 1600), increment=False)
    assert await spi.read(R.PB_ADDR0) == 600
    assert [int(dut.core.pb.mem0[i].value) for i in (0, 255, 256, 599)] == [1000, 1255, 1256, 1599]
    log.clear()
    assert await spi.read_words(R.ID, 600, increment=False) == [R.ID_VALUE] * 600
    assert log == [("r", R.ID)] * 600


@cocotb.test()
async def fixed_address_mode(dut):
    spi = await start(dut)
    await spi.write_words(R.MEAS_PERIOD, [1, 2, 3], increment=False)
    assert await spi.read(R.MEAS_PERIOD) == 3
    assert await spi.read(R.PLAYBACK_LEN) == 0
    assert await spi.read_words(R.ID, 3, increment=False) == [R.ID_VALUE] * 3


async def link_status(spi) -> tuple[int, int, int]:
    """(frames rejected by their header, request overruns, read underruns), read on a slow
    clock."""
    word = await SpiMaster(spi.dut).read(R.LINK_STATUS)
    return word & 0xFFFF, (word >> 16) & 0xFF, word >> 24


async def link_status2(spi) -> int:
    """Write frames whose last word did not land, read on a slow clock."""
    return await SpiMaster(spi.dut).read(R.LINK_STATUS2)


OLD_SIGNATURE = 0b10110  # of the frame before the header had a count and a check byte


def check_fails(head: bytes, data: bytes, what: str) -> None:
    """The master's check of a read rejects `data`, for the reason `what` names."""
    try:
        frame.check_read(head, data)
    except frame.FrameError as error:
        assert what in str(error), error
    else:
        raise AssertionError(f"the check passed {data.hex()}")


async def underrun_frame(dut, n: int = 1, quad: bool = False) -> None:
    """A read of MEAS_PERIOD on a clock too fast for its first word, which the master's own
    check discards for its CRC-16."""
    try:
        await SpiMaster(dut, 2.0, quad).read_words(R.MEAS_PERIOD, n, increment=False)
    except frame.FrameError as error:
        assert "CRC-16" in str(error), error
    else:
        raise AssertionError("the master took a read with an underrun")


async def rejected_frame(spi) -> None:
    """A one-word write whose command byte has the last bit of its signature inverted."""
    await spi.transfer(*spi.write_frame(R.MEAS_PERIOD, [1], quad=False), flip=7)


# SCK periods against the bench's 10 ns fabric clock: the rated 25 MHz against the slowest
# fabric clock a board has, 34.9 MHz, is 13.96 ns here; 40 MHz is 8.7 ns
RATED_NS, HEADROOM_NS = 13.96, 8.7
PATTERN = [0xDEADBEEF, 0x01234567, 0x89ABCDEE, 0x0F0F0F0F]  # the third lands on PLAYBACK_CTRL
PATTERN_BACK = [0xDEADBEEF, 1, 0, 0x0F0F0F0F]  # MEAS_PERIOD, N_CHANNELS, PLAYBACK_CTRL, PLAYBACK_LEN


@cocotb.test()
async def quad_read_and_write_bursts(dut):
    spi = await start(dut, quad=True)
    assert await spi.read_words(R.ID, 2) == [R.ID_VALUE, R.VERSION_ALL]
    assert await spi.read_words(R.ID, 3, increment=False) == [R.ID_VALUE] * 3
    await spi.write_words(R.MEAS_PERIOD, PATTERN)
    assert await spi.read_words(R.MEAS_PERIOD, 4) == PATTERN_BACK
    words = [int(w) for w in np.random.default_rng(1).integers(0, 2**32, size=16)]
    await spi.write(R.PB_ADDR0, 0)
    await spi.write_words(R.PB_DATA0, words, increment=False)
    assert await spi.read(R.PB_ADDR0) == 16
    assert [int(dut.core.pb.mem0[i].value) for i in range(16)] == words
    assert await link_status(spi) == (0, 0, 0)
    assert await link_status2(spi) == 0


@cocotb.test()
async def single_and_quad_frames_interleave(dut):
    # the lane width is each frame's own choice
    spi = await start(dut)
    for i in range(6):
        quad = bool(i & 1)
        await spi.write_words(R.MEAS_PERIOD, [0x1000 + i, 0, 0, 0x2000 + i], quad=quad)
        assert await spi.read_words(R.MEAS_PERIOD, 4, quad=not quad) == [0x1000 + i, 1, 0, 0x2000 + i]
        assert await spi.read(R.ID) == R.ID_VALUE
    assert await link_status(spi) == (0, 0, 0)
    assert await link_status2(spi) == 0


@cocotb.test()
async def bad_signature_frame_is_ignored_and_counted(dut):
    spi = await start(dut)
    await spi.write(R.MEAS_PERIOD, 0x12345678)
    # every bit a clock late: the command byte no longer ends in the signature
    await spi.write_with_slipped_clock(R.MEAS_PERIOD, 0xFFFFFFFF)
    assert await spi.read(R.MEAS_PERIOD) == 0x12345678
    assert await link_status(spi) == (1, 0, 0)
    # the command bytes of the earlier register map, a write and a read: nothing lands,
    # nothing is driven
    await spi.raw_frame(bytes([0x80, 0x00, R.MEAS_PERIOD, 0xFF, 0xFF, 0xFF, 0xFF]))
    await spi.raw_frame(bytes([0x40, 0x00, R.ID, 0, 0, 0, 0, 0]))
    assert await spi.read(R.MEAS_PERIOD) == 0x12345678
    assert await link_status(spi) == (3, 0, 0)
    assert await spi.read(R.ID) == R.ID_VALUE


COMMANDS = [(write, increment, quad) for write in (True, False) for increment in (False, True)
            for quad in (False, True)]


@cocotb.test()
async def header_single_bit_errors_are_rejected_and_counted(dut):
    # each of the 40 header bits of each of the eight commands, sent inverted: the frame is
    # ignored to its end and counted once; a write puts nothing on the bus, a read fetches
    # nothing and the slave stays off the lanes
    spi = await start(dut)
    log: list = []
    cocotb.start_soon(watch_bus(dut, log))
    fast = SpiMaster(dut, RATED_NS)
    rejected = 0
    for write, increment, quad in COMMANDS:
        head = fast.head(write, R.MEAS_PERIOD, 2, increment, quad)
        out = fast.write_frame(R.MEAS_PERIOD, [0x11111111, 0x22222222], increment, quad)[1]
        for bit in range(40):
            if write:
                await fast.transfer(head, out, quad=quad, flip=bit)
            else:
                await fast.transfer(head, n_in=8, quad=quad, dummy=8, flip=bit, driven=False)
        await ClockCycles(dut.clk, 20)
        assert log == [], (write, increment, quad, log)
        rejected += 40
        assert await link_status(spi) == (rejected, 0, 0), (write, increment, quad)
        log.clear()
    assert await spi.read_words(R.MEAS_PERIOD, 4) == [0, 1, 0, 0]
    assert await link_status2(spi) == 0  # a frame rejected by its header is counted there alone


@cocotb.test()
async def old_format_frames_are_rejected(dut):
    # the frame as it was before the header had a count and a check byte: a command byte
    # ending in the signature 10110, the address, then words for as long as chip select was
    # low. Each of its eight commands is counted once and reaches nothing
    spi = await start(dut)
    await spi.write(R.MEAS_PERIOD, 0x12345678)
    log: list = []
    cocotb.start_soon(watch_bus(dut, log))
    for flags in range(8):
        command = flags << 5 | OLD_SIGNATURE
        head = bytes([command, R.MEAS_PERIOD >> 8, R.MEAS_PERIOD & 0xFF])
        quad = bool(command & R.CMD_QUAD)
        if command & 0x80:  # a write
            await spi.transfer(head, words_be([0xFFFFFFFF, 0xFFFFFFFF]), quad=quad)
        else:
            await spi.transfer(head, n_in=8, quad=quad, dummy=8, driven=False)
    await ClockCycles(dut.clk, 20)
    assert log == []
    assert await link_status(spi) == (8, 0, 0)
    assert await spi.read(R.MEAS_PERIOD) == 0x12345678


@cocotb.test()
async def wrong_signature_under_a_right_check_byte_is_rejected(dut):
    # each of the 31 other values of the command's low five bits, in each of the eight
    # commands, in a frame that is whole otherwise: the check byte is that of the header as
    # sent and a write carries its CRC-16. The signature alone rejects it
    spi = await start(dut)
    await spi.write(R.MEAS_PERIOD, 0x12345678)
    log: list = []
    cocotb.start_soon(watch_bus(dut, log))
    fast = SpiMaster(dut, RATED_NS)
    body = words_be([0xFFFFFFFF])
    rejected = 0
    for signature in range(32):
        if signature == R.CMD_SIGNATURE:
            continue
        for flags in range(8):
            command = flags << 5 | signature
            head = bytes([command, R.MEAS_PERIOD >> 8, R.MEAS_PERIOD & 0xFF, 1])
            head += bytes([frame.crc8(head)])
            quad = bool(command & R.CMD_QUAD)
            if command & 0x80:  # a write
                await fast.transfer(head, body + frame.crc16(head + body).to_bytes(2, "big"), quad=quad)
            else:
                await fast.transfer(head, n_in=7, quad=quad, dummy=8, driven=False)
            rejected += 1
    await ClockCycles(dut.clk, 20)
    assert log == []
    assert await link_status(spi) == (rejected, 0, 0)
    assert await link_status2(spi) == 0
    assert await spi.read(R.MEAS_PERIOD) == 0x12345678


@cocotb.test()
async def frames_slipped_by_one_and_two_clocks_are_rejected(dut):
    # a frame behind one or two stray clocks, with lane 0 low or high in them, and a frame
    # whose first one or two clocks were lost, so that the top bits of the address stand
    # where the signature's last bits are looked for: for each of the eight commands the
    # slave finds no signature, ignores the frame and counts it once
    spi = await start(dut)
    log: list = []
    cocotb.start_soon(watch_bus(dut, log))
    fast = SpiMaster(dut, RATED_NS)
    frames = 0
    for write, increment, quad in COMMANDS:
        out = words_be([0xFFFFFFFF]) if write else b""
        rest = {"n_in": 0 if write else 4, "dummy": 0 if write else 8, "quad": quad,
                "driven": False}
        for k in (1, 2):
            for level in (0, 1):
                await fast.transfer(b"", end=False)
                for _ in range(k):
                    await fast.clock(level)
                await fast.transfer(fast.head(write, R.MEAS_PERIOD, 1, increment, quad), out, **rest)
                frames += 1
            for top in (0x0000, 0x4000, 0x8000, 0xC000):
                head = fast.head(write, top | R.MEAS_PERIOD, 1, increment, quad)
                await fast.transfer(b"", end=False)
                for i in range(k, 8):
                    await fast.clock((head[0] >> (7 - i)) & 1)
                await fast.transfer(head[1:], out, **rest)
                frames += 1
    await ClockCycles(dut.clk, 20)
    assert log == []
    assert frames == 96 and await link_status(spi) == (frames, 0, 0)
    assert await spi.read(R.MEAS_PERIOD) == 0


@cocotb.test()
async def count_of_zero_is_256_words(dut):
    # the count byte holds 1 to 255, and 0 for 256 words: frames of 1, 255 and 256 words, on
    # one lane and on four, put exactly their words on the bus. Each write frame is
    # followed by four more bytes of clocks, which the slave must not take for a word
    spi = await start(dut)
    log: list = []
    cocotb.start_soon(watch_bus(dut, log))
    rng = np.random.default_rng(7)
    for quad in (False, True):
        m = SpiMaster(dut, RATED_NS, quad)
        for n in (1, 255, 256):
            words = [int(w) for w in rng.integers(0, 2**32, size=n)]
            head, out = m.write_frame(0x4000, words)
            assert head[3] == n % 256
            log.clear()
            await m.transfer(head, out + bytes.fromhex("0BADF00D"), quad=quad)
            await ClockCycles(dut.clk, 20)
            assert log == [("w", 0x4000 + i, words[i]) for i in range(n)], (quad, n)
            log.clear()
            assert await m.read_words(R.ID, n, increment=False) == [R.ID_VALUE] * n, (quad, n)
            await ClockCycles(dut.clk, 20)
            assert log == [("r", R.ID)] * n, (quad, n)
    assert await link_status(spi) == (0, 0, 0)
    assert await link_status2(spi) == 0


@cocotb.test()
async def sck_at_1_to_4_and_1_to_1_of_the_fabric_clock(dut):
    spi = await start(dut)
    for period in (4 * CLK_NS, CLK_NS):
        for quad in (False, True):
            fast = SpiMaster(dut, period, quad)
            await fast.write_words(R.MEAS_PERIOD, [0, 0, 0, 0])
            await fast.write_words(R.MEAS_PERIOD, PATTERN)
            assert await fast.read_words(R.MEAS_PERIOD, 4) == PATTERN_BACK, (period, quad)
            assert await fast.read(R.ID) == R.ID_VALUE
    assert await link_status(spi) == (0, 0, 0)
    assert await link_status2(spi) == 0


async def long_bursts(dut, period_ns: float, quad: bool) -> bool:
    """A 64-word read and a 64-word write at `period_ns`; whether every word was right."""
    fast = SpiMaster(dut, period_ns, quad)
    words = [int(w) for w in np.random.default_rng(2).integers(0, 2**32, size=64)]
    await fast.write(R.PB_ADDR0, 0)
    await fast.write_words(R.PB_DATA0, words, increment=False)
    slow = SpiMaster(dut)
    good = await slow.read(R.PB_ADDR0) == 64
    good &= [int(dut.core.pb.mem0[i].value) for i in range(64)] == words
    try:
        good &= await fast.read_words(R.ID, 64, increment=False) == [R.ID_VALUE] * 64
        burst = await fast.read_words(R.CTRL, 12)  # CTRL to PB_DEPTH, auto-increment
    except frame.FrameError:
        return False
    good &= burst == [await slow.read(R.CTRL + i) for i in range(12)]
    return good


@cocotb.test()
async def sck_at_the_rated_rate_against_the_slow_fabric(dut):
    spi = await start(dut)
    for quad in (False, True):
        assert await long_bursts(dut, RATED_NS, quad), quad
    assert await link_status(spi) == (0, 0, 0)
    assert await link_status2(spi) == 0


@cocotb.test()
async def first_read_word_is_in_time_at_any_phase_up_to_the_fabric_rate(dut):
    # the first word of a read has eight dummy clocks to cross both ways; whether it makes
    # it depends on where the frame falls against the fabric clock, so many frames at each
    # rate, each at its own random phase. A simulation has no setup time, so SCK equal to
    # the fabric clock is only shown to have margin by a clock a tenth faster
    spi = await start(dut)
    for period in (RATED_NS, CLK_NS, 0.9 * CLK_NS):
        for i in range(150):
            fast = SpiMaster(dut, period, quad=bool(i & 1))
            assert await fast.read(R.ID) == R.ID_VALUE, (period, i)
    assert await link_status(spi) == (0, 0, 0)
    assert await link_status2(spi) == 0


@cocotb.test()
async def sck_headroom_at_40_mhz(dut):
    # a measurement, not a requirement: 40 MHz against the slowest fabric clock. Whatever
    # the outcome, a read that fails the master's check or a word that did not land must
    # come with a counted underrun or overrun
    spi = await start(dut)
    counted = 0
    for quad in (False, True):
        right = await long_bursts(dut, HEADROOM_NS, quad)
        bad, overruns, underruns = await link_status(spi)
        dut._log.info(
            f"40 MHz against 34.9 MHz, quad {quad}: words right {right}, overruns {overruns}, "
            f"underruns {underruns}"
        )
        assert bad == 0
        assert right or overruns + underruns > counted, quad  # each lane mode by itself
        counted = overruns + underruns


@cocotb.test()
async def cs_rise_mid_word_drops_it_and_clears(dut):
    spi = await start(dut)
    await spi.write(R.MEAS_PERIOD, 0x12345678)
    await spi.abort_mid_word(R.MEAS_PERIOD, 0xFFFFFFFF)
    assert await spi.read(R.MEAS_PERIOD) == 0x12345678
    assert await spi.read(R.ID) == R.ID_VALUE
    # in a quad burst from two words before MEAS_PERIOD (an unmapped one and MEAS_TRIG): two
    # whole words, then five nibbles of a third, which would be MEAS_PERIOD's
    quad = SpiMaster(dut, quad=True)
    first = R.MEAS_PERIOD - 2
    head, out = quad.write_frame(first, [0, 0, 0xFFFFFFFF])
    await quad.transfer(head, out[:8], quad=True, end=False)
    for nibble in (0xF, 0xF, 0xF, 0xF, 0xF):
        await quad.clock(nibble)
    await quad.end()
    assert await spi.read(R.MEAS_PERIOD) == 0x12345678
    await quad.write_words(first, [0, 0, 0xA5A5A5A5])  # the same burst whole: it lands
    assert await spi.read(R.MEAS_PERIOD) == 0xA5A5A5A5
    await spi.write(R.PLAYBACK_LEN, 77)  # the next frame parses cleanly
    assert await spi.read(R.PLAYBACK_LEN) == 77
    assert await link_status(spi) == (0, 0, 0)
    assert await link_status2(spi) == 2  # the two frames cut short, each counted once


@cocotb.test()
async def write_overrun_is_counted_not_corrupted(dut):
    # the fabric clock stops in the middle of a write burst: the words the request queue
    # has no room for are dropped and the frame is counted once, at the first of them, and
    # the ones it took land in order
    spi = await start(dut)
    words = [int(w) for w in np.random.default_rng(3).integers(0, 2**32, size=12)]
    await spi.write(R.PB_ADDR0, 0)
    head, out = spi.write_frame(R.PB_DATA0, words, increment=False)
    await spi.transfer(head, out[:8], end=False)
    await Timer(5 * CLK_NS, unit="ns")  # the first two are through
    spi.fabric.cancel()
    await spi.transfer(b"", out[8:], end=False)
    spi.fabric = cocotb.start_soon(Clock(dut.clk, CLK_NS, unit="ns").start())
    await spi.end()
    await ClockCycles(dut.clk, 20)
    accepted = await spi.read(R.PB_ADDR0)
    assert accepted == 6  # two, then a queue of four
    assert await link_status(spi) == (0, 1, 0)  # one frame lost words
    assert await link_status2(spi) == 1  # and its last word is among them
    assert [int(dut.core.pb.mem0[i].value) for i in range(accepted)] == words[:accepted]
    assert await spi.read(R.ID) == R.ID_VALUE


def fabric_clock(dut):
    return cocotb.start_soon(Clock(dut.clk, CLK_NS, unit="ns").start())


async def overrun_frame(spi, base: int, words) -> None:
    """A write burst of twelve words that the fabric clock stalls inside and comes back
    for before its end: the first six words land, a word is dropped at the full queue and
    none after it is written. One overrun, and one write whose last word did not land."""
    head, out = spi.write_frame(base, words)
    await spi.transfer(head, out[:8], end=False)
    await Timer(5 * CLK_NS, unit="ns")
    spi.fabric.cancel()
    await spi.transfer(b"", out[8:32], end=False)  # four queue up, two find the queue full
    spi.fabric = fabric_clock(spi.dut)
    await ClockCycles(spi.dut.clk, 12)  # the queue has room again
    await spi.transfer(b"", out[32:])


@cocotb.test()
async def write_overrun_drops_the_rest_of_the_frame(dut):
    # the fabric clock stalls inside an auto-increment burst and comes back before the burst
    # ends: once a word was dropped, a later word of that frame would land on an earlier
    # address, so none of them may be written
    spi = await start(dut)
    log: list = []
    cocotb.start_soon(watch_bus(dut, log))
    base = 0x4000  # unmapped: the bus sees the writes, no register takes them
    words = [int(w) for w in np.random.default_rng(4).integers(0, 2**32, size=12)]
    await overrun_frame(spi, base, words)
    await ClockCycles(dut.clk, 20)
    assert log == [("w", base + i, words[i]) for i in range(6)]
    assert await link_status(spi) == (0, 1, 0)
    assert await link_status2(spi) == 1
    # the next frame is whole again
    log.clear()
    await spi.write_words(base, words[:3])
    await ClockCycles(dut.clk, 20)
    assert log == [("w", base + i, words[i]) for i in range(3)]


@cocotb.test()
async def frame_whose_header_finds_the_queue_full_is_dropped_whole(dut):
    # the queue has no room when a frame's header ends, where its request is made: the
    # frame is dropped
    # whole and counted once, also when room comes back during its words, which would
    # otherwise go to the address of the frame before. No frame sequence gets the slave
    # here (a frame end takes fabric clock edges, and the same edges make room in the
    # queue), so
    # the bench holds the queue's full flag itself over the header. Such a write never
    # reaches the fabric side, which counts the write frames that end short: it is an
    # overrun and nothing else
    spi = await start(dut)
    log: list = []
    cocotb.start_soon(watch_bus(dut, log))
    await spi.write_words(0x4000, [0x11])
    await ClockCycles(dut.clk, 20)
    dut.spi.req_full.value = Force(1)
    head, out = spi.write_frame(0x5000, [0x44, 0x55])
    await spi.transfer(head, end=False)
    dut.spi.req_full.value = Release()
    await spi.transfer(b"", out)
    await ClockCycles(dut.clk, 20)
    assert log == [("w", 0x4000, 0x11)]
    assert await link_status(spi) == (0, 1, 0)
    assert await link_status2(spi) == 0
    log.clear()
    await spi.write_words(0x5000, [0x44, 0x55])
    await ClockCycles(dut.clk, 20)
    assert log == [("w", 0x5000, 0x44), ("w", 0x5001, 0x55)]


@cocotb.test()
async def second_frame_in_a_fabric_stall_is_ignored(dut):
    # with the fabric clock stalled no frame end is seen. The first frame is whole: its
    # header and three words fill the queue and land when the clock is back. The slave has
    # then had the words that frame announced and ignores every clock until a frame end, so
    # the second frame reaches nothing, and nothing counts it
    spi = await start(dut)
    log: list = []
    cocotb.start_soon(watch_bus(dut, log))
    await ClockCycles(dut.clk, 4)
    spi.fabric.cancel()
    await spi.write_words(0x4000, [0x11, 0x22, 0x33])  # header and three words: the queue is full
    await spi.write_words(0x5000, [0x44, 0x55])
    spi.fabric = fabric_clock(dut)
    await ClockCycles(dut.clk, 20)
    assert log == [("w", 0x4000, 0x11), ("w", 0x4001, 0x22), ("w", 0x4002, 0x33)]
    assert await link_status(spi) == (0, 0, 0)
    assert await link_status2(spi) == 0  # the ignored write is lost without a count
    log.clear()
    await spi.write_words(0x5000, [0x44, 0x55])
    await ClockCycles(dut.clk, 20)
    assert log == [("w", 0x5000, 0x44), ("w", 0x5001, 0x55)]


@cocotb.test()
async def frames_during_a_fabric_stall_after_the_first_are_ignored(dut):
    # a frame end takes fabric clock edges, so while the fabric clock does not run none is
    # seen: the stall's first frame is taken, and its word lands when the clock is back;
    # every frame after it, whether one the slave would reject, a valid burst or a read, is
    # ignored: not counted, nothing on the bus, the lanes not driven
    spi = await start(dut)
    log: list = []
    cocotb.start_soon(watch_bus(dut, log))
    await ClockCycles(dut.clk, 4)
    spi.fabric.cancel()
    await spi.write(R.MEAS_PERIOD, 0x600DF00D)
    for _ in range(40):
        await rejected_frame(spi)
    await spi.write_words(R.PB_DATA0, range(300), increment=False, quad=True)
    await spi.transfer(spi.head(False, R.ID, 1), n_in=4, dummy=8, driven=False)
    spi.fabric = fabric_clock(dut)
    await ClockCycles(dut.clk, 20)
    assert log == [("w", R.MEAS_PERIOD, 0x600DF00D)]
    assert await link_status(spi) == (0, 0, 0)
    assert await spi.read(R.PB_ADDR0) == 0
    # when the stall's first frame is one the slave rejects, that one is counted, once
    log.clear()
    spi.fabric.cancel()
    for _ in range(3):
        await rejected_frame(spi)
    await spi.write(R.MEAS_PERIOD, 0x12345678)
    spi.fabric = fabric_clock(dut)
    await ClockCycles(dut.clk, 20)
    assert log == []
    assert await link_status(spi) == (1, 0, 0)
    assert await spi.read(R.MEAS_PERIOD) == 0x600DF00D
    await spi.write(R.MEAS_PERIOD, 0x12345678)
    assert await spi.read(R.MEAS_PERIOD) == 0x12345678


@cocotb.test()
async def valid_write_in_a_fabric_stall_is_ignored(dut):
    # the same with room in the queue: two valid one-word writes while the fabric clock
    # stands. The first lands when the clock is back; the second is ignored, its register is
    # not written, and nothing is counted
    spi = await start(dut)
    await spi.write(R.PLAYBACK_LEN, 0)
    await ClockCycles(dut.clk, 4)
    spi.fabric.cancel()
    await spi.write_words(R.MEAS_PERIOD, [0xCAFEF00D], increment=False)
    await spi.write_words(R.PLAYBACK_LEN, [0x01020304], increment=False)
    spi.fabric = fabric_clock(dut)
    await ClockCycles(dut.clk, 20)
    assert await spi.read(R.MEAS_PERIOD) == 0xCAFEF00D
    assert await spi.read(R.PLAYBACK_LEN) == 0
    assert await link_status(spi) == (0, 0, 0)
    assert await link_status2(spi) == 0


def flipped(data: bytes, bit: int) -> bytes:
    out = bytearray(data)
    out[bit // 8] ^= 0x80 >> (bit % 8)
    return bytes(out)


@cocotb.test()
async def write_single_bit_errors_leave_the_last_word_unlanded(dut):
    # a one-word and a three-word write with each bit of the data and of the CRC-16 inverted
    # in turn, on one lane and on four: the words before the last reach the bus as the wire
    # carried them, the last word never does, and every such frame is counted once in
    # LINK_STATUS2 and nowhere else
    spi = await start(dut)
    log: list = []
    cocotb.start_soon(watch_bus(dut, log))
    failed = 0
    bursts = ([0x600DF00D], [0x11111111, 0x22222222, 0x33333333])
    for quad in (False, True):
        m = SpiMaster(dut, RATED_NS, quad)
        for words in bursts:
            head, out = m.write_frame(0x4000, words)
            for bit in range(8 * len(out)):
                log.clear()
                await m.transfer(head, out, quad=quad, flip=40 + bit)
                await ClockCycles(dut.clk, 6)
                carried = flipped(out, bit)[:4 * len(words) - 4]
                landed = [("w", 0x4000 + i // 4, int.from_bytes(carried[i:i + 4], "big"))
                          for i in range(0, len(carried), 4)]
                assert log == landed, (quad, len(words), bit)
                failed += 1
            assert await link_status2(spi) == failed
    assert failed == 2 * (48 + 112) and await link_status(spi) == (0, 0, 0)
    for quad in (False, True):  # the same frames as they should be
        for words in bursts:
            log.clear()
            await spi.write_words(0x4000, words, quad=quad)
            await ClockCycles(dut.clk, 6)
            assert log == [("w", 0x4000 + i, word) for i, word in enumerate(words)]
    assert await link_status2(spi) == failed


@cocotb.test()
async def write_ended_inside_its_data_or_crc_counts_once(dut):
    # a three-word write with chip select raised at each byte boundary after the header,
    # those inside the CRC-16 included, and one clock before the frame's last: the whole
    # words before the cut land if they are not the last, the last never does, and each
    # frame is counted once in LINK_STATUS2
    spi = await start(dut)
    log: list = []
    cocotb.start_soon(watch_bus(dut, log))
    words = [0x11111111, 0x22222222, 0x33333333]
    failed = 0
    for quad in (False, True):
        m = SpiMaster(dut, RATED_NS, quad)
        head, out = m.write_frame(0x4000, words)
        for cut in range(len(out) + 1):
            log.clear()
            if cut < len(out):
                await m.transfer(head, out[:cut], quad=quad)
            else:  # every clock but the last
                await m.transfer(head, out[:-1], quad=quad, end=False)
                if quad:
                    await m.clock(out[-1] >> 4)
                else:
                    for i in range(7):
                        await m.clock((out[-1] >> (7 - i)) & 1)
                await m.end()
            await ClockCycles(dut.clk, 6)
            assert log == [("w", 0x4000 + i, words[i]) for i in range(min(cut // 4, 2))], (quad, cut)
            failed += 1
        assert await link_status2(spi) == failed
    assert failed == 30 and await link_status(spi) == (0, 0, 0)
    await spi.write_words(0x4000, words)
    assert await link_status2(spi) == failed


@cocotb.test()
async def write_cut_short_is_counted_at_the_next_header_too(dut):
    # the fabric side counts a short write when it sees the frame end, and it looks at a
    # frame end only when no request waits. With the fabric clock stopping twice a frame's
    # end can go by behind waiting requests: a six-word write cut after three words while
    # the clock stands, three clock edges (the frame ends for the SCK side, and the fabric
    # side takes that frame's header), then a second write while the clock stands again.
    # When the clock is back the three words and the second header are taken one per clock,
    # and the second header finds the first frame's words still owed: counted there. The
    # second frame's own word found the queue full, an overrun, so that frame is counted too
    spi = await start(dut)
    log: list = []
    cocotb.start_soon(watch_bus(dut, log))
    await ClockCycles(dut.clk, 4)
    spi.fabric.cancel()
    head, out = spi.write_frame(0x4000, [1, 2, 3, 4, 5, 6])
    await spi.transfer(head, out[:12])
    spi.fabric = fabric_clock(dut)
    for _ in range(3):
        await RisingEdge(dut.clk)
    spi.fabric.cancel()
    await spi.write_words(0x5000, [0x44])
    spi.fabric = fabric_clock(dut)
    await ClockCycles(dut.clk, 20)
    assert log == [("w", 0x4000, 1), ("w", 0x4001, 2), ("w", 0x4002, 3)]
    assert await link_status(spi) == (0, 1, 0)
    assert await link_status2(spi) == 2
    log.clear()
    await spi.write_words(0x5000, [0x44])
    await ClockCycles(dut.clk, 6)
    assert log == [("w", 0x5000, 0x44)]
    assert await link_status2(spi) == 2


@cocotb.test()
async def step_update_lands_whole_or_not_at_all(dut):
    # a loop update is CARR_STEP and CODE_STEP written as one frame: CODE_STEP, the frame's
    # last word, commits both, and a last word lands only on a matching CRC-16. With any one
    # bit of the data or of the CRC inverted the channel's steps stay as they were; the
    # CARR_STEP of such a frame is left staged, and the next whole frame replaces it
    spi = await start(dut)
    slot = dut.core.g[0].slot

    def steps() -> tuple[int, int]:
        return int(slot.carr_step.value), int(slot.code_step.value)

    old, new = [0x11111111, 0x22222222], [0xAAAAAAAA, 0xBBBBBBBB]
    await spi.write_words(R.ch(0, R.CARR_STEP), old)
    assert steps() == tuple(old)
    failed = 0
    for quad in (False, True):
        m = SpiMaster(dut, RATED_NS, quad)
        head, out = m.write_frame(R.ch(0, R.CARR_STEP), new)
        for bit in range(8 * len(out)):
            await m.transfer(head, out, quad=quad, flip=40 + bit)
            await ClockCycles(dut.clk, 6)
            assert steps() == tuple(old), (quad, bit)
            failed += 1
    assert await link_status2(spi) == failed == 160
    await spi.write_words(R.ch(0, R.CARR_STEP), new)
    assert steps() == tuple(new)
    assert await link_status2(spi) == failed


@cocotb.test()
async def good_write_is_never_counted_at_any_phase(dut):
    # a write's last word is put in the queue on the clock edge of the CRC-16's last bit,
    # and chip select may rise half a clock later: the word is still crossing to the fabric
    # side when the frame end sets out behind it. At the rated SCK and at one a tenth faster
    # than the fabric clock, 400 one-word and 400 two-word writes each, every one at its own
    # phase of the fabric clock, on one lane and on four, with chip select rising a whole
    # clock after that edge and half a clock after it (right behind the falling edge): all
    # land, none is counted
    spi = await start(dut)
    log: list = []
    cocotb.start_soon(watch_bus(dut, log))
    for period in (RATED_NS, 9.09):  # 9.09 ns: 1.1 times the 10 ns fabric clock's rate
        for hold_ps in (None, 10):
            expected = []
            log.clear()
            for i in range(800):
                m = SpiMaster(dut, period, quad=bool(i & 1))
                words = [i] if i < 400 else [i, 0xFFFFFFFF - i]
                await m.transfer(*m.write_frame(0x4000 + i, words), quad=m.quad, end=False)
                await m.end(hold_ps)
                expected += [("w", 0x4000 + i + j, word) for j, word in enumerate(words)]
            await ClockCycles(dut.clk, 6)
            assert log == expected, (period, hold_ps)
            assert await link_status2(spi) == 0, (period, hold_ps)
            assert await link_status(spi) == (0, 0, 0), (period, hold_ps)


def frame_clocks(head: bytes, out: bytes, quad: bool) -> list[int]:
    """A frame as the lane levels of its clocks: the header on lane 0, then `out` on lane 0
    or, with `quad`, on four lanes."""
    bits = [(byte >> (7 - i)) & 1 for byte in head + (b"" if quad else out) for i in range(8)]
    return bits + ([nibble for byte in out for nibble in (byte >> 4, byte & 0xF)] if quad else [])


def header_seen(clocks) -> bytes | None:
    """The header a slave assembles from lane 0 of a frame's first 40 clocks, when it passes
    the slave's two checks; None when the slave rejects the frame."""
    head = bytes(sum((clocks[8 * i + j] & 1) << (7 - j) for j in range(8)) for i in range(5))
    good = head[0] & R.CMD_SIGNATURE_MASK == R.CMD_SIGNATURE and frame.crc8(head[:4]) == head[4]
    return head if good else None


def write_seen(clocks) -> tuple[list, int, int]:
    """What the README has the slave do with a frame it sees as these clocks, a write unless
    its header fails a check: the bus writes, and what the frame adds to LINK_STATUS bits
    15:0 and to LINK_STATUS2. A rejected frame is counted once and writes nothing; of a
    write, the whole words before the last go to the bus as they came, and the last one
    only behind a CRC-16 that matches the header and the words as the slave has them."""
    head = header_seen(clocks)
    if head is None:
        return [], 1, 0
    assert head[0] & 0x80, f"the slave takes {head.hex()} for a read"
    width = 4 if head[0] & R.CMD_QUAD else 1
    symbols = [level & ((1 << width) - 1) for level in clocks[40:]]

    def value(part) -> int:
        word = 0
        for symbol in part:
            word = word << width | symbol
        return word

    n, per_word, per_crc = head[3] or frame.MAX_WORDS, 32 // width, 16 // width
    words = [value(symbols[at:at + per_word])
             for at in range(0, min(len(symbols) // per_word, n) * per_word, per_word)]
    crc = symbols[n * per_word:n * per_word + per_crc]
    whole = (len(words) == n and len(crc) == per_crc
             and value(crc) == frame.crc16(head + words_be(words)))
    addr, step = int.from_bytes(head[1:3], "big"), 1 if head[0] & R.CMD_INCR else 0
    landed = words if whole else words[:n - 1]
    return [("w", addr + i * step, word) for i, word in enumerate(landed)], 0, 0 if whole else 1


def slipped(clocks: list[int], at: int, level: int | None) -> list[int]:
    """The clocks with a stray one of `level` ahead of clock `at`, or without clock `at`."""
    return clocks[:at] + ([level] if level is not None else []) + clocks[at + (level is None):]


SLIP_LEVELS = {False: (0, 1, None), True: (0x3, 0xC, None)}  # None: the clock is lost


async def fast_counts(dut) -> tuple[int, int, int]:
    """(LINK_STATUS bits 15:0, its bits 31:16, LINK_STATUS2), read at the rated SCK."""
    fast = SpiMaster(dut, RATED_NS)
    word = await fast.read(R.LINK_STATUS)
    return word & 0xFFFF, word >> 16, await fast.read(R.LINK_STATUS2)


@cocotb.test()
async def write_with_one_clock_more_or_fewer_does_what_its_clocks_say(dut):
    # one stray clock, with either level on lane 0, or one clock lost, at every place of a
    # three-word write on one lane and on four (header, words, CRC-16), and at four places
    # of a 256-word write, one of them the place a board with a poor ground return showed
    # (behind the third data byte). The slave does with the clocks it saw what the README
    # says: a header that fails a check is rejected and counted once, and nothing reaches
    # the bus; otherwise the whole words before the last go to the bus as they came, the
    # last one does not, and LINK_STATUS2 counts the frame. No other count moves. Only a
    # stray clock among the last bits of the CRC-16, where it repeats the level beside it,
    # leaves the frame whole
    await start(dut)
    log: list = []
    cocotb.start_soon(watch_bus(dut, log))
    rng = random.Random(11)
    rejected = unlanded = whole = 0
    for quad in (False, True):
        m = SpiMaster(dut, RATED_NS, quad)
        for n in (3, 256):
            words = [rng.getrandbits(32) for _ in range(n)]
            clean = frame_clocks(*m.write_frame(0x4000, words), quad)
            places = range(len(clean))
            if n == 256:
                places = [40 + (6 if quad else 24), *rng.sample(range(40, len(clean)), 3)]
            for at in places:
                for level in SLIP_LEVELS[quad]:
                    where = (quad, n, at, level)
                    seen = slipped(clean, at, level)
                    writes, bad, failed = write_seen(seen)
                    whole += not bad + failed
                    before = await fast_counts(dut)
                    log.clear()
                    await m.raw_clocks(seen)
                    await ClockCycles(dut.clk, 6)
                    assert log == writes, where
                    assert await fast_counts(dut) == (before[0] + bad, 0, before[2] + failed), where
                    rejected, unlanded = rejected + bad, unlanded + failed
    assert (rejected, unlanded, whole) == (236, 445, 3)
    assert await link_status(m) == (rejected, 0, 0)
    assert await link_status2(m) == unlanded


@cocotb.test()
async def slipped_write_whose_checks_still_pass_is_written(dut):
    # the limit of the checks: the CRC-16 is sure to catch three wrong bits or a burst within
    # sixteen, and a stray or lost clock moves every bit behind it. Three frames picked so
    # that what the slave sees still passes: a stray clock in the second word of a step
    # update and a clock doubled in a one-word write leave a matching CRC-16, so a wrong
    # word is written and nothing is counted; a clock lost in the count leaves a header
    # that passes for two words, so the first word goes to the bus a bit early, and the
    # frame, cut short, is counted
    await start(dut)
    log: list = []
    cocotb.start_soon(watch_bus(dut, log))
    step_pair = bytes.fromhex("E110030230" "4000102A2BA5E354" "48B6")
    one_word = bytes.fromhex("A100090182" "BD500009" "E490")
    integ = bytes.fromhex("81130D0107" "00000003" "413F")
    assert step_pair == frame.write_frame(0xE1, 0x1003, [0x4000102A, 0x2BA5E354])
    assert one_word == frame.write_frame(0xA1, 0x0009, [0xBD500009])
    assert integ == frame.write_frame(0x81, 0x130D, [3])
    for data, at, level, writes, failed in (
        (step_pair, 52, 0xC, [("w", 0x1003, 0x4000102A), ("w", 0x1004, 0x2BA5CE35)], 0),
        (one_word, 43, 0x5, [("w", 0x0009, 0xBD550000)], 0),
        (integ, 24, None, [("w", 0x130D, 6)], 1),
    ):
        quad = bool(data[0] & R.CMD_QUAD)
        seen = slipped(frame_clocks(data[:5], data[5:], quad), at, level)
        assert write_seen(seen) == (writes, 0, failed)
        before = await fast_counts(dut)
        log.clear()
        await SpiMaster(dut, RATED_NS, quad).raw_clocks(seen)
        await ClockCycles(dut.clk, 6)
        assert log == writes, data.hex()
        assert await fast_counts(dut) == (before[0], 0, before[2] + failed), data.hex()


@cocotb.test()
async def burst_that_gained_a_clock_is_repaired_from_its_index(dut):
    # 256 words into the playback memory with one stray clock behind the third data byte,
    # on one lane and on four: 255 words are written as the slave saw them, wrong from the
    # first on, the index has moved with them, and LINK_STATUS2 counts the frame. The
    # master writes the index again and repeats the frame, as the README has it do, and the
    # memory holds the words
    spi = await start(dut)
    words = [int(w) for w in np.random.default_rng(8).integers(0, 2**32, size=256)]
    for failed, quad in enumerate((False, True), start=1):
        m = SpiMaster(dut, RATED_NS, quad)
        await m.write(R.PB_ADDR0, 0)
        head, out = m.write_frame(R.PB_DATA0, words, increment=False)
        seen = slipped(frame_clocks(head, out, quad), 40 + (6 if quad else 24), 0xC if quad else 1)
        writes, _, _ = write_seen(seen)
        await m.raw_clocks(seen)
        assert await m.read(R.PB_ADDR0) == 255
        memory = [int(dut.core.pb.mem0[i].value) for i in range(255)]
        assert memory == [word for _, _, word in writes]
        assert all(a != b for a, b in zip(memory, words, strict=False))
        assert await link_status2(spi) == failed
        await m.write(R.PB_ADDR0, 0)
        await m.transfer(head, out, quad=quad)
        assert await m.read(R.PB_ADDR0) == 256
        assert [int(dut.core.pb.mem0[i].value) for i in range(256)] == words
        assert await link_status2(spi) == failed
    assert await link_status(spi) == (0, 0, 0)


@cocotb.test()
async def read_with_one_clock_more_or_fewer_is_never_taken_wrong(dut):
    # the slave sees one SCK edge more than the master makes, or one fewer, at every clock of
    # a three-word read on one lane and on four: in the header (a stray edge there with
    # either level on lane 0), the dummy clocks, the words, the CRC-16 and the closing byte.
    # Where the header then fails a check on the slave's side, the frame is rejected and
    # counted and no lane is driven. Elsewhere the slave answers a clock early or late, and
    # the master's check fails unless the slip came too late to move a bit the master
    # samples: it never passes wrong words. The next read is right every time
    spi = await start(dut)
    value = 0x9E3779B1
    await spi.write(R.MEAS_PERIOD, value)
    rejected = right = 0
    for quad in (False, True):
        m = SpiMaster(dut, RATED_NS, quad)
        head = m.head(False, R.MEAS_PERIOD, 3, increment=False)
        sent = frame_clocks(head, bytes(2), False)  # lane 0 rests at 0 behind the header
        total = 48 + 15 * (2 if quad else 8)
        for at in range(total):
            for level in (0, 1, None) if at < 40 else (0, None):
                where = (quad, at, level)
                refused = header_seen(slipped(sent, at, level)) is None
                await m._begin(None)
                driven = reply = 0
                for clock in range(total):
                    mosi = sent[clock] if clock < 40 else 0
                    if clock == at and level is not None:  # an edge the master did not make
                        dut.spi_io_i.value = level
                        await Timer(m.half_ns, unit="ns")
                        dut.spi_sck.value = 1
                        await Timer(m.half_ns, unit="ns")
                        dut.spi_sck.value = 0
                    dut.spi_io_i.value = mosi
                    await Timer(m.half_ns, unit="ns")
                    enabled, lanes = int(dut.spi_io_oe.value), dut.spi_io_o.value
                    driven |= enabled
                    if clock >= 48:  # a lane the slave is not on reads its pull-down
                        if quad:
                            reply = reply << 4 | (int(lanes) if enabled == 0b1111 else 0)
                        else:
                            reply = reply << 1 | (int(lanes[1]) if enabled & 0b0010 else 0)
                    if clock != at or level is not None:  # else: an edge the slave did not see
                        dut.spi_sck.value = 1
                    await Timer(m.half_ns, unit="ns")
                    dut.spi_sck.value = 0
                await m.end()
                try:
                    words = frame.check_read(head, reply.to_bytes(15, "big"))
                except frame.FrameError:
                    words = None
                if refused:
                    assert driven == 0 and words is None, where
                    rejected += 1
                else:
                    assert words in (None, [value] * 3), where
                    right += words is not None
                assert await m.read(R.ID) == R.ID_VALUE, where
    assert rejected > 200 and right < 20, (rejected, right)
    assert await link_status(spi) == (rejected, 0, 0)
    assert await link_status2(spi) == 0


@cocotb.test()
async def readiness_reads_through_a_hard_reset_are_answered_right_or_not_at_all(dut):
    # a master that reads ID and VERSION while the FPGA comes out of a hard reset: the reset
    # ends ahead of each clock of each of the two reads in turn, and right behind its rising
    # edge, with lane 0 at either level after the header. The read whose reset ended ahead
    # of its first clock is answered. In every other the slave drives no lane and puts
    # nothing on the bus, so the read fails the master's check. After each, the two reads
    # are right, and now and then the master goes on as the README says: the soft reset
    # that zeroes the counts, then a write
    spi = await start(dut)
    log: list = []
    cocotb.start_soon(watch_bus(dut, log))
    m = SpiMaster(dut, RATED_NS)
    for addr, want, on_the_wire in ((R.ID, R.ID_VALUE, "01000001c0"),
                                    (R.VERSION, R.VERSION_ALL, "01000101d5")):
        head = frame.header(R.CMD_READ, addr, 1)
        assert head.hex() == on_the_wire
        bits = frame_clocks(head, b"", False)
        for level in (0, 1):
            for release in range(2 * 104 + 1):  # in half clocks: even ahead of a rising edge
                where = (addr, level, release)
                dut.rst.value = 1
                await ClockCycles(dut.clk, 3)
                log.clear()
                await m._begin(None)
                driven = reply = 0
                for clock in range(104):
                    if release == 2 * clock:
                        dut.rst.value = 0
                    dut.spi_io_i.value = bits[clock] if clock < 40 else level
                    await Timer(m.half_ns, unit="ns")
                    enabled = int(dut.spi_io_oe.value)
                    driven |= enabled
                    if clock >= 48:
                        reply = reply << 1 | (int(dut.spi_io_o.value[1]) if enabled == 0b0010 else 0)
                    dut.spi_sck.value = 1
                    await Timer(1, unit="ns")
                    if release == 2 * clock + 1:
                        dut.rst.value = 0
                    await Timer(m.half_ns - 1, unit="ns")
                    dut.spi_sck.value = 0
                await m.end()
                dut.rst.value = 0
                await ClockCycles(dut.clk, 6)
                if release == 0:
                    assert frame.check_read(head, reply.to_bytes(7, "big")) == [want], where
                    assert log == [("r", addr)], where
                else:
                    assert driven == 0 and log == [], where
                    check_fails(head, reply.to_bytes(7, "big"), "closing byte")
                assert await m.read(R.ID) == R.ID_VALUE, where
                assert await m.read(R.VERSION) == R.VERSION_ALL, where
                if release % 16 == 1:
                    await m.write(R.CTRL, R.CTRL_RESET)
                    assert await fast_counts(dut) == (0, 0, 0), where
                    await m.write(R.MEAS_PERIOD, release)
                    assert await m.read(R.MEAS_PERIOD) == release, where
    assert await link_status2(spi) == 0


@cocotb.test()
async def long_frames_are_counted_and_addressed_to_their_end(dut):
    # the fabric side counts a frame's words in eight bits and steps a read's address in
    # sixteen: a write of 200 words cut inside its CRC-16 and one of 256 with the CRC's last
    # bit wrong are each counted, with every word but the last on the bus, and a read of 256
    # words fetches 256 addresses in order
    spi = await start(dut)
    log: list = []
    cocotb.start_soon(watch_bus(dut, log))
    m = SpiMaster(dut, RATED_NS)
    head, out = m.write_frame(0x4000, range(200))
    await m.transfer(head, out[:-1])
    await ClockCycles(dut.clk, 6)
    assert log == [("w", 0x4000 + i, i) for i in range(199)]
    assert await link_status2(spi) == 1
    log.clear()
    q = SpiMaster(dut, RATED_NS, quad=True)
    head, out = q.write_frame(0x4000, range(256))
    await q.transfer(head, out, quad=True, flip=8 * (len(head) + len(out)) - 1)
    await ClockCycles(dut.clk, 6)
    assert [e for e in log if e[0] == "w"] == [("w", 0x4000 + i, i) for i in range(255)]
    assert await link_status2(spi) == 2
    await ClockCycles(dut.clk, 6)
    log.clear()
    await m.read_words(0x4000, 256)
    await ClockCycles(dut.clk, 6)
    assert log == [("r", 0x4000 + i) for i in range(256)]
    assert await link_status(spi) == (0, 0, 0)


@cocotb.test()
async def write_ended_inside_its_header_moves_no_counter(dut):
    # chip select rising after 9, 16 and 39 clocks of a write's header: the slave has not
    # yet judged the frame, so nothing is written and neither link word moves
    spi = await start(dut)
    await spi.write(R.MEAS_PERIOD, 0x12345678)
    head, _ = spi.write_frame(R.MEAS_PERIOD, [0xFFFFFFFF], quad=False)
    bits = "".join(f"{byte:08b}" for byte in head)
    for clocks in (9, 16, 39):
        await spi.transfer(b"", end=False)
        for bit in bits[:clocks]:
            await spi.clock(int(bit))
        await spi.end()
    assert await link_status(spi) == (0, 0, 0)
    assert await link_status2(spi) == 0
    assert await spi.read(R.MEAS_PERIOD) == 0x12345678


@cocotb.test()
async def clocks_after_a_write_change_nothing(dut):
    # 1 to 40 more clocks after a write's CRC-16, on one lane and on four: no lane is
    # driven, nothing more is written, nothing is counted, and the next frame is its own
    spi = await start(dut)
    log: list = []
    cocotb.start_soon(watch_bus(dut, log))
    for quad in (False, True):
        for trailing in range(1, 41):
            tight = SpiMaster(dut, RATED_NS, quad, cs_high_ns=5 * CLK_NS)
            log.clear()
            await tight.transfer(*tight.write_frame(0x4000, [trailing, 0xFFFFFFFF]), quad=quad,
                                 end=False)
            for i in range(trailing):
                await tight.clock(0xF * (i & 1))
            await tight.end()
            await ClockCycles(dut.clk, 6)
            assert log == [("w", 0x4000, trailing), ("w", 0x4001, 0xFFFFFFFF)], (quad, trailing)
    assert await link_status(spi) == (0, 0, 0)
    assert await link_status2(spi) == 0


@cocotb.test()
async def read_crc_and_closing_byte(dut):
    # after its words a read sends the CRC-16 over the header and the words, then the
    # complement of the CRC's low byte, and lets go of the lanes: one, ten and 256 words,
    # on one lane and on four, from one address and from addresses that advance
    spi = await start(dut)
    await spi.write_words(R.MEAS_PERIOD, PATTERN)
    for quad in (False, True):
        m = SpiMaster(dut, RATED_NS, quad)
        for n in (1, 10, 256):
            for increment in (False, True):
                where = (quad, n, increment)
                head = m.head(False, R.ID, n, increment)
                data = await m.transfer(head, n_in=4 * n + 3, quad=quad, dummy=8, end=False)
                for _ in range(3):
                    await m.clock()  # nobody drives
                await m.end()
                words = frame.check_read(head, data)
                assert data[-3:] == frame.read_tail(head, words), where
                assert data[-1] == ~data[-2] & 0xFF, where
                first = min(n, 16)
                if increment:
                    assert words[:first] == [await spi.read(R.ID + i) for i in range(first)], where
                else:
                    assert words == [R.ID_VALUE] * n, where
                assert words == await spi.read_words(R.ID, n, increment), where
    assert await link_status(spi) == (0, 0, 0)
    assert await link_status2(spi) == 0


@cocotb.test()
async def underrun_returns_the_complemented_crc(dut):
    # a clock too fast for the first word: the frame carries zeros, the CRC-16 of the
    # header and those zeros with every bit inverted, and a closing byte that is still the
    # complement of the byte before it. The master's check fails on the CRC, so it discards
    # the frame without reading a counter; the frame is counted once
    spi = await start(dut)
    await spi.write(R.MEAS_PERIOD, 0x12345678)
    for i, quad in enumerate((False, True)):
        hasty = SpiMaster(dut, 2.0, quad)
        head = hasty.head(False, R.MEAS_PERIOD, 4, increment=False)
        data = await hasty.transfer(head, n_in=19, quad=quad, dummy=8)
        assert data == bytes(16) + frame.read_tail(head, [0] * 4, underrun=True), quad
        check_fails(head, data, "CRC-16")
        assert await link_status(spi) == (0, 0, i + 1)
        assert await spi.read(R.MEAS_PERIOD) == 0x12345678


@cocotb.test()
async def underrun_inside_a_burst_complements_the_crc(dut):
    # a word in the middle of a burst that is not there in time (the bench holds the
    # response queue's empty flag when the third of five words is taken): the words before
    # it are right, zeros from it on, the CRC-16 over what was sent inverted, one count, and
    # the next frame is clean
    spi = await start(dut)
    word = 0x12345678
    await spi.write(R.MEAS_PERIOD, word)
    for i, quad in enumerate((False, True)):
        head = spi.head(False, R.MEAS_PERIOD, 5, increment=False, quad=quad)
        data = await spi.transfer(head, n_in=4, quad=quad, dummy=8, end=False)
        dut.spi.resp_empty.value = Force(1)  # the second word is on its way out already
        data += await spi.transfer(b"", n_in=4, quad=quad, end=False)
        dut.spi.resp_empty.value = Release()
        data += await spi.transfer(b"", n_in=15, quad=quad)
        sent = [word, word, 0, 0, 0]
        assert data == words_be(sent) + frame.read_tail(head, sent, underrun=True), quad
        check_fails(head, data, "CRC-16")
        assert await link_status(spi) == (0, 0, i + 1)
        assert await spi.read_words(R.MEAS_PERIOD, 5, increment=False, quad=quad) == [word] * 5


@cocotb.test()
async def read_against_silent_lanes_fails_the_check(dut):
    # a read nobody answers, after a header the slave rejects and from a slave held in
    # reset: the slave stays off the lanes, the master samples their rest level, and its
    # check fails on the closing byte, which cannot be the complement of the byte before it
    spi = await start(dut)
    for held in (False, True):
        dut.rst.value = int(held)
        for quad in (False, True):
            for n in (1, 4):
                head = spi.head(False, R.ID, n, quad=quad)
                flip = None if held else 39
                # the slave is held to driving nothing at every clock; lanes at rest then
                # fail the master's check on the closing byte
                data = await spi.transfer(head, n_in=4 * n + 3, quad=quad, dummy=8, flip=flip,
                                          driven=False)
                check_fails(head, data, "closing byte")
        if not held:
            assert await link_status(spi) == (4, 0, 0)
    dut.rst.value = 0
    await ClockCycles(dut.clk, 4)
    assert await spi.read(R.ID) == R.ID_VALUE
    assert await link_status(spi) == (0, 0, 0)  # frames during a reset are not counted


@cocotb.test()
async def read_underrun_is_counted_and_realigns(dut):
    # a clock so fast that the first word cannot be there after eight dummy clocks: the
    # master's check discards the frame, which is counted once; the next frame is whole again
    spi = await start(dut)
    await spi.write(R.MEAS_PERIOD, 0x12345678)
    for quad in (False, True):
        await underrun_frame(dut, 4, quad)
        assert await spi.read(R.MEAS_PERIOD) == 0x12345678
        assert await spi.read(R.ID) == R.ID_VALUE
    assert await link_status(spi) == (0, 0, 2)
    # an underrun is a word of the frame that was late, and the slave takes no word past
    # the frame's last: with nothing more to take once the second of two words is on its
    # way out, a frame counts nothing
    for quad in (False, True):
        head = spi.head(False, R.ID, 2, quad=quad)
        got = await spi.transfer(head, n_in=4, quad=quad, dummy=8, end=False)
        dut.spi.resp_empty.value = Force(1)
        got += await spi.transfer(b"", n_in=7, quad=quad)
        dut.spi.resp_empty.value = Release()
        assert frame.check_read(head, got) == [R.ID_VALUE, R.VERSION_ALL], quad
    assert await link_status(spi) == (0, 0, 2)


@cocotb.test()
async def read_cut_short_after_the_header_leaves_the_next_read_clean(dut):
    # chip select rising right after a read's header, before any dummy clock, at any phase
    # of the fabric clock: the word that read was about to fetch must not show up in the
    # next frame
    spi = await start(dut)
    await spi.write(R.MEAS_PERIOD, 0x0BADF00D)
    for i in range(24):
        cut = SpiMaster(dut, (RATED_NS, 4 * CLK_NS, 82.6)[i % 3], quad=bool(i & 1))
        await cut.read_header_only(R.MEAS_PERIOD, quad=cut.quad)
        assert await cut.read(R.ID) == R.ID_VALUE, i
    assert await link_status(spi) == (0, 0, 0)
    assert await link_status2(spi) == 0


@cocotb.test()
async def read_cut_short_anywhere_leaves_the_next_read_clean(dut):
    # a read of one word or of many, cut at the end of its header, inside its dummy clocks,
    # inside a word or inside its tail, then chip select high over exactly three to six
    # fabric clock edges with the fabric clock running: the next read returns its own words
    # under a check that passes, and nothing is counted. A read cut before its last word
    # still has words to fetch, and must not fetch them into the next frame
    spi = await start(dut)
    await spi.write(R.MEAS_PERIOD, 0x0BADF00D)
    for quad in (False, True):
        m = SpiMaster(dut, RATED_NS, quad)
        head = m.head(False, R.ID, 2)
        for n1 in (1, 2, 5, 40):
            cut_head = m.head(False, R.MEAS_PERIOD, n1, increment=False)
            for cut in (0, 1, 7, 8, 9, 16, 24, 40, 41, 72):
                for edges in (3, 4, 5, 6):
                    where = (quad, n1, cut, edges)
                    await m.transfer(cut_head, end=False)
                    await m.read_clocks(n1, cut, quad)
                    await RisingEdge(dut.clk)
                    after_ps = random.randint(300, 9700)
                    await Timer(after_ps, unit="ps")
                    dut.spi_cs_n.value = 1
                    dut.spi_io_i.value = 0
                    await Timer(edges * 1000 * CLK_NS - after_ps + random.randint(300, 9700), unit="ps")
                    dut.spi_cs_n.value = 0
                    await Timer(m.half_ns, unit="ns")
                    got = await m.transfer(head, n_in=11, quad=quad, dummy=8)
                    assert frame.check_read(head, got) == [R.ID_VALUE, R.VERSION_ALL], where
    assert await link_status(spi) == (0, 0, 0)
    assert await link_status2(spi) == 0


@cocotb.test()
async def read_in_a_fabric_stall_at_a_frame_end_is_marked(dut):
    # the fabric clock stops right after the third edge of a frame end: the slave's side of
    # the response queue has been cleared and the fabric side has not, so the queue shows
    # words of the read before, whole or cut short. A read sent while the clock stands must
    # not return them as its own. Its reply is one of two byte strings and nothing else: its
    # words under their check, when the clock is back early in its header (ten clocks or more
    # before the header's end); zeros with the complemented CRC-16 and its closing byte, when
    # the clock is back after its dummy clocks; and one or the other when the clock is back
    # in between
    spi = await start(dut)
    await spi.write(R.MEAS_PERIOD, 0x0BADF00D)
    marked = 0
    for quad in (False, True):
        m = SpiMaster(dut, RATED_NS, quad)
        word = 8 if quad else 32  # clocks
        # the read before: its words, and the clocks sent after its header (None: all of it).
        # Four whole words bring the queue's pointers round to where they started
        befores = ((1, None), (2, None), (3, None), (4, None), (5, None), (1, 0), (1, 6),
                   (4, 8 + word), (8, 8 + 3 * word))
        for n1, cut in befores:
            for run in range(12):
                n2, back = 1 + run % 2, ("early", "between", "late")[run // 2 % 3]
                head = m.head(False, R.MEAS_PERIOD, n1, increment=False)
                if cut is None:
                    got = await m.transfer(head, n_in=4 * n1 + 3, quad=quad, dummy=8, end=False)
                    assert frame.check_read(head, got) == [0x0BADF00D] * n1
                else:
                    await m.transfer(head, end=False)
                    await m.read_clocks(n1, cut, quad)
                await Timer(random.randint(1, 12000), unit="ps")
                dut.spi_cs_n.value = 1
                m._open = False
                for _ in range(3):
                    await RisingEdge(dut.clk)
                await Timer(1, unit="ns")
                spi.fabric.cancel()
                await Timer(50, unit="ns")
                # the clock comes back this long after chip select falls: the header's last
                # clock rises 40 SCK periods after that, the last dummy clock 48
                frame_ns = (48 + n2 * word + 3 * word // 4) * RATED_NS
                back_ns = {"early": random.randint(10, int(30 * RATED_NS)),
                           "between": random.randint(int(30 * RATED_NS) + 1, int(48 * RATED_NS) + 19),
                           "late": random.randint(int(48 * RATED_NS) + 20, int(frame_ns) + 100)}[back]

                async def restart(after_ns=back_ns):
                    await FallingEdge(dut.spi_cs_n)
                    await Timer(after_ns, unit="ns")
                    spi.fabric = fabric_clock(dut)

                cocotb.start_soon(restart())
                head = m.head(False, R.ID, n2)
                got = await m.transfer(head, n_in=4 * n2 + 3, quad=quad, dummy=8)
                where = (quad, n1, cut, n2, back, back_ns)
                right = [R.ID_VALUE, R.VERSION_ALL][:n2]
                answered = words_be(right) + frame.read_tail(head, right)
                underrun = bytes(4 * n2) + frame.read_tail(head, [0] * n2, underrun=True)
                allowed = {"early": (answered,), "between": (answered, underrun), "late": (underrun,)}
                assert got in allowed[back], (where, got.hex())
                marked += got == underrun
                await Timer(int(frame_ns) + 200, unit="ns")
                await ClockCycles(dut.clk, 30)
                assert await spi.read(R.ID) == R.ID_VALUE, where
    assert marked >= 2 * len(befores) * 4  # every read the clock came back too late for
    assert await link_status(spi) == (0, 0, marked % 256)
    assert await link_status2(spi) == 0


def check_must_fail(lost: list[int], n: int) -> bool:
    """Whether the master's check is sure to reject a read of `n` words that lost these bits
    (indexes over the words, the CRC-16 and the closing byte, in order) to the pull-downs: a
    lost bit of the closing byte leaves it no complement of the byte before it, and the
    CRC-16 catches up to three wrong bits and any number within 16. A larger loss can leave
    a matching CRC, which no rule of the frame forbids."""
    closing = 8 * (4 * n + 2)
    return bool(lost) and (lost[-1] >= closing or len(lost) <= 3 or lost[-1] - lost[0] < 16)


async def check_read_under_pulses(master: SpiMaster, head: bytes, quad: bool, expected: int,
                                  at_least: int, before_word=None) -> list[int]:
    """The words and the tail of a read frame whose header is out, taken with pulses on chip
    select (`before_word(i)` may start some): every bit sampled while the slave drove is the
    frame's, the CRC-16 and the closing byte included; a symbol sampled under a pulse reads
    the pull-downs' zero; `at_least` words are clear of any pulse; and the master's check
    passes when no bit was lost and fails for every loss the CRC-16 is sure to catch.
    Returns the indexes of the bits lost."""
    n = head[3] or frame.MAX_WORDS
    data, released = bytearray(), bytearray()
    for i in range(n):
        if before_word is not None:
            before_word(i)
        data += await master.transfer(b"", n_in=4, quad=quad, end=False)
        released += master.released
    data += await master.transfer(b"", n_in=3, quad=quad, end=False)
    released += master.released
    clear = sum(not any(released[4 * i:4 * i + 4]) for i in range(n))
    assert clear >= at_least, f"{clear} of {n} words read clear of a pulse"
    sent = words_be([expected] * n) + frame.read_tail(head, [expected] * n)
    seen = bytes(byte & ~mask & 0xFF for byte, mask in zip(sent, released, strict=True))
    assert bytes(data) == seen, (bytes(data).hex(), seen.hex())
    lost = [8 * i + bit for i, (byte, mask) in enumerate(zip(sent, released, strict=True))
            for bit in range(8) if byte & mask & (0x80 >> bit)]
    if not lost:
        assert frame.check_read(head, bytes(data)) == [expected] * n
    elif check_must_fail(lost, n):
        check_fails(head, bytes(data), "")
    return lost


async def pulse_cs_at_a_sample(master: SpiMaster) -> None:
    """A 2 ns pulse on chip select across the master's next sample of the lanes."""
    await Timer(round(master.half_ns * 1000) - 1000, unit="ps")
    master.dut.spi_cs_n.value = 1
    await Timer(2000, unit="ps")
    master.dut.spi_cs_n.value = 0


@cocotb.test()
async def read_symbols_under_a_cs_pulse_are_lost_and_the_check_says_so(dut):
    # one short pulse on chip select across each sample of a read in turn, on one lane and
    # on four: the symbol under it reads the pull-downs' zero and every other bit is the
    # frame's, the ones beside it and the three closing bytes included; the frame passes the
    # master's check when the symbol was zero anyway and fails it when a one was lost,
    # whether in a word, in the CRC-16 or in the closing byte
    spi = await start(dut)
    n, value = 3, 0x0BADF00D
    await spi.write(R.MEAS_PERIOD, value)
    for quad in (False, True):
        fast = SpiMaster(dut, RATED_NS, quad)
        head = fast.head(False, R.MEAS_PERIOD, n, increment=False)
        sent = words_be([value] * n) + frame.read_tail(head, [value] * n)
        bits = 4 if quad else 1  # per sample
        whole = failed = 0
        for symbol in range(8 * len(sent) // bits):
            await fast.transfer(head, dummy=8, end=False)

            async def pulse(symbol=symbol, fast=fast):
                if symbol:
                    await Timer(round(2 * fast.half_ns * 1000) * symbol, unit="ps")
                await pulse_cs_at_a_sample(fast)

            pulsing = cocotb.start_soon(pulse())
            lost = await check_read_under_pulses(fast, head, quad, value, n - 1)
            await pulsing
            await fast.end()
            under = range(bits * symbol, bits * symbol + bits)
            assert lost == [i for i in under if sent[i // 8] & (0x80 >> i % 8)], (quad, symbol)
            assert fast.released_samples == symbol + 1, (quad, symbol)
            whole, failed = whole + (not lost), failed + bool(lost)
        assert whole >= 4 and failed >= 20, (quad, whole, failed)
    assert await link_status(spi) == (0, 0, 0)
    assert await link_status2(spi) == 0


async def glitch_cs(dut, active: list, widths_ns) -> int:
    """While active[0] is set, pulse chip select high for a few nanoseconds at random times, as
    ground bounce does when the data lanes switch; returns the number of pulses."""
    n = 0
    while active[0]:
        await Timer(random.randint(20_000, 400_000), unit="ps")
        if not active[0]:
            break
        dut.spi_cs_n.value = 1
        await Timer(random.choice(widths_ns), unit="ns")
        dut.spi_cs_n.value = 0
        n += 1
    return n


async def pulse_cs_after_fall(dut, at_ps: int, width_ps: int) -> None:
    """One high pulse on chip select, starting at_ps after its next falling edge."""
    await with_timeout(FallingEdge(dut.spi_cs_n), 1, "ms")  # the bench's own frame start
    await Timer(at_ps, unit="ps")
    dut.spi_cs_n.value = 1
    await Timer(width_ps, unit="ps")
    dut.spi_cs_n.value = 0


@cocotb.test()
async def cs_glitch_right_after_the_frame_start_does_not_end_it(dut):
    # one pulse on chip select at each nanosecond of a frame's first 32, at every phase of the
    # fabric clock: for the earliest of them the fabric clock has not seen chip select low
    # yet, the first SCK edge at
    # the rated rate falls inside those 32 ns, and the frame logic must not take the pulse for
    # the end of the frame before. A write, then a read back through a frame with the same pulse
    spi = await start(dut)
    n = 0
    for quad in (False, True):
        fast = SpiMaster(dut, RATED_NS, quad)
        for width_ps in (1000, 8000):
            for at_ps in range(1000, 33_000, 1000):
                for phase_ps in range(500, 1000 * CLK_NS, 1000):
                    n += 1
                    where = (quad, width_ps, at_ps, phase_ps)
                    pulse = cocotb.start_soon(pulse_cs_after_fall(dut, at_ps, width_ps))
                    await fast.transfer(*fast.write_frame(R.MEAS_PERIOD, [n], increment=False),
                                        quad=quad, phase_ps=phase_ps, end=False)
                    await pulse
                    await fast.end()
                    assert int(dut.core.meas_period.value) == n, where
                    pulse = cocotb.start_soon(pulse_cs_after_fall(dut, at_ps, width_ps))
                    head = fast.head(False, R.MEAS_PERIOD, 1, increment=False)
                    got = await fast.transfer(head, n_in=7, quad=quad, dummy=8, phase_ps=phase_ps,
                                              end=False)
                    await pulse
                    await fast.end()
                    assert frame.check_read(head, got) == [n], where
    assert await link_status(spi) == (0, 0, 0)
    assert await link_status2(spi) == 0


async def pulse_cs_on_fabric_edges(dut, n_edges: int, width_ps: int) -> None:
    """A high pulse on chip select across each of the next n_edges fabric clock edges, with
    chip select low in between: every one of those edges samples it high."""
    await RisingEdge(dut.clk)
    await Timer(1000 * CLK_NS - width_ps // 2, unit="ps")
    for _ in range(n_edges):
        dut.spi_cs_n.value = 1
        await Timer(width_ps, unit="ps")
        dut.spi_cs_n.value = 0
        await Timer(1000 * CLK_NS - width_ps, unit="ps")


@cocotb.test()
async def cs_glitches_on_consecutive_fabric_edges_do_not_end_a_frame(dut):
    # pulses shorter than a fabric clock that fall on two, three and six fabric clock edges
    # in a row: each edge samples chip select high, but it was low in between, so neither
    # the frame logic nor the fabric side may take them for a frame end. In a write burst
    # and in a read burst, on one lane and on four. The slave releases the lanes for a
    # pulse's length, so a read word sampled under one is not read data; every other word,
    # the ones after a pulse included, must be right
    spi = await start(dut)
    words = [int(w) for w in np.random.default_rng(6).integers(0, 2**32, size=40)]
    for quad in (False, True):
        for period in (82.6, RATED_NS):
            fast = SpiMaster(dut, period, quad)
            for n_edges in (2, 3, 6):
                where = (quad, period, n_edges)
                await fast.write(R.PB_ADDR0, 0)
                head, out = fast.write_frame(R.PB_DATA0, words, increment=False)
                await fast.transfer(head, end=False)
                for i in range(len(words)):
                    if i % 8 == 4:
                        pulses = cocotb.start_soon(pulse_cs_on_fabric_edges(dut, n_edges, 6000))
                    await fast.transfer(b"", out[4 * i:4 * i + 4], quad=quad, end=False)
                await fast.transfer(b"", out[-2:], quad=quad, end=False)
                await pulses
                await fast.end()
                assert await spi.read(R.PB_ADDR0) == len(words), where
                assert [int(dut.core.pb.mem0[i].value) for i in range(len(words))] == words, where
                await spi.write(R.MEAS_PERIOD, 0x0BADF00D)
                head = fast.head(False, R.MEAS_PERIOD, 40, increment=False)
                await fast.transfer(head, dummy=8, end=False)
                started = []

                def pulse_in_every_eighth_word(i, n_edges=n_edges, started=started):
                    if i % 8 == 4:
                        started.append(cocotb.start_soon(pulse_cs_on_fabric_edges(dut, n_edges, 6000)))

                await check_read_under_pulses(fast, head, quad, 0x0BADF00D, 30,
                                              pulse_in_every_eighth_word)
                await started[-1]
                await fast.end()
    assert await link_status(spi) == (0, 0, 0)
    assert await link_status2(spi) == 0


@cocotb.test()
async def cs_glitches_inside_a_frame_do_not_end_it(dut):
    # chip select pulsing high for less than a fabric clock inside a frame: a frame ends only
    # when chip select has stayed high over three fabric clock edges, so every word of a long
    # write burst lands and a read burst returns its words, on one lane and on four (but
    # for the read words sampled under a pulse, when the slave has let the lanes go)
    spi = await start(dut)
    words = [int(w) for w in np.random.default_rng(5).integers(0, 2**32, size=200)]
    for quad in (False, True):
        for period in (82.6, RATED_NS):
            fast = SpiMaster(dut, period, quad)
            await fast.write(R.PB_ADDR0, 0)
            active = [True]
            glitcher = cocotb.start_soon(glitch_cs(dut, active, (1, 3, 8)))
            await fast.transfer(*fast.write_frame(R.PB_DATA0, words, increment=False),
                                quad=quad, end=False)
            active[0] = False
            pulses = await glitcher
            await Timer(20, unit="ns")
            await fast.end()
            assert pulses > 20, pulses
            assert await spi.read(R.PB_ADDR0) == len(words), (quad, period)
            assert [int(dut.core.pb.mem0[i].value) for i in range(len(words))] == words
            await spi.write(R.MEAS_PERIOD, 0x0BADF00D)
            active = [True]
            glitcher = cocotb.start_soon(glitch_cs(dut, active, (1, 3, 8)))
            head = fast.head(False, R.MEAS_PERIOD, 60, increment=False)
            await fast.transfer(head, dummy=8, end=False)
            # on one lane a word takes 32 clocks and about half the words meet a pulse
            await check_read_under_pulses(fast, head, quad, 0x0BADF00D, 20)
            active[0] = False
            await glitcher
            await Timer(20, unit="ns")
            await fast.end()
    assert await link_status(spi) == (0, 0, 0)
    assert await link_status2(spi) == 0


@cocotb.test()
async def five_fabric_clocks_of_cs_high_separate_frames(dut):
    # the documented minimum between frames, at any phase: reads of different registers back
    # to back, a read cut short among them, each returning its own word
    spi = await start(dut)
    await spi.write(R.MEAS_PERIOD, 0x0BADF00D)
    await spi.write(R.PLAYBACK_LEN, 77)
    for i in range(120):
        tight = SpiMaster(dut, RATED_NS, quad=bool(i & 1), cs_high_ns=5 * CLK_NS)
        if i % 5 == 0:
            await tight.read_header_only(R.PLAYBACK_LEN)
        assert await tight.read(R.MEAS_PERIOD) == 0x0BADF00D, i
        assert await tight.read_words(R.ID, 2) == [R.ID_VALUE, R.VERSION_ALL], i
        await tight.write(R.PLAYBACK_LEN, 77 + i)
        assert await tight.read(R.PLAYBACK_LEN) == 77 + i, i
    assert await link_status(spi) == (0, 0, 0)
    assert await link_status2(spi) == 0


async def cs_high_over_fabric_edges(dut, n_edges: int, after_ns: int) -> None:
    """Chip select high across exactly n_edges fabric clock edges, from after_ns behind one."""
    await RisingEdge(dut.clk)
    await Timer(after_ns, unit="ns")
    dut.spi_cs_n.value = 1
    await Timer(n_edges * CLK_NS + 5, unit="ns")
    dut.spi_cs_n.value = 0


def unseen(n_edges: int) -> bool:
    """Whether chip select high over n_edges fabric clock edges goes by without a frame end."""
    return n_edges < 3


@cocotb.test()
async def write_after_a_cs_gap_of_up_to_six_fabric_clocks(dut):
    # the README asks for five fabric clocks of chip select high between frames. What a
    # shorter gap does, pinned so that a change shows: over fewer than three fabric clock
    # edges no frame end is seen, and the slave, which has had the one word the first frame
    # announced, ignores the second frame; from three edges on the second frame is a frame
    # of its own. Nothing is counted
    spi = await start(dut)
    log: list = []
    cocotb.start_soon(watch_bus(dut, log))
    first, second = 0x600DF00D, 0x12345678
    for quad in (False, True):
        m = SpiMaster(dut, RATED_NS, quad)
        frame1 = m.write_frame(R.MEAS_PERIOD, [first], increment=False)
        frame2 = m.write_frame(R.PLAYBACK_LEN, [second], increment=False)
        for n_edges in range(7):
            for after_ns in (1, 4):
                where = (quad, n_edges, after_ns)
                log.clear()
                await m.transfer(*frame1, quad=quad, end=False)
                await cs_high_over_fabric_edges(dut, n_edges, after_ns)
                await Timer(m.half_ns, unit="ns")
                await m.transfer(*frame2, quad=quad)
                await ClockCycles(dut.clk, 20)
                expected = [("w", R.MEAS_PERIOD, first)]
                if not unseen(n_edges):
                    expected.append(("w", R.PLAYBACK_LEN, second))
                assert log == expected, where
    assert await link_status(spi) == (0, 0, 0)
    assert await link_status2(spi) == 0  # the ignored writes are lost without a count


@cocotb.test()
async def read_after_a_cs_gap_of_up_to_six_fabric_clocks(dut):
    # the same for a read: the slave lets go of the lanes after the first frame's closing
    # byte. After a gap over fewer than three fabric clock edges it ignores the second frame
    # and stays off the lanes, so the master's check of that read fails; from three edges on
    # the second frame reads its own register
    spi = await start(dut)
    await spi.write(R.MEAS_PERIOD, 0x0BADF00D)
    for quad in (False, True):
        m = SpiMaster(dut, RATED_NS, quad)
        head2 = m.head(False, R.ID, 1, increment=False)
        for n_edges in range(7):
            for after_ns in (1, 4):
                where = (quad, n_edges, after_ns)
                head1 = m.head(False, R.MEAS_PERIOD, 1, increment=False)
                got = await m.transfer(head1, n_in=7, quad=quad, dummy=8, end=False)
                assert frame.check_read(head1, got) == [0x0BADF00D], where
                await cs_high_over_fabric_edges(dut, n_edges, after_ns)
                await Timer(m.half_ns, unit="ns")
                assert int(dut.spi_io_oe.value) == 0, where
                if unseen(n_edges):
                    got = await m.transfer(head2, n_in=7, quad=quad, dummy=8, driven=False)
                    check_fails(head2, got, "closing byte")
                else:
                    got = await m.transfer(head2, n_in=7, quad=quad, dummy=8)
                    assert frame.check_read(head2, got) == [R.ID_VALUE], where
    assert await link_status(spi) == (0, 0, 0)
    assert await link_status2(spi) == 0


@cocotb.test()
async def clocks_after_a_read_change_nothing(dut):
    # a master may run its clock on after a read's closing byte (an STM32's OCTOSPI does
    # when its FIFO stalls): 1 to 40 more clocks, on one lane and on four, find the lanes
    # released, fetch nothing, write nothing and count nothing, and the next frame reads its
    # own
    spi = await start(dut)
    await spi.write(R.MEAS_PERIOD, 0x0BADF00D)
    log: list = []
    cocotb.start_soon(watch_bus(dut, log))
    for quad in (False, True):
        for trailing in range(1, 41):
            tight = SpiMaster(dut, RATED_NS, quad, cs_high_ns=5 * CLK_NS)
            log.clear()
            head = tight.head(False, R.ID, 2)
            got = await tight.transfer(head, n_in=11, quad=quad, dummy=8, end=False)
            for i in range(trailing):
                await tight.clock(0xF * (i & 1))
            await tight.end()
            assert frame.check_read(head, got) == [R.ID_VALUE, R.VERSION_ALL], (quad, trailing)
            assert log == [("r", R.ID), ("r", R.VERSION)], (quad, trailing)
            assert await tight.read(R.MEAS_PERIOD) == 0x0BADF00D, (quad, trailing)
    assert await link_status(spi) == (0, 0, 0)
    assert await link_status2(spi) == 0


@cocotb.test()
async def reads_fetch_exactly_their_words(dut):
    # a read burst that ends on DUMP_PENDING fetches its two words and none past them (the
    # next two are an unmapped word and MEAS_TRIG): nothing is acknowledged and nothing is
    # triggered
    spi = await start(dut)
    codes = synthetic_codes(7, FS, F_IF, 1000.0, 0, round(FS * 2e-3), 45.0)
    await board_sequence_setup(spi, 7, 1000.0, 0.0, codes)
    await ClockCycles(dut.clk, len(codes) + 50)
    log: list = []
    watcher = cocotb.start_soon(watch_bus(dut, log))
    for quad in (False, True):
        log.clear()
        assert await spi.read_words(R.SAMPLE_CNT_HI, 2, quad=quad) == [0, 1]  # then DUMP_PENDING
        assert log == [("r", R.SAMPLE_CNT_HI), ("r", R.DUMP_PENDING)], (quad, log)
        assert await spi.read(R.DUMP_PENDING) == 1
    watcher.cancel()
    # samples flow again: a pending trigger would strobe on the first
    dut.pin_valid.value = 1
    await spi.write(R.CTRL, R.CTRL_ENABLE)
    count = await spi.read(R.SAMPLE_CNT_LO)
    assert await spi.read(R.SAMPLE_CNT_LO) > count
    assert await spi.read(R.MEAS_SEQ) == 0


@cocotb.test()
async def soft_reset_clears_link_status(dut):
    spi = await start(dut)
    await rejected_frame(spi)
    await underrun_frame(dut)
    await spi.abort_mid_word(R.MEAS_PERIOD, 0)  # a write cut short
    spi.fabric.cancel()
    await spi.write_words(R.PB_DATA0, range(6), increment=False)  # more than the queue holds
    spi.fabric = fabric_clock(dut)
    await ClockCycles(dut.clk, 20)
    assert await link_status(spi) == (1, 1, 1)
    assert await link_status2(spi) == 2  # the write cut short and the one that overran
    await spi.write(R.CTRL, R.CTRL_RESET)  # the frame that carries the reset ends normally
    assert await link_status(spi) == (0, 0, 0)
    assert await link_status2(spi) == 0  # and is not counted itself
    await spi.write(R.MEAS_PERIOD, 5)
    assert await spi.read(R.MEAS_PERIOD) == 5


@cocotb.test()
async def link_counters_wrap_and_go_on(dut):
    # the four counters count modulo their widths, so that firmware can compare two reads
    # for as long as the core runs: each set two events short of its wrap, then three
    # events of its kind, reads 1. A soft reset still zeroes all four
    spi = await start(dut)
    for counter, value in ((dut.spi.bad_frames, 0xFFFE), (dut.spi.overruns, 0xFE),
                           (dut.spi.underruns, 0xFE), (dut.spi.wr_failed, 0xFFFE)):
        await RisingEdge(dut.clk)
        counter.value = value
    await ClockCycles(dut.clk, 2)
    assert await link_status(spi) == (0xFFFE, 0xFE, 0xFE)
    assert await link_status2(spi) == 0xFFFE
    for _ in range(3):
        await rejected_frame(spi)
        await underrun_frame(dut)
        await spi.abort_mid_word(R.MEAS_PERIOD, 0)  # a write cut short
        dut.spi.req_full.value = Force(1)  # a header that finds the queue full: an overrun
        await spi.transfer(spi.head(False, R.ID, 1), end=False)
        dut.spi.req_full.value = Release()
        await spi.end()
    assert await link_status(spi) == (1, 1, 1)
    assert await link_status2(spi) == 1
    await spi.write(R.CTRL, R.CTRL_RESET)
    assert await link_status(spi) == (0, 0, 0)
    assert await link_status2(spi) == 0


@cocotb.test()
async def hard_reset_of_one_fabric_clock_clears_link_status(dut):
    # a reset that is high over a single fabric clock edge clears the counts as a long one
    # does: the SCK side's event counts are cleared at once, and the value of them still on
    # its way into the fabric domain must not be added to the cleared sums a second time
    spi = await start(dut)
    for edges in (1, 2):
        await rejected_frame(spi)
        await overrun_frame(spi, 0x4000, range(12))
        await underrun_frame(dut)
        await spi.abort_mid_word(R.MEAS_PERIOD, 0)
        assert await link_status(spi) == (1, 1, 1), edges
        assert await link_status2(spi) == 2, edges
        await RisingEdge(dut.clk)
        await Timer(2, unit="ns")
        dut.rst.value = 1
        for _ in range(edges):
            await RisingEdge(dut.clk)
        await Timer(2, unit="ns")
        dut.rst.value = 0
        await ClockCycles(dut.clk, 10)
        assert await link_status(spi) == (0, 0, 0), edges
        assert await link_status2(spi) == 0, edges


@cocotb.test()
async def aborted_header_and_read_leave_no_trace(dut):
    spi = await start(dut)
    await spi.write_words(R.MEAS_PERIOD, [11, 22, 34, 44])
    await spi.abort_in_header(R.MEAS_PERIOD)
    assert await spi.read_words(R.MEAS_PERIOD, 4) == [11, 1, 0, 44]
    assert await spi.read_words_aborted(R.MEAS_PERIOD, 2, 3) == [11, 1]
    assert await spi.read_words(R.MEAS_PERIOD, 4) == [11, 1, 0, 44]
    assert await spi.read(R.ID) == R.ID_VALUE


@cocotb.test()
async def cs_glitch_restarts_the_framing(dut):
    # CS high for six fabric clocks inside a burst ends it: the word before the pulse is
    # written, the bytes after it are taken for a new header (here one without the signature:
    # nothing lands, and it is counted once)
    spi = await start(dut)
    await spi.write_words_cs_glitch(R.MEAS_PERIOD, [0xA5A5A5A5, 0x00123456, 0x789ABCDE], 6)
    assert await spi.read(R.MEAS_PERIOD) == 0xA5A5A5A5
    assert await spi.read(R.PLAYBACK_LEN) == 0
    assert await spi.read(R.ID) == R.ID_VALUE
    assert await link_status(spi) == (1, 0, 0)  # that header's command byte, 0x00, has no signature
    assert await link_status2(spi) == 1  # the burst the pulse ended had two words to come


@cocotb.test()
async def sample_count_words_are_live(dut):
    # neither count word reacts to a read (a read the master cuts short or discards has
    # fetched all the same); a coherent 48-bit value comes from the measurement latch,
    # taken on a write
    spi = await start(dut)
    codes = np.zeros(60_000, dtype=np.uint8)
    await spi.write(R.PB_ADDR0, 0)
    await spi.write_words(R.PB_DATA0, pack_words(codes), increment=False)
    await spi.write(R.CTRL, R.CTRL_ENABLE | R.CTRL_SOURCE_PLAYBACK)
    await start_playback(spi, len(codes))
    await ClockCycles(dut.clk, 10)
    dut.core.sample_cnt.value = 2**32 - 600  # crosses the word boundary during the reads
    lo = await spi.read(R.SAMPLE_CNT_LO)
    assert lo > 2**32 - 600
    assert await spi.read(R.SAMPLE_CNT_HI) == 1  # live: the count has crossed by now
    await spi.read(R.STATUS)
    assert await spi.read(R.SAMPLE_CNT_HI) == 1
    await spi.write(R.MEAS_TRIG, 1)
    lo, hi = await spi.read_words(R.ch(0, R.MEAS_SAMPLE_LO), 2)
    assert hi == 1 and 0 < lo < 20_000  # the latched pair is coherent


async def board_sequence_setup(spi, prn: int, doppler: float, code_offset_s: float, codes):
    """The board test's register sequence on one channel, up to the write that starts
    playback, in the order the README gives for a playback run: the input's format and the
    code length, code and samples, steps and phases, the channel's enable, the global enable
    with the source, the length, the start."""
    chip_q, frac = start_phase(code_offset_s, 1.023e6 * (1 + doppler / 1575.42e6))
    carr_step, code_step = channel_steps(doppler)

    assert await spi.read(R.ID) == R.ID_VALUE
    assert await spi.read(R.VERSION) == R.VERSION_ALL
    await spi.write(R.INPUT_FMT, 0)
    await spi.write(R.ch(0, R.CH_CODE_LEN), CA_LEN)
    words = [int(w) for w in code_bits(gps_ca(prn))]
    await spi.write(R.ch(0, R.CODE_WR_ADDR), 0)
    await spi.write_words(R.ch(0, R.CODE_WR_DATA), words[:16], increment=False)
    assert await spi.read(R.ch(0, R.CODE_WR_ADDR)) == 16
    await spi.write_words(R.ch(0, R.CODE_WR_DATA), words[16:], increment=False)
    data = data_words_of(spi.dut, prn)
    if data is not None:  # the build has the data code: its memory is written too
        await spi.write(R.ch(0, R.CODE_WR_ADDR), R.CODE_WR_DATA_CODE)
        await spi.write_words(R.ch(0, R.CODE_WR_DATA), [int(w) for w in data], increment=False)
    packed = pack_words(codes)
    await spi.write(R.PB_ADDR0, 0)
    await spi.write_words(R.PB_DATA0, packed, increment=False)
    assert await spi.read(R.PB_ADDR0) == len(packed)
    await program_channel(spi, 0, None, (carr_step, code_step), phase=(0, frac, chip_q))
    await spi.write(R.CTRL, R.CTRL_ENABLE | R.CTRL_SOURCE_PLAYBACK)
    await start_playback(spi, len(codes))
    return carr_step, code_step, frac, chip_q


def model_dumps(dut, prn: int, carr_step: int, code_step: int, frac: int, chip_q: int, codes):
    """The model's dumps for the board sequence's channel over the played samples."""
    m = Channel(code_bits(gps_ca(prn)), code_len=CA_LEN, data_bits=data_words_of(dut, prn))
    m.set_steps(carr_step, code_step)
    m.set_phase(0, frac, chip_q)
    m.enabled = True
    return m.run(codes)


async def board_sequence(spi, prn: int, doppler: float, code_offset_s: float, codes) -> None:
    """The board test's register sequence on one channel, every dump equal to the model's."""
    carr_step, code_step, frac, chip_q = await board_sequence_setup(spi, prn, doppler, code_offset_s, codes)
    dumps = await collect_dumps(spi, 1)

    expected = model_dumps(spi.dut, prn, carr_step, code_step, frac, chip_q, codes)
    assert len(expected) >= 2
    assert_dumps_equal(dumps[0], expected, ignore_sample=True)
    assert await spi.read(R.ch(0, R.DUMP_MISSED)) == 0
    assert await spi.read(R.SAMPLE_CNT_LO) == len(codes)
    assert np.all(np.array([d.ip for d in expected]) != 0)
    assert await link_status(spi) == (0, 0, 0)
    assert await link_status2(spi) == 0


@cocotb.test()
async def board_sequence_over_spi(dut):
    spi = await start(dut)
    prn, doppler = 7, 1000.0
    codes = synthetic_codes(prn, FS, F_IF, doppler, 0, round(FS * 3e-3), 45.0)
    await board_sequence(spi, prn, doppler, 0.0, codes)


@cocotb.test()
async def board_sequence_over_spi_quad(dut):
    spi = await start(dut, quad=True)
    prn, doppler = 7, 1000.0
    codes = synthetic_codes(prn, FS, F_IF, doppler, 0, round(FS * 3e-3), 45.0)
    await board_sequence(spi, prn, doppler, 0.0, codes)


@cocotb.test()
async def board_sequence_over_spi_recording(dut):
    # the first 3 ms of the recording, on the strongest PRN acquisition finds in them
    spi = await start(dut)
    x = read_samples(captures_dir() / RECORDING, FS, iq=False, duration=3e-3).real
    results = [acquire_l1ca(x, FS, F_IF, prn) for prn in range(1, 33)]
    best = max(results, key=lambda a: a.cn0 if a.detected else -1.0)
    assert best.detected
    await board_sequence(spi, best.prn, best.doppler, best.code_offset, to_sign_mag(x))


class DamagedLink(SpiMaster):
    """A master on a link that damages the frames `plan` names, each by (write or read, its
    address, how many frames of that kind and address went before), and that repeats a read
    that fails its check, as the README has a master do. The damage is "header": a wrong
    address bit, which the slave rejects; "crc": the last bit of a write's CRC-16 wrong;
    "word": a wrong bit in a write's first word; "received": a wrong bit among those the
    master samples; "stuck": the lanes the slave answers on held low."""

    def __init__(self, dut, plan: dict, quad: bool) -> None:
        super().__init__(dut, RATED_NS, quad)
        self.plan, self.sent, self.repeated = dict(plan), Counter(), 0

    async def transfer(self, head: bytes, out: bytes = b"", n_in: int = 0, **how) -> bytes:
        kind = (bool(head[0] & 0x80), int.from_bytes(head[1:3], "big"))
        damage = self.plan.pop((*kind, self.sent[kind]), None)
        self.sent[kind] += 1
        if damage == "header":
            how.update(flip=12, driven=False)
        elif damage == "crc":
            how.update(flip=8 * (len(head) + len(out)) - 1)
        elif damage == "word":
            how.update(flip=8 * len(head) + 5)
        got = await super().transfer(head, out, n_in, **how)
        if damage == "received":
            got = got[:2] + bytes([got[2] ^ 0x10]) + got[3:]
        elif damage == "stuck":
            got = bytes(len(got))
        return got

    async def read_words(self, addr: int, n: int, increment: bool = True,
                         quad: bool | None = None) -> list[int]:
        for _ in range(3):
            try:
                return await super().read_words(addr, n, increment, quad)
            except frame.FrameError:
                self.repeated += 1
        raise AssertionError(f"three reads of {addr:#x} in a row failed their check")


async def write_round(link: SpiMaster, writes) -> int:
    """`writes()` until none of the link's counts has moved over it, as the README has a
    master repeat a round of writes; returns how often it was repeated."""
    for repeats in range(4):
        before = await link.read(R.LINK_STATUS), await link.read(R.LINK_STATUS2)
        await writes()
        if (await link.read(R.LINK_STATUS), await link.read(R.LINK_STATUS2)) == before:
            return repeats
    raise AssertionError("the link's counts moved over four rounds of writes in a row")


async def board_sequence_on_a_damaged_link(dut, quad: bool) -> None:
    """The board test's sequence on a link that damages ten of its frames, by a master that
    follows the README's rules: a read that fails its check is read again, a round of writes
    is repeated when a count moved over it (the index of a memory first), the step words
    go as one frame, playback is started by a frame of its own, and a dump is acknowledged
    by its count until it is no longer pending. No dump is lost or changed, and the counts
    show the damage and nothing else."""
    await start(dut)
    prn, doppler = 7, 1000.0
    codes = synthetic_codes(prn, FS, F_IF, doppler, 0, round(FS * 3e-3), 45.0)
    chip_q, frac = start_phase(0.0, 1.023e6 * (1 + doppler / 1575.42e6))
    carr_step, code_step = channel_steps(doppler)
    code, data, packed = [int(w) for w in code_bits(gps_ca(prn))], data_words_of(dut, prn), pack_words(codes)
    indexes = 1 if data is None else 2  # CODE_WR_ADDR writes in one round

    def ch(offset: int) -> int:
        return R.ch(0, offset)

    plan = {
        # the channel's first round: a wrong bit in the code, and a step pair that fails
        (True, ch(R.CODE_WR_DATA), 0): "word",
        (True, ch(R.CARR_STEP), 0): "crc",
        # its second: the index is not written, so the code lands behind the first round's
        (True, ch(R.CODE_WR_ADDR), indexes): "header",
        # the playback memory: a frame loses its last word, and the rest land a word early
        (True, R.PB_DATA0, 2): "crc",
        (True, R.PLAYBACK_CTRL, 0): "crc",
        # the service: a poll and two dump reads fail, two acknowledgments do not arrive
        (False, R.DUMP_PENDING, 1): "header",
        (False, ch(R.DUMP_BURST), 0): "received",
        (False, ch(R.DUMP_BURST), 2): "stuck",
        (True, R.dump_ack(0), 0): "crc",
        (True, R.dump_ack(0), 2): "header",
    }
    link = DamagedLink(dut, plan, quad)

    async def channel() -> None:
        await link.write(ch(R.CH_CODE_LEN), CA_LEN)
        await link.write(ch(R.CODE_WR_ADDR), 0)
        await link.write_words(ch(R.CODE_WR_DATA), code, increment=False)
        if data is not None:
            await link.write(ch(R.CODE_WR_ADDR), R.CODE_WR_DATA_CODE)
            await link.write_words(ch(R.CODE_WR_DATA), [int(w) for w in data], increment=False)
        await link.write(ch(R.CODE_STEP_HI), code_step >> 32)
        await link.write_words(ch(R.CARR_STEP), [carr_step, code_step & 0xFFFF_FFFF])
        for offset, word in ((R.CARR_PHASE, 0), (R.CODE_PHASE_FRAC, frac), (R.CODE_CHIP, chip_q),
                             (R.SPACING_Q, 1)):
            await link.write(ch(offset), word)

    async def playback_memory() -> None:
        await link.write(R.PB_ADDR0, 0)
        await link.write_words(R.PB_DATA0, packed, increment=False)

    def one(addr: int, word: int):
        return lambda: link.write(addr, word)

    assert await link.read(R.ID) == R.ID_VALUE
    assert await link.read(R.VERSION) == R.VERSION_ALL
    assert await write_round(link, channel) == 2
    assert await write_round(link, one(ch(R.CH_CTRL), R.ch_ctrl())) == 0
    assert await write_round(link, playback_memory) == 1
    assert await write_round(link, one(R.CTRL, R.CTRL_ENABLE | R.CTRL_SOURCE_PLAYBACK)) == 0
    assert await write_round(link, one(R.PLAYBACK_LEN, len(codes))) == 0
    assert await write_round(link, one(R.PLAYBACK_CTRL, 1)) == 1
    dumps = await collect_dumps(link, 1)

    assert not link.plan, link.plan  # every damage was done
    expected = model_dumps(dut, prn, carr_step, code_step, frac, chip_q, codes)
    assert len(expected) >= 3
    assert_dumps_equal(dumps[0], expected, ignore_sample=True)
    assert link.repeated == 3
    assert await link.read(ch(R.DUMP_MISSED)) == 0
    assert await link.read(R.SAMPLE_CNT_LO) == len(codes)
    assert await link_status(link) == (3, 0, 0)  # the three frames with a wrong header
    assert await link_status2(link) == 5  # the five writes whose last word did not land


@cocotb.test()
async def board_sequence_on_a_damaged_link_loses_no_dump(dut):
    await board_sequence_on_a_damaged_link(dut, quad=False)


@cocotb.test()
async def board_sequence_on_a_damaged_link_loses_no_dump_quad(dut):
    await board_sequence_on_a_damaged_link(dut, quad=True)


@cocotb.test()
async def pilot_dump_read_on_four_lanes_and_on_one(dut):
    # 10,230-chip codes and the data code: both codes go in over SPI at their
    # addresses, and a dump comes back as one burst of ten words, on four lanes and on one
    spi = await start(dut, quad=True)
    assert await spi.read_words(R.CODE_LEN_MAX, 3) == [10230, 8, 1]
    fs, doppler = 24e6, 1500.0
    codes = synthetic_pilot_codes(L5, 18, fs, doppler, 0, 40_000, 45.0)
    steps = nco_step(doppler, fs), code_step(L5.chip_rate * (1 + doppler / L5.carrier), fs)
    pilot, data = code_bits(L5.code(18)), code_bits(L5.data_code(18))
    for addr, words in ((0, pilot), (R.CODE_WR_DATA_CODE, data)):
        await spi.write(R.ch(0, R.CODE_WR_ADDR), addr)
        await spi.write_words(R.ch(0, R.CODE_WR_DATA), [int(w) for w in words], increment=False)
        assert await spi.read(R.ch(0, R.CODE_WR_ADDR)) == addr + 320
    await spi.write(R.PB_ADDR0, 0)
    await spi.write_words(R.PB_DATA0, pack_words(codes), increment=False)
    await spi.write(R.INPUT_FMT, 1)  # before the enable, as the README has it
    await program_channel(spi, 0, None, steps)
    await spi.write(R.CTRL, R.CTRL_ENABLE | R.CTRL_SOURCE_PLAYBACK)
    await start_playback(spi, len(codes))
    await ClockCycles(dut.clk, len(codes) + 50)

    m = Channel(pilot, code_len=10230, data_bits=data)
    m.sample_iq = True
    m.set_steps(*steps)
    m.enabled = True
    (last,) = m.run(codes)
    sums = (last.ie, last.qe, last.ip, last.qp, last.il, last.ql, last.ipd, last.qpd)
    assert (last.ipd, last.qpd) != (0, 0)
    burst = [1, *(s & 0xFFFF_FFFF for s in sums), R.dump_tail_word(0, 1)]
    for quad in (True, False):
        words = await spi.read_words(R.ch(0, R.DUMP_BURST), R.dump_burst_words(8), quad=quad)
        assert words == burst, quad
    # the ten-word burst back to back at the shortest gap between frames
    tight = SpiMaster(dut, RATED_NS, quad=True, cs_high_ns=5 * CLK_NS)
    for _ in range(20):
        assert await tight.read_words(R.ch(0, R.DUMP_BURST), R.dump_burst_words(8)) == burst
    assert await read_dump(spi, 0, n_sums=8) == replace(last, sample=-1)
    assert await spi.read(R.DUMP_PENDING) == 0
    assert await spi.read(R.ch(0, R.DUMP_MISSED)) == 0
    assert await link_status(spi) == (0, 0, 0)
    assert await link_status2(spi) == 0
