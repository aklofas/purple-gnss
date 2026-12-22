"""rx_core: register bus, global registers, sample mux and playback RAM around channels.

Synthetic stimulus at 8 MHz (2 MHz IF): 12 ms is then 96 000 samples, which fits the board's
147 456-sample playback RAM. Most cases run on two channels with 10,230-chip code memories
and the data code; `test_core.py` lists the other builds (1 to 18 channels, some with
short code memories and no data code), and a case that runs in builds of both sizes reads
what the build is from the design.
"""

import copy
from dataclasses import replace
from fractions import Fraction

import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, FallingEdge, ReadOnly, RisingEdge, Timer
from pyrx.acquisition import acquire_l1ca, acquire_signal
from pyrx.codes import CA_CHIP_RATE, gps_ca
from pyrx.samples import read_samples
from pyrx.signals import L1_FREQ
from pyrx.signalspec import E1, E5A, L5
from pyrx.synth import synth_l1ca

from fpgamodel import regmap as R
from fpgamodel.channel import Channel, code_step, nco_step, synthetic_pilot_codes
from fpgamodel.compare import start_phase
from fpgamodel.quantize import code_bits, pack_words, to_iq_sign, to_sign_mag
from tb.support import (
    CA_LEN,
    CLK_NS,
    PILOT_RECORDING,
    RECORDING,
    BusDriver,
    assert_dumps_equal,
    captures_dir,
    channel_steps,
    collect_dumps,
    configure_channel,
    data_words_of,
    enable_channel,
    load_code,
    load_playback,
    n_sums_of,
    program_channel,
    read_dump,
    read_dumps_now,
    read_event,
    read_measurement,
    read_measurements,
    signed32,
    start_playback,
    write_code_words,
)

FS, F_IF = 8e6, 2e6
REC_FS, REC_IF = 24e6, 6e6  # the recordings' rate and the L1 one's IF
N_CHANNELS = 2
PB_DEPTH = 147_456
PRN = 7


def steps(doppler):
    return nco_step(F_IF + doppler, FS), code_step(CA_CHIP_RATE * (1 + doppler / L1_FREQ), FS)


def signal(prn, doppler, code_offset, n_ms, cn0=45.0, seed=0):
    return synth_l1ca(prn, FS, F_IF, doppler, code_offset, round(FS * n_ms * 1e-3), cn0, iq=False,
                      seed=seed).real


def phase_of(code_offset, doppler):
    return start_phase(code_offset / FS, CA_CHIP_RATE * (1 + doppler / L1_FREQ))


def model(dut, prn, doppler, code_offset=0, spacing_q=1) -> Channel:
    chip_q, frac = phase_of(code_offset, doppler)
    ch = Channel(code_bits(gps_ca(prn)), code_len=CA_LEN, data_bits=data_words_of(dut, prn))
    ch.spacing_q = spacing_q
    ch.set_steps(*steps(doppler))
    ch.set_phase(0, frac, chip_q)
    ch.enabled = True
    return ch


async def start(dut) -> BusDriver:
    cocotb.start_soon(Clock(dut.clk, CLK_NS, unit="ns").start())
    dut.pin_valid.value = 0
    dut.pin_sample0.value = 0
    dut.pin_sample1.value = 0
    dut.pll_lock.value = 1
    dut.evt_in.value = 0
    dut.link_bad_frames.value = 0
    dut.link_overruns.value = 0
    dut.link_underruns.value = 0
    dut.link_wr_failed.value = 0
    bus = BusDriver(dut)
    dut.rst.value = 1
    await ClockCycles(dut.clk, 4)
    dut.rst.value = 0
    await ClockCycles(dut.clk, 2)
    return bus


async def set_up_channel(bus, k, prn, doppler, code_offset=0, spacing_q=1):
    chip_q, frac = phase_of(code_offset, doppler)
    words = code_bits(gps_ca(prn))
    await program_channel(
        bus, k, words, steps(doppler), data_words=data_words_of(bus.dut, prn), phase=(0, frac, chip_q),
        spacing_q=spacing_q, code_len=CA_LEN,
    )  # fmt: skip


async def run_playback(bus, codes):
    await load_playback(bus, codes)
    await bus.write(R.CTRL, R.CTRL_ENABLE | R.CTRL_SOURCE_PLAYBACK)
    await start_playback(bus, len(codes))
    return await collect_dumps(bus, N_CHANNELS)


@cocotb.test()
async def id_version_and_constants(dut):
    bus = await start(dut)
    assert await bus.read(R.ID) == R.ID_VALUE
    assert await bus.read(R.VERSION) == R.VERSION_ALL == 0x001F0500
    assert await bus.read(R.N_CHANNELS) == N_CHANNELS
    assert await bus.read(R.PB_DEPTH) == PB_DEPTH
    assert await bus.read(R.STATUS) == R.STATUS_PLL_LOCK
    dut.pll_lock.value = 0
    await RisingEdge(dut.clk)
    assert await bus.read(R.STATUS) == 0


@cocotb.test()
async def unmapped_reads_zero_writes_ignored(dut):
    bus = await start(dut)
    held = {R.MEAS_PERIOD: 0x1357_9BDF, R.ch(0, R.CH_INTEG): 7, R.ch(1, R.CH_INTEG): 9}
    for addr, value in held.items():
        await bus.write(addr, value)
    unmapped = (0x0FFF, 0x07, 0x17, 0x3F, 0x60, 0x102, 0x112, 0x205, R.ch(N_CHANNELS, 0),
                R.ch(N_CHANNELS, R.CH_INTEG), R.ch(0, 0xFF), R.ch(0, 0x37), 0x2000, 0x3000, 0xFFFF)
    for addr in unmapped:
        await bus.write(addr, 0xDEADBEEF)
        assert await bus.read(addr) == 0, hex(addr)
    assert await bus.read(R.ID) == R.ID_VALUE  # nothing hung
    for addr, value in held.items():  # and no write went to a register that exists
        assert await bus.read(addr) == value, hex(addr)


@cocotb.test()
async def soft_reset_mid_run_keeps_only_the_rams(dut):
    bus = await start(dut)
    codes = to_sign_mag(signal(PRN, 1000.0, 0, 6))
    await set_up_channel(bus, 0, PRN, 1000.0)
    await load_playback(bus, codes)
    await bus.write(R.MEAS_PERIOD, 5000)
    await bus.write(R.CTRL, R.CTRL_ENABLE | R.CTRL_SOURCE_PLAYBACK)
    await start_playback(bus, len(codes))
    await ClockCycles(dut.clk, 9000)  # a dump is pending, a strobe has landed, playback runs
    assert await bus.read(R.DUMP_PENDING) == 0b01
    assert await bus.read(R.STATUS) == R.STATUS_PLL_LOCK | R.STATUS_PB_RUNNING
    await bus.write(R.CTRL, R.CTRL_RESET)
    await ClockCycles(dut.clk, 4)
    zeroed = (R.CTRL, R.PLAYBACK_LEN, R.MEAS_PERIOD, R.DUMP_PENDING, R.SAMPLE_CNT_LO)
    zeroed += (R.SAMPLE_CNT_HI, R.PB_ADDR0, R.PB_ADDR1, R.MEAS_SEQ)
    zeroed += tuple(R.ch(0, off) for off in (R.CH_CTRL, R.CODE_WR_ADDR))
    zeroed += tuple(R.ch(0, off) for off in (R.DUMP_CNT, R.DUMP_MISSED, R.IE, R.QE, R.IP, R.QP, R.IL))
    zeroed += tuple(R.ch(0, off) for off in (R.QL, R.MEAS_CODE_PHASE_FRAC, R.MEAS_CODE_CHIP))
    zeroed += tuple(R.ch(0, off) for off in (R.MEAS_CARR_PHASE, R.MEAS_DUMP_CNT, R.MEAS_SAMPLE_LO))
    zeroed += (R.ch(0, R.MEAS_SAMPLE_HI),)
    for addr in zeroed:
        assert await bus.read(addr) == 0, hex(addr)
    assert await bus.read(R.ch(0, R.SPACING_Q)) == 1  # its reset value
    assert await bus.read(R.STATUS) == R.STATUS_PLL_LOCK  # neither running nor done
    # the RAMs kept their contents: the length, steps, phase and enable track the samples again
    chip_q, frac = phase_of(0, 1000.0)
    await program_channel(bus, 0, None, steps(1000.0), phase=(0, frac, chip_q), code_len=CA_LEN)
    await bus.write(R.CTRL, R.CTRL_ENABLE | R.CTRL_SOURCE_PLAYBACK)
    await start_playback(bus, len(codes))
    dumps = await collect_dumps(bus, N_CHANNELS)
    assert_dumps_equal(dumps[0], model(dut, PRN, 1000.0).run(codes), ignore_sample=True)
    assert await bus.read(R.SAMPLE_CNT_LO) == len(codes)


@cocotb.test()
async def playback_dumps_match_model(dut):
    bus = await start(dut)
    codes = to_sign_mag(signal(PRN, 1000.0, 0, 12))
    await set_up_channel(bus, 0, PRN, 1000.0)
    dumps = await run_playback(bus, codes)
    expected = model(dut, PRN, 1000.0).run(codes)
    assert len(expected) in (11, 12)
    assert_dumps_equal(dumps[0], expected, ignore_sample=True)
    assert dumps[1] == []
    assert await bus.read(R.ch(0, R.DUMP_MISSED)) == 0


@cocotb.test()
async def playback_length_clamped_and_zero_is_done(dut):
    bus = await start(dut)
    await bus.write(R.CTRL, R.CTRL_ENABLE | R.CTRL_SOURCE_PLAYBACK)
    await start_playback(bus, 0)
    await ClockCycles(dut.clk, 4)
    status = await bus.read(R.STATUS)
    assert status & R.STATUS_PB_DONE and not status & R.STATUS_PB_RUNNING
    assert await bus.read(R.SAMPLE_CNT_LO) == 0
    await start_playback(bus, PB_DEPTH + 1000)
    await ClockCycles(dut.clk, 2)  # the start pulse reaches the playback counter
    status = await bus.read(R.STATUS)
    assert status & R.STATUS_PB_RUNNING and not status & R.STATUS_PB_DONE
    await ClockCycles(dut.clk, PB_DEPTH + 50)
    status = await bus.read(R.STATUS)
    assert status & R.STATUS_PB_DONE and not status & R.STATUS_PB_RUNNING
    assert await bus.read(R.SAMPLE_CNT_LO) == PB_DEPTH


@cocotb.test()
async def playback_end_freezes_channels(dut):
    bus = await start(dut)
    codes = to_sign_mag(signal(PRN, 1000.0, 0, 5))
    await set_up_channel(bus, 0, PRN, 1000.0)
    dumps = await run_playback(bus, codes)
    n = len(model(dut, PRN, 1000.0).run(codes))
    assert len(dumps[0]) == n >= 4
    epoch = await bus.read(R.ch(0, R.DUMP_CNT))
    await ClockCycles(dut.clk, 10_000)
    assert await bus.read(R.ch(0, R.DUMP_CNT)) == epoch == n
    assert await bus.read(R.DUMP_PENDING) == 0
    assert await bus.read(R.SAMPLE_CNT_LO) == len(codes)


@cocotb.test()
async def pin_source_dumps_match_model(dut):
    bus = await start(dut)
    codes = to_sign_mag(signal(PRN, -1500.0, 777, 6))
    await set_up_channel(bus, 0, PRN, -1500.0, 777)
    await bus.write(R.CTRL, R.CTRL_ENABLE)
    for c in codes:
        dut.pin_sample0.value = int(c)
        dut.pin_valid.value = 1
        await RisingEdge(dut.clk)
    dut.pin_valid.value = 0
    await ClockCycles(dut.clk, 8)
    pending = await bus.read(R.DUMP_PENDING)
    assert pending == 0b01  # the last dump still waits; earlier ones were missed on purpose
    assert await bus.read(R.SAMPLE_CNT_LO) == len(codes)
    expected = model(dut, PRN, -1500.0, 777).run(codes)
    assert_dumps_equal([await read_dump(bus, 0)], expected[-1:], ignore_sample=True)
    assert await bus.read(R.DUMP_PENDING) == 0
    assert await bus.read(R.ch(0, R.DUMP_MISSED)) == len(expected) - 1


@cocotb.test()
async def dump_missed_counts_and_values_replace(dut):
    bus = await start(dut)
    codes = to_sign_mag(signal(PRN, 1000.0, 0, 4))
    await set_up_channel(bus, 0, PRN, 1000.0)
    await load_playback(bus, codes)
    await bus.write(R.CTRL, R.CTRL_ENABLE | R.CTRL_SOURCE_PLAYBACK)
    await start_playback(bus, len(codes))
    await ClockCycles(dut.clk, len(codes) + 20)
    expected = model(dut, PRN, 1000.0).run(codes)
    assert len(expected) >= 3
    assert await bus.read(R.ch(0, R.DUMP_MISSED)) == len(expected) - 1
    assert await bus.read(R.DUMP_PENDING) == 0b01
    # the registers hold the latest dump, and its count says how many came before it
    latest = await read_dump(bus, 0)
    assert latest.epoch == len(expected) == await bus.read(R.ch(0, R.DUMP_CNT))
    assert_dumps_equal([latest], expected[-1:], ignore_sample=True)
    assert await bus.read(R.DUMP_PENDING) == 0  # acknowledged with that count


@cocotb.test()
async def sample_count_stops_with_global_enable(dut):
    bus = await start(dut)
    codes = np.zeros(5000, dtype=np.uint8)
    await load_playback(bus, codes)
    await bus.write(R.CTRL, R.CTRL_ENABLE | R.CTRL_SOURCE_PLAYBACK)
    await start_playback(bus, 5000)
    await ClockCycles(dut.clk, 5100)
    assert await bus.read(R.SAMPLE_CNT_LO) == 5000
    assert await bus.read(R.SAMPLE_CNT_HI) == 0
    # the counter stops with the global enable
    await bus.write(R.CTRL, R.CTRL_SOURCE_PLAYBACK)
    await start_playback(bus, 5000)
    await ClockCycles(dut.clk, 5100)
    assert await bus.read(R.SAMPLE_CNT_LO) == 5000


@cocotb.test()
async def two_channels_track_two_prns(dut):
    bus = await start(dut)
    x = signal(7, 1000.0, 0, 8, seed=1) + signal(12, -2500.0, 1500, 8, seed=2)
    codes = to_sign_mag(x)
    await set_up_channel(bus, 0, 7, 1000.0)
    await set_up_channel(bus, 1, 12, -2500.0, 1500)
    dumps = await run_playback(bus, codes)
    assert_dumps_equal(dumps[0], model(dut, 7, 1000.0).run(codes), ignore_sample=True)
    assert_dumps_equal(dumps[1], model(dut, 12, -2500.0, 1500).run(codes), ignore_sample=True)
    assert len(dumps[0]) >= 7 and len(dumps[1]) >= 7


@cocotb.test()
async def last_channel_tracks_like_the_first(dut):
    # run in the 12- and 16-channel builds: channel decode and readback at an index above 1
    bus = await start(dut)
    n = await bus.read(R.N_CHANNELS)
    assert n > 2
    x = signal(7, 1000.0, 0, 3, seed=1) + signal(12, -2500.0, 1500, 3, seed=2)
    codes = to_sign_mag(x)
    await set_up_channel(bus, 0, 7, 1000.0)
    await set_up_channel(bus, n - 1, 12, -2500.0, 1500)
    await load_playback(bus, codes)
    await bus.write(R.CTRL, R.CTRL_ENABLE | R.CTRL_SOURCE_PLAYBACK)
    await start_playback(bus, len(codes))
    dumps = await collect_dumps(bus, n)
    assert_dumps_equal(dumps[0], model(dut, 7, 1000.0).run(codes), ignore_sample=True)
    assert_dumps_equal(dumps[n - 1], model(dut, 12, -2500.0, 1500).run(codes), ignore_sample=True)
    assert len(dumps[0]) >= 2 and len(dumps[n - 1]) >= 2
    assert all(dumps[k] == [] for k in range(1, n - 1))


async def latch_after_strobe(bus, k):
    """Strobe the latch with three live pin samples and return channel k's latched phase
    (carrier phase, code fraction, quarter-chip index): the only way the write-only phase
    registers are read, and the right one, since it shows what the NCOs hold."""
    dut = bus.dut
    await bus.write(R.CTRL, R.CTRL_ENABLE)  # the pins as the source
    await bus.write(R.MEAS_TRIG, 1)
    dut.pin_valid.value = 1
    await ClockCycles(dut.clk, 3)
    dut.pin_valid.value = 0
    await bus.write(R.CTRL, 0)
    m = await read_measurement(bus, k)
    return (m.carr_phase, m.code_frac, m.chip_q)


@cocotb.test()
async def phase_registers_only_while_disabled(dut):
    # the phase words have no readback; the latch shows what landed in the NCOs: a write to
    # any one of them on a disabled channel reloads all three, writes while enabled are dropped
    bus = await start(dut)
    await bus.write(R.ch(0, R.CARR_PHASE), 0x11111111)
    await bus.write(R.ch(0, R.CODE_PHASE_FRAC), 0x22222222)
    await bus.write(R.ch(0, R.CODE_CHIP), 4091)
    assert await bus.read(R.ch(0, R.CARR_PHASE)) == 0  # write-only
    assert await latch_after_strobe(bus, 0) == (0x11111111, 0x22222222, 4091)
    await enable_channel(bus, 0)  # with step words of 0 the NCOs stand still
    await bus.write(R.ch(0, R.CARR_PHASE), 0x33333333)
    await bus.write(R.ch(0, R.CODE_CHIP), 5)
    assert await latch_after_strobe(bus, 0) == (0x11111111, 0x22222222, 4091)
    await enable_channel(bus, 0, False)
    await bus.write(R.ch(0, R.CODE_CHIP), 5)
    assert await latch_after_strobe(bus, 0) == (0x11111111, 0x22222222, 5)


@cocotb.test()
async def code_write_while_enabled_is_ignored(dut):
    # the channel refreshes its cached chips only while disabled, so a code write to an
    # enabled channel is dropped: the word pointer stays and the old code keeps tracking
    bus = await start(dut)
    codes = to_sign_mag(signal(PRN, 1000.0, 0, 4))
    await set_up_channel(bus, 0, PRN, 1000.0)
    # where the 32 words of the data code's memory left it
    assert await bus.read(R.ch(0, R.CODE_WR_ADDR)) == R.CODE_WR_DATA_CODE + 32
    await bus.write(R.ch(0, R.CODE_WR_ADDR), 0)  # a word the code has: the enable keeps it out
    for _ in range(2):
        await bus.write(R.ch(0, R.CODE_WR_DATA), 0xFFFF_FFFF)
    assert await bus.read(R.ch(0, R.CODE_WR_ADDR)) == 0
    dumps = await run_playback(bus, codes)
    assert_dumps_equal(dumps[0], model(dut, PRN, 1000.0).run(codes), ignore_sample=True)


@cocotb.test()
async def meas_period_written_mid_run_counts_from_the_write(dut):
    # the period counter holds at 0 while the period is 0 and restarts on a MEAS_PERIOD write,
    # so the first periodic strobe comes MEAS_PERIOD valid samples after the write
    bus = await start(dut)
    codes = to_sign_mag(signal(PRN, 1000.0, 0, 2.5))  # 20 000 samples
    await set_up_channel(bus, 0, PRN, 1000.0)
    await load_playback(bus, codes)
    await bus.write(R.CTRL, R.CTRL_ENABLE | R.CTRL_SOURCE_PLAYBACK)
    await start_playback(bus, len(codes))
    await ClockCycles(dut.clk, 3000)
    await bus.write(R.MEAS_PERIOD, 5000)
    await ReadOnly()
    at_write = int(dut.sample_cnt.value)
    await ClockCycles(dut.clk, 4900)
    assert (await read_measurement(bus, 0)).sample == 0  # nothing yet
    await ClockCycles(dut.clk, 200)
    first = await read_measurement(bus, 0)
    assert first.sample == at_write + 5000, (first.sample, at_write)
    await ClockCycles(dut.clk, len(codes))
    assert (await read_measurement(bus, 0)).sample == at_write + 15_000


@cocotb.test()
async def playback_write_past_the_end_is_dropped(dut):
    # the RAM holds PB_DEPTH / 16 words; a write at or past that is dropped (the address bits
    # would otherwise alias onto word 0) and PB_ADDR0 stays at the end as the tell
    bus = await start(dut)
    words = PB_DEPTH // 16
    await bus.write(R.PB_ADDR0, 0)
    await bus.write(R.PB_DATA0, 0x1111_1111)
    await bus.write(R.PB_ADDR0, words - 1)
    await bus.write(R.PB_DATA0, 0x2222_2222)
    await bus.write(R.PB_DATA0, 0x3333_3333)
    assert await bus.read(R.PB_ADDR0) == words
    await bus.write(R.PB_ADDR0, 1 << 14)  # the address bits of word 0 at this depth
    await bus.write(R.PB_DATA0, 0x4444_4444)
    assert await bus.read(R.PB_ADDR0) == 1 << 14
    await RisingEdge(dut.clk)
    assert int(dut.pb.mem0[0].value) == 0x1111_1111
    assert int(dut.pb.mem0[words - 1].value) == 0x2222_2222


@cocotb.test()
async def step_pair_commits_on_the_code_step_write(dut):
    # a CARR_STEP written alone changes nothing; the CODE_STEP write lands both at once, so
    # a dump between the two writes never runs a new carrier step with the old code step
    bus = await start(dut)
    codes = to_sign_mag(signal(PRN, 1000.0, 0, 12))
    await set_up_channel(bus, 0, PRN, 1000.0)
    await load_playback(bus, codes)
    await bus.write(R.CTRL, R.CTRL_ENABLE | R.CTRL_SOURCE_PLAYBACK)
    await start_playback(bus, len(codes))
    carr_new, code_new = steps(3000.0)
    dumps = []
    # two polls per sample played; playback ends after len(codes), so fewer dumps would hang here
    budget = 40 * len(codes)
    while len(dumps) < 12:
        assert budget > 0, f"only {len(dumps)} dumps arrived"
        budget -= 20
        if await bus.read(R.DUMP_PENDING) & 1:
            dumps.extend(await read_dumps_now(bus, 0))
            if len(dumps) == 4:
                await bus.write(R.ch(0, R.CARR_STEP), carr_new)  # alone: nothing changes
            if len(dumps) == 7:
                await bus.write(R.ch(0, R.CODE_STEP), code_new)  # both land, from dump 9 on
        else:
            await ClockCycles(dut.clk, 20)
    m = model(dut, PRN, 1000.0)
    expected = m.run(codes, max_dumps=7)
    m.set_steps(carr_new, code_new)
    expected += m.run(codes[m.sample_count :])
    assert_dumps_equal(dumps, expected, ignore_sample=True)
    assert await bus.read(R.ch(0, R.DUMP_MISSED)) == 0


@cocotb.test()
async def code_chip_out_of_range_is_ignored(dut):
    # the quarter-chip index of a 1,023-chip code runs 0..4091; 4092..4095 the channel could
    # never wrap from, and anything above is a firmware error: all ignored
    bus = await start(dut)
    await bus.write(R.ch(0, R.CH_CODE_LEN), CA_LEN)
    await bus.write(R.ch(0, R.CODE_CHIP), 4091)
    for value in (4092, 4095, 4096, 0xFFFF_FFFF):
        await bus.write(R.ch(0, R.CODE_CHIP), value)
        assert (await latch_after_strobe(bus, 0))[2] == 4091, value
    await bus.write(R.ch(0, R.CODE_CHIP), 0)
    assert (await latch_after_strobe(bus, 0))[2] == 0


@cocotb.test()
async def meas_seq_counts_strobes_and_guards_the_latch_read(dut):
    # MEAS_SEQ counts every strobe, triggered or periodic, so a reader that sees it change
    # across the six latch words knows the words straddle two strobes
    bus = await start(dut)
    codes = to_sign_mag(signal(PRN, 1000.0, 0, 2.5))  # 20 000 samples
    await set_up_channel(bus, 0, PRN, 1000.0)
    await load_playback(bus, codes)
    assert await bus.read(R.MEAS_SEQ) == 0
    await bus.write(R.MEAS_PERIOD, 5000)
    await bus.write(R.CTRL, R.CTRL_ENABLE | R.CTRL_SOURCE_PLAYBACK)
    await start_playback(bus, len(codes))
    await ClockCycles(dut.clk, 2000)
    await bus.write(R.MEAS_TRIG, 1)
    await ClockCycles(dut.clk, 10)
    assert await bus.read(R.MEAS_SEQ) == 1
    for _ in range(6000):  # the first periodic strobe lands at sample 5000
        if int(dut.sample_cnt.value) >= 4990:
            break
        await RisingEdge(dut.clk)
    else:
        raise AssertionError(f"sample count stuck at {int(dut.sample_cnt.value)}")
    seq_before = await bus.read(R.MEAS_SEQ)
    await ClockCycles(dut.clk, 20)
    seq_after = await bus.read(R.MEAS_SEQ)
    assert (seq_before, seq_after) == (1, 2)  # a read of the words across here must retry
    await ClockCycles(dut.clk, len(codes))
    assert await bus.read(R.MEAS_SEQ) == 4  # 5000, 10 000, 15 000 and the trigger
    last = await read_measurement(bus, 0)
    assert last.sample == 15_000


@cocotb.test()
async def measurement_trigger_captures_all_channels_on_one_sample(dut):
    bus = await start(dut)
    x = signal(7, 1000.0, 0, 8, seed=1) + signal(12, -2500.0, 1500, 8, seed=2)
    codes = to_sign_mag(x)
    await set_up_channel(bus, 0, 7, 1000.0)
    await set_up_channel(bus, 1, 12, -2500.0, 1500)
    await load_playback(bus, codes)
    await bus.write(R.CTRL, R.CTRL_ENABLE | R.CTRL_SOURCE_PLAYBACK)
    await start_playback(bus, len(codes))
    await ClockCycles(dut.clk, 20_000)
    await bus.write(R.MEAS_TRIG, 1)
    await ReadOnly()
    at_write = int(dut.sample_cnt.value)  # samples consumed once the write has landed
    await ClockCycles(dut.clk, len(codes))
    m0 = await read_measurement(bus, 0)
    m1 = await read_measurement(bus, 1)
    assert m0.sample == m1.sample
    assert m0.sample == at_write, (m0.sample, at_write)  # the next valid sample is strobed
    for k, (prn, doppler, offset) in enumerate(((7, 1000.0, 0), (12, -2500.0, 1500))):
        mdl = model(dut, prn, doppler, offset)
        mdl.run(codes[: m0.sample])
        assert (m0, m1)[k] == mdl.measurement()


@cocotb.test()
async def measurement_trigger_on_a_periodic_strobe_gets_its_own_strobe(dut):
    # a MEAS_TRIG written on the clock of a periodic strobe asks for the next valid sample as
    # any other does: two strobes, one sample apart. One written a clock earlier asks for the
    # sample the periodic strobe latches anyway, and the two are one strobe
    bus = await start(dut)
    period = 200
    dut.pin_valid.value = 1
    await bus.write(R.CTRL, R.CTRL_ENABLE)
    await bus.write(R.MEAS_PERIOD, period)
    await ReadOnly()
    at_write = int(dut.sample_cnt.value)
    seq = 0
    for n, (clocks_early, strobes) in enumerate(((0, 2), (1, 1)), start=1):
        periodic = at_write + n * period  # the sample the n-th periodic strobe latches
        for _ in range(2 * period):
            await RisingEdge(dut.clk)
            await ReadOnly()
            if int(dut.sample_cnt.value) == periodic - clocks_early:
                break
        else:
            raise AssertionError(f"sample count stuck at {int(dut.sample_cnt.value)}")
        await FallingEdge(dut.clk)
        await bus.write(R.MEAS_TRIG, 1)  # taken on the clock that accepts that sample
        await ClockCycles(dut.clk, 5)
        assert await bus.read(R.MEAS_SEQ) == seq + strobes, clocks_early
        seq += strobes
        latched = (await read_measurement(bus, 0)).sample
        assert latched == periodic + strobes - 1, (clocks_early, latched, periodic)


@cocotb.test()
async def measurement_periodic(dut):
    bus = await start(dut)
    codes = to_sign_mag(signal(PRN, 1000.0, 0, 2.5))  # 20 000 samples
    await set_up_channel(bus, 0, PRN, 1000.0)
    await load_playback(bus, codes)
    await bus.write(R.MEAS_PERIOD, 5000)
    await bus.write(R.CTRL, R.CTRL_ENABLE | R.CTRL_SOURCE_PLAYBACK)
    await start_playback(bus, len(codes))
    await ClockCycles(dut.clk, 7000)
    first = await read_measurement(bus, 0)
    assert first.sample == 5000
    await ClockCycles(dut.clk, len(codes))
    last = await read_measurement(bus, 0)
    assert last.sample == 15_000
    mdl = model(dut, PRN, 1000.0)
    mdl.run(codes[:15_000])
    assert last == mdl.measurement()
    assert last.epoch == mdl.epoch >= 1


async def count_code_writes(dut) -> list[int]:
    """A one-element list that counts the code words the core hands to channel 0: a dropped
    word never gets there."""
    ch = dut.g[0].slot.ch
    passed_on = [0]

    async def count():
        while True:
            await RisingEdge(dut.clk)
            passed_on[0] += int(ch.code_we.value)

    cocotb.start_soon(count())
    return passed_on


@cocotb.test()
async def code_write_past_the_code_is_dropped(dut):
    # a write to a word past the memory's last one changes no word of any memory, and the
    # address stops one past that word; a write to the data code in a build without one is
    # dropped where it stands
    bus = await start(dut)
    code_len, n_sums = build_of(dut)
    n_words = (code_len + 31) // 32
    ch = dut.g[0].slot.ch
    passed_on = await count_code_writes(dut)
    await write_code_words(bus, 0, 0, [0xAAAA_0000, 0xAAAA_0001])
    await write_code_words(bus, 0, n_words - 1, [0x1111_0000 + i for i in range(33)])
    assert await bus.read(R.ch(0, R.CODE_WR_ADDR)) == n_words
    await ClockCycles(dut.clk, 3)
    assert int(ch.code_mem[n_words - 1].value) == 0x1111_0000  # the first of the 33
    assert [int(ch.code_mem[i].value) for i in (0, 1)] == [0xAAAA_0000, 0xAAAA_0001]
    if n_sums == 8:
        data_mem = ch.g_data.data_mem
        await write_code_words(bus, 0, R.CODE_WR_DATA_CODE, [0xDDDD_0000, 0xDDDD_0001])
        await write_code_words(bus, 0, R.CODE_WR_DATA_CODE + n_words - 1, [0x2222_0000, 0x2222_0001])
        assert await bus.read(R.ch(0, R.CODE_WR_ADDR)) == R.CODE_WR_DATA_CODE + n_words
        await ClockCycles(dut.clk, 3)
        assert int(data_mem[n_words - 1].value) == 0x2222_0000
        assert [int(data_mem[i].value) for i in (0, 1)] == [0xDDDD_0000, 0xDDDD_0001]
    else:
        await write_code_words(bus, 0, R.CODE_WR_DATA_CODE, [0x3333_0000, 0x3333_0001])
        assert await bus.read(R.ch(0, R.CODE_WR_ADDR)) == R.CODE_WR_DATA_CODE
        await ClockCycles(dut.clk, 3)
    # the code's own words are as they were, the last one included
    assert int(ch.code_mem[n_words - 1].value) == 0x1111_0000
    assert [int(ch.code_mem[i].value) for i in (0, 1)] == [0xAAAA_0000, 0xAAAA_0001]
    # the address is ten bits in every build: nine of word index and the memory select
    await bus.write(R.ch(0, R.CODE_WR_ADDR), 0xFFFF_FFFF)
    assert await bus.read(R.ch(0, R.CODE_WR_ADDR)) == 0x3FF
    await bus.write(R.ch(0, R.CODE_WR_DATA), 0x4444_0000)  # dropped: no wrap to word 0
    assert await bus.read(R.ch(0, R.CODE_WR_ADDR)) == 0x3FF
    # nor does the word index carry into the memory select: a burst begun at the code
    # memory's last address (a word no code has) stays there
    await write_code_words(bus, 0, 0x1FF, [0x5555_0000, 0x5555_0001])
    assert await bus.read(R.ch(0, R.CODE_WR_ADDR)) == 0x1FF
    await ClockCycles(dut.clk, 3)
    assert int(ch.code_mem[0].value) == 0xAAAA_0000
    if n_sums == 8:
        assert [int(data_mem[i].value) for i in (0, 1)] == [0xDDDD_0000, 0xDDDD_0001]
    # only the words that exist reached the channel: two and the last one of each memory
    assert passed_on[0] == (6 if n_sums == 8 else 3)


@cocotb.test()
async def code_write_address_past_the_end_drops_and_stays(dut):
    # an address written past the end of a memory takes no word and does not move, in the
    # code's memory and in the data code's; written back to a word the build has, it takes
    # the next write and counts on
    bus = await start(dut)
    code_len, n_sums = build_of(dut)
    n_words = (code_len + 31) // 32
    ch = dut.g[0].slot.ch
    passed_on = await count_code_writes(dut)
    await write_code_words(bus, 0, 0, [0xAAAA_0000 + i for i in range(3)])
    past = [n_words, n_words + 5, 0x1FF, 0x200 + n_words, 0x200 + n_words + 7, 0x3FF]
    for addr in past:
        await write_code_words(bus, 0, addr, [0x6666_0000, 0x6666_0001])
        assert await bus.read(R.ch(0, R.CODE_WR_ADDR)) == addr, hex(addr)
    await ClockCycles(dut.clk, 3)
    assert passed_on[0] == 3
    await write_code_words(bus, 0, 1, [0x7777_0001])
    assert await bus.read(R.ch(0, R.CODE_WR_ADDR)) == 2
    await ClockCycles(dut.clk, 3)
    assert [int(ch.code_mem[i].value) for i in range(3)] == [0xAAAA_0000, 0x7777_0001, 0xAAAA_0002]
    assert passed_on[0] == 4
    if n_sums == 8:
        await write_code_words(bus, 0, 0x200 + n_words - 1, [0x8888_0000, 0x8888_0001])
        assert await bus.read(R.ch(0, R.CODE_WR_ADDR)) == 0x200 + n_words
        await ClockCycles(dut.clk, 3)
        assert int(ch.g_data.data_mem[n_words - 1].value) == 0x8888_0000 and passed_on[0] == 5


@cocotb.test()
async def code_write_to_the_absent_data_memory_is_dropped_and_stays(dut):
    # a build without the data code: every address with the memory select set takes
    # nothing and stays, and the code that was loaded tracks as before
    bus = await start(dut)
    assert build_of(dut) == (1023, 6)
    codes = to_sign_mag(signal(PRN, 1000.0, 0, 3))
    await set_up_channel(bus, 0, PRN, 1000.0)
    assert await bus.read(R.ch(0, R.CODE_WR_ADDR)) == 32  # one past the code's last word
    await enable_channel(bus, 0, on=False)
    passed_on = await count_code_writes(dut)
    for addr in (R.CODE_WR_DATA_CODE, R.CODE_WR_DATA_CODE + 5, R.CODE_WR_DATA_CODE + 31):
        await write_code_words(bus, 0, addr, [0xFFFF_FFFF] * 40)
        assert await bus.read(R.ch(0, R.CODE_WR_ADDR)) == addr, hex(addr)
    await ClockCycles(dut.clk, 3)
    assert passed_on[0] == 0
    await enable_channel(bus, 0)
    dumps = await run_playback(bus, codes)
    assert_dumps_equal(dumps[0], model(dut, PRN, 1000.0).run(codes), ignore_sample=True)
    assert len(dumps[0]) >= 2


# ---- integration length, dump burst, first-sample latch, wide code step ------------------
PERIOD = 2000  # samples per code period in the cases below: 45 periods fit the playback RAM
FAST_STEP = round(CA_LEN / PERIOD * 2**34)
FAST_CARR = round(0.3 * 2**32)


def random_words(seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 2**32, size=32, dtype=np.uint64)


def random_samples(n: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 4, size=n, dtype=np.uint8)


def fast_model(dut, words, code_step_word=FAST_STEP, integ=1, carr_step=FAST_CARR, carr_phase=0) -> Channel:
    ch = Channel(words, code_len=CA_LEN, data_bits=data_words_of(dut, 0))
    ch.set_steps(carr_step, code_step_word)
    ch.set_phase(carr_phase, 0, 0)
    ch.set_integ(integ)
    ch.enabled = True
    return ch


async def set_up_fast_channel(bus, k, words, code_step_word=FAST_STEP, integ=None,
                              carr_step=FAST_CARR, carr_phase=0, enable=True, input=0):
    await program_channel(
        bus, k, words, (carr_step, code_step_word), data_words=data_words_of(bus.dut, 0),
        phase=(carr_phase, 0, 0), integ=integ, enable=enable, code_len=CA_LEN, input=input,
    )  # fmt: skip


@cocotb.test()
async def dump_burst_is_head_sums_tail(dut):
    bus = await start(dut)
    words, codes = random_words(1), random_samples(3 * PERIOD + 100)
    await set_up_fast_channel(bus, 0, words)
    await load_playback(bus, codes)
    await bus.write(R.CTRL, R.CTRL_ENABLE | R.CTRL_SOURCE_PLAYBACK)
    await start_playback(bus, len(codes))
    await ClockCycles(dut.clk, len(codes) + 20)
    n_sums = n_sums_of(dut)
    burst = await bus.read_words(R.ch(0, R.DUMP_BURST), R.dump_burst_words(n_sums))
    last = fast_model(dut, words).run(codes)[-1]
    assert last.epoch == 3
    assert burst[0] == last.epoch == await bus.read(R.ch(0, R.DUMP_CNT))
    assert burst[-1] == R.dump_tail_word(0, last.epoch)
    assert [signed32(w) for w in burst[1:-1]] == sums_of(last, n_sums)
    assert burst[1:7] == [await bus.read(R.ch(0, off)) for off in (R.IE, R.QE, R.IP, R.QP, R.IL, R.QL)]


@cocotb.test()
async def integ_register_reads_back_and_clamps(dut):
    bus = await start(dut)
    assert await bus.read(R.ch(0, R.CH_INTEG)) == 1  # its reset value
    for written, read in ((7, 7), (0, 1), (20, 20), (21, 20), (99, 20), (0x100, 20), (1, 1)):
        await bus.write(R.ch(0, R.CH_INTEG), written)
        assert await bus.read(R.ch(0, R.CH_INTEG)) == read, written
    assert await bus.read(R.ch(1, R.CH_INTEG)) == 1  # the other channel's is its own


@cocotb.test()
async def meas_dump_cnt_counts_dumps_at_integ_20(dut):
    bus = await start(dut)
    words, codes = random_words(2), random_samples(45 * PERIOD)
    await set_up_fast_channel(bus, 0, words, integ=20)
    dumps = (await run_playback(bus, codes))[0]
    expected = fast_model(dut, words, integ=20).run(codes)
    assert [d.epoch for d in expected] == [1, 2]
    assert_dumps_equal(dumps, expected, ignore_sample=True)
    assert await bus.read(R.ch(0, R.DUMP_CNT)) == 2
    await latch_after_strobe(bus, 0)
    assert await bus.read(R.ch(0, R.MEAS_DUMP_CNT)) == 2  # dumps, not the 45 code periods


@cocotb.test()
async def sums_at_integ_20_are_sign_extended_from_25_bits(dut):
    # all chips +1, every sample +3 and the LO held still: 20 periods of 70 000 samples.
    # With the LO at (cos, sin) = (-2, -1) the in-phase sums are -8 400 000, which needs the
    # sums' 25th bit (24 bits end at -8 388 608); at (1, 2) the quadrature sums are
    # +8 400 000, past the 24 bits' +8 388 607. The data code is all +1 as well, so its two
    # sums are as large. More samples than the playback RAM holds: they come in on the pins
    bus = await start(dut)
    words = np.zeros(32, dtype=np.uint64)
    data = None if data_words_of(dut, 0) is None else words
    step = round(1023 / 70_000 * 2**34)
    codes = np.full(20 * 70_000 + 50, 0b01, dtype=np.uint8)
    for carr_phase, large in ((3 << 29, "ip"), (6 << 29, "qp")):
        await bus.write(R.CTRL, R.CTRL_RESET)
        await ClockCycles(dut.clk, 4)
        await program_channel(
            bus, 0, words, (0, step), data_words=data, phase=(carr_phase, 0, 0), integ=20,
            code_len=CA_LEN,
        )  # fmt: skip
        await bus.write(R.CTRL, R.CTRL_ENABLE)
        dut.pin_sample0.value = 0b01
        dut.pin_valid.value = 1
        await ClockCycles(dut.clk, len(codes))
        dut.pin_valid.value = 0
        await ClockCycles(dut.clk, 8)
        assert await bus.read(R.SAMPLE_CNT_LO) == len(codes)
        m = Channel(words, code_len=CA_LEN, data_bits=data)
        m.set_steps(0, step)
        m.set_phase(carr_phase, 0, 0)
        m.set_integ(20)
        m.enabled = True
        expected = m.run(codes)
        assert len(expected) == 1
        sign = -1 if large == "ip" else 1
        assert sign * getattr(expected[0], large) == 6 * expected[0].sample > 2**23
        if data is not None:
            assert getattr(expected[0], large + "d") == getattr(expected[0], large)
        assert_dumps_equal([await read_dump(bus, 0)], expected, ignore_sample=True)


@cocotb.test()
async def steps_written_inside_a_long_dump_apply_at_the_next_code_period(dut):
    # a dump of four code periods, and both steps written in its second: the third and
    # fourth run at the new steps and the dump comes when four periods are done, as the
    # model's shadow steps say
    bus = await start(dut)
    words, codes = random_words(4), random_samples(12 * PERIOD, seed=4)
    slow_step, new_carr = round(1023 / 2500 * 2**34), round(0.2 * 2**32)
    await set_up_fast_channel(bus, 0, words, integ=4)
    await load_playback(bus, codes)
    await bus.write(R.CTRL, R.CTRL_ENABLE | R.CTRL_SOURCE_PLAYBACK)
    await start_playback(bus, len(codes))
    await until_sample(dut, PERIOD + PERIOD // 2)
    await bus.write(R.ch(0, R.CARR_STEP), new_carr)
    await bus.write(R.ch(0, R.CODE_STEP_HI), slow_step >> 32)
    await bus.write(R.ch(0, R.CODE_STEP), slow_step & 0xFFFF_FFFF)
    assert int(dut.sample_cnt.value) < 2 * PERIOD - 100  # written well inside the period
    dumps = (await collect_dumps(bus, N_CHANNELS))[0]
    m = fast_model(dut, words, integ=4)
    expected = m.run(codes[: PERIOD + PERIOD // 2])
    m.set_steps(new_carr, slow_step)
    expected += m.run(codes[PERIOD + PERIOD // 2 :])
    # two periods of 2000 samples and two of 2500, then four of 2500
    assert [d.sample // 100 for d in expected] == [90, 190]
    assert_dumps_equal(dumps, expected, ignore_sample=True)


async def until_sample(dut, n: int) -> None:
    """Wait for the clock edge that has taken sample n in, for no more than four clocks a
    sample still to come: a count that stands still fails the case."""
    budget = 4 * (n - int(dut.sample_cnt.value)) + 1000
    while (now := int(dut.sample_cnt.value)) < n:
        assert budget > 0, f"waiting for sample {n}, the count stands at {now}"
        budget -= 1
        await RisingEdge(dut.clk)


async def feed_pins(dut, codes) -> None:
    """One sample of `codes` on the pins at every clock."""
    for c in codes:
        dut.pin_sample0.value = int(c)
        dut.pin_valid.value = 1
        await RisingEdge(dut.clk)
    dut.pin_valid.value = 0


@cocotb.test()
async def reads_stay_whole_when_a_dump_a_strobe_or_an_event_lands_in_them(dut):
    # the three reads that a count brackets, each begun at every clock around the moment its
    # registers change: a dump burst that straddles a dump is discarded and read again, the
    # latch words and the event stamp are read again when their count moved, and what comes
    # back is one dump, one strobe or one event, never a mix of two
    bus = await start(dut)
    words = random_words(5)
    offsets = range(-40, 12)
    n_periods = 2 * len(offsets) + 8
    codes = random_samples(n_periods * PERIOD, seed=5)
    m = fast_model(dut, words)
    dumps, latches = {}, {}
    for k in range(n_periods):
        for d in m.run(codes[k * PERIOD : (k + 1) * PERIOD]):
            dumps[d.epoch] = d
        latches[(k + 1) * PERIOD] = m.measurement()

    count_reads = [0]  # reads of a bracketing count: more than two in one read is a retry
    plain_read = bus.read

    async def counted_read(addr: int) -> int:
        count_reads[0] += addr in (R.MEAS_SEQ, R.EVT_SEQ)
        return await plain_read(addr)

    bus.read = counted_read
    await set_up_fast_channel(bus, 0, words)
    await bus.write(R.MEAS_PERIOD, PERIOD)
    await bus.write(R.EVT_CTRL, R.EVT_ENABLE)
    await bus.write(R.CTRL, R.CTRL_ENABLE)
    feeder = cocotb.start_soon(feed_pins(dut, codes))

    torn = whole = 0
    for i, offset in enumerate(offsets):
        await until_sample(dut, (i + 2) * PERIOD + offset)
        dump = await read_dump(bus, 0)
        if dump is None:
            torn += 1
            dump = await read_dump(bus, 0)
        else:
            whole += 1
        assert dump is not None, offset
        assert_dumps_equal([dump], [dumps[dump.epoch]], ignore_sample=True)
    assert torn >= 3 and whole >= 3, (torn, whole)

    first = (len(offsets) + 3) * PERIOD
    retried = 0
    for i, offset in enumerate(offsets):
        await until_sample(dut, first + i * PERIOD + offset)
        before = count_reads[0]
        got = await read_measurement(bus, 0)
        retried += count_reads[0] - before > 2
        assert got == latches[got.sample], (offset, got)
    assert 3 <= retried <= len(offsets) - 3, retried

    events, stamp = await read_event(bus)
    assert events == 0
    old = new = retried = 0
    for lead in range(12):  # the read begins `lead` clocks before the pin changes
        before = count_reads[0]
        reading = cocotb.start_soon(read_event(bus))
        for _ in range(lead):
            await RisingEdge(dut.clk)
        n = await set_evt(dut, 1)
        got = await reading
        retried += count_reads[0] - before > 2
        assert got in ((events, stamp), (events + 1, n + SYNC_CLOCKS)), (lead, got)
        old += got[0] == events
        new += got[0] == events + 1
        await set_evt(dut, 0)
        await ClockCycles(dut.clk, 30)
        events, stamp = events + 1, n + SYNC_CLOCKS
        assert await read_event(bus) == (events, stamp)
    assert old and new and retried, (old, new, retried)
    assert not feeder.done()  # samples flowed to the end


async def start_sample(bus, k) -> int:
    lo = await bus.read(R.ch(k, R.CH_START_SAMPLE_LO))
    return (await bus.read(R.ch(k, R.CH_START_SAMPLE_HI)) << 32) | lo


@cocotb.test()
async def ch_start_sample_is_the_first_accepted_sample(dut):
    # a channel enabled while samples flow: its carrier phase at a measurement strobe is the
    # loaded phase plus one step per sample from CH_START_SAMPLE to MEAS_SAMPLE
    bus = await start(dut)
    words, codes = random_words(3), random_samples(20_000)
    carr_phase = 0x1234_5678
    await set_up_fast_channel(bus, 0, words)
    await set_up_fast_channel(bus, 1, words, carr_phase=carr_phase, enable=False)
    assert await start_sample(bus, 0) == 0 and await start_sample(bus, 1) == 0  # nothing yet
    await load_playback(bus, codes)
    await bus.write(R.CTRL, R.CTRL_ENABLE | R.CTRL_SOURCE_PLAYBACK)
    await start_playback(bus, len(codes))
    await ClockCycles(dut.clk, 3000)
    await bus.write(R.ch(1, R.CH_CTRL), 1)
    await ClockCycles(dut.clk, 3000)
    await bus.write(R.MEAS_TRIG, 1)
    await ClockCycles(dut.clk, 20)
    m = await read_measurement(bus, 1)
    n0 = await start_sample(bus, 1)
    assert 3000 < n0 < 3100 and await start_sample(bus, 0) == 0  # channel 0 took sample 0
    assert m.carr_phase == (carr_phase + FAST_CARR * (m.sample - n0)) % 2**32
    reference = fast_model(dut, words, carr_phase=carr_phase)
    reference.run(codes[n0 : m.sample])
    assert (m.code_frac, m.chip_q) == (reference.code_acc, reference.chip_q)


@cocotb.test()
async def channels_started_apart_on_one_signal_latch_one_carrier_phase(dut):
    # the carrier phase the README builds from a latch: MEAS_CARR_PHASE less the IF's phase
    # at MEAS_SAMPLE, with neither the loaded phase nor CH_START_SAMPLE in it. The signal is
    # the first channel's NCO, at the step word of 6.18 MHz at 38.4 MHz, 103/640 cycle a
    # sample. The second channel is enabled 3,001 samples later from a phase of its own and
    # pulled in as a loop does it, by its step: 0.36 cycle over its first code period, and
    # the signal's step word from there. At a strobe after that the two latch one phase, so
    # the README's phase is one value; the phase less the loaded one, counted from each
    # channel's own start, is two, 0.36 cycle apart
    bus = await start(dut)
    words = random_words(181)
    step = nco_step(6.18e6, 38.4e6)
    if_per_sample = Fraction(103, 640)
    assert step == 0x2933_3333 == round(if_per_sample * 2**32)
    starts, strobe, written = [0, 3001], 5600, 100
    pull = round(0.36 * 2**32 / PERIOD)
    codes = random_samples(6000, seed=182)
    # what the second channel's NCO gains from its enable to the strobe: its loaded phase
    # is the one that brings it onto the signal by then
    m = fast_model(dut, words, carr_step=step + pull)
    m.run(codes[starts[1] : starts[1] + written])
    m.set_steps(step, FAST_STEP)
    assert len(m.run(codes[starts[1] + written : strobe])) == 1  # the pull-in period is over
    loaded = [0x1234_5678]
    loaded += [(loaded[0] + step * strobe - m.carr_acc) % 2**32]
    await set_up_fast_channel(bus, 0, words, carr_step=step, carr_phase=loaded[0])
    await set_up_fast_channel(
        bus, 1, words, carr_step=step + pull, carr_phase=loaded[1], enable=False
    )
    await bus.write(R.CTRL, R.CTRL_ENABLE)  # the pins as the source
    await feed_pins(dut, codes[: starts[1]])
    await ClockCycles(dut.clk, 4)
    assert await bus.read(R.SAMPLE_CNT_LO) == starts[1]
    await enable_channel(bus, 1)  # no sample for its eight clocks and two more
    await feed_pins(dut, codes[starts[1] : starts[1] + written])
    await bus.write(R.ch(1, R.CARR_STEP), step)
    await bus.write(R.ch(1, R.CODE_STEP), FAST_STEP)  # in force from the period's end
    await feed_pins(dut, codes[starts[1] + written : strobe])
    await bus.write(R.MEAS_TRIG, 1)
    await feed_pins(dut, codes[strobe:])
    await ClockCycles(dut.clk, 8)
    latches = await read_measurements(bus, [0, 1])
    assert [await start_sample(bus, k) for k in (0, 1)] == starts
    assert [m.sample for m in latches] == [strobe, strobe]
    assert latches[0].carr_phase == latches[1].carr_phase == (loaded[0] + step * strobe) % 2**32
    readme = [(Fraction(m.carr_phase, 2**32) - if_per_sample * m.sample) % 1 for m in latches]
    assert readme[0] == readme[1]
    own = [
        (Fraction(m.carr_phase - phase, 2**32) - if_per_sample * (m.sample - n0)) % 1
        for m, phase, n0 in zip(latches, loaded, starts, strict=True)
    ]
    assert abs(float((own[1] - own[0]) % 1) - 0.36) < 0.001


@cocotb.test()
async def ch_start_sample_relatches_on_each_enable(dut):
    bus = await start(dut)
    words, codes = random_words(4), random_samples(20_000)
    await set_up_fast_channel(bus, 0, words, enable=False)
    await load_playback(bus, codes)
    await bus.write(R.CTRL, R.CTRL_ENABLE | R.CTRL_SOURCE_PLAYBACK)
    await start_playback(bus, len(codes))
    await ClockCycles(dut.clk, 2000)
    await bus.write(R.ch(0, R.CH_CTRL), 1)
    await ClockCycles(dut.clk, 2000)
    first = await start_sample(bus, 0)
    await bus.write(R.ch(0, R.CH_CTRL), 0)
    await ClockCycles(dut.clk, 2000)
    assert await start_sample(bus, 0) == first  # a disabled channel keeps its last value
    await bus.write(R.ch(0, R.CH_CTRL), 1)
    await ClockCycles(dut.clk, 2000)
    second = await start_sample(bus, 0)
    assert 2000 < first < 2100 and 6000 < second < 6100
    await bus.write(R.ch(0, R.CH_START_SAMPLE_LO), 5)  # read-only
    assert await start_sample(bus, 0) == second


@cocotb.test()
async def code_step_hi_commits_with_the_code_step_write(dut):
    # CODE_STEP_HI holds bits 33:32 of the step and waits, as CARR_STEP does, for the
    # CODE_STEP write: alone it changes nothing, then all three words land together
    bus = await start(dut)
    words, codes = random_words(5), random_samples(60_000)
    l5 = code_step(10.23e6, 38.4e6)  # 0.266 chips per sample: bit 32 set
    assert l5 >> 32 == 1
    await set_up_fast_channel(bus, 0, words)
    await load_playback(bus, codes)
    await bus.write(R.CTRL, R.CTRL_ENABLE | R.CTRL_SOURCE_PLAYBACK)
    await start_playback(bus, len(codes))
    dumps = []
    budget = 40 * len(codes)
    while True:
        assert budget > 0
        budget -= 20
        if await bus.read(R.STATUS) & R.STATUS_PB_DONE and not await bus.read(R.DUMP_PENDING):
            await ClockCycles(dut.clk, 8)  # a dump from the last sample is still in the pipeline
            if not await bus.read(R.DUMP_PENDING):
                break
        if await bus.read(R.DUMP_PENDING) & 1:
            before = len(dumps)
            dumps.extend(await read_dumps_now(bus, 0))
            if before < 3 <= len(dumps):
                await bus.write(R.ch(0, R.CODE_STEP_HI), 1)  # alone: nothing changes
            if before < 6 <= len(dumps):
                await bus.write(R.ch(0, R.CODE_STEP), l5 & 0xFFFF_FFFF)  # both code words land
        else:
            await ClockCycles(dut.clk, 20)
    assert await bus.read(R.ch(0, R.DUMP_MISSED)) == 0
    m = fast_model(dut, words)
    expected = m.run(codes, max_dumps=6)
    m.set_steps(FAST_CARR, l5)
    expected += m.run(codes[m.sample_count :])
    lengths = np.diff([d.sample for d in expected])
    assert (lengths[:6] > 1990).all() and (lengths[7:] > 3830).all()  # 2000, then 3840 samples
    assert_dumps_equal(dumps, expected, ignore_sample=True)
    assert await bus.read(R.ch(0, R.CODE_STEP_HI)) == 0  # write-only, like the other step words


@cocotb.test()
async def soft_reset_clears_integ_evt_ctrl_and_the_staged_step(dut):
    bus = await start(dut)
    words, codes = random_words(6), random_samples(16_000)
    slow = round(1023 / 5000 * 2**34)  # under a quarter chip per sample: the high bits are 0
    assert slow >> 32 == 0
    await set_up_fast_channel(bus, 0, words, integ=5)
    await bus.write(R.ch(0, R.CODE_STEP_HI), 1)  # staged, never committed
    await bus.write(R.EVT_CTRL, R.EVT_ENABLE | R.EVT_FALLING)
    await bus.write(R.CTRL, R.CTRL_RESET)
    await ClockCycles(dut.clk, 4)
    assert await bus.read(R.ch(0, R.CH_INTEG)) == 1 and await bus.read(R.EVT_CTRL) == 0
    await bus.write(R.ch(0, R.CH_CODE_LEN), CA_LEN)  # the reset put the memory's size back
    # the staged high bits are gone: CARR_STEP and CODE_STEP alone give the plain step
    await bus.write(R.ch(0, R.CARR_STEP), FAST_CARR)
    await bus.write(R.ch(0, R.CODE_STEP), slow)
    await enable_channel(bus, 0)
    dumps = (await run_playback(bus, codes))[0]
    expected = fast_model(dut, words, slow).run(codes)
    assert len(expected) == 3
    assert_dumps_equal(dumps, expected, ignore_sample=True)


# ---- event stamp and link status --------------------------------------------------------
SYNC_CLOCKS = 2  # an edge is stamped with the sample going in two clocks after the pin changes


async def start_pins(dut):
    """The pins as the sample source with a sample on every clock."""
    bus = await start(dut)
    await bus.write(R.CTRL, R.CTRL_ENABLE)
    dut.pin_valid.value = 1
    await ClockCycles(dut.clk, 50)
    return bus


async def set_evt(dut, level: int) -> int:
    """Change the event pin right after a clock edge; returns the index of the sample that
    goes in on the next edge."""
    await RisingEdge(dut.clk)
    await Timer(1, unit="ns")  # past the edge's updates: the count includes its sample
    n = int(dut.sample_cnt.value)
    dut.evt_in.value = level
    return n


@cocotb.test()
async def event_stamp_latches_sample_count(dut):
    bus = await start_pins(dut)
    assert await read_event(bus) == (0, 0)
    await set_evt(dut, 1)  # not enabled yet: nothing is stamped
    await ClockCycles(dut.clk, 30)
    await set_evt(dut, 0)
    await bus.write(R.EVT_CTRL, R.EVT_ENABLE)
    assert await bus.read(R.EVT_CTRL) == R.EVT_ENABLE and await read_event(bus) == (0, 0)
    n1 = await set_evt(dut, 1)
    await ClockCycles(dut.clk, 40)
    assert await read_event(bus) == (1, n1 + SYNC_CLOCKS)
    await set_evt(dut, 0)  # the other edge: ignored
    await ClockCycles(dut.clk, 40)
    n2 = await set_evt(dut, 1)
    await ClockCycles(dut.clk, 40)
    assert await read_event(bus) == (2, n2 + SYNC_CLOCKS) and n2 > n1 + 16
    assert await bus.read(R.EVT_MISSED) == 0


@cocotb.test()
async def event_stamp_counts_close_events_as_missed(dut):
    # a second edge before 16 samples have passed since the last stamp is dropped and
    # counted (a reader still brackets the stamp words with EVT_SEQ); the sixteenth sample is
    # far enough
    bus = await start_pins(dut)
    await bus.write(R.EVT_CTRL, R.EVT_ENABLE)
    n1 = await set_evt(dut, 1)
    await ClockCycles(dut.clk, 1)
    await set_evt(dut, 0)
    await ClockCycles(dut.clk, 1)
    await set_evt(dut, 1)  # 4 samples after the first edge
    await ClockCycles(dut.clk, 40)
    assert await read_event(bus) == (1, n1 + SYNC_CLOCKS) and await bus.read(R.EVT_MISSED) == 1
    for spacing, stamped in ((15, False), (16, True)):
        await set_evt(dut, 0)
        await ClockCycles(dut.clk, 40)
        seq, _ = await read_event(bus)
        missed = await bus.read(R.EVT_MISSED)
        n_a = await set_evt(dut, 1)
        await ClockCycles(dut.clk, 3)
        await set_evt(dut, 0)
        await ClockCycles(dut.clk, spacing - 5)
        n_b = await set_evt(dut, 1)
        assert n_b - n_a == spacing
        await ClockCycles(dut.clk, 40)
        if stamped:
            assert await read_event(bus) == (seq + 2, n_b + SYNC_CLOCKS)
            assert await bus.read(R.EVT_MISSED) == missed
        else:
            assert await read_event(bus) == (seq + 1, n_a + SYNC_CLOCKS)
            assert await bus.read(R.EVT_MISSED) == missed + 1


@cocotb.test()
async def event_stamp_falling_edge_and_disable(dut):
    bus = await start_pins(dut)
    await bus.write(R.EVT_CTRL, R.EVT_ENABLE | R.EVT_FALLING)
    await set_evt(dut, 1)
    await ClockCycles(dut.clk, 40)
    assert await read_event(bus) == (0, 0)  # the rising edge is not the chosen one
    n = await set_evt(dut, 0)
    await ClockCycles(dut.clk, 40)
    assert await read_event(bus) == (1, n + SYNC_CLOCKS)
    await bus.write(R.EVT_CTRL, R.EVT_FALLING)  # disabled
    await set_evt(dut, 1)
    await ClockCycles(dut.clk, 40)
    await set_evt(dut, 0)
    await ClockCycles(dut.clk, 40)
    assert await read_event(bus) == (1, n + SYNC_CLOCKS) and await bus.read(R.EVT_MISSED) == 0
    # enabling for the rising edge with the pin already high stamps nothing
    await set_evt(dut, 1)
    await ClockCycles(dut.clk, 40)
    await bus.write(R.EVT_CTRL, R.EVT_ENABLE)
    await ClockCycles(dut.clk, 40)
    assert await read_event(bus) == (1, n + SYNC_CLOCKS)


@cocotb.test()
async def event_stamp_counts_samples_not_clocks(dut):
    # with a sample on every third clock the stamp is still the index of the sample going
    # in, and the minimum spacing is counted in samples
    bus = await start(dut)
    await bus.write(R.CTRL, R.CTRL_ENABLE)
    await bus.write(R.EVT_CTRL, R.EVT_ENABLE)

    async def feed():
        while True:
            dut.pin_valid.value = 1
            await RisingEdge(dut.clk)
            dut.pin_valid.value = 0
            await ClockCycles(dut.clk, 2)

    cocotb.start_soon(feed())
    await ClockCycles(dut.clk, 60)
    await set_evt(dut, 1)
    await ClockCycles(dut.clk, 6)
    seq, stamp = await read_event(bus)
    assert seq == 1 and 18 <= stamp <= 23  # near clock 60 / 3
    await set_evt(dut, 0)
    await ClockCycles(dut.clk, 20)
    await set_evt(dut, 1)  # some 10 samples after the stamp, 30 clocks
    await ClockCycles(dut.clk, 60)
    assert await read_event(bus) == (1, stamp) and await bus.read(R.EVT_MISSED) == 1


@cocotb.test()
async def link_status_reads_the_slave_counters(dut):
    bus = await start(dut)
    assert await bus.read(R.LINK_STATUS) == 0
    dut.link_bad_frames.value = 0x1234
    dut.link_overruns.value = 0x56
    dut.link_underruns.value = 0x78
    await RisingEdge(dut.clk)
    assert await bus.read(R.LINK_STATUS) == 0x7856_1234
    await bus.write(R.LINK_STATUS, 0)  # read-only
    assert await bus.read(R.LINK_STATUS) == 0x7856_1234


@cocotb.test()
async def link_status2_reads_the_slave_s_count(dut):
    bus = await start(dut)
    assert await bus.read(R.LINK_STATUS2) == 0
    dut.link_wr_failed.value = 0xBEEF
    await RisingEdge(dut.clk)
    assert await bus.read(R.LINK_STATUS2) == 0x0000_BEEF
    await bus.write(R.LINK_STATUS2, 0)  # read-only
    assert await bus.read(R.LINK_STATUS2) == 0x0000_BEEF
    assert await bus.read(R.LINK_STATUS) == 0


# ---- what the build is, the dump block, the data code, I/Q samples ------------------------
JUST_UNDER_A_CHIP = 2**34 - 1


def build_of(dut) -> tuple[int, int]:
    """(chips of code memory per code, sums per dump) of the build under test."""
    return int(dut.CODE_LEN.value), n_sums_of(dut)


def random_channel(dut, seed: int, carr_phase: int = 0):
    """(model, code words, data code words or None, code step, period) of a channel with a
    random code in every code memory the build has, at a code period of 2000 samples (12 000
    with 10,230-chip codes); the model is enabled."""
    code_len, n_sums = build_of(dut)
    period = PERIOD if code_len < PERIOD else 12_000
    step = round(code_len / period * 2**34)
    rng = np.random.default_rng(seed)
    words = rng.integers(0, 2**32, size=(2, (code_len + 31) // 32), dtype=np.uint64)
    data = words[1] if n_sums == 8 else None
    m = Channel(words[0], code_len=code_len, data_bits=data)
    m.set_steps(FAST_CARR, step)
    m.set_phase(carr_phase, 0, 0)
    m.enabled = True
    return m, words[0], data, step, period


async def set_up_random_channel(bus, dut, seed: int, k: int = 0) -> tuple[Channel, int]:
    """Channel k set up as `random_channel` and enabled; returns the model in the same
    state and the period."""
    m, words, data, step, period = random_channel(dut, seed)
    await program_channel(bus, k, words, (FAST_CARR, step), data_words=data)
    return m, period


async def play(bus, codes) -> None:
    """Play `codes` back on input 0 and wait until the last sample has gone through the
    channels."""
    await load_playback(bus, codes)
    await bus.write(R.CTRL, R.CTRL_ENABLE | R.CTRL_SOURCE_PLAYBACK)
    await start_playback(bus, len(codes))
    await ClockCycles(bus.dut.clk, len(codes) + 20)


def sums_of(dump, n_sums: int) -> list[int]:
    sums = [dump.ie, dump.qe, dump.ip, dump.qp, dump.il, dump.ql, dump.ipd, dump.qpd]
    return sums[:n_sums]


@cocotb.test()
async def version_and_build_words(dut):
    bus = await start(dut)
    code_len, n_sums = build_of(dut)
    assert (code_len, n_sums) in ((1023, 6), (10230, 8))
    assert await bus.read(R.VERSION) == R.VERSION_ALL == 0x001F0500
    assert await bus.read_words(R.CODE_LEN_MAX, 3) == [code_len, n_sums, 1]
    assert (R.CODE_LEN_MAX, R.N_SUMS, R.CODE_EPOCHS) == (0x10, 0x11, 0x12)
    for addr in (R.CODE_LEN_MAX, R.N_SUMS, R.CODE_EPOCHS):  # read-only
        await bus.write(addr, 0xDEADBEEF)
    assert await bus.read_words(R.CODE_LEN_MAX, 3) == [code_len, n_sums, 1]


@cocotb.test()
async def build_id_reads_what_the_build_was_given(dut):
    # the word a build script puts into the image: 0 in a build that was given none
    bus = await start(dut)
    given = {2: 0, 1: 0x1234_5671}[await bus.read(R.N_CHANNELS)]
    assert R.BUILD_ID == 0x13 and await bus.read(R.BUILD_ID) == given
    await bus.write(R.BUILD_ID, 0xDEADBEEF)  # read-only
    assert await bus.read_words(R.CODE_EPOCHS, 3) == [1, given, 2]  # between its neighbors


@cocotb.test()
async def dump_block_unused_offsets_read_the_tail(dut):
    # the dump block is the head, the build's sums, and the tail at every offset after them
    # up to its end: a burst of the build's sums plus two words ends on the tail, and so
    # does any longer one. In slot 1, whose tail differs from its count
    bus = await start(dut)
    _, n_sums = build_of(dut)
    m, period = await set_up_random_channel(bus, dut, seed=21, k=1)
    codes = random_samples(3 * period + 100)
    await play(bus, codes)
    last = m.run(codes)[-1]
    assert last.epoch == 3 == await bus.read(R.ch(1, R.DUMP_CNT))
    tail = R.dump_tail_word(1, 3)
    assert tail == 0x0100_0003 and R.dump_tail(n_sums) == (0x16 if n_sums == 6 else 0x18)
    block = await bus.read_words(R.ch(1, R.DUMP_HEAD), R.DUMP_BLOCK_END - R.DUMP_HEAD + 1)
    assert len(block) == 0x21 and block[0] == 3
    assert [signed32(w) for w in block[1 : 1 + n_sums]] == sums_of(last, n_sums)
    assert len(set(sums_of(last, n_sums))) > 1 and 3 not in sums_of(last, n_sums)
    assert block[1 + n_sums :] == [tail] * (R.DUMP_BLOCK_END - R.dump_tail(n_sums) + 1)
    assert await bus.read(R.ch(1, R.dump_tail(n_sums))) == tail
    for n_words in (R.dump_burst_words(n_sums), 10, 12, 33):
        burst = await bus.read_words(R.ch(1, R.DUMP_BURST), n_words)
        assert (burst[0], burst[-1]) == (3, tail), n_words
    if n_sums == 8:
        # a burst sized for a build with six sums ends on a sum here, not on the tail: the
        # reader takes the burst's length from N_SUMS
        short = await bus.read_words(R.ch(1, R.DUMP_BURST), R.dump_burst_words(6))
        assert signed32(short[-1]) == last.ipd != 3
    assert await bus.read(R.ch(1, R.DUMP_BLOCK_END + 1)) == 0  # the measurement latch: no strobe yet
    assert await bus.read(R.ch(0, R.dump_tail(n_sums))) == 0  # slot 0, which never dumped


@cocotb.test()
async def measurement_block_at_0x30(dut):
    # the latch words follow the dump block; where they were before, 0x18 to 0x1D, is dump
    # block now and reads the tail. In slot 1, whose tail differs from its count
    bus = await start(dut)
    m, period = await set_up_random_channel(bus, dut, seed=22, k=1)
    codes = random_samples(2 * period + 600)
    strobe_at = period + 3 * period // 4 + 45  # late in a period: the chip index's high bits
    await bus.write(R.MEAS_PERIOD, strobe_at)  # one strobe: the second would come after the end
    await play(bus, codes)
    m.run(codes[:strobe_at])
    expected = m.measurement()
    assert expected.epoch == 1 and expected.sample == strobe_at
    assert expected.chip_q > 3 * build_of(dut)[0]  # of four quarter chips per chip
    assert await read_measurement(bus, 1) == expected
    words = await bus.read_words(R.ch(1, 0x30), 6)
    assert words == [expected.code_frac, expected.chip_q, expected.carr_phase, 1, strobe_at, 0]
    assert await bus.read(R.ch(1, R.DUMP_CNT)) == 2
    assert await bus.read_words(R.ch(1, 0x18), 6) == [R.dump_tail_word(1, 2)] * 6


@cocotb.test()
async def pilot_dump_burst_matches_model(dut):
    # GPS L5 as 1-bit I/Q samples through the playback RAM, both codes loaded over the bus:
    # every dump read as one burst of ten words, the eight sums the model's
    bus = await start(dut)
    assert build_of(dut) == (10230, 8)
    fs, doppler = 24e6, 1500.0
    codes = synthetic_pilot_codes(L5, 18, fs, doppler, 0, 144_000, 45.0)
    steps_ = nco_step(doppler, fs), code_step(L5.chip_rate * (1 + doppler / L5.carrier), fs)
    pilot, data = code_bits(L5.code(18)), code_bits(L5.data_code(18))
    await bus.write(R.INPUT_FMT, 1)  # before the enable, as the README has it
    await program_channel(bus, 0, pilot, steps_, data_words=data)
    await load_playback(bus, codes)
    await bus.write(R.CTRL, R.CTRL_ENABLE | R.CTRL_SOURCE_PLAYBACK)
    await start_playback(bus, len(codes))
    dumps = (await collect_dumps(bus, 1, n_sums=8))[0]
    m = Channel(code_bits(L5.code(18)), code_len=10230, data_bits=code_bits(L5.data_code(18)))
    m.sample_iq = True
    m.set_steps(*steps_)
    m.enabled = True
    expected = m.run(codes)
    assert len(expected) in (5, 6) and all((d.ipd, d.qpd) != (0, 0) for d in expected)
    assert_dumps_equal(dumps, expected, ignore_sample=True)
    assert await bus.read(R.ch(0, R.DUMP_MISSED)) == 0
    burst = await bus.read_words(R.ch(0, R.DUMP_BURST), R.dump_burst_words(8))
    last = expected[-1]
    assert len(burst) == 10 and burst[0] == last.epoch and burst[9] == R.dump_tail_word(0, last.epoch)
    assert [signed32(w) for w in burst[1:9]] == sums_of(last, 8)
    assert burst[7:9] == [await bus.read(R.ch(0, off)) for off in (R.IPD, R.QPD)]


@cocotb.test()
async def both_code_memories_load_over_the_bus(dut):
    # two different random codes written through CODE_WR_ADDR and CODE_WR_DATA, the data
    # code at the address bit that selects its memory: the dumps are the model's with the
    # pilot's code in the six sums and the data code in the other two
    bus = await start(dut)
    assert build_of(dut) == (10230, 8)
    chips = 1 - 2 * np.random.default_rng(31).integers(0, 2, size=(2, 10230))
    samples = random_samples(14 * 10_230 + 500, seed=32)
    await load_code(bus, 0, chips[0], chips[1])
    assert await bus.read(R.ch(0, R.CODE_WR_ADDR)) == R.CODE_WR_DATA_CODE + 320
    await bus.write(R.INPUT_FMT, 1)
    await program_channel(bus, 0, None, (FAST_CARR, JUST_UNDER_A_CHIP))
    await load_playback(bus, samples)
    await bus.write(R.CTRL, R.CTRL_ENABLE | R.CTRL_SOURCE_PLAYBACK)
    await start_playback(bus, len(samples))
    dumps = (await collect_dumps(bus, 1, n_sums=8))[0]
    m = Channel(code_bits(chips[0]), code_len=10230, data_bits=code_bits(chips[1]))
    m.sample_iq = True
    m.set_steps(FAST_CARR, JUST_UNDER_A_CHIP)
    m.enabled = True
    expected = m.run(samples)
    assert len(expected) == 14
    assert_dumps_equal(dumps, expected, ignore_sample=True)
    swapped = Channel(code_bits(chips[1]), code_len=10230, data_bits=code_bits(chips[0]))
    swapped.sample_iq = True
    swapped.set_steps(FAST_CARR, JUST_UNDER_A_CHIP)
    swapped.enabled = True
    assert swapped.run(samples) != expected


@cocotb.test()
async def code_write_cursor_stops_one_past_the_last_word_in_both_memories(dut):
    # each memory written with its 320 words and more: the address stops at 320 and at
    # 0x200 + 320. The code memory's excess is long enough that a word index carrying into
    # the memory select would put words into the data code, and the dumps are those of the
    # first 320 words of each
    bus = await start(dut)
    assert build_of(dut) == (10230, 8)
    rng = np.random.default_rng(41)
    chips = 1 - 2 * rng.integers(0, 2, size=(2, 10230))
    excess = [int(w) for w in rng.integers(0, 2**32, size=197, dtype=np.uint64)]
    samples = random_samples(3 * 10_230 + 500, seed=42)
    for addr, code in ((R.CODE_WR_DATA_CODE, chips[1]), (0, chips[0])):
        await write_code_words(bus, 0, addr, code_bits(code))
        assert await bus.read(R.ch(0, R.CODE_WR_ADDR)) == addr + 320
        for word in excess[:5]:
            await bus.write(R.ch(0, R.CODE_WR_DATA), word)
        assert await bus.read(R.ch(0, R.CODE_WR_ADDR)) == addr + 320
    for word in excess[5:]:  # 0x200 lies 192 words past the code memory's end
        await bus.write(R.ch(0, R.CODE_WR_DATA), word)
        assert await bus.read(R.ch(0, R.CODE_WR_ADDR)) == 320
    await program_channel(bus, 0, None, (FAST_CARR, JUST_UNDER_A_CHIP))
    await load_playback(bus, samples)
    await bus.write(R.CTRL, R.CTRL_ENABLE | R.CTRL_SOURCE_PLAYBACK)
    await start_playback(bus, len(samples))
    dumps = (await collect_dumps(bus, 1, n_sums=8))[0]
    m = Channel(code_bits(chips[0]), code_len=10230, data_bits=code_bits(chips[1]))
    m.set_steps(FAST_CARR, JUST_UNDER_A_CHIP)
    m.enabled = True
    expected = m.run(samples)
    assert len(expected) == 3
    assert_dumps_equal(dumps, expected, ignore_sample=True)


@cocotb.test()
async def soft_reset_in_a_pilot_build(dut):
    # a soft reset clears the data code's sums with the rest and keeps both code memories:
    # steps, phase and enable alone track the same samples again
    bus = await start(dut)
    assert build_of(dut) == (10230, 8)
    await bus.write(R.INPUT_FMT, 1)
    m, period = await set_up_random_channel(bus, dut, seed=23)
    m.sample_iq = True
    codes = random_samples(2 * period + 100)
    await play(bus, codes)
    last = m.run(codes)[-1]
    sums = [await bus.read(R.ch(0, off)) for off in (R.IPD, R.QPD)]
    assert [signed32(w) for w in sums] == [last.ipd, last.qpd] and 0 not in sums
    await bus.write(R.CTRL, R.CTRL_RESET)
    await ClockCycles(dut.clk, 4)
    zeroed = (R.DUMP_CNT, R.IE, R.QE, R.IP, R.QP, R.IL, R.QL, R.IPD, R.QPD, R.CODE_WR_ADDR)
    for off in zeroed:
        assert await bus.read(R.ch(0, off)) == 0, hex(off)
    assert await bus.read(R.INPUT_FMT) == 0  # the sample format too
    fresh, _, _, step, _ = random_channel(dut, 23)
    fresh.sample_iq = True
    await bus.write(R.INPUT_FMT, 1)
    await program_channel(bus, 0, None, (FAST_CARR, step))
    await bus.write(R.CTRL, R.CTRL_ENABLE | R.CTRL_SOURCE_PLAYBACK)
    await start_playback(bus, len(codes))
    dumps = (await collect_dumps(bus, 1, n_sums=8))[0]
    assert_dumps_equal(dumps, fresh.run(codes), ignore_sample=True)


@cocotb.test()
async def pilot_channels_share_the_code_write_path(dut):
    # run in a three-channel build: the code word, its address and the memory select are one
    # set of registers for all channels, so codes written to two channels in turn, one of
    # them data code first, must each land in their own channel's own memory
    bus = await start(dut)
    assert build_of(dut) == (10230, 8) and await bus.read(R.N_CHANNELS) == 3
    a, a_code, a_data, step, period = random_channel(dut, 41)
    b, b_code, b_data, _, _ = random_channel(dut, 42, carr_phase=0x4000_0000)
    half = len(a_code) // 2
    await write_code_words(bus, 0, 0, a_code[:half])
    await write_code_words(bus, 2, R.CODE_WR_DATA_CODE, b_data)
    await write_code_words(bus, 0, half, a_code[half:])
    await write_code_words(bus, 0, R.CODE_WR_DATA_CODE, a_data)
    await write_code_words(bus, 2, 0, b_code)
    await configure_channel(bus, 0, FAST_CARR, step)
    await configure_channel(bus, 2, FAST_CARR, step, 0x4000_0000)
    await bus.write(R.INPUT_FMT, 1)
    await enable_channel(bus, 0)
    await enable_channel(bus, 2)
    codes = random_samples(3 * period + 100, seed=43)
    a.sample_iq = b.sample_iq = True
    await load_playback(bus, codes)
    await bus.write(R.CTRL, R.CTRL_ENABLE | R.CTRL_SOURCE_PLAYBACK)
    await start_playback(bus, len(codes))
    dumps = await collect_dumps(bus, 3, n_sums=8)
    expected_a, expected_b = a.run(codes), b.run(codes)
    assert len(expected_a) == 3 and expected_a != expected_b
    assert_dumps_equal(dumps[0], expected_a, ignore_sample=True)
    assert_dumps_equal(dumps[2], expected_b, ignore_sample=True)
    assert dumps[1] == []


# ---- the code's length per channel ------------------------------------------------------
PHASE_WORDS = (R.CARR_PHASE, R.CODE_PHASE_FRAC, R.CODE_CHIP)


async def write_phase(bus, k, phase) -> None:
    for offset, value in zip(PHASE_WORDS, phase, strict=True):
        await bus.write(R.ch(k, offset), value)


async def play_and_collect(bus, codes, n_sums: int) -> list:
    """Play `codes` back and return channel 0's dumps."""
    await load_playback(bus, codes)
    await bus.write(R.CTRL, R.CTRL_ENABLE | R.CTRL_SOURCE_PLAYBACK)
    await start_playback(bus, len(codes))
    return (await collect_dumps(bus, 1, n_sums=n_sums))[0]


def length_model(words, data, length: int, step: int, phase) -> Channel:
    m = Channel(words, code_len=length, data_bits=data)
    m.set_steps(FAST_CARR, step)
    m.set_phase(*phase)
    m.enabled = True
    return m


@cocotb.test()
async def ch_code_len_resets_to_the_memory_size_and_reads_back(dut):
    bus = await start(dut)
    code_len, _ = build_of(dut)
    addr = R.ch(0, R.CH_CODE_LEN)
    assert await bus.read(addr) == await bus.read(R.CODE_LEN_MAX) == code_len
    for length in (R.CH_CODE_LEN_MIN, 1000, code_len - 1, code_len):
        await bus.write(addr, length)
        assert await bus.read(addr) == length
    if await bus.read(R.N_CHANNELS) > 1:  # one length per channel
        await bus.write(R.ch(1, R.CH_CODE_LEN), 777)
        assert await bus.read_words(addr, 1) == [code_len]
        assert await bus.read(R.ch(1, R.CH_CODE_LEN)) == 777


@cocotb.test()
async def ch_code_len_refused_while_enabled_out_of_range_and_below_the_minimum(dut):
    bus = await start(dut)
    code_len, _ = build_of(dut)
    addr = R.ch(0, R.CH_CODE_LEN)
    await bus.write(addr, 500)
    phase = (0x1234_5678, 0x9ABC_DEF0, 1999)
    await write_phase(bus, 0, phase)
    for value in (code_len + 1, R.CH_CODE_LEN_MIN - 1, 0, 2**31, 2**31 + 600, 0xFFFF_FFFF):
        await bus.write(addr, value)
        assert await bus.read(addr) == 500, value
    await enable_channel(bus, 0)
    await bus.write(addr, 600)  # a valid length, but the channel is enabled
    assert await bus.read(addr) == 500
    await enable_channel(bus, 0, False)
    # none of them touched the stored phase words: the carrier phase written alone loads
    # the code phase as it was written
    await bus.write(R.ch(0, R.CARR_PHASE), 0x0BAD_CAFE)
    assert await latch_after_strobe(bus, 0) == (0x0BAD_CAFE, phase[1], phase[2])


@cocotb.test()
async def ch_code_len_taken_zeroes_the_stored_code_phase(dut):
    bus = await start(dut)
    code_len, _ = build_of(dut)
    phase = (0x1111_2222, 0x3333_4444, 4 * code_len - 1)
    await write_phase(bus, 0, phase)
    assert await latch_after_strobe(bus, 0) == phase
    # the write itself loads the phase: the stored carrier phase, chip 0, fraction 0
    await bus.write(R.ch(0, R.CH_CODE_LEN), 700)
    assert await latch_after_strobe(bus, 0) == (phase[0], 0, 0)
    # and the stored copies are zero as well: a carrier phase written alone brings no chip
    # index of the longer code back
    await bus.write(R.ch(0, R.CARR_PHASE), 0x5555_6666)
    assert await latch_after_strobe(bus, 0) == (0x5555_6666, 0, 0)


@cocotb.test()
async def code_chip_is_bounded_by_the_channel_s_length(dut):
    bus = await start(dut)
    code_len, _ = build_of(dut)
    for length in (1000, R.CH_CODE_LEN_MIN, code_len):
        await bus.write(R.ch(0, R.CH_CODE_LEN), length)
        last = 4 * length - 1
        await bus.write(R.ch(0, R.CODE_CHIP), last)
        assert (await latch_after_strobe(bus, 0))[2] == last
        # the fourth is in range by the field's bits alone and is not the value held
        for value in (last + 1, last + 4, 4 * code_len, 0x4000_0000 + last - 1, 0xFFFF_FFFF):
            await bus.write(R.ch(0, R.CODE_CHIP), value)
            assert (await latch_after_strobe(bus, 0))[2] == last, (length, value)


@cocotb.test()
async def length_then_phase_words_on_consecutive_clocks(dut):
    # the length and two phase words on three bus clocks in a row: the length's own phase
    # load is followed at once by two more, and the second word is judged by the new length
    bus = await start(dut)
    code_len, n_sums = build_of(dut)
    rng = np.random.default_rng(81)
    words = rng.integers(0, 2**32, size=(2, (code_len + 31) // 32), dtype=np.uint64)
    data = words[1] if n_sums == 8 else None
    step, length = 2**34 - 1, 900
    await bus.write(R.ch(0, R.CH_CODE_LEN), 500)
    await program_channel(
        bus, 0, words[0], (FAST_CARR, step), data_words=data, phase=(0xAAAA_0001, 0x7777_7777, 1234), enable=False
    )  # fmt: skip
    for offset, value in ((R.CH_CODE_LEN, length), (R.CODE_CHIP, 4 * length - 7), (R.CODE_PHASE_FRAC, 0x2222_2222)):
        dut.bus_addr.value = R.ch(0, offset)
        dut.bus_wdata.value = value
        dut.bus_we.value = 1
        await RisingEdge(dut.clk)
    dut.bus_we.value = 0
    phase = (0xAAAA_0001, 0x2222_2222, 4 * length - 7)  # 3593 is past a 500-chip code's end
    assert await latch_after_strobe(bus, 0) == phase
    await enable_channel(bus, 0)
    codes = random_samples(4 * length + 100, seed=82)
    dumps = await play_and_collect(bus, codes, n_sums)
    expected = length_model(words[0], data, length, step, phase).run(codes)
    assert len(expected) == 5 and expected[0].sample == 2
    assert_dumps_equal(dumps, expected, ignore_sample=True)


@cocotb.test()
async def ca_channel_in_the_long_memory_over_the_bus(dut):
    # GPS L1 C/A in a build with 10,230-chip memories and the data code: CH_CODE_LEN 1,023,
    # the data code's memory written, eight sums the model's
    bus = await start(dut)
    assert build_of(dut) == (10230, 8)
    prn, doppler = 7, 1000.0
    chip_q, frac = phase_of(0, doppler)
    data = np.random.default_rng(83).integers(0, 2**32, size=32, dtype=np.uint64)
    await program_channel(
        bus, 0, code_bits(gps_ca(prn)), steps(doppler), data_words=data, phase=(0, frac, chip_q), code_len=CA_LEN
    )  # fmt: skip
    codes = to_sign_mag(signal(prn, doppler, 0, 4))
    dumps = await play_and_collect(bus, codes, 8)
    m = Channel(code_bits(gps_ca(prn)), code_len=CA_LEN, data_bits=data)
    m.set_steps(*steps(doppler))
    m.set_phase(0, frac, chip_q)
    m.enabled = True
    expected = m.run(codes)
    assert len(expected) == 4 and all((d.ipd, d.qpd) != (0, 0) for d in expected)
    assert_dumps_equal(dumps, expected, ignore_sample=True)


@cocotb.test()
async def soft_reset_returns_ch_code_len_to_the_memory_size(dut):
    bus = await start(dut)
    code_len, n_sums = build_of(dut)
    await bus.write(R.ch(0, R.CH_CODE_LEN), 600)
    await bus.write(R.CTRL, R.CTRL_RESET)
    await ClockCycles(dut.clk, 4)
    assert await bus.read(R.ch(0, R.CH_CODE_LEN)) == code_len
    # and the channel runs the whole memory again, from the phase the reset left (no phase
    # word is written): its first period is code_len chips
    m, words, data, step, period = random_channel(dut, seed=84)
    await write_code_words(bus, 0, 0, words)
    if data is not None:
        await write_code_words(bus, 0, R.CODE_WR_DATA_CODE, data)
    await bus.write(R.ch(0, R.CARR_STEP), FAST_CARR)
    await bus.write(R.ch(0, R.CODE_STEP_HI), step >> 32)
    await bus.write(R.ch(0, R.CODE_STEP), step & 0xFFFF_FFFF)
    await enable_channel(bus, 0)
    codes = random_samples(2 * period + 100, seed=85)
    dumps = await play_and_collect(bus, codes, n_sums)
    expected = m.run(codes)
    assert len(expected) == 2
    assert_dumps_equal(dumps, expected, ignore_sample=True)


# ---- two sample inputs, a format bit each, a playback memory each -------------------------
FS2 = 24e6  # the rate of the two-band cases: 144,000 samples are 6 ms
N2 = 144_000
STROBE_EVERY = 20_000
L1_IF, L1_PRN, L1_DOPPLER, L1_OFFSET = 6e6, 7, 1000.0, 3333
L5_PRN, L5_DOPPLER = 18, 1500.0


@cocotb.test()
async def input_words_read_back_and_reset(dut):
    bus = await start(dut)
    assert await bus.read(R.N_INPUTS) == 2
    await bus.write(R.N_INPUTS, 0xDEADBEEF)  # read-only
    assert await bus.read(R.N_INPUTS) == 2
    assert await bus.read(R.INPUT_FMT) == 0
    for written, read in ((1, 1), (2, 2), (0, 0), (0xFFFF_FFFF, 3)):  # a bit per input
        await bus.write(R.INPUT_FMT, written)
        assert await bus.read(R.INPUT_FMT) == read, written
    # CTRL bit 3, the one sample format of map 0x0400: not a register bit any more
    await bus.write(R.CTRL, (1 << 3) | R.CTRL_SOURCE_PLAYBACK | R.CTRL_ENABLE)
    assert await bus.read(R.CTRL) == R.CTRL_SOURCE_PLAYBACK | R.CTRL_ENABLE
    assert await bus.read(R.INPUT_FMT) == 3
    await bus.write(R.CTRL, R.CTRL_RESET)
    await ClockCycles(dut.clk, 4)
    assert await bus.read(R.INPUT_FMT) == 0 and await bus.read(R.CTRL) == 0


async def load_two_random_streams(bus, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Different random samples in the two playback memories: input 0's real, input 1's
    complex."""
    a, b = random_samples(n, seed), random_samples(n, seed + 1)
    await load_playback(bus, a, input=0)
    await load_playback(bus, b, input=1)
    await bus.write(R.INPUT_FMT, 0b10)
    return a, b


def fast_model_on(dut, words, iq: bool, **kwargs) -> Channel:
    m = fast_model(dut, words, **kwargs)
    m.sample_iq = iq
    return m


@cocotb.test()
async def input_select_is_taken_only_from_a_write_that_finds_the_channel_disabled(dut):
    bus = await start(dut)
    addr = R.ch(0, R.CH_CTRL)
    assert await bus.read(addr) == 0
    sequence = (  # (enable, input) written, input read back
        ((False, 1), 1),  # disabled before and after
        ((True, 0), 0),  # the write that enables finds the channel disabled
        ((True, 1), 0),  # enabled: the field is not taken
        ((False, 1), 0),  # nor from the write that disables
        ((False, 1), 1),
    )
    for (enable, written), read in sequence:
        await bus.write(addr, R.ch_ctrl(enable, written))
        assert await bus.read(addr) == R.ch_ctrl(enable, read), (enable, written)
    assert await bus.read(R.ch(1, R.CH_CTRL)) == 0  # the other channel's is its own
    # what the channel takes in is what the word reads: enabled on input 1, then written
    # for input 0 in mid-run, it stays on input 1's samples
    words = random_words(91)
    a, b = await load_two_random_streams(bus, 4 * PERIOD + 100, seed=92)
    await set_up_fast_channel(bus, 0, words, input=1)
    await bus.write(R.CTRL, R.CTRL_ENABLE | R.CTRL_SOURCE_PLAYBACK)
    await start_playback(bus, len(a))
    await until_sample(dut, PERIOD + PERIOD // 2)
    await bus.write(addr, R.ch_ctrl(True, 0))
    assert await bus.read(addr) == R.ch_ctrl(True, 1)
    dumps = (await collect_dumps(bus, N_CHANNELS))[0]
    expected = fast_model_on(dut, words, iq=True).run(b)
    assert len(expected) == 4 and expected != fast_model_on(dut, words, iq=False).run(a)
    assert_dumps_equal(dumps, expected, ignore_sample=True)
    await bus.write(R.CTRL, R.CTRL_RESET)  # a soft reset returns the channel to input 0
    await ClockCycles(dut.clk, 4)
    assert await bus.read(addr) == 0


@cocotb.test()
async def input_select_out_of_range_keeps_the_input_and_takes_the_enable(dut):
    # the field is two bits for a third input; with two inputs a 2 or a 3 leaves the
    # channel's input as it is, and the enable bit of the same write is taken
    bus = await start(dut)
    addr = R.ch(0, R.CH_CTRL)
    await bus.write(addr, R.ch_ctrl(False, 1))
    for value in (2, 3):
        await bus.write(addr, R.ch_ctrl(False, value))
        assert await bus.read(addr) == R.ch_ctrl(False, 1), value
    words = random_words(93)
    a, b = await load_two_random_streams(bus, 3 * PERIOD + 100, seed=94)
    await set_up_fast_channel(bus, 0, words, enable=False, input=1)
    await enable_channel(bus, 0, input=3)
    assert await bus.read(addr) == R.ch_ctrl(True, 1)
    await bus.write(R.CTRL, R.CTRL_ENABLE | R.CTRL_SOURCE_PLAYBACK)
    await start_playback(bus, len(a))
    dumps = (await collect_dumps(bus, N_CHANNELS))[0]
    expected = fast_model_on(dut, words, iq=True).run(b)
    assert len(expected) == 3
    assert_dumps_equal(dumps, expected, ignore_sample=True)
    await enable_channel(bus, 0, False, input=2)  # and the disable of a write with a 2
    assert await bus.read(addr) == R.ch_ctrl(False, 1)


def two_band_streams() -> tuple[np.ndarray, np.ndarray]:
    """(GPS L1 C/A as 2-bit real samples at a 6 MHz IF, GPS L5 as 1-bit I/Q samples at zero
    IF), 144,000 samples of each at 24 MHz."""
    x = synth_l1ca(L1_PRN, FS2, L1_IF, L1_DOPPLER, L1_OFFSET, N2, 45.0, iq=False, seed=5).real
    return to_sign_mag(x), synthetic_pilot_codes(L5, L5_PRN, FS2, L5_DOPPLER, 0, N2, 45.0)


def l1_setup(dut):
    """(code words, data code words, steps, phase words) of the two-band cases' C/A channel."""
    rate = CA_CHIP_RATE * (1 + L1_DOPPLER / L1_FREQ)
    chip_q, frac = start_phase(L1_OFFSET / FS2, rate)
    steps_ = nco_step(L1_IF + L1_DOPPLER, FS2), code_step(rate, FS2)
    return code_bits(gps_ca(L1_PRN)), data_words_of(dut, L1_PRN), steps_, (0, frac, chip_q)


def l5_setup():
    """(code words, data code words, steps) of the two-band cases' L5 channel."""
    steps_ = nco_step(L5_DOPPLER, FS2), code_step(L5.chip_rate * (1 + L5_DOPPLER / L5.carrier), FS2)
    return code_bits(L5.code(L5_PRN)), code_bits(L5.data_code(L5_PRN)), steps_


def run_with_latches(m: Channel, codes, strobes) -> tuple[list, list]:
    """(dumps, latched states) of a model channel over `codes` with a strobe on each of the
    samples `strobes`: the latch holds the state before its sample."""
    dumps, latches, at = [], [], 0
    for s in strobes:
        dumps += m.run(codes[at:s])
        latches.append(m.measurement())
        at = s
    return dumps + m.run(codes[at:]), latches


async def collect_dumps_and_latches(bus, n_channels: int) -> tuple[list, list]:
    """Every dump and every latch of the channels until playback is done and served:
    (dumps per channel, latches per channel), a latch read after each strobe."""
    dumps = [[] for _ in range(n_channels)]
    latches = [[] for _ in range(n_channels)]
    seq = 0
    for _ in range(100_000):
        pending = await bus.read(R.DUMP_PENDING)
        for k in range(n_channels):
            if pending & (1 << k):
                dumps[k].extend(await read_dumps_now(bus, k))
        now = await bus.read(R.MEAS_SEQ)
        if now != seq:
            assert now == seq + 1, "a strobe went by unread"
            for k in range(n_channels):
                latches[k].append(await read_measurement(bus, k))
            assert await bus.read(R.MEAS_SEQ) == now
            seq = now
        if await bus.read(R.STATUS) & R.STATUS_PB_DONE and not pending:
            # the dump and the strobe of the last sample are still in the pipeline
            await ClockCycles(bus.dut.clk, 8)
            if not await bus.read(R.DUMP_PENDING) and await bus.read(R.MEAS_SEQ) == seq:
                return dumps, latches
        else:
            await ClockCycles(bus.dut.clk, 10)
    raise AssertionError("playback not done and served")


@cocotb.test()
async def collectors_return_the_dump_and_the_latch_of_the_last_sample(dut):
    # a stream that ends on the last sample of a code period, with a strobe on that sample:
    # playback is done three clocks before the dump is pending, and a poll in between finds
    # playback done and nothing to read. With the first poll at each of 24 clock phases,
    # both collectors return every dump, and the one that reads the latches the latch
    bus = await start(dut)
    words = random_words(5)
    n = fast_model(dut, words).run(random_samples(4 * PERIOD, 6))[2].sample  # the third wrap
    codes = random_samples(4 * PERIOD, 6)[:n]
    expected, latched = run_with_latches(fast_model(dut, words), codes, [n - 1])
    assert len(expected) == 3
    for delay in range(24):
        for with_latches in (False, True):
            await bus.write(R.CTRL, R.CTRL_RESET)
            await ClockCycles(dut.clk, 4)
            await load_playback(bus, codes)
            await set_up_fast_channel(bus, 0, words)
            await bus.write(R.MEAS_PERIOD, n - 1)
            await bus.write(R.CTRL, R.CTRL_ENABLE | R.CTRL_SOURCE_PLAYBACK)
            await start_playback(bus, n)
            await ClockCycles(dut.clk, delay)
            if with_latches:
                dumps, latches = await collect_dumps_and_latches(bus, 1)
                assert latches[0] == latched, delay
            else:
                dumps = await collect_dumps(bus, 1)
            assert len(dumps[0]) == 3, (delay, with_latches)
            assert_dumps_equal(dumps[0], expected, ignore_sample=True)


async def track_on_inputs(dut, setups, streams, fmt: int, period: int) -> None:
    """Slot k set up as `setups[k]`: (input, code words, data code words, steps, phase words,
    code length or None for the memory's); `streams[i]` in input i's playback memory; `fmt`
    the INPUT_FMT word; a strobe every `period` samples; one start. Every dump and every latch
    of every slot is the model's on its input's samples."""
    bus = await start(dut)
    assert build_of(dut) == (10230, 8)
    n = len(streams[0])
    assert len(streams[1]) == n
    await bus.write(R.INPUT_FMT, fmt)
    for k, (input_, code, data, steps_, phase, length) in enumerate(setups):
        await program_channel(
            bus, k, code, steps_, data_words=data, phase=phase, code_len=length, input=input_
        )
    for input_, codes in enumerate(streams):
        await load_playback(bus, codes, input=input_)
    await bus.write(R.MEAS_PERIOD, period)
    # bit 3 was the one sample format of map 0x0400: set here, it changes nothing
    await bus.write(R.CTRL, R.CTRL_ENABLE | R.CTRL_SOURCE_PLAYBACK | (1 << 3))
    await start_playback(bus, n)  # one start for both memories
    dumps, latches = await collect_dumps_and_latches(bus, len(setups))

    strobes = range(period, n, period)
    for k, (input_, code, data, steps_, phase, length) in enumerate(setups):
        m = Channel(code, code_len=length or 10230, data_bits=data)
        m.sample_iq = bool((fmt >> input_) & 1)
        m.set_steps(*steps_)
        m.set_phase(*phase)
        m.enabled = True
        expected, latched = run_with_latches(m, streams[input_], strobes)
        assert len(expected) >= 5 and len(latched) == len(strobes) >= 6
        assert_dumps_equal(dumps[k], expected, ignore_sample=True)
        assert latches[k] == latched, k
        assert [x.sample for x in latched] == list(strobes)
        assert await bus.read(R.ch(k, R.DUMP_MISSED)) == 0
    assert await bus.read(R.SAMPLE_CNT_LO) == n


async def two_bands(dut, l1_input: int) -> None:
    """The synthetic C/A channel (slot 0) on input `l1_input` and the L5 channel (slot 1) on
    the other, each stream in its input's memory."""
    ca, ca_data, l1_steps, l1_phase = l1_setup(dut)
    pilot, data, l5_steps = l5_setup()
    setups = [
        (l1_input, ca, ca_data, l1_steps, l1_phase, CA_LEN),
        (1 - l1_input, pilot, data, l5_steps, (0, 0, 0), None),
    ]
    streams = list(two_band_streams())
    if l1_input:
        streams.reverse()
    await track_on_inputs(dut, setups, streams, 1 << (1 - l1_input), STROBE_EVERY)


@cocotb.test()
async def two_inputs_two_formats_one_start(dut):
    await two_bands(dut, l1_input=0)


@cocotb.test()
async def the_same_with_the_inputs_exchanged(dut):
    await two_bands(dut, l1_input=1)


@cocotb.test()
async def a_channel_moves_to_the_other_input_between_two_runs(dut):
    # one channel, input 0's real samples in a first run and input 1's complex ones in a
    # second: disabled, a CH_CTRL write moves it, and the phase words start it again
    bus = await start(dut)
    words = random_words(95)
    a, b = await load_two_random_streams(bus, 3 * PERIOD + 100, seed=96)
    m = fast_model(dut, words)
    await set_up_fast_channel(bus, 0, words, input=0)
    await bus.write(R.CTRL, R.CTRL_ENABLE | R.CTRL_SOURCE_PLAYBACK)
    await start_playback(bus, len(a))
    dumps = (await collect_dumps(bus, N_CHANNELS))[0]
    await enable_channel(bus, 0, False)
    await write_phase(bus, 0, (0, 0, 0))
    await enable_channel(bus, 0, input=1)
    await start_playback(bus, len(b))
    dumps += (await collect_dumps(bus, N_CHANNELS))[0]
    expected = m.run(a)
    m.enabled = False
    m.sample_iq = True
    m.set_phase(0, 0, 0)
    m.enabled = True
    expected += m.run(b)
    assert [d.epoch for d in expected] == [1, 2, 3, 4, 5, 6]
    assert_dumps_equal(dumps, expected, ignore_sample=True)
    assert await bus.read(R.ch(0, R.DUMP_MISSED)) == 0


@cocotb.test()
async def playback_rams_have_their_own_cursors(dut):
    bus = await start(dut)
    n_words = PB_DEPTH // 16
    await bus.write(R.PB_ADDR0, 5)
    await bus.write(R.PB_ADDR1, 9)
    await bus.write(R.PB_DATA1, 0x1111_0009)
    await bus.write(R.PB_DATA1, 0x1111_000A)
    await bus.write(R.PB_DATA0, 0x0000_0005)
    assert await bus.read_words(R.PB_ADDR0, 1) == [6] and await bus.read(R.PB_ADDR1) == 11
    assert await bus.read(R.PB_DATA0) == 0 and await bus.read(R.PB_DATA1) == 0  # write-only
    # the end of memory 1: the write past it is dropped and the index stays there
    await bus.write(R.PB_ADDR1, n_words - 1)
    await bus.write(R.PB_DATA1, 0x2222_2222)
    await bus.write(R.PB_DATA1, 0x3333_3333)
    assert await bus.read(R.PB_ADDR1) == n_words and await bus.read(R.PB_ADDR0) == 6
    await RisingEdge(dut.clk)
    assert [int(dut.pb.mem1[i].value) for i in (9, 10, n_words - 1)] == [0x1111_0009, 0x1111_000A, 0x2222_2222]
    assert int(dut.pb.mem0[5].value) == 5
    # memory 0 takes and plays samples as before, with memory 1's index left at its end
    codes = to_sign_mag(signal(PRN, 1000.0, 0, 3))
    await set_up_channel(bus, 0, PRN, 1000.0)
    dumps = await run_playback(bus, codes)
    assert await bus.read(R.PB_ADDR0) == len(pack_words(codes)) and await bus.read(R.PB_ADDR1) == n_words
    expected = model(dut, PRN, 1000.0).run(codes)
    assert len(expected) >= 2
    assert_dumps_equal(dumps[0], expected, ignore_sample=True)
    assert int(dut.pb.mem1[9].value) == 0x1111_0009


@cocotb.test()
async def pin_samples_are_registered_once(dut):
    # the pins of both inputs with a channel on each: the dumps are the model's on the
    # samples presented, and a sample presented at one clock edge is counted at the next:
    # the pins and their valid pass one register before the count and the channels
    bus = await start(dut)
    words = random_words(97)
    n = 3 * PERIOD + 100
    a, b = random_samples(n, 98), random_samples(n, 99)
    await bus.write(R.INPUT_FMT, 0b10)
    await set_up_fast_channel(bus, 0, words, input=0)
    await set_up_fast_channel(bus, 1, words, input=1)
    await bus.write(R.EVT_CTRL, R.EVT_ENABLE)
    await bus.write(R.CTRL, R.CTRL_ENABLE)
    counts = []
    evt_at = PERIOD // 2  # the event pin rises right after the edge that sampled this sample

    async def feed():
        for i, (s0, s1) in enumerate(zip(a, b, strict=True)):
            dut.pin_sample0.value = int(s0)
            dut.pin_sample1.value = int(s1)
            dut.pin_valid.value = 1
            await RisingEdge(dut.clk)  # the edge the pins are sampled on
            await Timer(1, unit="ns")
            counts.append(int(dut.sample_cnt.value))
            if i == evt_at:
                dut.evt_in.value = 1
        dut.pin_valid.value = 0
        await RisingEdge(dut.clk)
        await Timer(1, unit="ns")
        counts.append(int(dut.sample_cnt.value))

    feeder = cocotb.start_soon(feed())
    dumps = [[], []]
    while not feeder.done():
        pending = await bus.read(R.DUMP_PENDING)
        for k in range(2):
            if pending & (1 << k):
                dumps[k].extend(await read_dumps_now(bus, k))
    await ClockCycles(dut.clk, 8)
    for k in range(2):
        dumps[k].extend(await read_dumps_now(bus, k) if await bus.read(R.DUMP_PENDING) & (1 << k) else [])
    # after the edge that sampled sample i the count stands at i: its own count comes one
    # clock later, and the last sample's with the clock after the stream
    assert counts == list(range(n + 1))
    assert await bus.read(R.SAMPLE_CNT_LO) == n
    # the event is stamped with the sample the pins held at the second edge after it: two
    # clocks of synchronizer to the count, of which the pins' register takes one back
    assert await read_event(bus) == (1, evt_at + SYNC_CLOCKS)
    for k, (codes, iq) in enumerate(((a, False), (b, True))):
        expected = fast_model_on(dut, words, iq=iq).run(codes)
        assert len(expected) == 3
        assert_dumps_equal(dumps[k], expected, ignore_sample=True)
        assert await bus.read(R.ch(k, R.DUMP_MISSED)) == 0


# ---- the dump service: acknowledgment by count, the tail that names the slot ---------------
async def play_fast(bus, k_list, words, n_periods: int, seed: int) -> np.ndarray:
    """The slots of `k_list` as fast channels with the code `words`, and random samples of
    `n_periods` code periods and a little more played back to the end."""
    codes = random_samples(n_periods * PERIOD + 100, seed)
    for k in k_list:
        await set_up_fast_channel(bus, k, words)
    await play(bus, codes)
    return codes


async def burst_of(bus, k: int) -> list[int]:
    return await bus.read_words(R.ch(k, R.DUMP_BURST), R.dump_burst_words(n_sums_of(bus.dut)))


@cocotb.test()
async def ack_with_the_right_count_clears_and_a_stale_count_does_not(dut):
    bus = await start(dut)
    await play_fast(bus, [0], random_words(101), 3, seed=102)
    assert await bus.read(R.DUMP_PENDING) == 0b01
    assert (await burst_of(bus, 0))[0] == 3 and await bus.read(R.ch(0, R.DUMP_MISSED)) == 2
    for addr, count in (
        (R.dump_ack(0), 2),  # a dump that was replaced
        (R.dump_ack(0), 4),  # one still to come
        (R.dump_ack(0), 0),
        (R.dump_ack(0), 3 | (1 << 16)),  # the whole word is compared, not the tail's half
        (R.dump_ack(0), 3 | (1 << 31)),
        (R.dump_ack(1), 3),  # the right count at another slot's word
    ):
        await bus.write(addr, count)
        assert await bus.read(R.DUMP_PENDING) == 0b01, (hex(addr), hex(count))
    assert await bus.read(R.dump_ack(0)) == 0  # write-only
    assert await bus.read(R.DUMP_PENDING) == 0b01  # and reading it acknowledges nothing
    for word in (1, 0, 0xFFFF_FFFF):  # DUMP_PENDING is read-only while a bit is set too
        await bus.write(R.DUMP_PENDING, word)
        assert await bus.read(R.DUMP_PENDING) == 0b01, hex(word)
    await bus.write(R.dump_ack(0), 3)
    assert await bus.read(R.DUMP_PENDING) == 0
    # the registers keep the dump; DUMP_PENDING is read-only
    assert (await burst_of(bus, 0))[0] == 3
    await bus.write(R.DUMP_PENDING, 1)
    assert await bus.read(R.DUMP_PENDING) == 0


@cocotb.test()
async def a_dump_between_the_burst_and_the_ack_stays_pending_and_is_read_next(dut):
    bus = await start(dut)
    words, codes = random_words(103), random_samples(2 * PERIOD + 100, seed=104)
    await set_up_fast_channel(bus, 0, words)
    await load_playback(bus, codes)
    await bus.write(R.CTRL, R.CTRL_ENABLE | R.CTRL_SOURCE_PLAYBACK)
    await start_playback(bus, len(codes))
    await until_sample(dut, PERIOD + 100)
    first = await burst_of(bus, 0)  # the first dump, read whole and not acknowledged yet
    assert (first[0], first[-1]) == (1, 1)
    await until_sample(dut, 2 * PERIOD + 50)  # the second dump has landed on it
    await bus.write(R.dump_ack(0), first[0])
    assert await bus.read(R.DUMP_PENDING) == 0b01  # the count is no longer the registers'
    # the dump read first was good, and the one that came after it is read next; it counts
    # as missed, having landed while the bit was set
    expected = fast_model(dut, words).run(codes)
    assert [signed32(w) for w in first[1:-1]] == sums_of(expected[0], n_sums_of(dut))
    assert_dumps_equal(await read_dumps_now(bus, 0, last=1), expected[1:], ignore_sample=True)
    assert await bus.read(R.DUMP_PENDING) == 0
    assert await bus.read(R.ch(0, R.DUMP_MISSED)) == 1


@cocotb.test()
async def dumps_lost_between_two_read_are_the_step_of_the_count_less_one(dut):
    # dump 1 is read and acknowledged, dumps 2 and 3 land unread and dump 4 is read: the
    # count has stepped by three and two dumps are gone, the two DUMP_MISSED counted
    bus = await start(dut)
    words, codes = random_words(185), random_samples(4 * PERIOD + 100, seed=186)
    await set_up_fast_channel(bus, 0, words)
    await load_playback(bus, codes)
    await bus.write(R.CTRL, R.CTRL_ENABLE | R.CTRL_SOURCE_PLAYBACK)
    await start_playback(bus, len(codes))
    await until_sample(dut, PERIOD + 100)
    first = await read_dump(bus, 0)
    assert first.epoch == 1 and await bus.read(R.DUMP_PENDING) == 0
    await until_sample(dut, len(codes))
    await ClockCycles(dut.clk, 8)
    last = await read_dump(bus, 0)
    expected = fast_model(dut, words).run(codes)
    assert_dumps_equal([first, last], [expected[0], expected[3]], ignore_sample=True)
    assert last.epoch - first.epoch == 3
    assert await bus.read(R.ch(0, R.DUMP_MISSED)) == last.epoch - first.epoch - 1 == 2


@cocotb.test()
async def ack_of_the_last_dump_around_the_landing_of_the_next_leaves_it_pending(dut):
    # the acknowledgment of dump n written at every clock around the landing of dump n + 1.
    # Before it, the bit clears and the new dump sets it again; from the clock of the landing
    # on the count is stale (DUMP_CNT moves with the sums): the new dump stays pending and
    # is counted as missed, and at no clock is it left without its bit
    bus = await start(dut)
    words = random_words(105)
    offsets = range(-6, 7)
    codes = random_samples((len(offsets) + 2) * PERIOD, seed=106)
    await set_up_fast_channel(bus, 0, words)
    await bus.write(R.CTRL, R.CTRL_ENABLE)
    feeder = cocotb.start_soon(feed_pins(dut, codes))
    slot = dut.g[0].slot
    outcomes = []
    for n, offset in enumerate(offsets, start=1):
        await until_sample(dut, n * PERIOD + 50)
        assert (await burst_of(bus, 0))[0] == n
        missed = await bus.read(R.ch(0, R.DUMP_MISSED))
        await until_sample(dut, (n + 1) * PERIOD + offset)
        dut.bus_addr.value = R.dump_ack(0)
        dut.bus_wdata.value = n
        dut.bus_we.value = 1
        await RisingEdge(dut.clk)
        landing = int(slot.dump.value)  # as the edge that took the write saw it
        dut.bus_we.value = 0
        await ClockCycles(dut.clk, 12)
        assert await bus.read(R.DUMP_PENDING) == 0b01, offset
        assert (await burst_of(bus, 0))[0] == n + 1, offset
        outcomes.append((landing, await bus.read(R.ch(0, R.DUMP_MISSED)) - missed))
    await bus.write(R.dump_ack(0), len(offsets) + 1)  # the last one, with its own count
    assert await bus.read(R.DUMP_PENDING) == 0
    # one write met the landing itself; before it nothing was missed, from it on one dump
    assert [landing for landing, _ in outcomes].count(1) == 1, outcomes
    at = [landing for landing, _ in outcomes].index(1)
    assert 2 <= at <= len(offsets) - 3
    assert [missed for _, missed in outcomes] == [0] * at + [1] * (len(offsets) - at), outcomes
    assert not feeder.done()


@cocotb.test()
async def a_dump_on_the_clock_of_an_ack_wins(dut):
    # a master that guessed: the count of dump n + 1 written at every clock around that
    # dump's landing, dump n served before. Before the landing the count names no dump yet;
    # after it, it names the dump in the holding registers and clears its bit; on the clock
    # of the landing the count is right as well, and the dump wins: its bit stays
    bus = await start(dut)
    words = random_words(109)
    offsets = range(-6, 7)
    codes = random_samples((len(offsets) + 2) * PERIOD, seed=110)
    await set_up_fast_channel(bus, 0, words)
    await bus.write(R.CTRL, R.CTRL_ENABLE)
    feeder = cocotb.start_soon(feed_pins(dut, codes))
    slot = dut.g[0].slot
    outcomes = []
    for n, offset in enumerate(offsets, start=1):
        await until_sample(dut, n * PERIOD + 50)
        assert (await burst_of(bus, 0))[0] == n
        await bus.write(R.dump_ack(0), n)
        assert await bus.read(R.DUMP_PENDING) == 0
        await until_sample(dut, (n + 1) * PERIOD + offset)
        dut.bus_addr.value = R.dump_ack(0)
        dut.bus_wdata.value = n + 1
        dut.bus_we.value = 1
        await RisingEdge(dut.clk)
        landing = int(slot.dump.value)  # as the edge that took the write saw it
        dut.bus_we.value = 0
        await ClockCycles(dut.clk, 12)
        outcomes.append((landing, await bus.read(R.DUMP_PENDING)))
    assert [landing for landing, _ in outcomes].count(1) == 1, outcomes
    at = [landing for landing, _ in outcomes].index(1)
    assert 2 <= at <= len(offsets) - 3
    assert [pending for _, pending in outcomes] == [1] * (at + 1) + [0] * (len(offsets) - at - 1), outcomes
    assert await bus.read(R.ch(0, R.DUMP_MISSED)) == 0
    assert not feeder.done()


@cocotb.test()
async def ack_burst_serves_many_slots_and_spares_the_ones_not_read(dut):
    # one write burst over all 32 acknowledgment words, in a build of three channels: the
    # slots served get their counts; slot 1, whose count the bench has read too, stands
    # for one not served: it gets the count acknowledged last (0, none yet) and keeps its
    # dump. The words of slots the build lacks land nowhere
    bus = await start(dut)
    assert await bus.read(R.N_CHANNELS) == 3
    await play_fast(bus, [0, 1, 2], random_words(107), 2, seed=108)
    assert await bus.read(R.DUMP_PENDING) == 0b111
    counts = [(await burst_of(bus, k))[0] for k in (0, 1, 2)]
    assert counts == [2, 2, 2]
    # the words of the 29 slots this build does not have, carrying the count that would
    # clear a slot they aliased onto
    # and the same count at the 32 offsets past the last word
    for k in range(3, 64):
        await bus.write(R.dump_ack(0) + k, 2)
    assert await bus.read(R.DUMP_PENDING) == 0b111
    for k in range(32):
        await bus.write(R.dump_ack(k), 0 if k == 1 else 2)
    assert await bus.read(R.DUMP_PENDING) == 0b010
    assert (await burst_of(bus, 1))[0] == 2  # still there, to be read
    assert [d.epoch for d in await read_dumps_now(bus, 1)] == [2]
    assert await bus.read(R.DUMP_PENDING) == 0
    assert await bus.read(R.dump_ack(31) + 1) == 0  # past the last word: nothing there


@cocotb.test()
async def dump_tail_follows_the_count_past_255(dut):
    # a code of four chips at the fast step dumps every seven or eight samples
    bus = await start(dut)
    words, data, codes = random_words(111), data_words_of(dut, 0), random_samples(2400, seed=112)
    await program_channel(
        bus, 0, words, (FAST_CARR, FAST_STEP), data_words=data, code_len=R.CH_CODE_LEN_MIN
    )
    await play(bus, codes)
    m = length_model(words, data, R.CH_CODE_LEN_MIN, FAST_STEP, (0, 0, 0))
    count = m.run(codes)[-1].epoch
    assert count > 300
    burst = await burst_of(bus, 0)
    assert burst[0] == count and burst[-1] == R.dump_tail_word(0, count)
    # the counts a run cannot reach: the channel's count is set, and a few more dumps carry
    # it into the tail's top bit, and then past the tail's last value
    ch = dut.g[0].slot.ch
    seen = []
    for after in (0x8000, 0x1_0001):
        more = random_samples(20, seed=113 + len(seen))
        n_dumps = len(copy.deepcopy(m).run(more))
        assert n_dumps >= 2
        ch.epoch0.value = ch.epoch.value = m.epoch = after - n_dumps
        await play(bus, more)
        assert m.run(more)[-1].epoch == after
        burst = await burst_of(bus, 0)
        seen += [(burst[0], burst[-1])]
    assert seen == [(0x8000, 0x8000), (0x1_0001, 0x0001)]


@cocotb.test()
async def dump_tail_names_its_slot_in_every_slot(dut):
    bus = await start(dut)
    n = await bus.read(R.N_CHANNELS)
    assert n > 2
    # every slot on the same code and samples with a carrier phase of its own: the dumps
    # land together, and no two slots hold the same sums
    words, codes = random_words(109), random_samples(2 * PERIOD + 100, seed=110)
    phases = [(k * 0x1357_9BDF) & 0xFFFF_FFFF for k in range(n)]
    for k in range(n):
        await set_up_fast_channel(bus, k, words, carr_phase=phases[k])
    await play(bus, codes)
    n_sums = n_sums_of(dut)
    lasts = [sums_of(fast_model(dut, words, carr_phase=phase).run(codes)[-1], n_sums)
             for phase in phases]
    assert len({tuple(sums) for sums in lasts}) == n
    for k in range(n):
        burst = await burst_of(bus, k)
        assert burst[0] == 2 and burst[-1] == (k << 24) | 2, k
        assert [signed32(w) for w in burst[1:-1]] == lasts[k], k
        assert await bus.read(R.ch(k, R.DUMP_BLOCK_END)) == (k << 24) | 2, k
    # the reader takes each slot's dump by its own tail
    for k in (n - 1, 0, 1):
        assert (await read_dump(bus, k)).epoch == 2
    assert await bus.read(R.DUMP_PENDING) == (1 << n) - 1 - (1 << (n - 1)) - 0b11


@cocotb.test()
async def dump_cnt_restarts_at_0_with_a_soft_reset_and_the_first_dump_is_1(dut):
    bus = await start(dut)
    words = random_words(111)
    assert await burst_of(bus, 1) == [0] * (n_sums_of(dut) + 1) + [1 << 24]  # nothing yet
    await play_fast(bus, [1], words, 2, seed=112)
    assert (await burst_of(bus, 1))[0] == 2 == await bus.read(R.ch(1, R.DUMP_CNT))
    await bus.write(R.CTRL, R.CTRL_RESET)
    await ClockCycles(dut.clk, 4)
    assert await bus.read(R.ch(1, R.DUMP_CNT)) == 0 and await bus.read(R.DUMP_PENDING) == 0
    assert await bus.read(R.ch(1, R.dump_tail(n_sums_of(dut)))) == 1 << 24  # the slot, count 0
    codes = await play_fast(bus, [1], words, 1, seed=113)
    assert await bus.read(R.DUMP_PENDING) == 0b10
    # a count kept from before the reset matches nothing; the first dump after it is 1
    await bus.write(R.dump_ack(1), 2)
    assert await bus.read(R.DUMP_PENDING) == 0b10
    dumps = await read_dumps_now(bus, 1)
    assert_dumps_equal(dumps, fast_model(dut, words).run(codes), ignore_sample=True)
    assert [d.epoch for d in dumps] == [1] and await bus.read(R.DUMP_PENDING) == 0


@cocotb.test()
async def dump_clear_is_gone(dut):
    # 0x07 was DUMP_CLEAR in map 0x0400: it reads 0, and a write there clears nothing
    bus = await start(dut)
    await play_fast(bus, [0, 1], random_words(114), 1, seed=115)
    assert await bus.read(R.DUMP_PENDING) == 0b11
    await bus.write(0x07, 0xFFFF_FFFF)
    assert await bus.read(R.DUMP_PENDING) == 0b11 and await bus.read(0x07) == 0
    assert (await burst_of(bus, 0))[0] == 1


@cocotb.test()
async def slots_16_and_17_are_decoded_and_track(dut):
    # a build of 18 channels: slots 16 and 17 sit at 0x2000 and 0x2100, behind the first 16,
    # with their bits of DUMP_PENDING, their acknowledgment words and their own tails
    bus = await start(dut)
    assert await bus.read(R.N_CHANNELS) == 18
    assert [R.ch(16, 0), R.ch(17, 0), R.dump_ack(16), R.dump_ack(17)] == [0x2000, 0x2100, 0x50, 0x51]
    sats = {0: (7, 1000.0, 0), 16: (12, -2500.0, 1500), 17: (19, 3000.0, 700)}
    x = sum(signal(prn, doppler, offset, 3, seed=k) for k, (prn, doppler, offset) in sats.items())
    codes = to_sign_mag(x)
    for k, sat in sats.items():
        await set_up_channel(bus, k, *sat)
    await load_playback(bus, codes)
    await bus.write(R.CTRL, R.CTRL_ENABLE | R.CTRL_SOURCE_PLAYBACK)
    await start_playback(bus, len(codes))
    # the two codes that start inside the first period have wrapped and dumped once, at
    # samples 700 and 1500; channel 0 dumps at sample 8000
    await until_sample(dut, 4000)
    assert await bus.read(R.DUMP_PENDING) == (1 << 17) | (1 << 16)
    for k in (16, 17):
        burst = await burst_of(bus, k)
        assert (burst[0], burst[-1]) == (1, (k << 24) | 1), k
    first = {}
    for k, pending in ((16, 1 << 17), (17, 0)):
        first[k] = [await read_dump(bus, k)]
        assert await bus.read(R.DUMP_PENDING) == pending, k
    assert int(dut.sample_cnt.value) < 7000
    dumps = await collect_dumps(bus, 18)
    for k, sat in sats.items():
        expected = model(dut, *sat).run(codes)
        assert_dumps_equal(first.get(k, []) + dumps[k], expected, ignore_sample=True)
        assert len(expected) >= 2
    assert all(dumps[k] == [] for k in range(18) if k not in sats)
    # the slots this build lacks and the block behind the map's 32 read 0 and take nothing,
    # and no write there lands in a slot the build has
    assert [await bus.read(R.ch(k, R.CH_CTRL)) for k in (0, 2, 16)] == [1, 0, 1]
    n_sums = n_sums_of(dut)
    for base in (R.ch(18, 0), R.ch(31, 0), R.ch(32, 0)):
        await bus.write(base + R.CH_CTRL, 0)
        assert [await bus.read(R.ch(k, R.CH_CTRL)) for k in (0, 2, 16)] == [1, 0, 1], hex(base)
        await bus.write(base + R.CH_CTRL, 1)
        await bus.write(base + R.CH_INTEG, 5)
        for off in (R.CH_CTRL, R.CH_INTEG, R.DUMP_CNT, R.dump_tail(n_sums), R.CH_CODE_LEN):
            assert await bus.read(base + off) == 0, hex(base + off)
    assert R.ch(32, 0) == 0x3000
    assert [await bus.read(R.ch(k, R.CH_CTRL)) for k in (0, 2, 16)] == [1, 0, 1]
    assert [await bus.read(R.ch(k, R.CH_INTEG)) for k in (0, 2, 16)] == [1, 1, 1]


# ---- the integration restart, CH_CTRL bit 1 -----------------------------------------------
@cocotb.test()
async def integ_restart_bit_reads_0_and_keeps_enable_and_input(dut):
    bus = await start(dut)
    addr = R.ch(0, R.CH_CTRL)
    restart = R.CH_CTRL_INTEG_RESTART
    sequence = (  # the word written, the word read back
        (R.ch_ctrl(False, 1, restart=True), R.ch_ctrl(False, 1)),  # disabled: the input is taken
        (R.ch_ctrl(True, 1, restart=True), R.ch_ctrl(True, 1)),
        (R.ch_ctrl(True, 0, restart=True), R.ch_ctrl(True, 1)),  # enabled: the input stays
        (restart, R.ch_ctrl(False, 1)),  # a disable, by a write that found it enabled
        (restart, R.ch_ctrl(False, 0)),
        (0xFFFF_FFFE, R.ch_ctrl(False, 0)),  # an input out of range: the field alone is ignored
        (restart | R.CH_CTRL_ENABLE, R.ch_ctrl(True, 0)),
    )
    for written, back in sequence:
        await bus.write(addr, written)
        assert await bus.read(addr) == back, hex(written)
        assert await bus.read(R.ch(1, R.CH_CTRL)) == 0


async def play_again(bus, codes) -> list:
    """Another playback run of `codes`; returns channel 0's dumps of it."""
    await load_playback(bus, codes)
    await start_playback(bus, len(codes))
    return (await collect_dumps(bus, N_CHANNELS))[0]


@cocotb.test()
async def restart_written_with_a_disable_and_with_an_enable(dut):
    # two periods per dump, four runs of nearly three and a half periods, the code phase
    # running on from one to the next: each ends inside a period, the first two with one
    # whole period counted toward the next dump.
    # Between them: a disable, then an enable with the restart; the restart with a disable,
    # then a plain enable; and the restart on the running channel, which waits for the
    # period's end. The first two zero sums and count at once. The second names an input
    # the build does not have: that field is left out, and the restart is taken all the same
    bus = await start(dut)
    words = random_words(121)
    runs = [random_samples(3 * PERIOD + 900, seed=122 + i) for i in range(4)]
    m = fast_model(dut, words, integ=2)
    await set_up_fast_channel(bus, 0, words, integ=2)
    await bus.write(R.CTRL, R.CTRL_ENABLE | R.CTRL_SOURCE_PLAYBACK)
    dumps = await play_again(bus, runs[0])
    await enable_channel(bus, 0, False)
    await enable_channel(bus, 0, restart=True)
    dumps += await play_again(bus, runs[1])
    await enable_channel(bus, 0, False, input=3, restart=True)
    await enable_channel(bus, 0)
    dumps += await play_again(bus, runs[2])
    await enable_channel(bus, 0, restart=True)  # enabled before and after
    dumps += await play_again(bus, runs[3])
    plain = fast_model(dut, words, integ=2)
    expected, unrestarted = m.run(runs[0]), plain.run(runs[0])
    for codes, at_once in zip(runs[1:], (True, True, False), strict=True):
        m.enabled = not at_once
        m.restart()
        m.enabled = True
        expected += m.run(codes)
        unrestarted += plain.run(codes)
    assert [d.epoch for d in expected] == list(range(1, len(expected) + 1))
    assert len(expected) >= 5 and expected != unrestarted
    assert_dumps_equal(dumps, expected, ignore_sample=True)
    assert await bus.read(R.ch(0, R.DUMP_MISSED)) == 0


@cocotb.test()
async def restart_with_the_enable_after_a_phase_load_inside_the_code(dut):
    # a channel that has run and stopped inside a period is loaded with a code phase 23
    # chips before the code's end and enabled with the restart. Its first dump comes at the
    # first wrap, 45 samples on, and holds those samples alone; every dump after it is a
    # whole period. A channel that never ran, loaded with the same phase, gives the same sums
    bus = await start(dut)
    words = random_words(189)
    runs = [random_samples(2 * PERIOD + 900, seed=190 + i) for i in range(2)]
    phase = (0x8765_4321, 0x1357_9BDF, 4 * 1000 + 1)  # carrier, code fraction, quarter chips
    m = fast_model(dut, words)
    await set_up_fast_channel(bus, 0, words)
    await bus.write(R.CTRL, R.CTRL_ENABLE | R.CTRL_SOURCE_PLAYBACK)
    dumps = await play_again(bus, runs[0])
    await enable_channel(bus, 0, False)
    for offset, word in zip((R.CARR_PHASE, R.CODE_PHASE_FRAC, R.CODE_CHIP), phase, strict=True):
        await bus.write(R.ch(0, offset), word)
    await enable_channel(bus, 0, restart=True)
    dumps += await play_again(bus, runs[1])
    expected = m.run(runs[0])
    assert len(expected) == 2
    m.enabled = False
    m.restart()
    m.set_phase(*phase)
    m.enabled = True
    expected += m.run(runs[1])
    assert_dumps_equal(dumps, expected, ignore_sample=True)
    fresh = fast_model(dut, words)
    fresh.enabled = False
    fresh.set_phase(*phase)
    fresh.enabled = True
    alone = fresh.run(runs[1])
    assert [d.sample for d in alone] == [45, 2045, 4045]
    n = n_sums_of(dut)
    assert [sums_of(d, n) for d in dumps[2:]] == [sums_of(d, n) for d in alone]
    assert max(abs(v) for v in sums_of(dumps[2], n)) <= 3 * 45


@cocotb.test()
async def a_code_step_of_0_at_the_enable_is_left_only_through_a_disable(dut):
    # a channel enabled with a code step of 0 ends no code period. The right steps written
    # to it wait for a period's end that does not come, and so does a restart: no dump. A
    # disabled channel takes the waiting steps at once, and enabled again it runs
    bus = await start(dut)
    words, codes = random_words(193), random_samples(3 * PERIOD + 100, seed=194)
    m = fast_model(dut, words, code_step_word=0)
    await set_up_fast_channel(bus, 0, words, code_step_word=0)
    await bus.write(R.CTRL, R.CTRL_ENABLE | R.CTRL_SOURCE_PLAYBACK)
    assert await play_again(bus, codes) == [] == m.run(codes)
    await bus.write(R.ch(0, R.CARR_STEP), FAST_CARR)
    await bus.write(R.ch(0, R.CODE_STEP_HI), FAST_STEP >> 32)
    await bus.write(R.ch(0, R.CODE_STEP), FAST_STEP & 0xFFFF_FFFF)
    await enable_channel(bus, 0, restart=True)
    m.set_steps(FAST_CARR, FAST_STEP)
    m.restart()
    assert await play_again(bus, codes) == [] == m.run(codes)
    assert await bus.read(R.ch(0, R.DUMP_CNT)) == 0
    await enable_channel(bus, 0, False)
    await enable_channel(bus, 0, restart=True)
    m.enabled = False
    m.restart()
    m.enabled = True
    dumps, expected = await play_again(bus, codes), m.run(codes)
    assert len(expected) == 3
    assert_dumps_equal(dumps, expected, ignore_sample=True)


@cocotb.test()
async def restart_leaves_an_unread_dump_and_its_pending_bit(dut):
    # the README: a restart does not touch the holding registers, the pending bit or
    # DUMP_CNT. A dump is left unread, and the restart is written on the running channel,
    # with a disable and with an enable: the dump is still pending and still there, and
    # its acknowledgment clears the bit as before
    bus = await start(dut)
    await play_fast(bus, [0], random_words(151), 1, seed=152)
    burst = await burst_of(bus, 0)
    assert burst[0] == 1 and await bus.read(R.DUMP_PENDING) == 0b01
    for enable in (True, False, True):
        await enable_channel(bus, 0, enable, restart=True)
        assert await bus.read(R.DUMP_PENDING) == 0b01, enable
        assert await burst_of(bus, 0) == burst, enable
        assert await bus.read(R.ch(0, R.DUMP_CNT)) == 1, enable
    assert await bus.read(R.ch(0, R.DUMP_MISSED)) == 0
    await bus.write(R.dump_ack(0), 1)
    assert await bus.read(R.DUMP_PENDING) == 0


@cocotb.test()
async def spacing_q_written_over_the_bus_moves_the_early_and_late_taps(dut):
    # SPACING_Q written with each of its four values: 2 puts the early and late taps half
    # a chip out, 0 and 3 act as 1, and each reads back as written. A soft reset returns 1
    bus = await start(dut)
    words, codes = random_words(161), random_samples(3 * PERIOD + 100, seed=162)
    await load_playback(bus, codes)
    runs = {}
    for spacing in (2, 0, 3, 1):
        await bus.write(R.CTRL, R.CTRL_RESET)
        await ClockCycles(dut.clk, 4)
        assert await bus.read(R.ch(0, R.SPACING_Q)) == 1
        await program_channel(
            bus, 0, words, (FAST_CARR, FAST_STEP), data_words=data_words_of(dut, 0),
            spacing_q=spacing, code_len=CA_LEN,
        )  # fmt: skip
        assert await bus.read(R.ch(0, R.SPACING_Q)) == spacing
        assert await bus.read(R.ch(1, R.SPACING_Q)) == 1
        await bus.write(R.CTRL, R.CTRL_ENABLE | R.CTRL_SOURCE_PLAYBACK)
        await start_playback(bus, len(codes))
        dumps = (await collect_dumps(bus, N_CHANNELS))[0]
        m = fast_model(dut, words)
        m.spacing_q = spacing
        runs[spacing] = m.run(codes)
        assert_dumps_equal(dumps, runs[spacing], ignore_sample=True)
    assert runs[0] == runs[3] == runs[1]
    for half, quarter in zip(runs[2], runs[1], strict=True):
        assert (half.ie, half.il) != (quarter.ie, quarter.il)
        assert (half.ip, half.qp) == (quarter.ip, quarter.qp)


# a channel's read-only offsets: the tail's word stands at every offset behind the sums
CH_READ_ONLY = sorted({*R.CH_READ_ONLY, *range(R.IE, R.DUMP_BLOCK_END + 1)})


@cocotb.test()
async def read_only_words_take_no_write(dut):
    # every word the register map lists as read-only, with a run behind it that left most
    # of them nonzero: dumps pending and replaced, a latch, a sample count. Each is written
    # with its own complement, with 0 and with all ones, and all of them read as before.
    # The write-only words read 0, written or not
    bus = await start(dut)
    await bus.write(R.MEAS_PERIOD, PERIOD)
    await play_fast(bus, [0, 1], random_words(171), 3, seed=172)
    addrs = [*R.READ_ONLY, *(R.ch(k, off) for k in (0, 1) for off in CH_READ_ONLY)]
    before = [await bus.read(addr) for addr in addrs]
    assert sum(word != 0 for word in before) > 40
    assert before[addrs.index(R.DUMP_PENDING)] == 0b11
    for addr, word in zip(addrs, before, strict=True):
        for written in (word ^ 0xFFFF_FFFF, 0, 0xFFFF_FFFF):
            await bus.write(addr, written)
    assert [await bus.read(addr) for addr in addrs] == before
    write_only = [*R.WRITE_ONLY, R.dump_ack(1), R.dump_ack(R.N_SLOTS - 1)]
    write_only += [R.ch(k, off) for k in (0, 1) for off in R.CH_WRITE_ONLY]
    assert [await bus.read(addr) for addr in write_only] == [0] * len(write_only)


@cocotb.test()
async def length_change_after_a_run_then_restart_gives_whole_dumps(dut):
    # a channel that has run with one length is given another: the sums and the count of
    # periods of the first run are still there. With the restart in the write that enables
    # it, every dump of the second run is a channel's that never ran before
    bus = await start(dut)
    code_len, _ = build_of(dut)
    assert code_len == 10230
    words = np.random.default_rng(131).integers(0, 2**32, size=320, dtype=np.uint64)
    data = np.random.default_rng(132).integers(0, 2**32, size=320, dtype=np.uint64)
    first, second = 1023, 4001
    step = round(first / PERIOD * 2**34)
    a = random_samples(3 * PERIOD + 900, seed=133)
    b = random_samples(5 * round(second / first * PERIOD) + 500, seed=134)
    await program_channel(
        bus, 0, words, (FAST_CARR, step), data_words=data, integ=2, code_len=first
    )
    await bus.write(R.CTRL, R.CTRL_ENABLE | R.CTRL_SOURCE_PLAYBACK)
    dumps = await play_again(bus, a)
    assert [d.epoch for d in dumps] == [1]  # and a period counted, and 900 samples summed
    await enable_channel(bus, 0, False)
    await bus.write(R.ch(0, R.CH_CODE_LEN), second)
    await write_phase(bus, 0, (0, 0, 0))
    await enable_channel(bus, 0, restart=True)
    dumps = await play_again(bus, b)
    fresh = Channel(words, code_len=second, data_bits=data)
    fresh.set_steps(FAST_CARR, step)
    fresh.set_integ(2)
    fresh.enabled = True
    expected = [replace(d, epoch=d.epoch + 1) for d in fresh.run(b)]
    assert len(expected) == 2
    assert_dumps_equal(dumps, expected, ignore_sample=True)


@cocotb.test()
async def long_integration_starts_on_a_chosen_period_by_restart(dut):
    # a channel running at 20 periods per dump: a restart written during period 3 ends the
    # integration with that period, and the dumps after it are 20 periods apart, from the
    # start of period 4 on
    bus = await start(dut)
    words, codes = random_words(141), random_samples(44 * PERIOD + 100, seed=142)
    at = 2 * PERIOD + PERIOD // 2
    m = fast_model(dut, words, integ=20)
    await set_up_fast_channel(bus, 0, words, integ=20)
    await load_playback(bus, codes)
    await bus.write(R.CTRL, R.CTRL_ENABLE | R.CTRL_SOURCE_PLAYBACK)
    await start_playback(bus, len(codes))
    await until_sample(dut, at)
    await enable_channel(bus, 0, restart=True)
    dumps = (await collect_dumps(bus, N_CHANNELS))[0]
    expected = m.run(codes[:at])
    m.restart()
    expected += m.run(codes[at:])
    assert [round(d.sample / PERIOD) for d in expected] == [3, 23, 43]
    assert_dumps_equal(dumps, expected, ignore_sample=True)
    assert await bus.read(R.ch(0, R.DUMP_MISSED)) == 0


@cocotb.test()
async def restart_two_clocks_before_a_periods_last_sample_still_ends_that_period(dut):
    # a restart on a running channel, written at every clock near the end of a code period.
    # A write the bus carries two clocks or more before the clock that takes the period's
    # last sample ends the integration with that period; one clock before it, or on it, the
    # write ends the integration with the next period
    bus = await start(dut)
    offsets = range(1, 9)
    codes = random_samples((4 * len(offsets) + 4) * PERIOD, seed=188)
    ends = [d.sample for d in fast_model(dut, random_words(187)).run(codes)]
    await set_up_fast_channel(bus, 0, random_words(187), integ=20)
    await bus.write(R.CTRL, R.CTRL_ENABLE)
    cocotb.start_soon(feed_pins(dut, codes))
    ch = dut.g[0].slot.ch
    outcomes = {}
    for n, offset in enumerate(offsets):
        period = 4 * n + 2  # the second period or a later one of an integration of 20
        await until_sample(dut, ends[period - 1] - 1 - offset)
        dut.bus_addr.value = R.ch(0, R.CH_CTRL)
        dut.bus_wdata.value = R.ch_ctrl(True, 0, True)
        dut.bus_we.value = 1
        lead = None  # clocks from the one that takes the write to the one that takes the sample
        for clock in range(12):
            await RisingEdge(dut.clk)  # the values read below are the ones this edge saw
            dut.bus_we.value = 0
            if int(ch.wrap.value) and int(ch.v0.value):
                lead = clock
                break
        assert lead is not None, offset
        await ClockCycles(dut.clk, 20)
        ended_it = await bus.read(R.ch(0, R.DUMP_CNT)) == n + 1
        await until_sample(dut, ends[period] + 20)
        # this period's end or the next one's: one dump either way
        assert await bus.read(R.ch(0, R.DUMP_CNT)) == n + 1, offset
        assert outcomes.setdefault(lead, ended_it) == ended_it, (lead, outcomes)
    assert {0, 1, 2, 3} <= set(outcomes), outcomes
    assert all(ended_it == (lead >= 2) for lead, ended_it in outcomes.items()), outcomes
    dut._log.info(f"restart leads and whether the period ended: {sorted(outcomes.items())}")


# ---- the L1 recording and the L5 band recording through one image ------------------------
REC_PRN = 18  # GPS PRN 18 is in both recordings, on L1 C/A and on L5
REC_PILOTS = ((L5, 18), (E5A, 8))


async def recordings(dut, l1_input: int) -> None:
    """The first PB_DEPTH samples of the two recordings, the L1 one (2-bit real) on input
    `l1_input` and the L5 band one (1-bit I/Q of pyrx's samples) on the other: GPS PRN 18
    C/A in slot 0, GPS L5 PRN 18 and Galileo E5a PRN 8 in slots 1 and 2, each placed by
    pyrx's acquisition on the first 20 ms."""
    fs, f_if = REC_FS, REC_IF
    x1 = read_samples(captures_dir() / RECORDING, fs, iq=False, duration=0.020).real
    x5 = read_samples(captures_dir(PILOT_RECORDING) / PILOT_RECORDING, fs, iq=True, duration=0.020)
    acq = acquire_l1ca(x1, fs, f_if, REC_PRN)
    assert acq.detected
    chip_q, frac = start_phase(acq.code_offset, CA_CHIP_RATE * (1 + acq.doppler / L1_FREQ))
    ca, ca_data = code_bits(gps_ca(REC_PRN)), data_words_of(dut, REC_PRN)
    setups = [(l1_input, ca, ca_data, channel_steps(acq.doppler, fs, f_if), (0, frac, chip_q), CA_LEN)]
    for spec, prn in REC_PILOTS:
        acq = acquire_signal(x5, fs, 0.0, spec, prn)
        assert acq.detected
        rate = spec.chip_rate * (1 + acq.doppler / spec.carrier)
        chip_q, frac = start_phase(acq.code_offset, rate, spec.code_length)
        steps_ = nco_step(acq.doppler, fs), code_step(rate, fs)
        codes_ = code_bits(spec.code(prn)), code_bits(spec.data_code(prn))
        setups.append((1 - l1_input, *codes_, steps_, (0, frac, chip_q), None))
    streams = [to_sign_mag(x1[:PB_DEPTH]), to_iq_sign(x5[:PB_DEPTH])]
    if l1_input:
        streams.reverse()
    await track_on_inputs(dut, setups, streams, 1 << (1 - l1_input), 24_000)


@cocotb.test()
async def e1_code_period_through_the_core(dut):
    # Galileo E02 on the L1 recording, E1-C and E1-B as 8,184 entries (two per chip) and
    # CH_CODE_LEN 8,184. The 4 ms code period is two thirds of the playback memory, so the
    # block starts 1,200 samples before a code start: the second dump is a whole period, it
    # is the model's, and it holds the satellite (the model alone measures 29,038)
    fs, f_if, prn, n = REC_FS, REC_IF, 2, 8184
    path = captures_dir() / RECORDING
    acq = acquire_signal(read_samples(path, fs, iq=False, duration=0.020), fs, f_if, E1, prn)
    assert acq.detected
    first = (round(acq.code_offset * fs) - 1200) % 96_000
    block = read_samples(path, fs, iq=False, t_start=first / fs, duration=0.020)
    acq = acquire_signal(block, fs, f_if, E1, prn)
    assert acq.detected and 1190 < acq.code_offset * fs < 1210
    rate = E1.replica_rate * (1 + acq.doppler / E1.carrier)
    chip_q, frac = start_phase(acq.code_offset, rate, n)
    pilot, data = code_bits(E1.replica(prn)), code_bits(E1.data_replica(prn))
    steps_ = nco_step(f_if + acq.doppler, fs), code_step(rate, fs)
    codes = to_sign_mag(block.real[:PB_DEPTH])

    bus = await start(dut)
    assert build_of(dut) == (10230, 8)
    await program_channel(bus, 0, pilot, steps_, data_words=data, phase=(0, frac, chip_q), code_len=n)
    assert await bus.read(R.ch(0, R.CH_CODE_LEN)) == n
    await load_playback(bus, codes)
    await bus.write(R.CTRL, R.CTRL_ENABLE | R.CTRL_SOURCE_PLAYBACK)
    await start_playback(bus, PB_DEPTH)
    dumps = (await collect_dumps(bus, 1))[0]

    m = Channel(pilot, code_len=n, data_bits=data)
    m.set_steps(*steps_)
    m.set_phase(0, frac, chip_q)
    m.enabled = True
    expected = m.run(codes)
    assert len(expected) == 2 and expected[1].sample - expected[0].sample == 96_000
    assert abs(complex(expected[1].ip, expected[1].qp)) > 14_500  # half the measurement
    assert abs(complex(expected[1].ipd, expected[1].qpd)) > 14_500
    assert_dumps_equal(dumps, expected, ignore_sample=True)
    assert await bus.read(R.ch(0, R.DUMP_MISSED)) == 0


@cocotb.test()
async def recording_l1_on_input_0_l5_and_e5a_on_input_1(dut):
    await recordings(dut, l1_input=0)


@cocotb.test()
async def recording_inputs_exchanged(dut):
    await recordings(dut, l1_input=1)
