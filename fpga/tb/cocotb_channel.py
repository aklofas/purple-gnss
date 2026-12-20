"""Channel RTL against the bit-true model: every dump must match exactly."""

from dataclasses import replace

import cocotb
import numpy as np
from cocotb.triggers import ClockCycles, RisingEdge
from pyrx.acquisition import acquire_l1ca, acquire_signal
from pyrx.codes import gps_ca
from pyrx.samples import read_samples
from pyrx.signalspec import E5A, L5

from fpgamodel import regmap as R
from fpgamodel.channel import (
    Channel,
    Measurement,
    code_step,
    nco_step,
    synthetic_codes,
    synthetic_pilot_codes,
)
from fpgamodel.compare import start_phase
from fpgamodel.quantize import code_bits, to_iq_sign, to_sign_mag
from tb.support import (
    CA_LEN,
    F_IF,
    FS,
    PILOT_RECORDING,
    RECORDING,
    ChannelBench,
    assert_dumps_equal,
    captures_dir,
    channel_steps,
    data_words_of,
)

PRN = 7


def short_len(dut) -> int:
    """The length of the short random codes: 1,023 chips, or 1,024 in the build whose code
    memory is exactly that long."""
    return 1024 if int(dut.CODE_LEN.value) == 1024 else CA_LEN


def short_channel(dut, code_words, seed: int, length: int = CA_LEN, **kwargs) -> Channel:
    """The model of a channel with a code of `length` chips in the build under test: with
    `ca_data_words(seed)` as its data code where the build has one."""
    return Channel(code_words, code_len=length, data_bits=data_words_of(dut, seed), **kwargs)


async def short_bench(dut, code_words, seed: int, length: int = CA_LEN) -> ChannelBench:
    """A started bench with the code's length set and its words loaded and, in a build with
    the data code, `ca_data_words(seed)` in that code's memory. The code phase is loaded as
    zero with the length, as the core does on a CH_CODE_LEN write."""
    bench = ChannelBench(dut)
    await bench.start()
    bench.set_code_len(length)
    await bench.load_phase(0, 0, 0)
    await bench.load_code(code_words)
    data = data_words_of(dut, seed)
    if data is not None:
        await bench.load_code(data, data=True)
    return bench


def model(dut, prn=PRN, doppler=0.0, spacing_q=1, phase=(0, 0, 0)) -> Channel:
    """A GPS L1 C/A channel as the build under test runs it."""
    ch = short_channel(dut, code_bits(gps_ca(prn)), prn)
    ch.spacing_q = spacing_q
    ch.set_steps(*channel_steps(doppler))
    ch.set_phase(*phase)
    ch.enabled = True
    return ch


def model_integ(dut, n: int, **kwargs) -> Channel:
    """`model` with the integration length written before the enable."""
    ch = model(dut, **kwargs)
    ch.enabled = False
    ch.set_integ(n)
    ch.enabled = True
    return ch


async def setup(dut, prn=PRN, doppler=0.0, spacing_q=1, phase=(0, 0, 0), integ=1) -> ChannelBench:
    bench = await short_bench(dut, code_bits(gps_ca(prn)), prn)
    bench.dut.spacing_q.value = spacing_q
    bench.set_integ(integ)
    bench.set_steps(*channel_steps(doppler))
    await bench.load_phase(*phase)
    await bench.set_enable(True)
    return bench


async def run_all(bench: ChannelBench, codes, gap=0) -> None:
    await bench.load_samples(codes, gap)
    bench.stream()
    await bench.finish()


@cocotb.test()
async def aligned_clean(dut):
    doppler = 1000.0
    codes = synthetic_codes(PRN, FS, F_IF, doppler, 0, 72_000, 200.0)
    bench = await setup(dut, doppler=doppler)
    await run_all(bench, codes)
    expected = model(dut, doppler=doppler).run(codes)
    assert len(expected) >= 2 and expected[1].ip > 2 * 24_000
    assert_dumps_equal(bench.dumps, expected)


@cocotb.test()
async def doppler_and_noise(dut):
    doppler = -2345.6
    from pyrx.synth import synth_l1ca
    x = synth_l1ca(PRN, FS, F_IF, doppler, 5000, 24_000 * 50, 40.0, iq=False, data_bits=True)
    codes = to_sign_mag(x.real)
    bench = await setup(dut, doppler=doppler)
    await run_all(bench, codes)
    assert_dumps_equal(bench.dumps, model(dut, doppler=doppler).run(codes))


@cocotb.test()
async def valid_gaps_do_not_change_dumps(dut):
    doppler = 750.0
    codes = synthetic_codes(PRN, FS, F_IF, doppler, 0, 60_000, 45.0)
    bench = await setup(dut, doppler=doppler)
    await run_all(bench, codes, gap=3)
    assert_dumps_equal(bench.dumps, model(dut, doppler=doppler).run(codes))


@cocotb.test()
async def step_update_one_sample_before_dump(dut):
    doppler, new_doppler = 1000.0, 4000.0
    codes = synthetic_codes(PRN, FS, F_IF, doppler, 0, 72_000, 200.0)
    ref = model(dut, doppler=doppler)
    ref_dumps = ref.run(codes)
    k_wrap = ref_dumps[1].sample - 1  # index of the sample that completes period 2
    bench = await setup(dut, doppler=doppler)
    await bench.load_samples(codes)
    bench.stream()
    await bench.pause_at(k_wrap)
    bench.set_steps(*channel_steps(new_doppler))
    bench.resume()
    await bench.finish()
    m = model(dut, doppler=doppler)
    expected = m.run(codes[:k_wrap])
    m.set_steps(*channel_steps(new_doppler))
    expected += m.run(codes[k_wrap:])
    assert expected[:2] == ref_dumps[:2] and expected[2] != ref_dumps[2]
    assert_dumps_equal(bench.dumps, expected)


@cocotb.test()
async def integ_20_dumps_match_model(dut):
    doppler = 1000.0
    codes = synthetic_codes(PRN, FS, F_IF, doppler, 0, 24_000 * 45, 45.0)
    bench = await setup(dut, doppler=doppler, integ=20)
    await run_all(bench, codes)
    expected = model_integ(dut, 20, doppler=doppler).run(codes)
    assert [d.epoch for d in expected] == [1, 2]  # epochs count dumps, not code periods
    assert_dumps_equal(bench.dumps, expected)


@cocotb.test()
async def integ_0_acts_as_1_and_above_20_as_20(dut):
    doppler = 1000.0
    codes = synthetic_codes(PRN, FS, F_IF, doppler, 0, 24_000 * 23, 45.0)
    bench = await setup(dut, doppler=doppler, integ=0)
    await bench.load_samples(codes)
    bench.stream()
    await bench.pause_at(24_000 * 2 + 100)  # two dumps of one period each
    await bench.set_enable(False)
    bench.set_integ(31)
    await bench.set_enable(True)
    bench.resume()
    await bench.finish()
    m = model(dut, doppler=doppler)
    expected = m.run(codes[: 24_000 * 2 + 100])
    m.enabled = False
    m.set_integ(31)
    m.enabled = True
    expected += m.run(codes[24_000 * 2 + 100 :])
    lengths = np.diff([0] + [d.sample for d in expected])
    assert len(expected) == 3 and lengths[1] < 24_010 and lengths[2] > 20 * 23_990
    assert_dumps_equal(bench.dumps, expected)


@cocotb.test()
async def integ_change_applies_at_next_dump(dut):
    # written while enabled, a new length waits for the dump: the one in flight keeps the
    # old length
    doppler = 1000.0
    codes = synthetic_codes(PRN, FS, F_IF, doppler, 0, 24_000 * 9, 45.0)
    k = 24_000 + 100  # just after the first dump
    bench = await setup(dut, doppler=doppler)
    await bench.load_samples(codes)
    bench.stream()
    await bench.pause_at(k)
    bench.set_integ(3)
    bench.resume()
    await bench.finish()
    m = model(dut, doppler=doppler)
    expected = m.run(codes[:k])
    m.set_integ(3)
    expected += m.run(codes[k:])
    lengths = np.diff([d.sample for d in expected])
    assert len(expected) == 4 and lengths[0] < 24_010 and (lengths[1:] > 3 * 23_990).all()
    assert_dumps_equal(bench.dumps, expected)


@cocotb.test()
async def started_flags_the_first_accepted_sample_of_each_enable(dut):
    doppler = 1000.0
    codes = synthetic_codes(PRN, FS, F_IF, doppler, 0, 72_000, 45.0)
    bench = await short_bench(dut, code_bits(gps_ca(PRN)), PRN)
    bench.set_steps(*channel_steps(doppler))
    await bench.load_samples(codes)
    bench.stream()
    assert bench.started() == (0, 0)  # samples pass a disabled channel unflagged
    await bench.pause_at(5000)
    dut.enable.value = 1
    bench.resume()
    await bench.pause_at(30_000)
    # the eight-clock guard, then the first sample the channel takes (as the dumps show in
    # enable_right_after_phase_load)
    assert bench.started() == (1, 5008)
    dut.enable.value = 0
    bench.resume()
    await bench.pause_at(40_000)
    dut.enable.value = 1
    bench.resume()
    await bench.finish()
    assert bench.started() == (2, 40_008)
    m = model(dut, doppler=doppler)
    expected = m.run(codes[5008:30_000])
    m.enabled = False
    m.enabled = True
    expected += m.run(codes[40_008:])
    shifted = [
        replace(d, sample=d.sample + (5008 if d.sample <= 24_992 else 15_016))
        for d in expected
    ]
    assert_dumps_equal(bench.dumps, shifted)


@cocotb.test()
async def accumulator_wrap(dut):
    bench = await short_bench(dut, np.zeros(32, dtype=np.uint32), 0)
    code_step = round(4092 / 100_000 * 2**32)
    bench.set_steps(0, code_step)
    await bench.load_phase(0, 0, 0)
    await bench.set_enable(True)
    codes = np.full(120_000, 0b01, dtype=np.uint8)
    await run_all(bench, codes)
    m = short_channel(dut, np.zeros(32, dtype=np.uint32), 0, acc_w=20)
    m.set_steps(0, code_step)
    m.enabled = True
    expected = m.run(codes)
    assert expected[0].ip == 6 * expected[0].sample - 2**20
    assert_dumps_equal(bench.dumps, expected)


@cocotb.test()
async def disable_mid_period_then_resume(dut):
    doppler = 1000.0
    codes = synthetic_codes(PRN, FS, F_IF, doppler, 0, 72_000, 45.0)
    k, skipped = 30_000, 1000
    bench = await setup(dut, doppler=doppler)
    await bench.load_samples(codes)
    bench.stream()
    await bench.pause_at(k)
    await bench.set_enable(False)
    bench.resume()
    await bench.pause_at(k + skipped)
    await bench.set_enable(True)
    bench.resume()
    await bench.finish()
    m = model(dut, doppler=doppler)
    expected = m.run(codes[:k]) + m.run(codes[k + skipped :])
    for d in bench.dumps:
        assert d.sample < k or d.sample > k + skipped
    assert_dumps_equal(bench.dumps, expected, ignore_sample=True)
    assert [d.sample for d in bench.dumps] == [
        d.sample if d.sample <= k else d.sample + skipped for d in expected
    ]


@cocotb.test()
async def load_phase_ignored_while_enabled(dut):
    doppler = 1000.0
    codes = synthetic_codes(PRN, FS, F_IF, doppler, 0, 48_000, 200.0)
    bench = await setup(dut, doppler=doppler)
    await bench.load_samples(codes)
    bench.stream()
    await bench.pause_at(10_000)
    dut.carr_phase_in.value = 0x12345678
    dut.code_frac_in.value = 0x9ABCDEF0
    dut.chip_q_in.value = 2000
    dut.load_phase.value = 1
    bench.resume()
    await bench.pause_at(10_010)
    dut.load_phase.value = 0
    bench.resume()
    await bench.finish()
    assert_dumps_equal(bench.dumps, model(dut, doppler=doppler).run(codes))


@cocotb.test()
async def spacing_q_half_chip(dut):
    doppler = 1000.0
    codes = synthetic_codes(PRN, FS, F_IF, doppler, 0, 60_000, 200.0)
    bench = await setup(dut, doppler=doppler, spacing_q=2)
    await run_all(bench, codes)
    expected = model(dut, doppler=doppler, spacing_q=2).run(codes)
    assert expected[1].ie < 0.6 * expected[1].ip
    assert_dumps_equal(bench.dumps, expected)


@cocotb.test()
async def recording_200ms(dut):
    x = read_samples(captures_dir() / RECORDING, FS, iq=False, duration=0.2).real
    results = [acquire_l1ca(x[: round(FS * 0.01)], FS, F_IF, prn) for prn in range(1, 33)]
    best = max(results, key=lambda a: a.cn0 if a.detected else -1.0)
    assert best.detected
    chip_q, frac = start_phase(best.code_offset, 1.023e6 * (1 + best.doppler / 1575.42e6))
    codes = to_sign_mag(x)
    bench = await setup(dut, prn=best.prn, doppler=best.doppler, phase=(0, frac, chip_q))
    await run_all(bench, codes)
    expected = model(dut, prn=best.prn, doppler=best.doppler, phase=(0, frac, chip_q)).run(codes)
    assert len(expected) >= 199
    assert_dumps_equal(bench.dumps, expected)


@cocotb.test()
async def recording_200ms_integ_20(dut):
    x = read_samples(captures_dir() / RECORDING, FS, iq=False, duration=0.2).real
    results = [acquire_l1ca(x[: round(FS * 0.01)], FS, F_IF, prn) for prn in range(1, 33)]
    best = max(results, key=lambda a: a.cn0 if a.detected else -1.0)
    assert best.detected
    chip_q, frac = start_phase(best.code_offset, 1.023e6 * (1 + best.doppler / 1575.42e6))
    codes = to_sign_mag(x)
    bench = await setup(dut, prn=best.prn, doppler=best.doppler, phase=(0, frac, chip_q), integ=20)
    await run_all(bench, codes)
    expected = model_integ(dut, 20, prn=best.prn, doppler=best.doppler, phase=(0, frac, chip_q)).run(codes)
    assert len(expected) == 10  # the sums span data-bit edges wherever they fall
    assert_dumps_equal(bench.dumps, expected)


@cocotb.test()
async def enable_right_after_phase_load(dut):
    # samples keep streaming while the channel is disabled; a phase load and an enable in
    # consecutive clocks must not start on stale neighbor chips: the channel starts a few
    # clocks later and from then on matches the model run from the first consumed sample
    doppler, chip_q0 = 1000.0, 2000
    codes = synthetic_codes(PRN, FS, F_IF, doppler, 0, 72_000, 45.0)
    bench = await short_bench(dut, code_bits(gps_ca(PRN)), PRN)
    bench.set_steps(*channel_steps(doppler))
    await bench.load_samples(codes)
    bench.stream()
    await bench.pause_at(5000)
    dut.chip_q_in.value = chip_q0
    dut.load_phase.value = 1
    bench.resume()
    await cocotb.triggers.RisingEdge(dut.clk)
    dut.load_phase.value = 0
    dut.enable.value = 1  # no wait for the chip-neighbor refresh
    await bench.finish()
    assert len(bench.dumps) >= 2
    probe = model(dut, doppler=doppler, phase=(0, 0, chip_q0))
    s1 = probe.run(codes)[0].sample  # samples from the start to the first wrap: NCO only
    k0 = bench.dumps[0].sample - s1
    assert k0 == 5009, k0  # the eight-clock guard, then the first sample it accepts
    expected = model(dut, doppler=doppler, phase=(0, 0, chip_q0)).run(codes[k0:])
    shifted = [replace(d, sample=d.sample + k0) for d in expected]
    assert_dumps_equal(bench.dumps, shifted)


def _latch_of(m: Measurement) -> tuple[int, int, int, int]:
    return (m.carr_phase, m.code_frac, m.chip_q, m.epoch)


@cocotb.test()
async def measurement_latch_at_load_guard_and_wrap(dut):
    # the latch holds the channel's state before the strobed sample: a disabled channel
    # gives its loaded phase (a strobe in the load's own clock still sees the old one), the
    # enable guard gives the same frozen state, the wrap sample the state before the wrap,
    # and the sample after it the wrapped index with the new epoch
    doppler, phase = 1000.0, (0x1234_5678, 0x9ABC_DEF0, 2000)
    phase2 = (0x0F0F_0F0F, 0x1357_9BDF, 2600)  # loaded before enable: the guard strobe's tell
    codes = synthetic_codes(PRN, FS, F_IF, doppler, 0, 72_000, 45.0)
    bench = await short_bench(dut, code_bits(gps_ca(PRN)), PRN)
    bench.set_steps(*channel_steps(doppler))
    await bench.load_samples(codes)
    bench.stream()
    m = short_channel(dut, code_bits(gps_ca(PRN)), PRN)
    m.set_steps(*channel_steps(doppler))

    dut.carr_phase_in.value, dut.code_frac_in.value, dut.chip_q_in.value = phase
    dut.load_phase.value = 1
    await bench.strobe()  # the load lands on this edge: the latch still sees the reset state
    dut.load_phase.value = 0
    assert await bench.latched() == (0, 0, 0, 0)
    await bench.strobe()
    m.set_phase(*phase)
    assert await bench.latched() == _latch_of(m.measurement())
    await bench.load_phase(*phase2)
    m.set_phase(*phase2)

    await bench.pause_at(5000)
    bench.resume()
    await cocotb.triggers.RisingEdge(dut.clk)  # sample 5000 goes in, the channel disabled
    dut.enable.value = 1  # the same timing as enable_right_after_phase_load
    await cocotb.triggers.ClockCycles(dut.clk, 3)  # inside the eight-clock guard
    await bench.strobe()
    assert await bench.latched() == _latch_of(m.measurement())
    await cocotb.triggers.ClockCycles(dut.clk, 10)  # the guard runs out

    m.enabled = True
    probe = short_channel(dut, code_bits(gps_ca(PRN)), PRN)
    probe.set_steps(*channel_steps(doppler))
    probe.set_phase(*phase2)
    probe.enabled = True
    k0 = 5009  # the first sample the channel accepts (enable_right_after_phase_load)
    wraps = [k0 + d.sample - 1 for d in probe.run(codes[k0:])[:2]]  # the samples that wrap
    for k in (wraps[0], wraps[0] + 1, wraps[1] + 1):
        await bench.strobe_with_sample(k)
        m.run(codes[k0 + m.sample_count : k])  # up to the strobed sample
        assert await bench.latched() == _latch_of(m.measurement()), k
    assert m.epoch == 2
    await bench.finish()


async def _random_code_high_rate(dut, code_len: int) -> None:
    # a random code at a quarter chip per sample less one percent (a quarter-chip boundary on
    # 99 % of the samples) and half-chip spacing
    rng = np.random.default_rng(code_len)
    words = rng.integers(0, 2**32, size=32, dtype=np.uint64)
    codes = rng.integers(0, 4, size=60_000, dtype=np.uint8)
    carr_step, code_step = round(0.3 * 2**32), round(0.99 * 2**32)
    bench = await short_bench(dut, words, 0, code_len)
    dut.spacing_q.value = 2
    bench.set_steps(carr_step, code_step)
    await bench.load_phase(0, 0, 0)
    await bench.set_enable(True)
    await run_all(bench, codes)
    m = short_channel(dut, words, 0, code_len)
    m.spacing_q = 2
    m.set_steps(carr_step, code_step)
    m.enabled = True
    expected = m.run(codes)
    assert len(expected) >= 14
    assert_dumps_equal(bench.dumps, expected)


@cocotb.test()
async def random_code_high_rate_half_chip(dut):
    await _random_code_high_rate(dut, 1023)


@cocotb.test()
async def random_code_high_rate_half_chip_1024(dut):
    # built with CODE_LEN = 1024
    await _random_code_high_rate(dut, 1024)


JUST_UNDER_A_CHIP = 2**34 - 1  # the chip index advances on every sample but one in 2^34
L5_AT_38_4_MSPS = code_step(10.23e6, 38.4e6)  # 0.266 chips per sample
L5_AT_24_MSPS = code_step(10.23e6, 24e6)  # 0.426 chips per sample
CARR_STEP = round(0.3 * 2**32)


def _random_code(dut) -> np.ndarray:
    return np.random.default_rng(short_len(dut)).integers(0, 2**32, size=32, dtype=np.uint64)


def _random_code_model(dut, step: int, spacing_q: int, phase=(0, 0, 0)) -> Channel:
    m = short_channel(dut, _random_code(dut), 0, short_len(dut))
    m.spacing_q = spacing_q
    m.set_steps(CARR_STEP, step)
    m.set_phase(*phase)
    m.enabled = True
    return m


async def _high_code_rate(dut, step: int, n: int, gaps=(0,)) -> None:
    # a random code and random samples at both tap spacings: the RTL's dumps are the model's
    # (1,024 chips in the build with CODE_LEN = 1024)
    codes = np.random.default_rng(step % 1000).integers(0, 4, size=n, dtype=np.uint8)
    bench = await short_bench(dut, _random_code(dut), 0, short_len(dut))
    for spacing_q in (1, 2):
        for gap in gaps:
            await bench.restart()
            dut.spacing_q.value = spacing_q
            bench.set_steps(CARR_STEP, step)
            await bench.load_phase(0, 0, 0)
            await bench.set_enable(True)
            await run_all(bench, codes, gap)
            expected = _random_code_model(dut, step, spacing_q).run(codes)
            assert len(expected) >= 3
            assert_dumps_equal(bench.dumps, expected)


@cocotb.test()
async def code_step_just_under_one_chip_per_sample(dut):
    await _high_code_rate(dut, JUST_UNDER_A_CHIP, 6000)


@cocotb.test()
async def l5_ratio_at_38_4_msps(dut):
    await _high_code_rate(dut, L5_AT_38_4_MSPS, 16_000)


@cocotb.test()
async def l5_ratio_at_24_msps(dut):
    await _high_code_rate(dut, L5_AT_24_MSPS, 10_000)


@cocotb.test()
async def l5_ratio_with_valid_gaps(dut):
    await _high_code_rate(dut, L5_AT_24_MSPS, 10_000, gaps=(1, 3))


@cocotb.test()
async def enable_right_after_phase_load_at_high_code_rates(dut):
    # the phase lands two chips before the code's end and the enable follows on the next
    # clock: the first samples after the guard already advance the chip index across the
    # end of the code, and every tap must hold the right chip
    codes = np.random.default_rng(5).integers(0, 4, size=14_000, dtype=np.uint8)
    phase = (0x1234_5678, 0xF000_0000, 4 * (short_len(dut) - 2) + 3)
    bench = await short_bench(dut, _random_code(dut), 0, short_len(dut))
    for step in (JUST_UNDER_A_CHIP, L5_AT_24_MSPS):
        await bench.restart()
        dut.spacing_q.value = 2
        bench.set_steps(CARR_STEP, step)
        await bench.load_samples(codes)
        bench.stream()
        await bench.pause_at(5000)
        dut.carr_phase_in.value, dut.code_frac_in.value, dut.chip_q_in.value = phase
        dut.load_phase.value = 1
        bench.resume()
        await cocotb.triggers.RisingEdge(dut.clk)
        dut.load_phase.value = 0
        dut.enable.value = 1  # no wait for the chips around the new phase
        await bench.finish()
        k0 = bench.started()[1]
        assert k0 == 5009, k0  # the eight-clock guard, then the first sample it accepts
        expected = _random_code_model(dut, step, 2, phase).run(codes[k0:])
        assert len(expected) >= 3
        shifted = [replace(d, sample=d.sample + k0) for d in expected]
        assert_dumps_equal(bench.dumps, shifted)


@cocotb.test()
async def measurement_latch_at_l5_ratio(dut):
    # the latch splits the code phase as the register map does: the quarter-chip index (chip
    # index and the top two fraction bits) and the low 32 fraction bits; strobes on the
    # sample that ends a code period, the one after it and a later one
    codes = np.random.default_rng(6).integers(0, 4, size=16_000, dtype=np.uint8)
    phase = (0x0F0F_0F0F, 0x1357_9BDF, 2601)
    bench = await short_bench(dut, _random_code(dut), 0, short_len(dut))
    dut.spacing_q.value = 1
    bench.set_steps(CARR_STEP, L5_AT_38_4_MSPS)
    await bench.load_phase(*phase)
    await bench.set_enable(True)
    await bench.load_samples(codes)
    bench.stream()
    wrap = _random_code_model(dut, L5_AT_38_4_MSPS, 1, phase).run(codes)[0].sample - 1
    m = _random_code_model(dut, L5_AT_38_4_MSPS, 1, phase)
    for k in (wrap, wrap + 1, wrap + 1001):
        await bench.strobe_with_sample(k)
        m.run(codes[m.sample_count : k])  # up to the strobed sample
        assert await bench.latched() == _latch_of(m.measurement()), k
    assert m.epoch == 1 and m.chip_q != 0
    await bench.finish()


@cocotb.test()
async def code_len_1024_dumps(dut):
    # built with CODE_LEN = 1024: the quarter-chip count 4096 needs one more bit than the index
    bench = ChannelBench(dut)
    await bench.start()
    await bench.load_code(np.zeros(32, dtype=np.uint32))
    code_step = round(4096 / 20_000 * 2**32)  # one period per 20 000 samples
    bench.set_steps(0, code_step)
    await bench.load_phase(0, 0, 0)
    await bench.set_enable(True)
    codes = np.full(50_000, 0b01, dtype=np.uint8)
    await run_all(bench, codes)
    m = Channel(np.zeros(32, dtype=np.uint32), code_len=1024)
    m.set_steps(0, code_step)
    m.enabled = True
    expected = m.run(codes)
    assert len(expected) == 2
    assert_dumps_equal(bench.dumps, expected)


@cocotb.test()
async def disable_for_one_and_two_clocks(dut):
    # a disable of a clock or two drops that sample and the eight that follow (the enable
    # guard), nothing else: the dumps equal the model with exactly those samples removed
    doppler = 1000.0
    codes = synthetic_codes(PRN, FS, F_IF, doppler, 0, 72_000, 45.0)
    bench = await setup(dut, doppler=doppler)
    await bench.load_samples(codes)
    bench.stream()
    gaps = ((20_000, 1), (40_000, 2))
    for k, low_clocks in gaps:
        await bench.pause_at(k)
        dut.enable.value = 0
        bench.resume()  # sample k goes in on the next edge with enable low
        await cocotb.triggers.ClockCycles(dut.clk, low_clocks)
        dut.enable.value = 1  # exactly low_clocks edges, each with a valid sample
    await bench.finish()
    skipped = [(k, low_clocks + 8) for k, low_clocks in gaps]
    kept = np.concatenate([codes[:20_000], codes[20_000 + skipped[0][1] : 40_000],
                           codes[40_000 + skipped[1][1] :]])
    expected = model(dut, doppler=doppler).run(kept)
    assert_dumps_equal(bench.dumps, expected, ignore_sample=True)
    assert len(bench.dumps) >= 2


# ---- 1-bit I/Q samples and the data code ----------------------------------------------


@cocotb.test()
async def iq_samples_in_an_l1_build(dut):
    # the sample format does not depend on the build: a channel without a data code takes
    # complex samples into its six sums, and its data sums read zero
    from pyrx.synth import synth_l1ca

    doppler = 1000.0
    x = synth_l1ca(PRN, FS, F_IF, doppler, 0, 72_000, 45.0, iq=True)
    codes = to_iq_sign(x)
    bench = await setup(dut, doppler=doppler)
    dut.sample_iq.value = 1
    await run_all(bench, codes)
    m = model(dut, doppler=doppler)
    m.sample_iq = True
    expected = m.run(codes)
    assert len(expected) >= 2 and abs(complex(expected[1].ip, expected[1].qp)) > 1500
    assert expected != model(dut, doppler=doppler).run(codes)  # not what the real format gives
    assert all((d.ipd, d.qpd) == (0, 0) for d in bench.dumps)
    assert_dumps_equal(bench.dumps, expected)


def pilot_steps(spec, doppler: float) -> tuple[int, int]:
    """(carrier step, code step) of a pilot signal at zero IF."""
    return nco_step(doppler, FS), code_step(spec.chip_rate * (1 + doppler / spec.carrier), FS)


def pilot_model(spec, prn, doppler=0.0, phase=(0, 0, 0)) -> Channel:
    ch = Channel(
        code_bits(spec.code(prn)),
        code_len=spec.code_length,
        data_bits=code_bits(spec.data_code(prn)),
    )
    ch.sample_iq = True
    ch.set_steps(*pilot_steps(spec, doppler))
    ch.set_phase(*phase)
    ch.enabled = True
    return ch


async def pilot_setup(dut, spec, prn, doppler=0.0, phase=(0, 0, 0)) -> ChannelBench:
    bench = ChannelBench(dut)
    await bench.start()
    await bench.load_code(code_bits(spec.code(prn)))
    await bench.load_code(code_bits(spec.data_code(prn)), data=True)
    dut.sample_iq.value = 1
    bench.set_steps(*pilot_steps(spec, doppler))
    await bench.load_phase(*phase)
    await bench.set_enable(True)
    return bench


@cocotb.test()
async def pilot_and_data_dumps_match_model(dut):
    doppler = 1500.0
    codes = synthetic_pilot_codes(L5, 18, FS, doppler, 0, 24_000 * 30, 45.0)
    bench = await pilot_setup(dut, L5, 18, doppler)
    await run_all(bench, codes)
    expected = pilot_model(L5, 18, doppler).run(codes)
    assert len(expected) >= 29
    # both components are there: over the dumps the data prompt is as large as the pilot's
    pilot = sum(abs(complex(d.ip, d.qp)) for d in expected)
    data = sum(abs(complex(d.ipd, d.qpd)) for d in expected)
    assert pilot > 29 * 1500 and 0.8 * pilot < data < 1.25 * pilot
    assert_dumps_equal(bench.dumps, expected)


def _random_pilot_codes(seed: int) -> tuple[np.ndarray, np.ndarray]:
    words = np.random.default_rng(seed).integers(0, 2**32, size=(2, 320), dtype=np.uint64)
    return words[0], words[1]


def _random_pilot_model(seed: int, step: int, phase=(0, 0, 0), iq=True, spacing_q=1) -> Channel:
    pilot, data = _random_pilot_codes(seed)
    m = Channel(pilot, code_len=10230, data_bits=data)
    m.sample_iq = iq
    m.spacing_q = spacing_q
    m.set_steps(CARR_STEP, step)
    m.set_phase(*phase)
    m.enabled = True
    return m


async def _random_pilot_bench(dut, seed: int) -> ChannelBench:
    pilot, data = _random_pilot_codes(seed)
    bench = ChannelBench(dut)
    await bench.start()
    await bench.load_code(pilot)
    await bench.load_code(data, data=True)
    return bench


@cocotb.test()
async def data_chip_at_one_chip_per_sample_across_the_wrap(dut):
    # the chip index advances on every sample but one in 2^34, through the end of a code
    # that is not a whole number of 32-chip words: the data sum uses the chip at the index
    # on every sample, as the pilot's prompt does
    codes = np.random.default_rng(11).integers(0, 4, size=3 * 10_230 + 500, dtype=np.uint8)
    phase = (0, 0x8000_0000, 4 * 10_200)  # the first wrap comes 30 samples in
    bench = await _random_pilot_bench(dut, seed=12)
    dut.sample_iq.value = 1
    bench.set_steps(CARR_STEP, JUST_UNDER_A_CHIP)
    await bench.load_phase(*phase)
    await bench.set_enable(True)
    await run_all(bench, codes)
    expected = _random_pilot_model(12, JUST_UNDER_A_CHIP, phase).run(codes)
    assert len(expected) == 4 and expected[0].sample == 30
    assert_dumps_equal(bench.dumps, expected)


@cocotb.test()
async def enable_right_after_phase_load_with_data_code(dut):
    # the phase lands at the code's first chip, its last and one in the middle, and the
    # enable follows on the next clock: the first samples after the guard already use the
    # data chip at the new index, also where the index then passes the code's end
    codes = np.random.default_rng(13).integers(0, 4, size=32_000, dtype=np.uint8)
    bench = await _random_pilot_bench(dut, seed=14)
    for step in (JUST_UNDER_A_CHIP, L5_AT_24_MSPS):
        for chip in (0, 10_229, 5000):
            phase = (0x1234_5678, 0xF000_0000, 4 * chip + 3)
            await bench.restart()
            dut.sample_iq.value = 1
            dut.spacing_q.value = 2
            bench.set_steps(CARR_STEP, step)
            await bench.load_samples(codes)
            bench.stream()
            await bench.pause_at(5000)
            dut.carr_phase_in.value, dut.code_frac_in.value, dut.chip_q_in.value = phase
            dut.load_phase.value = 1
            bench.resume()
            await cocotb.triggers.RisingEdge(dut.clk)
            dut.load_phase.value = 0
            dut.enable.value = 1  # no wait for the chips around the new phase
            await bench.finish()
            k0 = bench.started()[1]
            assert k0 == 5009, k0  # the eight-clock guard, then the first sample it accepts
            expected = _random_pilot_model(14, step, phase, spacing_q=2).run(codes[k0:])
            assert len(expected) >= 1, (step, chip)
            shifted = [replace(d, sample=d.sample + k0) for d in expected]
            assert_dumps_equal(bench.dumps, shifted)


@cocotb.test()
async def real_samples_in_a_pilot_build(dut):
    # the build's code length and data code do not depend on the sample format: 2-bit real
    # samples go into all eight sums
    codes = np.random.default_rng(15).integers(0, 4, size=60_000, dtype=np.uint8)
    bench = await _random_pilot_bench(dut, seed=16)
    bench.set_steps(CARR_STEP, L5_AT_24_MSPS)
    await bench.load_phase(0, 0, 0)
    await bench.set_enable(True)
    await run_all(bench, codes)
    expected = _random_pilot_model(16, L5_AT_24_MSPS, iq=False).run(codes)
    assert len(expected) == 2 and all((d.ipd, d.qpd) != (0, 0) for d in expected)
    assert expected != _random_pilot_model(16, L5_AT_24_MSPS, iq=True).run(codes)
    assert_dumps_equal(bench.dumps, expected)


@cocotb.test()
async def pilot_gaps_two_periods_per_dump_and_a_disable(dut):
    # what the L1 cases cover without data sums: idle clocks between samples, more than one
    # code period per dump, and a disable in mid-period that drops samples; the eight sums
    # stay the model's
    codes = np.random.default_rng(17).integers(0, 4, size=6 * 10_230, dtype=np.uint8)
    k, skipped = 25_000, 1000
    bench = await _random_pilot_bench(dut, seed=18)
    dut.sample_iq.value = 1
    bench.set_integ(2)
    bench.set_steps(CARR_STEP, JUST_UNDER_A_CHIP)
    await bench.load_phase(0, 0, 0)
    await bench.set_enable(True)
    await bench.load_samples(codes, gap=2)
    bench.stream()
    await bench.pause_at(k)
    await bench.set_enable(False)
    bench.resume()
    await bench.pause_at(k + skipped)
    await bench.set_enable(True)
    bench.resume()
    await bench.finish()
    m = _random_pilot_model(18, JUST_UNDER_A_CHIP)
    m.enabled = False
    m.set_integ(2)
    m.enabled = True
    expected = m.run(codes[:k]) + m.run(codes[k + skipped :])
    assert len(expected) == 2 and all((d.ipd, d.qpd) != (0, 0) for d in expected)
    assert_dumps_equal(bench.dumps, expected, ignore_sample=True)


async def _pilot_recording(dut, spec, prn: int, seconds: float) -> None:
    # pyrx's samples of the recording as 1-bit I/Q codes, the NCOs fixed where the
    # acquisition found the satellite: every dump's eight sums are the model's
    x = read_samples(captures_dir(PILOT_RECORDING) / PILOT_RECORDING, FS, iq=True, duration=seconds)
    acq = acquire_signal(x[: round(FS * 0.020)], FS, 0.0, spec, prn)
    assert acq.detected
    chip_rate = spec.chip_rate * (1 + acq.doppler / spec.carrier)
    chip_q, frac = start_phase(acq.code_offset, chip_rate, spec.code_length)
    codes = to_iq_sign(x)
    bench = await pilot_setup(dut, spec, prn, acq.doppler, phase=(0, frac, chip_q))
    await run_all(bench, codes)
    expected = pilot_model(spec, prn, acq.doppler, phase=(0, frac, chip_q)).run(codes)
    assert len(expected) >= round(seconds * 1000) - 1
    pilot = sum(abs(complex(d.ip, d.qp)) for d in expected)
    data = sum(abs(complex(d.ipd, d.qpd)) for d in expected)
    assert data > 0.5 * pilot > 0  # the satellite's data component is in the data sums
    assert_dumps_equal(bench.dumps, expected)


@cocotb.test()
async def recording_l5_100ms(dut):
    await _pilot_recording(dut, L5, 18, 0.1)


@cocotb.test()
async def recording_e5a_100ms(dut):
    await _pilot_recording(dut, E5A, 8, 0.1)


# ---- a code shorter than its memory: the length at run time, in the build with ---------
# ---- 10,230-chip memories and the data code -------------------------------------------
MIN_LENGTH = R.CH_CODE_LEN_MIN  # chips: the shortest code the core lets a channel have


def _length_model(seed: int, length: int, step: int, phase=(0, 0, 0), spacing_q=1) -> Channel:
    """The model of a `length`-chip code: the first chips of the random memories."""
    pilot, data = _random_pilot_codes(seed)
    m = Channel(pilot, code_len=length, data_bits=data)
    m.sample_iq = True
    m.spacing_q = spacing_q
    m.set_steps(CARR_STEP, step)
    m.set_phase(*phase)
    m.enabled = True
    return m


async def _length_run(bench, seed, length, step, phase, codes, spacing_q=1, gap=0) -> list:
    """Reset, set the length, load the phase, run `codes`: the dumps are the model's."""
    dut = bench.dut
    await bench.restart()
    dut.sample_iq.value = 1
    dut.spacing_q.value = spacing_q
    bench.set_steps(CARR_STEP, step)
    bench.set_code_len(length)
    await bench.load_phase(*phase)
    await bench.set_enable(True)
    await run_all(bench, codes, gap)
    expected = _length_model(seed, length, step, phase, spacing_q).run(codes)
    assert_dumps_equal(bench.dumps, expected)
    return expected


async def _length_sweep(dut, length: int, seed: int) -> None:
    # at one chip per sample less one part in 2^34 and at the two L5 ratios, quarter- and
    # half-chip spacing, with gaps in the valid signal, from two chips before the code's end
    rng = np.random.default_rng(seed)
    bench = await _random_pilot_bench(dut, seed)
    for step, spacing_q, gap in ((JUST_UNDER_A_CHIP, 2, 0), (L5_AT_38_4_MSPS, 1, 1), (L5_AT_24_MSPS, 2, 0)):
        period = length * 2**34 // step + 1
        codes = rng.integers(0, 4, size=3 * period + 50, dtype=np.uint8)
        phase = (int(rng.integers(0, 2**32)), int(rng.integers(0, 2**32)), 4 * (length - 2) + 1)
        expected = await _length_run(bench, seed, length, step, phase, codes, spacing_q, gap)
        # the two chips to the code's end, then three whole periods
        assert len(expected) == 4 and expected[0].sample < 12, (step, len(expected))


@cocotb.test()
async def ca_length_in_the_long_memory(dut):
    # GPS L1 C/A as a length: 1,023 chips in the first 32 words of the long memory, real
    # samples, and whatever the data code's memory holds in the two other sums
    doppler, n = 1000.0, 20 * 24_000
    codes = synthetic_codes(PRN, FS, F_IF, doppler, 0, n, 40.0)
    data = np.random.default_rng(51).integers(0, 2**32, size=32, dtype=np.uint64)
    bench = ChannelBench(dut)
    await bench.start()
    await bench.load_code(code_bits(gps_ca(PRN)))
    await bench.load_code(data, data=True)
    bench.set_steps(*channel_steps(doppler))
    bench.set_code_len(1023)
    await bench.load_phase(0, 0, 0)
    await bench.set_enable(True)
    await run_all(bench, codes)
    m = Channel(code_bits(gps_ca(PRN)), code_len=1023, data_bits=data)
    m.set_steps(*channel_steps(doppler))
    m.enabled = True
    expected = m.run(codes)
    assert len(expected) == 20 and all((d.ipd, d.qpd) != (0, 0) for d in expected)
    # the code is tracked: its prompt sums stand well above the random data code's
    prompt = np.mean([np.hypot(d.ip, d.qp) for d in expected])
    assert prompt > 3 * np.mean([np.hypot(d.ipd, d.qpd) for d in expected])
    assert_dumps_equal(bench.dumps, expected)


@cocotb.test()
async def length_1000_not_a_multiple_of_32(dut):
    await _length_sweep(dut, 1000, seed=52)


@cocotb.test()
async def length_1024_a_multiple_of_32(dut):
    await _length_sweep(dut, 1024, seed=53)


@cocotb.test()
async def length_8184_random_code(dut):
    await _length_sweep(dut, 8184, seed=54)


@cocotb.test()
async def minimum_length(dut):
    # the shortest code: the chips before, at, after and two after the index are all
    # different chips, at a chip per sample, with the enable right behind the phase load
    codes = np.random.default_rng(55).integers(0, 4, size=200 * MIN_LENGTH + 20, dtype=np.uint8)
    bench = await _random_pilot_bench(dut, seed=56)
    dut.sample_iq.value = 1
    bench.set_steps(CARR_STEP, JUST_UNDER_A_CHIP)
    for spacing_q, phase in ((1, (0, 0x4000_0000, 4 * MIN_LENGTH - 3)), (2, (7, 0xC000_0000, 2))):
        await bench.restart()
        dut.spacing_q.value = spacing_q
        bench.set_code_len(MIN_LENGTH)
        dut.carr_phase_in.value, dut.code_frac_in.value, dut.chip_q_in.value = phase
        dut.load_phase.value = 1
        await RisingEdge(dut.clk)
        dut.load_phase.value = 0
        dut.enable.value = 1
        await ClockCycles(dut.clk, 10)
        await run_all(bench, codes)
        expected = _length_model(56, MIN_LENGTH, JUST_UNDER_A_CHIP, phase, spacing_q).run(codes)
        assert len(expected) >= 200
        assert_dumps_equal(bench.dumps, expected)


@cocotb.test()
async def length_changed_between_two_runs(dut):
    # one stream, three lengths on the same memories without a reset between them: 10,230
    # chips, then 1,023, then 10,230 again, each change made while disabled right after a
    # dump and followed by a phase load
    seed, step = 57, JUST_UNDER_A_CHIP
    codes = np.random.default_rng(58).integers(0, 4, size=50_000, dtype=np.uint8)
    bench = await _random_pilot_bench(dut, seed)
    dut.sample_iq.value = 1
    bench.set_steps(CARR_STEP, step)
    await bench.load_samples(codes)
    expected, at = [], 0
    for length, n_dumps in ((10230, 2), (1023, 3), (10230, 2)):
        phase = (at, 0x1234_5678, 4 * (length - 100))
        m = _length_model(seed, length, step, phase)
        dumps = m.run(codes[at:], max_dumps=n_dumps)
        assert len(dumps) == n_dumps
        epoch0 = len(expected)
        expected += [replace(d, epoch=d.epoch + epoch0, sample=d.sample + at) for d in dumps]
        bench.set_code_len(length)
        await bench.load_phase(*phase)
        await bench.set_enable(True)
        at += m.sample_count  # the stream holds right after the run's last dump
        dut.pause_at.value = at
        dut.pause_en.value = 1
        bench.stream()
        await bench.pause_at(at)
        await ClockCycles(dut.clk, 4)
        await bench.set_enable(False)
    assert_dumps_equal(bench.dumps, expected)


@cocotb.test()
async def measurement_latch_at_the_wrap_of_a_short_code(dut):
    # strobes on the last sample of a 1,000-chip period, on the first of the next and on a
    # later one: the latched chip index wraps at the length, not at the memory's size
    seed, length, phase = 59, 1000, (0x0F0F_0F0F, 0x1357_9BDF, 2601)
    codes = np.random.default_rng(60).integers(0, 4, size=8_000, dtype=np.uint8)
    bench = await _random_pilot_bench(dut, seed)
    dut.sample_iq.value = 1
    bench.set_steps(CARR_STEP, L5_AT_38_4_MSPS)
    bench.set_code_len(length)
    await bench.load_phase(*phase)
    await bench.set_enable(True)
    await bench.load_samples(codes)
    bench.stream()
    wrap = _length_model(seed, length, L5_AT_38_4_MSPS, phase).run(codes)[0].sample - 1
    m = _length_model(seed, length, L5_AT_38_4_MSPS, phase)
    for k in (wrap, wrap + 1, wrap + 1001):
        await bench.strobe_with_sample(k)
        m.run(codes[m.sample_count : k])  # up to the strobed sample
        assert await bench.latched() == _latch_of(m.measurement()), k
    assert m.epoch == 1 and m.chip_q < 4 * length
    await bench.finish()
