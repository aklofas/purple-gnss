"""The tracking loop closed around the RTL through SPI, as the MCU will close it.

Three seconds of the recording stream into rx_spi's live sample pins; after every dump the
bench reads the six sums over SPI, runs the tracker and writes the next step words. The RTL's
dumps must equal a model run fed the same samples and the same step schedule, and the loop
must track like pyrx (`fpgamodel.loop.compare_with_pyrx`).

The pilot case does the same for GPS L5 in a build with 10,230-chip codes and the data code:
one second of the L5 band recording as 1-bit I/Q samples, the steady-state pilot loop taking
over a pyrx track two seconds after the secondary code's sync, ten words per dump.
"""

from dataclasses import replace
from pathlib import Path

import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, First, RisingEdge, Timer
from pyrx.acquisition import acquire_l1ca, acquire_signal
from pyrx.codes import CA_CHIP_RATE, gps_ca
from pyrx.samples import SampleFile, read_samples
from pyrx.signals import L1_FREQ
from pyrx.signalspec import L5
from pyrx.tracking import track, track_l1ca

from fpgamodel import regmap as R
from fpgamodel.channel import Channel
from fpgamodel.compare import start_phase
from fpgamodel.loop import (
    Epoch,
    PilotTracker,
    Tracker,
    channel_start,
    compare_with_pyrx,
    pilot_seed,
)
from fpgamodel.quantize import code_bits, pack_words, to_iq_sign, to_sign_mag
from tb.support import (
    CA_LEN,
    CLK_NS,
    F_IF,
    FS,
    PILOT_RECORDING,
    RECORDING,
    SpiMaster,
    assert_dumps_equal,
    ca_data_words,
    captures_dir,
    program_channel,
    read_dumps_now,
)

DURATION = 3.0


@cocotb.test()
async def closed_loop_rtl(dut):
    path = captures_dir() / RECORDING
    head = read_samples(path, FS, iq=False, duration=0.01)
    results = [acquire_l1ca(head, FS, F_IF, prn) for prn in range(1, 33)]
    best = max(results, key=lambda a: a.cn0 if a.detected else -1.0)
    assert best.detected
    x = read_samples(path, FS, iq=False, duration=DURATION).real
    codes = to_sign_mag(x)
    chip_rate = CA_CHIP_RATE * (1 + best.doppler / L1_FREQ)
    chip_q, frac = start_phase(best.code_offset, chip_rate)
    np.savetxt(Path.cwd() / "samples.hex", pack_words(codes), fmt="%08x")

    cocotb.start_soon(Clock(dut.clk, CLK_NS, unit="ns").start())
    dut.load.value = 0
    dut.load1.value = 0
    dut.stream_en.value = 0
    dut.evt_in.value = 0
    dut.n_samples.value = len(codes)
    spi = SpiMaster(dut)
    dut.rst.value = 1
    await ClockCycles(dut.clk, 4)
    dut.rst.value = 0
    dut.load.value = 1
    await ClockCycles(dut.clk, 2)
    dut.load.value = 0

    tracker = Tracker(FS, F_IF, best.doppler, best.cn0, skip_first=True)  # starts mid-period
    words = code_bits(gps_ca(best.prn))
    # a build with the data code sums it too: its memory is written, and the loop does not
    # look at the two sums
    n_sums = await spi.read(R.N_SUMS)
    data = ca_data_words(best.prn) if n_sums == 8 else None
    await program_channel(
        spi, 0, words, tracker.steps(), data_words=data, phase=(0, frac, chip_q), code_len=CA_LEN
    )
    await spi.write(R.CTRL, R.CTRL_ENABLE)
    dut.stream_en.value = 1

    dumps, schedule = [], []
    while True:
        # wait on the levels, not the edges: the stream can end while a dump is being served
        if not int(dut.dump_irq.value) and not int(dut.done.value):
            await First(RisingEdge(dut.dump_irq), RisingEdge(dut.done), Timer(5, unit="ms"))
            assert int(dut.dump_irq.value) or int(dut.done.value), "no dump for 5 ms"
        if not int(dut.dump_irq.value):
            await ClockCycles(dut.clk, 8)  # a dump from the last sample is still in the pipeline
            if not int(dut.dump_irq.value):
                break  # done, and nothing pending
        for d in await read_dumps_now(spi, 0, n_sums, last=len(dumps)):
            steps = tracker.update(d)
            await spi.write_words(R.ch(0, R.CARR_STEP), list(steps))
            dumps.append(d)
            schedule.append(steps)
        if not tracker.locked:
            break
    assert tracker.locked
    assert len(dumps) >= 2990
    assert await spi.read(R.ch(0, R.DUMP_MISSED)) == 0
    assert await spi.read(R.LINK_STATUS) == 0  # no frame rejected, overrun or underrun

    # the same samples and step schedule through the model: bit-exact closed loop
    m = Channel(code_bits(gps_ca(best.prn)), code_len=CA_LEN, data_bits=data)
    m.set_steps(*Tracker(FS, F_IF, best.doppler).steps())
    m.set_phase(0, frac, chip_q)
    m.enabled = True
    expected, history = [], []
    k = 0
    for start in range(0, len(codes), 12_000):
        for dump in m.run(codes[start : start + 12_000]):
            if k < len(schedule):
                m.set_steps(*schedule[k])
                history.append(Epoch(dump.sample, tracker_doppler(schedule[k]), m.dump_code_frac / 2**32))
            expected.append(dump)
            k += 1
    assert_dumps_equal(dumps, expected, ignore_sample=True)

    ref = track_l1ca(SampleFile(path, FS, iq=False), F_IF, best.prn, best.code_offset, best.doppler,
                     best.cn0, duration=DURATION)
    assert ref.locked
    # from 2 s: the pull-ins differ by design; the last dump ends the samples, where pyrx has
    # no window
    dopp_rms, code_max = compare_with_pyrx(history[:-1], ref, FS, t_from=2.0)
    dut._log.info(f"PRN {best.prn}: Doppler RMS {dopp_rms:.3f} Hz, code max {code_max:.4f} chips")
    assert dopp_rms < 0.1  # the same window and bounds as the model loop test
    assert code_max < 0.001


def tracker_doppler(steps: tuple[int, int]) -> float:
    """Doppler implied by a carrier step word."""
    carr = steps[0]
    f = carr / 2**32 * FS
    return f - F_IF


PILOT_PRN = 18
PILOT_SEED_AFTER_SYNC = 2000  # epochs: the loop's rate estimate has settled by then
PILOT_DURATION = 1.0


@cocotb.test()
async def closed_loop_rtl_pilot(dut):
    spec, prn = L5, PILOT_PRN
    path = captures_dir(PILOT_RECORDING) / PILOT_RECORDING
    acq = acquire_signal(read_samples(path, FS, True, 0.0, 0.020), FS, 0.0, spec, prn)
    assert acq.detected
    # pyrx's track, to seed the loop from and to compare it with: the sync comes 1.5 s in
    ref = track(
        SampleFile(path, FS, True), 0.0, spec, prn, acq.code_offset, acq.doppler, acq.cn0,
        duration=1.6 + PILOT_SEED_AFTER_SYNC * 1e-3 + PILOT_DURATION,
    )  # fmt: skip
    assert ref.locked and ref.sec_sync is not None
    k0 = ref.sec_sync + PILOT_SEED_AFTER_SYNC
    seed = pilot_seed(ref, spec, prn, k0)
    first, carr_phase, chip_q, frac = channel_start(ref, spec, k0, FS)
    codes = to_iq_sign(read_samples(path, FS, True, first / FS, PILOT_DURATION))
    np.savetxt(Path.cwd() / "samples1.hex", pack_words(codes), fmt="%08x")  # input 1's stream

    cocotb.start_soon(Clock(dut.clk, CLK_NS, unit="ns").start())
    dut.load.value = 0
    dut.load1.value = 0
    dut.stream_en.value = 0
    dut.evt_in.value = 0
    dut.n_samples.value = len(codes)
    spi = SpiMaster(dut)
    dut.rst.value = 1
    await ClockCycles(dut.clk, 4)
    dut.rst.value = 0
    dut.load1.value = 1
    await ClockCycles(dut.clk, 2)
    dut.load1.value = 0

    n_sums = await spi.read(R.N_SUMS)
    assert (await spi.read(R.CODE_LEN_MAX), n_sums) == (spec.code_length, 8)
    tracker = PilotTracker(spec, prn, FS, 0.0, seed)
    first_steps = tracker.steps()
    step_hi = first_steps[1] >> 32  # staged once: the loop moves the code step's low word only
    pilot, data = code_bits(spec.code(prn)), code_bits(spec.data_code(prn))
    await program_channel(
        spi, 0, pilot, first_steps, data_words=data, phase=(carr_phase, frac, chip_q), input=1
    )
    await spi.write(R.INPUT_FMT, 0b10)  # input 1 complex; input 0, without a stream, reads 0
    await spi.write(R.CTRL, R.CTRL_ENABLE)
    dut.stream_en.value = 1

    dumps, schedule, coasted = [], [], 0
    while True:
        # wait on the levels, not the edges: the stream can end while a dump is being served
        if not int(dut.dump_irq.value) and not int(dut.done.value):
            await First(RisingEdge(dut.dump_irq), RisingEdge(dut.done), Timer(5, unit="ms"))
            assert int(dut.dump_irq.value) or int(dut.done.value), "no dump for 5 ms"
        if not int(dut.dump_irq.value):
            await ClockCycles(dut.clk, 8)  # a dump from the last sample is still in the pipeline
            if not int(dut.dump_irq.value):
                break  # done, and nothing pending
        for d in await read_dumps_now(spi, 0, n_sums, last=len(dumps)):
            steps = tracker.update(d)
            assert steps[1] >> 32 == step_hi
            await spi.write_words(R.ch(0, R.CARR_STEP), [steps[0], steps[1] & 0xFFFF_FFFF])
            coasted += tracker.coasting
            dumps.append(d)
            schedule.append(steps)
        if not tracker.locked:
            break
    assert tracker.locked and coasted == 0
    assert len(dumps) >= round(PILOT_DURATION * 1e3) - 1
    assert await spi.read(R.ch(0, R.DUMP_MISSED)) == 0
    assert await spi.read(R.LINK_STATUS) == 0  # no frame rejected, overrun or underrun

    # the same samples and step schedule through the model, and its dumps through a second
    # tracker: the closed loop is bit-exact, the eight sums of every dump and the Doppler
    m = Channel(
        code_bits(spec.code(prn)),
        code_len=spec.code_length,
        data_bits=code_bits(spec.data_code(prn)),
    )
    m.sample_iq = True
    m.set_steps(*first_steps)
    m.set_phase(carr_phase, frac, chip_q)
    m.enabled = True
    model_tracker = PilotTracker(spec, prn, FS, 0.0, seed)
    expected, history = [], []
    k = 0
    for start in range(0, len(codes), 12_000):
        for dump in m.run(codes[start : start + 12_000]):
            if k < len(schedule):
                assert model_tracker.update(dump) == schedule[k], k
                m.set_steps(*schedule[k])
                code_q = m.dump_chip_q + m.dump_code_frac / 2**32
                history.append(Epoch(first + dump.sample, model_tracker.doppler, code_q))
            expected.append(dump)
            k += 1
    assert any((d.ipd, d.qpd) != (0, 0) for d in expected)
    assert_dumps_equal(dumps, [replace(d, sample=-1) for d in expected])
    assert model_tracker.doppler == tracker.doppler

    dopp_rms, code_max = compare_with_pyrx(history, ref, FS, t_from=0.0, spec=spec)
    dut._log.info(
        f"{spec.name} PRN {prn}: Doppler RMS {dopp_rms:.4f} Hz, code max {code_max:.5f} chips"
    )
    assert dopp_rms < 1.5 * 0.0408  # the bounds of the model loop test, which runs 3 s
    assert code_max < 1.5 * 0.00100
