"""The tracking loop closed around the RTL through SPI, as the MCU will close it.

Three seconds of the recording stream into rx_spi's live sample pins; after every dump the
bench reads the build's sums over SPI (eight here, of which the C/A tracker uses six), runs
the tracker and writes the next step words. The RTL's
dumps must equal a model run fed the same samples and the same step schedule, and the loop
must track like pyrx (`fpgamodel.loop.compare_with_pyrx`).

The pilot case does the same for GPS L5 in a build with 10,230-chip codes and the data code:
one second of the L5 band recording as 1-bit I/Q samples, the steady-state pilot loop taking
over a pyrx track two seconds after the secondary code's sync, ten words per dump.

The common-latch case runs both loops in one image on the two recordings of one front end:
the C/A channel from the first sample on input 0, the L5 channel of the same satellite
started on input 1 where its loop takes over, and both channels latched every 10 ms.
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
    EV_COAST,
    Epoch,
    PilotTracker,
    Tracker,
    channel_start,
    compare_with_pyrx,
    pilot_seed,
    track_model,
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
    read_measurements,
)

DURATION = 3.0
IDLE_ROUNDS = 20  # service rounds in a row that may find `dump_irq` high and no dump to read


def count_idle(idle: int, served: int) -> int:
    """The service rounds in a row that found `dump_irq` high and nothing to read, after one
    more that read `served` dumps. An interrupt that stays up with nothing pending would
    keep a loop serving for ever: it fails here instead."""
    idle = 0 if served else idle + 1
    assert idle < IDLE_ROUNDS, f"dump_irq high with no dump to read, {idle} rounds in a row"
    return idle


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
    dut.pause_en.value = 0
    dut.pause_at.value = 0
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

    dumps, schedule, idle = [], [], 0
    while True:
        # wait on the levels, not the edges: the stream can end while a dump is being served
        if not int(dut.dump_irq.value) and not int(dut.done.value):
            await First(RisingEdge(dut.dump_irq), RisingEdge(dut.done), Timer(5, unit="ms"))
            assert int(dut.dump_irq.value) or int(dut.done.value), "no dump for 5 ms"
        if not int(dut.dump_irq.value):
            await ClockCycles(dut.clk, 8)  # a dump from the last sample is still in the pipeline
            if not int(dut.dump_irq.value):
                break  # done, and nothing pending
        new = await read_dumps_now(spi, 0, n_sums, last=len(dumps))
        idle = count_idle(idle, len(new))
        for d in new:
            steps = tracker.update(d).steps
            await spi.write_words(R.ch(0, R.CARR_STEP), list(steps))
            dumps.append(d)
            schedule.append(steps)
        if not tracker.locked:
            break
    assert tracker.locked
    assert len(dumps) >= 2990
    assert await spi.read(R.ch(0, R.DUMP_MISSED)) == 0
    assert await spi.read(R.LINK_STATUS) == 0  # no frame rejected, overrun or underrun
    assert await spi.read(R.LINK_STATUS2) == 0  # and every write frame landed whole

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
    dut.pause_en.value = 0
    dut.pause_at.value = 0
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
    tracker = PilotTracker(spec, prn, FS, 0.0, seed=seed)
    first_steps = tracker.steps()
    step_hi = first_steps[1] >> 32  # staged once: the loop moves the code step's low word only
    pilot, data = code_bits(spec.code(prn)), code_bits(spec.data_code(prn))
    await spi.write(R.INPUT_FMT, 0b10)  # input 1 complex; input 0 has no stream and no channel
    await program_channel(
        spi, 0, pilot, first_steps, data_words=data, phase=(carr_phase, frac, chip_q), input=1
    )
    await spi.write(R.CTRL, R.CTRL_ENABLE)
    dut.stream_en.value = 1

    dumps, schedule, coasted, idle = [], [], 0, 0
    while True:
        # wait on the levels, not the edges: the stream can end while a dump is being served
        if not int(dut.dump_irq.value) and not int(dut.done.value):
            await First(RisingEdge(dut.dump_irq), RisingEdge(dut.done), Timer(5, unit="ms"))
            assert int(dut.dump_irq.value) or int(dut.done.value), "no dump for 5 ms"
        if not int(dut.dump_irq.value):
            await ClockCycles(dut.clk, 8)  # a dump from the last sample is still in the pipeline
            if not int(dut.dump_irq.value):
                break  # done, and nothing pending
        new = await read_dumps_now(spi, 0, n_sums, last=len(dumps))
        idle = count_idle(idle, len(new))
        for d in new:
            result = tracker.update(d)
            steps = result.steps
            assert steps[1] >> 32 == step_hi
            await spi.write_words(R.ch(0, R.CARR_STEP), [steps[0], steps[1] & 0xFFFF_FFFF])
            coasted += bool(result.events & EV_COAST)
            dumps.append(d)
            schedule.append(steps)
        if not tracker.locked:
            break
    assert tracker.locked and coasted == 0
    assert len(dumps) >= round(PILOT_DURATION * 1e3) - 1
    assert await spi.read(R.ch(0, R.DUMP_MISSED)) == 0
    assert await spi.read(R.LINK_STATUS) == 0  # no frame rejected, overrun or underrun
    assert await spi.read(R.LINK_STATUS2) == 0  # and every write frame landed whole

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
    model_tracker = PilotTracker(spec, prn, FS, 0.0, seed=seed)
    expected, history = [], []
    k = 0
    for start in range(0, len(codes), 12_000):
        for dump in m.run(codes[start : start + 12_000]):
            if k < len(schedule):
                assert model_tracker.update(dump).steps == schedule[k], k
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


COMMON_PRN = 18  # GPS PRN 18 is on both recordings
COMMON_TRACK = 4.7  # s: the sync 1.5 s in, the pilot loop 2 s later, then more than a second
COMMON_STROBE = 240_000  # samples between latches, 10 ms


class Recorded:
    """A tracker that keeps the dumps it was given and the step words it answered."""

    def __init__(self, tracker):
        self.tracker = tracker
        self.dumps, self.schedule = [], []

    def update(self, dump):
        result = self.tracker.update(dump)
        self.dumps.append(dump)
        self.schedule.append(result.steps)
        return result

    @property
    def doppler(self) -> float:
        return self.tracker.doppler

    @property
    def locked(self) -> bool:
        return self.tracker.locked


@cocotb.test()
async def common_latch_rtl(dut):
    prn = COMMON_PRN
    path1 = captures_dir() / RECORDING
    path5 = captures_dir(PILOT_RECORDING) / PILOT_RECORDING
    acq1 = acquire_l1ca(read_samples(path1, FS, False, 0.0, 0.020), FS, F_IF, prn)
    acq5 = acquire_signal(read_samples(path5, FS, True, 0.0, 0.020), FS, 0.0, L5, prn)
    assert acq1.detected and acq5.detected
    ref5 = track(
        SampleFile(path5, FS, True), 0.0, L5, prn, acq5.code_offset, acq5.doppler, acq5.cn0,
        duration=COMMON_TRACK,
    )  # fmt: skip
    assert ref5.locked and ref5.sec_sync is not None
    k0 = ref5.sec_sync + PILOT_SEED_AFTER_SYNC
    seed = pilot_seed(ref5, L5, prn, k0)
    first, carr_phase, chip_q5, frac5 = channel_start(ref5, L5, k0, FS)
    codes1 = to_sign_mag(read_samples(path1, FS, False, 0.0, COMMON_TRACK).real)
    codes5 = to_iq_sign(read_samples(path5, FS, True, 0.0, COMMON_TRACK))
    n = len(codes1)
    assert len(codes5) == n
    np.savetxt(Path.cwd() / "samples.hex", pack_words(codes1), fmt="%08x")
    np.savetxt(Path.cwd() / "samples1.hex", pack_words(codes5), fmt="%08x")

    cocotb.start_soon(Clock(dut.clk, CLK_NS, unit="ns").start())
    dut.load.value = 0
    dut.load1.value = 0
    dut.stream_en.value = 0
    dut.pause_en.value = 1  # the stream stops before the pilot channel's first sample
    dut.pause_at.value = first
    dut.evt_in.value = 0
    dut.n_samples.value = n
    spi = SpiMaster(dut)
    dut.rst.value = 1
    await ClockCycles(dut.clk, 4)
    dut.rst.value = 0
    dut.load.value = 1
    dut.load1.value = 1
    await ClockCycles(dut.clk, 2)
    dut.load.value = 0
    dut.load1.value = 0

    n_sums = await spi.read(R.N_SUMS)
    assert (await spi.read(R.N_CHANNELS), n_sums) == (2, 8)

    def new_trackers():
        return (
            Tracker(FS, F_IF, acq1.doppler, acq1.cn0, skip_first=True),  # starts mid-period
            PilotTracker(L5, prn, FS, 0.0, seed=seed),
        )

    trackers = new_trackers()
    first_steps = [t.steps() for t in trackers]
    step_hi = [steps[1] >> 32 for steps in first_steps]  # staged once per channel
    chip_q1, frac1 = start_phase(acq1.code_offset, CA_CHIP_RATE * (1 + acq1.doppler / L1_FREQ))
    ca, ca_data = code_bits(gps_ca(prn)), ca_data_words(prn)
    pilot, data = code_bits(L5.code(prn)), code_bits(L5.data_code(prn))
    await spi.write(R.INPUT_FMT, 0b10)  # input 0 real, input 1 complex
    await program_channel(
        spi, 0, ca, first_steps[0], data_words=ca_data, phase=(0, frac1, chip_q1), code_len=CA_LEN
    )
    await spi.write(R.CTRL, R.CTRL_ENABLE)
    dut.stream_en.value = 1

    dumps, schedule, latches = ([], []), ([], []), ([], [])
    seq = coasted = 0

    async def serve() -> int:
        """Every pending dump through its loop, and both latches after a strobe; returns
        the dumps read."""
        nonlocal seq, coasted
        before = len(dumps[0]) + len(dumps[1])
        pending = await spi.read(R.DUMP_PENDING)
        for k in (0, 1):
            if not (pending >> k) & 1:
                continue
            for d in await read_dumps_now(spi, k, n_sums, last=len(dumps[k])):
                result = trackers[k].update(d)
                steps = result.steps
                assert steps[1] >> 32 == step_hi[k]
                await spi.write_words(R.ch(k, R.CARR_STEP), [steps[0], steps[1] & 0xFFFF_FFFF])
                dumps[k].append(d)
                schedule[k].append(steps)
                coasted += bool(result.events & EV_COAST)
        now = await spi.read(R.MEAS_SEQ)
        if now != seq:
            assert now == seq + 1, "a strobe went by unread"
            for k, m in enumerate(await read_measurements(spi, (0, 1))):  # one bracket
                latches[k].append(m)
            seq = now
        return len(dumps[0]) + len(dumps[1]) - before

    async def run_until(stopped) -> None:
        """Serve until the stream stands (`stopped` high) with nothing pending."""
        idle = 0
        while True:
            # wait on the levels, not the edges: the stream can stop while a dump is served
            if not int(dut.dump_irq.value) and not int(stopped.value):
                await First(RisingEdge(dut.dump_irq), RisingEdge(stopped), Timer(5, unit="ms"))
                assert int(dut.dump_irq.value) or int(stopped.value), "no dump for 5 ms"
            if not int(dut.dump_irq.value):
                await ClockCycles(dut.clk, 8)  # a dump from the last sample is in the pipeline
                if not int(dut.dump_irq.value):
                    return
            idle = count_idle(idle, await serve())
            assert trackers[0].locked and trackers[1].locked

    await run_until(dut.paused)
    assert int(dut.consumed.value) == first and seq == 0
    await program_channel(
        spi, 1, pilot, first_steps[1], data_words=data, phase=(carr_phase, frac5, chip_q5), input=1
    )
    await spi.write(R.MEAS_PERIOD, COMMON_STROBE)
    dut.pause_en.value = 0
    await run_until(dut.done)
    await serve()  # a strobe after the last dump

    assert coasted == 0
    assert len(dumps[0]) >= round(COMMON_TRACK * 1e3) - 10
    assert len(dumps[1]) >= (n - first) // 24_000 - 1
    for k in (0, 1):
        assert await spi.read(R.ch(k, R.DUMP_MISSED)) == 0
    assert await spi.read(R.LINK_STATUS) == 0  # no frame rejected, overrun or underrun
    assert await spi.read(R.LINK_STATUS2) == 0  # and every write frame landed whole
    # a strobe on every sample the period names from the pilot channel's start to the last
    strobes = [m.sample for m in latches[0]]
    assert strobes == list(range(first + COMMON_STROBE, n, COMMON_STROBE))
    assert strobes == [m.sample for m in latches[1]]
    assert (strobes[-1] - strobes[0]) / FS >= 1.0

    # the model's own loops on the same samples, latched before the same samples: every dump,
    # every step word and every latch of both channels
    m1 = Channel(ca, code_len=CA_LEN, data_bits=ca_data)
    m1.set_phase(0, frac1, chip_q1)
    m5 = Channel(pilot, code_len=L5.code_length, data_bits=data)
    m5.sample_iq = True
    m5.set_phase(carr_phase, frac5, chip_q5)
    runs = ((m1, codes1, 0), (m5, codes5[first:], first))
    for k, (m, codes, origin) in enumerate(runs):
        rec, latched = Recorded(new_trackers()[k]), []
        m.set_steps(*first_steps[k])
        m.enabled = True
        track_model(m, rec, codes, strobes=tuple(s - origin for s in strobes), latched=latched)
        assert_dumps_equal(dumps[k], rec.dumps, ignore_sample=True)
        assert schedule[k] == rec.schedule, k
        assert latches[k] == [replace(x, sample=x.sample + origin) for x in latched], k
    dut._log.info(
        f"PRN {prn}: {len(dumps[0])} C/A and {len(dumps[1])} L5 dumps, {len(strobes)} common "
        f"latches from sample {strobes[0]} to {strobes[-1]}"
    )
