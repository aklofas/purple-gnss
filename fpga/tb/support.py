"""Shared pieces of the cocotb benches (imported inside the simulator process)."""

import os
import random
import sys
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol

import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import (
    ClockCycles,
    ReadOnly,
    RisingEdge,
    SimTimeoutError,
    Timer,
    ValueChange,
    with_timeout,
)
from cocotb.types import LogicArray
from cocotb.utils import get_sim_time
from pyrx.acquisition import acquire_signal
from pyrx.codes import CA_CHIP_RATE
from pyrx.samples import read_samples
from pyrx.signals import L1_FREQ
from pyrx.signalspec import SignalSpec
from pyrx.tracking import TrackResult

from fpgamodel import frame
from fpgamodel import regmap as R
from fpgamodel.channel import Channel, Dump, Measurement, code_step, nco_step
from fpgamodel.compare import start_phase
from fpgamodel.loop import EV_COAST, EV_SYNC, EV_SYNC_DROPPED, PilotTracker, StepResult
from fpgamodel.quantize import code_bits, pack_words, to_iq_sign

RECORDING = "L1_20211226_082401_24MHz_I.bin"
PILOT_RECORDING = "L5_20211226_082401_24MHz_IQ.bin"  # GPS L5 and Galileo E5a at zero IF, I/Q
FS, F_IF = 24e6, 6.0e6
CLK_NS = 10
CA_LEN = 1023  # chips of a GPS L1 C/A code, and of the benches' short random codes


def ca_data_words(seed: int) -> np.ndarray:
    """32 words for the data code's memory under a 1,023-chip code that has no data code:
    random, the same for the bench and its model by `seed`. An unwritten memory would leave
    the data code's two sums unknown in simulation; with these they are compared like the
    other six."""
    return np.random.default_rng([seed, 0xDA7A]).integers(0, 2**32, size=32, dtype=np.uint64)


def n_sums_of(dut) -> int:
    """Sums per dump of the build under test, as its N_SUMS reads."""
    return 8 if int(dut.DATA_CODE.value) else 6


def data_words_of(dut, seed: int) -> np.ndarray | None:
    """`ca_data_words(seed)` in a build with the data code, None in one without."""
    return ca_data_words(seed) if n_sums_of(dut) == 8 else None


def captures_dir(recording: str = RECORDING) -> Path | None:
    value = os.environ.get("PYRX_CAPTURES")
    if value and (Path(value) / recording).is_file():
        return Path(value)
    return None


def frozen_track(signal: str, prn: int) -> TrackResult:
    """pyrx's track of a satellite of the benches' recordings, from the frozen baseline: the
    reference a loop of the bench is compared with. The file is the listed one, or the
    call raises: a bench asks for it before it simulates."""
    tests = str(Path(__file__).resolve().parents[2] / "pyrx" / "tests")
    if tests not in sys.path:
        sys.path.append(tests)
    import baseline

    path = baseline.frozen(os.environ["PYRX_CAPTURES"], f"tracks/parked-{signal}-{prn:02d}.track")
    return baseline.to_track(baseline.read(path))


@dataclass
class Handover:
    """The model's pilot loop after it ran on the model channel from the acquisition, at
    the dump where a bench takes it over with a channel of its own."""

    tracker: PilotTracker  # as the update on that dump left it
    first: int  # the recording's first sample after that dump
    phase: tuple[int, int, int]  # the channel's carrier phase, code fraction, quarter chip there
    count: int  # the channel's count of that dump: the new channel's dumps count on from it

    def dump(self, d: Dump) -> Dump:
        """A dump of the new channel, which counts from 1, as the loop's next one."""
        return replace(d, epoch=d.epoch + self.count)


def pilot_handover(path: Path, spec: SignalSpec, prn: int, after_sync: int) -> Handover:
    """Run the model's pilot loop on the model channel from an acquisition at the start of
    the I/Q recording `path` to the dump `after_sync` epochs after the secondary code's sync,
    the one that stands (`SyncWait`).

    A channel started at `first` with `phase` and the loop's words is the model channel at
    that sample but for one thing: it runs its first period on the loop's newest words,
    which the running channel would take a period later."""
    acq = acquire_signal(read_samples(path, FS, True, 0.0, 0.020), FS, 0.0, spec, prn)
    assert acq.detected
    chip_rate = spec.chip_rate * (1 + acq.doppler / spec.carrier)
    chip_q, frac = start_phase(acq.code_offset, chip_rate, spec.code_length)
    tracker = PilotTracker(spec, prn, FS, 0.0, acq.doppler, acq.cn0, skip_first=True)
    ch = Channel(
        code_bits(spec.code(prn)),
        code_len=spec.code_length,
        data_bits=code_bits(spec.data_code(prn)),
    )
    ch.sample_iq = True
    ch.set_steps(*tracker.steps())
    ch.set_phase(0, frac, chip_q)
    ch.enabled = True
    return run_to_handover(tracker, ch, sample_blocks(path, round(0.25 * FS)), after_sync)


def count_coasts(coasted: int, result: StepResult) -> int:
    """The count of a pilot loop's coasted sums with one more result: the event of the dump
    that completes such a sum. Not the level `coasting`, which stays up for the dumps to
    the next sum and is down again on the sum that drops a sync."""
    return coasted + bool(result.events & EV_COAST)


class SyncWait:
    """Where a pilot loop is handed over: at the dump `after_sync` epochs after its secondary
    sync, of a sync that still stands. A dropped sync ends the wait and the next sync starts
    another: the loop handed over has its secondary code, origin and polarity."""

    def __init__(self, after_sync: int):
        self.after_sync = after_sync
        self.sync: int | None = None  # the epoch of the sync that stands

    def over(self, result: StepResult) -> bool:
        """Take the result of one more dump; True at the dump of the hand-over."""
        if result.events & EV_SYNC_DROPPED:
            self.sync = None
        if result.events & EV_SYNC:
            self.sync = result.epoch
        if self.sync is None or result.epoch != self.sync + self.after_sync:
            return False
        assert result.sync_polarity != 0, "a loop that is handed over has its secondary code"
        return True


def sample_blocks(path: Path, n: int) -> Iterator[np.ndarray]:
    """An I/Q recording's whole samples as a channel's 2-bit codes, `n` at a time, and what
    is left of them in a last, shorter block."""
    total = os.path.getsize(path) // 2
    for start in range(0, total, n):
        yield to_iq_sign(read_samples(path, FS, True, start / FS, min(n, total - start) / FS))


def run_to_handover(tracker, ch: Channel, blocks: Iterable[np.ndarray], after_sync: int) -> Handover:
    """Close `tracker` around the model channel `ch` over the blocks of codes, to the dump
    `after_sync` epochs after the secondary sync that stands (`SyncWait`). AssertionError
    where the loop ends its track or the blocks end first."""
    wait = SyncWait(after_sync)
    for codes in blocks:
        pos = 0
        while pos < len(codes):
            before = ch.sample_count
            dumps = ch.run(codes[pos : pos + 12_000], max_dumps=1)
            pos += ch.sample_count - before
            for d in dumps:
                result = tracker.update(d)
                assert not result.ended, "the model's loop lost the pilot before the hand-over"
                ch.set_steps(*result.steps)
                if wait.over(result):
                    phase = (ch.carr_acc, ch.code_acc, ch.chip_q)
                    return Handover(tracker, ch.sample_count, phase, d.epoch)
    raise AssertionError("the recording ended before the hand-over")


def channel_steps(doppler: float, fs: float = FS, f_if: float = F_IF) -> tuple[int, int]:
    """(carrier step, code step) words for a Doppler at a sample rate and IF."""
    return nco_step(f_if + doppler, fs), code_step(CA_CHIP_RATE * (1 + doppler / L1_FREQ), fs)


def write_hex(path: Path, codes: np.ndarray) -> None:
    """One 2-bit code per line, the format tb_channel.v reads with $readmemh."""
    path.write_text("\n".join(f"{int(c):x}" for c in codes) + "\n")


class ChannelBench:
    """Drives tb_channel.v: clock and reset, code and phase loading, sample streaming with
    pauses, and a monitor that records every dump as a model `Dump`."""

    def __init__(self, dut):
        self.dut = dut
        self.dumps: list[Dump] = []

    async def start(self) -> None:
        dut = self.dut
        cocotb.start_soon(Clock(dut.clk, CLK_NS, unit="ns").start())
        for name in ("load", "n_samples", "gap", "stream_en", "pause_en", "pause_at", "enable",
                     "carr_step", "code_step", "load_phase", "carr_phase_in", "code_frac_in",
                     "chip_q_in", "code_we", "code_wsel", "code_waddr", "code_wdata", "meas_strobe",
                     "sample_iq", "restart"):
            getattr(dut, name).value = 0
        dut.spacing_q.value = 1
        dut.integ.value = 1
        self.set_code_len(int(dut.CODE_LEN.value))  # the whole memory
        dut.rst.value = 1
        await ClockCycles(dut.clk, 4)
        dut.rst.value = 0
        await ClockCycles(dut.clk, 2)
        cocotb.start_soon(self._monitor())

    async def _monitor(self) -> None:
        dut = self.dut
        while True:
            await ValueChange(dut.epoch)
            await ReadOnly()
            self.dumps.append(Dump(
                int(dut.epoch.value),
                dut.ie.value.to_signed(), dut.qe.value.to_signed(),
                dut.ip.value.to_signed(), dut.qp.value.to_signed(),
                dut.il.value.to_signed(), dut.ql.value.to_signed(),
                int(dut.dump_sample.value),
                dut.ipd.value.to_signed(), dut.qpd.value.to_signed(),
            ))

    async def load_samples(self, codes: np.ndarray, gap: int = 0) -> None:
        write_hex(Path.cwd() / "samples.hex", codes)
        self.dut.n_samples.value = len(codes)
        self.dut.gap.value = gap
        self.dut.load.value = 1
        await RisingEdge(self.dut.clk)
        self.dut.load.value = 0
        await RisingEdge(self.dut.clk)

    async def load_code(self, words: np.ndarray, data: bool = False) -> None:
        """Write a code's words: the pilot's (or only) code, or with `data` the data code."""
        dut = self.dut
        dut.code_wsel.value = int(data)
        for addr, word in enumerate(words):
            dut.code_we.value = 1
            dut.code_waddr.value = addr
            dut.code_wdata.value = int(word)
            await RisingEdge(dut.clk)
        dut.code_we.value = 0
        dut.code_wsel.value = 0
        await ClockCycles(dut.clk, 8)  # the channel refreshes its chip neighbors

    def set_steps(self, carr_step: int, code_step: int) -> None:
        self.dut.carr_step.value = carr_step
        self.dut.code_step.value = code_step

    async def restart(self) -> None:
        """Reset the channel and the sample stream for another run in the same test; the code
        memory keeps its contents."""
        dut = self.dut
        dut.stream_en.value = 0
        dut.enable.value = 0
        dut.rst.value = 1
        await ClockCycles(dut.clk, 4)
        dut.rst.value = 0
        await ClockCycles(dut.clk, 2)
        self.dumps.clear()  # the epoch returning to zero woke the monitor

    def set_integ(self, n: int) -> None:
        self.dut.integ.value = n

    def set_code_len(self, n: int) -> None:
        """The code's length in chips, for a code shorter than the memory; only while
        disabled, and a phase load must follow before the enable."""
        self.dut.code_last.value = n - 1

    def started(self) -> tuple[int, int]:
        """(pulses so far, index of the sample the latest one came with) of the channel's
        first-accepted-sample flag."""
        return int(self.dut.started_count.value), int(self.dut.started_at.value)

    async def load_phase(self, carr_phase: int, code_frac: int, chip_q: int) -> None:
        dut = self.dut
        dut.carr_phase_in.value = carr_phase
        dut.code_frac_in.value = code_frac
        dut.chip_q_in.value = chip_q
        dut.load_phase.value = 1
        await RisingEdge(dut.clk)
        dut.load_phase.value = 0
        await ClockCycles(dut.clk, 8)  # the channel refreshes its chip neighbors

    async def set_enable(self, on: bool) -> None:
        self.dut.enable.value = int(on)
        await ClockCycles(self.dut.clk, 10)  # enable takes effect eight clocks after it rises

    async def integ_restart(self) -> None:
        """Raise the channel's restart input for one clock."""
        self.dut.restart.value = 1
        await RisingEdge(self.dut.clk)
        self.dut.restart.value = 0

    async def take(self, n: int) -> None:
        """From a paused stream, let exactly n samples in and pause again; returns right
        after the edge that took the last of them, with that sample and the one before
        it still in the channel's pipeline."""
        self.dut.pause_at.value = int(self.dut.consumed.value) + n
        await ClockCycles(self.dut.clk, n)

    def stream(self, on: bool = True) -> None:
        self.dut.stream_en.value = int(on)

    async def _reach(self, flag, what: str) -> None:
        """Wait for a flag of the stream to rise, no longer than the samples still to come
        can take: a stream that stands still fails the case."""
        dut = self.dut
        left = int(dut.n_samples.value) - int(dut.consumed.value)
        clocks = (left + 2) * (int(dut.gap.value) + 1) + 100
        try:
            await with_timeout(RisingEdge(flag), clocks * CLK_NS, "ns")
        except SimTimeoutError:
            at = f"sample {int(dut.consumed.value)} of {int(dut.n_samples.value)}"
            msg = f"{what}: the stream stands at {at} after {clocks} clocks"
            raise AssertionError(msg) from None

    async def pause_at(self, k: int) -> None:
        """Hold the stream before sample k is presented (consumed == k)."""
        dut = self.dut
        assert int(dut.consumed.value) <= k, "pause point already passed"
        assert k <= int(dut.n_samples.value), "pause point past the end of the stream"
        dut.pause_at.value = k
        dut.pause_en.value = 1
        if int(dut.consumed.value) != k:
            await self._reach(dut.paused, f"no pause at sample {k}")
        await RisingEdge(dut.clk)

    def resume(self) -> None:
        self.dut.pause_en.value = 0

    async def finish(self) -> None:
        dut = self.dut
        if not int(dut.done.value):
            await self._reach(dut.done, "the stream did not end")
        await ClockCycles(dut.clk, 8)  # drain the pipeline

    async def strobe(self) -> None:
        """Raise meas_strobe for one clock: with the sample presented on that edge, if any."""
        self.dut.meas_strobe.value = 1
        await RisingEdge(self.dut.clk)
        self.dut.meas_strobe.value = 0

    async def strobe_with_sample(self, k: int) -> None:
        """Strobe with sample k (pausing the stream before it, then releasing it)."""
        await self.pause_at(k)
        self.dut.meas_strobe.value = 1
        self.resume()
        await RisingEdge(self.dut.clk)
        self.dut.meas_strobe.value = 0

    async def latched(self) -> tuple[int, int, int, int]:
        """(carrier phase, code fraction, quarter-chip index, epoch) held by the latch."""
        dut = self.dut
        await ReadOnly()
        values = (dut.meas_carr_phase, dut.meas_code_frac, dut.meas_chip_q, dut.meas_epoch)
        latched = tuple(int(v.value) for v in values)
        await Timer(1, unit="ns")  # leave the read-only phase without passing another edge
        return latched


def assert_dumps_equal(rtl: list[Dump], model: list[Dump], ignore_sample: bool = False) -> None:
    def key(d: Dump):
        return replace(d, sample=0) if ignore_sample else d

    assert len(rtl) == len(model), f"{len(rtl)} RTL dumps, {len(model)} model dumps"
    for a, b in zip(rtl, model, strict=True):
        assert key(a) == key(b), f"RTL {a}\nmodel {b}"


# ---- register-bus access: the direct bus driver and helpers shared with the SPI master ----


class RegAccess(Protocol):
    dut: object

    async def write(self, addr: int, data: int) -> None: ...

    async def read(self, addr: int) -> int: ...

    async def read_words(self, addr: int, n: int) -> list[int]: ...


class BusDriver:
    """Drives rx_core's register bus directly: one write per clock, reads return the word
    registered the cycle after bus_re."""

    def __init__(self, dut):
        self.dut = dut
        dut.bus_addr.value = 0
        dut.bus_wdata.value = 0
        dut.bus_we.value = 0
        dut.bus_re.value = 0

    async def write(self, addr: int, data: int) -> None:
        dut = self.dut
        dut.bus_addr.value = addr
        dut.bus_wdata.value = data & 0xFFFFFFFF
        dut.bus_we.value = 1
        await RisingEdge(dut.clk)
        dut.bus_we.value = 0

    async def read(self, addr: int) -> int:
        dut = self.dut
        dut.bus_addr.value = addr
        dut.bus_re.value = 1
        await RisingEdge(dut.clk)
        dut.bus_re.value = 0
        await ReadOnly()
        value = dut.bus_rdata.value.to_unsigned()
        await RisingEdge(dut.clk)
        return value

    async def read_words(self, addr: int, n: int) -> list[int]:
        """`n` consecutive registers from `addr`, as an auto-increment burst reads them."""
        return [await self.read(addr + i) for i in range(n)]


def signed32(v: int) -> int:
    return v - (1 << 32) if v & (1 << 31) else v


async def write_code_words(bus: RegAccess, k: int, addr: int, words) -> None:
    """Write code words into channel k from the code write address `addr` on, one write each."""
    await bus.write(R.ch(k, R.CODE_WR_ADDR), addr)
    for word in words:
        await bus.write(R.ch(k, R.CODE_WR_DATA), int(word))


async def load_code(
    bus: RegAccess, k: int, chips: np.ndarray, data_chips: np.ndarray | None = None
) -> None:
    """Write a code's chips (+1/-1) into channel k's code memory and, in a build that has
    one, the data code's chips into its own."""
    await write_code_words(bus, k, 0, code_bits(chips))
    if data_chips is not None:
        await write_code_words(bus, k, R.CODE_WR_DATA_CODE, code_bits(data_chips))


async def load_playback(bus: RegAccess, codes: np.ndarray, input: int = 0) -> None:
    """Write samples into an input's playback memory from its first word on."""
    await bus.write(R.pb_addr(input), 0)
    for word in pack_words(codes):
        await bus.write(R.pb_data(input), int(word))


async def configure_channel(bus: RegAccess, k: int, carr_step: int, code_step: int,
                            carr_phase: int = 0, code_frac: int = 0, chip_q: int = 0,
                            spacing_q: int = 1) -> None:
    await bus.write(R.ch(k, R.CARR_STEP), carr_step)
    await bus.write(R.ch(k, R.CODE_STEP_HI), code_step >> 32)
    await bus.write(R.ch(k, R.CODE_STEP), code_step & 0xFFFF_FFFF)  # commits all three
    await bus.write(R.ch(k, R.CARR_PHASE), carr_phase)
    await bus.write(R.ch(k, R.CODE_PHASE_FRAC), code_frac)
    await bus.write(R.ch(k, R.CODE_CHIP), chip_q)
    await bus.write(R.ch(k, R.SPACING_Q), spacing_q)


async def enable_channel(
    bus: RegAccess, k: int, on: bool = True, input: int = 0, restart: bool = False
) -> None:
    """Write the channel's enable bit, with its sample input (taken if the write finds the
    channel disabled) and, with `restart`, the integration restart; the enable takes effect
    eight clocks later."""
    await bus.write(R.ch(k, R.CH_CTRL), R.ch_ctrl(on, input, restart))
    await ClockCycles(bus.dut.clk, 10)


async def program_channel(
    bus: RegAccess,
    k: int,
    code_words,
    steps: tuple[int, int],
    *,
    data_words=None,
    phase: tuple[int, int, int] = (0, 0, 0),
    spacing_q: int = 1,
    integ: int | None = None,
    enable: bool = True,
    code_len: int | None = None,
    input: int = 0,
) -> None:
    """Program channel k, the way every bench does unless the order of the writes is what
    it tests: the code's length when given (first: it zeroes the code phase), the code
    words (and the data code's) into their memories, the step words (carrier, code), the
    phase words (carrier phase, code fraction, quarter-chip index), the spacing, the
    integration length when given, and the enable with the sample input (the input alone
    when the channel is left disabled). `code_words` None leaves the code memory as it is,
    `data_words` None the data code's."""
    if code_len is not None:
        await bus.write(R.ch(k, R.CH_CODE_LEN), code_len)
    if code_words is not None:
        await write_code_words(bus, k, 0, code_words)
    if data_words is not None:
        await write_code_words(bus, k, R.CODE_WR_DATA_CODE, data_words)
    await configure_channel(bus, k, *steps, *phase, spacing_q)
    if integ is not None:
        await bus.write(R.ch(k, R.CH_INTEG), integ)
    if enable:
        await enable_channel(bus, k, input=input)
    else:
        await bus.write(R.ch(k, R.CH_CTRL), R.ch_ctrl(False, input))


async def start_playback(bus: RegAccess, n_samples: int) -> None:
    await bus.write(R.PLAYBACK_LEN, n_samples)
    await bus.write(R.PLAYBACK_CTRL, 1)


async def read_dump(bus: RegAccess, k: int, n_sums: int | None = None) -> Dump | None:
    """Slot k's holding registers as a Dump (sample = -1: the core does not know it),
    acknowledged; None when the burst was not whole. `n_sums` is the build's N_SUMS, taken
    from the build's parameter unless the caller has read the register.

    One burst reads DUMP_HEAD (the dump's count), the build's sums and DUMP_TAIL (the slot's
    number and the count's low half). A dump that lands during the burst replaces the
    registers the moment it does, so head and tail disagree: the sums could mix two dumps,
    nothing is acknowledged and the caller reads again. A whole dump is acknowledged with
    its count. If a newer dump landed after the burst, the acknowledgment matches nothing:
    the slot stays pending and the next read returns the newer dump.

    A sum count no build has is the caller's error and is refused before anything is read:
    a burst of another length would end on a word that is not the tail, or acknowledge a
    dump it cannot return."""
    if n_sums is None:
        n_sums = n_sums_of(bus.dut)
    if n_sums not in (6, 8):
        raise ValueError(f"a dump has 6 or 8 sums, not {n_sums}")
    words = await bus.read_words(R.ch(k, R.DUMP_BURST), R.dump_burst_words(n_sums))
    count = words[0]
    if words[-1] != R.dump_tail_word(k, count):
        return None
    await bus.write(R.dump_ack(k), count)
    sums = [signed32(w) for w in words[1:-1]]
    return Dump(count, *sums[:6], -1, *sums[6:])


# Bounds on the bench's waits, each far beyond what a working design needs: a wait that
# reaches its bound fails the case and says what it was waiting for.
SEQ_READS = 100  # reads in a row that found their sequence word changed
TORN_READS = 100  # dump reads in a row with the dump replaced under them
DUMP_READS = 10_000  # reads of one channel's dumps in one go: more than any case's run gives
COLLECT_CLOCKS = 1_000_000  # fabric clocks for a playback run and the service of its dumps


async def read_bracketed(bus: RegAccess, seq_addr: int, addrs: list[int]) -> tuple[int, list[int]]:
    """(sequence word, the registers at `addrs`), read again while the sequence word at
    `seq_addr` changed across them: the words then belong to one strobe or event."""
    for _ in range(SEQ_READS):
        seq = await bus.read(seq_addr)
        words = [await bus.read(addr) for addr in addrs]
        after = await bus.read(seq_addr)
        if after == seq:
            return seq, words
    raise AssertionError(
        f"the sequence word at {seq_addr:#x} changed across {SEQ_READS} reads in a row "
        f"(last {seq} then {after})"
    )


MEAS_WORDS = (R.MEAS_CODE_PHASE_FRAC, R.MEAS_CODE_CHIP, R.MEAS_CARR_PHASE, R.MEAS_DUMP_CNT,
              R.MEAS_SAMPLE_LO, R.MEAS_SAMPLE_HI)  # fmt: skip


async def read_measurements(bus: RegAccess, channels) -> list[Measurement]:
    """The latches of `channels` as Measurements of one strobe: all read again if a strobe
    landed during the read."""
    addrs = [R.ch(k, w) for k in channels for w in MEAS_WORDS]
    _, words = await read_bracketed(bus, R.MEAS_SEQ, addrs)
    out = []
    for i in range(0, len(words), len(MEAS_WORDS)):
        frac, chip_q, carr, epoch, lo, hi = words[i : i + len(MEAS_WORDS)]
        out.append(Measurement(carr, frac, chip_q, epoch, (hi << 32) | lo))
    return out


async def read_measurement(bus: RegAccess, k: int) -> Measurement:
    """Channel k's latch as a Measurement, read again if a strobe landed during the read."""
    return (await read_measurements(bus, [k]))[0]


async def read_event(bus: RegAccess) -> tuple[int, int]:
    """(events stamped so far, sample count at the latest one), read again if an event
    landed during the read."""
    seq, (lo, hi) = await read_bracketed(bus, R.EVT_SEQ, [R.EVT_SAMPLE_LO, R.EVT_SAMPLE_HI])
    return seq, (hi << 32) | lo


async def read_dumps_now(
    bus: RegAccess, k: int, n_sums: int | None = None, last: int = 0
) -> list[Dump]:
    """Every dump slot k holds for the caller right now: `read_dump` while the slot's
    pending bit is set. `last` is the count of the dump the caller took last (0: none since
    the reset); a dump with the count taken last is dropped, its acknowledgment having gone
    out again with the read (the first one did not arrive)."""
    dumps: list[Dump] = []
    torn = 0
    for _ in range(DUMP_READS):
        if not (await bus.read(R.DUMP_PENDING) >> k) & 1:
            return dumps
        dump = await read_dump(bus, k, n_sums)
        if dump is None:
            torn += 1
            assert torn < TORN_READS, (
                f"channel {k}: head and tail differ in {torn} dump reads in a row"
            )
            continue
        torn = 0
        if dump.epoch != last:
            dumps.append(dump)
            last = dump.epoch
    raise AssertionError(f"channel {k} is still pending after {DUMP_READS} dump reads")


async def collect_dumps(
    bus: RegAccess, n_channels: int, poll_cycles: int = 20, n_sums: int | None = None
) -> list[list[Dump]]:
    """Read every dump of every channel until playback is done and nothing is pending."""
    dumps: list[list[Dump]] = [[] for _ in range(n_channels)]
    deadline = get_sim_time("ns") + COLLECT_CLOCKS * CLK_NS
    while True:
        pending = await bus.read(R.DUMP_PENDING)
        for k in range(n_channels):
            if pending & (1 << k):
                last = dumps[k][-1].epoch if dumps[k] else 0
                dumps[k].extend(await read_dumps_now(bus, k, n_sums, last))
        status = await bus.read(R.STATUS)
        if status & R.STATUS_PB_DONE and not pending:
            await ClockCycles(bus.dut.clk, 8)
            if not await bus.read(R.DUMP_PENDING):
                return dumps
        else:
            await ClockCycles(bus.dut.clk, poll_cycles)
        assert get_sim_time("ns") < deadline, (
            f"playback not done and served after {COLLECT_CLOCKS} clocks: STATUS {status:#x}, "
            f"DUMP_PENDING {pending:#x}, {[len(d) for d in dumps]} dumps read"
        )


def words_be(words) -> bytes:
    """32-bit words as the bytes a frame carries, high byte first."""
    return b"".join(int(w).to_bytes(4, "big") for w in words)


async def watch_bus(dut, log: list) -> None:
    """Append ("w", address, data) for every write and ("r", address) for every read the slave
    puts on the register bus."""
    while True:
        await RisingEdge(dut.clk)
        if int(dut.bus_we.value):
            log.append(("w", int(dut.bus_addr.value), int(dut.bus_wdata.value)))
        if int(dut.bus_re.value):
            log.append(("r", int(dut.bus_addr.value)))


class SpiMaster:
    """Bit-banged SPI master (mode 0, MSB first) for rx_spi, satisfying RegAccess.

    Transaction: the header of `fpgamodel.frame` (command byte of `regmap.CMD_*`: write,
    auto-increment, four data lanes, and the signature; two address bytes; the word count;
    the check byte), then that many 32-bit words; a read has eight dummy clocks before its
    data and ends in a CRC-16 and a closing byte, which `read_words` checks on every frame
    (`frame.check_read`); a write ends in its CRC-16 (`frame.write_frame`). The header goes
    out on lane 0; the data goes out on lane 0 and comes back on lane
    1, or with `quad` uses all four lanes, high nibble first with lane 3 the most
    significant bit. A burst longer than a frame carries goes as several frames. The master
    is asynchronous to the fabric clock, as the board's is: a transaction starts at a random
    offset from the clock (seeded by cocotb) unless the case gives one, and the default
    period, 82.6 ns, is not a multiple of it. On every clock it checks which lanes the slave
    drives, before the rising edge and again before the falling one (the slave takes and
    releases the lanes on falling edges only): none while chip select is high, during the
    header, the dummy clocks and a write's data; lane 1, or all four in a quad frame, during
    read data.

    A whole frame goes through `head` and `transfer`. The cases of malformed frames also
    build a header byte by byte and clock parts of a frame themselves (`read_clocks`,
    `raw_clocks`, `transfer` with `end=False`).
    """

    def __init__(self, dut, sck_period_ns: float = 82.6, quad: bool = False,
                 cs_high_ns: float | None = None):
        self.dut = dut
        self.half_ns = sck_period_ns / 2
        self.quad = quad
        # chip select stays high this long after a frame: by default two SCK periods, and six
        # fabric clocks at least
        self.cs_high_ns = max(4 * self.half_ns, 6 * CLK_NS) if cs_high_ns is None else cs_high_ns
        dut.spi_sck.value = 0
        dut.spi_io_i.value = 0
        dut.spi_cs_n.value = 1
        self.released_samples = 0  # read-data samples taken while the slave had let go
        self.released = b""  # of the last transfer's sampled bytes: the bits of such samples
        self._open = False  # a frame left open by transfer(..., end=False)

    def _expect_driven(self, lanes: int) -> None:
        if int(self.dut.spi_cs_n.value):
            lanes = 0  # chip select itself releases the lanes, for a glitch's length too
        driven = int(self.dut.spi_io_oe.value)
        assert driven == lanes, f"slave drives lanes {driven:04b}, expected {lanes:04b}"

    async def clock(self, out: int = 0, driven: int = 0):
        """One SCK cycle with `out` on the four lanes; returns the slave's lane outputs as
        they stood just before the rising edge, where it must drive exactly `driven`."""
        dut = self.dut
        dut.spi_io_i.value = out
        await Timer(self.half_ns, unit="ns")
        self._expect_driven(driven)
        inp = dut.spi_io_o.value
        if driven and int(dut.spi_cs_n.value):
            # a pulse on chip select at the sample: the slave has released the lanes, and the
            # pin reads its pull-down (the board constrains one on every lane) whatever the
            # slave's output register holds
            self.released_samples += 1
            inp = LogicArray("0000")
        dut.spi_sck.value = 1
        await Timer(self.half_ns, unit="ns")
        self._expect_driven(driven)  # no lane changes hands on a rising edge
        dut.spi_sck.value = 0
        return inp

    async def _byte(self, out: int) -> None:
        for i in range(8):
            await self.clock((out >> (7 - i)) & 1)

    def head(self, write: bool, addr: int, n: int, increment: bool = True,
             quad: bool | None = None) -> bytes:
        """The header bytes of a frame of `n` words at `addr`; `quad` None is the master's own
        lane mode."""
        quad = self.quad if quad is None else quad
        command = R.CMD_WRITE if write else R.CMD_READ
        command |= (R.CMD_INCR if increment else 0) | (R.CMD_QUAD if quad else 0)
        return frame.header(command, addr, n)

    def write_frame(self, addr: int, words, increment: bool = True,
                    quad: bool | None = None) -> tuple[bytes, bytes]:
        """A write frame's header, and the bytes after it: the words and the CRC-16."""
        words = [int(w) for w in words]
        head = self.head(True, addr, len(words), increment, quad)
        data = frame.write_frame(head[0], addr, words)
        assert data[:5] == head
        return head, data[5:]

    async def _begin(self, phase_ps: int | None) -> None:
        if phase_ps is None:
            phase_ps = random.randint(1, 1000 * CLK_NS - 1)  # any phase of the fabric clock
        else:
            await RisingEdge(self.dut.clk)
        await Timer(phase_ps, unit="ps")
        self._expect_driven(0)
        self.dut.spi_cs_n.value = 0
        await Timer(self.half_ns, unit="ns")

    async def end(self, hold_ps: int | None = None) -> None:
        """Raise chip select, half an SCK period after the last falling edge of SCK or
        `hold_ps` after it, and keep it high for the master's frame spacing."""
        self._open = False
        if hold_ps is None:
            await Timer(self.half_ns, unit="ns")
        else:
            await Timer(hold_ps, unit="ps")
        self.dut.spi_cs_n.value = 1
        self.dut.spi_io_i.value = 0
        await Timer(10, unit="ps")
        self._expect_driven(0)  # the lanes are released by chip select itself, at once
        await Timer(self.cs_high_ns, unit="ns")
        self._expect_driven(0)

    async def transfer(self, head: bytes, out: bytes = b"", n_in: int = 0, *,
                       quad: bool = False, dummy: int = 0, flip: int | None = None,
                       driven: bool = True, phase_ps: int | None = None,
                       end: bool = True) -> bytes:
        """One chip-select assertion, or the next piece of one that `end=False` left open:
        `head` on lane 0, `dummy` clocks nobody drives, `out` on lane 0 or with `quad` on four
        lanes, then `n_in` bytes sampled from lane 1 or from four lanes, which are returned.

        `flip` is the index of one bit, counted over `head` then `out` in the order a single
        lane carries them, that is sent inverted. With `driven=False` the slave must stay off
        the lanes during the `n_in` bytes, and what comes back is what their pull-downs give.
        A frame starts at `phase_ps` behind a fabric clock edge, or at a random phase.
        `released` then holds, for each returned byte, the bits sampled under a pulse on chip
        select: not the slave's, but the pull-downs' zeros.
        """
        sent = bytearray(head + out)
        if flip is not None:
            sent[flip // 8] ^= 0x80 >> (flip % 8)
        if not self._open:
            await self._begin(phase_ps)
            self._open = True
        for byte in sent[:len(head)]:
            await self._byte(byte)
        for _ in range(dummy):
            await self.clock()
        for byte in sent[len(head):]:
            if quad:
                await self.clock(byte >> 4)
                await self.clock(byte & 0xF)
            else:
                await self._byte(byte)
        lanes = (0b1111 if quad else 0b0010) if driven else 0
        data, released = bytearray(), bytearray()
        for _ in range(n_in):
            byte = mask = 0
            for _ in range(2 if quad else 8):
                before = self.released_samples
                lanes_in = await self.clock(driven=lanes)
                let_go = self.released_samples != before
                if quad:
                    byte, mask = (byte << 4) | int(lanes_in), (mask << 4) | (0xF * let_go)
                else:
                    byte, mask = (byte << 1) | int(lanes_in[1]), (mask << 1) | let_go
            data.append(byte if driven else 0)
            released.append(mask)
        self.released = bytes(released)
        if end:
            await self.end()
        return bytes(data)

    async def write_words(self, addr: int, words, increment: bool = True, quad: bool | None = None) -> None:
        quad = self.quad if quad is None else quad
        words = list(words)
        for at, n in frame.chunks(addr, len(words), increment):
            head, out = self.write_frame(at, words[:n], increment, quad)
            await self.transfer(head, out, quad=quad)
            words = words[n:]

    async def read_words(self, addr: int, n: int, increment: bool = True, quad: bool | None = None) -> list[int]:
        quad = self.quad if quad is None else quad
        words: list[int] = []
        for at, count in frame.chunks(addr, n, increment):
            head = self.head(False, at, count, increment, quad)
            data = await self.transfer(head, n_in=4 * count + 3, quad=quad, dummy=8)
            words += frame.check_read(head, data)  # raises FrameError
        return words

    async def write(self, addr: int, data: int) -> None:
        await self.write_words(addr, [data])

    async def read(self, addr: int) -> int:
        return (await self.read_words(addr, 1))[0]

    async def read_clocks(self, n: int, clocks: int, quad: bool) -> None:
        """`clocks` more clocks of a read of `n` words whose header is out, sampled by
        nobody: the slave must be on its lanes from the eighth on, through the words, the
        CRC-16 and the closing byte, and off them before and after."""
        per_word = 8 if quad else 32
        answered = range(8, 8 + n * per_word + 3 * per_word // 4)
        lanes = 0b1111 if quad else 0b0010
        for clock in range(clocks):
            await self.clock(driven=lanes if clock in answered else 0)

    # ---- malformed transactions ----
    async def abort_mid_word(self, addr: int, data: int) -> None:
        """A write cut short by CS after two data bytes."""
        await self.transfer(self.head(True, addr, 1, quad=False), words_be([data])[:2])

    async def abort_in_header(self, addr: int) -> None:
        """A write whose CS rises after the command byte and the first address byte."""
        await self.transfer(self.head(True, addr, 1, quad=False)[:2])

    async def read_words_aborted(self, addr: int, n_full: int, extra_bytes: int) -> list[int]:
        """A read burst cut short by CS `extra_bytes` into word n_full + 1."""
        data = await self.transfer(self.head(False, addr, n_full + 1, quad=False),
                                   n_in=4 * n_full + extra_bytes, dummy=8)
        return [int.from_bytes(data[i:i + 4], "big") for i in range(0, 4 * n_full, 4)]

    async def read_header_only(self, addr: int, quad: bool = False) -> None:
        """A read whose CS rises right after the header's check byte: no dummy clock, no
        data."""
        await self.transfer(self.head(False, addr, 1, quad=quad))

    async def write_with_slipped_clock(self, addr: int, data: int) -> None:
        """A whole single-word write behind one stray clock: every bit lands a place late."""
        await self.transfer(b"", end=False)
        await self.clock(0)
        await self.transfer(*self.write_frame(addr, [data], increment=False, quad=False))

    async def raw_clocks(self, lanes) -> None:
        """One chip-select assertion of clocks with these levels on the four lanes, one entry
        a clock, the slave expected to drive nothing."""
        await self._begin(None)
        for value in lanes:
            await self.clock(value)
        await self.end()

    async def raw_frame(self, data: bytes) -> None:
        """Bytes on lane 0 in one chip-select assertion, the slave expected to drive nothing."""
        await self.transfer(data)

    async def write_words_cs_glitch(self, addr: int, words, glitch_clocks: int) -> None:
        """An auto-increment write burst with CS pulsed high for `glitch_clocks` fabric clocks
        after the first word; the slave then takes the following bytes for a new header."""
        head, out = self.write_frame(addr, words, quad=False)
        await self.transfer(head, out[:4], end=False)
        await Timer(self.half_ns, unit="ns")
        self.dut.spi_cs_n.value = 1
        await Timer(glitch_clocks * CLK_NS, unit="ns")
        self.dut.spi_cs_n.value = 0
        await Timer(self.half_ns, unit="ns")
        await self.transfer(b"", out[4:])
