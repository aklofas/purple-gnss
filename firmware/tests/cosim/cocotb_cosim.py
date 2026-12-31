"""Serve a host-built bench program (cosim/board_cosim.c) from the simulated receiver behind its
SPI slave.

The program is the SPI master: each line it prints is one frame, byte for byte what its
register layer would hand the OCTOSPI, and it is clocked through rx_spi's pins by the
bench's SPI master. The answer to a frame carries the simulation's time at the frame's end,
which is the program's clock: one tick is a nanosecond, a sample ten.

The board-test programs' short frames run at the pace of the bench's slowest link (one data
lane at 64 MHz / 15 against a fabric clock near 38.6 MHz, about nine fabric clocks per bit),
so dumps land between and inside the service reads as they would there; the long code and
sample loads run at the rated clock. The service program's frames all run at the rated
clock, on the pins' samples: valid on every clock and both inputs at code 0, as the EVN's
top level has them with nothing connected.

Every frame is written to the file COSIM_FRAMES names, a line each: W or R, the address,
the words, the lanes, when it began and ended in nanoseconds, a write's bytes as they went
out (or -), the five header bytes the program asked for, and for a write when its last
SCK edge fell (or -). Beside the frames the file
has a line "D slot nanoseconds" for every dump of the service's slots, at the clock edge
after the slot's dump strobe rose, and as its last line "S" with the slave's four counters
(rejected frames, overruns, underruns, write frames that failed), read from the slave
itself. COSIM_HOLD ("address nth
nanoseconds") keeps the nth write frame to an address back that long; COSIM_DAMAGE
("address nth byte bit") flips a bit of its bytes after the header, COSIM_CUT ("address
nth") ends it after three bytes of its header, and COSIM_DAMAGE_READ flips
a bit of the answer to the nth read frame from an address. COSIM_EDGE is the period
in nanoseconds of the rising edges on the event input, which the program is told as well;
with COSIM_EDGES_OFF the input stays low all the same.
"""

import os
import subprocess

import cocotb
from cocotb.triggers import First, RisingEdge, Timer
from cocotb.utils import get_sim_time

from fpgamodel import frame
from fpgamodel import regmap as R
from tb.cocotb_spi import RATED_NS, start
from tb.support import CLK_NS, SpiMaster

SLOW_NS = 9 * CLK_NS
SHORT = 4 * 16 + 3  # data bytes: longer frames are the loads


def now_ns(up: bool = False) -> int:
    """The simulation's time in whole nanoseconds: rounded down for an instant something
    had not happened by, up for one by which it had."""
    ps = int(get_sim_time("ps"))
    return -(-ps // 1000) if up else ps // 1000


def numbers(name: str, base: int = 10) -> list[int]:
    """The environment's COSIM_HOLD, COSIM_DAMAGE, COSIM_CUT or COSIM_DAMAGE_READ: an
    address in hexadecimal, then numbers."""
    f = os.environ.get(name, "").split()
    return [int(f[0], 16), *(int(x, base) for x in f[1:])] if f else []


async def serve(dut, master, max_transfers: int, dumps: bool = False) -> None:
    """Run the program to its end, each of its frames through master(data bytes); with
    `dumps`, every slot's dumps are logged beside the frames."""
    hold, damage, damage_read = numbers("COSIM_HOLD"), numbers("COSIM_DAMAGE"), numbers("COSIM_DAMAGE_READ")
    cut = numbers("COSIM_CUT")
    written: dict[int, int] = {}  # write frames so far, by address
    read: dict[int, int] = {}  # and read frames
    rise = None  # the dump line's newest rise that the program has not been told

    async def watch():
        nonlocal rise
        while True:
            await RisingEdge(dut.dump_irq)
            rise = now_ns()

    cocotb.start_soon(watch())
    landed: list[str] = []  # dumps since the last line of the log

    async def dumps_of(k: int):
        while True:
            await RisingEdge(dut.core.g[k].slot.dump)
            landed.append(f"D {k} {now_ns()}\n")

    for k in range(int(dut.N_CHANNELS.value) if dumps else 0):
        cocotb.start_soon(dumps_of(k))
    # the program and the simulation take turns: each waits for the other's line
    proc = subprocess.Popen(  # noqa: ASYNC220
        [os.environ["COSIM_PROGRAM"]], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    )
    try:
        with open(os.environ["COSIM_FRAMES"], "w") as log:  # noqa: ASYNC230
            for _ in range(max_transfers):
                line = proc.stdout.readline()
                if not line:
                    break
                f = line.split()
                if f[0] == "I":
                    if int(f[1]) and not int(dut.dump_irq.value):
                        await First(RisingEdge(dut.dump_irq), Timer(int(f[1]), unit="ns"))
                        await Timer(10, unit="ps")  # the watcher has seen the edge
                    told, rise = rise, None
                    answer = f"{int(dut.dump_irq.value)} {-1 if told is None else told} "
                else:
                    head = bytes.fromhex(f[1])
                    assert len(head) == 5
                    quad = bool(head[0] & R.CMD_QUAD)
                    addr = head[1] << 8 | head[2]
                    began, last = now_ns(), "-"
                    if f[0] == "W":
                        out = bytearray.fromhex(f[2])
                        n_words = (len(out) - 2) // 4
                        written[addr] = written.get(addr, 0) + 1
                        if hold and (addr, written[addr]) == tuple(hold[:2]):
                            await Timer(hold[2], unit="ns")
                        if damage and (addr, written[addr]) == tuple(damage[:2]):
                            out[damage[2]] ^= 1 << damage[3]
                        if cut and (addr, written[addr]) == tuple(cut):
                            await master(len(out)).transfer(head[:3])  # no frame to the slave
                        else:
                            spi = master(len(out))
                            await spi.transfer(head, bytes(out), quad=quad, end=False)
                            last = now_ns()
                            await spi.end()
                        answer, sent = "", out.hex()
                    else:
                        n = int(f[2])
                        n_words = (n - 3) // 4
                        # the slave answers a header that passes its two checks, and no other
                        answered = (head[0] & R.CMD_SIGNATURE_MASK == R.CMD_SIGNATURE
                                    and frame.crc8(head[:4]) == head[4])
                        got = bytearray(await master(n).transfer(head, n_in=n, quad=quad, dummy=8, driven=answered))
                        read[addr] = read.get(addr, 0) + 1
                        if damage_read and (addr, read[addr]) == tuple(damage_read[:2]):
                            got[damage_read[2]] ^= 1 << damage_read[3]
                        answer, sent = got.hex() + " ", ""
                    ended = now_ns(up=True)
                    log.writelines(landed)
                    landed.clear()
                    kind, lanes = f[0], 4 if quad else 1
                    log.write(f"{kind} {addr:04X} {n_words} {lanes} {began} {ended} {sent or '-'} {head.hex()} {last}\n")
                proc.stdin.write(f"{answer}{now_ns(up=True)}\n")
                proc.stdin.flush()
            else:
                raise AssertionError(f"the program made {max_transfers} transfers and did not end")
            counters = (dut.bad_frames, dut.overruns, dut.underruns, dut.wr_failed)
            log.write("S " + " ".join(str(int(c.value)) for c in counters) + "\n")
        assert proc.wait(timeout=10) == 0
    finally:
        proc.kill()
        proc.stdin.close()
        proc.stdout.close()


@cocotb.test()
async def program_runs_a_pass(dut):
    await start(dut)
    slow, fast = SpiMaster(dut, SLOW_NS), SpiMaster(dut, RATED_NS)
    # a pass makes a few hundred transfers; a program that never ends polls 100,000 times
    await serve(dut, lambda n: slow if n <= SHORT else fast, 5_000)


@cocotb.test()
async def program_runs_the_service(dut):
    await start(dut)
    dut.pin_valid.value = 1
    edge = int(os.environ.get("COSIM_EDGE") or 0)
    if edge and not os.environ.get("COSIM_EDGES_OFF"):

        async def edges():
            while True:
                dut.evt_in.value = 1
                await Timer(edge // 2, unit="ns")
                dut.evt_in.value = 0
                await Timer(edge - edge // 2, unit="ns")

        cocotb.start_soon(edges())
    rated = SpiMaster(dut, RATED_NS)
    # a run of forty dumps a slot makes a few thousand
    await serve(dut, lambda n: rated, 40_000, dumps=True)
