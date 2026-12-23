"""Serve a host-built bench program (cosim/board_cosim.c) from the simulated receiver behind its
SPI slave.

The program is the SPI master: each line it prints is one frame, byte for byte what its
register layer would hand the OCTOSPI, and it is clocked through rx_spi's pins by the
bench's SPI master. A short frame runs at the pace of the bench's slowest link (one data
lane at 64 MHz / 15 against a fabric clock near 38.6 MHz, about nine fabric clocks per bit),
so dumps land between and inside the service reads as they would there; the long code and
sample loads run at the rated clock.
"""

import os
import subprocess

import cocotb

from fpgamodel import frame
from fpgamodel import regmap as R
from tb.cocotb_spi import RATED_NS, start
from tb.support import CLK_NS, SpiMaster

SLOW_NS = 9 * CLK_NS
SHORT = 4 * 16 + 3  # data bytes: longer frames are the loads
MAX_TRANSFERS = 5_000  # a pass makes a few hundred; a program that never ends polls 100,000 times


@cocotb.test()
async def program_runs_a_pass(dut):
    await start(dut)
    slow, fast = SpiMaster(dut, SLOW_NS), SpiMaster(dut, RATED_NS)
    # the program and the simulation take turns: each waits for the other's line
    proc = subprocess.Popen(  # noqa: ASYNC220
        [os.environ["COSIM_PROGRAM"]], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    )
    try:
        for _ in range(MAX_TRANSFERS):
            line = proc.stdout.readline()
            if not line:
                break
            f = line.split()
            head = bytes.fromhex(f[1])
            assert len(head) == 5
            quad = bool(head[0] & R.CMD_QUAD)
            if f[0] == "W":
                out = bytes.fromhex(f[2])
                await (slow if len(out) <= SHORT else fast).transfer(head, out, quad=quad)
            else:
                n = int(f[2])
                # the slave answers a header that passes its two checks, and no other
                answered = (head[0] & R.CMD_SIGNATURE_MASK == R.CMD_SIGNATURE
                            and frame.crc8(head[:4]) == head[4])
                got = await (slow if n <= SHORT else fast).transfer(
                    head, n_in=n, quad=quad, dummy=8, driven=answered)
                proc.stdin.write(got.hex() + "\n")
                proc.stdin.flush()
        else:
            raise AssertionError(f"the program made {MAX_TRANSFERS} transfers and did not end its pass")
        assert proc.wait(timeout=10) == 0
    finally:
        proc.kill()
