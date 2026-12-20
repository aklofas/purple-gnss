import os

import pytest

from tb.conftest import RTL, TB, build, needs_captures, needs_pilot_captures, run_cocotb

SOURCES = [RTL / "channel.v", RTL / "ch_slot.v", RTL / "playback.v", RTL / "event_stamp.v", RTL / "rx_core.v",
           RTL / "cdc_fifo.v", RTL / "spi_slave.v", RTL / "rx_spi.v", TB / "tb_rx_spi.v"]  # fmt: skip
slow = pytest.mark.skipif(
    not os.environ.get("FPGA_SLOW"), reason="set FPGA_SLOW=1 for the closed-loop RTL run"
)


@needs_captures
@slow
def test_closed_loop_rtl():
    runner = build("tb_rx_spi", SOURCES, {"N_CHANNELS": 1})
    run_cocotb(runner, "tb_rx_spi", "tb.cocotb_loop", "closed_loop_rtl")


@needs_pilot_captures
@slow
def test_closed_loop_rtl_pilot():
    runner = build("tb_rx_spi", SOURCES, {"N_CHANNELS": 1, "CODE_LEN": 10230, "DATA_CODE": 1})
    run_cocotb(runner, "tb_rx_spi", "tb.cocotb_loop", "closed_loop_rtl_pilot")
