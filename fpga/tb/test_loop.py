import os

import pytest

from tb.conftest import PILOT, TB, needs_captures, needs_pilot_captures, run_scheduled, schedule

slow = pytest.mark.skipif(
    not os.environ.get("FPGA_SLOW"), reason="set FPGA_SLOW=1 for the closed-loop RTL run"
)

# build name: (top level, parameters, cases)
BUILDS = {
    "n1": (
        "tb_rx_spi",
        {"N_CHANNELS": 1},
        [pytest.param("closed_loop_rtl", marks=[needs_captures, slow])],
    ),
    "pilot": (
        "tb_rx_spi",
        {"N_CHANNELS": 1, **PILOT},
        [pytest.param("closed_loop_rtl_pilot", marks=[needs_pilot_captures, slow])],
    ),
}


@pytest.mark.parametrize(("build", "case"), schedule(BUILDS))
def test_closed_loop(build, case):
    run_scheduled(BUILDS, "tb.cocotb_loop", build, case, (TB / "tb_rx_spi.v",))
