import pytest

from tb.conftest import (
    TB,
    env_switch,
    needs_captures,
    needs_pilot_captures,
    run_scheduled,
    schedule,
)

slow = pytest.mark.skipif(
    not env_switch("FPGA_SLOW"), reason="set FPGA_SLOW=1 for the closed-loop RTL run"
)

# build name: (top level, parameters, cases)
BUILDS = {
    "n1": (
        "tb_rx_spi",
        {"N_CHANNELS": 1},
        [
            pytest.param("closed_loop_rtl", marks=[needs_captures, slow]),
            pytest.param("closed_loop_rtl_pilot", marks=[needs_pilot_captures, slow]),
        ],
    ),
    # two channels, and sample memories for 4.7 s
    "n2": (
        "tb_rx_spi",
        {"N_CHANNELS": 2, "MAX_WORDS": 7_200_000},
        [pytest.param("common_latch_rtl", marks=[needs_captures, needs_pilot_captures, slow])],
    ),
}


@pytest.mark.parametrize(("build", "case"), schedule(BUILDS))
def test_closed_loop(build, case):
    run_scheduled(BUILDS, "tb.cocotb_loop", build, case, (TB / "tb_rx_spi.v",))
