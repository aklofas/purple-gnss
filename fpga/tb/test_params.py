"""The core refuses the parameter values its register map cannot address, in the simulator
the benches use and in the synthesis tool the board build uses."""

import shutil
import subprocess

import pytest

from tb.conftest import RTL

SOURCES = [str(RTL / name) for name in ("channel.v", "ch_slot.v", "playback.v", "event_stamp.v", "rx_core.v")]


def icarus(name: str, value: int) -> subprocess.CompletedProcess:
    cmd = ["iverilog", "-g2012", "-s", "rx_core", f"-Prx_core.{name}={value}", "-o", "/dev/null"]
    return subprocess.run(cmd + SOURCES, capture_output=True, text=True, check=False)


def yosys(name: str, value: int) -> subprocess.CompletedProcess:
    script = (
        f"read_verilog {' '.join(SOURCES)}; chparam -set {name} {value} rx_core; "
        "hierarchy -check -top rx_core"
    )
    cmd = ["yosys", "-q", "-p", script]
    return subprocess.run(cmd, capture_output=True, text=True, check=False)


needs_yosys = pytest.mark.skipif(shutil.which("yosys") is None, reason="yosys is not on the path")


@pytest.mark.parametrize("tool", [icarus, pytest.param(yosys, marks=needs_yosys)])
@pytest.mark.parametrize(
    ("name", "highest"), [("N_CHANNELS", 16), ("CODE_LEN", 16384)], ids=["channels", "code"]
)
def test_a_parameter_past_the_map_does_not_elaborate(tool, name, highest):
    assert tool(name, highest).returncode == 0
    refused = tool(name, highest + 1)
    assert refused.returncode != 0
    assert f"{name} above {highest} is not supported" in refused.stdout + refused.stderr
