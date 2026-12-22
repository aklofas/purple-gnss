"""The core refuses the parameter values its register map cannot address, in the simulator
the benches use and in the synthesis tool the board build uses; and the board's top level
hands the identity word it is built with down to the core."""

import json
import shutil
import subprocess

import pytest

from tb.conftest import RTL, RTL_SOURCES, skip_or_fail

SOURCES = [str(source) for source in RTL_SOURCES]


def icarus(name: str, value: int) -> subprocess.CompletedProcess:
    cmd = ["iverilog", "-g2012", "-s", "rx_core", f"-Prx_core.{name}={value}", "-o", "/dev/null"]
    return subprocess.run(cmd + SOURCES, capture_output=True, text=True, check=False)


def need_yosys() -> None:
    """Skip a case without Yosys on the path, or fail it in a gate run."""
    if shutil.which("yosys") is None:
        skip_or_fail("yosys is not on the path")


def yosys(name: str, value: int) -> subprocess.CompletedProcess:
    need_yosys()
    script = (
        f"read_verilog {' '.join(SOURCES)}; chparam -set {name} {value} rx_core; "
        "hierarchy -check -top rx_core"
    )
    cmd = ["yosys", "-q", "-p", script]
    return subprocess.run(cmd, capture_output=True, text=True, check=False)


@pytest.mark.parametrize("tool", [icarus, yosys])
@pytest.mark.parametrize(
    ("name", "highest"), [("N_CHANNELS", 32), ("CODE_LEN", 16352)], ids=["channels", "code"]
)
def test_a_parameter_past_the_map_does_not_elaborate(tool, name, highest):
    assert tool(name, highest).returncode == 0
    refused = tool(name, highest + 1)
    assert refused.returncode != 0
    assert f"{name} above {highest} is not supported" in refused.stdout + refused.stderr


@pytest.mark.parametrize("gate", [None, "", "0", "1"])
def test_a_missing_yosys_skips_and_fails_under_the_gate(monkeypatch, gate):
    monkeypatch.setattr(shutil, "which", lambda *args, **kwargs: None)
    if gate is None:
        monkeypatch.delenv("PYRX_REQUIRE_CAPTURES", raising=False)
    else:
        monkeypatch.setenv("PYRX_REQUIRE_CAPTURES", gate)
    outcome = pytest.fail.Exception if gate == "1" else pytest.skip.Exception
    # both are caught: a skip left to pass through would end this test as skipped
    with pytest.raises((pytest.fail.Exception, pytest.skip.Exception), match="yosys") as raised:
        yosys("N_CHANNELS", 32)
    assert isinstance(raised.value, outcome)


def test_the_board_top_level_hands_its_build_id_to_the_core(tmp_path):
    need_yosys()
    top, out = RTL.parent / "targets" / "evn" / "top.v", tmp_path / "top.json"
    script = (
        f"read_verilog {' '.join(SOURCES)} {top}; chparam -set BUILD_ID 32'h12345671 top; "
        f"hierarchy -top top; proc; write_json {out}"
    )
    subprocess.run(["yosys", "-q", "-p", script], capture_output=True, text=True, check=True)
    modules = json.loads(out.read_text())["modules"].values()
    cores = [m for m in modules if m["attributes"].get("hdlname") == "rx_core"]
    assert len(cores) == 1
    assert int(cores[0]["parameter_default_values"]["BUILD_ID"], 2) == 0x1234_5671
