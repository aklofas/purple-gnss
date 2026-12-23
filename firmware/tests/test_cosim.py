"""The board-test programs, built for the host, run one pass each against the simulated
receiver behind its SPI slave, every frame clocked through the slave's pins, and the checkers
that read the Nucleo console on the bench judge the pass."""

import json
import os
import subprocess
import sys

import pytest
from conftest import BUILD, FIRMWARE, make, needs_captures

from tb.conftest import RTL_SOURCES, SMALL, build, run_cocotb

COSIM = FIRMWARE / "tests" / "cosim"
TARGET = FIRMWARE / "targets" / "nucleo-h723zg"
OUT = BUILD / "cosim"
sys.path[:0] = [str(FIRMWARE / "tools"), str(COSIM)]  # the simulator's Python gets this path

import check
import check_l5


def corrupt_passes(lines: list[str], expected: dict, n_channels: int, build_id: int, options: str) -> bool:
    """corrupt.c judges itself: its last line of a run, no check that failed, and the
    eight-word read passed (the co-simulation's clock is a rated one)."""
    print("\n".join(lines))
    return ("corrupt: PASS" in lines and "a read of eight words: passed" in lines
            and not any("FAIL" in line for line in lines))  # fmt: skip


RUNS = [
    # program, data lanes, the checker's function, its expected file, the core's parameters
    ("playback", 1, check.check, "expected.json", {"N_CHANNELS": 2}),
    ("playback", 4, check.check, "expected.json", {"N_CHANNELS": 2}),
    ("playback", 1, check.check, "expected.json", {"N_CHANNELS": 2, **SMALL}),  # an image built ca
    ("playback", 1, check.check, "expected.json", {"N_CHANNELS": 1}),
    ("playback_l5", 1, check_l5.check_pass, "expected_l5.json", {"N_CHANNELS": 2}),
    ("playback_l5", 4, check_l5.check_pass, "expected_l5.json", {"N_CHANNELS": 2}),
    ("playback_l5", 1, check_l5.check_pass, "expected_l5.json", {"N_CHANNELS": 1}),
    ("playback_l5", 4, check_l5.check_pass, "expected_l5.json", {"N_CHANNELS": 17}),  # a slot past 15
    ("corrupt", 1, corrupt_passes, None, {"N_CHANNELS": 1}),
    ("corrupt", 4, corrupt_passes, None, {"N_CHANNELS": 1}),
]


@pytest.fixture(scope="module")
def data():
    """The headers the playback programs are built with, and the model's dumps beside them."""
    needs_captures()
    run = make("data", "PILOT=l5")
    assert run.returncode == 0, run.stdout + run.stderr


@pytest.mark.parametrize(
    ("program", "lanes", "judge", "expected", "parameters"),
    RUNS,
    ids=[f"{r[0]}-{r[1]}-{'-'.join(f'{k}{v}' for k, v in r[4].items())}" for r in RUNS],
)
def test_a_pass_against_the_simulated_core(program, lanes, judge, expected, parameters, data, capsys):
    OUT.mkdir(parents=True, exist_ok=True)
    # the program's source beside the host's link.h, so that its #include "link.h" finds that one
    for source in (TARGET / f"{program}.c", COSIM / "link.h"):
        (OUT / source.name).write_text(source.read_text())
    exe = OUT / f"{program}-{lanes}"
    subprocess.run(
        ["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-Wno-unused-function",
         f"-DLINK_QUAD={int(lanes == 4)}", f"-I{FIRMWARE / 'link'}", f"-I{BUILD}", "-o", str(exe),
         str(OUT / f"{program}.c"), str(FIRMWARE / "link" / "fpga_link.c")],
        check=True,
    )  # fmt: skip
    console = OUT / f"{program}-{lanes}-{'-'.join(str(v) for v in parameters.values())}.console"
    console.unlink(missing_ok=True)
    os.environ["COSIM_PROGRAM"], os.environ["COSIM_CONSOLE"] = str(exe), str(console)
    run_cocotb(build("rx_spi", RTL_SOURCES, parameters), "rx_spi", "cocotb_cosim", "program_runs_a_pass")
    passes = check.log_passes(console.read_text())
    assert len(passes) == 1, console.read_text()
    # the row asked for: the core's channel count, the simulation's BUILD_ID of 0 and the
    # line the host's link.h prints for the program
    good = judge(
        passes[0],
        json.loads((BUILD / expected).read_text()) if expected else {},
        parameters["N_CHANNELS"],
        0,
        f"OPTIONS nucleo-evn-{program.replace('_', '-')} host simulation",
    )
    assert good, capsys.readouterr().out
