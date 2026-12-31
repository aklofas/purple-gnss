"""The board-test programs' own diagnosis of a call that failed. No simulated core fails a
frame, so the programs are built for the host with the link's calls stood in for
(`tests/host/bench_host.c`), which fail where a test asks."""

import subprocess

import pytest
from conftest import FIRMWARE

from hostcc import host_cc
from linklib import BAD_CLOSE, BAD_CRC, GAP, OK, SEEN, TIMEOUT, TORN

TARGET = FIRMWARE / "targets" / "nucleo-h723zg"
DATA = """\
#define N_SAMPLES 64u
#define CARR_STEP_WORD 1u
#define CODE_STEP_WORD 1u
#define CODE_STEP_HI_WORD 0u
#define CODE_FRAC_WORD 0u
#define CODE_CHIP_WORD 0u
#define CODE_LEN_CHIPS 1023u
#define PILOT_SIGNAL "L5"
#define PILOT_PRN 18u
#define CA_PRN 18u
#define PILOT_CODE_LEN_CHIPS 10230u
#define CA_CARR_STEP_WORD 1u
#define CA_CODE_STEP_WORD 1u
#define CA_CODE_FRAC_WORD 0u
#define CA_CODE_CHIP_WORD 0u
#define CA_CODE_LEN_CHIPS 1023u
static const uint32_t code_words[32], data_words[320], sample_words[2];
static const uint32_t pilot_words[320], sample_words1[2], ca_code_words[32], ca_data_words[32], sample_words0[2];
"""


@pytest.fixture(scope="module")
def programs(tmp_path_factory):
    """Each program built once, and a function that runs one for a pass with the failures
    asked for: the lines of its console."""
    directory = tmp_path_factory.mktemp("bench")
    (directory / "data.h").write_text(DATA)
    built = {}

    def run(name: str, **failures: str) -> list[str]:
        if name not in built:
            built[name] = directory / name
            host_cc(f"-I{TARGET}", f"-I{FIRMWARE / 'link'}", f"-I{directory}", '-DPILOT_DATA_H="data.h"',
                    "-o", built[name], TARGET / f"{name}.c", TARGET / "report.c",
                    FIRMWARE / "tests" / "cosim" / "board_cosim.c", FIRMWARE / "tests" / "host" / "bench_host.c")  # fmt: skip
        console = directory / "console"
        console.unlink(missing_ok=True)
        env = {"COSIM_CONSOLE": str(console), **failures}
        ran = subprocess.run([built[name]], env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                             check=False)  # fmt: skip
        assert ran.returncode == 0, ran
        return console.read_text().splitlines()

    return run


CLOSING = "closing byte of a read nobody answered is not a complement"


def test_corrupt_judges_no_byte_of_a_raw_read_that_failed(programs):
    lines = programs("corrupt")
    assert [line for line in lines if line.startswith(CLOSING)] == [CLOSING + " 0x00000001 ok"]
    # a read that failed left no byte to judge: its own line, and no closing byte's
    lines = programs("corrupt", BENCH_RAW_READ=str(TIMEOUT))
    assert not [line for line in lines if line.startswith(CLOSING)]
    (failed,) = (line for line in lines if line.startswith("RAW_FAILED "))
    assert failed.endswith(f" 0x{TIMEOUT:08X}")
    assert lines[-2] == "corrupt: FAIL"


@pytest.mark.parametrize(
    "status, words",
    [
        (OK, "passed"),
        (BAD_CRC, "failed on the CRC-16"),
        (BAD_CLOSE, "failed on the closing byte"),
        (TIMEOUT, "failed: no answer in time"),
        (9, "failed with status 0x00000009"),
    ],
)
def test_corrupt_names_how_its_read_of_eight_words_ended(programs, status, words):
    lines = programs("corrupt", BENCH_EIGHT=str(status))
    assert [line for line in lines if line.startswith("a read of eight words: ")] == ["a read of eight words: " + words]


@pytest.mark.parametrize("name", ["playback", "playback_l5"])
def test_a_playback_prints_a_dump_s_take_that_failed(programs, name):
    def failed(script: str) -> list[str]:
        lines = programs(name, BENCH_TAKE=script)
        assert sum(" dump 0x" in line for line in lines) % 3 == 0  # every dump was taken in the end
        return [line for line in lines if "_FAILED " in line]

    assert failed("") == []
    # a torn read and a dump seen again are tried again, and a gap is a dump: no failure
    assert failed(f"{TORN},{OK},{SEEN},{GAP}") == []
    # an acknowledgment whose write failed: the same dump comes at the next poll, and
    # without the line nothing would say that a call failed
    # (the pilot's program takes its two slots' dumps in turn, the last slot of the image
    # being the pilot's)
    second = 0 if name == "playback" else 1
    assert failed(f"{OK},{TIMEOUT},{OK}") == [f"DUMP_FAILED 0x{second:08X} 0x{TIMEOUT:08X}"]
    # a slot's first failure is the one named
    assert failed(f"{TIMEOUT},{BAD_CRC},{TORN},{BAD_CLOSE}") == (
        [f"DUMP_FAILED 0x00000000 0x{TIMEOUT:08X}"]
        if name == "playback"
        else [f"DUMP_FAILED 0x00000000 0x{TIMEOUT:08X}", f"DUMP_FAILED 0x00000001 0x{BAD_CRC:08X}"]
    )
