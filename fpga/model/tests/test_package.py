import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import skip_or_fail

import fpgamodel


def test_version():
    assert fpgamodel.__version__ == "0.1.0"


def test_ruff_is_clean():
    ruff = shutil.which("ruff", path=str(Path(sys.executable).parent))
    if ruff is None:
        skip_or_fail("ruff not installed")
    root = Path(__file__).resolve().parents[2]  # fpga/
    run = subprocess.run(
        [ruff, "check", "--no-cache", str(root)], capture_output=True, text=True, check=False
    )
    assert run.returncode == 0, run.stdout


def test_a_missing_ruff_skips_and_fails_under_the_gate(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda *args, **kwargs: None)
    for off in (None, "", "0"):
        if off is None:
            monkeypatch.delenv("PYRX_REQUIRE_CAPTURES", raising=False)
        else:
            monkeypatch.setenv("PYRX_REQUIRE_CAPTURES", off)
        with pytest.raises(pytest.skip.Exception):
            test_ruff_is_clean()
    monkeypatch.setenv("PYRX_REQUIRE_CAPTURES", "1")
    # a skip is caught too: left to pass through, it would end this test as skipped
    with pytest.raises((pytest.fail.Exception, pytest.skip.Exception), match="ruff") as raised:
        test_ruff_is_clean()
    assert isinstance(raised.value, pytest.fail.Exception)


def test_regmap_names_the_link_and_the_dump_burst():
    from fpgamodel import regmap as R

    assert R.VERSION_QUAD_LINK | R.VERSION_EVENT_STAMP == 0x000C0000
    assert R.VERSION_CHECKED_FRAMES == 0x00100000
    assert R.DUMP_BURST == R.DUMP_HEAD and R.IE - R.DUMP_HEAD == 1
    assert (R.CMD_READ, R.CMD_WRITE, R.CMD_INCR, R.CMD_QUAD) == (0x01, 0x81, 0x40, 0x20)
    assert (R.CMD_SIGNATURE, R.CMD_SIGNATURE_MASK) == (0b00001, 0x1F)
    assert (R.CMD_WRITE_FLAG, R.CMD_INCR_FLAG, R.CMD_QUAD_FLAG) == (0x80, 0x40, 0x20)
    assert (R.LINK_STATUS, R.EVT_CTRL, R.EVT_MISSED) == (0x0F, 0x200, 0x204)
    assert (R.CH_INTEG, R.CODE_STEP_HI) == (0x0D, 0x0E)


def test_regmap_0x0500_sizes_the_dump_burst_by_the_build():
    from fpgamodel import regmap as R

    assert R.VERSION_BASE == 0x0500 and R.VERSION_ALL == 0x001F0500
    assert (R.CODE_LEN_MAX, R.N_SUMS, R.CODE_EPOCHS) == (0x10, 0x11, 0x12)
    assert (R.CH_CODE_LEN, R.CH_CODE_LEN_MIN) == (0x36, 4)
    assert R.BUILD_ID == 0x13
    assert (R.N_INPUTS, R.INPUT_FMT) == (0x14, 0x15) and not hasattr(R, "CTRL_SAMPLE_IQ")
    assert [R.pb_addr(0), R.pb_data(0), R.pb_addr(1), R.pb_data(1)] == [0x100, 0x101, 0x110, 0x111]
    assert [R.ch_ctrl(), R.ch_ctrl(False, 1), R.ch_ctrl(True, 1)] == [1, 4, 5]
    assert R.CH_CTRL_INTEG_RESTART == 2 and R.ch_ctrl(True, 1, restart=True) == 7
    # the sums follow the head; a build with a data code has two more, and the tail is the
    # first offset after the build's sums
    assert (R.IE, R.QL, R.IPD, R.QPD) == (0x10, 0x15, 0x16, 0x17)
    assert R.dump_tail(6) == 0x16 and R.dump_tail(8) == 0x18
    assert R.dump_burst_words(6) == 8 and R.dump_burst_words(8) == 10
    for n_sums in (6, 8):
        assert R.DUMP_HEAD + R.dump_burst_words(n_sums) - 1 == R.dump_tail(n_sums)
    assert R.DUMP_BLOCK_END == 0x2F
    meas = (
        R.MEAS_CODE_PHASE_FRAC, R.MEAS_CODE_CHIP, R.MEAS_CARR_PHASE,
        R.MEAS_DUMP_CNT, R.MEAS_SAMPLE_LO, R.MEAS_SAMPLE_HI,
    )  # fmt: skip
    assert meas == tuple(range(0x30, 0x36))
    assert R.CODE_WR_DATA_CODE == 0x200
    assert not hasattr(R, "EPOCH_TAIL") and not hasattr(R, "DUMP_BURST_WORDS")
    # a dump is acknowledged by its count, at a word per slot; the tail names the slot
    assert (R.DUMP_CNT, R.DUMP_HEAD, R.DUMP_ACK) == (0x0B, 0x0F, 0x40) and R.dump_ack(31) == 0x5F
    assert R.dump_tail_word(5, 0x1234_5678) == 0x0500_5678
    # 32 channel slots, at 0x1000 to 0x2F00
    assert R.N_SLOTS == 32 and R.ch(R.N_SLOTS - 1, 0) == 0x2F00
    assert not any(hasattr(R, name) for name in ("DUMP_CLEAR", "EPOCH", "EPOCH_HEAD", "MEAS_EPOCH"))


def test_the_takeover_is_gone():
    # a pilot loop once started from a pyrx track's state; no file of the repository names
    # what that took
    root = Path(__file__).resolve().parents[3]
    listed = subprocess.run(
        ["git", "ls-files", "-z"], cwd=root, capture_output=True, check=True
    ).stdout.split(b"\0")
    names = [b"pilot" + b"_seed", b"Pilot" + b"Seed", b"channel" + b"_start"]
    holders = []
    for name in filter(None, listed):
        path = root / name.decode()
        if path.is_file() and any(n in path.read_bytes() for n in names):
            holders.append(name.decode())
    assert holders == []
