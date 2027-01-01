"""The checkers that judge a console on the bench, on consoles written here: one that
passes, and the ways a console must not pass."""

import ast
import dataclasses
import hashlib
import itertools
import json
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np
import pytest
from conftest import FIRMWARE, make

from hostcc import host_cc
from linklib import OK, TIMEOUT
from servicelib import Program

sys.path.insert(0, str(FIRMWARE / "tools"))

import check
import check_l5
import check_obs
import check_service
import console
import environment
import gen_data
import gen_data_l5
import gen_excerpt
import gen_service
import gen_session
import paths
import schedule

BUILD_ID = 0x1B859A70
ROW = (1, 2, 0, 1, 0, 1, 0)  # QUAD PRESCALER SSHIFT IOSPEED HEADER_ALT CLOCK MOVER


def word(v: int) -> str:
    return f"0x{v & 0xFFFFFFFF:08X}"


def dump_lines(k: int, dumps) -> list[str]:
    return [f"ch {k} dump " + " ".join(word(v) for v in d) for d in dumps]


# ---- the one-band playback program ----

EXPECTED = {
    "n_samples": 72000,
    "n_sample_words": 4500,
    "dumps": [[1, 10, -20, 300, -400, 50, -60, 7, -8], [2, 11, -21, 301, -401, 51, -61, 8, -9]],
}


def playback_console(n_channels: int = 2) -> list[str]:
    lines = [
        "pass 0x00000003",
        check.options_line(check.PROGRAM, ROW),
        f"SESSION {word(4)}",
        f"N_CHANNELS {word(n_channels)}",
        f"N_SUMS {word(8)}",
        f"N_INPUTS {word(2)}",
        f"CODE_LEN_MAX {word(10230)}",
        f"BUILD_ID {word(BUILD_ID)}",
    ]
    for k in (0, 1):
        lines += [
            f"ch {k} PB_ADDR {word(4500)}",
            f"ch {k} SLOT {word(0)}",
            f"ch {k} CH_CODE_LEN {word(1023)}",
            f"ch {k} CODE_WR_ADDR {word(0x220)}",
            *dump_lines(k, EXPECTED["dumps"]),
            f"ch {k} DUMP_MISSED {word(0)}",
            f"ch {k} SAMPLE_CNT_LO {word(72000)}",
            f"ch {k} DUMPS_DROPPED {word(0)}",
            f"ch {k} DUMPS_LOST {word(0)}",
            f"ch {k} LINK_STATUS {word(0)}",
            f"ch {k} LINK_STATUS2 {word(0)}",
            f"ch {k} READ_FAILURES {word(0)}",
        ]
    return [*lines, f"PASS_READ_FAILURES {word(0)}", "end pass"]


def judge_playback(lines: list[str]) -> bool:
    return check.check(lines, EXPECTED, 2, BUILD_ID, check.options_line(check.PROGRAM, ROW))


def replaced(lines: list[str], old: str, new: str | None) -> list[str]:
    """`lines` with the one line `old` replaced by `new`, or dropped."""
    assert lines.count(old) == 1, old
    i = lines.index(old)
    return lines[:i] + ([] if new is None else [new]) + lines[i + 1 :]


def test_a_playback_console_of_the_model_passes():
    assert judge_playback(playback_console())


def test_a_playback_console_with_a_missing_dump_row_fails():
    assert not judge_playback(replaced(playback_console(), dump_lines(1, EXPECTED["dumps"])[1], None))


def test_a_playback_console_of_another_build_fails():
    lines = playback_console()
    other = check.options_line(check.PROGRAM, (0, *ROW[1:]))
    assert not judge_playback(replaced(lines, lines[1], other))


def test_a_playback_console_with_a_lost_write_fails():
    assert not judge_playback(replaced(playback_console(), f"ch 1 LINK_STATUS2 {word(0)}", f"ch 1 LINK_STATUS2 {word(1)}"))


def test_a_playback_console_with_a_failed_read_fails():
    lines = playback_console()
    assert not judge_playback([*lines[:-2], "READ_FAILED 0x0000000C 0x00000001", *lines[-2:]])


def test_a_playback_console_with_a_failure_behind_a_name_fails():
    # the read failed while its name was already on the console
    lines = playback_console()
    old = f"CODE_LEN_MAX {word(10230)}"
    garbled = ["CODE_LEN_MAX READ_FAILED 0x0000000B 0x00000001", word(0)]
    i = lines.index(old)
    assert not judge_playback(lines[:i] + garbled + lines[i + 1 :])


def test_a_playback_console_without_a_session_fails():
    lines = playback_console()
    assert not judge_playback(replaced(lines, f"SESSION {word(4)}", None))
    assert not judge_playback(replaced(lines, f"SESSION {word(4)}", "OPEN_FAILED 0x0000000A"))


def test_a_playback_console_with_a_slot_that_was_not_enabled_fails():
    lines = playback_console()
    assert not judge_playback(replaced(lines, f"ch 1 SLOT {word(0)}", f"ch 1 SLOT {word(8)}"))
    assert not judge_playback(replaced(lines, f"ch 1 SLOT {word(0)}", None))


def test_a_playback_console_with_a_lost_dump_fails():
    lines = playback_console()
    assert not judge_playback(replaced(lines, f"ch 0 DUMPS_LOST {word(0)}", f"ch 0 DUMPS_LOST {word(1)}"))


def test_a_playback_console_with_a_failed_write_fails():
    lines = playback_console()
    assert not judge_playback([*lines[:-2], "WRITE_FAILED 0x00000101 0x00000003", *lines[-2:]])


def test_a_playback_console_with_33_channels_fails():
    assert not judge_playback(playback_console(n_channels=33))  # of an image that has 2


@pytest.mark.parametrize("tool", [check, check_l5])
@pytest.mark.parametrize("channels", ["0", "33", "-1", "x"])
def test_the_playback_checkers_take_1_to_32_channels(tool, channels, tmp_path, capsys):
    # the core has at most 32: a row that asks for more is refused before a pass is read
    log = tmp_path / "row.log"
    log.write_text("")
    with pytest.raises(SystemExit) as e:
        tool.main(["--channels", channels, "--build-id", f"{BUILD_ID:X}", "--options", *map(str, ROW), "--log", str(log)])
    assert e.value.code == 2 and "--channels" in capsys.readouterr().err
    for most in ("1", "32"):  # the parser both checkers build theirs from
        ok = check.arguments("a row").parse_args(["--channels", most, "--build-id", "1", "--options", *map(str, ROW)])
        assert ok.channels == int(most)


@pytest.mark.parametrize("script", ["bench.sh", "bench_l5.sh"])
@pytest.mark.parametrize(("given", "built", "checked"), [
    ({}, "HEADER_ALT=0 CLOCK=hsi MOVER=blocking", "0 0 0"),
    ({"MOVER": "dma"}, "HEADER_ALT=0 CLOCK=hsi MOVER=dma", "0 0 1"),
    ({"CLOCK": "pll"}, "HEADER_ALT=0 CLOCK=pll MOVER=blocking", "0 1 0"),
    ({"HEADER_ALT": "1", "CLOCK": "pll", "MOVER": "dma"}, "HEADER_ALT=1 CLOCK=pll MOVER=dma", "1 1 1"),
])  # fmt: skip
def test_a_row_script_builds_and_checks_the_mover_it_is_given(tmp_path, script, given, built, checked):
    # the program make builds and the options line the checker holds its passes to are the
    # same row: the script is run, with stand-ins that write down their words
    tools, calls, env, image = loader_tree(tmp_path)
    image("n10")
    subprocess.run(["bash", str(tools / "load.sh"), "n10"], capture_output=True, env=env, timeout=60, check=True)
    calls.unlink()
    run = subprocess.run(["bash", str(tools / script), "1", "3", "0", "1"], capture_output=True, text=True,
                         env=env | given, timeout=60, check=False, cwd=tmp_path)  # fmt: skip
    assert run.returncode == 0, run.stdout + run.stderr
    lines = calls.read_text().splitlines()
    (made,) = [x for x in lines if x.startswith("make flash-playback")]
    assert made.endswith(f" QUAD=1 PRESCALER=3 SSHIFT=0 IOSPEED=1 {built}")
    (judged,) = [x for x in lines if x.startswith("python tools/check")]
    assert judged.endswith(f" --options 1 3 0 1 {checked}")


def test_the_options_line_names_seven_options():
    assert check.options_line("p", ROW) == (
        "OPTIONS p QUAD 0x00000001 PRESCALER 0x00000002 SSHIFT 0x00000000 "
        "IOSPEED 0x00000001 HEADER_ALT 0x00000000 CLOCK 0x00000001 MOVER 0x00000000"
    )


def with_baud(line: str, baud: int) -> str:
    """An OPTIONS line as the board prints it: the console's rate after the seven options."""
    at = line.index(" KERNEL ") if " KERNEL " in line else len(line)
    return f"{line[:at]} BAUD {word(baud)}{line[at:]}"


def test_a_console_that_names_its_rate_is_the_same_row(monkeypatch):
    monkeypatch.delenv("BAUD", raising=False)
    line = check.options_line(check.PROGRAM, ROW)
    assert with_baud(line, 115200) == line + " BAUD 0x0001C200"
    assert paths.named_baud(line) == (line, True)
    assert paths.named_baud(with_baud(line, 230400)) == (line, True)
    # the three checkers judge the line with the rate as the one without
    playback = [with_baud(s, 115200) if s.startswith("OPTIONS ") else s for s in playback_console()]
    assert check.check(playback, EXPECTED, 2, BUILD_ID, line)
    two_band = [with_baud(s, 115200) if s.startswith("OPTIONS ") else s for s in two_band_console()]
    assert judge_two_band(two_band)
    service = service_console()
    service[0] = with_baud(service[0], 115200)
    assert service[0].endswith(" MOVER 0x00000000 BAUD 0x0001C200 KERNEL 0x00000001")
    assert judge_service(service).status == 0
    # a row that names a rate is not shown by a program built for another
    monkeypatch.setenv("BAUD", "230400")
    assert paths.named_baud(with_baud(line, 115200)) == (line, False)
    assert not check.check(playback, EXPECTED, 2, BUILD_ID, line)
    assert not judge_two_band(two_band)
    v = judge_service(service)
    assert v.no_verdict and "OPTIONS" in v.reasons[0]
    # a console from before the line named the rate says nothing of it
    assert check.check(playback_console(), EXPECTED, 2, BUILD_ID, line)
    assert judge_service(service_console()).status == 0
    # and a field that is no rate is not taken out of the line
    assert paths.named_baud(line + " BAUD 0x1C200") == (line + " BAUD 0x1C200", True)


@pytest.mark.parametrize("given", [[], ["--archived", "--log", "x"]])
def test_a_checker_judges_no_pass_without_the_rows_options(given):
    with pytest.raises(SystemExit):
        check.arguments("x").parse_args(["--channels", "2", "--build-id", "1", *given])


def unread(capsys) -> list[str]:
    """The lines the last judged pass could not be read by, as the checker printed them."""
    name = "FAIL lines that are none of the program's, or name a value a second time: "
    (line,) = [x for x in capsys.readouterr().out.splitlines() if x.startswith(("FAIL lines that", "ok   lines that"))]
    return ast.literal_eval(line[len(name) : line.index(", expected []")]) if line.startswith(name) else []


def test_a_pass_is_read_strictly(capsys):
    good = playback_console()
    assert judge_playback(good) and unread(capsys) == []
    build_id, failures = good.index(f"BUILD_ID {word(BUILD_ID)}"), good.index(f"PASS_READ_FAILURES {word(0)}")
    dump = dump_lines(1, EXPECTED["dumps"])[1]
    cases = {
        # a nonzero counter whose last digit was lost reads as zero
        "ch 1 LINK_STATUS2 0x0000000": replaced(good, f"ch 1 LINK_STATUS2 {word(0)}", "ch 1 LINK_STATUS2 0x0000000"),
        "ch 1 LINK_STATUS2 0x000000001": replaced(good, f"ch 1 LINK_STATUS2 {word(0)}", "ch 1 LINK_STATUS2 0x000000001"),
        "ch 1 LINK_STATUS2 0x0000000a": replaced(good, f"ch 1 LINK_STATUS2 {word(0)}", "ch 1 LINK_STATUS2 0x0000000a"),
        # a value named twice: the second does not take the first's place
        f"BUILD_ID {word(BUILD_ID)}": [*good[:build_id], f"BUILD_ID {word(0x1234)}", *good[build_id:]],
        f"PASS_READ_FAILURES {word(0)}": [*good[:failures], f"PASS_READ_FAILURES {word(3)}", *good[failures:]],
        f"ch 0 READ_FAILURES {word(0)}": [*good[:failures], f"ch 0 READ_FAILURES {word(0)}", *good[failures:]],
        # a field too many, a dump with a digit or a sum lost, lines cut short
        f"PASS_READ_FAILURES {word(0)} x": replaced(good, f"PASS_READ_FAILURES {word(0)}", f"PASS_READ_FAILURES {word(0)} x"),
        dump[:-1]: replaced(good, dump, dump[:-1]),
        dump[:-11]: replaced(good, dump, dump[:-11]),
        "ch 0": [*good[:-2], "ch 0", *good[-2:]],
        "ch 0 SLOT": [*good[:-2], "ch 0 SLOT", *good[-2:]],
        "ch x SLOT 0x00000000": [*good[:-2], "ch x SLOT 0x00000000", *good[-2:]],
        "ch 0 SLOT zz": [*good[:-2], "ch 0 SLOT zz", *good[-2:]],
        "pass": [*good[:-2], "pass", *good[-2:]],
        "end": [*good[:-2], "end", *good[-2:]],
        "something else": [*good[:-2], "something else", *good[-2:]],
    }
    for line, lines in cases.items():
        assert not judge_playback(lines), line
        assert unread(capsys) == [line]
    # the two-band checker reads a pass the same way, a run's values once in each run
    two = two_band_console()
    assert judge_two_band(two) and unread(capsys) == []
    at = two.index(f"PB_ADDR0 {word(2250)}")
    cases = {
        ("LINK_STATUS2 0x0000000",): replaced(two[:-25], f"LINK_STATUS2 {word(0)}", "LINK_STATUS2 0x0000000") + two[-25:],
        # a failed read is printed behind the name that was already on the console
        ("PB_ADDR0 READ_FAILED 0x00000102 0x00000003",): [*two[:at], "PB_ADDR0 READ_FAILED 0x00000102 0x00000003", *two[at + 1 :]],
        ("ch 0",): [*two[:at], "ch 0", *two[at:]],
        (f"PB_ADDR0 {word(2250)}",): [*two[:at], f"PB_ADDR0 {word(2250)}", *two[at:]],
        ("run 0x00000001",): [*two[:at], "run 0x00000001", *two[at:]],
    }
    for lines_unread, lines in cases.items():
        assert not judge_two_band(lines), lines_unread
        assert unread(capsys) == list(lines_unread)


def test_a_pass_is_held_to_the_kind_of_the_image_on_record(capsys):
    full = playback_console()
    # the same pass from an image built ca: six sums a dump, the code's last word at 32
    ca = replaced(full, f"N_SUMS {word(8)}", f"N_SUMS {word(6)}")
    ca = [" ".join(line.split()[:10]) if " dump " in line else line.replace(word(0x220), word(32)) for line in ca]
    options = check.options_line(check.PROGRAM, ROW)
    for lines, kind, good in ((full, None, True), (full, "full", True), (full, "ca", False),
                              (ca, None, True), (ca, "ca", True), (ca, "full", False)):  # fmt: skip
        assert check.check(lines, EXPECTED, 2, BUILD_ID, options, kind) == good, kind
        said = [x for x in capsys.readouterr().out.splitlines() if "N_SUMS of an image built" in x]
        assert bool(said) == (kind is not None) and all(x.startswith("ok  " if good else "FAIL") for x in said)
    assert check_l5.check_pass(two_band_console(), EXPECTED_L5, 2, BUILD_ID, check.options_line(check_l5.PROGRAM, ROW), "full") is False
    assert "FAIL N_SUMS of an image built full: None, expected 8" in capsys.readouterr().out


class FakePort:
    """A serial port that gives the lines it was made with, then nothing."""

    def __init__(self, lines):
        self.lines = [line.encode() + b"\r\n" for line in lines]

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def reset_input_buffer(self):
        pass

    def readline(self):
        return self.lines.pop(0) if self.lines else b""


def test_a_pass_cut_short_by_the_next_is_judged_as_it_stands(monkeypatch, capsys):
    good = playback_console()
    cut = ["pass 0x00000001", "WRITE_FAILED 0x00000101 0x00000003"]
    # a saved log: the cut pass is a pass, and fails; the one the log's end cuts is none
    text = "\n".join(["PB_ADDR 0x1", "end pass", *cut, *good, *good[:7]])
    assert check.log_passes(text) == [cut, good]
    assert [judge_playback(lines) for lines in check.log_passes(text)] == [False, True]
    capsys.readouterr()
    # the console: the first pass that starts after the port opens, when it comes whole
    def port(lines):
        monkeypatch.setitem(sys.modules, "serial", types.SimpleNamespace(Serial=lambda *_, **__: FakePort(lines)))

    port([*good[5:], *good, *cut])
    assert check.read_pass("port", timeout=1.0) == good
    # one that another pass line cuts short is no pass read: the board started again, or
    # lines were lost, and neither says how the link did
    port([*good[5:], *cut, *good])
    with pytest.raises(check.NoPass, match="the pass on port was cut short by another after 2 lines: pass 0x00000001; WRITE_FAILED"):
        check.read_pass("port", timeout=1.0)
    port(good[:9])
    with pytest.raises(check.NoPass, match="no whole pass on port in 0 s"):
        check.read_pass("port", timeout=0.3)

    def gone(*_, **__):
        raise OSError(5, "Input/output error")

    monkeypatch.setitem(sys.modules, "serial", types.SimpleNamespace(Serial=gone))
    with pytest.raises(check.NoPass, match="port could not be read: .*Input/output error"):
        check.read_pass("port")


@pytest.mark.parametrize(("tool", "expected", "console_of"), [
    (check, ("expected.json", EXPECTED), playback_console),
    (check_l5, ("expected_l5.json", None), None),
])  # fmt: skip
def test_a_checker_s_status_tells_a_pass_that_fails_from_none_read(tmp_path, monkeypatch, capsys, tool, expected, console_of):
    name, content = expected
    good = console_of() if console_of else two_band_console()
    (tmp_path / name).write_text(json.dumps(content or EXPECTED_L5))
    monkeypatch.setattr(tool, "BUILD", tmp_path)
    args = ["--channels", "2", "--build-id", f"{BUILD_ID:X}", "--options", *map(str, ROW), "--port", "port"]

    def status(lines):
        monkeypatch.setitem(sys.modules, "serial", types.SimpleNamespace(Serial=lambda *_, **__: FakePort(lines)))
        # the checker's clock: a hundredth of a second a line read, and no waiting
        monkeypatch.setattr(check, "time", types.SimpleNamespace(time=itertools.count(0, 0.01).__next__))
        return tool.main(args), capsys.readouterr().out.splitlines()[-1]

    assert status(good) == (0, "PASS")
    assert status(replaced(good, f"PASS_READ_FAILURES {word(0)}", f"PASS_READ_FAILURES {word(1)}")) == (1, "FAIL")
    assert status([]) == (2, "NO PASS READ (no whole pass on port in 20 s)")
    assert status([*good[:6], *good])[0] == 2
    # and so does a host without the one console to read
    monkeypatch.delenv("PORT", raising=False)
    for found in ([], ["a-STLINK-if02", "b-STLINK-if02"]):
        monkeypatch.setattr(paths.glob, "glob", lambda _, found=found: found)
        with pytest.raises(SystemExit) as e:
            tool.main(args[:-2])
        assert e.value.code == 2
        assert capsys.readouterr().err == f"{len(found)} ST-LINK consoles under /dev/serial/by-id: name one with PORT\n"


@pytest.mark.parametrize(("tool", "expected", "console_of"), [
    (check, ("expected.json", EXPECTED), playback_console),
    (check_l5, ("expected_l5.json", None), None),
])  # fmt: skip
def test_a_line_that_cannot_be_read_fails_its_own_pass_and_no_other(tmp_path, monkeypatch, capsys, tool, expected, console_of):
    name, content = expected
    good = console_of() if console_of else two_band_console()
    (tmp_path / name).write_text(json.dumps(content or EXPECTED_L5))
    monkeypatch.setattr(tool, "BUILD", tmp_path)
    log = tmp_path / "row.log"
    args = ["--channels", "2", "--build-id", f"{BUILD_ID:X}", "--options", *map(str, ROW), "--log", str(log)]
    bad = [*good[:-2], "ch 0", "ch 0 SLOT zz", *good[-2:]]
    for passes, more, status, said in (
        ([good, good], [], 0, "2 of 2 passes equal the model, at least 1 asked for"),
        ([bad, good], [], 1, "1 of 2 passes equal the model, at least 1 asked for"),
        ([good, bad, good], ["--passes", "3"], 1, "2 of 3 passes equal the model, 3 asked for"),
        ([good, good], ["--passes", "3"], 1, "2 of 2 passes equal the model, 3 asked for"),
        ([good, good], ["--kind", "ca"], 1, "0 of 2 passes equal the model, at least 1 asked for"),
        ([good[:8], good], ["--passes", "1"], 1, "1 of 2 passes equal the model, 1 asked for"),
        ([], [], 1, "0 of 0 passes equal the model, at least 1 asked for"),
    ):
        log.write_text("".join(line + "\n" for lines in passes for line in lines))
        assert tool.main([*args, *more]) == status
        assert capsys.readouterr().out.splitlines()[-1] == f"{log}: {said}"
    # a row of no pass shows nothing: it is not asked for
    log.write_text("")
    with pytest.raises(SystemExit) as refused:
        tool.main([*args, "--passes", "0"])
    assert refused.value.code == 2 and "--passes is at least 1" in capsys.readouterr().err


# ---- the two-band playback program ----

EXPECTED_L5 = {
    "signal": "L5",
    "prn": 18,
    "ca_prn": 18,
    "n_samples": 72000,
    "n_sample_words": 2250,
    "n_code_words": 320,
    "ca_dumps": EXPECTED["dumps"],
    "dumps": [[1, 5, 6, 700, 800, 9, 10, 11, 12]],
}


def two_band_console(n_channels: int = 2) -> list[str]:
    lines = [
        "pass 0x00000000",
        check.options_line(check_l5.PROGRAM, ROW),
        f"SESSION {word(1)}",
        f"N_CHANNELS {word(n_channels)}",
        f"BUILD_ID {word(BUILD_ID)}",
        "PILOT_SIGNAL L5",
        f"PILOT_PRN {word(18)}",
        f"CA_PRN {word(18)}",
    ]
    for r, slots in enumerate(check_l5.plan(2)):
        lines.append("run")
        for k, i in slots.items():
            lines += [
                f"ch {k} INPUT {word(i)}",
                f"ch {k} SLOT {word(0)}",
                f"ch {k} CH_CODE_LEN {word(10230 if i else 1023)}",
                f"ch {k} CODE_WR_ADDR {word(0x200 + (320 if i else 32))}",
                *dump_lines(k, EXPECTED_L5["dumps"] if i else EXPECTED_L5["ca_dumps"]),
                f"ch {k} DUMP_MISSED {word(0)}",
                f"ch {k} DUMPS_DROPPED {word(0)}",
                f"ch {k} DUMPS_LOST {word(0)}",
            ]
        lines += [
            f"PB_ADDR0 {word(2250)}",
            f"PB_ADDR1 {word(2250)}",
            f"SAMPLE_CNT_LO {word(72000)}",
            f"LINK_STATUS {word(0)}",
            f"LINK_STATUS2 {word(0)}",
            f"READ_FAILURES {word(0)}",
            "end run",
        ]
    return [*lines, f"PASS_READ_FAILURES {word(0)}", "end pass"]


def judge_two_band(lines: list[str]) -> bool:
    options = check.options_line(check_l5.PROGRAM, ROW)
    return check_l5.check_pass(lines, EXPECTED_L5, 2, BUILD_ID, options)


def test_a_two_band_console_of_the_model_passes():
    assert judge_two_band(two_band_console())


def test_a_two_band_console_with_a_missing_dump_row_fails():
    lines = two_band_console()
    i = lines.index(dump_lines(0, EXPECTED_L5["dumps"])[0])
    assert not judge_two_band(lines[:i] + lines[i + 1 :])


def test_a_two_band_console_of_another_build_fails():
    lines = two_band_console()
    other = check.options_line(check_l5.PROGRAM, (*ROW[:3], 3, *ROW[4:]))
    assert not judge_two_band(replaced(lines, lines[1], other))


def test_a_two_band_console_with_a_lost_write_fails():
    lines = two_band_console()
    i = lines.index(f"LINK_STATUS2 {word(0)}")
    assert not judge_two_band(lines[:i] + [f"LINK_STATUS2 {word(1)}"] + lines[i + 1 :])


def test_a_two_band_console_with_a_slot_that_was_not_enabled_fails():
    lines = two_band_console()
    i = lines.index(f"ch 1 SLOT {word(0)}")
    assert not judge_two_band(lines[:i] + [f"ch 1 SLOT {word(11)}"] + lines[i + 1 :])


def test_a_two_band_console_with_a_lost_dump_fails():
    lines = two_band_console()
    i = lines.index(f"ch 1 DUMPS_LOST {word(0)}")
    assert not judge_two_band(lines[:i] + [f"ch 1 DUMPS_LOST {word(2)}"] + lines[i + 1 :])


def test_a_two_band_console_with_a_failed_read_fails():
    lines = two_band_console()
    assert not judge_two_band([*lines[:-2], "READ_FAILED 0x0000100F 0x00000003", *lines[-2:]])


def test_a_two_band_console_with_33_channels_fails():
    assert not judge_two_band(two_band_console(n_channels=33))


# ---- the identity program ----


ID_SHAPE = {"N_CHANNELS": 10, "N_SUMS": 8, "N_INPUTS": 2, "CODE_LEN_MAX": 10230, "BUILD_ID": BUILD_ID}
# the row an identity console is held to: the options, and the image's channels and BUILD_ID
ID_ROW = (check.options_line(console.PROGRAM, ROW), 10, BUILD_ID)


def id_console(passes: int = 3, row=ROW, **shape) -> list[str]:
    """The console of the identity program built with the options `row` on an image of
    ID_SHAPE, or of the `shape` given."""
    lines = ["VERSION = 0x001F0500  ok"]  # the tail of a pass the reading began in
    for n in range(passes + 1):
        lines += [f"pass {word(n)}", check.options_line(console.PROGRAM, row)]
        lines += [f"{name} {word(v)}" for name, v in ({"SESSION": n + 1} | ID_SHAPE | shape).items()]
        lines += [f"{name} = {word(n)}  ok" for name in console.REPORTS]
    return lines[: -len(console.REPORTS) + 2]  # the last pass is cut by the end of the reading


def test_an_identity_console_passes():
    assert console.judge("\n".join(id_console()), 3.0, ID_ROW)


def test_what_the_adapter_kept_of_an_earlier_program_is_read_away(monkeypatch):
    # the adapter gives a new reader what it kept first: passes of the program that ran
    # before, cut in a line where its room ended, and then the row's program from the
    # middle of a pass
    other = (*ROW[:4], 1 - ROW[4], *ROW[5:])
    kept = "\r\n".join(id_console(2, other)[1:-3]).encode()[:-9]
    live = "\r\n".join(id_console(40)).encode() + b"\r\n"
    # judged as it comes, the cut pass has a pass line on each side and fails the row
    assert not console.judge(console.text_of(kept + live), 3.0, ID_ROW)

    class Port:
        """Gives what was kept at the first read, then the program's bytes, 400 in each
        read of 0.2 s."""

        def __init__(self):
            self.now, self.kept, self.live, self.reads = 100.0, kept, live, 0

        def reset_input_buffer(self):
            pass  # the adapter's bytes are out of its reach

        def read(self, n):
            self.now += 0.2
            self.reads += 1
            out, self.kept = self.kept, b""
            if not out:
                out, self.live = self.live[:400], self.live[400:]
            return out

    port = Port()
    monkeypatch.setattr(console, "time", types.SimpleNamespace(time=lambda: port.now))
    got = console.reading(port, 3.0)
    # a second is thrown away, what was kept with it, and the reading is the three
    # seconds after it without a byte missing between its reads
    assert port.reads == 5 + 15
    assert len(got) == 15 * 400 and got == live[4 * 400 :][: len(got)]
    assert check.options_line(console.PROGRAM, other).encode() in kept and b"HEADER_ALT 0x00000001" not in got
    assert console.judge(console.text_of(got), 3.0, ID_ROW)


def test_an_identity_console_is_held_to_the_row_and_the_image_asked_for(capsys, monkeypatch):
    def judged(lines, row=ID_ROW):
        return console.judge("\n".join(lines), 3.0, row)

    assert judged(id_console())
    assert capsys.readouterr().out.splitlines()[0] == (
        f"asked for: {ID_ROW[0]}, N_CHANNELS 0x0000000A, BUILD_ID {word(BUILD_ID)}")  # fmt: skip
    # a healthy board with another image, or a program built with other options
    assert not judged(id_console(N_CHANNELS=1))
    assert not judged(id_console(BUILD_ID=BUILD_ID ^ 1))
    assert not judged(id_console(row=(*ROW[:4], 1, *ROW[5:])))  # the alternate header
    for i in range(len(ROW)):
        assert not judged(id_console(row=(*ROW[:i], ROW[i] + 1, *ROW[i + 1 :]))), check.OPTIONS[i]
    assert judged(id_console(N_CHANNELS=1), (ID_ROW[0], 1, BUILD_ID))
    # of another program, or a pass without its options line (a program from before it printed one)
    good = id_console()
    assert not judged([x.replace(console.PROGRAM, check.PROGRAM) for x in good])
    assert not judged([x for x in good if not x.startswith("OPTIONS ")])
    # a value is a word and nothing else: any text behind the name was a session line once
    for name, text in (("N_CHANNELS", "N_CHANNELS 0xFFFFFFF0000000A"), ("N_SUMS", "N_SUMS 0x8"), ("SESSION", "SESSION 0x00000001 x"),
                       ("BUILD_ID", f"BUILD_ID {word(BUILD_ID).lower()}")):  # fmt: skip
        i = next(i for i, line in enumerate(good) if line.startswith(name + " ") and i > 2)
        assert not judged([*good[:i], text, *good[i + 1 :]]), name
    # a line more than a pass has, wherever it stands, and a pass that ends early
    end = next(i for i, line in enumerate(good) if line.startswith("READ_FAILURES = ") and i > 2)
    assert not judged([*good[: end + 1], "READ_FAILED 0x00000100 0x00000002", *good[end + 1 :]])
    assert not judged([*good[:end], *good[end + 1 :]])
    # a program built for another console rate than the one asked for
    at_rate = [x + " BAUD 0x0001C200" if x.startswith("OPTIONS ") else x for x in good]
    monkeypatch.setenv("BAUD", "115200")
    assert judged(at_rate)
    monkeypatch.setenv("BAUD", "230400")
    assert not judged(at_rate)


def test_the_row_an_identity_console_is_held_to_comes_from_the_environment(tmp_path, monkeypatch):
    defaults = dict(re.findall(r"^([A-Z_]+) \?= (\S+)$", (FIRMWARE / "Makefile").read_text(), re.MULTILINE))
    assert {name: defaults[name] for name in paths.MAKE_DEFAULTS} == paths.MAKE_DEFAULTS
    assert tuple(paths.MAKE_DEFAULTS) == check.OPTIONS
    for name in (*check.OPTIONS, "CHANNELS", "BUILD_ID", "BAUD"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(paths, "__file__", str(tmp_path / "tools" / "paths.py"))  # a tree without a load record
    assert paths.row_options() == (0, 14, 0, 1, 0, 0, 0)
    for name, value in zip(check.OPTIONS, ("1", "7", "1", "0", "1", "pll", "dma"), strict=True):
        monkeypatch.setenv(name, value)
    assert paths.row_options() == (1, 7, 1, 0, 1, 1, 1)
    for name, value in (("CLOCK", "fast"), ("QUAD", "x")):
        monkeypatch.setenv(name, value)
        with pytest.raises(SystemExit):
            paths.row_options()
        monkeypatch.setenv(name, "1" if name == "QUAD" else "pll")
    # the image: the environment's, or the one the loader recorded
    with pytest.raises(SystemExit):
        paths.image_asked()
    (tmp_path / "build").mkdir()
    (tmp_path / "build" / "loaded-image").write_text("IMAGE=n10\nCHANNELS=10\nKIND=full\nBUILD_ID=0x1b859a70\nSHA256=00\n")
    assert paths.image_asked() == (10, BUILD_ID)
    monkeypatch.setenv("CHANNELS", "1")
    monkeypatch.setenv("BUILD_ID", "1B859A71")
    assert paths.image_asked() == (1, BUILD_ID + 1)
    assert console.row_asked() == (check.options_line(console.PROGRAM, (1, 7, 1, 0, 1, 1, 1)), 1, BUILD_ID + 1)


def spliced(lines: list[str]) -> bytes:
    """A console's lines with records of the receiver's log between them, as a program
    that writes both sends them: a record or a line whole, each record after a line's
    end."""
    from fpgamodel import obslog
    from fpgamodel.obs import Cell, EpochRecord

    cell = Cell("G", 10, "L1CA", 2.1e7, 0x0A0D0A0D / 7.0, -1234.5, 45.0, 1, 2, False)
    records = [
        obslog.frame(obslog.REC_EVENT, obslog.encode(obslog.REC_EVENT, (3, -1))),
        obslog.frame(
            obslog.REC_EPOCH,
            obslog.encode(obslog.REC_EPOCH, EpochRecord(0x0A0A, 0x0D0A0D0A, 2573, 2400, (cell,) * 3)),
        ),
    ]
    assert all(b"\n" in r and not r.isascii() for r in records[1:])
    out = b""
    for i, line in enumerate(lines):
        out += line.encode() + b"\r\n" + (records[i % 2] if i % 3 == 0 else b"")
    return out


def test_an_identity_console_with_records_between_its_lines_passes():
    capture = spliced(id_console())
    assert console.text_of(capture).splitlines() == id_console()
    assert console.judge(console.text_of(capture), 3.0, ID_ROW)
    # taken as text whole, the records' bytes are lines of their own and parts of lines
    assert not console.judge(capture.decode(errors="replace"), 3.0, ID_ROW)


def test_an_identity_reading_with_a_damaged_record_fails(capsys):
    lines = id_console(passes=6)
    third = [i for i, line in enumerate(lines) if line.startswith("pass ")][2]
    # a failed read in a later pass, and one stray sync byte at a line's start before it:
    # the split drops everything from there on (the length the bytes behind it spell ends
    # past the capture), and the passes left are clean
    broken = [*lines[: third + 3], "READ_FAILED 0x0000100F 0x00000003", *lines[third + 3 :]]
    head = "".join(line + "\r\n" for line in broken[:third]).encode()
    capture = head + b"\xa5" + "".join(line + "\r\n" for line in broken[third:]).encode()
    text, dropped = console.split(capture)
    assert dropped == [(len(head), "cut short", len(capture) - len(head))] and text == head.decode()
    assert console.judge(text, 3.0, ID_ROW)
    capsys.readouterr()
    assert not console.judge(text, 3.0, ID_ROW, 0, dropped)
    assert capsys.readouterr().out.splitlines()[-2:] == [
        f"1 damaged records in the reading, the first at byte {len(head)}: lines may be missing", "FAIL"]  # fmt: skip
    # nothing dropped: the reading is judged as its text is
    whole = spliced(id_console())
    assert console.split(whole) == (console.text_of(whole), [])
    assert console.judge(console.split(whole)[0], 3.0, ID_ROW, 0, console.split(whole)[1])


def test_the_console_is_saved_as_its_bytes(tmp_path):
    # the saved capture keeps the records whole for the log's readers: nothing is decoded
    capture = spliced(id_console()) + b"\xff\xfe tail"
    (tmp_path / "serial.py").write_text(
        "import os\n"
        "class Serial:\n"
        "    def __init__(self, port, baud, timeout): self.left = open(os.environ['CAPTURE'], 'rb').read()\n"
        "    def __enter__(self): return self\n"
        "    def __exit__(self, *a): pass\n"
        "    def reset_input_buffer(self): pass\n"
        "    def read(self, n):\n"
        "        out, self.left = self.left[:100], self.left[100:]\n"
        "        return out\n"
    )
    (tmp_path / "capture.bin").write_bytes(capture)
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(tmp_path), os.environ.get("PYTHONPATH", "")]),
        "PORT": "none",
        "CAPTURE": str(tmp_path / "capture.bin"),
    }
    saved = tmp_path / "console.log"
    run = subprocess.run(
        [sys.executable, str(FIRMWARE / "tools" / "readcon.py"), "0.3", str(saved)],
        env=env, capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert run.returncode == 0, run.stderr
    assert saved.read_bytes() == capture


def read_console(monkeypatch, tmp_path, reads: list[bytes], *args):
    """Run the console reader on a port that gives `reads` one by one and then nothing,
    each read 10 ms long. Returns the file, and what the file held at each read."""
    import readcon

    saved, held = tmp_path / "console.log", []

    class Port:
        def __init__(self, port, baud, timeout):
            self.reads = list(reads)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def reset_input_buffer(self):
            pass

        def read(self, n):
            held.append(saved.read_bytes() if saved.exists() else None)
            time.sleep(0.01)
            return self.reads.pop(0) if self.reads else b""

    monkeypatch.setattr(readcon.serial, "Serial", Port)
    monkeypatch.setenv("PORT", "none")
    monkeypatch.setattr(sys, "argv", ["readcon.py", *args[:1], str(saved), *args[1:]])
    readcon.main()
    return saved, held


def test_the_console_reader_makes_its_file_at_the_port_s_opening_and_writes_each_read(monkeypatch, tmp_path):
    # a script that started the reader sees by the file that the record runs, and a reader
    # that is stopped leaves what it read
    saved, held = read_console(monkeypatch, tmp_path, [b"abc", b"\xff\x00def", b"g"], "0.2")
    assert saved.read_bytes() == b"abc\xff\x00defg"
    assert held[:4] == [b"", b"abc", b"abc\xff\x00def", b"abc\xff\x00defg"]


def test_the_console_reader_counts_its_seconds_from_a_banner(monkeypatch, tmp_path, capsys):
    import readcon

    # the banner comes 0.3 s after the port's opening, in two reads: 0.2 s more are read
    quiet = [b"M 0x00000008\r\n", *[b""] * 29]
    after = [b"OPTIONS program\r\n"] * 15 + [b"SERVICE\r\n"] * 30
    began = time.monotonic()
    saved, _ = read_console(monkeypatch, tmp_path, [*quiet, b"\r\nprog", b"ram: four lanes\r\n", *after], "0.2", "program:")
    assert 0.5 <= time.monotonic() - began < 3
    text = saved.read_bytes()
    assert text.startswith(b"M 0x00000008\r\n\r\nprogram: four lanes\r\n") and 15 <= text.count(b"\r\n") - 3 < 30
    # without the banner the reader says so and ends with a status of its own
    monkeypatch.setattr(readcon, "WAIT", 0.2)
    with pytest.raises(SystemExit) as e:
        read_console(monkeypatch, tmp_path, [b"program without its colon\r\n"], "5", "program:")
    assert e.value.code == 3 and capsys.readouterr().out == "the console did not print 'program:' in 0.2 seconds\n"
    assert saved.read_bytes() == b"program without its colon\r\n"


@pytest.mark.parametrize("args", [(), ("5",), ("5", "out", "a", "more"), ("soon", "out"), ("0", "out"), ("inf", "out"),
                                  ("5", "out", "")])  # fmt: skip
def test_the_console_reader_refuses_what_is_not_seconds_and_a_file(tmp_path, args):
    (tmp_path / "serial.py").write_text("")  # refused before a port is opened
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(tmp_path), os.environ.get("PYTHONPATH", "")])}
    run = subprocess.run([sys.executable, str(FIRMWARE / "tools" / "readcon.py"), *args],
                         env=env, capture_output=True, text=True, check=False, cwd=tmp_path)  # fmt: skip
    assert (run.returncode, run.stderr) == (2, "usage: readcon.py SECONDS FILE [BANNER]\n")
    assert sorted(p.name for p in tmp_path.iterdir() if p.name != "__pycache__") == ["serial.py"]


def refused(capsys, call, *args) -> str:
    """What a tool says when it ends with exit status 2."""
    with pytest.raises(SystemExit) as e:
        call(*args)
    assert e.value.code == 2
    said = capsys.readouterr()
    assert said.out == "" and "Traceback" not in said.err
    return said.err


def test_a_tool_names_the_recordings_directory_it_was_not_given(monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("PYRX_CAPTURES", str(tmp_path))
    assert paths.captures() == tmp_path
    for named in ("", str(tmp_path / "none")):
        monkeypatch.setenv("PYRX_CAPTURES", named)
        assert refused(capsys, paths.captures) == (
            f"PYRX_CAPTURES names the recordings' directory, not '{named}': set it in the environment\n")  # fmt: skip
    monkeypatch.delenv("PYRX_CAPTURES")
    assert "not ''" in refused(capsys, paths.captures)
    for main in (gen_data.main, gen_data_l5.main):
        monkeypatch.setattr(sys, "argv", ["generator"])
        assert "PYRX_CAPTURES" in refused(capsys, main)
    for main, argv in ((gen_excerpt.main, ["100"]), (gen_session.main, [str(tmp_path / "a.session")])):
        assert "PYRX_CAPTURES" in refused(capsys, main, argv)


class NotFound:
    detected, cn0 = False, 20.0


def test_a_playback_generator_refuses_a_satellite_it_does_not_find(monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("PYRX_CAPTURES", str(tmp_path))
    quiet = np.zeros(72000, dtype=complex)
    for module in (gen_data, gen_data_l5):
        monkeypatch.setattr(module, "BUILD", tmp_path / "build")
        monkeypatch.setattr(module, "read_samples", lambda *a, **k: quiet)
    monkeypatch.setattr(gen_data, "acquire_l1ca", lambda *a: NotFound)
    monkeypatch.setattr(sys, "argv", ["gen_data.py"])
    assert refused(capsys, gen_data.main) == "no satellite found in the first 3 ms of L1_20211226_082401_24MHz_I.bin\n"
    monkeypatch.setattr(gen_data_l5, "acquire_signal", lambda *a: NotFound)
    monkeypatch.setattr(sys, "argv", ["gen_data_l5.py", "E5A", "11"])
    assert refused(capsys, gen_data_l5.main) == "E5A PRN 11 not found in the first 20 ms of L5_20211226_082401_24MHz_IQ.bin\n"
    assert not (tmp_path / "build").exists()


@pytest.mark.parametrize(("main", "argv"), [
    (gen_data.main, ["gen_data.py", "L1"]),
    (gen_data_l5.main, ["gen_data_l5.py", "L2"]),
    (gen_data_l5.main, ["gen_data_l5.py", "L5", "eighteen"]),
    (gen_data_l5.main, ["gen_data_l5.py", "L5", "33"]),
    (gen_data_l5.main, ["gen_data_l5.py", "E5A", "37"]),
    (gen_data_l5.main, ["gen_data_l5.py", "E5A", "8", "0"]),
    (gen_data_l5.main, ["gen_data_l5.py", "L5", "18", "18", "more"]),
])  # fmt: skip
def test_a_playback_generator_refuses_arguments_it_does_not_take(monkeypatch, capsys, main, argv):
    monkeypatch.setattr(sys, "argv", argv)
    assert refused(capsys, main).strip()


def test_an_excerpt_generator_refuses_a_file_that_is_not_there(monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("PYRX_CAPTURES", str(tmp_path))
    for module in (gen_excerpt, gen_session):
        monkeypatch.setattr(module, "BUILD", tmp_path / "build")
    assert "No such file" in refused(capsys, gen_session.main, [str(tmp_path / "parked-100ms.session")])
    assert "No such file" in refused(capsys, gen_excerpt.main, ["100"])
    assert not (tmp_path / "build").exists()


BANNERS = {
    "host compiler": ("cc (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0\nCopyright (C) 2023\n", "13.3.0"),
    "host C library": ("ldd (Ubuntu GLIBC 2.39-0ubuntu8.13) 2.39\nCopyright\n", "2.39"),
    "make": ("GNU Make 4.3\nBuilt for x86_64-pc-linux-gnu\n", "4.3"),
    "arm-none-eabi-gcc": ("arm-none-eabi-gcc (xPack GNU Arm Embedded GCC x86_64) 15.2.1 20251203\n", "15.2.1 20251203"),
    "arm-none-eabi-ld": ("GNU ld (xPack GNU Arm Embedded GCC x86_64) 2.45.1.20251203\n", "2.45.1.20251203"),
    "qemu-system-arm": ("QEMU emulator version 8.2.2 (Debian 1:8.2.2+ds-0ubuntu1.20)\n", "8.2.2"),
    "iverilog": ("Icarus Verilog version 14.0 (devel) (s20260301-1708-geb2f75a2a-dirty)\n\nCopyright\n",
                 "14.0 (devel) (s20260301-1708-geb2f75a2a-dirty)"),
    "verilator": ("Verilator 5.055 devel rev v5.054-669-g5e643a06f (mod)\n", "5.055 devel rev v5.054-669-g5e643a06f (mod)"),
    "yosys": ("Yosys 0.72+34 (git sha1 f91aacab1, Release, Clang /usr/bin/clang++ 21.1.8)\n", "0.72+34"),
    "nextpnr-nexus": ('"nextpnr-nexus" -- Next Generation Place and Route (Version nextpnr-0.11.1-218-g0989c9d4)\n',
                      "nextpnr-0.11.1-218-g0989c9d4"),
    "openFPGALoader": ("openFPGALoader v1.2.0\n", "v1.2.0"),
    "STM32_Programmer_CLI": ("\x1b[36m\x1b[01m      ------\n\x1b[39;49m\x1b[0m\nSTM32CubeProgrammer version: 2.21.0 \n",
                             "2.21.0"),
}  # fmt: skip


def test_the_environment_record_is_what_the_tool_writes(tmp_path, monkeypatch, capsys):
    # the committed record has a line for everything the tool reads, in the tool's order,
    # and each is a version: none was missing on the machine the record was read on
    record = FIRMWARE / "environment.txt"
    kept = environment.read(record.read_text())
    assert list(kept) == ["machine", *environment.COMMANDS, "newlib", "python", *environment.PACKAGES]
    assert environment.lines(kept) == record.read_text()
    assert all(re.search(r"\d", version) or name == "machine" for name, version in kept.items())
    assert environment.ABSENT not in kept.values() and "version not read" not in kept.values()
    # each tool's version out of the banner it prints
    assert list(BANNERS) == list(environment.COMMANDS)
    for name, (banner, version) in BANNERS.items():
        tool = tmp_path / environment.COMMANDS[name][0][0]
        tool.write_text(f"#!/bin/sh\ncat <<'END'\n{banner}END\n")
        tool.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}/usr/bin{os.pathsep}/bin")
    for name, (_, version) in BANNERS.items():
        assert environment.of_command(*environment.COMMANDS[name]) == version, name
    assert environment.of_command(["no-such-tool-here", "--version"], r"(\S+)") == environment.ABSENT
    (tmp_path / "make").write_text("#!/bin/sh\necho a make of another kind\n")
    assert environment.of_command(*environment.COMMANDS["make"]) == "version not read"


def test_the_environment_check_prints_what_differs(tmp_path, monkeypatch, capsys):
    kept = environment.read((FIRMWARE / "environment.txt").read_text())
    here = kept | {"qemu-system-arm": "9.1.0", "cocotb": environment.ABSENT}
    monkeypatch.setattr(environment, "environment", lambda: dict(here))
    with pytest.raises(SystemExit) as e:
        environment.main(["--check", str(FIRMWARE / "environment.txt")])
    assert e.value.code == 1 and capsys.readouterr().out == (
        f"qemu-system-arm: {kept['qemu-system-arm']} | here: 9.1.0\n"
        f"cocotb: {kept['cocotb']} | here: not installed\n"
    )
    same = tmp_path / "same.txt"
    same.write_text(environment.lines(here))
    with pytest.raises(SystemExit) as e:
        environment.main(["--check", str(same)])
    assert e.value.code == 0 and capsys.readouterr().out == ""
    environment.main([])
    assert capsys.readouterr().out == same.read_text()
    for file, text in ((tmp_path / "none.txt", None), (tmp_path / "other.txt", "no versions here\n")):
        if text:
            file.write_text(text)
        with pytest.raises(SystemExit) as e:
            environment.main(["--check", str(file)])
        assert e.value.code == 2 and file.name in capsys.readouterr().err


@pytest.mark.parametrize("name", ["PB_ADDR ", "LINK_STATUS2"])
def test_an_identity_console_with_a_missing_report_fails(name):
    lines = id_console()
    i = next(i for i, line in enumerate(lines) if line.startswith(name + " = ") and i > 2)
    assert not console.judge("\n".join(lines[:i] + lines[i + 1 :]), 3.0, ID_ROW)


def test_an_identity_console_with_a_mismatch_fails():
    lines = id_console()
    i = next(i for i, line in enumerate(lines) if line.startswith("LINK_STATUS2 = ") and i > 2)
    lines[i] = "LINK_STATUS2 = 0x00000001  MISMATCH, expected 0x00000000"
    assert not console.judge("\n".join(lines), 3.0, ID_ROW)


def test_an_identity_console_with_a_failed_read_fails():
    lines = id_console()
    i = next(i for i, line in enumerate(lines) if line.startswith("PB_ADDR  = ") and i > 2)
    assert not console.judge("\n".join([*lines[:i], "READ_FAILED 0x00000100 0x00000002", *lines[i:]]), 3.0, ID_ROW)


def test_an_identity_console_without_a_session_fails():
    lines = id_console()
    i = next(i for i, line in enumerate(lines) if line.startswith("SESSION ") and i > 2)
    lines[i : i + len(console.SESSION)] = ["OPEN_FAILED 0x0000000A"]
    assert not console.judge("\n".join(lines), 3.0, ID_ROW)


def test_an_identity_console_without_a_whole_pass_fails():
    assert not console.judge("\n".join(id_console(passes=0)), 3.0, ID_ROW)


# ---- the service program: its schedule, its data and its checker ----

M32 = 0xFFFFFFFF
# slot, count, carr0, code0 -> the mix and the pair, computed once with wrapping arithmetic
SCHEDULE_VECTORS = [
    ((0, 1, 0x28313131, 0x1BF08EB0), 0xC93C1E04, (0x2832B231, 0x1BF0958B)),
    ((3, 60000, 0x00CB2957, 0x175F0D7A), 0x54EFECC6, (0x00CC5AD7, 0x175F18CC)),
    ((9, 0xFFFFFFFF, 0xFFFFF000, 0x6A7B0000), 0xC474013E, (0xFFFE3F80, 0x6A7AE580)),
]


def test_the_schedule_is_32_bit_arithmetic():
    for (slot, count, carr0, code0), h, pair in SCHEDULE_VECTORS:
        assert schedule.mix(slot, count) == h
        assert schedule.step_pair(slot, count, carr0, code0) == pair


def test_the_c_schedule_equals_pythons(tmp_path):
    import ctypes

    source = tmp_path / "pair.c"
    source.write_text(
        '#include "service.h"\n'
        "uint32_t mix(uint32_t slot, uint32_t count) { return service_mix(slot, count); }\n"
        "void pair(uint32_t slot, uint32_t count, uint32_t carr0, uint32_t code0, uint32_t *out)\n"
        "{ service_step_pair(slot, count, carr0, code0, &out[0], &out[1]); }\n"
    )
    target = FIRMWARE / "targets" / "nucleo-h723zg"
    host_cc("-shared", "-fPIC", f"-I{target}", f"-I{FIRMWARE / 'link'}", "-o", tmp_path / "pair.so", source)
    lib = ctypes.CDLL(str(tmp_path / "pair.so"))
    lib.mix.restype = ctypes.c_uint32
    for (slot, count, carr0, code0), h, pair in SCHEDULE_VECTORS:
        out = (ctypes.c_uint32 * 2)()
        lib.pair(ctypes.c_uint32(slot), ctypes.c_uint32(count), ctypes.c_uint32(carr0), ctypes.c_uint32(code0), out)
        assert lib.mix(ctypes.c_uint32(slot), ctypes.c_uint32(count)) == h
        assert tuple(out) == pair
    # and a thousand more against the tool's
    for i in range(1000):
        slot, count = i % 10, schedule.mix(7, i)
        carr0, code0 = schedule.mix(8, i), schedule.mix(9, i)
        lib.pair(ctypes.c_uint32(slot), ctypes.c_uint32(count), ctypes.c_uint32(carr0), ctypes.c_uint32(code0), out)
        assert tuple(out) == schedule.step_pair(slot, count, carr0, code0)


def test_no_scheduled_step_leaves_its_high_word():
    travel = 0
    for period in (11_000, 15_000, 37_500, 75_000, 150_000):
        for s in schedule.slots(period, 5, 5):
            low, hi = s.code0 & M32, s.code0 >> 32
            unit = low >> 24
            nominal = schedule.period_samples(s.code_len, s.code0)
            # the whole samples of a period that the rounded step makes a hair shorter
            assert 0 <= period * (1_000_000 + 40 * s.k) - nominal * 1_000_000 <= 1_000_000
            for count in range(1, 10_001):
                h = schedule.mix(s.k, count)
                code = low + (((h >> 12) & 0xFF) - 0x80) * unit  # no wrap
                assert 0 <= code <= M32
                assert s.pair(count) == (schedule.step_pair(s.k, count, s.carr0, low)[0], hi << 32 | code)
            # the period moves by the code step's travel, 7.6 parts per million at most
            ends = [schedule.period_samples(s.code_len, hi << 32 | low + d * unit) for d in (-128, 127)]
            travel = max(travel, ends[0] - ends[1])
            assert s.code0 < 1 << 34
    assert travel <= 3  # samples, at the longest period: far inside the in-time margin of 12


def test_a_slot_has_its_kind_s_code_and_input():
    slots = schedule.slots(37_500, 5, 5)
    assert [s.k for s in slots] == list(range(10))
    assert [(s.code_len, s.input, len(s.code), len(s.data)) for s in slots] == [(1023, 0, 32, 32)] * 5 + [(10230, 1, 320, 320)] * 5
    assert len({s.code for s in slots}) == 10 and len({(s.carr0, s.carr_phase) for s in slots}) == 10
    assert all(s.code_chip < 4 * s.code_len for s in slots)
    assert schedule.slots(37_500, 5, 5) == slots
    # a shorter code is the head of the same code
    short = schedule.slots(4000, 2, 2, short_len=64, long_len=128)
    assert [(s.code_len, s.input, len(s.code), len(s.data)) for s in short] == [(64, 0, 2, 2)] * 2 + [(128, 1, 4, 4)] * 2
    assert short[0].code == slots[0].code[:2]


def test_a_period_under_the_long_codes_floor_is_refused():
    schedule.slots(11_000, 5, 5)
    with pytest.raises(ValueError, match="11000"):
        schedule.slots(10_999, 5, 5)
    schedule.slots(10_999, 5, 0)  # the short code alone has its own floor
    with pytest.raises(ValueError, match="1100"):
        schedule.slots(1099, 5, 0)
    with pytest.raises(ValueError, match="slots"):
        schedule.slots(37_500, 20, 13)
    # four samples a chip of the long code: slot 8's step is 0xFFFFDB00, at the top of its
    # low word, and the schedule would carry into the high one
    with pytest.raises(ValueError, match="slot 8's code step would leave its low word"):
        schedule.slots(40_907, 5, 5)
    schedule.slots(40_907, 5, 3)


def test_slots_that_cannot_be_scheduled_are_refused(tmp_path, monkeypatch, capsys):
    # a negative count would take slots from the other kind
    for counts in ((5, -1), (-1, 5), (-2, 5)):
        with pytest.raises(ValueError, match="no count is negative"):
            schedule.slots(37_500, *counts)
    # a period the code step's travel moves by more samples than the replay has to spare
    schedule.slots(schedule.PERIOD_MAX, 5, 5)
    longest = schedule.slots(schedule.PERIOD_MAX, 0, 32)[31]
    moved = [schedule.period_samples(longest.code_len, (longest.code0 & ~M32) | (longest.code0 + d * 128 * (longest.code0 >> 24)) & M32)
             for d in (-1, 1)]  # fmt: skip
    assert max(moved) - min(moved) <= 2 * 64 and max(moved) - schedule.period_samples(longest.code_len, longest.code0) <= 64
    for period in (schedule.PERIOD_MAX + 1, 10_475_520, 2**38):
        with pytest.raises(ValueError, match="the schedule holds one of at most 8000000"):
            schedule.slots(period, 5, 5)
    # the generator says so in a line and writes nothing
    monkeypatch.setattr(gen_service, "BUILD", tmp_path)
    for argv in (["37500", "--long", "-1"], [str(2**38)]):
        with pytest.raises(SystemExit) as e:
            gen_service.main(argv)
        assert e.value.code == 2
    err = capsys.readouterr().err
    assert "no count is negative" in err and "at most 8000000" in err and not list(tmp_path.iterdir())


def test_the_generator_writes_the_slots_the_checker_reads(tmp_path, monkeypatch):
    monkeypatch.setattr(gen_service, "BUILD", tmp_path)
    gen_service.main(["4000", "--short", "2", "--long", "2", "--short-len", "64", "--long-len", "128"])
    slots = schedule.slots(4000, 2, 2, short_len=64, long_len=128)
    assert check_service.read_slots(tmp_path / "service_slots.json") == (4000, slots)
    header = (tmp_path / "service_data.h").read_text()
    assert "#define SERVICE_PERIOD_SAMPLES 4000u" in header and "#define SERVICE_N_SLOTS 4" in header
    assert "#define SERVICE_CODE_LEN_MAX 128u" in header
    s = slots[3]
    row = (
        f"{{.input = 1u, .code_len = 128u, .code = service_code_3, .data_code = service_data_3, "
        f".code_step_hi = 0x{s.code0 >> 32:08X}u, .carr_step = 0x{s.carr0:08X}u, "
        f".code_step = 0x{s.code0 & M32:08X}u, .carr_phase = 0x{s.carr_phase:08X}u, "
        f".code_frac = 0x{s.code_frac:08X}u, .code_chip = 0x{s.code_chip:08X}u, .integ = 1u}},"
    )
    assert row in header
    assert "static const uint32_t service_code_3[4] = {\n    " + ", ".join(f"0x{w:08X}u" for w in s.code) in header


SROW = (1, 7, 0, 1, 0, 1, 0, 1)  # QUAD PRESCALER SSHIFT IOSPEED HEADER_ALT CLOCK MOVER KERNEL
SPERIOD = 2000
SSLOTS = schedule.slots(SPERIOD, 2, 2, short_len=64, long_len=128)
PER_SEC = 10  # dumps of every slot in a "second" of the made-up console
STARTS = [1000 + 777 * k for k in range(4)]  # CH_START_SAMPLE of each slot
STREAMS = [check_service.model_stream(s, 60) for s in SSLOTS]


def service_row(**changes) -> check_service.Row:
    row = {"options": SROW, "seconds": 3, "set_read": 0, "bulk": 0, "standin": 1,
           "build_id": BUILD_ID, "channels": 10, "loops": 0}  # fmt: skip
    return check_service.Row(**(row | changes))


LOOPS = {"loops": 1, "standin": 0}  # the row of a build with the loops


def x_line(sec: int, ticks: int = 31_000, longest: int = 2_200, updates: int = 4 * PER_SEC,
           checked: int | None = None, differences: int = 0, restarts: int = 0, no_power: int = 0,
           events: int = 0) -> str:  # fmt: skip
    checked = sec * 4 * PER_SEC if checked is None else checked
    return " ".join(["X", *map(word, (sec, ticks, longest, updates, checked, differences, restarts, no_power, events))])


def w_line(k: int, count: int, dump: int, got: tuple[int, int], excerpt: tuple[int, int]) -> str:
    return " ".join(["W", *map(word, (k, count, dump, *got, *excerpt))])


def s_line(sec: int, k: int, count: int | None = None, crc: int | None = None, gaps: int = 0, marks: int = 0) -> str:
    count = sec * PER_SEC if count is None else count
    crc = STREAMS[k][count - 1] if crc is None else crc
    return " ".join(["S", *map(word, (sec, k, count, crc, gaps, marks))])


def t_line(sec: int, over: int = 0, unprinted: int | None = 0) -> str:
    """A second's T line; `unprinted` None for the line of a program from before it counted
    the sets it read and did not print."""
    return (f"T {word(sec)} lat {word(310)} {word(420)} {word(900)} {word(1200)} pass {word(1500)} "
            f"link {word(412)} busy {word(398)} standin {word(5200)} over {word(over)} tpms {word(260_000)}"
            + ("" if unprinted is None else f" unprinted {word(unprinted)}"))  # fmt: skip


def l_line(sec: int, status: int = 0, status2: int = 0, read_failures: int = 0, repeats: int = 0) -> str:
    return " ".join(["L", *map(word, (sec, status, status2, read_failures, repeats, 0, 0, 30, 0, 0x8000_0000))])


def q_line(sec: int, done: int = 0, failed: int = 0, moved: int = 0) -> str:
    return " ".join(["Q", *map(word, (sec, done, failed, moved))])


def m_line(sec: int, seq: int, k: int, sample: int, latch=None) -> str:
    latch = latch or check_service.model_latches(SSLOTS[k], STARTS[k], [sample])[0]
    return " ".join(["M", *map(word, (sec, seq, k, *latch, sample & M32, sample >> 32))])


SEXCERPT = 8  # dumps of an excerpt in the made-up console


def service_console(seconds: int = 3, set_read: int = 0, loops: int = 0, excerpt: int | None = -1) -> list[str]:
    """The console of a run that holds: PER_SEC dumps of every slot in each second and, with
    the set read, one set a second; with the loops, their line a second. `excerpt` is the
    length the SERVICE line names (by default the build's: SEXCERPT with the loops); None
    for the line of a program from before it named one."""
    shape = [SPERIOD, seconds, set_read, 0, int(not loops), loops, 4, BUILD_ID, 10]
    if excerpt is not None:
        shape.append(SEXCERPT * loops if excerpt == -1 else excerpt)
    names = check_service.FORMS["SERVICE"][: 2 * len(shape) : 2]
    lines = [
        check_service.options_line(SROW),
        "SERVICE " + " ".join(f"{name} {word(v)}" for name, v in zip(names, shape, strict=True)),
        *(" ".join(["C", *map(word, (s.k, STARTS[s.k], 0, s.code_len, s.input))]) for s in SSLOTS),
    ]
    for sec in range(1, seconds + 1):
        lines += [s_line(sec, s.k) for s in SSLOTS]
        if set_read:
            sample = 3000 + sec * PER_SEC * SPERIOD - 4321
            lines += [m_line(sec, sec, s.k, sample) for s in SSLOTS]
        lines += [t_line(sec), l_line(sec), q_line(sec, done=sec * set_read)]
        lines += [x_line(sec)] * loops
    return [*lines, f"END {word(seconds)}"]


# what a restart prints before the first run: an empty line, the banner, the options
START = ["", f"{check_service.PROGRAM}: OCTOSPI1 four data lanes, CLK 200 MHz / 0x00000008",
         check_service.options_line(SROW)]  # fmt: skip


def capture_of(lines: list[str], start=START) -> bytes:
    return "".join(line + "\r\n" for line in [*start, *lines]).encode()


def judge_service(lines: list[str], start=START, **row) -> check_service.Verdict:
    return check_service.judge(capture_of(lines, start), SPERIOD, SSLOTS, service_row(**row), jobs=1)


def test_a_made_up_console_of_the_model_holds():
    v = judge_service(service_console())
    assert (v.holds, v.unmarked_mismatch, v.no_verdict, v.reasons, v.status) == (True, False, False, [], 0)
    # the flash tool's lines before the run and its color codes do not matter, nor what
    # comes after the run's end
    lines = ["Flash written and verified!", "\x1b[32m" + service_console()[0], *service_console()[1:], "garbage"]
    assert judge_service(lines).status == 0
    assert judge_service(lines).line() == "HOLDS"


def test_the_first_run_after_the_last_banner_is_judged():
    # What a board's record holds: bytes of the program that ran before, the run the
    # restart cut short, the start's own lines, the run, and the beginning of the next.
    run = service_console()
    record = ["ch 0 dump 0x00000001 0x0000016F", "x00000001 MOVER 0x00000000 KE", *run[:2], *START, *run, *run[:9]]
    v = judge_service(record, start=[])
    assert (v.line(), v.others) == ("HOLDS", [])
    # of two whole runs after the banner the first one, and the other is named
    bad = replaced(run, s_line(1, 0), s_line(1, 0, crc=5))
    assert judge_service([*bad, *run]).unmarked_mismatch
    v = judge_service([*run, *bad])
    assert (v.line(), v.others) == ("HOLDS", ["not judged, a run after it: 1 whole"])
    # a first run that failed is the row's run: no later one is judged in its place
    failed = [*run[:2], "SETUP_FAILED 0x00000001 0x00000003"]
    v = judge_service([*failed, *run])
    assert v.no_verdict and v.reasons == ["the first run after the banner ended with SETUP_FAILED 0x00000001 0x00000003"]
    # the sets read and not printed are a figure of the run, by the program's count
    sets = service_console(set_read=1)
    v = judge_service(sets, set_read=1)
    assert (v.line(), v.figures) == ("HOLDS", ["measurement sets: 3 printed and compared, 0 read and not printed"])
    more = replaced(replaced(sets, t_line(1), t_line(1, unprinted=2)), t_line(3), t_line(3, unprinted=5))
    v = judge_service(more, set_read=1)
    assert (v.line(), v.figures) == ("HOLDS", ["measurement sets: 3 printed and compared, 7 read and not printed"])
    assert judge_service(run).figures == []  # a run without the set read has none
    # a program from before the count prints the shorter line: judged, and the figure says so
    old = sets
    for sec in (1, 2, 3):
        old = replaced(old, t_line(sec), t_line(sec, unprinted=None))
    v = judge_service(old, set_read=1)
    assert v.line() == "HOLDS"
    assert v.figures == ["measurement sets: 3 printed and compared, those read and not printed are not counted"]
    # but one run has one form: a line cut exactly at the older form's end is a torn one
    v = judge_service(replaced(sets, t_line(2), t_line(2, unprinted=None)), set_read=1)
    assert v.no_verdict and v.reasons == ["the T lines of the run are of two forms"]
    fault = "FAULT 0x08001234 0x08001001 0x00000400 0x40000000 0x00000000 0x00000000"
    assert judge_service([*run[:2], fault]).reasons == [f"the first run after the banner ended with {fault}"]
    # the kernel shell's line of its tasks' stacks is a figure of the run, whole or not at all
    stacks = "H 0x000002BC 0x000000B4 0x00000000 0x0000014D"
    assert judge_service([*run[:-1], stacks, run[-1]]).line() == "HOLDS"
    assert judge_service([*run[:-1], stacks[:-11], run[-1]]).no_verdict
    # a run cut by the session's end has a line of its own: no verdict when it is the row's
    # run, and a run that held does not hold with such a run after it in the record
    refused = [*run[:9], "SET_FAILED 0x00000002"]
    assert judge_service(refused).reasons == ["the first run after the banner ended with SET_FAILED 0x00000002"]
    cut = [*run[:9], "SESSION_OVER 0x00000002"]
    assert judge_service(cut).reasons == ["the first run after the banner ended with SESSION_OVER 0x00000002"]
    v = judge_service([*run, *cut, *run[:4]])
    assert (v.status, v.line()) == (1, "DOES NOT HOLD 1 of the runs after it lost the session")
    assert v.others == ["not judged, a run after it: 1 ended with SESSION_OVER"]
    v = judge_service([*cut, *run[:6], *START, *run], start=[])
    assert (v.line(), v.others) == ("HOLDS", ["not judged, a run before the banner: 1 ended with SESSION_OVER"])
    # so does a program that stopped after the run, in a later run or before one began
    for name, line in (("FAULT", fault), ("KERNEL_FAILED", "KERNEL_FAILED chain")):
        for after in ([line, line], [*run[:9], line, line], [*run, line]):
            v = judge_service([*run, *after])
            assert (v.status, v.line()) == (1, f"DOES NOT HOLD the program stopped with {name} after the run")
        # the first such line behind a line the stop cut, and behind the head of a record
        # that was under way, whose length then takes the rest of the capture
        for cut in (b"S 0x0000000" + line.encode() + b"\r\n", b"\xa5\x02\xff\x7f" + (line + "\r\n").encode() * 2):
            v = check_service.judge(capture_of(run) + cut, SPERIOD, SSLOTS, service_row(), jobs=1)
            assert (v.status, v.line()) == (1, f"DOES NOT HOLD the program stopped with {name} after the run")
        v = judge_service([*run[:2], line, *START, *run], start=[])  # of an earlier program: named, not judged
        assert (v.line(), v.others) == ("HOLDS", [f"not judged, a run before the banner: 1 ended with {name}"])
    refused = [run[0], "REFUSED N_CHANNELS 0x00000001"]
    assert judge_service([*refused, *refused]).reasons == [
        "the first run after the banner ended with REFUSED N_CHANNELS 0x00000001"
    ]
    v = judge_service([*run, *failed, *refused, *failed, *run[:4]])
    assert (v.line(), v.others) == ("HOLDS", ["not judged, a run after it: 1 ended with REFUSED, 2 ended with SETUP_FAILED"])
    # what ran before the restart is another program's: named, whatever it did
    v = judge_service([*failed, *failed, *bad, *run[:6], *START, *run, *run[:3]], start=[])
    assert (v.line(), v.others) == ("HOLDS", ["not judged, a run before the banner: 2 ended with SETUP_FAILED, 1 whole"])
    # two restarts: the last one's run
    assert judge_service([*bad[:9], *START, *run]).line() == "HOLDS"
    assert judge_service([*run, *START, *bad]).unmarked_mismatch
    # a record that began after the restart cannot tell the run from an earlier program's
    v = judge_service(run, start=[])
    assert v.no_verdict and v.reasons == ["no banner of the service program in the log: the record must begin before the restart"]
    for lines in ([], run[:1], ["pass 0x00000001", "end pass"]):
        assert judge_service(lines).reasons == ["no run after the program's banner"]
    # a start inside a run leaves no whole run
    v = judge_service([*run[:5], *START, *run[:7]])
    assert v.no_verdict and v.reasons == ["the run has no END line"]
    assert judge_service(run[:-1]).reasons == ["the run has no END line"]
    # and a banner inside a whole run leaves none after it
    assert judge_service([*run[:5], START[1], *run[5:]]).reasons == ["no run after the program's banner"]


def test_the_checker_prints_the_other_runs_before_its_verdict(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(gen_service, "BUILD", tmp_path)
    gen_service.main([str(SPERIOD), "--short", "2", "--long", "2", "--short-len", "64", "--long-len", "128"])
    run = service_console()
    log = tmp_path / "row.log"
    log.write_bytes(capture_of([*run, *run[:2], "RATIO_FAILED 0x0000004B", *run[:5]]))
    args = [str(log), "--slots", str(tmp_path / "service_slots.json"), "--cache", str(tmp_path / "cache"),
            "--options", *map(str, SROW), "--seconds", "3", "--build-id", f"{BUILD_ID:X}", "--channels", "10"]  # fmt: skip
    capsys.readouterr()
    assert check_service.main(args) == 0
    assert capsys.readouterr().out == "not judged, a run after it: 1 ended with RATIO_FAILED\nHOLDS\n"


def test_the_model_s_streams_come_from_ten_processes_too():
    assert check_service.judge(capture_of(service_console()), SPERIOD, SSLOTS, service_row()).status == 0


def test_a_wrong_crc_without_a_mark_is_an_unmarked_mismatch():
    good = service_console()
    for sec, k in ((1, 0), (2, 3), (3, 1)):
        v = judge_service(replaced(good, s_line(sec, k), s_line(sec, k, crc=STREAMS[k][sec * PER_SEC - 1] ^ 1)))
        assert (v.holds, v.unmarked_mismatch, v.status) == (False, True, 2)
        assert v.reasons == [f"slot {k}: the CRC through dump {sec * PER_SEC} is not the model's, and no mark came before"]
        assert v.line() == "UNMARKED MISMATCH " + v.reasons[0]
    # the model's CRC of another count is wrong as well
    v = judge_service(replaced(good, s_line(2, 2), s_line(2, 2, count=21, crc=STREAMS[2][19])))
    assert v.unmarked_mismatch


def test_a_slot_that_returns_no_dump_in_a_second_does_not_hold():
    good = service_console()
    # slot 1's count stands still after the first second, with the model's CRC through it
    stalled = good
    for sec in (2, 3):
        stalled = replaced(stalled, s_line(sec, 1), s_line(sec, 1, count=PER_SEC))
    v = judge_service(stalled)
    assert (v.status, v.reasons) == (1, ["slot 1: no dump in second 2"])
    # every slot, as after a core that was reset
    for k in (0, 2, 3):
        for sec in (2, 3):
            stalled = replaced(stalled, s_line(sec, k), s_line(sec, k, count=PER_SEC))
    v = judge_service(stalled)
    assert (v.status, v.reasons) == (1, [f"slot {k}: no dump in second 2" for k in range(4)])
    # a slot that never returned one: the CRC of no dump is the model's
    never = good
    for sec in (1, 2, 3):
        never = replaced(never, s_line(sec, 2), s_line(sec, 2, count=0, crc=0))
    v = judge_service(never)
    assert (v.status, v.line()) == (1, "DOES NOT HOLD slot 2: no dump in second 1")
    # in the last second alone
    last = replaced(good, s_line(3, 0), s_line(3, 0, count=2 * PER_SEC))
    assert judge_service(last).reasons == ["slot 0: no dump in second 3"]


def marked(lines: list[str], k: int, at: int, crc: int | None = None) -> list[str]:
    """The console with slot k marked at count `at`: its K line, and from there on S lines
    with a mark and a CRC the model does not have."""
    out = []
    for line in lines:
        f = line.split()
        if f[0] == "S" and int(f[2], 16) == k and (count := int(f[3], 16)) >= at:
            if count - PER_SEC < at:
                out.append("K " + " ".join(map(word, (k, at, STREAMS[k][at - 1] if crc is None else crc))))
            out.append(s_line(int(f[1], 16), k, crc=None if count == at else 0xDEADBEEF, marks=1))
        else:
            out.append(line)
    return out


def test_a_marked_slot_is_compared_up_to_its_mark():
    v = judge_service(marked(service_console(), 1, 14))
    assert (v.holds, v.unmarked_mismatch, v.no_verdict, v.status) == (False, False, False, 1)
    assert v.reasons == ["slot 1: marked at dump 14"]
    assert v.line() == "DOES NOT HOLD slot 1: marked at dump 14"
    # a mark at the very count a second ends with: that second's line is still compared
    assert judge_service(marked(service_console(), 2, 20)).status == 1
    bad = replaced(marked(service_console(), 2, 20), s_line(2, 2, marks=1), s_line(2, 2, crc=5, marks=1))
    assert judge_service(bad).unmarked_mismatch
    # the CRC through the mark must be the model's
    v = judge_service(marked(service_console(), 1, 14, crc=STREAMS[1][13] ^ 0x100))
    assert (v.unmarked_mismatch, v.status) == (True, 2)
    # and so must every line before the mark
    before = replaced(marked(service_console(), 1, 14), s_line(1, 1), s_line(1, 1, crc=7))
    assert judge_service(before).unmarked_mismatch
    # a verdict comes after its dump: a line may show a later count and no mark yet
    late = marked(service_console(), 3, 9)
    late = replaced(late, s_line(1, 3, crc=0xDEADBEEF, marks=1), s_line(1, 3, crc=0xDEADBEEF))
    assert judge_service(late).status == 1


def test_the_program_s_line_of_counters_it_could_not_read_does_not_hold(tmp_path):
    # the line as the program itself prints it, on the host, in a second whose read of the
    # link's counters failed: both words all ones
    p = Program(tmp_path / "counters", loops=0)
    p.lib.service_host_counters(TIMEOUT)
    (unread,) = (line for line in p.second() if line.startswith("L "))
    p.lib.service_host_counters(OK)
    (read,) = (line for line in p.second() if line.startswith("L "))
    assert unread.split()[:4] == ["L", word(1), word(M32), word(M32)]
    assert read.split()[:4] == ["L", word(2), word(0), word(0)]
    good = service_console()
    v = judge_service(replaced(replaced(good, l_line(1), unread), l_line(2), read))
    assert (v.holds, v.no_verdict) == (False, False)
    assert v.reasons == ["second 1: LINK_STATUS 0xFFFFFFFF", "second 1: LINK_STATUS2 0xFFFFFFFF"]
    # and the same console with the line of a second it could read holds
    assert judge_service(replaced(good, l_line(2), read)).holds


def test_a_gap_a_mark_an_overload_or_a_moved_counter_does_not_hold():
    good = service_console()
    cases = {
        "second 2: 1 overloads": replaced(good, t_line(2), t_line(2, over=1)),
        "second 3: LINK_STATUS 0x00000001": replaced(good, l_line(3), l_line(3, status=1)),
        "second 1: LINK_STATUS2 0x00000002": replaced(good, l_line(1), l_line(1, status2=2, repeats=2)),
        "second 2: 3 read frames failed their check": replaced(good, l_line(2), l_line(2, read_failures=3)),
        "second 3: 1 requests failed": replaced(good, q_line(3), q_line(3, done=4, failed=1)),
        "second 3: 2 requests met a moved counter": replaced(good, q_line(3), q_line(3, moved=2)),
    }
    for reason, lines in cases.items():
        v = judge_service(lines)
        assert (v.holds, v.unmarked_mismatch, v.no_verdict, v.status) == (False, False, False, 1), reason
        assert v.reasons == [reason]
    # a gap: the slot is marked at the last dump before it, and the lines after count it
    lines = marked(good, 0, 23)
    lines = replaced(lines, s_line(3, 0, crc=0xDEADBEEF, marks=1), s_line(3, 0, crc=0xDEADBEEF, gaps=2, marks=1))
    v = judge_service(lines)
    assert v.status == 1 and v.reasons == ["slot 0: marked at dump 23", "slot 0: 2 dumps lost"]


def test_a_torn_or_missing_line_is_no_verdict():
    good = service_console()
    # each console with the reason the checker gives for it, or the reason's beginning
    torn_line = "a line that is not the program's, or a torn one: "
    missing = "a line is missing, or one of a second the run does not have"
    no_k = "a mark or a lost dump without the slot's K line before it"
    torn = {
        "a short line": (replaced(good, s_line(2, 1), s_line(2, 1)[:-13]), torn_line + s_line(2, 1)[:-13]),
        "a field cut short": (replaced(good, s_line(2, 1), s_line(2, 1)[:-3]), torn_line + s_line(2, 1)[:-3]),
        "a field with a character too many": (replaced(good, s_line(2, 1), s_line(2, 1) + "0"), torn_line + s_line(2, 1) + "0"),
        "a field in small letters": (replaced(good, l_line(2), l_line(2).replace("0x80000000", "0x8000000a")), torn_line + "L 0x00000002 "),
        "a field that is no number": (replaced(good, t_line(1), t_line(1).replace("0x", "0y", 1)), torn_line + "T 0y00000001 lat "),
        "two lines run together": (replaced(good, l_line(2), l_line(2) + q_line(2)), torn_line + l_line(2) + q_line(2)),
        "a slot's line missing": (replaced(good, s_line(3, 2), None), missing),
        "a slot's line twice": (replaced(good, s_line(3, 2), s_line(3, 2) + "\n" + s_line(3, 2)), "a line that came twice: " + s_line(3, 2)),
        "the time line missing": (replaced(good, t_line(2), None), "the run names 3 seconds and has the lines of 2"),
        "the counters' line missing": (replaced(good, l_line(3), None), missing),
        "the requests' line missing": (replaced(good, q_line(1), None), missing),
        "a second missing": ([x for x in good if x.split()[1] != word(2) or x[0] not in "STLQ"], "the run names 3 seconds and has the lines of 2"),
        "the end missing": (good[:-1], "the run has no END line"),
        "the end of another second": ([*good[:-1], f"END {word(2)}"], "the run of 3 seconds ends with END 0x00000002"),
        "no run at all": (["pass 0x00000001", "end pass"], "no run after the program's banner"),
        "the slots' line missing": (replaced(good, good[1], None), "no SERVICE line after the OPTIONS line"),
        "a slot's start missing": (replaced(good, good[3], None), missing),
        "a line of another program": ([*good[:5], "ch 0 SLOT 0x00000000", *good[5:]], torn_line + "ch 0 SLOT 0x00000000"),
        "a refusal": ([good[0], "REFUSED N_CHANNELS 0x00000001"], "the first run after the banner ended with REFUSED N_CHANNELS 0x00000001"),
        "a count that went back": (replaced(good, s_line(3, 0), s_line(3, 0, count=15)), "slot 0: a count that went back"),
        "a mark without its line": (replaced(good, s_line(3, 0), s_line(3, 0, marks=1)), "slot 0: " + no_k),
        "a mark counted before its dump": (replaced(marked(good, 1, 25), s_line(2, 1), s_line(2, 1, marks=1)), "slot 1: " + no_k),
        "a gap without a mark": (replaced(good, s_line(3, 0), s_line(3, 0, gaps=1)), "slot 0: " + no_k),
        "two marks' lines for one slot": ([*marked(good, 1, 14)[:-1], f"K {word(1)} {word(15)} {word(0)}", good[-1]], "a line that came twice: K 0x00000001 0x0000000F 0x00000000"),
        "a latch where no set read was asked for": ([*good[:-1], m_line(3, 1, 0, 50_000), good[-1]], "a measurement set in a run without the set read"),
    }
    for name, (lines, reason) in torn.items():
        v = judge_service(lines)
        assert (v.holds, v.unmarked_mismatch, v.no_verdict, v.status) == (False, False, True, 2), name
        # the reason is the row's own: a refusal for another cause would pass no row
        assert len(v.reasons) == 1 and v.reasons[0].startswith(reason), (name, v.reasons)
        assert v.line() == "NO VERDICT " + v.reasons[0], name


def brute_latches(s, n_samples: int) -> list[tuple]:
    """The channel's state after each of 0 to n_samples samples of the constant input, a
    sample at a time."""
    from fpgamodel.channel import Channel

    ch = Channel(np.array(s.code, dtype=np.uint64), code_len=s.code_len, data_bits=np.array(s.data, dtype=np.uint64))
    ch.sample_iq = bool(s.input)
    ch.set_steps(s.carr0, s.code0)
    ch.set_phase(s.carr_phase, s.code_frac, s.code_chip)
    ch.enabled = True
    out = []
    for _ in range(n_samples + 1):
        m = ch.measurement()
        out.append((m.code_frac, m.chip_q, m.carr_phase, m.epoch))
        d = ch.step(0)
        if d is not None:
            ch.set_steps(*s.pair(d.epoch))
    return out


def test_latches_are_compared_at_meas_sample_less_the_start_sample():
    s = SSLOTS[2]
    brute = brute_latches(s, 9001)
    samples = [STARTS[2], STARTS[2] + 1, STARTS[2] + 4567, STARTS[2] + 9000, STARTS[2] + 9001]
    got = check_service.model_latches(s, STARTS[2], samples)
    assert got == [brute[n - STARTS[2]] for n in samples]
    assert got[0] == (s.code_frac, s.code_chip, s.carr_phase, 0) and got[3][3] >= 4
    # a latch at the very sample that completes a dump, and the one before
    ends = [n for n in range(1, 9001) if brute[n][3] != brute[n - 1][3]]
    assert len(ends) >= 4
    assert check_service.model_latches(s, 0, ends) == [brute[n] for n in ends]
    assert check_service.model_latches(s, 0, [n - 1 for n in ends]) == [brute[n - 1] for n in ends]

    good = service_console(set_read=1)
    assert judge_service(good, set_read=1).status == 0
    # the latch of the model at MEAS_SAMPLE itself is not the slot's
    sample = 3000 + 2 * PER_SEC * SPERIOD - 4321
    wrong = check_service.model_latches(SSLOTS[1], 0, [sample])[0]
    v = judge_service(replaced(good, m_line(2, 2, 1, sample), m_line(2, 2, 1, sample, latch=wrong)), set_read=1)
    assert (v.unmarked_mismatch, v.status) == (True, 2)
    assert v.reasons == ["slot 1: the latch of set 2 is not the model's, and no mark came before"]
    for i in range(4):  # each of the four latch words is compared
        latch = list(check_service.model_latches(SSLOTS[1], STARTS[1], [sample])[0])
        latch[i] ^= 1
        lines = replaced(good, m_line(2, 2, 1, sample), m_line(2, 2, 1, sample, latch=latch))
        assert judge_service(lines, set_read=1).unmarked_mismatch, i
    # after its mark a slot's latches are not compared
    lines = marked(good, 1, 14)
    lines = replaced(lines, m_line(2, 2, 1, sample), m_line(2, 2, 1, sample, latch=wrong))
    assert judge_service(lines, set_read=1).status == 1
    # a set read that was asked for and never came
    v = judge_service(service_console(), set_read=1)
    assert v.no_verdict
    v = judge_service([x for x in good if x[0] != "M"], set_read=1)
    assert v.status == 1 and v.reasons == ["second 1: no measurement set was read"]


def test_with_the_set_read_every_second_has_a_whole_set():
    good = service_console(seconds=3, set_read=1)
    sets = [x for x in good if x[0] == "M"]
    assert len(sets) == 12 and judge_service(good, set_read=1).line() == "HOLDS"
    # a set read that stops after its first second does not hold
    v = judge_service([x for x in good if x not in sets[4:]], set_read=1)
    assert (v.status, v.reasons) == (1, ["second 2: no measurement set was read"])
    v = judge_service([x for x in good if x not in sets[4:8]], set_read=1)
    assert (v.status, v.reasons) == (1, ["second 2: no measurement set was read"])
    # more than one set in a second is what a program prints
    sample = 3000 + 2 * PER_SEC * SPERIOD + 99
    more = [m_line(2, 7, k, sample) for k in range(4)]
    at = good.index(sets[4])
    assert judge_service([*good[:at], *more, *good[at:]], set_read=1).line() == "HOLDS"
    # a set is printed whole: one that lacks a slot's line, has one twice, or lies in two
    # seconds or in none of the run's is a record that is not the program's
    torn = {
        "one line of a set": [x for x in good if x not in sets[1:4]],
        "one line alone in the run": [x for x in good if x not in sets[1:]],
        "a line twice": [*good[:at], sets[4], *good[at:]],
        "a set in two seconds": replaced(good, sets[5], m_line(3, 2, 1, 3000 + 2 * PER_SEC * SPERIOD - 4321)),
        "a set of a second the run does not have": [*good[:at], *(m_line(4, 9, k, sample) for k in range(4)), *good[at:]],
    }
    for name, lines in torn.items():
        v = judge_service(lines, set_read=1)
        assert v.no_verdict and len(v.reasons) == 1, name
    assert judge_service(torn["one line alone in the run"], set_read=1).reasons == [
        "measurement set 1: not one line for every slot in a second of the run"
    ]
    assert judge_service(torn["a line twice"], set_read=1).reasons == [f"a line that came twice: {sets[4]}"]


def test_a_damaged_record_in_the_run_is_no_verdict():
    from fpgamodel import obslog

    whole = obslog.frame(obslog.REC_EVENT, bytes([3, 255]))
    bad = bytes([*whole[:5], whole[5] ^ 1, *whole[6:]])  # one wrong bit in the payload
    good = service_console(seconds=3, set_read=1)
    second = [i for i, x in enumerate(good) if x.startswith("M " + word(2))]

    def judged(damaged_before: int, whole_after: int, lines=good, tail=b""):
        """The verdict on the lines with the damaged record before one and a whole record
        after another, and the capture."""
        capture = capture_of([])
        for i, line in enumerate(lines):
            capture += bad * (i == damaged_before) + line.encode() + b"\r\n" + whole * (i == whole_after)
        return check_service.judge(capture + tail, SPERIOD, SSLOTS, service_row(set_read=1), jobs=1), capture

    assert judged(-1, second[-1])[0].line() == "HOLDS"
    # the damaged record takes the second's latch lines with it, up to the next whole record:
    # what is left is a run with eight latch lines, each the model's
    v, capture = judged(second[0], second[-1])
    assert sum(x.startswith("M ") for x in console.text_of(capture).splitlines()) == 8
    why = f"1 damaged records in the run, the first at byte {capture.index(bad)} of the log: lines may be missing"
    assert (v.status, v.reasons) == (2, [why]) and v.line() == "NO VERDICT " + why
    # a wrong latch among the lines that went is not seen: no verdict is the most that can be said
    sample = 3000 + 2 * PER_SEC * SPERIOD - 4321
    wrong = replaced(good, m_line(2, 2, 0, sample), m_line(2, 2, 0, sample, latch=(1, 2, 3, 4)))
    assert judged(-1, second[-1], wrong)[0].unmarked_mismatch
    assert judged(second[0], second[-1], wrong)[0].reasons == [why]
    # without a whole record after it the damaged one takes the rest of the run
    assert judged(second[0], -1)[0].reasons == [why]
    # damage after the run's END line, or before the restart, is not the run's
    assert judged(-1, -1, tail=bad + b"garbage\r\n")[0].line() == "HOLDS"
    v = check_service.judge(bad + b"lines\r\n" + judged(-1, -1)[1], SPERIOD, SSLOTS, service_row(set_read=1), jobs=1)
    assert v.line() == "HOLDS"


def test_counts_and_latches_past_the_run_s_seconds_are_refused_before_the_replay(monkeypatch):
    good = service_console(seconds=3, set_read=1)
    sample = 3000 + 3 * PER_SEC * SPERIOD - 4321
    latch = check_service.model_latches(SSLOTS[1], STARTS[1], [sample])[0]
    assert judge_service(good, set_read=1).holds
    # at the bound: the run's counts and latches are 60,000 samples and less
    monkeypatch.setattr(check_service, "RATE_CEILING", 15_000)
    assert judge_service(good, set_read=1).holds
    monkeypatch.setattr(check_service, "RATE_CEILING", 14_000)
    assert judge_service(good, set_read=1).reasons == ["slot 0: a count or a latch past what 3 seconds can hold"]
    monkeypatch.undo()

    def no_replay(*_):
        raise AssertionError("the model was replayed")

    monkeypatch.setattr(check_service, "replay", no_replay)
    cases = {
        # one wrong digit in the last second's count of a slot: no later line contradicts it
        "a count": replaced(good, s_line(3, 1), s_line(3, 1, count=30 | 1 << 31, crc=5)),
        # one wrong bit in the high word of a latch's sample
        "a latch": replaced(good, m_line(3, 3, 1, sample, latch), m_line(3, 3, 1, sample | 1 << 44, latch)),
        # a mark's count in a run whose S lines show no mark
        "a mark": [*good[:-1], " ".join(["K", word(1), word(1 << 30), word(5)]), good[-1]],
    }
    for name, lines in cases.items():
        v = judge_service(lines, set_read=1)
        assert v.no_verdict and v.reasons == ["slot 1: a count or a latch past what 3 seconds can hold"], name
    # two lines that agree on a number of seconds the run does not have, and a run of none
    far = [x.replace(f"seconds {word(3)}", f"seconds {word(1000)}") for x in good[:-1]] + [f"END {word(1000)}"]
    v = judge_service(far, set_read=1, seconds=None)
    assert v.no_verdict and v.reasons == ["the run names 1000 seconds and has the lines of 3"]
    v = judge_service(service_console(seconds=0), seconds=None)
    assert v.no_verdict and v.reasons[0].startswith("a run of no second or of no slot: SERVICE ")


def test_the_options_line_must_be_the_row_asked_for():
    good = service_console()
    assert check_service.options_line(SROW) == (
        "OPTIONS nucleo-evn-service QUAD 0x00000001 PRESCALER 0x00000007 SSHIFT 0x00000000 "
        "IOSPEED 0x00000001 HEADER_ALT 0x00000000 CLOCK 0x00000001 MOVER 0x00000000 KERNEL 0x00000001"
    )
    for i in range(len(SROW)):
        other = tuple(v ^ (j == i) for j, v in enumerate(SROW))
        v = judge_service(good, options=other)
        assert v.no_verdict and "OPTIONS" in v.reasons[0], i
    # a row can name the line itself (the host's build prints another than the board's)
    assert judge_service(good, options=good[0]).status == 0
    assert judge_service(good, options=good[0] + " ").no_verdict
    for change in ({"seconds": 4}, {"set_read": 1}, {"bulk": 1}, {"standin": 0}, {"build_id": 5}, {"channels": 4}):
        assert judge_service(good, **change).no_verdict, change
    # what the row does not name is not asked for
    assert judge_service(good, seconds=None, build_id=None, channels=None).status == 0
    # the slots the console names are the generator's
    lines = replaced(good, good[1], good[1].replace(f"period {word(SPERIOD)}", f"period {word(SPERIOD + 1)}"))
    assert judge_service(lines).no_verdict
    lines = replaced(good, good[2], good[2].replace(word(64), word(65)))
    assert judge_service(lines).no_verdict


def test_the_model_s_digest_follows_its_sources(tmp_path, monkeypatch):
    import fpgamodel

    digest = check_service.model_digest.__wrapped__
    assert digest() == check_service.model_digest()
    copied = shutil.copytree(os.path.dirname(fpgamodel.__file__), tmp_path / "fpgamodel")
    monkeypatch.setattr(fpgamodel, "__file__", str(copied / "__init__.py"))
    assert digest() == check_service.model_digest()
    with (copied / "channel.py").open("a") as f:
        f.write("# another model\n")
    assert digest() != check_service.model_digest()


def test_a_cached_stream_is_kept_under_the_model_s_digest(tmp_path, monkeypatch):
    s = SSLOTS[3]
    assert check_service.model_stream(s, 25, cache=tmp_path) == STREAMS[3][:25]
    (kept,) = tmp_path.iterdir()
    # a kept stream of other numbers under this model's name is taken for the model's ...
    np.save(kept, np.arange(25, dtype=np.uint32))
    assert check_service.model_stream(s, 25, cache=tmp_path) == list(range(25))
    # ... and never under another model's: the stream is replayed and kept beside it
    monkeypatch.setattr(check_service, "model_digest", lambda: "another model")
    assert check_service.model_stream(s, 25, cache=tmp_path) == STREAMS[3][:25]
    (new,) = set(tmp_path.iterdir()) - {kept}
    assert list(np.load(new)) == STREAMS[3][:25]
    # a kept file that does not load, or holds something else, is made again
    for content in (b"", b"no array", None):
        new.write_bytes(content) if content is not None else np.save(new, np.zeros((25, 2)))
        assert check_service.model_stream(s, 25, cache=tmp_path) == STREAMS[3][:25]
        assert list(np.load(new)) == STREAMS[3][:25]


def test_a_cached_stream_is_the_model_s(tmp_path):
    s = SSLOTS[3]
    assert check_service.model_stream(s, 25, cache=tmp_path) == STREAMS[3][:25]
    files = list(tmp_path.iterdir())
    assert len(files) == 1
    assert check_service.model_stream(s, 10, cache=tmp_path) == STREAMS[3][:10]
    assert check_service.model_stream(s, 40, cache=tmp_path) == STREAMS[3][:40]  # longer: replayed
    assert list(tmp_path.iterdir()) == files
    assert check_service.model_stream(SSLOTS[2], 5, cache=tmp_path) == STREAMS[2][:5]
    assert len(list(tmp_path.iterdir())) == 2
    # the stream is the CRC of the count and the eight sums, high byte first
    import struct
    import zlib

    from fpgamodel.channel import Channel

    ch = Channel(np.array(s.code, dtype=np.uint64), code_len=s.code_len, data_bits=np.array(s.data, dtype=np.uint64))
    ch.sample_iq = True
    ch.set_steps(s.carr0, s.code0)
    ch.set_phase(s.carr_phase, s.code_frac, s.code_chip)
    ch.enabled = True
    d = ch.run(np.zeros(3000, dtype=np.int64), max_dumps=1)[0]
    assert d.epoch == 1 and (d.ip, d.qp) != (0, 0)
    words = struct.pack(">I8i", 1, d.ie, d.qe, d.ip, d.qp, d.il, d.ql, d.ipd, d.qpd)
    assert STREAMS[3][0] == zlib.crc32(words)


def test_the_service_checker_s_exit_status(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(gen_service, "BUILD", tmp_path)
    gen_service.main([str(SPERIOD), "--short", "2", "--long", "2", "--short-len", "64", "--long-len", "128"])
    log = tmp_path / "row.log"
    args = [str(log), "--slots", str(tmp_path / "service_slots.json"), "--cache", str(tmp_path / "cache"),
            "--options", *map(str, SROW), "--seconds", "3", "--build-id", f"{BUILD_ID:X}", "--channels", "10"]  # fmt: skip
    for lines, status, last in (
        (service_console(), 0, "HOLDS"),
        (marked(service_console(), 1, 14), 1, "DOES NOT HOLD slot 1: marked at dump 14"),
        (replaced(service_console(), s_line(1, 0), s_line(1, 0, crc=1)), 2, "UNMARKED MISMATCH"),
        (service_console()[:-1], 2, "NO VERDICT"),
    ):
        log.write_bytes(capture_of(lines))
        assert check_service.main(args) == status
        assert capsys.readouterr().out.splitlines()[-1].startswith(last)
    assert (tmp_path / "cache").is_dir()
    # a saved console with records of the receiver's log between its lines reads the same
    log.write_bytes(capture_of([]) + spliced(service_console()))
    assert check_service.main(args) == 0
    assert capsys.readouterr().out.splitlines()[-1] == "HOLDS"
    marked_too = capture_of([]) + spliced(marked(service_console(), 1, 14))
    log.write_bytes(marked_too)
    assert check_service.main(args) == 1
    capsys.readouterr()
    # a run with the set read: the sets' figure is printed, the verdict stays the last line
    log.write_bytes(capture_of(service_console(set_read=1)))
    assert check_service.main([*args, "--set", "1"]) == 0
    assert capsys.readouterr().out.splitlines()[-2:] == [
        "measurement sets: 3 printed and compared, 0 read and not printed", "HOLDS"]  # fmt: skip


def test_a_checker_that_cannot_judge_says_so_with_status_2(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(gen_service, "BUILD", tmp_path)
    gen_service.main([str(SPERIOD), "--short", "2", "--long", "2", "--short-len", "64", "--long-len", "128"])
    capsys.readouterr()
    log, slots = tmp_path / "row.console", tmp_path / "service_slots.json"
    args = [str(log), "--slots", str(slots), "--cache", str(tmp_path / "cache"), "--options", *map(str, SROW)]
    log.write_bytes(capture_of(service_console()))
    assert check_service.main(args) == 0
    capsys.readouterr()
    # a file that is not there, a slots file that is not the generator's: status 2 under
    # the checker's own last line, where a traceback alone ends with the status of DOES NOT HOLD
    for change, error in (
        (log.unlink, "FileNotFoundError"),
        (lambda: (log.write_bytes(capture_of(service_console())), slots.write_text("{}")), "KeyError"),
        (slots.unlink, "FileNotFoundError"),
    ):
        change()
        assert check_service.main(args) == 2
        out, err = capsys.readouterr()
        assert out.splitlines()[-1].startswith(f"NO VERDICT the checker could not judge: {error}: "), out
        assert err.startswith("Traceback (most recent call last):")
    # the records' checker the same, under its own
    olog = tmp_path / "session.olog"
    olog.write_bytes(b"".join(_made_log()))
    log.write_bytes(obs_console(_made_log()))
    assert check_obs.main([str(log), "--log", str(olog)]) == 0
    capsys.readouterr()
    olog.unlink()
    assert check_obs.main([str(log), "--log", str(olog)]) == 2
    out, err = capsys.readouterr()
    assert out.splitlines()[-1].startswith("NOTHING TO COMPARE (the checker could not judge: FileNotFoundError: ")
    assert err.startswith("Traceback (most recent call last):")


def loader_tree(tmp_path):
    """A copy of the loader and the playback row scripts in a tree of its own, whose build
    directory they write, with stand-ins for the loader, make and the interpreter that
    write down how they were called (the checkers' stand-in exits with CHECK_EXIT of the
    environment); and a function that makes an image's directory."""
    tools = tmp_path / "firmware" / "tools"
    tools.mkdir(parents=True)
    for script in ("load.sh", "bench.sh", "bench_l5.sh"):
        shutil.copy(FIRMWARE / "tools" / script, tools)
    calls, bin_ = tmp_path / "calls", tmp_path / "bin"
    bin_.mkdir()
    for name, body in (("openFPGALoader", f'echo "loader $*" >> {calls}\nexit ${{LOADER_EXIT:-0}}\n'), ("lsusb", ""), ("sleep", ""),
                       ("make", f'echo "make $*" >> {calls}\necho verified successfully\n'),
                       ("python-stub", f'echo "python $*" >> {calls}\ncase $1 in tools/check*) exit ${{CHECK_EXIT:-0}} ;; esac\n')):  # fmt: skip
        (bin_ / name).write_text("#!/bin/sh\n" + body)
        (bin_ / name).chmod(0o755)
    images = tmp_path / "images"

    def image(name: str, shape: str = "N_CHANNELS=10: LUT4 19978 of 32256", ids=("build id 0x1b859a70",),
              hashed: str = "top.bit sha256 {}") -> str:  # fmt: skip
        (images / name).mkdir(parents=True, exist_ok=True)
        (images / name / "top.bit").write_bytes(name.encode())
        digest = hashlib.sha256(name.encode()).hexdigest()
        lines = [*([shape] if isinstance(shape, str) else shape), "source 1b859a7", *ids, "placement seed 1", hashed.format(digest)]
        (images / name / "report.txt").write_text("".join(line + "\n" for line in lines))
        return digest

    env = {k: v for k, v in os.environ.items() if k not in ("CHANNELS", "BUILD_ID", "KIND", "LOGDIR")}
    env |= {"PATH": f"{bin_}:{os.environ['PATH']}", "EVN_BUILD": str(images), "PYTHON": str(bin_ / "python-stub")}
    return tools, calls, env, image


def test_the_loader_records_the_image_it_loaded(tmp_path):
    tools, calls, env, image = loader_tree(tmp_path)
    record = tools.parent / "build" / "loaded-image"

    def load(*args, **more):
        return subprocess.run(["bash", str(tools / "load.sh"), *args], capture_output=True, text=True,
                              env=env | more, timeout=60, check=False)  # fmt: skip

    digest = image("n10")
    run = load("n10")
    assert run.returncode == 0 and run.stdout.startswith(f"n10 (source 1b859a7, sha {digest[:12]}): loader exit 0; ")
    assert record.read_text() == f"IMAGE=n10\nCHANNELS=10\nKIND=full\nBUILD_ID=0x1b859a70\nSHA256={digest}\n"
    assert calls.read_text() == f"loader -b crosslinknx_evn {tmp_path}/images/n10/top.bit\n"
    # an image built without the data code names its kind behind the count
    digest = image("ca1", "N_CHANNELS=1 (ca): LUT4 2478 of 32256")
    assert load("ca1").returncode == 0
    assert record.read_text() == f"IMAGE=ca1\nCHANNELS=1\nKIND=ca\nBUILD_ID=0x1b859a70\nSHA256={digest}\n"
    # a loader that fails leaves no record, and its exit status is the script's
    calls.unlink()
    assert load("n10", LOADER_EXIT="1").returncode == 1 and calls.exists() and not record.exists()
    # what is not loaded: no image named or two, and a report that does not say what was built
    assert load("ca1").returncode == 0
    calls.unlink()
    for args, why in (((), "usage: load.sh IMAGE"), (("n10", "ca1"), "usage: load.sh IMAGE"), (("",), "usage: load.sh IMAGE")):
        run = load(*args)
        assert (run.returncode, run.stdout) == (3, why + "\n") and not calls.exists()
    assert record.exists()  # a call that names no image has loaded none: the record stands
    reports = {
        "report.txt does not name one channel count": [
            {"shape": "LUT4 19978 of 32256"}, {"shape": "N_CHANNELS=: LUT4"}, {"shape": "N_CHANNELS=10 (other): LUT4"},
            {"shape": "N_CHANNELS=10 LUT4"}, {"shape": ("N_CHANNELS=10: LUT4", "N_CHANNELS=1: LUT4")}],
        "report.txt does not name one build id": [
            {"ids": ()}, {"ids": ("build id 0x1b859a70", "build id 0x00000001")}, {"ids": ("build id 1b859a7z",)}],
        # the file's name with its dot, not any character in its place
        "report.txt is missing or carries no hash": [{"hashed": "topXbit sha256 {}"}],
        "top.bit does not match report.txt": [{"hashed": "top.bit sha256 {}0"}, {"hashed": "top.bit sha256 0{}"}],
    }  # fmt: skip
    for why, cases in reports.items():
        for case in cases:
            image("bad", **case)
            assert load("ca1").returncode == 0 and record.exists()
            calls.unlink()
            run = load("bad")
            assert run.returncode == 3 and why in run.stdout, (case, run.stdout)
            assert not calls.exists() and not record.exists(), case


@pytest.mark.parametrize(("script", "checker"), [("bench.sh", "check.py"), ("bench_l5.sh", "check_l5.py --signal l5")])
def test_a_playback_row_holds_its_passes_to_the_image_on_record(tmp_path, script, checker):
    tools, calls, env, image = loader_tree(tmp_path)
    image("ca1", "N_CHANNELS=1 (ca): LUT4 2478 of 32256")
    subprocess.run(["bash", str(tools / "load.sh"), "ca1"], capture_output=True, env=env, timeout=60, check=True)

    def checked(**more) -> str:
        calls.unlink()
        run = subprocess.run(["bash", str(tools / script), "0", "14", "0", "1"], capture_output=True, text=True,
                             env=env | more, timeout=60, check=False)  # fmt: skip
        assert run.returncode == 0, run.stdout + run.stderr
        (call,) = [x for x in calls.read_text().splitlines() if x.startswith(f"python tools/{checker.split()[0]} ")]
        return call

    asked = " --options 0 14 0 1 0 0 0"
    assert checked() == f"python tools/{checker} --channels 1 --build-id 0x1b859a70 --kind ca" + asked
    # an image named by hand is not held to the record's kind, unless its kind is named too
    assert checked(CHANNELS="10", BUILD_ID="1b859a70") == f"python tools/{checker} --channels 10 --build-id 1b859a70" + asked
    assert checked(CHANNELS="10", BUILD_ID="1b859a70", KIND="full").endswith(" --build-id 1b859a70 --kind full" + asked)


@pytest.mark.parametrize(("script", "name"), [("bench.sh", "bench"), ("bench_l5.sh", "bench-l5")])
def test_a_playback_row_tells_a_pass_that_fails_from_a_run_that_does_not_count(tmp_path, script, name):
    tools, calls, env, image = loader_tree(tmp_path)
    image("n10")
    subprocess.run(["bash", str(tools / "load.sh"), "n10"], capture_output=True, env=env, timeout=60, check=True)
    logs = tools.parent / "build"

    def row(*args, **more):
        calls.unlink()
        run = subprocess.run(["bash", str(tools / script), "0", "14", "0", *args], capture_output=True, text=True,
                             env=env | more, timeout=60, check=False)  # fmt: skip
        return run.returncode, run.stdout, sum("tools/check" in x for x in calls.read_text().splitlines())

    status, out, checks = row("3")
    assert (status, checks) == (0, 3) and ": 3 of 3 passes equal the model" in out
    status, out, checks = row("3", CHECK_EXIT="1")
    assert (status, checks) == (1, 3) and ": 0 of 3 passes equal the model" in out
    # no whole pass read: the run ends there, and its status is not the one of a failed pass
    status, out, checks = row("3", CHECK_EXIT="2")
    assert (status, checks) == (2, 1)
    assert out == f"no whole pass read for pass 1, see build/{name}-q0-p14-s0-io1.log: this run does not count\n"
    # a row with the alternate header keeps a log of its own
    assert row("1", HEADER_ALT="1")[0] == 0 and row("1", HEADER_ALT="1", CLOCK="pll", MOVER="dma")[0] == 0
    assert sorted(x.name for x in logs.glob("bench*.log")) == [
        f"{name}-q0-p14-s0-io1-alt-pll-dma.log", f"{name}-q0-p14-s0-io1-alt.log", f"{name}-q0-p14-s0-io1.log"]  # fmt: skip


ROW_SCRIPTS = ("bench.sh", "bench_l5.sh", "service_row.sh", "matrix.sh", "load.sh")


@pytest.mark.parametrize("script", ROW_SCRIPTS)
def test_a_row_script_names_no_fixed_port_or_path(script):
    # the console is found by paths.py and everything else from the script's own place (a
    # home directory is refused in every source, by test_sources.py); that a script works
    # from its own place whatever the caller's directory is shown where each is run from
    # another one
    text = (FIRMWARE / "tools" / script).read_text()
    assert not re.search(r"/dev/(?!null)|ttyACM|ttyUSB|/tmp/|~/|by-id", text)


def stubs(tmp_path, verdict: str, status: int, flash: str = "verified successfully", records=("EQUAL", 0),
          reader: str = 'echo console > "$3"'):  # fmt: skip
    """A make and an interpreter that stand in for the board: each writes down how it was
    called; the reader's stand-in does `reader`, by default it makes the console's file;
    the checker's stand-in prints `verdict` and exits `status`, and the stand-in of
    the checker of the chain's records prints and exits with `records`. The make also
    writes down the number of its words (`words`). The interpreter
    also writes down the BAUD of its environment (`bauds`) and its build directory
    (`builds`). The row's build directory is the test's own, with a session header and
    the log it names for each rate."""
    calls = tmp_path / "calls"
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    make = bin_ / "make"
    make.write_text(f'#!/bin/sh\necho "make $*" >> {calls}\necho "$1 $#" >> {tmp_path / "words"}\n'
                    f'[ "$1" = flash-service ] && echo "{flash}"\nexit 0\n')  # fmt: skip
    python = bin_ / "python-stub"
    python.write_text(
        "#!/bin/sh\n"
        f'echo "python $*" >> {calls}\n'
        f'echo "$1 ${{BAUD:-none}}" >> {tmp_path / "bauds"}\n'
        f'echo "$1 ${{FIRMWARE_BUILD:-none}}" >> {tmp_path / "builds"}\n'
        'case $1 in\n'
        f"  tools/readcon.py) {reader} ;;\n"
        f'  tools/check_service.py) echo "a reason of its own"; echo "{verdict}"; exit {status} ;;\n'
        f'  tools/check_obs.py) echo "what was compared"; echo "{records[0]}"; exit {records[1]} ;;\n'
        "esac\n"
    )
    for script in (make, python):
        script.chmod(script.stat().st_mode | stat.S_IEXEC)
    build = tmp_path / "build"
    build.mkdir()
    session_pair(build, 5)
    env = dict(os.environ, PATH=f"{bin_}:{os.environ['PATH']}", PYTHON=str(python), LOGDIR=str(tmp_path / "rows"),
               CHANNELS="10", BUILD_ID="1b859a70", BUILD=str(build))  # fmt: skip
    env.pop("BAUD", None)
    return calls, env


def session_pair(build, hz: int, log: bytes = b"a log") -> None:
    """A session header in `build` as gen_session.py begins it, and the log it names."""
    (build / f"session_{hz}.olog").write_bytes(log)
    (build / "session.h").write_text(
        f"/* Held to session_{hz}.olog, sha256 {hashlib.sha256(log).hexdigest()}. */\n#define SESSION_SLOTS 10\n")


def run_service_row(env, *args):
    return subprocess.run(["bash", str(FIRMWARE / "tools" / "service_row.sh"), *args],
                          capture_output=True, text=True, env=env, timeout=60, check=False)  # fmt: skip


@pytest.mark.parametrize(("verdict", "status"), [
    ("HOLDS", 0),
    ("DOES NOT HOLD slot 3: 2 commits not shown in time", 1),
    ("UNMARKED MISMATCH slot 0 second 4", 2),
    ("NO VERDICT no END line", 2),
])  # fmt: skip
def test_service_row_exit_statuses(tmp_path, verdict, status):
    calls, env = stubs(tmp_path, verdict, status)
    run = run_service_row(env, "B4", "KERNEL=1", "QUAD=1", "CLOCK=pll", "PRESCALER=7", "SECONDS=5")
    assert run.returncode == status, run.stdout + run.stderr
    # one line: the row, what was built, the checker's verdict line
    wanted = ("QUAD=1 PRESCALER=7 SSHIFT=0 IOSPEED=1 HEADER_ALT=0 CLOCK=pll MOVER=blocking KERNEL=1 "
              "PERIOD_SAMPLES=37500 SECONDS=5 SET_READ=0 BULK=0 STANDIN=1 LOOPS=0")  # fmt: skip
    assert run.stdout == f"B4 {wanted}: {verdict}\n"
    made, reset, read, checked = "", "", "", ""
    for line in calls.read_text().splitlines():
        made = line if line.startswith("make flash-service") else made
        reset = line if line == "make reset" else reset
        read = line if line.startswith("python tools/readcon.py") else read
        checked = line if line.startswith("python tools/check_service.py") else checked
    assert made.endswith(wanted) and reset
    # recorded for the run and ten seconds more, and that record judged as the row built
    console = tmp_path / "rows" / "B4.console"
    assert read == f"python tools/readcon.py 15 {console} nucleo-evn-service:"
    assert checked == (f"python tools/check_service.py {console} --options 1 7 0 1 0 1 0 1 --seconds 5 "
                       "--set 0 --bulk 0 --standin 1 --loops 0 --build-id 1b859a70 --channels 10")  # fmt: skip
    # the board is started again while the record runs
    order = [line.split()[1] for line in calls.read_text().splitlines()]
    assert order.index("reset") > order.index("tools/readcon.py") < order.index("tools/check_service.py")
    log = (tmp_path / "rows" / "B4.log").read_text()
    assert "a reason of its own" in log and verdict in log


def test_service_row_takes_make_s_defaults_for_what_a_row_leaves_out(tmp_path):
    calls, env = stubs(tmp_path, "HOLDS", 0)
    run = run_service_row(env, "C", "MOVER=dma")
    defaults = dict(re.findall(r"^([A-Z_]+) \?= (\S+)$", (FIRMWARE / "Makefile").read_text(), re.MULTILINE))
    names = ("QUAD", "PRESCALER", "SSHIFT", "IOSPEED", "HEADER_ALT", "CLOCK", "MOVER", "KERNEL",
             "PERIOD_SAMPLES", "SECONDS", "SET_READ", "BULK", "STANDIN", "LOOPS")  # fmt: skip
    wanted = " ".join(f"{name}={'dma' if name == 'MOVER' else defaults[name]}" for name in names)
    assert run.stdout == f"C {wanted}: HOLDS\n" and run.returncode == 0
    text = calls.read_text()
    assert "python tools/readcon.py 70 " in text
    assert "--options 0 14 0 1 0 0 1 0 --seconds 60 --set 0 --bulk 0 --standin 1 --loops 0 " in text
    # the three the row's line leaves out when they are make's: the chain, its rate (named
    # with the chain alone) and the console's rate, which the reader takes from the row
    assert " OBS" not in run.stdout and " BAUD" not in run.stdout
    assert (tmp_path / "bauds").read_text().splitlines()[0] == f"tools/readcon.py {defaults['BAUD']}"
    session_pair(tmp_path / "build", int(defaults["OBS_HZ"]))
    run = run_service_row(env, "C", "LOOPS=1", "SET_READ=1", "OBS=1")
    assert run.returncode == 0 and run.stdout.endswith(f" OBS=1 OBS_HZ={defaults['OBS_HZ']}: HOLDS; records EQUAL\n")
    assert defaults["OBS"] == "0"
    # a rate that is not make's default is given to make
    other = str(int(defaults["BAUD"]) * 2)
    assert run_service_row(env, "C", f"BAUD={other}").stdout.endswith(f" BAUD={other}: HOLDS\n")
    assert " BAUD" not in run_service_row(env, "C", f"BAUD={defaults['BAUD']}").stdout


def test_the_readme_s_service_rows_pass_the_row_script_s_checks_and_make_s(tmp_path):
    """Every row of the README's list, and the rows its sentences make of them, as the
    script takes them: none is refused, and what the script then hands to make passes the
    Makefile's own checks of its options."""
    readme = (FIRMWARE / "README.md").read_text()
    rows_ = re.findall(r"^(\w+) ((?:[A-Z_]+=\w+ ?)+)$", readme, re.MULTILINE)
    listed = {name: words.split() for name, words in rows_}
    assert len(listed) == len(rows_) == 14 and {"Z", "A3", "B4", "D", "E", "F1", "G", "O10", "OGs"} <= set(listed)
    for sentence in ("row D runs with `MOVER=blocking` as well", "Row D0 is row D with `STANDIN=0`",
                     "are rows D to G with `LOOPS=1`"):  # fmt: skip
        assert sentence in " ".join(readme.split())
    made = {
        "D-blocking": [word for word in listed["D"] if word != "MOVER=dma"] + ["MOVER=blocking"],
        "D0": [*listed["D"], "STANDIN=0"],
    } | {f"{name}-loops": [*listed[name], "LOOPS=1"] for name in ("D", "E", "F1", "G")}
    calls, env = stubs(tmp_path, "HOLDS", 0)
    for hz in (1, 5, 10):
        session_pair(tmp_path / "build", hz)
        # the header names one log: the rows of each rate are run while it names theirs
        for name, words in (listed | made).items():
            chain = "OBS=1" in words
            if chain != (f"OBS_HZ={hz}" in words) or (not chain and hz != 1):
                continue
            run = run_service_row(env, name, *words)
            assert run.returncode == 0 and run.stdout.startswith(f"{name} QUAD="), run.stdout
            assert run.stdout.rstrip().endswith(": HOLDS; records EQUAL" if chain else ": HOLDS")
            given = run.stdout.split(":")[0].split()[1:]
            assert set(words) - {"BAUD=115200"} <= set(given)
            checked = make("-n", "clean", *given)
            assert checked.returncode == 0, checked.stderr
    assert sum("flash-service" in line for line in calls.read_text().splitlines()) == len(listed) + len(made)
    # and the two variables of the table that the script does not take
    for word in ("PILOT=e5a", "EXCERPT_DUMPS=100"):
        run = run_service_row(env, "B4", *listed["B4"], word)
        assert run.returncode == 2 and "is not a variable of the service program" in run.stdout


def test_service_row_gives_make_each_variable_as_one_word(tmp_path):
    _, env = stubs(tmp_path, "HOLDS", 0)
    run = run_service_row(env, "A1", "PERIOD_SAMPLES=37500 EXCERPT_DUMPS=100")
    # the target, the build directory, the interpreter and the fourteen variables: the value
    # with a blank is one of them, and make's to refuse
    assert (tmp_path / "words").read_text().splitlines()[0] == "flash-service 17"
    assert " PERIOD_SAMPLES=37500 EXCERPT_DUMPS=100 SECONDS=60 " in run.stdout


@pytest.mark.parametrize("script", ["bench.sh", "bench_l5.sh"])
@pytest.mark.parametrize("args", [("1", "x", "0"), ("1", "7", "0", "5", "fast"), ("1", "7"), ("1", "7", "0", "5", "1", "2"),
                                  ("1", "7", "", "5"), ("-1", "7", "0")])  # fmt: skip
def test_a_playback_row_that_is_not_numbers_is_refused(tmp_path, script, args):
    calls, env = stubs(tmp_path, "HOLDS", 0)
    run = subprocess.run(["bash", str(FIRMWARE / "tools" / script), *args],
                         capture_output=True, text=True, env=env, timeout=60, check=False)  # fmt: skip
    assert run.returncode == 1 and "QUAD PRESCALER SSHIFT [N [IOSPEED]]" in run.stdout
    assert not calls.exists()


def test_service_row_with_the_loops_builds_and_judges_without_the_stand_in(tmp_path):
    # the loops run in the stand-in's place: the row says so in its line, to make and to the checker
    calls, env = stubs(tmp_path, "HOLDS", 0)
    run = run_service_row(env, "D", "LOOPS=1", "SECONDS=5")
    assert run.returncode == 0 and run.stdout.endswith(" SECONDS=5 SET_READ=0 BULK=0 STANDIN=0 LOOPS=1: HOLDS\n")
    text = calls.read_text()
    assert " BULK=0 STANDIN=0 LOOPS=1\n" in text and " --standin 0 --loops 1 --build-id " in text
    # asked for both, the row is refused before anything is built
    calls.unlink()
    run = run_service_row(env, "D", "LOOPS=1", "STANDIN=1")
    assert run.returncode == 2 and "STANDIN" in run.stdout and not calls.exists()


def test_service_row_gives_no_verdict_without_a_verified_flash(tmp_path):
    calls, env = stubs(tmp_path, "HOLDS", 0, flash="Error: no target")
    run = run_service_row(env, "A1")
    assert run.returncode == 2 and run.stdout.startswith("A1 ") and "NO VERDICT (flash not verified" in run.stdout
    assert "check_service" not in calls.read_text()


@pytest.mark.parametrize(("reader", "why", "started_again"), [
    ("exit 1", "the console could not be read", False),  # the port did not open: no file
    ('echo console > "$3"; exit 1', "the console could not be read", True),
    ('echo console > "$3"; exit 3', "the program's banner did not come after the restart", True),
])  # fmt: skip
def test_service_row_gives_no_verdict_without_a_record_from_the_banner_on(tmp_path, reader, why, started_again):
    calls, env = stubs(tmp_path, "HOLDS", 0, reader=reader)
    run = run_service_row(env, "A1", "SECONDS=1")
    assert run.returncode == 2 and f"NO VERDICT ({why}" in run.stdout, run.stdout
    # a reader that could not open the console ends the row before the board is started again
    assert ("make reset" in calls.read_text().splitlines()) == started_again
    assert "check_service" not in calls.read_text()


def test_service_row_gives_no_verdict_when_the_checker_fails(tmp_path):
    # a checker that died prints no verdict line: its exit status 1 is not "does not hold"
    _, env = stubs(tmp_path, "Traceback (most recent call last):", 1)
    run = run_service_row(env, "A1", "SECONDS=1")
    assert run.returncode == 2 and "NO VERDICT (the checker gave no verdict" in run.stdout


@pytest.mark.parametrize(("service", "records", "status"), [
    (("HOLDS", 0), ("EQUAL (1597 records, the log began 4 times)", 0), 0),
    (("HOLDS", 0), ("DIFFERS (record 7 of the run, an epoch at byte 4411, is not record 7 of the log, an epoch)", 1), 1),
    (("DOES NOT HOLD slot 3: marked at dump 5", 1), ("EQUAL", 0), 1),
    (("HOLDS", 0), ("NOTHING TO COMPARE (the run has no record)", 2), 2),
    (("UNMARKED MISMATCH slot 0 second 4", 2), ("DIFFERS (1 records damaged on the way, the first at byte 9)", 1), 2),
])  # fmt: skip
def test_service_row_with_the_chain_holds_its_records_to_the_model_s_log(tmp_path, service, records, status):
    calls, env = stubs(tmp_path, *service, records=records)
    run = run_service_row(env, "O5", "KERNEL=1", "LOOPS=1", "SET_READ=1", "OBS=1", "OBS_HZ=5", "SECONDS=5")
    assert run.returncode == status, run.stdout + run.stderr
    # the row's line names the chain and gives both verdicts
    built = "SECONDS=5 SET_READ=1 BULK=0 STANDIN=0 LOOPS=1 OBS=1 OBS_HZ=5"
    assert run.stdout.startswith("O5 QUAD=0 ") and run.stdout.endswith(f" {built}: {service[0]}; records {records[0]}\n")
    lines = calls.read_text().splitlines()
    assert next(line for line in lines if line.startswith("make flash-service")).endswith(f" {built}")
    console = tmp_path / "rows" / "O5.console"
    assert lines[-1] == f"python tools/check_obs.py {console} --log {tmp_path / 'build' / 'session_5.olog'}"
    assert lines[-2].startswith(f"python tools/check_service.py {console} ") and " --set 1 " in lines[-2]
    log = (tmp_path / "rows" / "O5.log").read_text()
    assert "what was compared" in log and records[0] in log and "a reason of its own" in log


def test_service_row_s_words_are_the_checkers_own(tmp_path, monkeypatch, capsys):
    # the tests around this one give the row script stand-ins for the checkers; here the
    # words it gave them go to the checkers themselves, with a console the row's program
    # could have printed: an option the script names and a parser does not take, or takes
    # as another, fails here
    calls, env = stubs(tmp_path, "HOLDS", 0)
    build = tmp_path / "build"
    monkeypatch.setattr(gen_service, "BUILD", build)
    gen_service.main([str(SPERIOD), "--short", "2", "--long", "2", "--short-len", "64", "--long-len", "128"])
    monkeypatch.setattr(check_service, "BUILD", build)
    base = ("KERNEL=1", "QUAD=1", "CLOCK=pll", "PRESCALER=7", "SECONDS=3")
    assert SROW == (1, 7, 0, 1, 0, 1, 0, 1)

    def words(*row) -> list[list[str]]:
        calls.unlink(missing_ok=True)
        run = run_service_row(env, "R", *base, *row)
        assert run.returncode == 0, run.stdout + run.stderr
        return [shlex.split(x)[2:] for x in calls.read_text().splitlines() if x.startswith("python tools/check_")]

    def judged(args: list[str], capture: bytes) -> tuple[int, str]:
        Path(args[0]).write_bytes(capture)
        status = check_service.main(args)
        return status, capsys.readouterr().out.splitlines()[-1]

    with_set = capture_of(service_console(set_read=1))
    (args,) = words("SET_READ=1")
    assert judged(args, with_set) == (0, "HOLDS")
    # the same console under the words of other rows: each names what its row asked for
    # the same console under the words of rows that differ in one thing: none is its row
    for row in ((), ("SET_READ=1", "BULK=1"), ("SET_READ=1", "STANDIN=0"), ("SET_READ=1", "SECONDS=4")):
        (args,) = words(*row)
        status, line = judged(args, with_set)
        assert status == 2 and line.startswith("NO VERDICT the SERVICE line is not the row's or the slots': SERVICE "), (row, line)
    # with the loops and the chain: both checkers, the second on the log the row names
    log = _made_log()
    (args,) = words("LOOPS=1", "SECONDS=2")
    assert judged(args, obs_console(log)) == (0, "HOLDS")
    _, records = words("LOOPS=1", "SET_READ=1", "OBS=1", "OBS_HZ=5", "SECONDS=2")
    Path(records[0]).write_bytes(obs_console(log))
    Path(records[2]).write_bytes(b"".join(log))
    assert records[1] == "--log" and check_obs.main(records) == 0
    assert capsys.readouterr().out.splitlines()[-1] == "EQUAL (9 records, the log began 1 times)"


def test_service_row_gives_no_verdict_when_the_records_checker_fails(tmp_path):
    calls, env = stubs(tmp_path, "HOLDS", 0, records=("Traceback (most recent call last):", 1))
    session_pair(tmp_path / "build", 10)
    run = run_service_row(env, "O", "LOOPS=1", "SET_READ=1", "OBS=1")
    assert run.returncode == 2 and "NO VERDICT (the records' checker gave no verdict" in run.stdout
    # the rate is make's default when the row leaves it out
    text = calls.read_text()
    assert " LOOPS=1 OBS=1 OBS_HZ=10\n" in text and f"--log {tmp_path / 'build' / 'session_10.olog'}" in text


def test_service_row_judges_by_the_files_of_the_directory_it_builds_in(tmp_path):
    calls, env = stubs(tmp_path, "HOLDS", 0)
    run = run_service_row(env, "O5", "LOOPS=1", "SET_READ=1", "OBS=1", "OBS_HZ=5", "SECONDS=5")
    assert run.returncode == 0, run.stdout + run.stderr
    build = tmp_path / "build"
    # make builds there, and the checkers look there for the slots and the log
    made = next(line for line in calls.read_text().splitlines() if line.startswith("make flash-service"))
    assert f" BUILD={build} " in made
    seen = dict(line.split() for line in (tmp_path / "builds").read_text().splitlines())
    assert seen["tools/check_service.py"] == seen["tools/check_obs.py"] == str(build)
    # a directory named from firmware/, as make reads it
    named = os.path.relpath(build, FIRMWARE)
    run = run_service_row(env | {"BUILD": named}, "O5", "LOOPS=1", "SET_READ=1", "OBS=1", "OBS_HZ=5")
    assert run.returncode == 0, run.stdout + run.stderr
    seen = dict(line.split() for line in (tmp_path / "builds").read_text().splitlines())
    assert seen["tools/check_obs.py"] == str(build)
    assert f" BUILD={named} " in calls.read_text() and f"--log {named}/session_5.olog" in calls.read_text()


@pytest.mark.parametrize("case", ["another log", "no log", "another rate's header", "no header"])
def test_service_row_gives_no_verdict_on_a_log_the_session_header_does_not_name(tmp_path, case):
    calls, env = stubs(tmp_path, "HOLDS", 0)
    build = tmp_path / "build"
    if case == "another log":  # left by an earlier build, or made by hand since
        (build / "session_5.olog").write_bytes(b"another log")
    elif case == "no log":
        (build / "session_5.olog").unlink()
    elif case == "another rate's header":  # the log of the rate asked for is an older one
        (build / "session_5.olog").write_bytes(b"of an earlier build")
        session_pair(build, 10)
    else:
        (build / "session.h").unlink()
    run = run_service_row(env, "O5", "LOOPS=1", "SET_READ=1", "OBS=1", "OBS_HZ=5", "SECONDS=5")
    assert run.returncode == 2 and "NO VERDICT (" in run.stdout and "is not the log that" in run.stdout
    # nothing is recorded or judged
    assert "readcon" not in calls.read_text() and "check_" not in calls.read_text()


@pytest.mark.parametrize("args", [("A1", "FOO=1"), ("A1", "CLOCK=hse"), ("A1", "MOVER=irq"), ("A1", "SECONDS=x"),
                                  ("A1", "LOOPS=2"), ("A1", "EXCERPT_DUMPS=100"), ("A1", "OBS=2"),
                                  ("A1", "OBS=1"), ("A1", "OBS=1", "LOOPS=1"), ("A1", "OBS=1", "SET_READ=1"),
                                  ("A1", "OBS=1", "LOOPS=1", "SET_READ=1", "OBS_HZ=3"), ("A1", "BAUD=fast"),
                                  ()])  # fmt: skip
def test_service_row_refuses_what_it_does_not_know(tmp_path, args):
    calls, env = stubs(tmp_path, "HOLDS", 0)
    run = run_service_row(env, *args)
    assert run.returncode == 2 and run.stdout.strip()
    assert not calls.exists()


def test_service_row_builds_and_reads_at_the_console_s_rate(tmp_path):
    calls, env = stubs(tmp_path, "HOLDS", 0)

    def row(env, *args):
        """The row's line, the variables make was given and the rate the record was read at."""
        calls.unlink(missing_ok=True)
        (tmp_path / "bauds").unlink(missing_ok=True)
        run = run_service_row(env, "B", *args)
        assert run.returncode == 0, run.stdout + run.stderr
        made = next(line for line in calls.read_text().splitlines() if line.startswith("make flash-service"))
        read = [line.split()[1] for line in (tmp_path / "bauds").read_text().splitlines()
                if line.startswith("tools/readcon.py ")]  # fmt: skip
        return run.stdout, made, read

    # a rate in the row goes to make and to the reader of the console
    out, made, read = row(env, "BAUD=230400", "SECONDS=5")
    assert out.endswith(" LOOPS=0 BAUD=230400: HOLDS\n") and made.endswith(" LOOPS=0 BAUD=230400")
    assert read == ["230400"]
    # left out, it is the environment's
    out, made, read = row(env | {"BAUD": "460800"})
    assert out.endswith(" LOOPS=0 BAUD=460800: HOLDS\n") and made.endswith(" LOOPS=0 BAUD=460800")
    assert read == ["460800"]
    # and without one make's default, which the row's line does not name
    out, made, read = row(env)
    assert "BAUD" not in out + made and read == ["115200"]


def test_the_tools_open_the_console_at_the_rate_of_their_environment(monkeypatch):
    monkeypatch.setenv("BAUD", "230400")
    assert paths.console_baud() == 230400
    # without one, the rate the programs are built with when make is given none
    monkeypatch.delenv("BAUD")
    defaults = dict(re.findall(r"^([A-Z_]+) \?= (\S+)$", (FIRMWARE / "Makefile").read_text(), re.MULTILINE))
    assert paths.console_baud() == int(defaults["BAUD"]) == 115200


def run_matrix(tmp_path, rows: str, label: str = "label"):
    """The matrix, a copy in a tree of its own whose build directory it writes, on the rows
    with a row script that fails the rows named B: the run and the script's place."""
    tools = tmp_path / "firmware" / "tools"
    tools.mkdir(parents=True)
    shutil.copy(FIRMWARE / "tools" / "matrix.sh", tools)
    bench = tmp_path / "row.sh"
    bench.write_text('#!/bin/sh\necho "row $* in $LOGDIR"\ncase $1 in B*) exit 1 ;; esac\nexit 0\n')
    bench.chmod(bench.stat().st_mode | stat.S_IEXEC)
    run = subprocess.run(["bash", str(tools / "matrix.sh"), label], input=rows, capture_output=True, text=True,
                         env=dict(os.environ, BENCH=str(bench)), timeout=60, check=False, cwd=tmp_path)  # fmt: skip
    assert (tools.parent / "build" / label).is_dir()  # made beside the script, wherever it is called from
    return run


def test_the_matrix_takes_service_rows(tmp_path):
    # a file of rows, each a name and its variables; a line that begins with # is a remark
    rows = "# the kernel's rows\nA1 KERNEL=0 QUAD=1\n\nB1 KERNEL=1 QUAD=1 CLOCK=pll PRESCALER=7 SET_READ=1 BULK=1 SECONDS=600\nA2 KERNEL=0\n"
    run = run_matrix(tmp_path, rows, "label-of-a-test")
    out = run.stdout
    assert run.returncode == 1 and "label-of-a-test: 2 of 3 rows passed" in out
    assert "row A1 KERNEL=0 QUAD=1 in build/label-of-a-test" in out
    assert "row B1 KERNEL=1 QUAD=1 CLOCK=pll PRESCALER=7 SET_READ=1 BULK=1 SECONDS=600 in" in out
    assert "the kernel's rows" not in out


@pytest.mark.parametrize(("rows", "passed", "status"), [
    ("A1 KERNEL=0\nB1 KERNEL=1", "1 of 2", 1),  # the last row has no newline behind it, and runs
    ("A1 KERNEL=0\nA2 KERNEL=1", "2 of 2", 0),
    ("B1", "0 of 1", 1),
    ("A1\n# a remark", "1 of 1", 0),
    ("", "0 of 0", 1),
])  # fmt: skip
def test_the_matrix_runs_a_last_row_without_a_newline(tmp_path, rows, passed, status):
    run = run_matrix(tmp_path, rows)
    assert run.returncode == status and f"label: {passed} rows passed" in run.stdout
    assert run.stdout.count("row ") == int(passed.split()[-1])


def test_the_checker_takes_the_loops_lines_only_from_a_loops_build():
    plain, loops = service_console(), service_console(loops=1)
    assert judge_service(loops, **LOOPS).line() == "HOLDS"
    # the row says what was built
    assert judge_service(loops).no_verdict and judge_service(plain, **LOOPS).no_verdict
    assert judge_service(loops, loops=1).no_verdict
    difference = w_line(1, 14, 13, (0x11, 0x22), (0x11, 0x23))
    for lines, row in (
        ([*plain[:-1], x_line(3), plain[-1]], {}),  # a line of the loops in a build without them
        ([*plain[:-1], difference, plain[-1]], {}),
        (replaced(loops, x_line(2), None), LOOPS),  # a second without its line
        (replaced(loops, x_line(2), x_line(2) + "\n" + x_line(2)), LOOPS),
        ([*loops[:-1], x_line(4), loops[-1]], LOOPS),  # a second the run does not have
        (replaced(loops, x_line(3), x_line(3, updates=4 * PER_SEC - 1)), LOOPS),  # not the dumps handed out
        (replaced(loops, x_line(3), x_line(3, checked=3 * 4 * PER_SEC - 1)), LOOPS),  # a dump not compared
        (replaced(loops, x_line(3), x_line(3, checked=4 * PER_SEC)), LOOPS),  # a count that went back
        (replaced(loops, x_line(2), x_line(2, restarts=1)), LOOPS),  # restarts that went back
        (replaced(loops, x_line(2), x_line(2, ticks=5, longest=6)), LOOPS),  # one update longer than all
        # a slot the program does not serve
        ([*replaced(loops, x_line(3), x_line(3, differences=1))[:-1], w_line(4, 14, 13, (1, 2), (1, 3)), loops[-1]],
         LOOPS),
        # more differences than updates compared
        ([*replaced(loops, x_line(3), x_line(3, differences=121))[:-1], difference, loops[-1]], LOOPS),
    ):
        v = judge_service(lines, **row)
        assert v.no_verdict and v.status == 2, (lines, v.reasons)


def test_the_loops_figures_do_not_decide_a_run():
    # the time in the loops, the restarts, the windows without power and what the loops
    # were told are figures: the dumps and the words decide
    loops = service_console(loops=1)
    for sec in (1, 2, 3):
        loops = replaced(loops, x_line(sec), x_line(sec, ticks=0, longest=0, restarts=6 * sec, no_power=2, events=0x60))
    assert judge_service(loops, **LOOPS).line() == "HOLDS"


def test_a_word_difference_is_never_a_holding_run():
    good = service_console(loops=1)
    difference = w_line(1, 14, 13, (0x11, 0x22), (0x11, 0x23))
    lines = replaced(good, x_line(2), difference + "\n" + x_line(2, differences=1))
    lines = replaced(lines, x_line(3), x_line(3, differences=3))
    v = judge_service(lines, **LOOPS)
    assert (v.holds, v.unmarked_mismatch, v.no_verdict, v.status) == (False, False, False, 1)
    assert v.reasons == [
        ("slot 1: at dump 14 the loop's words 0x00000011 0x00000022 are not the excerpt's "
         "0x00000011 0x00000023 (its dump 13)"),
        "second 2: 1 words of the loops are not the excerpts'",
    ]
    # a difference counted without its line, and a line without a difference counted
    assert judge_service(replaced(lines, difference + "\n" + x_line(2, differences=1), x_line(2, differences=1)),
                         **LOOPS).no_verdict  # fmt: skip
    assert judge_service(replaced(good, x_line(2), difference + "\n" + x_line(2)), **LOOPS).no_verdict
    # one line a slot
    twice = replaced(lines, difference + "\n" + x_line(2, differences=1),
                     "\n".join([difference, difference, x_line(2, differences=1)]))  # fmt: skip
    assert judge_service(twice, **LOOPS).no_verdict
    # with a dump lost the words after it are not compared: the run does not hold for the dump
    lines = marked(good, 0, 23)
    lines = replaced(lines, s_line(3, 0, crc=0xDEADBEEF, marks=1), s_line(3, 0, crc=0xDEADBEEF, gaps=2, marks=1))
    lost = x_line(3, updates=4 * PER_SEC - 2, checked=3 * 4 * PER_SEC - 9, events=0x20)
    lines = replaced(lines, x_line(3), lost)
    v = judge_service(lines, **LOOPS)
    assert v.status == 1 and v.reasons == ["slot 0: marked at dump 23", "slot 0: 2 dumps lost"]
    # no fewer are compared than the lost dumps allow: slot 0's eight updates of the second
    # may have gone without (the excerpt is eight dumps), and no other
    fewest = 3 * 4 * PER_SEC - 2 - 8
    at_bound = replaced(lines, lost, x_line(3, updates=4 * PER_SEC - 2, checked=fewest, events=0x20))
    assert judge_service(at_bound, **LOOPS).reasons == v.reasons
    under = replaced(lines, lost, x_line(3, updates=4 * PER_SEC - 2, checked=fewest - 1, events=0x20))
    v = judge_service(under, **LOOPS)
    assert v.no_verdict and v.reasons == [f"the loops: {fewest - 1} updates compared, and no fewer than {fewest} can have been"]
    # the counts are held to one run then too: none goes back, and no more updates are
    # compared than dumps were handed out
    for bad in (x_line(3, updates=4 * PER_SEC - 2, checked=2 * 4 * PER_SEC - 1),
                x_line(3, updates=4 * PER_SEC - 2, checked=3 * 4 * PER_SEC - 1),
                x_line(3, updates=4 * PER_SEC - 1, checked=3 * 4 * PER_SEC - 9)):  # fmt: skip
        assert judge_service(replaced(lines, lost, bad), **LOOPS).no_verdict, bad


def test_the_fewest_updates_a_slot_s_loop_can_have_compared():
    fewest = check_service.fewest_compared
    # (count, dumps lost) at each second's end; excerpts of eight updates
    assert fewest([(10, 0), (20, 0), (30, 0)], 8) == 30
    # a dump lost in the second second: its updates 11 to 19 and the excerpt's rest, to 24
    assert fewest([(10, 0), (20, 1), (30, 1)], 8) == 29 - 14
    assert fewest([(10, 0), (20, 5), (30, 5)], 8) == 25 - 6  # updates 11 to 15, the rest to 16
    # the run ends inside that excerpt
    assert fewest([(10, 0), (20, 1), (22, 1)], 8) == 21 - 11
    # two seconds with a loss in one excerpt count its updates once
    assert fewest([(3, 0), (5, 1), (7, 2), (40, 2)], 16) == 38 - 13
    # dumps gone before the slot's first one
    assert fewest([(10, 2), (20, 2)], 8) == 18 - 8
    assert fewest([(10, 2), (20, 2)], 100) == 0
    # a second without a dump of the slot
    assert fewest([(10, 0), (10, 0), (30, 0)], 8) == 30


def test_a_console_from_before_the_excerpt_s_length_was_named_reads_as_before():
    old = service_console(loops=1, excerpt=None)
    assert "excerpt" not in old[1] and "excerpt" in service_console(loops=1)[1]
    assert judge_service(old, **LOOPS).line() == "HOLDS"
    assert judge_service(service_console(excerpt=None)).line() == "HOLDS"
    # with a dump lost the bound cannot be computed, and the verdict says so
    lines = marked(old, 0, 23)
    lines = replaced(lines, s_line(3, 0, crc=0xDEADBEEF, marks=1), s_line(3, 0, crc=0xDEADBEEF, gaps=2, marks=1))
    for checked in (3 * 4 * PER_SEC - 9, 2 * 4 * PER_SEC):
        v = judge_service(replaced(lines, x_line(3), x_line(3, updates=4 * PER_SEC - 2, checked=checked, events=0x20)),
                          **LOOPS)  # fmt: skip
        assert v.status == 1 and v.reasons == [
            "slot 0: marked at dump 23", "slot 0: 2 dumps lost",
            "the console names no excerpt length: the updates compared are not bounded from below",
        ]  # fmt: skip


def test_the_excerpt_s_length_is_a_loops_build_s():
    assert judge_service(service_console(loops=1, excerpt=0), **LOOPS).no_verdict
    assert judge_service(service_console(excerpt=8)).no_verdict
    v = judge_service(service_console(excerpt=8))
    assert v.reasons == ["the SERVICE line names an excerpt of 8 dumps in a run without the loops"]


def test_the_service_checker_takes_the_loops_from_its_command_line(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(gen_service, "BUILD", tmp_path)
    gen_service.main([str(SPERIOD), "--short", "2", "--long", "2", "--short-len", "64", "--long-len", "128"])
    log = tmp_path / "row.log"
    log.write_bytes(capture_of(service_console(loops=1)))
    args = [str(log), "--slots", str(tmp_path / "service_slots.json"), "--cache", str(tmp_path / "cache"),
            "--options", *map(str, SROW), "--seconds", "3", "--build-id", f"{BUILD_ID:X}", "--channels", "10"]  # fmt: skip
    for more, status, last in (
        (["--loops", "1", "--standin", "0"], 0, "HOLDS"),
        (["--loops", "1"], 0, "HOLDS"),
        (["--loops", "0"], 2, "NO VERDICT"),
        (["--loops", "1", "--standin", "1"], 2, "NO VERDICT"),
    ):
        assert check_service.main([*args, *more]) == status
        assert capsys.readouterr().out.splitlines()[-1].startswith(last)


def test_a_torn_loops_line_is_no_verdict():
    good = service_console(loops=1)
    difference = w_line(1, 14, 13, (0x11, 0x22), (0x11, 0x23))
    with_w = replaced(replaced(good, x_line(2), difference + "\n" + x_line(2, differences=1)),
                      x_line(3), x_line(3, differences=1))  # fmt: skip
    assert judge_service(with_w, **LOOPS).status == 1
    torn = [
        replaced(good, x_line(2), x_line(2)[:-11]),
        replaced(good, x_line(2), x_line(2)[:-3]),
        replaced(good, x_line(2), x_line(2) + "0"),
        replaced(good, x_line(2), x_line(2) + " " + word(0)),
        replaced(good, x_line(2), x_line(2) + q_line(3)),
        [line.replace(difference, difference[:-11]) for line in with_w],
        [line.replace(difference, difference[:-2]) for line in with_w],
        [line.replace(difference, "W" + difference[1:].replace("0x", "0y", 1)) for line in with_w],
    ]
    for lines in torn:
        v = judge_service(lines, **LOOPS)
        assert v.no_verdict, lines


def _record(name: str):
    from conftest import record_stream

    from fpgamodel import stream

    return stream.read(record_stream(name))


def test_the_excerpt_generator_writes_the_stream_s_sums_and_words():
    header, records = _record(gen_excerpt.STREAMS[1])
    text = gen_excerpt.dumps(1, records, 50)
    first, *rows, last = text.splitlines()
    assert first == "static const struct excerpt_dump excerpt_1[EXCERPT_DUMPS] = {" and last == "};"
    assert len(rows) == 50
    for i in (0, 7, 49):
        r = records[i]
        sums = ", ".join(str(int(v)) for v in r["sums"])
        assert rows[i] == f"    {{{{{sums}}}, 0x{int(r['carr_step']):08X}u, 0x{int(r['code_lo']):08X}u}},"
    start = gen_excerpt.start(1, header, records, 50)
    assert start.startswith(f"    {{.start = {{.signal = LOOP_L5, .prn = {header.prn}u, ")
    assert start.endswith(".skip_first = true}, .code_step_hi = 0x00000001u, .dumps = excerpt_1},")
    for name in ("fs", "f_if", "doppler0", "cn0_0"):
        assert float.hex(getattr(header, name)) in start  # every bit of the start's doubles
    whole = gen_excerpt.start(1, dataclasses.replace(header, skip_first=False), records, 50)
    assert ".skip_first = false}, " in whole and whole.replace("false", "true") == start


def test_the_excerpt_generator_refuses_a_sum_past_16_bits():
    _, records = _record(gen_excerpt.STREAMS[0])
    for value in (32767, -32768):
        fits = records.copy()
        fits["sums"][49, 3] = value
        assert f", {value}, " in gen_excerpt.dumps(0, fits, 50)
    for value in (32768, -32769):
        bad = records.copy()
        bad["sums"][49, 3] = value
        with pytest.raises(ValueError, match="16 bits"):
            gen_excerpt.dumps(0, bad, 50)
        assert gen_excerpt.dumps(0, bad, 49)  # past the excerpt's end it does not matter


@pytest.mark.parametrize(("field", "value"), [("lost", 1), ("late", 1), ("ended", 1), ("code_hi", 2)])
def test_the_excerpt_generator_refuses_what_the_program_does_not_feed(field, value):
    # the program gives a loop one dump after the other, none lost and none late, and keeps
    # one high part of the code word for the excerpt
    header, records = _record(gen_excerpt.STREAMS[2])
    bad = records.copy()
    bad[field][20] = value
    with pytest.raises(ValueError):
        gen_excerpt.dumps(2, bad, 21) if field != "code_hi" else gen_excerpt.start(2, header, bad, 21)
    assert gen_excerpt.dumps(2, bad, 20) and gen_excerpt.start(2, header, bad, 20)
    with pytest.raises(ValueError, match="records"):
        gen_excerpt.dumps(2, records, len(records) + 1)


def test_the_excerpt_generator_refuses_an_excerpt_of_no_dump(tmp_path, monkeypatch, capsys):
    from conftest import needs_record

    needs_record()
    monkeypatch.setattr(gen_excerpt, "BUILD", tmp_path)
    with pytest.raises(SystemExit):
        gen_excerpt.main(["0"])
    assert "at least one dump" in capsys.readouterr().err and not (tmp_path / "excerpt.h").exists()
    gen_excerpt.main(["1"])
    assert "#define EXCERPT_DUMPS 1u\n" in (tmp_path / "excerpt.h").read_text()


def test_the_excerpt_generator_refuses_another_stream_under_a_stream_s_name(tmp_path, monkeypatch, capsys):
    from conftest import RECORD, record_stream

    # a whole stream, which a reader takes, where the list of digests names another
    record = tmp_path / RECORD
    record.mkdir(parents=True)
    first, second, third = gen_excerpt.STREAMS
    for name, source in ((first, first), (second, third), (third, third)):
        shutil.copyfile(record_stream(source), record / f"{name}.stream")
    monkeypatch.setenv("PYRX_CAPTURES", str(tmp_path))
    monkeypatch.setattr(gen_excerpt, "BUILD", tmp_path)
    with pytest.raises(SystemExit):
        gen_excerpt.main(["1"])
    assert f"{second}.stream: not the stream of record" in capsys.readouterr().err
    assert not (tmp_path / "excerpt.h").exists()


def test_the_excerpts_are_the_strongest_parked_streams():
    from conftest import RECORD_STREAMS

    for k, signal in enumerate(("L1CA", "L5", "E5A")):
        parked = [name for name in RECORD_STREAMS if name.startswith(f"parked-{signal}-")]
        assert len(parked) >= 5
        mean = {name: float(_record(name)[1]["cn0"].mean()) for name in parked}
        assert gen_excerpt.STREAMS[k] == max(mean, key=mean.get), mean


def test_the_excerpts_fit_half_a_megabyte(tmp_path, monkeypatch):
    monkeypatch.setattr(gen_excerpt, "BUILD", tmp_path)
    gen_excerpt.main(["6900"])
    program = tmp_path / "sizes.c"
    program.write_text(
        '#include <stdio.h>\n#include "loop.h"\n#include "excerpt.h"\n'
        "int main(void)\n{\n"
        '    printf("%zu %zu %u\\n", sizeof excerpt_0 + sizeof excerpt_1 + sizeof excerpt_2 + sizeof excerpts,\n'
        "           sizeof(struct excerpt_dump), (unsigned)EXCERPT_DUMPS);\n"
        "    for (int k = 0; k < 3; k++) {\n"
        '        printf("%d %u %d %a %a %a %a %u %d\\n", (int)excerpts[k].start.signal, (unsigned)excerpts[k].start.prn,\n'
        "               (int)excerpts[k].start.skip_first, excerpts[k].start.fs, excerpts[k].start.f_if,\n"
        "               excerpts[k].start.doppler, excerpts[k].start.cn0, (unsigned)excerpts[k].code_step_hi,\n"
        "               (int)excerpts[k].dumps[6899].sums[2]);\n"
        "    }\n    return 0;\n}\n"
    )
    exe = tmp_path / "sizes"
    host_cc(f"-I{FIRMWARE / 'core'}", f"-I{tmp_path}", "-o", exe, program)
    sizes, *starts = subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout.splitlines()
    total, a_dump, n = map(int, sizes.split())
    # 24 bytes a dump, three excerpts of 6.9 s of a signal's 1 ms dumps
    assert (a_dump, n) == (24, 6900) and 3 * 6900 * 24 <= total <= 500_000
    for k, line in enumerate(starts):
        header, records = _record(gen_excerpt.STREAMS[k])
        signal, prn, skip, fs, f_if, doppler, cn0, hi, prompt = line.split()
        assert (int(signal), int(prn), int(skip)) == (k, header.prn, int(header.skip_first))
        assert [float.fromhex(v) for v in (fs, f_if, doppler, cn0)] == [header.fs, header.f_if, header.doppler0,
                                                                        header.cn0_0]  # fmt: skip
        assert (int(hi), int(prompt)) == (int(records["code_hi"][0]), int(records["sums"][6899, 2]))


# ---- the session excerpt of the service program with the observation chain ----


def _session(name: str = "parked-100ms"):
    from conftest import REPO, needs_record

    needs_record()
    sys.path.insert(0, str(REPO / "fpga" / "model" / "tests"))
    import record_sessions

    from fpgamodel import session

    return session.read(record_sessions.session_file(name))


def _words(parts: dict) -> list[int]:
    """The carrier words after each dump, as the program puts them together."""
    word, escapes, out = parts["word0"], iter(parts["escapes"]), []
    for change in parts["changes"]:
        word = next(escapes) if change == gen_session.ESCAPE else (word + change) & 0xFFFFFFFF
        out.append(word)
    return out


@pytest.mark.parametrize("name", ["parked-L1CA-26", "parked-L5-26", "parked-E5A-02"])
def test_the_session_generator_s_parts_decode_back_to_the_stream(name):
    from pyrx.tracking import PLI_LOCKED

    from fpgamodel import loop
    from fpgamodel.obs import NEAR_WRAP

    g = gen_session
    header, records = _record(name)
    n, skip = 9000, int(header.skip_first)
    parts = g.slot_parts(header, records, n)
    r = records[skip : skip + n]
    assert parts["pilot"] == (header.signal != "L1CA")
    assert _words(parts) == r["carr_step"].tolist() and not parts["escapes"]
    assert parts["words"] == [(d, c) for d, c in enumerate(parts["changes"]) if c]
    assert parts["prompts"] == r["sums"][:, 2].tolist()
    marks, fading, synced = dict(parts["marks"]), 0, []
    assert len(marks) == len(parts["marks"]) and all(marks.values())
    for d, x in enumerate(r):
        bits, events = marks.get(d, 0), int(x["events"])
        assert bool(bits & g.WINDOW) == bool(events & loop.EV_WINDOW)
        if bits & g.WINDOW:
            assert bool(bits & g.LOCKED) == bool(x["lock_valid"] and x["phase_lock"] >= PLI_LOCKED)
        if not parts["pilot"]:
            fading ^= bool(bits & g.FADE)
            assert fading == x["fading"] and not bits & ~(g.WINDOW | g.LOCKED | g.FADE)
            continue
        assert bool(bits & g.SUM) == bool(events & loop.EV_SUM) and not bits & g.FADE
        if bits & g.SUM:
            assert bool(bits & g.COAST) == bool(events & loop.EV_COAST)
            assert bool(bits & g.WRAP) == bool(x["phase_valid"] and abs(x["phase_error"]) >= NEAR_WRAP)
        assert bool(bits & g.SYNC) == bool(events & loop.EV_SYNC)
        assert bool(bits & g.DROPPED) == bool(events & loop.EV_SYNC_DROPPED)
        if bits & g.SYNC:
            synced.append((int(x["sync_origin"]), bool(bits & g.NEGATIVE) == (x["sync_polarity"] < 0)))
    # the tracks of record: windows and lock on every one, a pilot's one sync and its sums
    seen = 0
    for bits in marks.values():
        seen |= bits
    assert seen & g.WINDOW and seen & g.LOCKED
    if parts["pilot"]:
        assert synced == [(parts["origin"], True)] and seen & g.SUM


def test_a_word_change_past_16_bits_is_an_escaped_word():
    g = gen_session
    header, records = _record("parked-L5-26")

    def changed(r, at: int, change: int):
        """The records with the word's change at record `at` made `change`, the words after
        it moved with it."""
        r = r.copy()
        shift = change - (int(r["carr_step"][at]) - int(r["carr_step"][at - 1]))
        r["carr_step"][at:] = (r["carr_step"][at:].astype(np.int64) + shift) % 2**32
        return r

    # two changes too large, and one of the escape's own value
    far = changed(changed(changed(records, 40, 32768), 60, -100_000), 80, g.ESCAPE)
    parts = g.slot_parts(header, far, 100)
    skip = int(header.skip_first)
    at = [d for d, c in enumerate(parts["changes"]) if c == g.ESCAPE]
    assert at == [40 - skip, 60 - skip, 80 - skip]
    assert parts["escapes"] == [int(far["carr_step"][i]) for i in (40, 60, 80)]
    assert _words(parts) == far["carr_step"][skip : skip + 100].tolist()
    # the largest changes that are not escaped
    near = changed(changed(records, 40, 32767), 60, g.ESCAPE + 1)
    parts = g.slot_parts(header, near, 100)
    assert not parts["escapes"] and _words(parts) == near["carr_step"][skip : skip + 100].tolist()
    assert (parts["changes"][40 - skip], parts["changes"][60 - skip]) == (32767, -32767)


@pytest.mark.parametrize(
    "change, reason",
    [
        (lambda r: r["lost"].__setitem__(30, 1), "a lost dump"),
        (lambda r: r["late"].__setitem__(30, 1), "a lost dump"),
        (lambda r: r["ended"].__setitem__(30, 1), "a lost dump"),
        (lambda r: r["sums"].__setitem__((30, 2), 32768), "a prompt"),
        (lambda r: r["sums"].__setitem__((30, 2), -32769), "a prompt"),
        (lambda r: r["epoch"].__setitem__(slice(30, None), r["epoch"][30:] + 1), "one by one"),
    ],
)
def test_the_session_generator_refuses_what_an_excerpt_cannot_hold(change, reason):
    header, records = _record("parked-L1CA-26")
    bad = records.copy()
    change(bad)
    with pytest.raises(ValueError, match=reason):
        gen_session.slot_parts(header, bad, 50)
    assert gen_session.slot_parts(header, bad, 29 - int(header.skip_first))  # before it: no matter
    with pytest.raises(ValueError, match="dumps of a stream"):
        gen_session.slot_parts(header, records, len(records) + 1)


def test_a_pilot_found_at_two_origins_is_refused():
    from fpgamodel import loop

    header, records = _record("parked-L5-26")
    bad = records.copy()
    first = int(np.flatnonzero(bad["events"] & loop.EV_SYNC)[0])
    bad["events"][first + 40] |= loop.EV_SYNC
    bad["sync_origin"][first + 40] = bad["sync_origin"][first] + 20
    with pytest.raises(ValueError, match="two origins"):
        gen_session.slot_parts(header, bad, first + 100)
    # a pilot's large prompt is not kept, so it is not refused
    bad = records.copy()
    bad["sums"][30, 2] = 40000
    assert gen_session.slot_parts(header, bad, 50)


def test_the_excerpt_s_session_is_ten_tracks_of_the_session_on_a_coarser_grid():
    header, sets = _session()
    cut, kept = gen_session.excerpt(header, sets, 5)
    # the ten by name, written out here and not taken from the generator: five L1 tracks,
    # the L5 pilot of four of them, one E5a pilot
    chosen = ["parked-L1CA-04", "parked-L1CA-18", "parked-L1CA-26", "parked-L1CA-27", "parked-L1CA-31",
              "parked-L5-04", "parked-L5-18", "parked-L5-26", "parked-L5-27", "parked-E5A-02"]  # fmt: skip
    assert [name for name, _ in cut.tracks] == chosen == list(gen_session.TRACKS) and cut.grid_ms == 200
    assert (cut.fs_num, cut.fs_den, cut.warm) == (header.fs_num, header.fs_den, header.warm)
    names = [name for name, _ in header.tracks]
    assert len(kept) == len(sets) == 303
    for a, b in zip(kept, sets, strict=True):
        assert (a.seq, a.sample) == (b.seq, b.sample) and sorted(a.slots) == list(range(10))
        assert all(a.slots[slot] == b.slots[names.index(name)] for slot, name in enumerate(chosen))
    # every L5 pilot beside its satellite's L1 track, as the session's rules pair them
    from fpgamodel import session

    by_slot, partners = session.slots(cut)
    assert [signal for signal, _ in by_slot.values()] == ["L1CA"] * 5 + ["L5"] * 4 + ["E5A"]
    assert partners == {5: 0, 6: 1, 7: 2, 8: 3}
    # cut in time: the sets whose dumps under way are before the dump named
    _, short = gen_session.excerpt(header, sets, 10, 250)
    assert [s.seq for s in short] == [0, 1] and max(m.epoch for m in short[-1].slots.values()) == 200
    _, two = gen_session.excerpt(header, sets, 10, None, gen_session.TRACKS[:2])
    assert all(sorted(s.slots) == [0, 1] for s in two)
    for hz, tracks in ((3, gen_session.TRACKS), (10, ("parked-L1CA-99",))):
        with pytest.raises(ValueError):
            gen_session.excerpt(header, sets, hz, None, tracks)
    with pytest.raises(ValueError):
        gen_session.excerpt(*_session("parked-1s"), 1)


def _c_rows(text: str, name: str) -> list[list[str]]:
    """The rows of an array of the generated header, each a list of its numbers' text."""
    body = re.search(rf"\b{name}\[\w+\] = \{{\n(.*?)\n\}};", text, re.DOTALL).group(1)
    return [re.findall(r"[-+]?0x[0-9A-Fa-f.]+p[-+]\d+|0x[0-9A-Fa-f]+|-?\d+", row) for row in re.findall(r"\{([^{}]*)\}", body)]


def test_the_session_header_holds_the_excerpt_s_dumps_and_sets():
    g = gen_session
    header, sets = g.excerpt(*_session(), 10, 250, ("parked-L1CA-26", "parked-L5-26"))
    streams = {name: _record(name) for name, _ in header.tracks}
    text, sizes = g.header_text(header, sets, streams)
    for line in ("#define SESSION_SLOTS 2\n", "#define SESSION_SETS 2u\n", "#define SESSION_INTERVAL_MS 100u\n",
                 "#define SESSION_FS_NUM 24000000u\n", "#define SESSION_FS_DEN 1u\n"):  # fmt: skip
        assert line in text, line
    assert "#define SESSION_L1 1 " in text
    # each slot's dumps: through the dump under way at the last set
    parts = []
    for slot, (name, _) in enumerate(header.tracks):
        h, records = streams[name]
        n = sets[-1].slots[slot].epoch - int(h.skip_first) + 1
        parts.append(g.slot_parts(h, records, n))
        assert f".dumps = {n}u, .sync_origin = {parts[-1]['origin']}u" in text
        assert f".prn = {h.prn}u, .partner = {(-1, 0)[slot]}, .carr_step0 = 0x{parts[-1]['word0']:08X}u" in text
        assert [[int(v) for v in row] for row in _c_rows(text, f"session_marks_{slot}")] == [list(m) for m in parts[-1]["marks"]]
    l1 = [[int(v) for v in row] for row in _c_rows(text, "session_l1_0")]
    assert l1 == [list(pair) for pair in zip(parts[0]["prompts"], parts[0]["changes"], strict=True)]
    assert [[int(v) for v in row] for row in _c_rows(text, "session_words_1")] == [list(w) for w in parts[1]["words"]]
    # the sets: the four latched words of each slot, and the Doppler and the C/N0 of the
    # result of the dump under way, every bit of them
    cells = _c_rows(text, "session_sets")
    assert len(cells) == 2 * 2
    for i, s in enumerate(sets):
        assert f"{{0x{s.sample:012X}ull, {s.seq}u, 0x00000003u, {{" in text
        for slot, (name, _) in enumerate(header.tracks):
            h, records = streams[name]
            m, row = s.slots[slot], cells[2 * i + slot]
            x = records[int(np.flatnonzero(records["epoch"] == m.epoch - int(h.skip_first) + 1)[0])]
            assert [int(v, 0) for v in row[:4]] == [m.code_frac, m.chip_q, m.carr_phase, m.epoch]
            assert [float.fromhex(v) for v in row[4:]] == [float(x["doppler"]), float(x["cn0"])]
            assert x["doppler"] != 0 and x["cn0"] > 30
    assert sizes == {"l1": 4 * len(l1), "words": 4 * len(parts[1]["words"]),
                     "marks": 4 * sum(len(q["marks"]) for q in parts), "sets": 2 * (16 + 32 * 2)}  # fmt: skip
    # the pilots first, a set past the stream's end, no set at all
    with pytest.raises(ValueError, match="first"):
        g.header_text(*g.excerpt(*_session(), 10, 250, ("parked-L5-26", "parked-L1CA-26")), streams)
    short = {name: (h, r[:150]) for name, (h, r) in streams.items()}
    with pytest.raises(ValueError):
        g.header_text(header, sets, short)
    with pytest.raises(ValueError, match="a latch set"):
        g.header_text(header, [], streams)


def test_the_session_generator_writes_the_header_and_the_model_s_log(tmp_path, monkeypatch, capsys):
    from conftest import REPO

    from fpgamodel import obslog, regmap

    _session()
    sys.path.insert(0, str(REPO / "fpga" / "model" / "tests"))
    import record_sessions

    monkeypatch.setattr(gen_session, "BUILD", tmp_path)
    path = record_sessions.session_file("parked-100ms")
    gen_session.main([str(path), "--hz", "5", "--dumps", "13000"])
    out = capsys.readouterr().out
    assert "130 latch sets of 10 slots" in out and "session_5.olog" in out
    assert "#define SESSION_INTERVAL_MS 200u\n" in (tmp_path / "session.h").read_text()
    # the header names the log made with it, and the arguments are kept as make's stamp words them
    digest = hashlib.sha256((tmp_path / "session_5.olog").read_bytes()).hexdigest()
    assert (tmp_path / "session.h").read_text().startswith(f"/* Held to session_5.olog, sha256 {digest}. */\n")
    assert (tmp_path / "session").read_text() == "5 --dumps 13000\n"
    assert not list(tmp_path.glob("*.tmp"))
    records = obslog.read(tmp_path / "session_5.olog")
    head = obslog.header(records)
    assert (head.identity, head.interval_ms, head.slots) == (regmap.VERSION_ALL, 200, 10)
    kinds = [kind for kind, _ in records]
    # the first subframe's blocks and the clock they set, then an epoch at every other set
    assert kinds.count(obslog.REC_BLOCK) == 5 and kinds.count(obslog.REC_EPOCH) == kinds.count(obslog.REC_FIX) > 0
    # another file under the session's name, and a rate the excerpt does not have
    other = tmp_path / path.name
    other.write_bytes(record_sessions.session_file("parked-1s").read_bytes())
    for argv in ([str(other)], [str(path), "--hz", "4"]):
        with pytest.raises(SystemExit):
            gen_session.main(argv)
    assert "not the file of record" in capsys.readouterr().err


def test_files_that_belong_together_are_written_all_or_not_at_all(tmp_path):
    first, last = tmp_path / "expected.json", tmp_path / "data.h"
    paths.write_all({first: "one", last: b"two"})
    assert first.read_text() == "one" and last.read_bytes() == b"two"
    # make's target is given last and is no older than the file beside it
    assert last.stat().st_mtime_ns >= first.stat().st_mtime_ns
    # a file that cannot be written leaves both as they were, and nothing beside them
    with pytest.raises(TypeError):
        paths.write_all({first: "another", last: None})
    assert first.read_text() == "one" and last.read_bytes() == b"two"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["data.h", "expected.json"]


# ---- the records of the service program with the observation chain ----


def _made_log() -> list[bytes]:
    """The frames of a log made up here: a header, a block and its event, three epochs of
    two observations each with a fix."""
    from fpgamodel import obslog

    head = np.zeros((), obslog.HEADER)
    head["format"], head["identity"], head["fs_num"], head["fs_den"] = obslog.FORMAT, 0x001F0500, 24_000_000, 1
    head["interval_ms"], head["slots"] = 100, 2
    block = np.zeros((), obslog.BLOCK)
    block["slot"], block["prn"], block["first_dump"], block["words"] = 1, 26, 6000, np.arange(10) + 0x1234500
    event = np.array((8, 1), obslog.EVENT)
    frames = [obslog.frame(obslog.REC_HEADER, head.tobytes()), obslog.frame(obslog.REC_BLOCK, block.tobytes()),
              obslog.frame(obslog.REC_EVENT, event.tobytes())]  # fmt: skip
    for i in range(3):
        epoch = np.zeros((), obslog.epoch_dtype(2))
        epoch["seq"], epoch["sample"], epoch["ms"], epoch["week"], epoch["count"] = 120 + i, 2_400_000 * i, 345600000 + 100 * i, 2189, 2
        epoch["obs"]["system"], epoch["obs"]["prn"], epoch["obs"]["signal"] = b"G", (26, 26), (0, 1)
        epoch["obs"]["flags"], epoch["obs"]["causes"] = (5, 4), (0, 0x12)
        epoch["obs"]["pseudorange"] = (2.2e7 + 0.125 * i, 2.2e7 + 3.5)
        epoch["obs"]["phase"] = (1.1e8 + 0.25 * i, float("nan"))
        epoch["obs"]["doppler"], epoch["obs"]["cn0"] = (-1234.5, -921.75), (45.25, 47.5)
        fix = np.zeros((), obslog.FIX)
        fix["ms"], fix["week"], fix["status"], fix["used"] = 345600000 + 100 * i, 2189, i == 0, (0x0200_0000, 0)
        fix["position"], fix["clock"] = (-2.7e6, -4.3e6, 3.85e6), (1234.5, float("nan"))
        fix["velocity"], fix["drift"] = (0.01, -0.02, 0.03), 12.5
        frames += [obslog.frame(obslog.REC_EPOCH, epoch.tobytes()), obslog.frame(obslog.REC_FIX, fix.tobytes())]
    return frames


def _o_line(sec: int, records: int, dropped: int = 0, lost: int = 0, late: int = 0, **more) -> bytes:
    """A second's line of the chain; `more` gives other counts by their names."""
    counts = {"second": sec, "dumps": 3000 * sec, "sets": 30 * sec, "epochs": 3, "fixes": 1, "records": records,
              "dropped": dropped, "restarts": 0, "lost": lost, "late": late} | more  # fmt: skip
    assert tuple(counts) == check_obs.O
    return (" ".join(["O", *map(word, counts.values())]) + "\r\n").encode()


def obs_console(frames: list[bytes], first: dict | None = None, **told) -> bytes:
    """A run's console: the program's lines with the records between them, the chain's
    line counting every record the console holds unless told otherwise (`first`: the
    first second's line)."""
    half = len(frames) // 2
    lines = [(line + "\r\n").encode() for line in service_console(2, loops=1)]
    head, second, end = [capture_of([]), *lines[:3]], lines[3:-1], lines[-1]
    return b"".join([*head, *frames[:half], *second[:4], _o_line(1, **({"records": half, "epochs": 0} | (first or {}))),
                     *frames[half:], *second[4:],
                     _o_line(2, **({"records": len(frames)} | told)), end])  # fmt: skip


def _changed(frame: bytes, dtype, change) -> bytes:
    from fpgamodel import obslog

    record = np.frombuffer(frame[4:-4], dtype).copy()
    change(record[0])
    return obslog.frame(frame[1], record.tobytes())


def test_a_console_whose_records_are_the_log_s_is_equal():
    log = _made_log()
    # the excerpt started over twice: the log two times and its header a third
    status, lines = check_obs.judge(obs_console([*log, *log, log[0]]), b"".join(log))
    assert (status, lines[-1]) == (0, "EQUAL (19 records, the log began 3 times)"), lines
    assert lines[0] == "19 records of the run are the log's, which has 9; the log began 3 times"
    assert lines[1] == "the program queued 19 records and dropped 0; the capture is without 0 of the log's between its own"
    assert lines[2].startswith("largest differences: doppler 0, cn0 0, position 0, clock 0, ")
    # the service checker reads the same console's lines, the chain's among them
    text = console.text_of(obs_console(log))
    assert sum(line.startswith(("O ", "OT ")) for line in text.splitlines()) == 2
    assert judge_service(text.splitlines(), seconds=2, **LOOPS).line() == "HOLDS"


def test_a_fix_and_the_loops_doubles_may_differ_by_a_little():
    from fpgamodel import obslog

    log = _made_log()
    epoch, fix = obslog.epoch_dtype(2), obslog.FIX

    def judged(i: int, dtype, change) -> tuple[int, str]:
        got = [*log[:i], _changed(log[i], dtype, change), *log[i + 1 :]]
        status, lines = check_obs.judge(obs_console(got), b"".join(log))
        return status, lines[-1], lines[2]

    # the limits written out here, each tried a hundredth inside and a hundredth outside:
    # 1 mm of position and 1 mm/s of velocity as distances, 3 mm of a clock, 1 mm/s of
    # drift, a millionth of a hertz and of a decibel
    def moved(name: str, by) -> tuple:
        def change(r):
            r[name] = r[name] + np.asarray(by)

        return 4, fix, change

    near = [
        moved("position", (0.99e-3, 0, 0)),
        moved("position", (0.57e-3, -0.57e-3, 0.57e-3)),  # 0.987 mm away
        moved("clock", (2.97e-3, 0)),
        moved("velocity", (0, 0, -0.99e-3)),
        moved("velocity", (0.57e-3, 0.57e-3, -0.57e-3)),
        moved("drift", 0.99e-3),
        (3, epoch, lambda r: r["obs"]["doppler"].__setitem__(1, r["obs"]["doppler"][1] + 0.99e-6)),
        (3, epoch, lambda r: r["obs"]["cn0"].__setitem__(0, r["obs"]["cn0"][0] - 0.99e-6)),
    ]
    for i, dtype, change in near:
        status, verdict, worst = judged(i, dtype, change)
        assert (status, verdict) == (0, "EQUAL (9 records, the log began 1 times)") and sum(part.endswith(" 0") for part in worst.split(", ")) == 5, worst
    far = [
        moved("position", (0, 1.01e-3, 0)),
        moved("position", (0.6e-3, 0.6e-3, -0.6e-3)),  # 1.04 mm away, no part of it 1 mm
        moved("clock", (-3.03e-3, 0)),
        (4, fix, lambda r: r["clock"].__setitem__(1, 0.0)),  # a clock where the log has none
        moved("velocity", (1.01e-3, 0, 0)),
        moved("velocity", (-0.6e-3, 0.6e-3, 0.6e-3)),
        moved("drift", -1.01e-3),
        (4, fix, lambda r: r.__setitem__("status", 0)),
        (4, fix, lambda r: r["used"].__setitem__(0, 0x0200_0001)),
        (4, fix, lambda r: r.__setitem__("ms", r["ms"] + 1)),
        (4, fix, lambda r: r.__setitem__("week", r["week"] + 1)),
        (4, fix, lambda r: r.__setitem__("week", 0xFFFF)),  # a fix of no week
        (3, epoch, lambda r: r["obs"]["doppler"].__setitem__(0, r["obs"]["doppler"][0] + 1.01e-6)),
        (3, epoch, lambda r: r["obs"]["cn0"].__setitem__(1, r["obs"]["cn0"][1] + 1.01e-6)),
        (3, epoch, lambda r: r["obs"]["pseudorange"].__setitem__(0, np.nextafter(r["obs"]["pseudorange"][0], 0))),
        (3, epoch, lambda r: r["obs"]["phase"].__setitem__(0, np.nextafter(r["obs"]["phase"][0], 0))),
        (3, epoch, lambda r: r["obs"]["phase"].__setitem__(1, 0.0)),  # a phase where the log has none
        (3, epoch, lambda r: r["obs"]["flags"].__setitem__(1, 5)),
        (3, epoch, lambda r: r["obs"]["causes"].__setitem__(0, 1)),
        (3, epoch, lambda r: r.__setitem__("week", 2190)),
        (3, epoch, lambda r: r.__setitem__("seq", 121)),
        (2, obslog.EVENT, lambda r: r.__setitem__("slot", 0)),
        (1, obslog.BLOCK, lambda r: r["words"].__setitem__(9, 0)),
        (0, obslog.HEADER, lambda r: r.__setitem__("identity", 0x001F0400)),
    ]
    for i, dtype, change in far:
        status, verdict, _ = judged(i, dtype, change)
        assert status == 1 and verdict.startswith(f"DIFFERS (record {i} of the run, "), verdict
        assert verdict.endswith(f"is not record {i} of the log, {check_obs.KINDS[log[i][1]]})")


def test_records_the_program_dropped_are_allowed_and_counted():
    log = _made_log()
    twice = [*log, *log]
    # an epoch with its fix, and the second pass's header, had no room on the console
    got = [f for i, f in enumerate(twice) if i not in (5, 6, 9)]
    status, lines = check_obs.judge(obs_console(got, dropped=3), b"".join(log))
    assert (status, lines[-1]) == (0, "EQUAL (15 records, the log began 2 times)"), lines
    assert lines[0] == "15 records of the run are the log's, which has 9; the log began 2 times"
    assert lines[1] == "the program queued 15 records and dropped 3; the capture is without 3 of the log's between its own"
    # from a program that says it dropped fewer, the records differ
    status, lines = check_obs.judge(obs_console(got, dropped=2), b"".join(log))
    assert status == 1 and lines[-1] == (
        "DIFFERS (the capture is without 3 of the log's records between those the program had "
        "counted, and it counted 2 dropped)"
    )
    # unless the last of them went missing after the program's last count: the gaps are
    # before the capture's records 5 and 7
    status, lines = check_obs.judge(obs_console(got, dropped=2, records=7), b"".join(log))
    assert (status, lines[-1]) == (0, "EQUAL (15 records, the log began 2 times)"), lines
    assert check_obs.judge(obs_console(got, dropped=2, records=8), b"".join(log))[0] == 1
    assert check_obs.judge(obs_console(got, dropped=1, records=7), b"".join(log))[0] == 1
    # the same console from a program that says it dropped none: the record after the gap
    status, lines = check_obs.judge(obs_console(got), b"".join(log))
    assert status == 1 and lines[-1] == "DIFFERS (record 5 of the run, an epoch at byte " + lines[-1].split("byte ")[1]
    assert lines[-1].endswith(" is not record 5 of the log, an epoch)") and lines[0].startswith("5 records")
    # a record that is nowhere in the log is no dropped one
    bad = [*got[:7], got[7][:-5] + bytes([got[7][-5] ^ 1]) + got[7][-4:], *got[8:]]
    from fpgamodel import obslog

    bad[7] = obslog.frame(bad[7][1], bad[7][4:-4])
    status, lines = check_obs.judge(obs_console(bad, dropped=3), b"".join(log))
    assert status == 1 and lines[-1].startswith("DIFFERS (record 7 of the run, ")


def test_a_record_damaged_or_lost_on_the_way_differs():
    log = _made_log()
    capture = obs_console(log)

    def damaged_at(capture: bytes, i: int) -> tuple[bytes, int]:
        at = capture.index(log[i])
        return capture[: at + 20] + bytes([capture[at + 20] ^ 0x10]) + capture[at + 21 :], at

    # a record between two others: the one behind it is where the log has the damaged one
    damaged, at = damaged_at(capture, 5)
    status, lines = check_obs.judge(damaged, b"".join(log))
    assert (status, lines[-1]) == (1, f"DIFFERS (record 5 of the run, a fix at byte {at + len(log[5])}, is not record 5 of the log, an epoch)")
    # from a program that counts a record dropped, the damage is all that tells a record
    # lost on the way from the one that had no room: the capture without it is the log's
    without = obs_console([f for i, f in enumerate(log) if i != 5], dropped=1)
    assert check_obs.judge(without, b"".join(log))[1][-1] == "EQUAL (8 records, the log began 1 times)"
    damaged, at = damaged_at(obs_console(log, dropped=1, records=8), 5)
    status, lines = check_obs.judge(damaged, b"".join(log))
    assert (status, lines[-1]) == (1, f"DIFFERS (1 records damaged on the way, the first at byte {at})")
    assert lines[0].startswith("8 records of the run are the log's") and len(lines) == 4
    # the run's last record: the lines behind it are gone with it, the last second's among
    # them, and the eight records before it are the log's
    damaged, at = damaged_at(capture, 8)
    status, lines = check_obs.judge(damaged, b"".join(log))
    assert (status, lines[-1]) == (1, f"DIFFERS (1 records damaged on the way, the first at byte {at})")
    assert lines[0].startswith("8 records of the run are the log's")
    # every record the console holds is the log's, and the program queued one more
    status, lines = check_obs.judge(obs_console(log[:8], records=9), b"".join(log))
    assert (status, lines[-1]) == (1, "DIFFERS (the program queued 9 records and the capture holds 8)")
    # a damaged record takes the lines up to the next whole record with it, here the chain's
    # line of the first second: the verdict names the damage and where it is in the capture
    at = capture.index(log[3])
    damaged = capture[: at + 5] + bytes([capture[at + 5] ^ 0x10]) + capture[at + 6 :]
    assert b"O " + word(1).encode() not in console.text_of(damaged).encode()
    status, lines = check_obs.judge(damaged, b"".join(log))
    assert (status, lines) == (1, [f"DIFFERS (1 records damaged on the way, the first at byte {at})"])
    assert check_service.judge(damaged, SPERIOD, SSLOTS, service_row(seconds=2, **LOOPS), jobs=1).reasons == [
        f"1 damaged records in the run, the first at byte {at} of the log: lines may be missing"]  # fmt: skip
    # what the chain was told is said in the verdict's line, the one a row prints
    told = "; the chain was told of 2 lost dumps and 1 late commits: its records are then another log's"
    status, lines = check_obs.judge(obs_console(log, lost=2, late=1), b"".join(log))
    assert (status, len(lines), lines[-1]) == (0, 4, f"EQUAL (9 records, the log began 1 times{told})")
    status, lines = check_obs.judge(obs_console(log[:8], records=9, lost=2, late=1), b"".join(log))
    assert (status, lines[-1]) == (1, f"DIFFERS (the program queued 9 records and the capture holds 8){told}")


def test_records_that_are_the_log_s_as_far_as_they_go_are_not_enough():
    log = _made_log()
    reference = b"".join(log)

    def judged(frames, **told):
        status, lines = check_obs.judge(obs_console(frames, **told), reference)
        return status, lines[-1]

    # a chain that formed no epoch: the header alone, or the header and a block
    assert judged(log[:1], epochs=0) == (2, "NOTHING TO COMPARE (none of the run's 1 records is an epoch)")
    assert judged(log[:3], epochs=0) == (2, "NOTHING TO COMPARE (none of the run's 3 records is an epoch)")
    # one that says it formed some which the capture does not have
    assert judged(log[:1]) == (
        1, "DIFFERS (the program formed 3 epochs and dropped 0 records, and the capture holds 0 epochs)")  # fmt: skip
    assert judged(log[:5]) == (
        1, "DIFFERS (the program formed 3 epochs and dropped 0 records, and the capture holds 1 epochs)")  # fmt: skip
    assert judged(log[:5], dropped=2) == (0, "EQUAL (5 records, the log began 1 times)")
    # a chain that stood still while the seconds went on: it takes no dump of a slot that
    # waits for a set (the sets themselves can be more than a second apart)
    assert judged(log, dumps=3000) == (1, "DIFFERS (the chain was given no dump in second 2)")
    assert judged(log, first={"dumps": 0}) == (1, "DIFFERS (the chain was given no dump in second 1)")
    assert judged(log, sets=30) == (0, "EQUAL (9 records, the log began 1 times)")
    # an excerpt that started over, and records that do not begin the log again
    assert judged(log, restarts=1) == (
        1, "DIFFERS (the program started the excerpt over 1 times and the capture's records begin the log 1 times)")  # fmt: skip
    assert judged([*log, log[0]], restarts=1) == (0, "EQUAL (10 records, the log began 2 times)")
    assert judged(log, restarts=1, dropped=1) == (0, "EQUAL (9 records, the log began 1 times)")
    assert judged(log, restarts=2, dropped=1)[0] == 1
    # the chain's line of every second, whole: a torn one is not passed over for an earlier
    capture = obs_console(log, lost=5)
    last, first = _o_line(2, records=len(log), lost=5), _o_line(1, records=len(log) // 2, epochs=0)
    cases = {
        "a line that is not the program's, or a torn one: O ": capture.replace(last, last[:-12] + b"\r\n"),
        "a line of the observation chain is missing": capture.replace(first, b""),
        "a line of the observation chain is missing, or one of a second the run does not have": capture.replace(
            first, _o_line(3, records=len(log))),
        "a line that came twice: O ": capture.replace(last, last + last),
        "the observation chain: a count that went back in second 2": capture.replace(
            first, _o_line(1, records=len(log) + 1, epochs=0)),
    }  # fmt: skip
    for why, got in cases.items():
        assert got != capture
        status, lines = check_obs.judge(got, reference)
        assert status == 2 and lines == [next(line for line in lines if f"NOTHING TO COMPARE ({why}" in line)], (why, lines)


def test_the_records_compared_are_those_of_the_run_the_service_checker_judges():
    from fpgamodel import obslog

    log = _made_log()
    other = [obslog.frame(obslog.REC_EVENT, bytes([3, 255]))]
    start = capture_of([])
    run, another = obs_console(log)[len(start) :], obs_console(other)[len(start) :]
    assert start + run == obs_console(log)
    # a run before the restart with records of its own, and the beginning of the next
    capture = another + start + run + run[:400] + other[0]
    status, lines = check_obs.judge(capture, b"".join(log))
    assert (status, lines[0]) == (0, "not judged, a run before the banner: 1 whole")
    assert check_service.find_run(capture).capture == run
    # of two runs after the banner the first
    assert check_obs.judge(start + run + another, b"".join(log))[0] == 0
    assert check_obs.judge(start + another + run, b"".join(log))[0] == 1
    # and no run where the service checker finds none, in its words
    head = run[: run.index(b"\r\n", run.index(b"SERVICE ")) + 2]
    for cut, why in ((start + run[:-12], "the run has no END line"), (b"", "no banner of the service program in the log"),
                     (run, "no banner of the service program in the log"),
                     (start + head + b"SETUP_FAILED 0x00000001 0x00000002\r\n" + run, "the first run after the banner ended with SETUP_FAILED")):  # fmt: skip
        status, lines = check_obs.judge(cut, b"".join(log))
        assert status == 2 and len(lines) == 1 and lines[0].startswith(f"NOTHING TO COMPARE ({why}"), lines
    # a record the restart cut short, at a line's start, takes none of the next run's lines
    # with it: the run is found in the bytes, before a record is taken out of them
    cut = another[: another.index(other[0]) + len(other[0]) // 2]
    assert console.text_of(cut + start + run).count("OPTIONS ") == 1  # the cut record swallows the next lines
    assert check_service.find_run(cut + start + run).capture == run
    assert check_obs.judge(cut + start + run, b"".join(log))[0] == 0
    # a record that stands before the END line with no line feed between them is the run's
    end = run.rfind(b"END ")
    one_more = run[:end].replace(_o_line(2, records=len(log)), _o_line(2, records=len(log) + 1)) + log[0] + run[end:]
    found = check_service.find_run(start + one_more)
    assert found.capture == one_more and check_service.lines_of(found.capture)[-1] == "END 0x00000002"
    assert check_obs.judge(start + one_more, b"".join(log))[1][0].startswith(f"{len(log) + 1} records of the run")


def test_a_console_without_records_or_a_log_without_any_is_nothing_to_compare(tmp_path, capsys):
    log = _made_log()
    capture = obs_console(log)
    reference = b"".join(log)
    cases = {
        "the run has no END line": (capture[:-12], reference),
        "the run has no line of the observation chain": (b"".join(line for line in capture.splitlines(keepends=True) if not line.startswith(b"O ")), reference),
        "no record": (obs_console([]), reference),
        "the reference is no log": (capture, b"".join(log[1:])),
        "the reference is no log)": (capture, b""),
    }
    for reason, (got, want) in cases.items():
        status, lines = check_obs.judge(got, want)
        assert status == 2 and lines == [next(line for line in lines if reason in line)], (reason, lines)
        assert lines[-1].startswith("NOTHING TO COMPARE (")
    # the command: the two files, the lines, the status
    (tmp_path / "console").write_bytes(capture)
    (tmp_path / "log").write_bytes(reference)
    assert check_obs.main([str(tmp_path / "console"), "--log", str(tmp_path / "log")]) == 0
    assert capsys.readouterr().out.splitlines()[-1] == "EQUAL (9 records, the log began 1 times)"
    (tmp_path / "console").write_bytes(obs_console([*log[:4], *log[5:]]))
    assert check_obs.main([str(tmp_path / "console"), "--log", str(tmp_path / "log")]) == 1
    last = capsys.readouterr().out.splitlines()[-1]
    assert last.startswith("DIFFERS (record 4 of the run, an epoch at byte ") and last.endswith(" of the log, a fix)")
    (tmp_path / "console").write_bytes(b"")
    assert check_obs.main([str(tmp_path / "console"), "--log", str(tmp_path / "log")]) == 2
