"""The checkers that judge a console on the bench, on consoles written here: one that
passes, and the ways a console must not pass."""

import sys

import pytest
from conftest import FIRMWARE

sys.path.insert(0, str(FIRMWARE / "tools"))

import check
import check_l5
import console

BUILD_ID = 0x1B859A70
ROW = (1, 2, 0, 1, 0)  # QUAD PRESCALER SSHIFT IOSPEED HEADER_ALT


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
    assert not judge_playback(playback_console(n_channels=33))


def test_the_options_line_names_five_options():
    assert check.options_line("p", ROW) == (
        "OPTIONS p QUAD 0x00000001 PRESCALER 0x00000002 SSHIFT 0x00000000 "
        "IOSPEED 0x00000001 HEADER_ALT 0x00000000"
    )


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
        lines.append(f"run {word(r)}")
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
    other = check.options_line(check_l5.PROGRAM, (*ROW[:3], 3, ROW[4]))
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


def id_console(passes: int = 3) -> list[str]:
    lines = ["VERSION = 0x001F0500  ok"]  # the tail of a pass the reading began in
    for n in range(passes + 1):
        lines.append(f"pass {word(n)}")
        lines += [f"{name} {word(n + 1)}" for name in console.SESSION]
        lines += [f"{name} = {word(n)}  ok" for name in console.REPORTS]
    return lines[: -len(console.REPORTS) + 2]  # the last pass is cut by the end of the reading


def test_an_identity_console_passes():
    assert console.judge("\n".join(id_console()), 3.0)


@pytest.mark.parametrize("name", ["PB_ADDR ", "LINK_STATUS2"])
def test_an_identity_console_with_a_missing_report_fails(name):
    lines = id_console()
    i = next(i for i, line in enumerate(lines) if line.startswith(name + " = ") and i > 2)
    assert not console.judge("\n".join(lines[:i] + lines[i + 1 :]), 3.0)


def test_an_identity_console_with_a_mismatch_fails():
    lines = id_console()
    i = next(i for i, line in enumerate(lines) if line.startswith("LINK_STATUS2 = ") and i > 2)
    lines[i] = "LINK_STATUS2 = 0x00000001  MISMATCH, expected 0x00000000"
    assert not console.judge("\n".join(lines), 3.0)


def test_an_identity_console_with_a_failed_read_fails():
    lines = id_console()
    i = next(i for i, line in enumerate(lines) if line.startswith("PB_ADDR  = ") and i > 2)
    assert not console.judge("\n".join([*lines[:i], "READ_FAILED 0x00000100 0x00000002", *lines[i:]]), 3.0)


def test_an_identity_console_without_a_session_fails():
    lines = id_console()
    i = next(i for i, line in enumerate(lines) if line.startswith("SESSION ") and i > 2)
    lines[i : i + len(console.SESSION)] = ["OPEN_FAILED 0x0000000A"]
    assert not console.judge("\n".join(lines), 3.0)


def test_an_identity_console_without_a_whole_pass_fails():
    assert not console.judge("\n".join(id_console(passes=0)), 3.0)
