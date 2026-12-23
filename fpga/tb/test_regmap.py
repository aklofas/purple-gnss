"""The register offsets of rx_core.v and ch_slot.v and the README's register tables against
fpgamodel.regmap, name for name and value for value."""

import re

from fpgamodel import regmap as R
from tb.conftest import FPGA, RTL

GLOBAL = [
    "ID", "VERSION", "CTRL", "STATUS", "SAMPLE_CNT_LO", "SAMPLE_CNT_HI", "DUMP_PENDING",
    "DUMP_ACK", "MEAS_TRIG", "MEAS_PERIOD", "N_CHANNELS", "PLAYBACK_CTRL", "PLAYBACK_LEN",
    "PB_DEPTH", "MEAS_SEQ", "LINK_STATUS", "PB_ADDR0", "PB_DATA0", "PB_ADDR1", "PB_DATA1",
    "EVT_CTRL", "EVT_SEQ", "EVT_SAMPLE_LO", "EVT_SAMPLE_HI", "EVT_MISSED", "CODE_LEN_MAX", "N_SUMS",
    "CODE_EPOCHS", "BUILD_ID", "N_INPUTS", "INPUT_FMT", "LINK_STATUS2",
]  # fmt: skip
CHANNEL = [
    "CH_CTRL", "CH_START_SAMPLE_LO", "CH_START_SAMPLE_HI", "CARR_STEP", "CODE_STEP", "CARR_PHASE",
    "CODE_PHASE_FRAC", "CODE_CHIP", "SPACING_Q", "CODE_WR_ADDR", "CODE_WR_DATA", "DUMP_CNT",
    "DUMP_MISSED", "CH_INTEG", "CODE_STEP_HI", "DUMP_HEAD", "IE", "QE", "IP", "QP", "IL", "QL",
    "IPD", "QPD", "DUMP_BLOCK_END", "MEAS_CODE_PHASE_FRAC", "MEAS_CODE_CHIP",
    "MEAS_CARR_PHASE", "MEAS_DUMP_CNT", "MEAS_SAMPLE_LO", "MEAS_SAMPLE_HI", "CH_CODE_LEN",
]  # fmt: skip

# regmap's other integer constants: values and bit masks, the block layout, and names for an
# offset or address bit that a list above already holds under its register's name
NOT_OFFSETS = {
    "ID_VALUE", "VERSION_BASE", "VERSION_LATCH", "VERSION_START_SAMPLE", "VERSION_QUAD_LINK",
    "VERSION_EVENT_STAMP", "VERSION_CHECKED_FRAMES", "VERSION_ALL", "CTRL_ENABLE", "CTRL_RESET", "CTRL_SOURCE_PLAYBACK",
    "STATUS_PLL_LOCK", "STATUS_PB_RUNNING", "STATUS_PB_DONE", "EVT_ENABLE", "EVT_FALLING",
    "CH_BASE", "CH_STRIDE", "N_SLOTS", "DUMP_BURST", "CODE_WR_DATA_CODE", "CH_CODE_LEN_MIN",
    "CH_CTRL_ENABLE", "CH_CTRL_INTEG_RESTART", "CH_CTRL_INPUT_SHIFT",
    "LINK_STATUS_REJECTED_MASK", "LINK_STATUS_OVERRUN_SHIFT", "LINK_STATUS_UNDERRUN_SHIFT",
    "LINK_STATUS2_LOST_MASK", "DUMP_TAIL_SLOT_SHIFT", "MEAS_BURST", "MEAS_BURST_WORDS",
}  # fmt: skip

# the global block is the core's, a channel's block its slot's
SOURCE = (RTL / "rx_core.v").read_text() + (RTL / "ch_slot.v").read_text()
README = (FPGA / "README.md").read_text()


def _localparams(prefix: str, width: int) -> dict[str, int]:
    """{name: value} of every `<prefix>_<name> = <width>'h<hex>` localparam in the two files."""
    pattern = rf"\b{prefix}_(\w+)\s*=\s*{width}'h([0-9A-Fa-f]+)"
    found = set(re.findall(pattern, SOURCE))
    assert len(found) == len(dict(found))  # an offset named in both files has one value
    return {name: int(value, 16) for name, value in found}


def test_global_offsets_match_regmap():
    assert _localparams("A", 12) == {name: getattr(R, name) for name in GLOBAL}


def test_channel_offsets_match_regmap():
    assert _localparams("C", 8) == {name: getattr(R, name) for name in CHANNEL}


def test_id_and_version_match_regmap():
    assert int(re.search(r"ID_VALUE\s*=\s*32'h([0-9A-Fa-f]+)", SOURCE)[1], 16) == R.ID_VALUE
    version = int(re.search(r"VERSION\s*=\s*32'h([0-9A-Fa-f]+)", SOURCE)[1], 16)
    assert version == R.VERSION_ALL == 0x001F0500


def test_every_offset_in_regmap_is_in_a_list():
    # a register added to regmap alone would be compared with nothing
    constants = {
        name for name, value in vars(R).items()
        if name.isupper() and isinstance(value, int) and not name.startswith("CMD_")
    }  # fmt: skip
    assert constants - NOT_OFFSETS == set(GLOBAL) | set(CHANNEL)
    assert not NOT_OFFSETS - constants


def _bit(pattern: str) -> int:
    """The mask of the one bit index `pattern` captures, which must match once in the two files."""
    (index,) = re.findall(pattern, SOURCE)
    return 1 << int(index)


def test_the_shortest_code_length_matches_regmap():
    (shortest,) = re.findall(r"CODE_LEN_MIN\s*=\s*32'd(\d+)", SOURCE)
    assert int(shortest) == R.CH_CODE_LEN_MIN


def test_control_bits_and_the_data_code_select_match_regmap():
    assert _bit(r"\bg_enable <= bus_wdata\[(\d+)\]") == R.CTRL_ENABLE
    assert _bit(r"\bsoft_rst <= wr_g && \(g_off == A_CTRL\) && bus_wdata\[(\d+)\]") == R.CTRL_RESET
    assert _bit(r"\bsource <= bus_wdata\[(\d+)\]") == R.CTRL_SOURCE_PLAYBACK
    # the channel's enable, and the input select above it, two bits in the map
    assert _bit(r"\ben <= wdata\[(\d+)\]") == R.CH_CTRL_ENABLE
    assert _bit(r"\brestart <= wdata\[(\d+)\]") == R.CH_CTRL_INTEG_RESTART
    assert _bit(r"\binsel <= wdata\[(\d+)\]") == 1 << R.CH_CTRL_INPUT_SHIFT
    assert _bit(r"!wdata\[(\d+)\]\) insel <=") == 2 << R.CH_CTRL_INPUT_SHIFT
    assert _bit(r"\bevt_enable <= bus_wdata\[(\d+)\]") == R.EVT_ENABLE
    assert _bit(r"\bevt_falling <= bus_wdata\[(\d+)\]") == R.EVT_FALLING
    # the memory select of a code write, where it is latched and where a word is refused
    assert _bit(r"code_wsel_r\s*<= slot_code_addr\[ch_k\[KW-1:0\]\*10 \+ (\d+)\]") == R.CODE_WR_DATA_CODE
    assert _bit(r"!code_addr\[(\d+)\]") == R.CODE_WR_DATA_CODE


def _readme_tables() -> list[dict[str, tuple[str, str]]]:
    """The register tables of the README's map section in order: {offset cell: (name cell,
    access cell)}."""
    section = README.split("\n## Register map\n")[1].split("\n## ")[0]
    tables: list[dict[str, str]] = []
    before = ""
    for line in section.splitlines():
        cells = [cell.strip() for cell in line.split("|")]
        if cells[1:4] == ["Offset", "Name", "Access"]:
            tables.append({})
        elif line.startswith("|") and not set(cells[1]) <= set("-"):
            # a row behind a blank line is outside the table and renders as plain text
            assert before.startswith("|"), line[:40]
            assert cells[1] not in tables[-1], cells[1]
            tables[-1][cells[1]] = (cells[2], cells[3])
        before = line
    return tables


def _offsets(cell: str) -> list[int]:
    """The offsets of a table row: `0x04`, `0x202, 0x203` or `0x10..0x15`."""
    if ".." in cell:
        first, last = (int(part, 16) for part in cell.split(".."))
        return list(range(first, last + 1))
    return [int(part, 16) for part in cell.split(", ")]


def _names(cell: str) -> list[str]:
    """The register names of a table row: one, a list, or a `_LO/HI` pair."""
    (text,) = re.findall(r"`([^`]+)`", cell)
    if text.endswith("_LO/HI"):
        return [text[:-5] + "LO", text[:-5] + "HI"]
    return text.split(", ")


def _readme_map(
    table: dict[str, tuple[str, str]], special: dict[str, tuple[str, str]]
) -> tuple[dict[str, int], dict[str, str]]:
    """({register name: offset}, {register name: access}) of a README table; `special` names
    the rows that are not a plain list of registers and are checked by themselves, name and
    access. A register named in two rows is refused: the second would replace the first."""
    regs: dict[str, int] = {}
    access: dict[str, str] = {}
    for offset_cell, (name_cell, access_cell) in table.items():
        if offset_cell in special:
            assert (name_cell, access_cell) == special[offset_cell], offset_cell
            continue
        offsets, names = _offsets(offset_cell), _names(name_cell)
        assert len(offsets) == len(names), offset_cell
        assert not set(names) & set(regs), (offset_cell, names)
        regs.update(zip(names, offsets, strict=True))
        access.update(dict.fromkeys(names, access_cell))
    return regs, access


def _access(names: list[str], read_only: tuple[int, ...], write_only: tuple[int, ...]) -> dict[str, str]:
    """{register name: R, W or RW} as regmap has it."""
    return {
        name: "R" if getattr(R, name) in read_only else "W" if getattr(R, name) in write_only else "RW"
        for name in names
    }  # fmt: skip


def test_regmap_access_lists_hold_registers_once():
    for names, read_only, write_only in (
        (GLOBAL, R.READ_ONLY, R.WRITE_ONLY),
        (CHANNEL, R.CH_READ_ONLY, R.CH_WRITE_ONLY),
    ):
        listed = [*read_only, *write_only]
        assert len(set(listed)) == len(listed)
        assert set(listed) <= {getattr(R, name) for name in names}


def test_readme_register_tables_match_regmap():
    assert f"Global block at `0x{0:04X}`" in README
    assert f"Channel k at `0x{R.CH_BASE:04X} + k·0x{R.CH_STRIDE:X}` (up to {R.N_SLOTS} channels)" in README
    global_table, channel_table = _readme_tables()
    # the acknowledgment words are one row, a word per slot from DUMP_ACK on
    ack = {f"0x{R.DUMP_ACK:02X} + k": ("`DUMP_ACK[k]`", "W")}
    assert R.DUMP_ACK in R.WRITE_ONLY
    expected = {name: getattr(R, name) for name in GLOBAL}
    del expected["DUMP_ACK"]
    in_readme, access = _readme_map(global_table, ack)
    assert in_readme == expected and set(ack) <= set(global_table)
    assert access == _access(list(expected), R.READ_ONLY, R.WRITE_ONLY)
    # the tail is every offset of the dump block behind the build's sums
    tail = {f"the rest of 0x{R.IE:02X}..0x{R.DUMP_BLOCK_END:02X}": ("`DUMP_TAIL`", "R")}
    assert R.DUMP_BLOCK_END in R.CH_READ_ONLY
    in_readme, access = _readme_map(channel_table, tail)
    assert set(tail) <= set(channel_table)
    expected = {name: getattr(R, name) for name in CHANNEL}
    del expected["DUMP_BLOCK_END"]
    assert in_readme == expected
    assert access == _access(list(expected), R.CH_READ_ONLY, R.CH_WRITE_ONLY)
    assert f"| 0x{R.ID:02X} | `ID` | R | `0x{R.ID_VALUE:08X}` |" in README
    assert f"| 0x{R.VERSION:02X} | `VERSION` | R | `0x{R.VERSION_ALL:08X}`" in README


def test_the_repeat_table_names_every_writable_register_once():
    # the table under Writes that says what the same write does when sent again: a register
    # added to the map as writable has to get its row there
    section = README.split("\n### Writes\n")[1].split("\n### ")[0]
    assert "| Register | The same write again |" in section
    cells = [line.split("|")[1] for line in section.splitlines() if line.startswith("| `")]
    named = [name.removesuffix("[k]") for cell in cells for name in re.findall(r"`([^`]+)`", cell)]
    access = {
        **_access(GLOBAL, R.READ_ONLY, R.WRITE_ONLY),
        **_access(CHANNEL, R.CH_READ_ONLY, R.CH_WRITE_ONLY),
    }
    assert sorted(named) == sorted(name for name, letters in access.items() if "W" in letters)
