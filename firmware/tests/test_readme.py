"""What the firmware's README says against the tree: the files it names, the make variables
and their defaults, the pins of the third-party sources and of the wires, and its links."""

import itertools
import re
import struct
import zlib

import numpy as np
import pytest
import record_sessions
from conftest import FIRMWARE, REPO, make, needs_record
from pyrx.lnav import decode_subframe
from test_third_party import PINS

from fpgamodel import obs, obslog

README = (FIRMWARE / "README.md").read_text()
EVN = (REPO / "fpga" / "targets" / "evn" / "README.md").read_text()


def rows(text: str, heading: str) -> list[list[str]]:
    """The cells of the first table after `heading`, without its two header lines."""
    lines = text.split(heading, 1)[1].lstrip("\n").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("|"))
    table = list(itertools.takewhile(lambda line: line.startswith("|"), lines[start:]))
    return [[c.strip() for c in line.strip("|").split("|")] for line in table[2:]]


def test_every_file_the_readme_names_exists():
    names = set(re.findall(r"`([\w/.-]+\.(?:py|sh|c|h|ld))`", README))
    assert len(names) > 30
    for name in names:
        found = [p for p in FIRMWARE.rglob(name.split("/")[-1]) if "third_party" not in p.parts]
        assert found and all(str(p).endswith(name) for p in found[:1]), name


def test_the_variable_table_is_the_makefile_s():
    makefile = (FIRMWARE / "Makefile").read_text()
    table = {r[0].strip("`"): r[1].strip("`") for r in rows(README, "every build prints the three it used")}
    defaults = dict(re.findall(r"^([A-Z_]+) \?= (\S+)$", makefile, re.MULTILINE))
    link = {"QUAD", "PRESCALER", "SSHIFT", "IOSPEED", "HEADER_ALT", "PILOT", "CLOCK", "MOVER", "BAUD"}
    service = {"KERNEL", "PERIOD_SAMPLES", "SECONDS", "SET_READ", "BULK", "STANDIN", "LOOPS", "EXCERPT_DUMPS",
               "OBS", "OBS_HZ"}  # fmt: skip
    assert set(table) == link | service
    assert table == {name: defaults[name] for name in table}


def test_the_examples_of_make_pass_its_checks_and_the_one_flashed_is_a_row_that_held():
    paragraph, block = README.split("The programs are built by `make`", 1)[1].split("```")[:2]
    assert "`PYTHON`" in paragraph and "`PYRX_CAPTURES`" in paragraph and "PYRX_CAPTURES=" in block
    examples = [line.split("#")[0].split()[1:] for line in block.splitlines() if line.startswith("make ")]
    assert len(examples) == 2 and all(words[0].startswith("PYTHON=") for words in examples)
    # the Makefile checks every option as it reads them, whatever the target: a dry run of
    # `clean` builds nothing and writes nothing
    for words in examples:
        run = make("-n", "clean", *(word for word in words[1:] if "=" in word))
        assert run.returncode == 0, run.stderr
    assert make("-n", "clean", "CLOCK=fast").returncode != 0
    (flashed,) = [{word for word in words[1:] if "=" in word} for words in examples if "flash-service" in words]
    listed = dict(re.findall(r"^(\w+) ((?:[A-Z_]+=\w+ ?)+)$", README, re.MULTILINE))
    held = {r[0] for r in rows(README, "### Measured times") if r[6] == "holds"}
    assert len(listed) > 10 and len(held) > 10
    assert [name for name in sorted(held & set(listed)) if set(listed[name].split()) == flashed] == ["B4"]


def test_the_link_rows_example_runs_every_setting_of_row_3():
    (row,) = [r[1] for r in rows(README, "session, so a failed read of the open fails the pass.") if r[0] == "3"]
    assert row == "`tools/bench.sh` on one lane and four, `PRESCALER` 14, 3 and 2, and 1 with `SSHIFT` 1"
    (lines,) = re.findall(r"^printf '(.+)' \| tools/matrix\.sh n10-link$", README, re.MULTILINE)
    settings = [tuple(line.split()) for line in lines.split("\\n") if line]
    clocks = [("14", "0"), ("3", "0"), ("2", "0"), ("1", "1")]
    assert settings == [(lanes, *clock) for lanes in ("0", "1") for clock in clocks]


def test_every_test_file_is_named():
    names = sorted(path.name for path in (FIRMWARE / "tests").glob("test_*.py"))
    assert len(names) > 30
    assert [name for name in names if f"{name}`" not in README] == []


# The log's records as the table of "The log" gives them, and a cell of an epoch as the
# paragraph under it does: written from the page, a struct format each.
LOG_FIELDS = {1: "<HIIIHB", 2: "<QQIHB", 3: "<BBQB10I", 4: "<IHB2I3d2d3dd", 5: "<BB"}
LOG_CELL = "<BBBBH4d"


def flat(value) -> list:
    """A numpy record's values in the order of its bytes, a letter as its code."""
    if isinstance(value, (np.ndarray, np.generic)):
        return flat(value.tolist())
    if isinstance(value, (tuple, list)):
        return [x for part in value for x in flat(part)]
    return [ord(value)] if isinstance(value, bytes) else [value]


@pytest.mark.parametrize("name", record_sessions.OF_RECORD)
def test_a_reader_written_from_the_log_s_table_reads_a_log_of_record(name):
    needs_record()
    table = {int(r[0]): r[2] for r in rows(README, "`fpgamodel.obslog` reads and writes the format.")}
    sizes = {kind: struct.calcsize(fields) for kind, fields in LOG_FIELDS.items()}
    cell = struct.calcsize(LOG_CELL)
    assert table == {kind: f"{size} and {cell} a cell" if kind == 2 else str(size) for kind, size in sizes.items()}
    data = record_sessions.log_file(name).read_bytes()
    at, mine = 0, []
    while at < len(data):
        sync, kind, length = struct.unpack_from("<BBH", data, at)
        payload = data[at + 4 : at + 4 + length]
        assert sync == 0xA5 and struct.unpack_from("<I", data, at + 4 + length) == (zlib.crc32(data[at + 1 : at + 4 + length]),)
        fields = list(struct.unpack_from(LOG_FIELDS[kind], payload))
        cells = fields[-1] if kind == 2 else 0
        assert length == sizes[kind] + cell * cells
        for i in range(cells):
            fields += struct.unpack_from(LOG_CELL, payload, sizes[kind] + cell * i)
        mine.append((kind, fields))
        at += 8 + length
    records = obslog.parse(data)[0]
    assert {kind for kind, _ in mine} == set(LOG_FIELDS) and len(mine) == len(records) > 50
    assert mine == [(kind, flat(r.item())) for kind, r in records]
    # the bit order of a block's words: every block passes parity read from bit 29 down,
    # and none read from bit 0 up (the two bits before a block of the logs are zeros, the
    # end of a subframe, so their order shows in no log)
    blocks = [fields for kind, fields in mine if kind == 3]
    assert len(blocks) > 10
    for _, prn, _, before, *words in blocks:
        down = np.array([word >> (29 - i) & 1 for word in words for i in range(30)], dtype=np.uint8)
        up = np.array([word >> i & 1 for word in words for i in range(30)], dtype=np.uint8)
        assert decode_subframe(down, before >> 1, before & 1, prn) is not None
        assert decode_subframe(up, before >> 1, before & 1, prn) is None


def test_the_failure_lines_the_programs_print_are_the_table_s():
    target = FIRMWARE / "targets" / "nucleo-h723zg"
    sources = "".join(path.read_text() for path in sorted(target.glob("*.c")))
    printed = set(re.findall(r'"([A-Z_]+_FAILED) ?"', sources))
    for word in ("REFUSED ", "SESSION_OVER ", "FAULT"):
        assert f'"{word}"' in sources
        printed.add(word.strip())
    table = rows(README, "### What a program prints when it cannot go on")
    assert len(printed) == 14 and {word for r in table for word in re.findall(r"`([A-Z_]+)`", r[0])} == printed
    refusals = set(re.findall(r'refused\("([A-Z_]+)"', sources))
    assert '"REFUSED KERNEL ' in sources and len(refusals) == 9
    (refused,) = [r[3] for r in table if r[0] == "`REFUSED`"]
    assert set(re.findall(r"`([A-Z_]+)`", refused)) == refusals | {"KERNEL"}
    # the playbacks' line carries the slot whose dump failed
    assert sources.count('report_failure("DUMP_FAILED", k, failed') == 2
    assert [r[2] for r in table if r[0] == "`DUMP_FAILED`"] == ["the slot and the status"]
    # the statuses of the sentence before the table are the link's, each with its number
    statuses = re.findall(r"LINK_\w+ = (\d+)", (FIRMWARE / "link" / "link_transport.h").read_text())
    sentence = README.split("### What a program prints when it cannot go on", 1)[1].split("| Line |", 1)[0]
    assert [int(n) for n in statuses] == list(range(13))
    assert [int(n) for n in re.findall(r"[:,] (\d+) ", " ".join(sentence.split()))] == list(range(1, 13))


def test_the_set_that_comes_too_late_is_the_model_s():
    # the state before each of a slot's last results is kept: that many results after a
    # dump's, the state the dump's set needs is gone
    assert obs.HISTORY == 16
    assert "a set that comes 16 results or more after its dump's" in " ".join(README.split())
    assert "a set that is sixteen dumps late or more would give no epoch" in " ".join(README.split())


def test_the_third_party_table_names_the_pins():
    table = {r[0].strip("`"): r for r in rows(README, "## Third-party sources")}
    assert set(table) == set(PINS)
    for name, pin in PINS.items():
        assert f"`{pin[:7]}`" in table[name][2]
        url = re.search(r"\((https://github.com/[\w./-]+)\)", table[name][1]).group(1)
        assert url + ".git" in (REPO / ".gitmodules").read_text()


def test_the_wires_are_the_evn_guide_s():
    # JP5 pin, CN10 pin and STM32 pin of each wire, in the two tables
    here = [(r[0], r[2], r[3]) for r in rows(README, "### Wiring")]
    there = [(r[0], r[4], r[5]) for r in rows(EVN, "## Wiring to the Nucleo")]
    assert len(here) == 10 and here == there
    assert ("22", "29", "PA0") in here


def test_the_links_lead_somewhere():
    for path in (FIRMWARE / "README.md", REPO / "README.md", REPO / "docs" / "index.md", REPO / "fpga" / "targets" / "evn" / "README.md"):
        for target in re.findall(r"\]\(([^)#]+)(?:#[\w-]+)?\)", path.read_text()):
            if not target.startswith("http"):
                assert (path.parent / target).exists(), (path.name, target)
    # the anchors this README uses in the two FPGA documents
    for name, anchor in re.findall(r"\]\(\.\./(fpga/[\w/.-]+)#([\w-]+)\)", README):
        headings = re.findall(r"^#+ (.+)$", (REPO / name).read_text(), re.MULTILINE)
        assert anchor in [re.sub(r"[^\w -]", "", h).lower().replace(" ", "-") for h in headings], (name, anchor)


def test_no_document_says_the_firmware_is_missing():
    for path in (REPO / "README.md", REPO / "docs" / "index.md", REPO / "fpga" / "README.md", REPO / "fpga" / "targets" / "evn" / "README.md"):
        text = " ".join(path.read_text().split())
        for gone in ("holds no program", "the reader writes it", "nor the firmware has been started", "| 20 | PE7 |"):
            assert gone not in text, (path.name, gone)


# A layer as this page's first paragraph names it, and the words a front page names it by
LAYERS = [
    ("the driver for the link to the FPGA core", ("link",)),
    ("the tracking loops of a channel", ("tracking loops",)),
    ("the observation chain", ("observation chain", "chain from the loops' results")),
    ("the observations of every channel", ("observations",)),
    ("a standalone fix", ("standalone fix",)),
    ("a log of all of it", ("a log",)),
]


def test_the_front_pages_name_the_layers_this_page_s_first_paragraph_names():
    first = " ".join(README.split("\n\n")[1].split())
    root, index = ((REPO / name).read_text() for name in ("README.md", "docs/index.md"))
    (row,) = [line for line in root.splitlines() if line.startswith("| **`firmware`**")]
    (bullet,) = [line for line in index.splitlines() if line.startswith("- **Write the firmware:**")]
    today = " ".join(root.split("## Where we are today", 1)[1].split("| Part", 1)[0].split())
    opening = " ".join(index.split("These pages are mostly about GNSS itself", 1)[0].split())
    for layer, words in LAYERS:
        assert layer in first, layer
        for name, text in (("row", row), ("today", today), ("opening", opening), ("bullet", bullet)):
            assert any(word in text for word in words), (name, layer)
    # what ran on the boards, as this page's second paragraph has it
    second = " ".join(README.split("\n\n")[2].split())
    assert "no word of a loop differed" in second and "no word different" in row
    assert "no record differed from the model's" in second and "no record different" in row
    (core,) = [line for line in root.splitlines() if line.startswith("| **`fpga`**")]
    assert "In simulation and on a board" in core and "ten-channel build" in core
