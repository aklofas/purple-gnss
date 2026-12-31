"""What the firmware's README says against the tree: the files it names, the make variables
and their defaults, the pins of the third-party sources and of the wires, and its links."""

import itertools
import re

from conftest import FIRMWARE, REPO, make
from test_third_party import PINS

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


def test_every_test_file_is_named():
    names = sorted(path.name for path in (FIRMWARE / "tests").glob("test_*.py"))
    assert len(names) > 30
    assert [name for name in names if f"{name}`" not in README] == []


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
