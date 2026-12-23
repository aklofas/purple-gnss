"""What the firmware's own files must not carry."""

import re

from conftest import FIRMWARE

# a calendar date, a home directory, a throwaway tree: none belongs in a source that others
# build. (Put together from pieces so that this file passes its own test.)
FORBIDDEN = re.compile(r"20\d\d-\d\d-\d\d|/" + "home/|" + "scr" + "atch/|" + "sand" + "box")
SKIPPED = {"third_party", "build", "__pycache__"}


def own_files():
    for path in sorted(FIRMWARE.rglob("*")):
        if path.is_file() and not SKIPPED & set(path.relative_to(FIRMWARE).parts):
            yield path


def test_sources_name_no_date_and_no_private_path():
    found = []
    for path in own_files():
        for number, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
            if FORBIDDEN.search(line):
                found.append(f"{path.relative_to(FIRMWARE)}:{number}: {line.strip()}")
    assert not found, "\n".join(found)


def test_the_scan_reads_the_programs():
    names = {path.name for path in own_files()}
    assert {"fpga_link.c", "id.c", "check.py", "bench.sh", "Makefile"} <= names
