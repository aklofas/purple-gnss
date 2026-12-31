"""Read the Nucleo's console for N seconds and judge the identity program's passes (id.c):
console.py SECONDS [LINES]. Prints the number of whole passes and how many of them are clean,
then every other line with how often it came (lines count by their whole text, so each value
of the changing PB_ADDR has its own), then PASS or FAIL; with LINES, the first that many lines
as read come before all that. Exit status 0 when there was at least one whole pass and every
whole pass was clean: the options line of the row asked for, the session it opened with the
shape of the image asked for, then its seven report lines, each ok. The row is the make
options of the environment (QUAD PRESCALER SSHIFT IOSPEED HEADER_ALT CLOCK MOVER, each
make's default when the environment names none), the image the one load.sh loaded last, or
CHANNELS and BUILD_ID of the environment. The pass under way when the reading begins and
the one its end cuts are not judged. A reading with a damaged record of the receiver's log in it fails: the lines up to
the next whole record went with it, and the passes left need not be all there were."""
import collections
import itertools
import sys
import time

from check import WORD, options_line
from fpgamodel import obslog
from paths import console_baud, console_port, image_asked, named_baud, row_options

PROGRAM = "nucleo-evn-id"
SESSION = ("SESSION", "N_CHANNELS", "N_SUMS", "N_INPUTS", "CODE_LEN_MAX", "BUILD_ID")
REPORTS = ("ID      ", "VERSION ", "ID again", "PB_ADDR ", "LINK_STATUS", "LINK_STATUS2", "READ_FAILURES")


def split(capture: bytes) -> tuple[str, list[tuple[int, str, int]]]:
    """The text of a console capture, and the records dropped from it as (offset, reason,
    bytes dropped). The receiver's log shares the console with the programs' lines, so its
    records are taken out before a byte is read as text. A damaged record is dropped
    through the next whole one, and the lines between them with it; the last one of a
    capture through the end its length names. Text that has a dropped record in it may
    lack lines."""
    _, text, dropped = obslog.split(capture)
    return text.decode(errors="replace"), dropped


def text_of(capture: bytes) -> str:
    """The text of a console capture, whatever was dropped from it."""
    return split(capture)[0]


def whole_passes(lines):
    """The lines of every pass that has the next pass's first line after it."""
    starts = [i for i, line in enumerate(lines) if line.startswith("pass ")]
    return [lines[a + 1 : b] for a, b in itertools.pairwise(starts)]


def row_asked() -> tuple[str, int, int]:
    """The row a pass is held to: the OPTIONS line of the program built with the make
    options asked for, and N_CHANNELS and BUILD_ID of the image asked for."""
    return (options_line(PROGRAM, row_options()), *image_asked())


def clean(report, row):
    """Whether a pass's lines after its pass line are a clean pass of the `row` asked for."""
    if len(report) != 1 + len(SESSION) + len(REPORTS):
        return False
    options, n_channels, build_id = row
    named, our_rate = named_baud(report[0])
    opened, reports = report[1 : 1 + len(SESSION)], report[1 + len(SESSION) :]
    asked = {"N_CHANNELS": f"0x{n_channels:08X}", "BUILD_ID": f"0x{build_id:08X}"}
    return (
        named == options
        and our_rate
        and all(
            len(f := line.split()) == 2 and f[0] == name and WORD.fullmatch(f[1]) and f[1] == asked.get(name, f[1])
            for line, name in zip(opened, SESSION, strict=True)
        )
        and all(
            line.startswith(name + " = ") and line.endswith("  ok")
            for line, name in zip(reports, REPORTS, strict=True)
        )
    )


def judge(text, secs, row, shown=0, dropped=()):
    """Print the judgment of a reading's text against the `row` asked for; `dropped` are
    the records `split` dropped."""
    lines = text.splitlines()
    if shown:
        print("\n".join(lines[1 : 1 + shown]))  # the first line may be cut
    passes = whole_passes(lines)
    n_clean = sum(clean(p, row) for p in passes)
    print(f"asked for: {row[0]}, N_CHANNELS 0x{row[1]:08X}, BUILD_ID 0x{row[2]:08X}")
    print(len(passes), "whole passes in", secs, "s,", n_clean, "of them clean")
    count = collections.Counter(line for line in lines[1:-1] if not line.startswith("pass "))
    for line, n in sorted(count.items()):
        print(f"{n:6d}  {line}")
    ok = bool(passes) and n_clean == len(passes)
    if dropped:
        print(f"{len(dropped)} damaged records in the reading, the first at byte {dropped[0][0]}: lines may be missing")
        ok = False
    print("PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    import serial

    secs = float(sys.argv[1])
    row = row_asked()
    with serial.Serial(console_port(), console_baud(), timeout=0.2) as s:
        s.reset_input_buffer()
        buf, end = bytearray(), time.time() + secs
        while time.time() < end:
            buf += s.read(4096)
    shown = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    text, dropped = split(bytes(buf))
    sys.exit(0 if judge(text, secs, row, shown, dropped) else 1)
