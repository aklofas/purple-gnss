"""Read the Nucleo's console for N seconds and judge the identity program's passes (id.c):
console.py SECONDS [LINES]. Prints the number of whole passes and how many of them are clean,
then every other line with how often it came (lines count by their whole text, so each value
of the changing PB_ADDR has its own), then PASS or FAIL; with LINES, the first that many lines
as read come before all that. Exit status 0 when there was at least one whole pass and every
whole pass was clean: the session it opened with the image's shape, then its seven report
lines, each ok. The pass under way when the reading begins and the one its end cuts are not
judged. A reading with a damaged record of the receiver's log in it fails: the lines up to
the next whole record went with it, and the passes left need not be all there were."""
import collections
import itertools
import sys
import time

from fpgamodel import obslog
from paths import console_baud, console_port

SESSION = ("SESSION", "N_CHANNELS", "N_SUMS", "N_INPUTS", "CODE_LEN_MAX", "BUILD_ID")
REPORTS = ("ID      ", "VERSION ", "ID again", "PB_ADDR ", "LINK_STATUS", "LINK_STATUS2", "READ_FAILURES")


def split(capture: bytes) -> tuple[str, list[tuple[int, str]]]:
    """The text of a console capture, and the records dropped from it as (offset, reason).
    The receiver's log shares the console with the programs' lines, so its records are
    taken out before a byte is read as text. A damaged record is dropped through the next
    whole one, and the lines between them with it: text that has a dropped record in it
    may lack lines."""
    _, text, dropped = obslog.split(capture)
    return text.decode(errors="replace"), dropped


def text_of(capture: bytes) -> str:
    """The text of a console capture, whatever was dropped from it."""
    return split(capture)[0]


def whole_passes(lines):
    """The lines of every pass that has the next pass's first line after it."""
    starts = [i for i, line in enumerate(lines) if line.startswith("pass ")]
    return [lines[a + 1 : b] for a, b in itertools.pairwise(starts)]


def clean(report):
    opened, reports = report[: len(SESSION)], report[len(SESSION) :]
    return (
        len(report) == len(SESSION) + len(REPORTS)
        and all(line.startswith(name + " 0x") for line, name in zip(opened, SESSION, strict=True))
        and all(
            line.startswith(name + " = ") and line.endswith("  ok")
            for line, name in zip(reports, REPORTS, strict=True)
        )
    )


def judge(text, secs, shown=0, dropped=()):
    """Print the judgment of a reading's text; `dropped` are the records `split` dropped."""
    lines = text.splitlines()
    if shown:
        print("\n".join(lines[1 : 1 + shown]))  # the first line may be cut
    passes = whole_passes(lines)
    n_clean = sum(clean(p) for p in passes)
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
    with serial.Serial(console_port(), console_baud(), timeout=0.2) as s:
        s.reset_input_buffer()
        buf, end = bytearray(), time.time() + secs
        while time.time() < end:
            buf += s.read(4096)
    shown = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    text, dropped = split(bytes(buf))
    sys.exit(0 if judge(text, secs, shown, dropped) else 1)
