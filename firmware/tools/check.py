"""Read one whole pass of the playback program from the Nucleo console and compare it with
build/expected.json (step 5 of the EVN README's first test, on what the board printed in
steps 2 to 4; register map 0x0500 with checked frames).

    check.py --channels N --build-id HEX --options QUAD PRESCALER SSHIFT IOSPEED HEADER_ALT CLOCK MOVER

Exit status 0 when the pass came from the program and build the row asks for, the image is
the one asked for, slot 0 and the image's last slot ran and returned the model's dumps, and the
end counters are right. With --log FILE every pass of a saved row log is judged instead.
An image with the data code returns eight sums per dump, one built `ca` the first six;
--kind full|ca holds the pass to the kind of the image that was loaded.

A pass is read strictly: a word is 0x and eight digits, a value is named once where it
belongs, and a line that is none of the program's forms, a cut one among them, fails the
pass it is in and no other. In a log, a pass that another pass line cuts short is judged
as it stands, and fails.

Exit status 0 when every pass judged equals the model and 1 when one does not. From the
console, status 2 says that no whole pass could be read (nothing in twenty seconds, a port
that went away, a pass that another pass line cut short): such a run does not count."""

import argparse
import json
import re
import sys
import time
from pathlib import Path

from paths import BUILD, console_baud, console_port, named_baud

PROGRAM = "nucleo-evn-playback"
OPTIONS = ("QUAD", "PRESCALER", "SSHIFT", "IOSPEED", "HEADER_ALT", "CLOCK", "MOVER")
WORD = re.compile(r"0x[0-9A-F]{8}")
SUMS = {"full": 8, "ca": 6}  # sums per dump of an image's kind


def signed32(v: int) -> int:
    return v - (1 << 32) if v & (1 << 31) else v


class NoPass(Exception):
    """No whole pass could be read from the console."""


def word(text: str) -> int:
    """A word as the programs print it; ValueError for anything else, a word that lost a
    digit among them."""
    if not WORD.fullmatch(text):
        raise ValueError(text)
    return int(text, 16)


def read_pass(port: str, timeout: float = 20.0) -> list[str]:
    """The lines of the first pass that starts after the port opens, through its end pass.
    NoPass when none comes whole: nothing in time, a port that cannot be read, or a pass
    that another pass line cut short (the board started again, or lines were lost)."""
    import serial

    try:
        with serial.Serial(port, console_baud(), timeout=0.5) as s:
            s.reset_input_buffer()
            lines, inside, end = [], False, time.time() + timeout
            while time.time() < end:
                line = s.readline().decode(errors="replace").strip()
                if line.startswith("pass "):
                    if inside:
                        raise NoPass(f"the pass on {port} was cut short by another after {len(lines)} lines: "
                                     + "; ".join(lines[-3:]))  # fmt: skip
                    lines, inside = [line], True
                elif inside and line:
                    lines.append(line)
                    if line == "end pass":
                        return lines
    except OSError as e:  # pyserial's errors are OSErrors
        raise NoPass(f"{port} could not be read: {e}") from e
    raise NoPass(f"no whole pass on {port} in {timeout:.0f} s")


def log_passes(text: str) -> list[list[str]]:
    """The passes in a saved row log: the whole ones, and those another pass line cut short
    (the one the log's end cuts is none). The flash tool's color codes run into the first
    pass line, and the checker's own lines stand between the passes."""
    passes, cur = [], None
    for raw in re.sub(r"\x1b\[[0-9;]*m", "", text).splitlines():
        line = raw.strip()
        if line.startswith("pass "):
            if cur is not None:
                passes.append(cur)
            cur = [line]
        elif cur is not None and line:
            cur.append(line)
            if line == "end pass":
                passes.append(cur)
                cur = None
    return passes


def options_line(program: str, values) -> str:
    """The line a pass of `program` prints when built with these make options."""
    return f"OPTIONS {program} " + " ".join(f"{k} 0x{v:08X}" for k, v in zip(OPTIONS, values, strict=True))


def read(lines: list[str]) -> tuple[list[tuple], list[str]]:
    """A pass's lines taken apart, and the lines that could not be: ("value", name, word)
    for `NAME word`, ("ch", slot, name, word), ("dump", slot, (count, sum, ...)), and
    (first field, line) for the lines that order a pass (pass, run, end run, end pass) and
    for those with a check of their own (OPTIONS, PILOT_SIGNAL). A line of no such form is
    not read, nor is a value named a second time in its pass, or its run of a pass."""
    items, unread, seen, run = [], [], set(), 0
    for line in lines:
        f = line.split()
        item = None
        try:
            if line in ("run", "end run", "end pass") or f[0] == "OPTIONS":
                item = (f[0], line)
                run += f[0] == "run"
            elif f[0] == "pass" and len(f) == 2:
                item = ("pass", line, word(f[1]))
            elif f[0] == "PILOT_SIGNAL" and len(f) == 2:
                item = (f[0], line)
            elif f[0] == "ch" and len(f) in (4 + 6, 4 + 8) and f[2] == "dump":
                item = ("dump", int(f[1]), (word(f[3]), *(signed32(word(v)) for v in f[4:])))
            elif f[0] == "ch" and len(f) == 4 and f[2] != "dump":
                item = ("ch", int(f[1]), f[2], word(f[3]))
            elif len(f) == 2 and f[0] not in ("ch", "run", "end"):
                item = ("value", f[0], word(f[1]))
        except ValueError:
            item = None
        named = (run, *item[:-1]) if item and item[0] in ("ch", "value") else None
        if item is None or (named is not None and named in seen):
            unread.append(line)
        else:
            items.append(item)
            seen.add(named)
    return items, unread


def pass_values(lines: list[str]) -> dict[str, int]:
    """The `NAME word` lines of a pass, each name's first."""
    values = {}
    for item in read(lines)[0]:
        if item[0] == "value":
            values.setdefault(item[1], item[2])
    return values


def pass_checks(lines: list[str], n_channels: int, build_id: int, options: str, kind: str | None = None) -> dict:
    """What a pass must show whatever its channels returned: name -> (got, expected).
    `kind` is the kind of the image that was loaded, when that is on record."""
    values = pass_values(lines)
    whole = bool(lines) and lines[0].startswith("pass ") and lines[-1] == "end pass"
    named = [named_baud(l) for l in lines if l.startswith("OPTIONS ")]
    of_kind = {} if kind is None else {"N_SUMS of an image built " + kind: (values.get("N_SUMS"), SUMS[kind])}
    return of_kind | {
        "the pass is whole, from its pass line to end pass": (whole, True),
        "lines that are none of the program's, or name a value a second time": (read(lines)[1], []),
        "N_CHANNELS of the image asked for": (values.get("N_CHANNELS"), n_channels),
        "BUILD_ID of the image asked for": (values.get("BUILD_ID"), build_id),
        # anywhere in a line: a failure can be printed behind a name already on the console
        "reads and writes that returned a failure": ([l for l in lines if "_FAILED " in l], []),
        "the program and its make options": ([line for line, _ in named], [options]),
        "the console's rate the program was built with": (all(ours for _, ours in named), True),
        "read frames that failed their check in the whole pass": (values.get("PASS_READ_FAILURES"), 0),
        "a session was opened": ("SESSION" in values, True),
    }


def check(lines: list[str], expected: dict, n_channels: int, build_id: int, options: str,
          kind: str | None = None) -> bool:  # fmt: skip
    """Print every check of a pass's console lines against the model's `expected` and the row:
    an image of `n_channels` channels with `build_id`, built `kind` when that is on record,
    and the program's `options` line."""
    channels: dict[int, dict] = {}
    for item in read(lines)[0]:
        if item[0] == "dump":
            channels.setdefault(item[1], {"dumps": []})["dumps"].append(item[2])
        elif item[0] == "ch":
            channels.setdefault(item[1], {"dumps": []})[item[2]] = item[3]
    n_sums = pass_values(lines).get("N_SUMS")
    slots = [0, n_channels - 1][: min(n_channels, 2)]
    checks = pass_checks(lines, n_channels, build_id, options, kind) | {
        "N_SUMS": (n_sums in (6, 8), True),
        "the slots that ran, in order": (list(channels), slots),
    }
    ok = True
    for name, (got, exp) in checks.items():
        good = got == exp
        ok &= good
        print(f"{'ok  ' if good else 'FAIL'} {name}: {got}, expected {exp}")
    if n_sums not in (6, 8):
        print("FAIL")
        return False
    want = [tuple(d[: 1 + n_sums]) for d in expected["dumps"]]
    # the write address after the last code word: in the data code's memory in an image that
    # has one, behind the code's 32 words in an image built ca
    last_addr = 0x200 + 32 if n_sums == 8 else 32
    for k, ch in sorted(channels.items()):
        checks = {
            "the slot was programmed and enabled": (ch.get("SLOT"), 0),
            "CH_CODE_LEN": (ch.get("CH_CODE_LEN"), 1023),
            "CODE_WR_ADDR after the last code word": (ch.get("CODE_WR_ADDR"), last_addr),
            "PB_ADDR after the samples": (ch.get("PB_ADDR"), expected["n_sample_words"]),
            "DUMP_MISSED": (ch.get("DUMP_MISSED"), 0),
            "SAMPLE_CNT_LO": (ch.get("SAMPLE_CNT_LO"), expected["n_samples"]),
            "dumps the program had no room for": (ch.get("DUMPS_DROPPED"), 0),
            "dumps lost between two that were taken": (ch.get("DUMPS_LOST"), 0),
            "LINK_STATUS (rejected frames, overruns, underruns)": (ch.get("LINK_STATUS"), 0),
            "LINK_STATUS2 (write frames whose last word did not land)": (ch.get("LINK_STATUS2"), 0),
            "read frames that failed their check": (ch.get("READ_FAILURES"), 0),
            "timeout": (ch.get("TIMEOUT_PENDING"), None),
            "number of dumps": (len(ch["dumps"]), len(want)),
            "dumps equal the model's": (ch["dumps"], want),
        }
        for name, (got, exp) in checks.items():
            good = got == exp
            ok &= good
            shown = "" if name.startswith("dumps equal") and good else f": {got}, expected {exp}"
            print(f"ch {k} {'ok  ' if good else 'FAIL'} {name}{shown}")
    print("PASS" if ok else "FAIL")
    return ok


def arguments(description: str) -> argparse.ArgumentParser:
    """The command line both checkers take: the row asked for, and where its passes are."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--channels", type=int, required=True, choices=range(1, 33), metavar="N",
                   help="N_CHANNELS of the image the row asks for")
    p.add_argument("--build-id", type=lambda s: int(s, 16), required=True, metavar="HEX",
                   help="BUILD_ID of that image (its report.txt has it)")
    p.add_argument("--options", type=int, nargs=len(OPTIONS), required=True, metavar=OPTIONS,
                   help="the make options the row asks for")
    p.add_argument("--kind", choices=tuple(SUMS), help="the kind of that image: full, or built ca (its record has it)")
    p.add_argument("--log", type=Path, help="judge every pass of this saved row log, not one from the console")
    p.add_argument("--passes", type=int, metavar="N",
                   help="with --log: the number of passes the row asked for, at least 1 (default: at least one)")
    p.add_argument("--port", help="the console's serial port (default: PORT, or the one ST-LINK)")
    return p


def run(parser: argparse.ArgumentParser, program: str, judge, argv: list[str] | None = None) -> int:
    """The exit status of a checker: `judge(lines, options)` on one pass from the console, or
    on every pass of a saved log, which must hold as many passes as were asked for, each
    whole."""
    args = parser.parse_args(argv)
    if args.log is None and args.passes is not None:
        parser.error("--passes goes with --log")
    if args.passes is not None and args.passes < 1:
        parser.error("--passes is at least 1: a log without a pass shows nothing")
    options = options_line(program, args.options)
    if args.log is None:
        try:
            lines = read_pass(args.port or console_port())
        except NoPass as e:
            print(f"NO PASS READ ({e})")
            return 2
        print("\n".join(lines))
        return 0 if judge(args, lines, options) else 1
    passes = log_passes(args.log.read_text(errors="replace"))
    good = sum([judge(args, lines, options) for lines in passes])
    asked = "at least 1" if args.passes is None else str(args.passes)
    print(f"{args.log}: {good} of {len(passes)} passes equal the model, {asked} asked for")
    enough = len(passes) >= 1 if args.passes is None else len(passes) == args.passes
    return 0 if enough and good == len(passes) else 1


def main(argv: list[str] | None = None) -> int:
    parser = arguments(__doc__)
    parser.parse_args(argv)  # a row that cannot be asked for is refused before the model's dumps are read
    expected = json.loads((BUILD / "expected.json").read_text())
    return run(parser, PROGRAM,
               lambda args, lines, options: check(lines, expected, args.channels, args.build_id, options, args.kind),
               argv)  # fmt: skip


if __name__ == "__main__":
    sys.exit(main())
