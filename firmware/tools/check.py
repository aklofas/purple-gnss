"""Read one whole pass of the playback program from the Nucleo console and compare it with
build/expected.json (steps 4 and 5 of the EVN README's first test, register map 0x0500
with checked frames).

    check.py --channels N --build-id HEX --options QUAD PRESCALER SSHIFT IOSPEED HEADER_ALT CLOCK MOVER

Exit status 0 when the pass came from the program and build the row asks for, the image is
the one asked for, slot 0 and the image's last slot ran and returned the model's dumps, and the
end counters are right. With --log FILE every pass of a saved row log is judged instead.
An image with the data code returns eight sums per dump, one built `ca` the first six."""

import argparse
import json
import re
import sys
import time
from pathlib import Path

from paths import BUILD, console_port

PROGRAM = "nucleo-evn-playback"
OPTIONS = ("QUAD", "PRESCALER", "SSHIFT", "IOSPEED", "HEADER_ALT", "CLOCK", "MOVER")


def signed32(v: int) -> int:
    return v - (1 << 32) if v & (1 << 31) else v


def read_pass(port: str, timeout: float = 20.0) -> list[str]:
    """The lines of the first pass that starts after the port opens."""
    import serial

    with serial.Serial(port, 115200, timeout=0.5) as s:
        s.reset_input_buffer()
        lines, inside, end = [], False, time.time() + timeout
        while time.time() < end:
            line = s.readline().decode(errors="replace").strip()
            if line.startswith("pass "):
                lines, inside = [line], True
            elif inside and line:
                lines.append(line)
                if line == "end pass":
                    return lines
    raise SystemExit(f"no whole pass on {port} in {timeout:.0f} s")


def log_passes(text: str) -> list[list[str]]:
    """The whole passes in a saved row log. The flash tool's color codes run into the first
    pass line, and the checker's own lines stand between the passes."""
    passes, cur = [], None
    for raw in re.sub(r"\x1b\[[0-9;]*m", "", text).splitlines():
        line = raw.strip()
        if line.startswith("pass "):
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


def pass_values(lines: list[str]) -> dict[str, int]:
    """The `NAME value` lines of a pass."""
    values = {}
    for line in lines:
        f = line.split()
        if len(f) == 2:
            try:
                values[f[0]] = int(f[1], 16)
            except ValueError:
                pass
    return values


def pass_checks(lines: list[str], n_channels: int, build_id: int, options: str | None) -> dict:
    """What a pass must show whatever its channels returned: name -> (got, expected)."""
    values = pass_values(lines)
    whole = bool(lines) and lines[0].startswith("pass ") and lines[-1] == "end pass"
    checks = {
        "the pass is whole, from its pass line to end pass": (whole, True),
        "N_CHANNELS of the image asked for": (values.get("N_CHANNELS"), n_channels),
        "BUILD_ID of the image asked for": (values.get("BUILD_ID"), build_id),
        # anywhere in a line: a failure can be printed behind a name already on the console
        "reads and writes that returned a failure": ([l for l in lines if "_FAILED " in l], []),
    }
    if options is not None:
        checks |= {
            "the program and its make options": ([l for l in lines if l.startswith("OPTIONS ")], [options]),
            "read frames that failed their check in the whole pass": (values.get("PASS_READ_FAILURES"), 0),
            "a session was opened": ("SESSION" in values, True),
        }
    return checks


def check(lines: list[str], expected: dict, n_channels: int, build_id: int, options: str | None) -> bool:
    """Print every check of a pass's console lines against the model's `expected` and the row:
    an image of `n_channels` channels with `build_id`, the program's `options` line (None for
    a log saved before a pass printed that line and its own count of failed reads: neither is
    asked for)."""
    channels: dict[int, dict] = {}
    for line in lines:
        f = line.split()
        if f[0] != "ch":
            continue
        ch = channels.setdefault(int(f[1]), {"dumps": []})
        if f[2] == "dump":
            ch["dumps"].append((int(f[3], 16), *(signed32(int(v, 16)) for v in f[4:])))
        else:
            ch[f[2]] = int(f[3], 16)
    n_sums = pass_values(lines).get("N_SUMS")
    slots = [0, n_channels - 1][: min(n_channels, 2)]
    checks = pass_checks(lines, n_channels, build_id, options) | {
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
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--options", type=int, nargs=len(OPTIONS), metavar=OPTIONS, help="the make options the row asks for")
    g.add_argument("--archived", action="store_true",
                   help="with --log: the log is from before a pass printed its OPTIONS and "
                        "PASS_READ_FAILURES lines, and neither is asked for")
    p.add_argument("--log", type=Path, help="judge every pass of this saved row log, not one from the console")
    p.add_argument("--passes", type=int, metavar="N",
                   help="with --log: the number of passes the row asked for (default: at least one)")
    p.add_argument("--port", help="the console's serial port (default: PORT, or the one ST-LINK)")
    return p


def run(parser: argparse.ArgumentParser, program: str, judge) -> int:
    """The exit status of a checker: `judge(lines, options)` on one pass from the console, or
    on every pass of a saved log, which must hold as many whole passes as were asked for."""
    args = parser.parse_args()
    if args.log is None and (args.archived or args.passes is not None):
        parser.error("--archived and --passes go with --log")
    options = None if args.archived else options_line(program, args.options)
    if args.log is None:
        lines = read_pass(args.port or console_port())
        print("\n".join(lines))
        return 0 if judge(args, lines, options) else 1
    passes = log_passes(args.log.read_text(errors="replace"))
    good = sum([judge(args, lines, options) for lines in passes])
    asked = "at least 1" if args.passes is None else str(args.passes)
    print(f"{args.log}: {good} of {len(passes)} whole passes equal the model, {asked} asked for")
    enough = len(passes) >= 1 if args.passes is None else len(passes) == args.passes
    return 0 if enough and good == len(passes) else 1


def main() -> int:
    expected = json.loads((BUILD / "expected.json").read_text())
    return run(arguments(__doc__), PROGRAM,
               lambda args, lines, options: check(lines, expected, args.channels, args.build_id, options))


if __name__ == "__main__":
    sys.exit(main())
