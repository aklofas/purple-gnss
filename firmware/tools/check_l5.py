"""Read one whole pass of the playback program from the Nucleo console and compare it with
build/expected_l5.json, or build/expected_e5a.json with --signal e5a (the two-band playback
program, playback_l5.c, register map 0x0500).

    check_l5.py --channels N --build-id HEX --options QUAD PRESCALER SSHIFT IOSPEED HEADER_ALT CLOCK MOVER

Exit status 0 when the pass came from the program, build and pilot signal the row asks for,
the image is the one asked for, both runs of the pass put the two signals on the slots the
image's channel count calls for and returned the model's dumps, and the end counters are
right. With --log FILE every pass of a saved row log is judged instead. A pass is read as
check.py reads one: strictly, and a line that cannot be read fails its own pass."""

import json
import sys

from check import arguments, pass_checks, pass_values, read, run
from paths import BUILD

PROGRAM = "nucleo-evn-playback-l5"


def parse(lines: list[str]) -> list[dict]:
    """The runs of a pass: each a dict of its own counters and, under "ch", of each channel's;
    "closed" when its `end run` line is there."""
    runs: list[dict] = []
    inside = False
    for item in read(lines)[0]:
        if item[0] == "run":
            runs.append({"ch": {}, "closed": False})
            inside = True
        elif item[0] == "end":
            if inside and item[1] == "end run":
                runs[-1]["closed"] = True
            inside = False
        elif not inside:
            continue
        elif item[0] == "dump":
            runs[-1]["ch"].setdefault(item[1], {"dumps": []})["dumps"].append(item[2])
        elif item[0] == "ch":
            runs[-1]["ch"].setdefault(item[1], {"dumps": []})[item[2]] = item[3]
        elif item[0] == "value":
            runs[-1][item[1]] = item[2]
    return runs


def plan(n_channels: int) -> list[dict[int, int]]:
    """Slot -> input of the two runs of a pass on an image of `n_channels` channels: C/A
    (input 0) and the pilot (input 1) on the first and last slot, then exchanged; one channel
    runs each signal alone."""
    last = n_channels - 1
    return [{0: 0}, {0: 1}] if n_channels == 1 else [{0: 0, last: 1}, {last: 0, 0: 1}]


def check(runs: list[dict], expected: dict, n_channels: int) -> list[tuple[str, bool, str]]:
    """(name, good, what was got and expected) for every check of a pass's runs."""
    want = {0: [tuple(d) for d in expected["ca_dumps"]], 1: [tuple(d) for d in expected["dumps"]]}
    n_code = {0: 32, 1: expected["n_code_words"]}
    code_len = {0: 1023, 1: 10230}
    out = []
    for r, (one, slots) in enumerate(zip(runs, plan(n_channels), strict=True)):
        checks = {
            "slots and their inputs, in order": (
                [(k, ch.get("INPUT")) for k, ch in one["ch"].items()], list(slots.items())),
            "closed by end run": (one["closed"], True),
            "PB_ADDR0 after the samples": (one.get("PB_ADDR0"), expected["n_sample_words"]),
            "PB_ADDR1 after the samples": (one.get("PB_ADDR1"), expected["n_sample_words"]),
            "SAMPLE_CNT_LO": (one.get("SAMPLE_CNT_LO"), expected["n_samples"]),
            "LINK_STATUS (rejected frames, overruns, underruns)": (one.get("LINK_STATUS"), 0),
            "LINK_STATUS2 (write frames whose last word did not land)": (one.get("LINK_STATUS2"), 0),
            "read frames that failed their check": (one.get("READ_FAILURES"), 0),
            "timeout": (one.get("TIMEOUT_PENDING"), None),
        }
        for k, ch in sorted(one["ch"].items()):
            i = ch.get("INPUT")
            if i not in want:
                checks[f"ch {k} input"] = (i, "0 or 1")
                continue
            name = f"ch {k} ({'pilot' if i else 'C/A'})"
            checks |= {
                f"{name} was programmed and enabled": (ch.get("SLOT"), 0),
                f"{name} CH_CODE_LEN": (ch.get("CH_CODE_LEN"), code_len[i]),
                f"{name} CODE_WR_ADDR after the data code": (ch.get("CODE_WR_ADDR"), 0x200 + n_code[i]),
                f"{name} DUMP_MISSED": (ch.get("DUMP_MISSED"), 0),
                f"{name} dumps the program had no room for": (ch.get("DUMPS_DROPPED"), 0),
                f"{name} dumps lost between two that were taken": (ch.get("DUMPS_LOST"), 0),
                f"{name} number of dumps": (len(ch["dumps"]), len(want[i])),
                f"{name} dumps equal the model's": (ch["dumps"], want[i]),
            }
        for name, (got, exp) in checks.items():
            good = got == exp
            shown = "" if "dumps equal" in name and good else f": {got}, expected {exp}"
            out.append((f"run {r} {name}", good, shown))
    return out


def check_pass(lines: list[str], expected: dict, n_channels: int, build_id: int, options: str,
               kind: str | None = None) -> bool:  # fmt: skip
    """Print every check of a pass's console lines against the model's `expected` and the row:
    an image of `n_channels` channels with `build_id`, built `kind` when that is on record,
    and the program's `options` line."""
    values = pass_values(lines)
    checks = pass_checks(lines, n_channels, build_id, options, kind) | {
        "the pilot's signal": ([l for l in lines if l.startswith("PILOT_SIGNAL ")],
                               [f"PILOT_SIGNAL {expected['signal']}"]),
        "the pilot's PRN": (values.get("PILOT_PRN"), expected["prn"]),
        "the C/A PRN": (values.get("CA_PRN"), expected["ca_prn"]),
    }
    ok = True
    for name, (got, exp) in checks.items():
        good = got == exp
        ok &= good
        print(f"{'ok  ' if good else 'FAIL'} {name}: {got}, expected {exp}")
    runs = parse(lines)
    if len(runs) != 2:
        print(f"FAIL: {len(runs)} runs in the pass, expected 2 (ID, VERSION or the image's kind wrong?)")
        return False
    for name, good, shown in check(runs, expected, n_channels):
        ok &= good
        print(f"{'ok  ' if good else 'FAIL'} {name}{shown}")
    print("PASS" if ok else "FAIL")
    return ok


def main(argv: list[str] | None = None) -> int:
    parser = arguments(__doc__)
    parser.add_argument("--signal", choices=("l5", "e5a"), default="l5",
                        help="the pilot signal the row asks for (default l5)")
    signal = parser.parse_known_args(argv)[0].signal
    expected = json.loads((BUILD / f"expected_{signal}.json").read_text())
    if expected["signal"] != signal.upper():
        raise SystemExit(f"build/expected_{signal}.json is for {expected['signal']}")
    return run(parser, PROGRAM,
               lambda args, lines, options: check_pass(lines, expected, args.channels, args.build_id, options, args.kind),
               argv)  # fmt: skip


if __name__ == "__main__":
    sys.exit(main())
