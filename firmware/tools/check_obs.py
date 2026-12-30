"""Hold the records on a console of the service program to the model's log.

    check_obs.py CONSOLE --log build/session_<hz>.olog

A service program built with the observation chain runs the core's decode, observations,
fix and log on an excerpt of a recorded session and sends the log's records on its
console, between its lines. gen_session.py wrote, beside the excerpt, the log the model
gives of it. The records of the console's last whole run, from the program's OPTIONS line
to its END line, are held to that log in order:

- an epoch's fields and each observation's flags, causes, pseudorange and phase bit for
  bit, its Doppler and C/N0 within 1e-6 Hz and dB;
- a fix's time, status and satellites as they are, its position within 1 mm, its clocks
  within 3 mm, its velocity and drift within 1 mm/s (the processor's C library is not the
  host's);
- every other record byte for byte.

The excerpt starts over at its end, so the log may repeat, each time from its header. The
program's O lines count the records it queued and those its console had no room for: a
record the capture does not have is allowed where the program dropped some, and both
counts are printed. Without a dropped record every record must be the log's next one.

Prints what was compared and one last line: EQUAL, DIFFERS with the first record that is
not the log's, or NOTHING TO COMPARE. Exit status 0, 1, 2.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

import check_service
from fpgamodel import obslog

DOPPLER_HZ = CN0_DB = 1e-6
POSITION_M, CLOCK_M, VELOCITY_M_S = 1e-3, 3e-3, 1e-3
KINDS = {
    obslog.REC_HEADER: "a header",
    obslog.REC_EPOCH: "an epoch",
    obslog.REC_BLOCK: "a block",
    obslog.REC_FIX: "a fix",
    obslog.REC_EVENT: "an event",
}
O = ("second", "dumps", "sets", "epochs", "fixes", "records", "dropped", "restarts", "lost", "late")


def last_run(capture: bytes) -> bytes | None:
    """The bytes of the last whole run in a capture: from the last OPTIONS line of the
    program that an END line follows, with no other OPTIONS line between them, through
    that END line. None when there is none."""
    mark = b"OPTIONS " + check_service.PROGRAM.encode() + b" "
    stop = len(capture)
    while (start := capture.rfind(mark, 0, stop)) >= 0:
        end = capture.find(b"\nEND ", start, stop)
        line_end = capture.find(b"\n", end + 1, stop) if end >= 0 else -1
        if line_end >= 0:
            return capture[start : line_end + 1]
        stop = start
    return None


def _apart(a, b) -> np.ndarray:
    """How far apart the doubles of two fields are, one by one: 0 for the same bits,
    whatever they are, and infinity where only one is a number."""
    a, b = np.atleast_1d(a), np.atleast_1d(b)
    with np.errstate(invalid="ignore"):
        d = np.abs(a - b)
    d[np.isnan(d)] = np.inf
    d[a.view("<u8") == b.view("<u8")] = 0.0
    return d


def apart(kind: int, got: bytes, want: bytes) -> dict[str, float] | None:
    """What a record differs by from the log's where a difference is allowed, by the name
    of each such thing; None for a record that is not the log's."""
    if kind == obslog.REC_EPOCH:
        if len(got) != len(want):
            return None
        dtype = obslog.epoch_dtype(
            (len(want) - obslog.EPOCH.itemsize) // obslog.OBSERVATION.itemsize
        )
        g, w = np.frombuffer(got, dtype)[0], np.frombuffer(want, dtype)[0]
        held = [name for name in obslog.OBSERVATION.names if name not in ("doppler", "cn0")]
        if any(g[name] != w[name] for name in obslog.EPOCH.names):
            return None
        if any(g["obs"][name].tobytes() != w["obs"][name].tobytes() for name in held):
            return None
        d = {
            name: float(_apart(g["obs"][name], w["obs"][name]).max(initial=0.0))
            for name in ("doppler", "cn0")
        }
        return d if d["doppler"] <= DOPPLER_HZ and d["cn0"] <= CN0_DB else None
    if kind == obslog.REC_FIX:
        if len(got) != len(want):
            return None
        g, w = np.frombuffer(got, obslog.FIX)[0], np.frombuffer(want, obslog.FIX)[0]
        if any(g[name].tobytes() != w[name].tobytes() for name in ("ms", "week", "status", "used")):
            return None
        d = {
            name: float(np.sqrt((_apart(g[name], w[name]) ** 2).sum()))
            for name in ("position", "velocity")
        }
        d |= {name: float(_apart(g[name], w[name]).max()) for name in ("clock", "drift")}
        limits = {
            "position": POSITION_M,
            "clock": CLOCK_M,
            "velocity": VELOCITY_M_S,
            "drift": VELOCITY_M_S,
        }
        return d if all(d[name] <= limits[name] for name in d) else None
    return {} if got == want else None


def counts(text: str) -> dict[str, int] | None:
    """The program's last O line by its fields' names; None without one."""
    last = None
    for line in text.splitlines():
        if line.startswith("O "):
            try:
                last = check_service.fields(line)[1]
            except check_service.NoVerdict:
                continue
    return dict(zip(O, last, strict=True)) if last else None


def judge(capture: bytes, log: bytes) -> tuple[int, list[str]]:
    """The exit status and the lines to print, the verdict last."""
    reference = [(kind, payload) for _, kind, payload in obslog.split(log)[0]]
    if not reference or reference[0][0] != obslog.REC_HEADER:
        return 2, ["NOTHING TO COMPARE (the reference is no log)"]
    run = last_run(capture)
    if run is None:
        return 2, ["NOTHING TO COMPARE (no whole run of the service program in the capture)"]
    frames, text, damaged = obslog.split(run)
    told = counts(text.decode(errors="replace"))
    if told is None:
        return 2, ["NOTHING TO COMPARE (the run has no line of the observation chain)"]
    if not frames:
        return 2, ["NOTHING TO COMPARE (the run has no record)"]
    lines, n = [], len(reference)
    worst = dict.fromkeys(("doppler", "cn0", "position", "clock", "velocity", "drift"), 0.0)
    at = equal = missing = counted = 0  # `at` counts the log's records through its repeats
    verdict = None
    for i, (offset, kind, payload) in enumerate(frames):
        for skipped in range(n if told["dropped"] else 1):
            want_kind, want = reference[(at + skipped) % n]
            d = apart(kind, payload, want) if kind == want_kind else None
            if d is not None:
                break
        else:
            verdict = (f"DIFFERS (record {i} of the run, {KINDS[kind]} at byte {offset}, is not record "
                       f"{at % n} of the log, {KINDS[reference[at % n][0]]})")  # fmt: skip
            break
        at += skipped + 1
        missing += skipped
        if i < told["records"]:  # queued before the program's last count of the dropped
            counted += skipped
        equal += 1
        for name, value in d.items():
            worst[name] = max(worst[name], value)
    lines.append(
        f"{equal} records of the run are the log's, which has {n}; the log began {-(-at // n)} times"
    )
    lines.append(f"the program queued {told['records']} records and dropped {told['dropped']}; "
                 f"the capture is without {missing} of the log's between its own")  # fmt: skip
    lines.append(
        "largest differences: " + ", ".join(f"{name} {value:.3g}" for name, value in worst.items())
    )
    if told["lost"] or told["late"]:
        lines.append(f"the chain was told of {told['lost']} lost dumps and {told['late']} late commits: "
                     "its records are then another log's")  # fmt: skip
    if verdict is None and damaged:
        verdict = f"DIFFERS ({len(damaged)} records damaged on the way, the first at byte {damaged[0][0]})"
    if verdict is None and counted > told["dropped"]:
        verdict = (f"DIFFERS (the capture is without {counted} of the log's records between those the "
                   f"program had counted, and it counted {told['dropped']} dropped)")  # fmt: skip
    if verdict is None and len(frames) < told["records"]:
        verdict = f"DIFFERS (the program queued {told['records']} records and the capture holds {len(frames)})"
    return (0, [*lines, "EQUAL"]) if verdict is None else (1, [*lines, verdict])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("console", type=Path, metavar="CONSOLE", help="the saved console of one run")
    p.add_argument("--log", type=Path, required=True, help="the model's log of the excerpt")
    args = p.parse_args(argv)
    status, lines = judge(args.console.read_bytes(), args.log.read_bytes())
    print("\n".join(lines))
    return status


if __name__ == "__main__":
    sys.exit(main())
