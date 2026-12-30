"""Hold the records on a console of the service program to the model's log.

    check_obs.py CONSOLE --log build/session_<hz>.olog

A service program built with the observation chain runs the core's decode, observations,
fix and log on an excerpt of a recorded session and sends the log's records on its
console, between its lines. gen_session.py wrote, beside the excerpt, the log the model
gives of it. The records of the run check_service.py judges, the first after the program's
last banner, from its OPTIONS line to its END line, are held to that log in order:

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

Records that are the log's as far as they go are not enough: the run must have gone on
as the program's O line of each second says it did. The chain was given dumps in every
second (a chain that waits for a set that does not come takes no more of them);
the records begin the log once more than the program counts the excerpt started over (as
often as it counts when records were dropped); the capture holds the epochs the program
counts, less those dropped; and at least one record is an epoch, without which there is
NOTHING TO COMPARE, as with an O line that is torn, missing or twice in a second.

Prints what was compared and one last line: EQUAL with the number of records and how
often the log began, DIFFERS with the first record that is not the log's or the count
that falls short, or NOTHING TO COMPARE. When the chain was told of lost dumps or late
commits the last line says so: its records are then another log's, whatever the
comparison gave. Exit status 0, 1, 2; what keeps the checker from comparing, a file it
cannot read among them, is NOTHING TO COMPARE with the error, the traceback on the error
output.
"""

import argparse
import itertools
import sys
import traceback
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


def counts(lines: list[str]) -> list[dict[str, int]]:
    """The program's O line of each second of a run, by its fields' names, in the seconds'
    order. NoVerdict for a torn line, a second without its line or with two, and counts
    that went back."""
    seconds = check_service.fields(lines[-1])[1][0]  # the END line
    told = {}
    for line in lines:
        if line.split()[0] == "O":
            values = dict(zip(O, check_service.fields(line)[1], strict=True))
            check_service.once(told, values["second"], values, line)
    if not told:
        raise check_service.NoVerdict("the run has no line of the observation chain")
    if set(told) != set(range(1, seconds + 1)):
        raise check_service.NoVerdict("a line of the observation chain is missing, or one of a second the run does not have")
    told = [told[second] for second in range(1, seconds + 1)]
    for a, b in itertools.pairwise(told):
        if any(b[name] < a[name] for name in O):
            raise check_service.NoVerdict(f"the observation chain: a count that went back in second {b['second']}")
    return told


def judge(capture: bytes, log: bytes) -> tuple[int, list[str]]:
    """The exit status and the lines to print, the verdict last."""
    reference = [(kind, payload) for _, kind, payload in obslog.split(log)[0]]
    if not reference or reference[0][0] != obslog.REC_HEADER:
        return 2, ["NOTHING TO COMPARE (the reference is no log)"]
    try:
        run = check_service.find_run(capture)
    except check_service.NoVerdict as e:
        return 2, [f"NOTHING TO COMPARE ({e})"]
    frames, text, damaged = obslog.split(run.capture)
    broken = (f"DIFFERS ({len(damaged)} records damaged on the way, the first at byte {run.start + damaged[0][0]})"
              if damaged else None)  # fmt: skip
    try:
        by_second = counts(check_service.text_lines(text.decode(errors="replace")))
    except check_service.NoVerdict as e:
        # with a damaged record the lines up to the next whole one are gone as well
        return (1, [*run.others, broken]) if damaged else (2, [f"NOTHING TO COMPARE ({e})"])
    told = by_second[-1]
    if not frames:
        return 2, ["NOTHING TO COMPARE (the run has no record)"]
    lines, n = [*run.others], len(reference)
    worst = dict.fromkeys(("doppler", "cn0", "position", "clock", "velocity", "drift"), 0.0)
    at = equal = missing = counted = epochs = 0  # `at` counts the log's records through its repeats
    verdict = None
    for i, (offset, kind, payload) in enumerate(frames):
        for skipped in range(n if told["dropped"] else 1):
            want_kind, want = reference[(at + skipped) % n]
            d = apart(kind, payload, want) if kind == want_kind else None
            if d is not None:
                break
        else:
            verdict = (f"DIFFERS (record {i} of the run, {KINDS[kind]} at byte {run.start + offset}, is not record "
                       f"{at % n} of the log, {KINDS[reference[at % n][0]]})")  # fmt: skip
            break
        at += skipped + 1
        missing += skipped
        if i < told["records"]:  # queued before the program's last count of the dropped
            counted += skipped
        equal += 1
        epochs += kind == obslog.REC_EPOCH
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
    began = -(-at // n)
    caveat = ""
    if told["lost"] or told["late"]:
        caveat = (f"; the chain was told of {told['lost']} lost dumps and {told['late']} late commits: "
                  "its records are then another log's")  # fmt: skip
    if verdict is None and damaged:
        verdict = broken
    if verdict is None and counted > told["dropped"]:
        verdict = (f"DIFFERS (the capture is without {counted} of the log's records between those the "
                   f"program had counted, and it counted {told['dropped']} dropped)")  # fmt: skip
    if verdict is None and len(frames) < told["records"]:
        verdict = f"DIFFERS (the program queued {told['records']} records and the capture holds {len(frames)})"
    # the records are the log's as far as they go: did the run go as far as it says?
    still = next((b["second"] for a, b in itertools.pairwise([dict.fromkeys(O, 0), *by_second])
                  if b["dumps"] == a["dumps"]), None)  # fmt: skip
    if verdict is None and still is not None:
        verdict = f"DIFFERS (the chain was given no dump in second {still})"
    if verdict is None and began < told["restarts"] + (0 if told["dropped"] else 1):
        verdict = (f"DIFFERS (the program started the excerpt over {told['restarts']} times and "
                   f"the capture's records begin the log {began} times)")  # fmt: skip
    if verdict is None and epochs + told["dropped"] < told["epochs"]:
        verdict = (f"DIFFERS (the program formed {told['epochs']} epochs and dropped {told['dropped']} "
                   f"records, and the capture holds {epochs} epochs)")  # fmt: skip
    if verdict is not None:
        return 1, [*lines, verdict + caveat]
    if not epochs:
        return 2, [*lines, f"NOTHING TO COMPARE (none of the run's {equal} records is an epoch)"]
    return 0, [*lines, f"EQUAL ({equal} records, the log began {began} times{caveat})"]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("console", type=Path, metavar="CONSOLE", help="the saved console of one run")
    p.add_argument("--log", type=Path, required=True, help="the model's log of the excerpt")
    args = p.parse_args(argv)
    try:
        status, lines = judge(args.console.read_bytes(), args.log.read_bytes())
    except Exception as e:  # noqa: BLE001  a checker that fell over has compared nothing
        traceback.print_exc()
        status, lines = 2, [f"NOTHING TO COMPARE (the checker could not judge: {type(e).__name__}: {e})"]
    print("\n".join(lines))
    return status


if __name__ == "__main__":
    sys.exit(main())
