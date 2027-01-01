"""Judge a console log of the service program against the model.

    check_service.py LOG --options QUAD PRESCALER SSHIFT IOSPEED HEADER_ALT CLOCK MOVER KERNEL
                     [--seconds N] [--set 0|1] [--bulk 0|1] [--standin 0|1] [--loops 0|1]
                     [--build-id HEX] [--channels N] [--slots FILE] [--cache DIR]

The program commits a step pair after every dump that is a function of the slot and the
dump's count, so the model, replayed on the pins' constant samples with the same schedule,
gives every dump the board must return. The console carries a CRC-32 over each slot's dumps
(zlib's, over the count and the eight sums of each, high byte first) once a second, and a
K line with the count and the CRC at a slot's first mark: the dump after which a commit was
not shown to be in time, or the last one before a dump was lost.

A run HOLDS when every slot's CRC equals the model's in every second and nothing went wrong:
no mark, no lost dump, no second without a dump of a slot, no overload, the link counters
and the failed reads at zero, no failed request, and with the set read a measurement set
in every second (the program prints an M line for every slot of each set it reads, each
held to the model's latch; a set without the line of every slot is a torn record and gets
no verdict). A program built with the tracking loops
prints an X line a second (the time in the loops' updates and in the longest one, the
updates, and since the setup the updates whose words were compared, those that differed,
the excerpts started over, the most windows without power; what the loops were told) and a
W line for a slot's first update whose words were not its excerpt's: such a run holds only
when no word differed, and its X lines must count every dump handed out, each compared
while no dump was lost; after lost dumps no fewer than the excerpt's length allows, which
the SERVICE line names (a console from before it did is judged without that bound, and the
verdict says so). A slot that was marked is compared through its mark and left out from there
on, and the run DOES NOT HOLD. A CRC or a latch that differs from the model's with no mark
before it on that slot is an UNMARKED MISMATCH. A log that is not one whole run of the row
asked for, line for line, gets NO VERDICT, and so does a run with a damaged record of the
receiver's log in it (the lines up to the next whole record went with it), a run whose
counts or latches lie past what its seconds can hold (the model is not replayed there),
and anything that keeps the checker from judging, a file it cannot read among them: the
last line then names the error, and the traceback goes to the error output. Exit status 0
holds, 1 does not hold, 2 an unmarked mismatch or no verdict.

The run judged is the first one after the program's last banner in the log, from its
OPTIONS line to its END line: a board's record begins with what was sent before it was
opened and with a run that the restart cut short, the restart prints the banner, and the
record ends inside the next run. A log without the banner, or whose first run after it
ended in a failure or has no END line, gets NO VERDICT with the line the run ended on.
Any other run of the log that ended, whole or failed, is named in a line of its own and is
not judged. check_obs.py takes the same run.
The model's streams are kept under --cache (default build/service_cache) by the slot's
parameters and a digest of the model's sources, so a changed model replays; a kept file
that does not load is made again. The slots are gen_service.py's (default
build/service_slots.json).
"""

import argparse
import collections
import copy
import dataclasses
import functools
import hashlib
import inspect
import itertools
import json
import re
import struct
import sys
import traceback
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import console
import fpgamodel
import schedule
from fpgamodel.channel import Channel
from paths import BUILD, named_baud

PROGRAM = "nucleo-evn-service"
OPTIONS = ("QUAD", "PRESCALER", "SSHIFT", "IOSPEED", "HEADER_ALT", "CLOCK", "MOVER", "KERNEL")
# a line's fields after its first: a name the program prints, or None for a word
W = None
FORMS = {
    "SERVICE": ("period", W, "seconds", W, "set", W, "bulk", W, "standin", W, "loops", W)
    + ("slots", W, "build", W, "channels", W, "excerpt", W),
    "C": (W,) * 5,  # slot, CH_START_SAMPLE low and high, code length, input
    "S": (W,) * 6,  # second, slot, count, CRC, dumps lost, marks
    "K": (W,) * 3,  # slot, count, CRC
    # ... and the measurement sets read in the second past the eight it prints
    "T": (W, "lat", W, W, W, W, "pass", W, "link", W, "busy", W, "standin", W, "over", W, "tpms", W)
    + ("unprinted", W),
    "L": (W,) * 10,  # second, LINK_STATUS, LINK_STATUS2, failed reads, repeats, torn, seen, ...
    "M": (W,) * 9,  # second, MEAS_SEQ, slot, the four latch words, MEAS_SAMPLE low and high
    "Q": (W,) * 4,  # second, requests done, failed, ended by a moved counter
    "X": (W,) * 9,  # second, ticks, longest, updates, compared, differences, restarts, no power, told
    "W": (W,) * 7,  # slot, count, the excerpt's dump, the loop's two words, the excerpt's
    # the observation chain since the setup: second, dumps, sets, epochs, fixes, records
    # queued and dropped, excerpts started over, lost dumps told and results given with a
    # late commit's flag
    "O": (W,) * 10,
    # second, then ticks, count and longest of a decode, a slot's rules, an epoch, a fix
    "OT": (W,) * 13,
    # second, the real sets read in it, and of their lateness (the dumps handed out past
    # the one under way at the strobe, in the latest slot) the sum, the least and the most
    "OS": (W,) * 5,
    # under the kernel, before END: the least the stacks of the link's, the traffic's, the
    # chain's and the report's task have had free, in words (0: no such task)
    "H": (W,) * 4,
    "END": (W,),
}
WORD = re.compile(r"0x[0-9A-F]{8}")
# more samples a second than a sample clock of the core gives: what a run's seconds can
# hold at this rate bounds its counts and latches before the model is replayed to them
RATE_CEILING = 50_000_000


# the lines a run ends with when it does not reach its END line
FAILURES = ("OPEN_FAILED", "REFUSED", "SETUP_FAILED", "SLOT_FAILED", "RATIO_FAILED", "KERNEL_FAILED", "CLOCK_FAILED",
            "FAULT", "SESSION_OVER", "SET_FAILED")  # fmt: skip
BANNER = f"{PROGRAM}: ".encode()
MARK = f"OPTIONS {PROGRAM} ".encode()
END = re.compile(rb"END 0x[0-9A-F]{8}\r?\n")
# of these, the lines of a program that stopped for good: after a run that held they say
# that the row's program did not go on as a program that holds does
STOPPED = ("FAULT", "KERNEL_FAILED")
PRINTED = re.compile(b"|".join([b"SERVICE period ", b"END 0x", *(name.encode() + b" " for name in FAILURES)]))


class NoVerdict(Exception):
    pass


@dataclasses.dataclass(frozen=True)
class Run:
    """The run a capture is judged by: its bytes from the OPTIONS line through the END
    line, a line for the other runs of the capture that ended, where in the capture the
    run begins, how many runs after it lost their session, and the lines of a program
    that stopped (STOPPED) that the capture has after the run's END line."""

    capture: bytes
    others: list[str]
    start: int = 0
    sessions_lost: int = 0
    stopped: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class Row:
    """What the row asked for; None for what it does not name."""

    options: tuple[int, ...] | str  # the make options, or the OPTIONS line itself
    seconds: int | None = None
    set_read: int | None = None
    bulk: int | None = None
    standin: int | None = None
    build_id: int | None = None
    channels: int | None = None
    loops: int | None = None


@dataclasses.dataclass(frozen=True)
class Verdict:
    holds: bool
    unmarked_mismatch: bool
    no_verdict: bool
    reasons: list[str]
    others: list[str] = dataclasses.field(default_factory=list)  # the capture's other runs
    figures: list[str] = dataclasses.field(default_factory=list)  # of the run, no part of the verdict

    @property
    def status(self) -> int:
        return 2 if self.unmarked_mismatch or self.no_verdict else 0 if self.holds else 1

    def line(self) -> str:
        name = ("NO VERDICT" if self.no_verdict else "UNMARKED MISMATCH" if self.unmarked_mismatch
                else "HOLDS" if self.holds else "DOES NOT HOLD")  # fmt: skip
        return " ".join([name, "; ".join(self.reasons)]).strip()


def options_line(values) -> str:
    """The line the program prints first when built with these make options."""
    return f"OPTIONS {PROGRAM} " + " ".join(f"{k} 0x{v:08X}" for k, v in zip(OPTIONS, values, strict=True))


def read_slots(path: Path) -> tuple[int, list[schedule.Slot]]:
    """The code period and the slots gen_service.py wrote."""
    d = json.loads(Path(path).read_text())
    slots = [schedule.Slot(**(s | {"code": tuple(s["code"]), "data": tuple(s["data"])})) for s in d["slots"]]
    return d["period_samples"], slots


# ---- the model ----


def replay(slot: schedule.Slot, n_dumps: int, offsets=()) -> tuple[list[int], list[tuple]]:
    """The slot's channel on the constant sample code 0, a pair of the schedule set after
    every dump: the CRC after each of its first n_dumps dumps, and for each of `offsets` the
    words a measurement strobe latches after that many of the slot's samples."""
    ch = Channel(np.array(slot.code, dtype=np.uint64), code_len=slot.code_len,
                 data_bits=np.array(slot.data, dtype=np.uint64))  # fmt: skip
    ch.sample_iq = bool(slot.input)
    ch.set_steps(slot.carr0, slot.code0)
    ch.set_phase(slot.carr_phase, slot.code_frac, slot.code_chip)
    ch.enabled = True
    zeros = np.zeros(schedule.period_samples(slot.code_len, slot.code0) + 64, dtype=np.int64)
    todo, latches, crcs, crc = sorted(set(offsets)), {}, [], 0
    while len(crcs) < n_dumps or todo:
        before = copy.deepcopy(ch) if todo and todo[0] - ch.sample_count <= len(zeros) else None
        (d,) = ch.run(zeros, max_dumps=1)
        while todo and todo[0] <= ch.sample_count:
            at = ch
            if todo[0] < ch.sample_count:
                at = copy.deepcopy(before)
                at.run(zeros[: todo[0] - at.sample_count])
            m = at.measurement()
            latches[todo.pop(0)] = (m.code_frac, m.chip_q, m.carr_phase, m.epoch)
        crc = zlib.crc32(struct.pack(">I8i", d.epoch, d.ie, d.qe, d.ip, d.qp, d.il, d.ql, d.ipd, d.qpd), crc)
        crcs.append(crc)
        ch.set_steps(*slot.pair(d.epoch))
    return crcs[:n_dumps], [latches[n] for n in offsets]


def model_stream(slot: schedule.Slot, n_dumps: int, cache: Path | None = None) -> list[int]:
    """The cumulative CRC-32 after each of the slot's first n_dumps dumps."""
    return _job((slot, n_dumps, (), cache))[0]


@functools.cache
def model_digest() -> str:
    """A digest of what a slot's stream comes from beside the slot: the model's sources,
    the schedule's and the replay's."""
    sources = [*sorted(Path(fpgamodel.__file__).parent.glob("*.py")), Path(schedule.__file__)]
    h = hashlib.sha256(inspect.getsource(replay).encode())
    for path in sources:
        h.update(path.read_bytes())
    return h.hexdigest()


def _kept(file: Path, n_dumps: int):
    """The stream kept in a cache file when it holds n_dumps; None without the file, for
    one that does not load and for a shorter one."""
    try:
        kept = np.load(file)
    except (OSError, ValueError, EOFError):
        return None
    return kept if kept.dtype == np.uint32 and kept.ndim == 1 and len(kept) >= n_dumps else None


def model_latches(slot: schedule.Slot, start_sample: int, samples) -> list[tuple]:
    """(code_frac, code_chip, carr_phase, dump_cnt) of the slot at each MEAS_SAMPLE of
    `samples`: the model stepped that many samples less the slot's CH_START_SAMPLE."""
    return replay(slot, 0, [n - start_sample for n in samples])[1]


def _job(job) -> tuple[list[int], list[tuple]]:
    slot, n_dumps, offsets, cache = job
    if cache is None:
        return replay(slot, n_dumps, offsets)
    of = json.dumps(dataclasses.asdict(slot) | {"model": model_digest()}, sort_keys=True)
    file = Path(cache) / f"{hashlib.sha256(of.encode()).hexdigest()[:32]}.npy"
    kept = _kept(file, n_dumps)
    if not offsets and kept is not None:
        return [int(c) for c in kept[:n_dumps]], []
    crcs, latches = replay(slot, n_dumps, offsets)
    if kept is None:
        Path(cache).mkdir(parents=True, exist_ok=True)
        np.save(file, np.array(crcs, dtype=np.uint32))
    return crcs, latches


# ---- the console ----


def fields(line: str) -> tuple[str, list[int]]:
    """A line's first field and its words; NoVerdict for a line the program does not print."""
    f = line.split()
    form = FORMS.get(f[0])
    if f[0] in ("SERVICE", "T") and len(f) == len(form) - 1:
        # a program from before the line named the excerpt's length, or counted the sets
        # it did not print
        form = form[:-2]
    if form is None or len(f) != 1 + len(form):
        raise NoVerdict(f"a line that is not the program's, or a torn one: {line}")
    values = []
    for got, want in zip(f[1:], form, strict=True):
        if want is None and WORD.fullmatch(got):
            values.append(int(got, 16))
        elif got != want:
            raise NoVerdict(f"a line that is not the program's, or a torn one: {line}")
    return f[0], values


def text_lines(text: str) -> list[str]:
    """Text's lines, the terminal's color codes taken out, no empty line."""
    return [s for raw in re.sub(r"\x1b\[[0-9;]*m", "", text).splitlines() if (s := raw.strip())]


def lines_of(capture: bytes) -> list[str]:
    """A capture's lines of text, the log's records taken out."""
    return text_lines(console.text_of(capture))


def _ended(part: bytes) -> tuple[re.Match | None, str | None]:
    """How the run that begins a stretch of a capture ended: its END line, or the line of
    its failure, or neither when the stretch cuts it."""
    end = END.search(part)
    if end:
        return end, None
    return None, next((s for s in lines_of(part) if s.split()[0] in FAILURES), None)


def find_run(capture: bytes) -> Run:
    """The first run after the program's last banner, which must be whole. The banner
    comes once at a restart; a run begins with an OPTIONS line (the one the banner prints
    begins none: a run is an OPTIONS line with something a run prints before the next)."""
    banner = capture.rfind(BANNER)
    if banner < 0:
        raise NoVerdict("no banner of the service program in the log: the record must begin before the restart")
    marks = [m.start() for m in re.finditer(re.escape(MARK), capture)]
    stops = [*marks[1:], len(capture)]
    # a stretch from one OPTIONS line to the next, cut at a banner between them
    parts = []
    for start, stop in zip(marks, stops, strict=True):
        cut = capture.find(BANNER, start, stop)
        part = capture[start : stop if cut < 0 else cut]
        if PRINTED.search(part):
            parts.append((start, part))
    after = [(start, part) for start, part in parts if start > banner]
    if not after:
        raise NoVerdict("no run after the program's banner")
    start, part = after[0]
    end, failure = _ended(part)
    if end is None:
        raise NoVerdict(f"the first run after the banner ended with {failure}" if failure
                        else "the run has no END line")  # fmt: skip
    others, lost = [], 0
    for where, some in (("before the banner", [p for s, p in parts if s < banner]), ("after it", [p for _, p in after[1:]])):
        ends = [_ended(p) for p in some]
        count = collections.Counter("whole" if e else f.split()[0] for e, f in ends if e or f)
        if count:
            others.append(f"not judged, a run {where}: " + ", ".join(
                f"{n} whole" if how == "whole" else f"{n} ended with {how}" for how, n in sorted(count.items())))  # fmt: skip
        if where == "after it":
            lost = count["SESSION_OVER"]
    # by the bytes as well as by the lines: a first FAULT line can follow a line the fault
    # cut, and the head of a record that was under way takes the text behind it with it
    tail = capture[start + end.end() :]
    stopped = {s.split()[0] for s in lines_of(tail)} & set(STOPPED)
    stopped |= {name for name in STOPPED if f"{name} ".encode() in tail}
    return Run(part[: end.end()], others, start, lost, tuple(sorted(stopped)))


def once(table: dict, key, values, line: str):
    if key in table:
        raise NoVerdict(f"a line that came twice: {line}")
    table[key] = values


def judge(capture: bytes, period: int, slots: list[schedule.Slot], row: Row,
          cache: Path | None = None, jobs: int | None = None) -> Verdict:  # fmt: skip
    """The verdict on a console log of the program built with `slots` of code period
    `period`, for the row asked for. The model runs in `jobs` processes (default one a
    slot; 1: in this one)."""
    try:
        run = find_run(capture)
        text, dropped = console.split(run.capture)
        if dropped:
            raise NoVerdict(f"{len(dropped)} damaged records in the run, the first at byte "
                            f"{run.start + dropped[0][0]} of the log: lines may be missing")  # fmt: skip
        mismatches, reasons, figures = _judge(text_lines(text), period, slots, row, cache, jobs)
    except NoVerdict as e:
        return Verdict(False, False, True, [str(e)])
    if run.sessions_lost:
        # a row is one run: a session lost after it is something that went wrong on the bench
        reasons.append(f"{run.sessions_lost} of the runs after it lost the session")
    reasons += [f"the program stopped with {name} after the run" for name in run.stopped]
    return Verdict(not mismatches and not reasons, bool(mismatches), False, mismatches + reasons, run.others, figures)


def _judge(lines, period, slots, row, cache, jobs) -> tuple[list[str], list[str], list[str]]:
    options, our_rate = named_baud(lines[0])
    if options != (row.options if isinstance(row.options, str) else options_line(row.options)) or not our_rate:
        raise NoVerdict(f"the OPTIONS line is not the row's: {lines[0]}")
    kind, service = fields(lines[1]) if len(lines) > 1 else ("", [])
    if kind != "SERVICE":
        raise NoVerdict("no SERVICE line after the OPTIONS line")
    seconds, set_read, loops, n_slots = service[1], service[2], service[5], service[6]
    if not seconds or not n_slots:
        raise NoVerdict(f"a run of no second or of no slot: {lines[1]}")
    excerpt = service[9] if len(service) > 9 else None
    asked = (period, row.seconds, row.set_read, row.bulk, row.standin, row.loops, len(slots), row.build_id,
             row.channels)  # fmt: skip
    if any(want is not None and got != want for got, want in zip(service[:9], asked, strict=True)):
        raise NoVerdict(f"the SERVICE line is not the row's or the slots': {lines[1]}")
    if excerpt is not None and bool(excerpt) != bool(loops):
        raise NoVerdict(f"the SERVICE line names an excerpt of {excerpt} dumps in a run "
                        f"{'with' if loops else 'without'} the loops")  # fmt: skip

    start, s, k_lines, t, l, q, x, w_lines, m_lines, m_sets = {}, {}, {}, {}, {}, {}, {}, {}, [], {}
    for line in lines[2:-1]:
        kind, v = fields(line)
        if kind in ("SERVICE", "END"):
            raise NoVerdict(f"a line out of place: {line}")
        if kind in "CKMW" and v[2 if kind == "M" else 0] >= n_slots:
            raise NoVerdict(f"a slot the program does not serve: {line}")
        if kind == "C":
            once(start, v[0], v[2] << 32 | v[1], line)
            if (v[3], v[4]) != (slots[v[0]].code_len, slots[v[0]].input):
                raise NoVerdict(f"a slot that is not the generator's: {line}")
        elif kind == "S":
            once(s, (v[0], v[1]), v[2:], line)
        elif kind == "K":
            once(k_lines, v[0], (v[1], v[2]), line)
        elif kind == "M":
            once(m_sets.setdefault(v[1], {}), v[2], v[0], line)
            m_lines.append(v)
        elif kind == "W":
            once(w_lines, v[0], v[1:], line)
        elif kind in ("O", "OT", "OS"):
            pass  # the observation chain's: check_obs.py holds its records to the model's log
        elif kind == "H":
            pass  # the tasks' stacks: a figure of the run, no part of its verdict
        else:
            once({"T": t, "L": l, "Q": q, "X": x}[kind], v[0], v[1:], line)
    if fields(lines[-1])[1] != [seconds]:
        raise NoVerdict(f"the run of {seconds} seconds ends with {lines[-1]}")
    if len(t) != seconds:  # before anything is built of the seconds two lines name
        raise NoVerdict(f"the run names {seconds} seconds and has the lines of {len(t)}")
    secs = range(1, seconds + 1)
    whole = (set(start) == set(range(n_slots)) and set(s) == {(sec, k) for sec in secs for k in range(n_slots)}
             and all(set(table) == set(secs) for table in (t, l, q)))  # fmt: skip
    if not whole or set(x) != (set(secs) if loops else set()):
        raise NoVerdict("a line is missing, or one of a second the run does not have")
    if w_lines and not loops:
        raise NoVerdict("a line of the loops in a run without them")
    if m_lines and not set_read:
        raise NoVerdict("a measurement set in a run without the set read")
    # a set is printed whole, a line for every slot, in the second it was read in
    for seq, of_slot in m_sets.items():
        if len(of_slot) != n_slots or len(set(of_slot.values())) != 1 or not set(of_slot.values()) <= set(secs):
            raise NoVerdict(f"measurement set {seq}: not one line for every slot in a second of the run")

    # what the model must give: each slot's stream through the last count that is compared,
    # and its latches up to the mark
    jobs_, compared, stalled = [], [], {}
    most = (seconds + 1) * RATE_CEILING  # samples
    for k in range(n_slots):
        mark = k_lines.get(k)
        rows = [s[sec, k] for sec in secs]
        for a, b in itertools.pairwise(rows):
            if any(y < x for x, y in zip((a[0], a[2], a[3]), (b[0], b[2], b[3]), strict=True)):
                raise NoVerdict(f"slot {k}: a count that went back")
        # the CRC through a count that stands still is the model's for as long as it does
        stalled[k] = next((sec for sec, a, b in zip(secs, [(0,), *rows], rows, strict=False) if b[0] == a[0]), None)
        for count, _, gaps, marks in rows:
            if (marks and (mark is None or mark[0] > count)) or (gaps and not marks):
                raise NoVerdict(f"slot {k}: a mark or a lost dump without the slot's K line before it")
        points = [(count, crc) for count, crc, _, _ in rows if mark is None or count <= mark[0]]
        latches = [v for v in m_lines if v[2] == k and (mark is None or v[6] <= mark[0])]
        if any((v[8] << 32 | v[7]) < start[k] for v in latches):
            raise NoVerdict(f"slot {k}: a latch from before the slot's start")
        offsets = tuple((v[8] << 32 | v[7]) - start[k] for v in latches)
        n = max([count for count, _ in points] + ([mark[0]] if mark else [0]))
        if n * schedule.period_samples(slots[k].code_len, slots[k].code0) > most or any(at > most for at in offsets):
            raise NoVerdict(f"slot {k}: a count or a latch past what {seconds} seconds can hold")
        jobs_.append((slots[k], n, offsets, cache))
        compared.append((points, mark, latches))
    if jobs == 1:
        model = [_job(j) for j in jobs_]
    else:
        with ProcessPoolExecutor(max_workers=jobs or n_slots) as pool:
            model = list(pool.map(_job, jobs_))

    mismatches, reasons = [], []
    for k, ((points, mark, latches), (crcs, model_latches_)) in enumerate(zip(compared, model, strict=True)):
        stream = [0, *crcs]  # the CRC of no dump is 0
        for count, crc in [*points, *([mark] if mark else [])]:
            if crc != stream[count]:
                mismatches.append(f"slot {k}: the CRC through dump {count} is not the model's, and no mark came before")
                break
        for v, want in zip(latches, model_latches_, strict=True):
            if tuple(v[3:7]) != want:
                mismatches.append(f"slot {k}: the latch of set {v[1]} is not the model's, and no mark came before")
                break
        if mark:
            reasons.append(f"slot {k}: marked at dump {mark[0]}")
        if s[seconds, k][2]:
            reasons.append(f"slot {k}: {s[seconds, k][2]} dumps lost")
        if stalled[k]:
            reasons.append(f"slot {k}: no dump in second {stalled[k]}")
    # the counts run on: each is reported in the first second that shows it
    counts = (
        (t, 8, "{} overloads"),
        (l, 0, "LINK_STATUS 0x{:08X}"),
        (l, 1, "LINK_STATUS2 0x{:08X}"),
        (l, 2, "{} read frames failed their check"),
        (q, 1, "{} requests failed"),
        (q, 2, "{} requests met a moved counter"),
    )
    for table, i, what in counts:
        first = next((sec for sec in secs if table[sec][i]), None)
        if first is not None:
            reasons.append(f"second {first}: " + what.format(table[first][i]))
    figures = []
    if set_read:
        read = {v[0] for v in m_lines}
        first = next((sec for sec in secs if sec not in read), None)
        if first is not None:
            reasons.append(f"second {first}: no measurement set was read")
        # The sets compared are the ones printed, eight a second at most: how many more
        # the program read, by its own count (a program from before it counted says none).
        counted = [t[sec][10] for sec in secs if len(t[sec]) > 10]
        if counted and len(counted) != seconds:
            raise NoVerdict("the T lines of the run are of two forms")
        figures.append(f"measurement sets: {len(m_sets)} printed and compared, " + (
            f"{sum(counted)} read and not printed" if counted else "those read and not printed are not counted"))  # fmt: skip
    if loops:
        points = [[(s[sec, k][0], s[sec, k][2]) for sec in secs] for k in range(n_slots)]
        reasons += _loops(x, w_lines, secs, points, excerpt)
    return mismatches, reasons, figures


def fewest_compared(points, excerpt: int) -> int:
    """A lower bound on the updates of one slot's loop whose words were compared, from the
    slot's count and its lost dumps at each second's end. The comparison stops at an update
    with dumps lost before it and begins again with the excerpt, every `excerpt` updates:
    so the updates that can have gone without it are those from the first of a second with
    a lost dump to the end of the excerpt that second ends in."""
    total = points[-1][0] - points[-1][1]
    before = lost_before = through = without = 0
    for count, lost in points:
        updates = count - lost
        if lost > lost_before:
            end = min(-(-updates // excerpt) * excerpt, total)
            without += max(0, end - max(before, through))
            through = max(through, end)
        before, lost_before = updates, lost
    return total - without


def _loops(x: dict, w_lines: dict, secs, points, excerpt: int | None) -> list[str]:
    """What the loops' lines add to the reasons; NoVerdict for lines that are not one run's.
    A second's line is the ticks in the updates and in the longest one, the updates, and the
    counts since the setup: updates compared, differences, restarts, windows without power.
    `points` are each slot's count and lost dumps at each second's end, `excerpt` the
    excerpt's length if the console names it."""
    dumps, lost = (sum(p[-1][i] for p in points) for i in (0, 1))
    for a, b in itertools.pairwise([x[sec] for sec in secs]):
        if any(later < earlier for earlier, later in zip(a[3:7], b[3:7], strict=True)):
            raise NoVerdict("the loops: a count that went back")
    if any(x[sec][1] > x[sec][0] for sec in secs):
        raise NoVerdict("the loops: one update longer than all of its second")
    compared, differences = x[secs[-1]][3], x[secs[-1]][4]
    # every dump handed out is one update, and without a lost dump every update is compared
    if sum(x[sec][2] for sec in secs) != dumps - lost or compared > dumps - lost or (not lost and compared != dumps):
        raise NoVerdict("the loops' updates are not the dumps handed out, each compared")
    if differences > compared or bool(differences) != bool(w_lines):
        raise NoVerdict("the loops: a word difference without its line, or a line without a difference")
    fewest = None if excerpt is None else sum(fewest_compared(p, excerpt) for p in points)
    if fewest is not None and compared < fewest:
        raise NoVerdict(f"the loops: {compared} updates compared, and no fewer than {fewest} can have been")
    reasons = [
        f"slot {k}: at dump {v[0]} the loop's words 0x{v[2]:08X} 0x{v[3]:08X} are not the excerpt's "
        f"0x{v[4]:08X} 0x{v[5]:08X} (its dump {v[1]})"
        for k, v in sorted(w_lines.items())
    ]
    first = next((sec for sec in secs if x[sec][4]), None)
    if first is not None:
        reasons.append(f"second {first}: {x[first][4]} words of the loops are not the excerpts'")
    if lost and fewest is None:
        reasons.append("the console names no excerpt length: the updates compared are not bounded from below")
    return reasons


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Judge a console log of the service program against the model.")
    p.add_argument("log", type=Path, help="the saved console of one run")
    p.add_argument("--options", type=int, nargs=len(OPTIONS), required=True, metavar=OPTIONS,
                   help="the make options the row asks for")  # fmt: skip
    p.add_argument("--seconds", type=int, help="the run's length")
    p.add_argument("--set", type=int, choices=(0, 1), dest="set_read", help="with the set read")
    p.add_argument("--bulk", type=int, choices=(0, 1), help="with bulk traffic")
    p.add_argument("--standin", type=int, choices=(0, 1), help="with the loop's stand-in")
    p.add_argument("--loops", type=int, choices=(0, 1), help="with the tracking loops")
    p.add_argument("--build-id", type=lambda x: int(x, 16), metavar="HEX", help="BUILD_ID of the image")
    p.add_argument("--channels", type=int, metavar="N", help="N_CHANNELS of the image")
    p.add_argument("--slots", type=Path, default=BUILD / "service_slots.json", help="the slots the program was built with")
    p.add_argument("--cache", type=Path, default=BUILD / "service_cache", help="where the model's streams are kept")
    args = p.parse_args(argv)
    row = Row(tuple(args.options), args.seconds, args.set_read, args.bulk, args.standin, args.build_id,
              args.channels, args.loops)  # fmt: skip
    try:
        period, slots = read_slots(args.slots)
        verdict = judge(args.log.read_bytes(), period, slots, row, cache=args.cache)
    except Exception as e:  # noqa: BLE001  a checker that fell over has judged nothing
        traceback.print_exc()
        verdict = Verdict(False, False, True, [f"the checker could not judge: {type(e).__name__}: {e}"])
    print("\n".join([*verdict.others, *verdict.figures, *verdict.reasons, verdict.line()]))
    return verdict.status


if __name__ == "__main__":
    sys.exit(main())
