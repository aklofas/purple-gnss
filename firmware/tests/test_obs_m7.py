"""A running receiver's rules as the processor runs them: the Cortex-M7 objects of the
core in a session program on QEMU's mps2-an500, the log of each session held to its log
of record.

The same records in the same order; every integer field, flag and cause equal; every
pseudorange and phase equal bit for bit, since they are made of integers and of products
and sums that any binary64 rounds alike. The Doppler and the C/N0 are the loops' doubles,
which rest on the processor's C library: they are held to the log's within a millionth of
a hertz and of a decibel. A fix rests on them and on that library's sines, and is held to
the log's within a millimeter in position, three in the clocks, and a millimeter a second
in velocity and drift.

The program reads `session.in` and writes `session.out` and `session.counts` in the
directory QEMU runs in, through semihosting (`targets/qemu-mps2-an500/session.c` has the
layouts).
"""

import subprocess
import sys
from dataclasses import replace
from fractions import Fraction
from functools import cache

import numpy as np
import pytest
import record_sessions
import test_fix
import test_obs_host
from conftest import BUILD, FIRMWARE, make, needs_cross, needs_qemu, needs_record

sys.path.insert(0, str(FIRMWARE / "tools"))

import corelib
import obslib
from check_obs import _apart
from fpgamodel import obslog, regmap, session
from fpgamodel.channel import nco_step
from fpgamodel.obs import Extender

# The fifth session of record, drive-100ms, is left out on purpose: the drive's rules run
# here in drive-1s, and ten times the epochs add minutes of emulation and no rule.
SESSIONS = ("parked-1s", "parked-100ms", "parked-1s-warm", "drive-1s")
SLOTS = 32  # of the core as it is built
START = np.dtype(
    [("identity", "<u4"), ("fs_num", "<u4"), ("fs_den", "<u4"), ("interval_ms", "<u4"),
     ("slots", "<u4"), ("n_warm", "<u4")]
)  # fmt: skip
TRACK = np.dtype(
    [("signal", "<u4"), ("prn", "<u4"), ("skip_first", "<u4"), ("partner", "<i4"),
     ("carr_step0", "<u4"), ("if_num", "<u4"), ("if_den", "<u4"), ("pad", "<u4"),
     ("fs", "<f8"), ("f_if", "<f8"), ("doppler", "<f8"), ("cn0", "<f8")]
)  # fmt: skip
STEP = np.dtype(
    [("kind", "u1"), ("slot", "u1"), ("late", "u1"), ("pad", "u1"), ("lost", "<u4"),
     ("sums", "<i4", (8,))]
)  # fmt: skip
SET = np.dtype(
    [("seq_raw", "<u8"), ("sample_raw", "<u8"), ("mask", "<u4"),
     ("slot", "<u4", (SLOTS, 4)), ("pad", "<u4")]
)  # fmt: skip
STEP_END, STEP_DUMP, STEP_SET = 0, 1, 2
COUNTED = ("decode", "dump", "set", "fix", "nothing", "log")
TICK = 40  # instructions a count of the timer: a 25 MHz clock, QEMU's 1 ns an instruction
NOT_HELD = ("doppler", "cn0")  # the loops' doubles
POSITION_M, CLOCK_M, VELOCITY_M_S = 1e-3, 3e-3, 1e-3


@cache
def program():
    needs_cross()
    needs_qemu()
    run = make("session-m7")
    assert run.returncode == 0, run.stdout + run.stderr
    return BUILD / "session_m7.elf"


def qemu(directory, timeout=1800) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["qemu-system-arm", "-machine", "mps2-an500", "-semihosting", "-nographic", "-monitor", "none",
         "-serial", "none", "-icount", "shift=0", "-kernel", str(program())],
        cwd=directory, capture_output=True, text=True, timeout=timeout, check=False,
    )  # fmt: skip


def steps_of(header: session.Header, sets, streams, warm=()) -> tuple[bytes, dict[str, int]]:
    """A session as the program's input, its steps in the order the model's `session.run`
    takes them: before each latch set every slot it holds, slots ascending, is given its
    dumps up to the one under way at the strobe and, where that one was lost, the next.
    With it how many times each counted thing is done."""
    by_slot, partners = session.slots(header)
    start = np.zeros((), dtype=START)
    start["identity"], start["fs_num"], start["fs_den"] = (
        regmap.VERSION_ALL,
        header.fs_num,
        header.fs_den,
    )
    start["interval_ms"], start["slots"], start["n_warm"] = (
        header.grid_ms,
        len(header.tracks),
        len(warm),
    )
    tracks = np.zeros(len(header.tracks), dtype=TRACK)
    told, dumps, at, counts = [], [], [], []
    for slot, (name, _) in enumerate(header.tracks):
        h, records = streams[name]
        assert (h.signal, h.prn) == by_slot[slot]
        ratio = Fraction(h.f_if) / Fraction(h.fs)
        tracks[slot] = (
            corelib.SIGNALS[h.signal], h.prn, h.skip_first, partners.get(slot, -1),
            nco_step(h.f_if + h.doppler0, h.fs), ratio.numerator, ratio.denominator, 0,
            h.fs, h.f_if, h.doppler0, h.cn0_0,
        )  # fmt: skip
        steps = np.zeros(len(records), dtype=STEP)
        steps["kind"], steps["slot"] = STEP_DUMP, slot
        for field in ("late", "lost", "sums"):
            steps[field] = records[field]
        told.append(steps)
        dumps.append(records["epoch"].astype(np.int64) - 1)  # the dump each record is of
        at.append(0)
        counts.append(Extender(32))
    done = dict.fromkeys(COUNTED, 0)
    parts = [start.tobytes(), tracks.tobytes(), *(bytes(obslib.set_c(ds)) for ds in warm)]
    a_set = np.zeros((), dtype=STEP)
    a_set["kind"] = STEP_SET
    for latch_set in sets:
        latched = np.zeros((), dtype=SET)
        latched["seq_raw"], latched["sample_raw"] = latch_set.seq, latch_set.sample
        for slot in sorted(latch_set.slots):
            m = latch_set.slots[slot]
            latched["slot"][slot] = (m.code_frac, m.chip_q, m.carr_phase, m.epoch % 2**32)
            latched["mask"] |= 1 << slot
            n = counts[slot].take(m.epoch) - int(tracks[slot]["skip_first"])
            if n < 0:
                continue
            end = max(at[slot], int(np.searchsorted(dumps[slot], n, side="right")))
            if end < len(dumps[slot]) and (end == 0 or dumps[slot][end - 1] < n):
                end += 1  # the dump under way was lost: the next result serves it
            parts.append(told[slot][at[slot] : end].tobytes())
            whole = int(np.count_nonzero(dumps[slot][at[slot] : end] >= 0))
            done["dump"] += whole
            done["nothing"] += whole
            done["decode"] += whole * (by_slot[slot][0] == "L1CA")
            at[slot] = end
        parts += [a_set.tobytes(), latched.tobytes()]
        done["set"] += 1
    parts.append(np.zeros((), dtype=STEP).tobytes())
    return b"".join(parts), done


def run(directory, header, sets, streams, warm=()):
    """A session on the Cortex-M7: the log, per counted thing (the timer's counts, the
    times), and the times expected of the session's steps."""
    data, done = steps_of(header, sets, streams, warm)
    (directory / "session.in").write_bytes(data)
    for out in ("session.out", "session.counts"):
        (directory / out).unlink(missing_ok=True)
    ran = qemu(directory)
    assert ran.returncode == 0, f"QEMU ended with {ran.returncode}: {ran.stdout}{ran.stderr}"
    words = np.frombuffer((directory / "session.counts").read_bytes(), dtype="<u8").tolist()
    counts = {what: (words[2 * i], words[2 * i + 1]) for i, what in enumerate(COUNTED)}
    return (directory / "session.out").read_bytes(), counts, done


def differences(got: bytes, want: bytes) -> dict[str, float]:
    """Hold the log `got` to `want` in everything that is held bit for bit, and give the
    largest difference of each thing that is not: the Doppler (Hz), the C/N0 (dB), a
    fix's position (m), clocks (m), velocity and drift (m/s). A value that is a number in
    one log only is infinitely far from the other's, and no limit passes it."""
    ours, text, dropped = obslog.split(got)
    theirs = obslog.split(want)[0]
    assert (text, dropped) == (b"", [])
    assert [kind for _, kind, _ in ours] == [kind for _, kind, _ in theirs]
    worst = dict.fromkeys(("doppler", "cn0", "position", "clock", "velocity", "drift"), 0.0)
    for i, ((_, kind, a), (_, _, b)) in enumerate(zip(ours, theirs, strict=True)):
        if kind == obslog.REC_EPOCH:
            assert len(a) == len(b), i
            dtype = obslog.epoch_dtype(
                (len(b) - obslog.EPOCH.itemsize) // obslog.OBSERVATION.itemsize
            )
            g, w = np.frombuffer(a, dtype)[0], np.frombuffer(b, dtype)[0]
            for field in obslog.EPOCH.names:
                assert g[field] == w[field], (i, field)
            for field in obslog.OBSERVATION.names:
                if field in NOT_HELD:
                    worst[field] = max(
                        worst[field],
                        float(_apart(g["obs"][field], w["obs"][field]).max(initial=0.0)),
                    )
                else:
                    assert g["obs"][field].tobytes() == w["obs"][field].tobytes(), (i, field)
        elif kind == obslog.REC_FIX:
            g, w = np.frombuffer(a, obslog.FIX)[0], np.frombuffer(b, obslog.FIX)[0]
            for field in ("ms", "week", "status", "used"):
                assert g[field].tobytes() == w[field].tobytes(), (i, field)
            for field in ("position", "velocity"):
                worst[field] = max(worst[field], float(np.sqrt((_apart(g[field], w[field]) ** 2).sum())))
            for field in ("clock", "drift"):
                worst[field] = max(worst[field], float(_apart(g[field], w[field]).max()))
        else:
            assert a == b, (i, kind)
    return worst


@pytest.mark.parametrize("name", SESSIONS)
def test_the_m7_build_writes_the_log_of_record(name, tmp_path):
    needs_record()
    header, sets = session.read(record_sessions.session_file(name))
    warm = test_fix.warm_sets() if header.warm else ()
    streams = record_sessions.streams_of(header.set_name)
    got, counts, done = run(tmp_path, header, sets, streams, warm)
    want = record_sessions.log_file(name).read_bytes()
    worst = differences(got, want)
    print(name, worst)
    assert worst["position"] < POSITION_M and worst["clock"] < CLOCK_M
    assert worst["velocity"] < VELOCITY_M_S and worst["drift"] < VELOCITY_M_S
    # the loops' doubles are the host's to far below what an observation file shows
    assert worst["doppler"] < 1e-6 and worst["cn0"] < 1e-6
    # what was counted is what the session's steps are, a fix an epoch and the log's records
    kinds = [kind for _, kind, _ in obslog.split(want)[0]]
    made = {"fix": kinds.count(obslog.REC_FIX), "log": len(kinds)}
    assert {what: n for what, (_, n) in counts.items()} == done | made
    idle = counts["nothing"][0] / counts["nothing"][1]
    each = {
        what: TICK * (ticks / n - idle)
        for what, (ticks, n) in counts.items()
        if n and what != "nothing"
    }
    print(
        name,
        {what: round(v) for what, v in each.items()},
        "instructions each; the timer's own",
        TICK * idle,
    )
    # about twice what was counted: a decode step 248, the observations' part of a dump
    # 284, a set of 19 slots with its epoch 36,214, a fix 110,484 where every epoch has
    # one, a record of the log 17,393 where most are epochs
    assert each["decode"] < 500 and each["dump"] < 600 and each["set"] < 75_000
    assert each["fix"] < 250_000 and each["log"] < 40_000


def test_the_m7_build_writes_the_log_of_a_made_session(tmp_path):
    # lost dumps, late commits, a slot some sets do not hold, a tag that is dropped and a
    # clock that is set again: what the sessions of record do not have
    needs_record()
    header, sets, streams, want = test_obs_host.made_session()
    got, _, _ = run(tmp_path, header, sets, streams)
    worst = differences(got, want)
    assert worst["doppler"] < 1e-6 and worst["cn0"] < 1e-6
    assert worst["position"] < POSITION_M and worst["clock"] < CLOCK_M
    assert worst["velocity"] < VELOCITY_M_S and worst["drift"] < VELOCITY_M_S
    kinds = [kind for _, kind, _ in obslog.split(want)[0]]
    assert kinds.count(obslog.REC_FIX) > 0  # the limits are of something


def _changed(log: bytes, kind: int, change) -> bytes:
    """`log` with the first record of `kind` that `change` takes changed by it: `change`
    is given the record as an array of one and says whether it took it."""
    out, done = b"", False
    for _, k, payload in obslog.split(log)[0]:
        record = payload
        if k == kind and not done:
            n = (len(payload) - obslog.EPOCH.itemsize) // obslog.OBSERVATION.itemsize
            one = np.frombuffer(payload, obslog.epoch_dtype(n) if k == obslog.REC_EPOCH else obslog.FIX).copy()
            done = change(one)
            record = one.tobytes()
        out += obslog.frame(k, record)
    assert done
    return out


def _doppler_of_a_cell_no_fix_reads(value):
    def change(record) -> bool:
        others = np.flatnonzero(record["obs"][0]["signal"] != 0)  # not GPS L1 C/A
        if len(others) == 0:
            return False
        record["obs"][0]["doppler"][others[0]] = value
        return True

    return change


def _fix_field(field, value):
    def change(record) -> bool:
        if record["status"][0] != 0:
            return False
        record[field].reshape(-1)[-1] = value
        return True

    return change


NO_NUMBER = {
    "a Doppler": (obslog.REC_EPOCH, _doppler_of_a_cell_no_fix_reads, "doppler"),
    "a fix's position": (obslog.REC_FIX, lambda v: _fix_field("position", v), "position"),
    "a fix's clock": (obslog.REC_FIX, lambda v: _fix_field("clock", v), "clock"),
    "a fix's velocity": (obslog.REC_FIX, lambda v: _fix_field("velocity", v), "velocity"),
    "a fix's drift": (obslog.REC_FIX, lambda v: _fix_field("drift", v), "drift"),
}


@pytest.mark.parametrize("what", NO_NUMBER)
def test_a_value_that_is_no_number_is_past_every_limit(what):
    # the comparison of the logs itself, without the emulator: a not-a-number or an
    # infinity where the log of record has a number is infinitely far from it, in a cell
    # and a fix whose integers, status and satellites are all the log's
    needs_record()
    want = record_sessions.log_file("parked-1s").read_bytes()
    assert set(differences(want, want).values()) == {0.0}
    kind, change, name = NO_NUMBER[what]
    for value in (np.nan, np.inf, -np.inf):
        worst = differences(_changed(want, kind, change(value)), want)
        assert worst.pop(name) == np.inf, value
        assert set(worst.values()) == {0.0}, value
    # and the same not-a-number in both is no difference: the bits are the log's
    both = _changed(want, kind, change(np.nan))
    assert set(differences(both, both).values()) == {0.0}


def test_a_changed_latch_is_seen_in_the_log(tmp_path):
    # the comparison is no formality: one carrier phase of one set a quarter turn on, and
    # the phase of that cell differs from the log of record's as the host build's does
    needs_record()
    name = "parked-1s"
    header, sets = session.read(record_sessions.session_file(name))
    streams = record_sessions.streams_of(header.set_name)
    k = len(sets) - 2
    slot, m = min(sets[k].slots.items())
    turned = replace(m, carr_phase=m.carr_phase ^ 1 << 30)
    changed = [*sets[:k], replace(sets[k], slots=sets[k].slots | {slot: turned}), *sets[k + 1 :]]
    got, _, _ = run(tmp_path, header, changed, streams)
    with pytest.raises(AssertionError, match="phase"):
        differences(got, record_sessions.log_file(name).read_bytes())
    differences(got, obslib.run_session(obslib.Obs(), header, changed, streams))


def test_a_run_that_cannot_read_its_input_ends_with_an_error(tmp_path):
    assert qemu(tmp_path).returncode != 0
    needs_record()
    header, sets = session.read(record_sessions.session_file("parked-1s"))
    data, _ = steps_of(header, sets[:3], record_sessions.streams_of(header.set_name))
    (tmp_path / "session.in").write_bytes(data)
    assert qemu(tmp_path).returncode == 0
    for cut in (
        START.itemsize - 1,
        START.itemsize + 3 * TRACK.itemsize,
        len(data) - 1,
        len(data) - SET.itemsize,
    ):
        (tmp_path / "session.in").write_bytes(data[:cut])
        assert qemu(tmp_path).returncode != 0, cut
    # more slots than the core has
    start = np.frombuffer(data[: START.itemsize], dtype=START).copy()
    start["slots"] = SLOTS + 1
    (tmp_path / "session.in").write_bytes(start.tobytes() + data[START.itemsize :])
    assert qemu(tmp_path).returncode != 0
    # a signal that is none of the three: as a byte, 256 would be L1 C/A
    tracks = np.frombuffer(data, dtype=TRACK, count=len(header.tracks), offset=START.itemsize).copy()
    assert tracks["signal"][0] == 0
    tracks["signal"][0] = 256
    steps = START.itemsize + tracks.nbytes
    (tmp_path / "session.in").write_bytes(data[: START.itemsize] + tracks.tobytes() + data[steps:])
    assert qemu(tmp_path).returncode != 0
    # a dump of a slot the start did not name
    step = np.frombuffer(data, dtype=STEP, count=1, offset=steps).copy()
    assert step["kind"][0] == STEP_DUMP and step["slot"][0] < len(header.tracks) < SLOTS
    for slot in (len(header.tracks), SLOTS, 255):
        step["slot"][0] = slot
        (tmp_path / "session.in").write_bytes(data[:steps] + step.tobytes() + data[steps + STEP.itemsize :])
        assert qemu(tmp_path).returncode != 0, slot
    # an interval the log's header has no room for (one the receiver itself would take:
    # it divides the week)
    start = np.frombuffer(data[: START.itemsize], dtype=START).copy()
    start["interval_ms"] = 96_000
    (tmp_path / "session.in").write_bytes(start.tobytes() + data[START.itemsize :])
    assert qemu(tmp_path).returncode != 0
