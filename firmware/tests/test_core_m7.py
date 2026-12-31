"""The tracking loops' core as the processor runs it: the Cortex-M7 objects in a replay
program on QEMU's mps2-an500, held to every stream of record and every edge vector in every
word, decision and event of every result. The doubles are not compared: the processor's C
library is another one than the host's, and its `atan` and `log10` differ from the host's
in the last place on some inputs. A word that differs here is a decision the processor
would take differently from the model.

What holds the six doubles, then: the rate offset and the phase error make the next
update's words, which are compared; the lock value is read against its limits only, and
those decisions are compared; the Doppler and the C/N0 are held within limits where a
session's log is compared (`test_obs_m7.py`). The data symbol's sum is compared with
nothing: nothing of the receiver reads it.

The program reads `replay.in` and writes `replay.out` in the directory QEMU runs in,
through semihosting (`targets/qemu-mps2-an500/replay.c` has the two layouts).
"""

import subprocess
from functools import cache

import numpy as np
import pytest
from conftest import (
    BUILD,
    RECORD_STREAMS,
    VECTOR_NAMES,
    VECTORS,
    make,
    needs_cross,
    needs_qemu,
    record_stream,
    the_streams_and_the_vectors_are_there,
)
from pyrx.signalspec import SIGNALS

import corelib
from fpgamodel import stream
from fpgamodel.loop import PilotTracker, Tracker

# every field of a loop's result that is not a double
WORDS = tuple(name for name in corelib.FIELDS if stream.RECORD_V2[name].kind != "f")
DOUBLES = ("doppler", "rate_offset", "phase_error", "cn0", "phase_lock", "symbol")

START = np.dtype(
    [("signal", "<u4"), ("prn", "<u4"), ("skip_first", "<u4"), ("empty", "<u4"), ("n", "<u4"),
     ("pad", "<u4"), ("fs", "<f8"), ("f_if", "<f8"), ("doppler", "<f8"), ("cn0", "<f8")]
)  # fmt: skip
TOLD = np.dtype([("sums", "<i4", (8,)), ("lost", "<u4"), ("late", "<u4")])
GIVEN = np.dtype(
    [("epoch", "<u8"), ("code_step", "<u8"), ("sync_origin", "<u8"), ("carr_step", "<u4"),
     ("gap", "<u4"), ("no_power", "<u4"), ("events", "<u2"), ("ended", "u1"),
     ("sync_polarity", "i1"), ("flags", "u1"), ("pad", "V7")]
)  # fmt: skip
FLAGS = ("phase_valid", "fading", "coasting", "lock_valid")  # bits 0 to 3 of a result's flags
TICK = 40  # instructions a count of the timer: a 25 MHz clock, QEMU's 1 ns an instruction


@cache
def program():
    needs_cross()
    needs_qemu()
    run = make("replay-m7")
    assert run.returncode == 0, run.stdout + run.stderr
    return BUILD / "replay_m7.elf"


def qemu(directory, timeout=600) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["qemu-system-arm", "-machine", "mps2-an500", "-semihosting", "-nographic", "-monitor", "none",
         "-serial", "none", "-icount", "shift=0", "-kernel", str(program())],
        cwd=directory, capture_output=True, text=True, timeout=timeout, check=False,
    )  # fmt: skip


def replay(directory, header: stream.Header, records: np.ndarray, empty: bool = False):
    """A loop from the header's start over the records, on the Cortex-M7: (the start's two
    words, the records with the loop's words as the processor gives them, the timer's counts
    spent in the updates). None for a start the loop refuses."""
    start = np.zeros((), dtype=START)
    start["signal"], start["prn"] = corelib.SIGNALS[header.signal], header.prn
    start["skip_first"], start["empty"], start["n"] = header.skip_first, empty, len(records)
    start["fs"], start["f_if"] = header.fs, header.f_if
    start["doppler"], start["cn0"] = header.doppler0, header.cn0_0
    told = np.zeros(len(records), dtype=TOLD)
    for name in TOLD.names:
        told[name] = records[name]
    (directory / "replay.in").write_bytes(start.tobytes() + told.tobytes())
    (directory / "replay.out").unlink(missing_ok=True)
    run = qemu(directory)
    assert run.returncode == 0, f"QEMU ended with {run.returncode}: {run.stdout}{run.stderr}"
    out = (directory / "replay.out").read_bytes()
    status = np.frombuffer(out, dtype="<i4", count=2)
    if status[0] != 0:
        assert len(out) == 8 and status[0] == -1
        return None
    assert len(out) == 8 + (len(records) + 1) * GIVEN.itemsize + 16, len(out)
    given = np.frombuffer(out, dtype=GIVEN, count=len(records) + 1, offset=8)
    ticks, calls = np.frombuffer(out[-16:], dtype="<u8").tolist()
    assert calls == len(records)
    first, given = given[0], given[1:]
    got = records.copy()
    for name in DOUBLES:
        got[name] = np.nan  # not written, and not to be mistaken for the processor's
    for name in WORDS:
        if name in FLAGS:
            got[name] = (given["flags"] >> FLAGS.index(name)) & 1
        elif name not in ("code_lo", "code_hi"):
            if len(given):
                assert given[name].max() <= np.iinfo(got[name].dtype).max, name
            got[name] = given[name]
    got["code_lo"], got["code_hi"] = stream.split_code(given["code_step"])
    return (int(first["carr_step"]), int(first["code_step"])), got, ticks


def _model(header: stream.Header):
    start = (header.fs, header.f_if, header.doppler0, header.cn0_0, header.skip_first)
    spec = SIGNALS[header.signal]
    return PilotTracker(spec, header.prn, *start) if spec.pilot else Tracker(*start)


def _holds(directory, header, records):
    first, got, _ = replay(directory, header, records)
    assert first == _model(header).steps()
    assert corelib.first_difference(got, records, WORDS) is None


def test_the_words_are_every_field_but_the_doubles():
    assert set(WORDS) | set(DOUBLES) == set(corelib.FIELDS) and len(WORDS) == 14
    assert set(FLAGS) < set(WORDS)


@pytest.mark.parametrize("name", RECORD_STREAMS)
def test_the_m7_build_equals_every_stream_in_words_and_decisions(name, tmp_path):
    _holds(tmp_path, *stream.read(record_stream(name)))


@pytest.mark.parametrize("name", VECTOR_NAMES)
def test_the_m7_build_equals_every_vector_in_words_and_decisions(name, tmp_path):
    _holds(tmp_path, *stream.read(VECTORS / f"{name}.stream"))


def test_there_are_the_streams_and_the_vectors():
    the_streams_and_the_vectors_are_there()


@pytest.mark.parametrize("name", ["l1-ramp-down", "l5-sums", "e5a-symbols-plus"])
def test_a_changed_sum_is_seen_in_the_words(name, tmp_path):
    # the comparison is no formality: one prompt turned around, and the words differ from
    # the stream's from the same record on as the host build's do
    header, records = stream.read(VECTORS / f"{name}.stream")
    changed = records.copy()
    at = len(records) // 2
    changed["sums"][at, 2:4] = -changed["sums"][at, 2:4] - 1000
    _, got, _ = replay(tmp_path, header, changed)
    host = corelib.Core().replay(header, changed)
    seen = corelib.first_difference(got, records, WORDS)
    assert seen is not None and seen == corelib.first_difference(host, records, WORDS)
    assert corelib.first_difference(got, host, WORDS) is None


def test_the_m7_build_refuses_the_starts_the_host_build_refuses(tmp_path):
    core = corelib.Core()
    none = np.zeros(0, dtype=stream.RECORD_V2)
    for signal, prn, fs, f_if, doppler in (
        ("L1CA", 1, 24e6, 12e6, 0.0), ("L1CA", 1, 1.0e6, 0.0, 0.0), ("L5", 33, 24e6, 0.0, 0.0),
        ("E5A", 0, 24e6, 0.0, 0.0), ("E5A", 36, 24e6, 0.0, float("nan")),
    ):  # fmt: skip
        header = stream.Header(2, signal, prn, fs, f_if, doppler, 45.0, False, ("00" * 32, "00" * 32), "")
        assert core.refuses(corelib.config_of(header))
        assert replay(tmp_path, header, none) is None, (signal, prn, fs, f_if, doppler)
    # a signal that is none of the three is refused as it was read: the processor's
    # enumeration is a byte, in which 256 would be L1 C/A and 258 the E5a pilot
    for signal in (3, 255, 256, 257, 258, 0xFFFFFFFF):
        start = np.zeros((), dtype=START)
        start["signal"], start["prn"], start["fs"], start["cn0"] = signal, 1, 24e6, 45.0
        (tmp_path / "replay.in").write_bytes(start.tobytes())
        (tmp_path / "replay.out").unlink(missing_ok=True)
        assert qemu(tmp_path).returncode == 0
        out = (tmp_path / "replay.out").read_bytes()
        assert len(out) == 8 and np.frombuffer(out, dtype="<i4")[0] == -1, signal
    header = stream.Header(2, "E5A", 36, 24e6, 0.0, -2500.0, 45.0, False, ("00" * 32, "00" * 32), "")
    first, got, ticks = replay(tmp_path, header, none)
    assert first == PilotTracker(SIGNALS["E5A"], 36, 24e6, 0.0, -2500.0, 45.0).steps()
    assert len(got) == 0 and ticks == 0


def test_the_replay_times_its_updates(tmp_path):
    # the timer's counts around each update, and around nothing for the timer's own cost:
    # an update is some hundreds of instructions, far from a second's worth
    header, records = stream.read(VECTORS / "l5-sums.stream")
    _, _, ticks = replay(tmp_path, header, records)
    _, got, idle = replay(tmp_path, header, records, empty=True)
    assert not got["epoch"].any() and not got["carr_step"].any()
    per_update = TICK * (ticks - idle) / len(records)
    assert 100 < per_update < 5000 and TICK * idle / len(records) < 100, (ticks, idle)


def test_a_run_that_cannot_read_its_input_ends_with_an_error(tmp_path):
    run = qemu(tmp_path)
    assert run.returncode != 0 and not (tmp_path / "replay.out").exists()
    (tmp_path / "replay.in").write_bytes(b"\0" * (START.itemsize - 1))
    assert qemu(tmp_path).returncode != 0
    # a stream cut short of the records its start names
    start = np.zeros((), dtype=START)
    start["signal"], start["prn"], start["n"], start["fs"], start["cn0"] = 0, 1, 3, 24e6, 45.0
    (tmp_path / "replay.in").write_bytes(start.tobytes() + b"\0" * (2 * TOLD.itemsize))
    assert qemu(tmp_path).returncode != 0
