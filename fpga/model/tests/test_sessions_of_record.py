"""The sessions and the logs of record.

A session of record is a set's loop tracks run together under a measurement strobe
(`record_sessions.py`): its file holds the clock, the strobes and the latches of every
strobe, and names the streams of record it stands on. The model's log of a session is its
log of record. Both are kept beside the streams, under `loops/record/sessions/` and
`loops/record/logs/` of the captures directory, with their digests listed here. A receiver
in another language that is given a session's streams and latches must write the log of
record, byte for byte.
"""

import hashlib
import os
import re
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest
import record_sessions
from conftest import capture_file, env_switch

from fpgamodel import obslog, regmap, session
from fpgamodel.fix import FIX_OK
from fpgamodel.obs import CAUSE_COAST, CAUSE_FIRST, EVT_CLOCK_SET, EVT_TRACK_END, LLI_SLIP
from fpgamodel.store import EVT_DATA_SET

HERE = Path(__file__).parent
RECORD = "loops/record"


def listed(name: str) -> dict[str, str]:
    return dict(reversed(line.split()) for line in (HERE / name).read_text().splitlines())


SESSIONS = listed("sessions_of_record.sha256")
LOGS = listed("logs_of_record.sha256")
STREAMS = listed("streams_of_record.sha256")
NAMES = record_sessions.OF_RECORD
# per session: epochs, cells and phases by signal (every cell of these sessions has its
# phase), blocks, epochs with a fix, events by code
COUNTS = {
    "parked-1s": (18, {"E5A": 126, "L1CA": 126, "L5": 72}, 28, 1,
                  {EVT_CLOCK_SET: 1, EVT_DATA_SET: 7}),
    "parked-100ms": (186, {"E5A": 1302, "L1CA": 1302, "L5": 744}, 28, 18,
                     {EVT_CLOCK_SET: 1, EVT_DATA_SET: 7}),
    "drive-1s": (40, {"E5A": 280, "L1CA": 112, "L5": 79}, 20, 0,
                 {EVT_TRACK_END: 5, EVT_CLOCK_SET: 1, EVT_DATA_SET: 3}),
    "drive-100ms": (408, {"E5A": 2856, "L1CA": 1142, "L5": 805}, 20, 0,
                    {EVT_TRACK_END: 5, EVT_CLOCK_SET: 1, EVT_DATA_SET: 3}),
    "parked-1s-warm": (18, {"E5A": 126, "L1CA": 126, "L5": 72}, 28, 18, {EVT_CLOCK_SET: 1}),
}  # fmt: skip

# per session: the week and the epochs before it is known; the events in the log's order,
# each with its slot; the records in their order (H the header, B a block, V an event,
# [n] n epochs each with its fix); the coasted pilot sums that a phase carries as a cause,
# as (ms of the week, signal, PRN)
ENDS = [(EVT_TRACK_END, slot) for slot in (5, 0, 3, 4, 9)]  # the drive's tracks that end
PARKED_SETS = [(EVT_DATA_SET, slot) for slot in range(7)]
DRIVE_SETS = [(EVT_DATA_SET, slot) for slot in (1, 2, 6)]  # PRNs 11, 12 and 24
HELD = {
    "parked-1s": (2190, 5, [(EVT_CLOCK_SET, -1), *PARKED_SETS],
                  "HBBBBBBBV[5]BBBBBBB[6]BBBBBBB[6]BVBVBVBVBVBVBV[1]", []),
    "parked-100ms": (2190, 48, [(EVT_CLOCK_SET, -1), *PARKED_SETS],
                     "HBBBBBBVB[48]BBBBBBB[60]BBBBBBB[60]BVBVBVBVBVBVBV[18]", []),
    "drive-1s": (2443, 12, [*ENDS, (EVT_CLOCK_SET, -1), *DRIVE_SETS],
                 "HVVVVVBV[1]B[5]BB[1]B[5]BBB[6]BBB[6]BVBVBV[6]BBB[6]BBB[4]",
                 [(184_801_000, "E5A", 15), (184_801_000, "E5A", 27)]),
    "drive-100ms": (2443, 119, [*ENDS, (EVT_CLOCK_SET, -1), *DRIVE_SETS],
                    "HVVVVVBV[11]B[48]BB[12]B[48]BBB[60]BBB[60]BVBVBV[60]BBB[60]BBB[49]",
                    [(184_800_500, "E5A", 15), (184_800_500, "E5A", 27)]),
    "parked-1s-warm": (2190, 0, [(EVT_CLOCK_SET, -1)],
                       "HBBBBBBBV[5]BBBBBBB[6]BBBBBBB[6]BBBBBBB[1]", []),
}  # fmt: skip
# per set: the blocks of a log by the slot they are logged under (a slot's blocks are its
# satellite's: PRNs 4, 16, 18, 26, 27, 29 and 31 parked, 11, 12 and 24 on the drive)
BLOCKS = {"parked": dict.fromkeys(range(7), 4), "drive": {1: 7, 2: 6, 6: 7}}
LETTER = {
    obslog.REC_HEADER: "H",
    obslog.REC_EPOCH: "E",
    obslog.REC_FIX: "F",
    obslog.REC_BLOCK: "B",
    obslog.REC_EVENT: "V",
}

pytestmark = pytest.mark.needs_captures(RECORD)


def test_the_sessions_and_logs_of_record_are_the_ones_listed(captures):
    assert sorted(SESSIONS) == sorted(f"{n}.session" for n in NAMES)
    assert sorted(LOGS) == sorted(f"{n}.log" for n in NAMES)
    for folder, files in (("sessions", SESSIONS), ("logs", LOGS)):
        for name, digest in files.items():
            path = capture_file(captures, f"{RECORD}/{folder}/{name}")
            assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, name
        kept = {p.name for p in (captures / RECORD / folder).iterdir()}
        assert kept == set(files)  # no file beside the listed ones


# a reader of kept files and the one file its call must refuse
READERS = {
    "sessions/parked-1s.session": (lambda: record_sessions.session_file("parked-1s"), "record"),
    "logs/drive-1s.log": (lambda: record_sessions.log_file("drive-1s"), "record"),
    "parked-L5-18.stream": (lambda: record_sessions.streams_of("parked"), "record"),
    "acq/parked.acq": (lambda: record_sessions.track_names("parked"), "frozen"),
    "tracks/drive-E5A-13.track": (lambda: record_sessions.frozen_tracks("drive"), "frozen"),
    "obs/parked-1s.obsb": (lambda: record_sessions.baseline_cells("parked-1s"), "frozen"),
}


@pytest.mark.needs_captures(RECORD, "loops/frozen")
@pytest.mark.parametrize("name", READERS)
def test_a_kept_file_with_another_byte_is_refused_by_name(captures, tmp_path, monkeypatch, name):
    # the captures directory's kept files by links, and one of them with one bit changed
    read, folder = READERS[name]
    for kept in (captures / "loops").rglob("*"):
        there = tmp_path / kept.relative_to(captures)
        if kept.is_dir():
            there.mkdir(parents=True, exist_ok=True)
        else:
            there.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(kept, there)
    monkeypatch.setenv("PYRX_CAPTURES", str(tmp_path))
    changed = tmp_path / "loops" / folder / name
    data = bytearray(changed.read_bytes())
    data[len(data) // 2] ^= 0x10
    changed.unlink()
    changed.write_bytes(data)
    with pytest.raises(ValueError, match=f"{name} is not the listed file"):
        read()


@pytest.mark.skipif(not env_switch("FPGA_SLOW"), reason="set FPGA_SLOW=1 for the sessions made again")
def test_the_recorder_gives_the_sessions_and_logs_of_record(captures, tmp_path):
    # every session from the samples and its log from the session: five minutes on 16
    # processes, and 4 GB of quantized samples in the temporary directory while it runs
    record_sessions.main([str(tmp_path)])
    record_sessions.main([str(tmp_path), "--logs"])
    for name in NAMES:
        assert (tmp_path / f"{name}.session").read_bytes() == record_sessions.session_file(name).read_bytes(), name
        assert (tmp_path / f"{name}.log").read_bytes() == record_sessions.log_file(name).read_bytes(), name


@pytest.mark.parametrize("name", NAMES)
def test_a_session_names_streams_of_record(captures, name):
    header, sets = session.read(record_sessions.session_file(name))
    assert (header.set_name, header.grid_ms) == record_sessions.parse(name)
    assert header.warm == (name == record_sessions.WARM)
    assert [t for t, _ in header.tracks] == record_sessions.track_names(header.set_name)
    for track, digest in header.tracks:
        assert STREAMS[f"{track}.stream"] == digest
    assert len(sets) > 0 and [s.seq for s in sets] == list(range(sets[0].seq, sets[-1].seq + 1))


@pytest.mark.parametrize("name", NAMES)
def test_the_model_s_log_of_a_session_is_its_log_of_record(captures, name):
    log = record_sessions.log_file(name).read_bytes()
    assert record_sessions.log_of(name) == log
    frames, text, dropped = obslog.split(log)
    assert (text, dropped) == (b"", []) and frames[0][1] == obslog.REC_HEADER
    records = obslog.read(record_sessions.log_file(name))
    header, _ = session.read(record_sessions.session_file(name))
    assert obslog.header(records) == obslog.LogHeader(
        regmap.VERSION_ALL, header.fs_num, header.fs_den, header.grid_ms, len(header.tracks)
    )
    # the records read back are the records the session's run gave
    run = session.run(
        header,
        session.read(record_sessions.session_file(name))[1],
        record_sessions.streams_of(header.set_name),
        record_sessions.data_sets(record_sessions.log_file(record_sessions.COLD).read_bytes())
        if header.warm
        else (),
    )
    assert obslog.epochs(records) == [c for kind, c in run if kind == session.REC_EPOCH]
    assert obslog.fixes(records) == [c for kind, c in run if kind == session.REC_FIX]
    assert obslog.events(records) == [c for kind, c in run if kind == session.REC_EVENT]
    blocks = [c for kind, c in run if kind == session.REC_BLOCK]
    assert [(slot, vars(b) | {"bits": b.bits.tolist()}) for slot, b in obslog.blocks(records)] == [
        (slot, vars(b) | {"bits": b.bits.tolist()}) for slot, b in blocks
    ]


@pytest.mark.parametrize("name", NAMES)
def test_what_a_log_of_record_holds(captures, name):
    records = obslog.read(record_sessions.log_file(name))
    epochs = obslog.epochs(records)
    cells = Counter(c.signal for e in epochs for c in e.cells)
    phases = Counter(c.signal for e in epochs for c in e.cells if c.phase is not None)
    fixes = obslog.fixes(records)
    events = Counter(code for code, _ in obslog.events(records))
    assert len(fixes) == len(epochs)
    assert (
        len(epochs),
        dict(cells),
        len(obslog.blocks(records)),
        sum(f.status == FIX_OK for f in fixes),
        dict(events),
    ) == COUNTS[name]
    assert phases == cells
    kinds = [kind for kind, _ in records]
    assert kinds.count(obslog.REC_HEADER) == 1 and kinds[0] == obslog.REC_HEADER
    # a fix follows its epoch directly
    assert all(kinds[i + 1] == obslog.REC_FIX for i, k in enumerate(kinds) if k == obslog.REC_EPOCH)
    blocks = obslog.blocks(records)
    assert Counter(slot for slot, _ in blocks) == BLOCKS[record_sessions.parse(name)[0]]
    week, before, in_order, order, coasted = HELD[name]
    assert [e.week for e in epochs] == [None] * before + [week] * (len(epochs) - before)
    assert obslog.events(records) == in_order
    letters = "".join(LETTER[k] for k in kinds)
    assert re.sub("(EF)+", lambda m: f"[{len(m[0]) // 2}]", letters) == order
    # no cell tells of lost dumps; a slot's first phase carries that cause and a slip, a
    # phase after a coasted sum of a pilot its cause and a slip, and no other cell either
    every = [(e.ms, c) for e in epochs for c in e.cells]
    assert not any(c.lost for _, c in every)
    first, caused = set(), []
    for ms, c in every:
        new = (c.signal, c.prn) not in first
        first.add((c.signal, c.prn))
        assert c.causes == (CAUSE_FIRST if new else c.causes & CAUSE_COAST), (ms, c)
        assert c.lli == (LLI_SLIP if c.causes else 0), (ms, c)
        if not new and c.causes:
            caused.append((ms, c.signal, c.prn))
    assert caused == coasted


def test_the_warm_session_is_the_cold_one_with_its_data_sets(captures):
    cold = session.read(record_sessions.session_file(record_sessions.COLD))
    warm = session.read(record_sessions.session_file(record_sessions.WARM))
    assert warm == (replace(cold[0], warm=True), cold[1])
    # the sets it starts with are those the cold log's blocks give: the store of the cold
    # run at its end
    loaded = record_sessions.data_sets(record_sessions.log_file(record_sessions.COLD).read_bytes())
    assert len(loaded) == 7
    assert sorted(ds.eph.prn for ds in loaded) == [4, 16, 18, 26, 27, 29, 31]
    # with them the first epoch has its week and its fix, and no block replaces a set
    epochs = obslog.epochs(obslog.read(record_sessions.log_file(record_sessions.WARM)))
    cold_epochs = obslog.epochs(obslog.read(record_sessions.log_file(record_sessions.COLD)))
    assert [e.week for e in cold_epochs[:6]] == [None] * 5 + [2190]
    assert {e.week for e in epochs} == {2190}
    assert [(e.ms, e.cells) for e in epochs] == [(e.ms, e.cells) for e in cold_epochs]
