"""The observation chain in the service program, on the host without a link: the program is
handed its dumps and told of its strobes as the pass does it, and the records it puts on its
console are compared with the log the model writes of the same excerpt of a session of
record, byte for byte."""

import ctypes
import sys
from ctypes import c_uint32

import numpy as np
import pytest
from conftest import FIRMWARE, REPO, needs_record

sys.path.insert(0, str(FIRMWARE / "tools"))
sys.path.insert(0, str(REPO / "fpga" / "model" / "tests"))

import gen_session
import record_sessions

import check_service
from fpgamodel import loop, obslog, regmap, session
from servicelib import Program

RATES = (1, 2, 5, 10)
SHORT = (
    13000  # dumps of a short excerpt: through the first subframe's blocks and a second of epochs
)
O = ("sec", "dumps", "sets", "epochs", "fixes", "records", "dropped", "restarts", "lost", "late")
TIMES = ("decode", "rules", "epoch", "fix")


class Times(ctypes.Structure):
    _fields_ = [(name, c_uint32) for name in ("ticks", "longest", "n")]


class Report(ctypes.Structure):
    _fields_ = [(name, c_uint32) for name in O[1:]] + [(name, Times) for name in TIMES]


@pytest.fixture(scope="session")
def builds(tmp_path_factory):
    return tmp_path_factory.mktemp("service-obs")


@pytest.fixture
def program(builds):
    """A program with the chain, built once for each name and set up afresh for each test."""
    needs_record()
    return lambda name, hz=10, **options: Program(builds / name, obs=hz, **options)


def _reference(p, hz: int = 10) -> list[bytes]:
    """The frames of the model's log of the program's excerpt."""
    frames, text, dropped = obslog.split((p.directory / f"session_{hz}.olog").read_bytes())
    assert not text and not dropped
    return [obslog.frame(kind, payload) for _, kind, payload in frames]


def _report(p) -> Report:
    r = Report()
    p.lib.obsx_second(ctypes.byref(r))
    return r


def _lines(lines: list[str]) -> dict[str, list[list[int]]]:
    out = {}
    for line in lines:
        kind, values = check_service.fields(line)
        out.setdefault(kind, []).append(values)
    return out


def _kinds(frames: list[bytes]) -> str:
    names = {obslog.REC_HEADER: "H", obslog.REC_BLOCK: "B", obslog.REC_EVENT: "V", obslog.REC_EPOCH: "E",
             obslog.REC_FIX: "F"}  # fmt: skip
    return "".join(names[f[1]] for f in frames)


@pytest.mark.parametrize("hz", RATES)
def test_a_pass_of_the_excerpt_gives_the_model_s_log(hz, program):
    p = program(f"whole-{hz}", hz)
    want = _reference(p, hz)
    # the setup queued the header: the image's identity, the rate, the grid, ten slots
    assert p.records == want[:1] and p.first[-1].startswith("SERVICE period ")
    head = obslog.header(obslog.parse(want[0])[0])
    assert (head.identity, head.interval_ms, head.slots) == (regmap.VERSION_ALL, 1000 // hz, 10)
    # a strobe every seven dumps: every slot waits at each set for the strobe
    p.dumps(1, 34000, 7)
    lines = p.second()
    # the pass's records and, the core set up anew, the next pass's header
    assert _kinds(p.records) == _kinds(want[1:]) + "H"
    assert p.records == [*want[1:], want[0]]
    assert sum(f[1] == obslog.REC_EPOCH for f in want) == {1: 18, 2: 37, 5: 93, 10: 186}[hz]
    (o,) = _lines(lines)["O"]
    o = dict(zip(O, o, strict=True))
    fixes = [f for f in obslog.fixes(obslog.parse(b"".join(want))[0]) if f.status == 0]
    assert o == o | {
        "fixes": len(fixes),
        "records": len(want) + 1,
        "dropped": 0,
        "restarts": 1,
        "lost": 0,
        "late": 0,
    }
    assert o["epochs"] == sum(f[1] == obslog.REC_EPOCH for f in want) and len(fixes) > 0
    assert 303 + 30 < o["sets"] < 303 + 38  # the pass's, and those of the 3,700 dumps after it
    # each slot's dumps of the excerpt through the last set's, and those of the second pass
    assert o["dumps"] > 10 * 30200
    (t,) = _lines(lines)["OT"]
    times = dict(zip(TIMES, zip(t[1::3], t[2::3], t[3::3], strict=True), strict=True))
    assert times["decode"][1] == o["dumps"] // 2 and times["rules"][1] == o["dumps"]
    assert times["epoch"][1] == o["epochs"] == times["fix"][1]
    # the host's clock moves three ticks a reading
    assert all(ticks == 3 * n and longest == 3 for ticks, n, longest in times.values())


def test_the_excerpt_starts_over_with_the_core_set_up_anew(program):
    p = program("whole-10")
    want = _reference(p)
    p.dumps(1, 68000, 3)
    p.second()
    # a store or a clock kept from the first pass would give the second its epochs and
    # fixes from the first set on
    assert p.records == [*want[1:], *want, want[0]]
    assert _report(p).restarts == 2 and 2 * 303 < _report(p).sets < 3 * 303


def _streams(header):
    """The excerpt's tracks by name, each its stream of record."""
    streams = record_sessions.streams_of("parked")
    return {name: streams[name] for name, _ in header.tracks}


def _model(p, streams, hz: int = 10) -> list[bytes]:
    header, sets = gen_session.excerpt(
        *session.read(record_sessions.session_file("parked-100ms")), hz, SHORT
    )
    log = session.log(header, session.run(header, sets, streams))
    return [obslog.frame(kind, payload) for _, kind, payload in obslog.split(log)[0]]


def _until_set(p, count: int, sets: int) -> int:
    """Hand the program dumps, a strobe after each count, until the chain has taken `sets`
    sets: every slot has then had its dump under way at the last of them and no other. The
    next count."""
    while _report(p).sets < sets:
        p.dumps(count, 1, 1)
        count += 1
    return count


def test_a_short_excerpt_gives_its_own_log(program):
    p = program("short", obs_dumps=SHORT)
    header, sets = gen_session.excerpt(
        *session.read(record_sessions.session_file("parked-100ms")), 10, SHORT
    )
    want = _reference(p)
    assert want == _model(p, _streams(header)) and len(sets) == 130
    p.dumps(1, 13100, 1)
    p.second()
    assert p.records == [*want[1:], want[0]] and "E" in _kinds(want)


def test_a_lost_dump_and_a_late_commit_reach_the_core(program):
    p = program("short", obs_dumps=SHORT)
    header, sets = gen_session.excerpt(
        *session.read(record_sessions.session_file("parked-100ms")), 10, SHORT
    )
    streams = _streams(header)
    plain = _model(p, streams)
    # after set 120 slot 1 loses two dumps, and a commit of slot 6 is late
    count = _until_set(p, 1, 121)
    told = {}
    for slot, name, lost, late in ((1, header.tracks[1][0], 2, 0), (6, header.tracks[6][0], 0, 1)):
        h, records = streams[name]
        r = records.copy()
        i = sets[120].slots[slot].epoch + 1  # the record of the dump after the one under way
        assert r["epoch"][i] == i + 1 - int(h.skip_first)
        r["events"][i + lost] |= (loop.EV_GAP if lost else 0) | (loop.EV_LATE if late else 0)
        r["gap"][i + lost] = lost
        told[name] = (h, np.delete(r, slice(i, i + lost)))
    p.verdict(6, count - 1, False)
    p.dump(1, count, lost=2)
    p.dumps(count, 1, 1, slots=0x3FF & ~2)
    p.dumps(count + 1, 13100 - count, 1)
    lines = p.second()
    want = _model(p, streams | told)
    # what the model's receiver makes of the same: the two slots' flags in the epochs after
    assert want != plain and _kinds(want) == _kinds(plain)
    assert p.records[: len(want) - 1] == want[1:]
    (o,) = _lines(lines)["O"]
    assert dict(zip(O, o, strict=True)) | {"sec": 0, "dumps": 0, "sets": 0} == {
        "sec": 0, "dumps": 0, "sets": 0, "epochs": _kinds(want).count("E"), "fixes": 0, "records": len(want) + 1,
        "dropped": 0, "restarts": 1, "lost": 2, "late": 1,
    }  # fmt: skip


def test_a_changed_word_by_an_escape_gives_the_same_log(program):
    def escape(text: str) -> str:
        # slot 0's word after its fourth dump, written out in the escapes' list
        h, records = record_sessions.streams_of("parked")[gen_session.TRACKS[0]]
        rows = text.split("session_l1_0[", 1)[1].split("{", 5)
        assert rows[5].split("}")[0].split(", ")[1] != str(gen_session.ESCAPE)
        prompt = rows[5].split(",")[0]
        old = "{" + rows[5].split("}")[0] + "}"
        word = int(records["carr_step"][int(h.skip_first) + 3])
        assert text.count("static const uint32_t session_escapes_0[1] = {\n    0,\n};") == 1
        text = text.replace("static const uint32_t session_escapes_0[1] = {\n    0,\n};",
                            f"static const uint32_t session_escapes_0[1] = {{\n    0x{word:08X}u,\n}};")  # fmt: skip
        head, rest = text.split("session_l1_0[", 1)
        return head + "session_l1_0[" + rest.replace(old, f"{{{prompt}, {gen_session.ESCAPE}}}", 1)

    p = program("escape", obs_dumps=SHORT, obs_damage=escape)
    assert f", {gen_session.ESCAPE}}}" in (p.directory / "session.h").read_text()
    want = _reference(p)
    p.dumps(1, 13100, 1)
    p.second()
    assert p.records == [*want[1:], want[0]]


def test_a_full_console_drops_whole_records_and_counts_them(program):
    p = program("short", obs_dumps=SHORT)
    want = _reference(p)
    count = _until_set(p, 1, 121)
    p.second()
    before = len(p.records)
    assert 0 < before < len(want) - 1 and p.records == want[1 : 1 + before]
    # room for the next epoch and half its fix: the fix is dropped whole, the epoch after
    # it with its fix too, and the text goes on
    sizes = [len(f) for f in want[1 + before :]]
    p.lib.service_host_frame_room(sizes[0] + sizes[1] // 2)
    count = _until_set(p, count, 123)
    lines = p.second()
    assert p.records == want[1 + before : 2 + before]
    (o,) = _lines(lines)["O"]
    o = dict(zip(O, o, strict=True))
    assert (o["records"], o["dropped"]) == (1 + before + 1, 3)
    # with room again the records go on from where the chain is
    p.lib.service_host_frame_room(1 << 18)
    _until_set(p, count, 124)
    p.second()
    assert p.records == want[5 + before : 7 + before]


def test_a_strobe_that_finds_a_slot_short_of_its_dump_is_kept(program):
    p = program("short", obs_dumps=SHORT)
    # no strobe: the slots wait at the first set
    p.dumps(1, 500, 0)
    r = _report(p)
    assert (r.sets, r.dumps) == (0, 10 * 100)
    p.lib.obsx_strobe()
    assert p.lib.obsx_waiting() == 1 and p.lib.obsx_work() == 1 and p.lib.obsx_work() == 0
    assert _report(p).sets == 1
    # a strobe that comes before the slots have their dumps: the set is taken with the
    # last slot's dump, and one strobe gives one set
    p.dumps(501, 50, 0)
    p.lib.obsx_strobe()
    assert p.lib.obsx_waiting() == 0
    p.dumps(551, 49, 0)
    assert (_report(p).sets, _report(p).dumps) == (1, 10 * 199)
    p.dumps(600, 1, 0, slots=0x1FF)
    assert p.lib.obsx_waiting() == 0
    p.dumps(600, 1, 0, slots=0x200)
    assert _report(p).sets == 2
    p.dumps(601, 300, 0)
    assert (_report(p).sets, _report(p).dumps) == (2, 10 * 300)


def test_a_slot_past_the_excerpt_s_is_left_alone(program):
    p = Program(program("short", obs_dumps=SHORT).directory.parent / "two", obs=10, obs_dumps=SHORT,
                obs_tracks=("parked-L1CA-26", "parked-L5-26"))  # fmt: skip
    want = _reference(p)
    assert obslog.header(obslog.parse(want[0])[0]).slots == 2
    p.dumps(1, 13100, 1)
    p.second()
    # the program's other eight slots' dumps are no part of the chain
    assert p.records == [*want[1:], want[0]] and 2 * 12900 < _report(p).dumps <= 2 * 13100
