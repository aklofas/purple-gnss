"""The observation chain in the service program, on the host without a link: the program is
handed its dumps and told of its strobes as the pass does it, and the records it puts on its
console are compared with the log the model writes of the same excerpt of a session of
record, byte for byte."""

import ctypes
import re
import sys
from ctypes import c_uint32
from dataclasses import replace

import numpy as np
import pytest
from conftest import FIRMWARE, REPO, needs_record

sys.path.insert(0, str(FIRMWARE / "tools"))
sys.path.insert(0, str(REPO / "fpga" / "model" / "tests"))

import record_sessions

import check_service
import gen_session
from fpgamodel import loop, obs, obslog, regmap, session
from linklib import OK
from servicelib import REQ_SET, Program, Request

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


def test_the_program_counts_how_far_past_its_strobe_a_set_comes(program):
    p = program("late", obs_dumps=SHORT, set_read=1)
    cfg = p.cfg

    def read(seq: int, latched: list[int]) -> None:
        """The program's next request for a set, answered with these latched dump counts."""
        p.lib.service_host_advance(100_000)
        r = Request.from_address(cfg.next_request(cfg.request_ctx))
        assert r.kind == REQ_SET
        for k, n in enumerate(latched):
            r.set.out[k].dump_cnt = n
        r.set.seq = seq
        cfg.request_done(cfg.request_ctx, ctypes.addressof(r), OK)

    def line(lines: list[str]) -> list[int]:
        (s,) = _lines(lines)["OS"]
        return [s[0], s[1], *(v - (1 << 32) if v >> 31 else v for v in s[2:])]

    # no slot has had a dump: there is nothing to count the set by
    read(1, [0] * 10)
    # every slot's fortieth dump is handed out; at the strobe the fortieth was under way
    # in eight slots, the thirty-first in slot 3, and slot 7 has five to go to its own
    p.dumps(1, 40)
    read(2, [39, 39, 39, 30, 39, 39, 39, 44, 39, 39])
    # the same set read again is not a set
    read(2, [0] * 10)
    p.dumps(41, 20)
    read(3, [42] * 10)
    # two sets, their latest slots 9 and 17 dumps on
    assert line(p.second()) == [1, 2, 26, 9, 17]
    # a second without a set, one whose set is late in every slot, and one whose set
    # waits for its dumps in every slot
    assert line(p.second()) == [2, 0, 0, 0, 0]
    read(4, [50] * 10)
    assert line(p.second()) == [3, 1, 9, 9, 9]
    read(5, [63] * 10)
    assert line(p.second()) == [4, 1, -4, -4, -4]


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
    # the first slot is waited for as the last one is
    p.lib.obsx_strobe()
    assert p.lib.obsx_work() == 1 and _report(p).sets == 3
    p.dumps(901, 100, 0, slots=0x3FE)
    p.lib.obsx_strobe()
    assert p.lib.obsx_waiting() == 0 and p.lib.obsx_work() == 0
    p.dumps(901, 99, 0, slots=1)
    assert (_report(p).sets, _report(p).dumps) == (3, 10 * 400 - 1)
    p.dumps(1000, 1, 0, slots=1)
    assert (_report(p).sets, _report(p).dumps) == (4, 10 * 400)


def test_a_slot_past_the_excerpt_s_is_left_alone(program):
    p = Program(program("short", obs_dumps=SHORT).directory.parent / "two", obs=10, obs_dumps=SHORT,
                obs_tracks=("parked-L1CA-26", "parked-L5-26"))  # fmt: skip
    want = _reference(p)
    assert obslog.header(obslog.parse(want[0])[0]).slots == 2
    # nor is a late commit of the first slot past the excerpt's
    p.verdict(2, 0, False)
    p.dumps(1, 13100, 1)
    p.second()
    # the program's other eight slots' dumps are no part of the chain
    assert p.records == [*want[1:], want[0]] and 2 * 12900 < _report(p).dumps <= 2 * 13100
    assert _report(p).late == 0


def test_an_excerpt_of_l1_slots_alone_gives_its_own_log(program):
    p = Program(program("short", obs_dumps=SHORT).directory.parent / "l1", obs=10, obs_dumps=SHORT,
                obs_tracks=gen_session.TRACKS[:5])  # fmt: skip
    want = _reference(p)
    assert obslog.header(obslog.parse(want[0])[0]).slots == 5
    p.dumps(1, 13100, 1)
    p.second()
    # no slot after the L1 ones: the last of them is the last whose blocks are looked for
    assert p.records == [*want[1:], want[0]] and _kinds(want).count("B") == 5
    assert _kinds(want).count("F") == _kinds(want).count("E") > 0


def _epoch(frames: list[bytes], seq: int):
    (epoch,) = (e for e in obslog.epochs(obslog.parse(b"".join(frames))[0]) if e.seq == seq)
    return epoch


def test_a_set_whose_dump_under_way_was_lost_is_formed_from_the_next_result(program):
    p = program("short", obs_dumps=SHORT)
    header, sets = gen_session.excerpt(
        *session.read(record_sessions.session_file("parked-100ms")), 10, SHORT
    )
    plain = _reference(p)
    count = _until_set(p, 1, 121)
    # each slot's dumps so far, and a hundred more to each set after
    had = [sets[120].slots[k].epoch for k in range(10)]
    assert _report(p).dumps == sum(had)
    assert [sets[121].slots[k].epoch for k in range(10)] == [n + 100 for n in had]
    assert [sets[122].slots[k].epoch for k in range(10)] == [n + 200 for n in had]
    # slot 2 loses its dump under way at the next set and the two after it
    p.dumps(count, 99, 0)
    p.dump(2, count + 99, lost=3)
    p.dumps(count + 99, 1, 1, slots=0x3FF & ~4)
    assert (_report(p).sets, _report(p).lost, _report(p).dumps) == (122, 3, sum(had) + 10 * 100)
    # three dumps of its part of the excerpt were passed over: it has 96 to the next set
    _until_set(p, count + 100, 123)
    assert _report(p).dumps == sum(had) + 10 * 200 - 3
    p.second()
    assert _kinds(p.records) == _kinds(plain[1 : 1 + len(p.records)])
    got, want = _epoch(p.records, sets[121].seq), _epoch(plain, sets[121].seq)
    track = header.tracks[2][0]
    mine = [c.prn == int(track[-2:]) and c.signal == "L1CA" for c in want.cells]
    assert sum(mine) == 1 and len(got.cells) == len(want.cells)
    for c, w, lossy in zip(got.cells, want.cells, mine, strict=True):
        # the lost dump's observation says so, its pseudorange and its phase the latches'
        assert c.lost == lossy and not w.lost
        assert (c.pseudorange, c.phase) == (w.pseudorange, w.phase)
        assert lossy or c == w
        # The excerpt holds the Doppler and the C/N0 of the dump under way alone, and that
        # dump was lost: the cell has neither, where a receiver gives the next result's.
        # Such a run is not held to the receiver's log.
        assert not lossy or ((c.doppler, c.cn0) == (0.0, 0.0) and w.doppler != 0.0 and w.cn0 > 0.0)


def test_dumps_lost_past_the_excerpt_s_end_leave_its_last_dump(program):
    p = program("short", obs_dumps=SHORT)
    header, sets = gen_session.excerpt(
        *session.read(record_sessions.session_file("parked-100ms")), 10, SHORT
    )
    streams = _streams(header)
    count = _until_set(p, 1, len(sets) - 1)
    # slot 3 has two dumps of its part left and loses five: one is passed over, and the
    # last one, under way at the last set, tells of the five
    p.dumps(count, 98, 0)
    p.dump(3, count + 98, lost=5)
    p.dumps(count + 98, 2, 1, slots=0x3FF & ~8)
    lines = p.second()
    name = header.tracks[3][0]
    h, records = streams[name]
    last = sets[-1].slots[3].epoch  # the record of that dump
    r = records.copy()
    r["events"][last] |= loop.EV_GAP
    r["gap"][last] = 5
    want = _model(p, streams | {name: (h, np.delete(r, last - 1))})
    assert p.records == [*want[1:], want[0]]
    (o,) = _lines(lines)["O"]
    o = dict(zip(O, o, strict=True))
    assert (o["sets"], o["restarts"], o["lost"]) == (len(sets), 1, 5)
    assert o["dumps"] == sum(m.epoch for m in sets[-1].slots.values()) - 1


def _no_interval(text: str) -> str:
    return text.replace("#define SESSION_INTERVAL_MS 100u", "#define SESSION_INTERVAL_MS 0u")


def _prn_past_a_byte(text: str) -> str:
    parts = text.split(".prn = ")
    assert len(parts) == 11
    return ".prn = ".join(parts[:3]) + ".prn = 9" + ".prn = ".join(parts[3:])  # slot 2's


def _chip_past_the_code(text: str) -> str:
    """The excerpt's set 122 with slot 0's code phase at the end of its code."""
    rows = list(re.finditer(r"ull, \d+u, 0x000003FFu, \{\n        \{0x[0-9A-F]{8}u, (\d+)u, ", text))
    assert len(rows) == 130  # every set holds every slot
    at = rows[122]
    return text[: at.start(1)] + "4092" + text[at.end(1) :]


@pytest.mark.parametrize(
    "name, options, line",
    [
        # nine slots served, and the excerpt has ten: the tenth's dump under way would
        # never come and no set would go into the core
        ("few", {"slots": ("--short", "5", "--long", "4", "--short-len", "64", "--long-len", "128")},
         "REFUSED OBS_SLOTS 0x00000009"),
        ("interval", {"obs_damage": _no_interval}, "REFUSED OBS_INIT 0x00000000"),
        ("prn", {"obs_damage": _prn_past_a_byte}, "REFUSED OBS_SLOT 0x00000002"),
    ],
)  # fmt: skip
def test_a_chain_that_cannot_start_refuses_the_setup(builds, name, options, line):
    needs_record()
    p = Program(builds / name, obs=10, obs_dumps=SHORT, setup=-1, **options)
    assert p.first[-1] == line and p.first[-2].startswith("SERVICE ")
    assert p.records == []  # nor is a log begun


def test_a_set_the_core_refuses_ends_the_run_with_its_line(builds):
    needs_record()
    p = Program(builds / "chip", obs=10, obs_dumps=SHORT, obs_damage=_chip_past_the_code)
    lib = p.lib
    want = _reference(Program(builds / "short", obs=10, obs_dumps=SHORT))
    count = _until_set(p, 1, 122)
    had = _report(p).dumps
    p.console()
    before = p.records
    assert before == want[1 : 1 + len(before)] and _kinds(before).count("E") > 1
    # the next set is not the core's to take: nothing more goes into the chain
    p.dumps(count, 300, 1)
    assert (_report(p).sets, _report(p).dumps) == (123, had + 10 * 100)
    assert lib.service_done() == 0
    lib.service_host_advance(1000)
    assert lib.service_second() == 0 and lib.service_done() == 1
    assert p.console() == ["SET_FAILED 0x0000007A"] and p.records == []


def test_a_core_of_one_slot_builds_and_runs(builds):
    # one slot gives no epoch: its log is the header, a block and an event
    needs_record()
    p = Program(builds / "one", obs=10, obs_dumps=SHORT, obs_tracks=gen_session.TRACKS[:1],
                defines=("-DOBS_SLOTS=1",))  # fmt: skip
    want = _reference(p)
    p.dumps(1, 13100, 1)
    p.second()
    assert p.records == [*want[1:], want[0]] and _kinds(want) == "HBV" and _report(p).dropped == 0


MADE = (*gen_session.TRACKS[:9], "parked-E5A-07")


def _made():
    """A short excerpt with what no track of the session of record has: its header, its
    latch sets and its streams. Slot 0 fades from dump 12400 to the end. Slot 3's first
    dump is a whole one. Slot 4 is not in the first set. Slot 5 has its first sum from
    dump 12450 on near the wrap, slot 7 loses its secondary code at dump 12500, slot 8's
    window at dump 11999 has no lock, and slot 9's secondary code was found five dumps
    past a multiple of its length."""
    header, sets = gen_session.excerpt(
        *session.read(record_sessions.session_file("parked-100ms")), 10, SHORT, MADE
    )
    streams = {name: (h, r.copy()) for name, (h, r) in _streams(header).items()}
    assert all(h.skip_first for h, _ in streams.values())
    dumps = [streams[name][1][1:] for name in MADE]  # each slot's records by dump
    dumps[0]["fading"][12400:] = 1
    near = 12450 + int(np.flatnonzero(dumps[5]["events"][12450:] & loop.EV_SUM)[0])
    assert dumps[5]["phase_valid"][near] and abs(dumps[5]["phase_error"][near]) < obs.NEAR_WRAP
    dumps[5]["phase_error"][near] = obs.NEAR_WRAP
    dumps[7]["events"][12500] |= loop.EV_SYNC_DROPPED
    assert dumps[8]["events"][11999] & loop.EV_WINDOW
    assert dumps[8]["phase_lock"][11999] >= gen_session.PLI_LOCKED
    dumps[8]["phase_lock"][11999] = 0.0
    assert set(dumps[9]["sync_origin"][(dumps[9]["events"] & loop.EV_SYNC) != 0] % 100) == {5}
    h, _ = streams[MADE[3]]
    streams[MADE[3]] = (replace(h, skip_first=False), dumps[3])
    sets = [
        session.LatchSet(s.seq, s.sample, s.slots | {3: replace(s.slots[3], epoch=s.slots[3].epoch - 1)})
        for s in sets
    ]  # fmt: skip
    sets[0] = session.LatchSet(sets[0].seq, sets[0].sample, {k: m for k, m in sets[0].slots.items() if k != 4})
    return header, sets, streams


def test_a_session_made_by_hand_gives_the_model_s_log(program):
    header, sets, streams = _made()
    text, _ = gen_session.header_text(header, sets, streams)
    p = Program(program("short", obs_dumps=SHORT).directory.parent / "made", obs=10, obs_dumps=SHORT,
                obs_tracks=MADE, obs_damage=lambda _: text)  # fmt: skip
    log = session.log(header, session.run(header, sets, streams))
    want = [obslog.frame(kind, payload) for _, kind, payload in obslog.split(log)[0]]
    # the marks show in the log: it is not the one of the tracks as they were recorded
    assert want != _reference(p) and _kinds(want) == _kinds(_reference(p))
    # the slot that is not in the first set takes no dump before it
    p.dumps(1, 150, 0)
    assert (_report(p).sets, _report(p).dumps) == (0, 9 * 100)
    p.lib.obsx_strobe()
    assert p.lib.obsx_work() == 1
    # two passes: the fade under way at the excerpt's end is over when it starts over
    p.dumps(151, 2 * 13100, 1)
    p.second()
    assert p.records == [*want[1:], *want, want[0]]
