"""The session file (`fpgamodel.session`): what is written is read back, a file that is
not a whole session of this version is refused by name, and the strobes a header names.
Then the two drivers of the rules, each on an input made by hand: a session's latch sets
beside its streams, and tracks of `pyrx`."""

import zlib
from dataclasses import replace
from types import SimpleNamespace

import handmade
import numpy as np
import pytest

from fpgamodel import session, stream
from fpgamodel.channel import Measurement
from fpgamodel.loop import ENDED_GAP, ENDED_LOCK, ENDED_SUM, EV_GAP, EV_WINDOW
from fpgamodel.obs import (
    CAUSE_FIRST,
    CAUSE_WRAP,
    EVT_CLOCK_SET,
    EVT_SEQ_REPEAT,
    EVT_TRACK_END,
    LLI_SLIP,
    M_PER_MS,
    TRAVEL_MS,
    Clock,
)

TRACKS = (
    ("parked-L1CA-04", "11" * 32),
    ("parked-L1CA-09", "22" * 32),
    ("parked-L5-04", "33" * 32),
    ("parked-L5-18", "44" * 32),
    ("parked-E5A-13", "55" * 32),
)
HEADER = session.Header(
    "parked", 100, False, 24_000_000, 1, 30_271_580, 288_000_000, 2_400_000, 2_400_000, TRACKS
)


def made_sets():
    return [
        session.LatchSet(0, 2_400_000, {}),
        session.LatchSet(1, 4_800_000, {0: Measurement(2**32 - 1, 7, 4091, 199, 0)}),
        session.LatchSet(
            2**32 - 1,
            2**48 - 1,
            {4: Measurement(1, 2, 3, 2**32 - 1, 0), 2: Measurement(5, 6, 7, 8, 0)},
        ),
    ]


def test_what_is_written_is_read_back(tmp_path):
    path = tmp_path / "made.session"
    session.write(path, HEADER, made_sets())
    header, sets = session.read(path)
    assert header == HEADER and sets == made_sets()
    session.write(path, HEADER, [])
    assert session.read(path) == (HEADER, [])
    # a strobe on the core's first sample
    session.write(path, HEADER, [session.LatchSet(0, 0, {})])
    assert session.read(path)[1] == [session.LatchSet(0, 0, {})]


def test_a_slot_a_set_holds_is_flagged_with_a_one(tmp_path):
    path = tmp_path / "made.session"
    session.write(path, HEADER, made_sets())
    at = session.HEADER.itemsize + len(TRACKS) * session.TRACK.itemsize
    rows = np.frombuffer(path.read_bytes(), session.set_dtype(len(TRACKS)), 3, at)
    assert rows["present"].tolist() == [[0, 0, 0, 0, 0], [1, 0, 0, 0, 0], [0, 0, 1, 0, 1]]


def test_names_as_long_as_their_fields_are_kept(tmp_path):
    path = tmp_path / "made.session"
    for name in ("p", "p" * 16):
        tracks = (("t" * 16 + "-L1CA-04", "11" * 32), ("u-L5-4", "22" * 32))
        header = replace(HEADER, set_name=name, tracks=tracks)
        session.write(path, header, made_sets()[:2])
        assert session.read(path) == (header, made_sets()[:2])


def test_the_shortest_file_is_a_header_and_the_crc(tmp_path):
    path = tmp_path / "made.session"
    none = replace(HEADER, tracks=())
    session.write(path, none, [])
    assert len(path.read_bytes()) == session.HEADER.itemsize + 4
    assert session.read(path) == (none, [])


def test_a_dump_count_is_kept_as_the_core_counts_it(tmp_path):
    path = tmp_path / "made.session"
    session.write(path, HEADER, [session.LatchSet(0, 5, {1: Measurement(1, 2, 3, 2**32 + 9, 77)})])
    assert session.read(path)[1][0].slots == {1: Measurement(1, 2, 3, 9, 0)}


@pytest.mark.parametrize(
    "change, reason",
    [
        (lambda d: b"PGLS" + d[4:], "not a session file"),
        (lambda d: d[:40], "cut short"),
        (lambda d: d[: session.HEADER.itemsize + 3], "shorter than a header"),
        (lambda d: d[:-9], "cut short or not whole"),
        (lambda d: d + b"\x00", "cut short or not whole"),
        (lambda d: d[:100] + bytes([d[100] ^ 1]) + d[101:], "damaged"),
        (lambda d: d[:-1] + bytes([d[-1] ^ 0x80]), "damaged"),
    ],
)
def test_a_file_that_is_not_a_whole_session_is_refused(tmp_path, change, reason):
    path = tmp_path / "made.session"
    session.write(path, HEADER, made_sets())
    path.write_bytes(change(path.read_bytes()))
    with pytest.raises(ValueError, match=reason) as refused:
        session.read(path)
    assert "made.session" in str(refused.value)


def rewritten(path, at: int, new: bytes) -> None:
    """The file with `new` at the byte `at` and the CRC of the result."""
    data = bytearray(path.read_bytes()[:-4])
    data[at : at + len(new)] = new
    path.write_bytes(bytes(data) + zlib.crc32(bytes(data)).to_bytes(4, "little"))


def field(name: str) -> int:
    return session.HEADER.fields[name][1]


NAME1 = session.HEADER.itemsize + session.TRACK.itemsize  # the second track's name


@pytest.mark.parametrize(
    "at, new, reason",
    [
        (field("grid_ms"), bytes(4), "a grid_ms of 0"),
        (field("fs_num"), bytes(8), "a fs_num of 0"),
        (field("fs_den"), bytes(8), "a fs_den of 0"),
        (field("free_step"), bytes(8), "a free_step of 0"),
        (field("set"), b"\xff", "a name is not UTF-8"),
        (NAME1, b"\xff", "a name is not UTF-8"),
        (NAME1, b"parked".ljust(24, b"\0"), "'parked' names no track"),
        (NAME1, b"parked-L1CA-x9".ljust(24, b"\0"), "names no track"),
        (NAME1, b"parked-L9-09".ljust(24, b"\0"), "names no track"),
        # a count of tracks no layout could be made of
        (field("tracks"), (200_000_000).to_bytes(4, "little"), "cut short or not whole"),
    ],
)
def test_a_whole_file_whose_header_no_session_has_is_refused(tmp_path, at, new, reason):
    path = tmp_path / "made.session"
    session.write(path, HEADER, made_sets())
    rewritten(path, at, new)
    with pytest.raises(ValueError, match=reason) as refused:
        session.read(path)
    assert "made.session" in str(refused.value)


def test_another_version_is_refused(tmp_path):
    path = tmp_path / "made.session"
    session.write(path, HEADER, made_sets())
    data = bytearray(path.read_bytes()[:-4])
    data[4] = session.VERSION + 1
    path.write_bytes(bytes(data) + zlib.crc32(bytes(data)).to_bytes(4, "little"))
    with pytest.raises(ValueError, match=f"version {session.VERSION + 1}"):
        session.read(path)


def test_what_does_not_fit_is_not_written(tmp_path):
    path = tmp_path / "made.session"
    for seq, sample in ((2**32, 5), (-1, 5), (0, 2**48), (0, -1)):
        with pytest.raises(ValueError, match="as the core counts"):
            session.write(path, HEADER, [session.LatchSet(seq, sample, {})])
    m = Measurement(1, 2, 3, 4, 0)
    for slots in ({-1: m}, {len(TRACKS): m}, {0: replace(m, carr_phase=2**32)}, {0: replace(m, chip_q=-1)}):
        with pytest.raises(ValueError, match="does not fit the session"):
            session.write(path, HEADER, [session.LatchSet(0, 5, slots)])
    for change in ({"grid_ms": 2**32}, {"clock_sample": -1}, {"fs_num": 2**64}, {"clock_ms": 2**32}):
        with pytest.raises(ValueError, match=f"{next(iter(change))} .* does not fit the header"):
            session.write(path, replace(HEADER, **change), [])
    long_name = (("x" * 25, "11" * 32),)
    no_name = (("", "11" * 32),)
    for header, reason in (
        (session.Header("", 100, False, 24_000_000, 1, 0, 0, 0, 1, TRACKS), "name"),
        (session.Header("p" * 17, 100, False, 24_000_000, 1, 0, 0, 0, 1, TRACKS), "name"),
        (session.Header("parked", 100, False, 24_000_000, 1, 0, 0, 0, 1, long_name), "name"),
        (session.Header("parked", 100, False, 24_000_000, 1, 0, 0, 0, 1, no_name), "name"),
        (
            session.Header("parked", 100, False, 24_000_000, 1, 0, 0, 0, 1, (("a", "11" * 31),)),
            "digest",
        ),
    ):
        with pytest.raises(ValueError, match=reason):
            session.write(path, header, [])
    assert not path.exists()


def test_the_strobes_run_free_to_the_clock_and_then_on_its_grid():
    # the clock reads 30,271,580 ms at the 120th free strobe: the next strobe is 20 ms on
    got = session.strobes(HEADER, 300_000_000)
    free = list(range(2_400_000, 288_000_001, 2_400_000))
    grid = [288_000_000 + 20 * 24_000 + i * 2_400_000 for i in range(5)]
    assert got == free + grid and grid[-1] < 300_000_000 <= grid[-1] + 2_400_000
    clock = HEADER.clock
    assert [clock.at(s) for s in grid[:2]] == [(30_271_600, 0), (30_271_700, 0)]
    # a clock on the grid already: the grid goes on one interval later
    on = session.Header(
        "parked", 1000, False, 24_000_000, 1, 30_272_000, 48_000_000, 24_000_000, 24_000_000, TRACKS
    )
    assert session.strobes(on, 100_000_000) == [24_000_000, 48_000_000, 72_000_000, 96_000_000]
    # before the clock's strobe the strobes are the free ones alone
    assert session.strobes(HEADER, 7_200_001) == [2_400_000, 4_800_000, 7_200_000]
    assert session.strobes(HEADER, 7_200_000) == [2_400_000, 4_800_000]
    # the first free strobe need not be a whole number of steps from sample 0
    odd = replace(HEADER, clock_sample=5_800_000, free_first=1_000_000)
    assert session.strobes(odd, 6_280_001) == [1_000_000, 3_400_000, 5_800_000, 6_280_000]


def test_strobes_that_cannot_be():
    off = session.Header(
        "parked", 100, False, 24_000_000, 1, 0, 288_000_001, 2_400_000, 2_400_000, TRACKS
    )
    with pytest.raises(ValueError, match="none of the free strobes"):
        session.strobes(off, 300_000_000)
    odd = session.Header("parked", 1, False, 16_367_600, 1, 0, 0, 0, 16_368, TRACKS)
    with pytest.raises(ValueError, match="no whole number of samples"):
        session.strobes(odd, 1_000_000)


def test_a_clock_that_reads_no_whole_millisecond_on_a_sample_is_refused():
    # 16,367,600 Hz is 81,838 samples in 5 ms: with the clock on an odd millisecond no
    # sample is a multiple of the grid
    odd = session.Header("parked", 5, False, 16_367_600, 1, 3, 0, 0, 81_838, TRACKS)
    with pytest.raises(ValueError, match="no whole number of samples in a millisecond"):
        session.strobes(odd, 1_000_000)


def test_the_slots_and_the_l5_slots_partners():
    by_slot, partners = session.slots(HEADER)
    assert by_slot == {0: ("L1CA", 4), 1: ("L1CA", 9), 2: ("L5", 4), 3: ("L5", 18), 4: ("E5A", 13)}
    assert partners == {2: 0}  # PRN 18 has no L1 C/A slot; an E5a slot takes none
    # a track's name is read from its end: the set's own name may hold a dash
    assert session.parse("car-roof-L5-18") == ("L5", 18)


# The two drivers, on inputs made by hand. In both, the prompts of a GPS L1 C/A slot
# carry subframes from the dump START on, the first with the TOW count COUNT, and its tag
# comes with the dump START + 7199, the last of the second header. The clock is set to a
# transmit time and the nominal travel time, which makes it read MS0 ms of the week at
# the first sample.

P = 24_000  # samples a millisecond
START, COUNT = 1568, 100
MS0 = (COUNT - 1) * 6000 - START + TRAVEL_MS
WORD = 2**30 + 2**17  # a carrier step word: a quarter of the sample rate and 2^-15 of it
PASSES = 2**48 - 7325 * 2**15  # a sample count that passes its 48 bits 10 s later


def made_prompts(subframes: int, dumps: int) -> np.ndarray:
    frames = handmade.subframes(COUNT, subframes)
    return handmade.lnav_prompts(frames, START % 20, START)[:dumps]


def made_stream(prn: int, dumps: int, skip_first: bool):
    """The stream of an L1 C/A loop: `dumps` whole dumps, every lock window locked, the
    step word WORD from the start on; with `skip_first`, the record of a partial dump
    before them, which carries the start word again."""
    doppler0 = 2**17 / 2**32 * 24e6
    header = stream.Header(
        2, "L1CA", prn, 24e6, 6e6, doppler0, 45.0, skip_first, ("00" * 32, "00" * 32), ""
    )
    records = np.zeros(skip_first + dumps, dtype=stream.RECORD_V2)
    records["carr_step"], records["doppler"], records["cn0"] = WORD, doppler0, 45.0
    whole = records[skip_first:]
    whole["epoch"] = np.arange(1, dumps + 1)
    whole["sums"][:, 2] = made_prompts(2, dumps)
    whole["events"] = np.where(whole["epoch"] % 1000 == 0, EV_WINDOW, 0)
    whole["phase_valid"], whole["lock_valid"], whole["phase_lock"] = 1, 1, 0.9
    return header, records


def made_session(base: int):
    """(Header, latch sets, streams) of two L1 C/A slots under a strobe every 100 ms from
    the session's sample 6,000 on, at which the core's sample count is `base` more.
    Slot 0's dump n begins at sample 24,000 n. Slot 1's loop skipped half a period, so
    its dump n begins at 12,000 + 24,000 n, and the first strobe finds it in that half.
    The NCOs run at WORD from phase 0 at sample 0 (`base` is a multiple of 2^15, which
    leaves every latched phase as it is)."""
    names = ("made-L1CA-07", "made-L1CA-09")
    streams = {names[0]: made_stream(7, 10_300, False), names[1]: made_stream(9, 10_300, True)}
    sets = []
    for i in range(103):
        sample = 6000 + 100 * P * i
        phase = WORD * sample % 2**32
        # a quarter and three quarters of the way through a period; the count of dumps
        # is one more for the slot whose loop skipped one
        slots = {
            0: Measurement(phase, 0, 1023, 100 * i, 0),
            1: Measurement(phase, 0, 3069, 100 * i, 0),
        }
        sets.append(session.LatchSet(i, (base + sample) % 2**48, slots))
    first = base + 6000 + 100 * P * 88  # the first strobe after the tag
    tracks = tuple((name, "00" * 32) for name in names)
    header = session.Header(
        "made", 100, False, 24_000_000, 1, MS0 + 8800, first, base + 6000, 100 * P, tracks
    )
    return header, sets, streams


def test_the_rules_on_none_of_the_header_s_tracks_give_no_epoch():
    header, tracks = made_tracks(0.0)
    assert session.from_tracks(header, {}) == []
    assert session.from_tracks(header, {"made-L1CA-11": next(iter(tracks.values()))}) == []


@pytest.mark.parametrize("base", [0, PASSES])
def test_a_session_made_by_hand_through_the_rules(base):
    header, sets, streams = made_session(base)
    # with the second base the core's count starts again between two strobes
    assert (sets[100].sample > sets[101].sample) == (base == PASSES)
    records = session.run(header, sets, streams)
    epochs = [content for kind, content in records if kind == session.REC_EPOCH]
    assert [e.seq for e in epochs] == list(range(88, 103))
    assert session.clock_of(header, sets[:2], streams) is None
    assert session.clock_of(header, sets, streams) == header.clock
    assert header.clock == Clock(601_300, base + 211_206_000, 24_000_000, 1)
    for e in epochs:
        sample = 6000 + 100 * P * e.seq
        assert (e.sample, e.ms) == (base + sample, MS0 + 100 * e.seq)
        first, second = e.cells
        assert (first.prn, second.prn) == (7, 9)
        # slot 0's period under way was sent TRAVEL_MS before the strobe's millisecond,
        # slot 1's one more, and the strobe is a quarter and three quarters into them
        assert first.pseudorange == (TRAVEL_MS - 0.25) * M_PER_MS
        assert second.pseudorange == (TRAVEL_MS + 1 - 0.75) * M_PER_MS
        # the carrier runs 2^-15 of a cycle a sample past the IF. Slot 0's turns are
        # counted from the first strobe, in the period of its dump 0, where the word in
        # force is the one its channel was started with; slot 1's from the second
        # strobe, 73 whole turns on, the first having found it in the half period its
        # loop skipped
        assert first.phase == -(sample / 2**15)
        assert second.phase == 73 - sample / 2**15
        told = (LLI_SLIP, CAUSE_FIRST) if e.seq == 88 else (0, 0)
        assert [(c.lli, c.causes) for c in e.cells] == [told, told]


@pytest.mark.parametrize("reason", [ENDED_GAP, ENDED_SUM])
@pytest.mark.parametrize("last", [9_540, -1])
def test_a_stream_that_ends_with_its_loop_s_end_without_a_dump_of_its_own(reason, last):
    # the ending record carries the number of the one before (0 where there is none); the
    # slot's channel counts on, and the sets that hold it are formed without it
    header, sets, streams = made_session(0)
    name = header.tracks[0][0]
    h, r = streams[name]
    end = np.concatenate([r[: last + 1], r[max(last, 0) :][:1]])
    end["ended"][-1], end["epoch"][-1] = reason, last + 1
    records = session.run(header, sets, {**streams, name: (h, end)})
    epochs = [content for kind, content in records if kind == session.REC_EPOCH]
    assert [e.seq for e in epochs] == list(range(88, 103))
    # set 95 has the dump 9,500 under way, set 96 the dump 9,600
    assert [[c.prn for c in e.cells] for e in epochs] == [
        [7, 9] if 100 * e.seq <= last else [9] for e in epochs
    ]
    events = [content for kind, content in records if kind == session.REC_EVENT]
    end_told = (EVT_TRACK_END, 0)
    assert sorted(events) == sorted([(EVT_CLOCK_SET, -1), end_told])
    # told at the first set after it
    told = next(i for i, (kind, content) in enumerate(records) if content == end_told)
    before = [c.seq for kind, c in records[:told] if kind == session.REC_EPOCH]
    assert before == (list(range(88, 96)) if last >= 0 else [])


def epochs_and_events(records):
    return (
        [content for kind, content in records if kind == session.REC_EPOCH],
        [content for kind, content in records if kind == session.REC_EVENT],
    )


@pytest.mark.parametrize("again", [94, 90], ids=["the last one", "one five back"])
def test_a_set_that_comes_again_is_reported_and_gives_no_epoch(again):
    # the second one of the two is counted over no time, or names periods whose carrier
    # words are no longer kept: either way it is a set out of order
    header, sets, streams = made_session(0)
    epochs, events = epochs_and_events(session.run(header, sets, streams))
    twice = session.run(header, sets[:95] + [sets[again]] + sets[95:], streams)
    assert epochs_and_events(twice) == (epochs, [*events, (EVT_SEQ_REPEAT, -1)])
    assert len(epochs) == 15


def test_a_strobe_in_a_lost_dump_takes_the_next_result():
    # slot 0 loses the dumps 9,498 to 9,502; set 95 has the dump 9,500 under way
    header, sets, streams = made_session(0)
    name = header.tracks[0][0]
    h, r = streams[name]
    told = np.concatenate([r[:9_498], r[9_503:]])
    told["lost"][9_498], told["gap"][9_498] = 5, 5
    told["events"][9_498] |= EV_GAP
    epochs, events = epochs_and_events(session.run(header, sets, {**streams, name: (h, told)}))
    assert [e.seq for e in epochs] == list(range(88, 103)) and events == [(EVT_CLOCK_SET, -1)]
    assert [[c.lost for c in e.cells] for e in epochs] == [[e.seq == 95, False] for e in epochs]
    assert epochs[95 - 88].cells[0].pseudorange == (TRAVEL_MS - 0.25) * M_PER_MS


def test_a_track_that_ends_between_two_sets_that_hold_its_slot_on():
    # slot 1's loop ends for its lock at the dump 9,540; its channel counts on
    header, sets, streams = made_session(0)
    name = header.tracks[1][0]
    h, r = streams[name]
    cut = r[: 1 + 9_540 + 1].copy()  # with the record of the first dump it skipped
    cut["ended"][-1] = ENDED_LOCK
    epochs, events = epochs_and_events(session.run(header, sets, {**streams, name: (h, cut)}))
    assert events == [(EVT_CLOCK_SET, -1), (EVT_TRACK_END, 1)]
    assert [[c.prn for c in e.cells] for e in epochs] == [
        [7, 9] if e.seq <= 95 else [7] for e in epochs
    ] and len(epochs) == 15


def test_the_data_sets_to_start_with_are_what_the_header_says():
    header, sets, streams = made_session(0)
    with pytest.raises(ValueError, match="made: 1 data sets to start with.*starts empty"):
        session.run(header, sets, streams, (object(),))
    with pytest.raises(ValueError, match="made: 0 data sets to start with.*starts loaded"):
        session.run(replace(header, warm=True), sets, streams)


def made_track(signal: str, prn: int, dumps: int, start: float, **marks):
    """What the rules' driver reads of a track of `pyrx`: dump k begins `start` s and
    k + 0.25 ms into the recording, so that a strobe on a whole millisecond falls three
    quarters of the way through the period of the dump before; the accumulated phase
    runs a quarter cycle a dump; every whole lock window locked, no mark but `marks`."""
    k = np.arange(dumps)
    t = start + (k + 0.25) / 1000
    track = SimpleNamespace(
        signal=signal,
        prn=prn,
        t=t,
        code_offset=t % 1e-3,
        carrier_phase=(k + 1) * 0.25,
        doppler=1000.0 + k,
        cn0=40.0 + k % 8,
        phase_lock=np.where(k < dumps // 1000 * 1000, 0.9, np.nan),
        held=None,
        carrier_error=np.full(dumps, np.nan),
        locked=True,
        sec_sync=None,
        sec_origin=0,
        sec_polarity=0,
        corr=np.zeros((dumps, 4), dtype=complex),
    )
    vars(track).update(marks)
    return track


def made_tracks(start: float):
    """(Header, tracks) of an L1 C/A slot and an E5a pilot of 15,201 dumps that begin
    `start` s into the recording, under a strobe every 100 ms. The pilot has its sync at
    the dump 6000 and a sum near the wrap at the dump 13,100; its lock windows from the
    dump 13,000 on are unlocked, and its track ended by loss of lock."""
    dumps = 15_201
    l1 = made_track("L1CA", 7, dumps, start)
    l1.corr[:, 0] = made_prompts(3, dumps)
    pilot = made_track(
        "E5A", 13, dumps, start, sec_sync=6000, sec_origin=6000, sec_polarity=1, locked=False
    )
    pilot.carrier_error[6020::20] = 0.01
    pilot.carrier_error[13_100] = 0.4
    pilot.phase_lock[13_000:15_000] = 0.1
    first = round(start * 24e6) + 100 * P
    tracks = (("made-L1CA-07", "00" * 32), ("made-E5A-13", "00" * 32))
    header = session.Header(
        "made", 100, False, 24_000_000, 1, MS0 + 100, first, first, 100 * P, tracks
    )
    return header, {"made-L1CA-07": l1, "made-E5A-13": pilot}


def test_tracks_made_by_hand_through_the_rules():
    epochs = session.from_tracks(*made_tracks(0.0))
    # from the first strobe after the tag to the last one before the tracks' last code
    # start, which is in the period of their last dump but one
    times = list(range(8800, 15_201, 100))
    assert [e.ms - MS0 for e in epochs] == times
    assert [(e.seq, e.sample) for e in epochs] == [(ms // 100 - 1, ms * P) for ms in times]
    marks = {}
    for e in epochs:
        ms = e.ms - MS0
        pilot, l1 = e.cells
        assert (pilot.signal, l1.signal) == ("E5A", "L1CA")
        for c in e.cells:  # the Doppler and the C/N0 of the dump under way
            assert (c.doppler, c.cn0) == (1000.0 + ms - 1, 40.0 + (ms - 1) % 8)
        assert l1.pseudorange == pytest.approx((TRAVEL_MS + 0.25) * M_PER_MS, abs=1e-3)
        assert l1.phase == pytest.approx(-(ms - 0.25) * 0.25, abs=1e-6)
        assert (l1.lli, l1.causes) == ((LLI_SLIP, CAUSE_FIRST) if ms == 8800 else (0, 0))
        if pilot.phase is None:
            marks[ms] = None
        else:
            assert pilot.phase == pytest.approx(-(ms - 0.25) * 0.25 - 0.25, abs=1e-6)
            if pilot.lli:
                marks[ms] = pilot.causes
    # the pilot's first phase; the first one after the sum near the wrap, which the dump
    # 13,100 completed; none from the first strobe after an unlocked window closed, with
    # the dump 13,999 (the strobe at 14,000 ms is in that dump's period, before its
    # result), to the last strobe: the track's end by loss of lock ends nothing before it
    assert marks == {
        8800: CAUSE_FIRST,
        13_200: CAUSE_WRAP,
        **dict.fromkeys(range(14_100, 15_201, 100)),
    }


def test_tracks_late_in_a_recording_are_strobed_as_the_core_counts():
    # 204 days in, the count of samples has passed its 48 bits once
    start = 17_592_200.0
    first = round(start * 24e6) - 2**48
    assert 2**47 < first < 2**48
    epochs = session.from_tracks(*made_tracks(start))
    times = list(range(8800, 15_201, 100))
    assert [(e.seq, e.sample - first, e.ms - MS0) for e in epochs] == [
        (ms // 100 - 1, ms * P, ms) for ms in times
    ]
