"""The edge vectors: small dump streams, committed, whose inputs are made by hand
(`make_vectors.py`) and whose results the model filled. A loop in another language is held
to them as to the streams of record; they reach what the recordings do not: the schedule's
boundaries, undefined angles, lost dumps, a sync on a wrong alignment, sums at the limit of
coherence and of the channel, a dead input, noise alone.

The events each vector must show are worked out by hand, never read off a vector: the
record (counted from 0) at which a lock window closes, a sum is completed, coasted, and so
on. A vector that shows other events is a defect of the loop or of this table, and is
never settled by filling the vector again. The vectors' bytes are those of the C library
that filled them (`make_vectors.py` names it).
"""

import math
from dataclasses import replace

import make_vectors
import numpy as np
import pytest
import record_streams
from make_vectors import MAKERS, VECTORS

from fpgamodel import stream
from fpgamodel.loop import (
    ENDED_GAP,
    ENDED_LOCK,
    ENDED_SUM,
    EV_COAST,
    EV_GAP,
    EV_LATE,
    EV_SUM,
    EV_SYMBOL,
    EV_SYNC,
    EV_SYNC_DROPPED,
    EV_WINDOW,
)

BITS = {
    "window": EV_WINDOW, "sum": EV_SUM, "coast": EV_COAST, "sync": EV_SYNC,
    "dropped": EV_SYNC_DROPPED, "gap": EV_GAP, "late": EV_LATE, "symbol": EV_SYMBOL,
}  # fmt: skip


def every(first: int, last: int, step: int) -> list[int]:
    return list(range(first, last + 1, step))


_SYMBOLS_L5 = {"window": [999], "sync": [1506], "sum": [1526, 1546, 1566], "symbol": every(1516, 1576, 10)}
_SYMBOLS_E5A = {"window": [999], "sync": [1506], "sum": every(1526, 1586, 20), "symbol": every(1526, 1586, 20)}

# name: (records, {event: the records that show it}, (the record the track ends at, why))
# fmt: off
EXPECTED = {
    # the pull-in's two stages and the first dumps of the Costas loop: one lock window
    "l1-ramp-up": (1010, {"window": [999]}, None),
    "l1-ramp-down": (1010, {"window": [999]}, None),
    "l5-ramp-up": (1010, {"window": [999]}, None),
    "l5-ramp-down": (1010, {"window": [999]}, None),
    "l1-early-late": (40, {}, None),
    "l5-early-late": (40, {}, None),
    "l1-first-partial": (31, {}, None),
    "l5-first-partial": (31, {}, None),
    # record 100 is the first dump after the lost ones
    "l1-gap-1": (219, {"gap": [100]}, None),
    "l1-gap-100": (250, {"gap": [100]}, None),
    "l1-gap-101": (104, {"gap": [100]}, (100, ENDED_GAP)),
    "l1-gap-stage": (610, {"gap": [494]}, None),
    # the window that was to close at epoch 1000 closes at the dump of epoch 1006
    "l1-gap-window": (1089, {"gap": [994], "window": [994]}, None),
    # epochs 1031 to 1036 lost: the 10 ms window they leave has four dumps, and is no fade
    "l1-gap-hold": (1054, {"window": [999], "gap": [1030]}, None),
    "l1-gap-first": (21, {"gap": [0]}, None),
    "l1-gap-all-ones": (13, {"gap": [10]}, (10, ENDED_GAP)),
    # epochs 1503 to 1505 lost, in the search and before the sync at 1507: the search has
    # 100 prompts in a row again at epoch 1605, the alignment is whole at 1607 (record
    # 1603), the sums end every 20 epochs after it and the symbols every 10
    "l5-gap-search": (
        1697,
        {"window": [999], "gap": [1502], "sync": [1603], "sum": every(1623, 1683, 20),
         "symbol": every(1613, 1693, 10)},
        None,
    ),
    # the sync at epoch 1507; epochs 1546 to 1549 lost: the sums that end at 1547 and 1567
    # are none, and the symbols that end at 1547 and 1557
    "l5-gap-sum": (
        1636,
        {"window": [999], "sync": [1506], "gap": [1545], "sum": [1526, 1582, 1602, 1622],
         "symbol": [1516, 1526, 1536, *every(1562, 1632, 10)]},
        None,
    ),
    "l5-symbols-plus": (1580, _SYMBOLS_L5, None),
    "l5-symbols-minus": (1580, _SYMBOLS_L5, None),
    "e5a-symbols-plus": (1590, _SYMBOLS_E5A, None),
    "e5a-symbols-minus": (1590, _SYMBOLS_E5A, None),
    # the wrong sync at record 1499, ten coasted sums, the drop with the tenth, the code
    # taken where it is at record 1711
    "l5-dropped-sync": (
        1760,
        {"window": [999], "sync": [1499, 1711], "sum": [*every(1519, 1699, 20), 1731, 1751],
         "coast": every(1519, 1699, 20), "dropped": [1699],
         "symbol": [*every(1509, 1699, 10), 1721, 1731, 1741, 1751]},
        None,
    ),
    # the tenth sum is taken: the wrong sync stands, and coasts again once it cancels
    "l5-wrong-sync-stands": (
        1820,
        {"window": [999], "sync": [1499], "sum": every(1519, 1819, 20),
         "coast": [*every(1519, 1679, 20), 1799, 1819], "symbol": every(1509, 1819, 10)},
        None,
    ),
    # sixteen sums from record 1526 on; the fifth, just below the limit of coherence, coasts
    "l5-sums": (
        1827,
        {"window": [999], "sync": [1506], "sum": every(1526, 1826, 20), "coast": [1606],
         "symbol": every(1516, 1826, 10)},
        None,
    ),
    "l1-no-power": (3000, {"window": [999, 1999, 2999]}, None),
    "l1-zeros": (3000, {"window": [999, 1999, 2999]}, None),
    "l5-zeros": (3000, {"window": [999, 1999, 2999]}, None),
    "l1-limits": (20, {}, None),
    "l5-limits": (
        1550,
        {"window": [999], "sync": [1506], "sum": [1526, 1546], "symbol": [1516, 1526, 1536, 1546]},
        None,
    ),
    # record 9 has sums at the limit, record 19 one a count past it
    "l1-past-limit": (30, {}, (19, ENDED_SUM)),
    # one sum too large for doubles, the last before the second window closes; that window
    # is bad on phase, the first such
    "l5-sum-power": (
        2000,
        {"window": [999, 1999], "sync": [1506], "sum": every(1526, 1986, 20),
         "symbol": every(1516, 1996, 10)},
        None,
    ),
    # the windows after the pull-in's are bad: the track ends with the third
    "l1-noise": (3002, {"window": [999, 1999, 2999]}, (2999, ENDED_LOCK)),
    "l1-38m4": (12, {}, None),
    "l5-38m4-iq": (12, {}, None),
    "l5-38m4-real": (12, {}, None),
    "l5-38m4-inverted": (12, {}, None),
    "l1-late-commit": (30, {"late": [5, 20]}, None),
}
# fmt: on
NAMES = list(EXPECTED)


def _vector(name: str):
    return stream.read(VECTORS / f"{name}.stream")


def test_every_vector_has_its_table_and_its_file():
    assert list(MAKERS) == NAMES
    assert sorted(p.name for p in VECTORS.iterdir()) == sorted(f"{n}.stream" for n in NAMES)


@pytest.mark.parametrize("name", NAMES)
def test_each_vector_s_events_are_the_expected_ones(name):
    _, records = _vector(name)
    n, events, end = EXPECTED[name]
    assert len(records) == n
    for event, bit in BITS.items():
        assert np.flatnonzero(records["events"] & bit).tolist() == events.get(event, []), event
    ended = np.flatnonzero(records["ended"])
    if end is None:
        assert not len(ended)
    else:
        # ended at that record for that reason, and every record after it says the same
        assert ended.tolist() == list(range(end[0], n)) and set(records["ended"][end[0] :].tolist()) == {end[1]}
        assert not records["events"][end[0] + 1 :].any()
        for field in ("epoch", "carr_step", "code_lo", "code_hi", "doppler", "rate_offset"):
            assert len(set(records[field][end[0] :].tolist())) == 1, field


@pytest.mark.parametrize("name", NAMES)
def test_the_model_gives_each_vector(name):
    header, records = _vector(name)
    assert header.version == 2
    got = stream.replay(record_streams.loop_of(header), records)
    assert stream.first_difference(got, records) is None


def test_the_vectors_are_what_the_script_makes(tmp_path):
    make_vectors.main([str(tmp_path)])
    for name in NAMES:
        assert (tmp_path / f"{name}.stream").read_bytes() == (VECTORS / f"{name}.stream").read_bytes(), name


def test_no_double_of_a_vector_is_not_a_number():
    for name in NAMES:
        _, records = _vector(name)
        for field in ("doppler", "rate_offset", "phase_error", "cn0", "phase_lock", "symbol"):
            assert np.isfinite(records[field]).all(), (name, field)


# what a vector is for, beyond its events


@pytest.mark.parametrize("name", ["l1-ramp-up", "l1-ramp-down", "l5-ramp-up", "l5-ramp-down"])
def test_a_ramp_moves_the_doppler_its_own_way_and_a_quarter_turn_moves_nothing(name):
    _, records = _vector(name)
    doppler = records["doppler"]
    up = name.endswith("up")
    # both stages follow the turn, and so does the loop after them
    for a, b in ((1, 190), (210, 498), (500, 690), (710, 999)):
        steps = np.diff(doppler[a:b])
        assert (steps > 0).all() if up else (steps < 0).all()
    # the prompts 1, j, j at the dumps 200 to 202 and 700 to 702: a quarter turn has no
    # angle and no turn has none to follow
    for first in (199, 699):
        assert doppler[first] == doppler[first + 1] == doppler[first + 2]
        assert doppler[first] != doppler[first - 1] and doppler[first + 3] != doppler[first + 2]


@pytest.mark.parametrize("name", ["l1-early-late", "l5-early-late"])
def test_an_early_late_impulse_is_ten_rate_words(name):
    _, records = _vector(name)
    offset = records["rate_offset"]
    word = stream.join_code(records["code_lo"], records["code_hi"])
    # the window of the dumps 11 to 20 closes at record 19 and the next at record 29
    assert (offset[:19] == 0.0).all() and (offset[19:29] > 0.0).all() and (offset[29:] == 0.0).all()
    assert len(set(offset[19:29].tolist())) == 1
    assert len(set(word[:19].tolist()) | set(word[29:].tolist())) == 1
    assert (word[19:29] > word[0]).all() and len(set(word[19:29].tolist())) == 1


@pytest.mark.parametrize("name", ["l1-first-partial", "l5-first-partial"])
def test_a_first_partial_dump_leaves_a_clean_start(name):
    header, records = _vector(name)
    assert header.skip_first and records["epoch"][0] == 0 and abs(records["sums"][0]).max() == 2**24
    assert (records["epoch"][1:] == np.arange(1, 31)).all()
    # the loop that was never given it
    clean = record_streams.loop_of(replace(header, skip_first=False))
    got = stream.replay(clean, records[1:])
    assert stream.first_difference(got, records[1:]) is None


def test_the_gaps_carry_their_counts():
    for name, at, lost in (
        ("l1-gap-1", 100, 1), ("l1-gap-100", 100, 100), ("l1-gap-101", 100, 101),
        ("l1-gap-stage", 494, 10), ("l1-gap-window", 994, 11), ("l1-gap-hold", 1030, 6),
        ("l1-gap-first", 0, 5),
        ("l1-gap-all-ones", 10, 0xFFFFFFFF), ("l5-gap-search", 1502, 3), ("l5-gap-sum", 1545, 4),
    ):  # fmt: skip
        _, records = _vector(name)
        assert records["lost"][at] == records["gap"][at] == lost and not records["gap"][:at].any(), name
        assert not records["lost"][at + 1 :].any(), name
        ended = lost > 100
        # the epoch moves on by the lost dumps, and not at all when they end the track
        before = int(records["epoch"][at - 1]) if at else 0
        # (the skipped first dump of `l1-gap-first` is no epoch of its own)
        assert records["epoch"][at] == (before if ended else before + lost + (name != "l1-gap-first")), name
    _, records = _vector("l1-gap-window")
    # the window closed late is of the dumps it saw: the first estimate, at the dump after
    # the lost ones
    assert (records["cn0"][:994] == 45.0).all() and records["lock_valid"][994]
    assert records["cn0"][994] != 45.0 and (records["cn0"][994:] == records["cn0"][994]).all()
    # a window that lost more than half its dumps is void, not faded: nothing is held, and
    # its four dumps, whose early sums are the window's largest, do not move the code's
    # rate from the one every whole window gives
    _, records = _vector("l1-gap-hold")
    assert not records["fading"].any()
    assert records["rate_offset"][9] > 0.0 and (records["rate_offset"][9:] == records["rate_offset"][9]).all()


@pytest.mark.parametrize("name, polarity", [("l5-symbols-plus", 1), ("l5-symbols-minus", -1)])
def test_the_l5_symbols(name, polarity):
    _, records = _vector(name)
    assert (records["sync_polarity"][1506], records["sync_origin"][1506]) == (polarity, 1487)
    ends = np.flatnonzero(records["events"] & EV_SYMBOL)
    # bits 0 1 1 0 1 0 0, a symbol 0 positive: ten dumps of 500 each
    assert records["symbol"][ends].tolist() == [5000.0, -5000.0, -5000.0, 5000.0, -5000.0, 5000.0, 5000.0]


@pytest.mark.parametrize("name, polarity", [("e5a-symbols-plus", 1), ("e5a-symbols-minus", -1)])
def test_the_e5a_symbols(name, polarity):
    _, records = _vector(name)
    assert (records["sync_polarity"][1506], records["sync_origin"][1506]) == (polarity, 1407)
    ends = np.flatnonzero(records["events"] & EV_SYMBOL)
    # bits 0 1 1 0: twenty dumps of 500 each
    assert records["symbol"][ends].tolist() == [10000.0, -10000.0, -10000.0, 10000.0]


def test_the_sums_at_the_limits_of_coherence_and_the_phase_errors():
    _, records = _vector("l5-sums")

    def at(j):
        return records[1526 + 20 * j]

    # a fifth of the power exactly is taken, a little less coasts, a little more is taken
    assert at(2)["phase_valid"] and at(2)["phase_error"] == 0.0 and not at(2)["coasting"]
    assert not at(4)["phase_valid"] and at(4)["coasting"]
    assert at(6)["phase_valid"] and not at(6)["coasting"]
    for j, cycles in ((8, 0.34), (10, 0.36), (12, -0.34), (14, -0.36)):
        assert at(j)["phase_valid"] and at(j)["phase_error"] == pytest.approx(cycles, abs=2e-4)
    assert not records["ended"].any()


def test_the_windows_without_power_are_counted():
    # two windows without power after the pull-in's: a loop that took a window without a
    # lock value for one bad on phase would end the track at the second
    zeros = [1, 2, 3]
    for name, counts in (("l1-no-power", [0, 1, 0]), ("l1-zeros", zeros), ("l5-zeros", zeros)):
        _, records = _vector(name)
        closes = np.flatnonzero(records["events"] & EV_WINDOW)
        assert records["no_power"][closes].tolist() == counts, name
        assert records["lock_valid"][closes].tolist() == [c == 0 for c in counts]
    for name in ("l1-zeros", "l5-zeros"):
        _, records = _vector(name)
        for field in ("carr_step", "code_lo", "doppler", "rate_offset", "cn0"):
            assert len(set(records[field].tolist())) == 1, (name, field)


def test_the_words_at_the_board_s_sample_rate():
    # two words that single precision would get wrong (the contract's pinned values)
    assert _vector("l1-38m4")[1]["carr_step"][0] == 3_603_746_008
    _, records = _vector("l5-38m4-iq")
    assert stream.join_code(records["code_lo"], records["code_hi"])[0] == 4_576_824_525
    for name, f_if in (("l5-38m4-real", 5.25e6), ("l5-38m4-inverted", -6.75e6)):
        header, records = _vector(name)
        assert (header.fs, header.f_if) == (38.4e6, f_if)
        word = round((f_if + float(records["doppler"][0])) / 38.4e6 * 2**32) % 2**32
        assert records["carr_step"][0] == word


def test_a_late_commit_changes_no_word():
    header, records = _vector("l1-late-commit")
    assert records["late"].nonzero()[0].tolist() == [5, 20]
    on_time = records.copy()
    on_time["late"] = 0
    got = stream.replay(record_streams.loop_of(header), on_time)
    assert stream.first_difference(got, records) == (5, "events")
    got["events"], records["events"] = 0, 0
    assert stream.first_difference(got, records) is None


def test_the_limits_are_the_channel_s():
    _, records = _vector("l1-limits")
    assert (abs(records["sums"][:, :6]) == 2**24).all()
    # the pilot's prompt is in phase, as the search asks: every other tap is at the limit
    _, records = _vector("l5-limits")
    assert (abs(records["sums"][:, [0, 1, 2, 4, 5, 6, 7]]) == 2**24).all() and not records["sums"][:, 3].any()
    # a sum of twenty prompts at the limit is taken whole, without an error
    assert records["phase_valid"][1526] and records["phase_error"][1526] == 0.0
    assert not records["ended"].any()


def test_a_sum_s_power_is_formed_in_integers():
    _, records = _vector("l5-sum-power")
    i, q = -191_271_811, 275_633_683  # the 20 ms sum that ends at record 1986
    code = make_vectors.L5.secondary(18)
    chips = [int(code[(k - make_vectors.ORIGIN) % len(code)]) for k in range(1967, 1987)]
    sums = records["sums"][1967:1987].astype(np.int64)
    assert int(sums[:, 2] @ chips) == i and int(sums[:, 3] @ chips) == q
    assert (abs(sums[:, 2:4]) < 2**24).all()
    # the squares of its parts are no doubles: their sum and their difference formed of
    # doubles, of the parts or of the squares, are not the integers' rounded once
    power, difference = float(i * i + q * q), float(i * i - q * q)
    power_of_doubles = float(i) * float(i) + float(q) * float(q)
    difference_of_doubles = float(i) * float(i) - float(q) * float(q)
    assert power_of_doubles == float(i * i) + float(q * q) != power
    assert difference_of_doubles == float(i * i) - float(q * q) != difference
    # the second window's lock value: the 507 single prompts from epoch 1001 to the sync,
    # 23 sums of twenty prompts of 1000 in phase, and this one. Either fault moves it
    small = 507 * 1000**2 + 23 * 20_000**2
    lock = (small + difference) / (small + power)
    assert records["phase_lock"][1999] == lock and records["lock_valid"][1999]
    assert lock != (small + difference) / (small + power_of_doubles)
    assert lock != (small + difference_of_doubles) / (small + power)
    assert lock != (small + difference_of_doubles) / (small + power_of_doubles)
    assert -0.36 < lock < -0.34 and not records["ended"].any()
    # the sum is taken: its twenty prompts lie along one line, 0.347 cycle from the carrier
    assert records["phase_valid"][1986] and not records["coasting"][1986]
    assert records["phase_error"][1986] == math.atan2(q, i) / (2.0 * math.pi)
