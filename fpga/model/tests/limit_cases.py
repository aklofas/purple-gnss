"""Dump sequences that put a loop on one of its limits, by integers.

A loop's decisions compare sums of integers, which are exact, with a limit; each case here
stands on a limit or one count off it, where a comparison turned round or a constant one
off decides the other way. A case is a function that returns a stream header, the dumps'
sums (n by 8: ie qe ip qp il ql ipd qpd), the dumps lost before each (or None) and a
function that asserts what the loop made of them on the records of its results. The
model's loops are held to the cases here, and every build of the core to the model.
"""

import numpy as np
from pyrx.signalspec import SIGNALS

from fpgamodel import stream
from fpgamodel.loop import (
    ENDED_LOCK,
    EV_COAST,
    EV_GAP,
    EV_SUM,
    EV_SYNC,
    EV_WINDOW,
    PilotTracker,
    Tracker,
)

FS = 24e6
L5_CODE = SIGNALS["L5"].secondary(18).astype(np.int32)


def header(signal="L1CA", prn=1, f_if=6.0e6, doppler=0.0, cn0=45.0):
    return stream.Header(2, signal, prn, FS, f_if, doppler, cn0, False, ("00" * 32, "00" * 32), "")


def l5_header(**start):
    return header("L5", 18, 0.0, **{"doppler": 100.0, **start})


def prompts(n, ip=1000, qp=0, ie=0, il=0):
    return np.tile(np.array([ie, 0, ip, qp, il, 0, 0, 0], dtype=np.int32), (n, 1))


def coded(n, size=1000):
    """Prompts of an L5 pilot under its secondary code, a period of it from record 0: an
    alignment is complete at the records 19, 39, ... and the search begins at record 1499."""
    sums = prompts(n, ie=100, il=100)
    sums[:, 2] = size * L5_CODE[np.arange(n) % 20]
    return sums


def told(sums, lost=None) -> np.ndarray:
    """The version 2 records that tell a loop of the dumps."""
    records = np.zeros(len(sums), dtype=stream.RECORD_V2)
    records["sums"] = sums
    records["lost"] = 0 if lost is None else lost
    records["count"] = np.cumsum(records["lost"].astype(np.uint64) + 1)
    return records


def loop(h: stream.Header) -> Tracker | PilotTracker:
    """The model's loop from a header's start."""
    start = (h.fs, h.f_if, h.doppler0, h.cn0_0, h.skip_first)
    spec = SIGNALS[h.signal]
    return PilotTracker(spec, h.prn, *start) if spec.pilot else Tracker(*start)


CASES = {}


def case(function):
    CASES[function.__name__] = function
    return function


# The hold. Its 10 ms windows count from the pull-in's end: records 1000 to 1009 are the
# first, whose sum of powers is the mean the next is held against (ten prompts of 1000:
# 10,000,000). A window fades below half the mean.
HALF = [(500, 500)] * 10  # 5,000,000: half, no fade
UNDER = [(500, 500)] * 8 + [(699, 699), (54, 141)]  # 4,999,999: one count under


def _window(sums, first, parts):
    assert sum(i * i + q * q for i, q in parts) in (5_000_000, 4_999_999)
    sums[first : first + 10, 2:4] = parts


@case
def a_window_at_half_the_mean_is_no_fade():
    sums = prompts(1040)
    _window(sums, 1010, HALF)

    def shows(got):
        assert not got["fading"].any()

    return header(), sums, None, shows


@case
def a_window_a_count_under_half_the_mean_is_a_fade():
    sums = prompts(1040)
    _window(sums, 1010, UNDER)

    def shows(got):
        assert np.flatnonzero(got["fading"]).tolist() == list(range(1019, 1029))

    return header(), sums, None, shows


def _after_a_gap(parts, at, lost_dumps, window):
    sums = prompts(1300)
    _window(sums, window, parts)
    lost = np.zeros(len(sums), dtype=np.uint32)
    lost[at] = lost_dumps
    return sums, lost


# a pilot's loop before its sync holds on the same windows: the four cases after a gap on
# an L5 loop, whose search has not begun
def _on_a_pilot(l1_case):
    def pilot_case():
        _, sums, lost, shows = l1_case()
        return l5_header(), sums, lost, shows

    pilot_case.__name__ = "a_pilot_s_" + l1_case.__name__.removeprefix("a_")
    return case(pilot_case)


# five dumps lost up to a window's boundary (record 1205 is epoch 1211): the window after
# them, records 1205 to 1214, is whole and counts from nothing
@_on_a_pilot
@case
def a_window_at_half_after_a_gap_to_its_boundary_is_no_fade():
    sums, lost = _after_a_gap(HALF, 1205, 5, 1205)

    def shows(got):
        assert got["epoch"][1205] == 1211 and got["events"][1205] & EV_GAP and not got["fading"].any()

    return header(), sums, lost, shows


@_on_a_pilot
@case
def a_window_a_count_under_half_after_a_gap_to_its_boundary_is_a_fade():
    sums, lost = _after_a_gap(UNDER, 1205, 5, 1205)

    def shows(got):
        assert np.flatnonzero(got["fading"]).tolist() == list(range(1214, 1224))

    return header(), sums, lost, shows


# three dumps lost inside a window (record 1203 is epoch 1207): that window is void, and
# the next, records 1207 to 1216, counts from nothing
@_on_a_pilot
@case
def a_window_at_half_after_a_void_window_is_no_fade():
    sums, lost = _after_a_gap(HALF, 1203, 3, 1207)

    def shows(got):
        assert got["epoch"][1207] == 1211 and not got["fading"].any()

    return header(), sums, lost, shows


@_on_a_pilot
@case
def a_window_a_count_under_half_after_a_void_window_is_a_fade():
    sums, lost = _after_a_gap(UNDER, 1203, 3, 1207)

    def shows(got):
        assert np.flatnonzero(got["fading"]).tolist() == list(range(1216, 1226))

    return header(), sums, lost, shows


# ten prompts of 1 and then nothing: the mean decays from 10 by a fiftieth a window and is
# under 1 from the 114th window of nothing on; a window of nothing stays a fade
@case
def nothing_after_a_little_power_stays_a_fade():
    sums = prompts(2400)
    sums[1000:1010, 2] = 1
    sums[1010:, 2] = 0

    def shows(got):
        assert np.flatnonzero(got["fading"]).tolist() == list(range(1019, 2400))

    return header(), sums, None, shows


# The lock windows. Prompts of one power leave the C/N0 estimate where the start put it.
@case
def a_track_under_the_c_n0_limit_ends_with_its_second_window():
    def shows(got):
        assert np.flatnonzero(got["ended"]).tolist() == [1999, 2000, 2001] and got["ended"][1999] == ENDED_LOCK
        assert (got["cn0"] == 24.5).all()

    return header(cn0=24.5), prompts(2002), None, shows


@case
def a_track_at_the_c_n0_limit_goes_on():
    def shows(got):
        assert not got["ended"].any() and (got["cn0"] == 25.0).all()
        assert np.count_nonzero(got["events"] & EV_WINDOW) == 3

    return header(cn0=25.0), prompts(3000), None, shows


# 625 prompts in phase and 375 across in each window after the first: a lock value of
# exactly a quarter, which is locked
@case
def a_window_at_the_lock_limit_is_locked():
    sums = prompts(4000)
    for first in (1000, 2000, 3000):
        sums[first + 625 : first + 1000, 2:4] = (0, 1000)

    def shows(got):
        closes = np.flatnonzero(got["events"] & EV_WINDOW)
        assert closes.tolist() == [999, 1999, 2999, 3999] and not got["ended"].any()
        assert got["phase_lock"][closes].tolist() == [1.0, 0.25, 0.25, 0.25]

    return header(), sums, None, shows


# 624 in phase and 376 across: 0.248, bad on phase. Two such windows in a row end the track
@case
def a_window_under_the_lock_limit_is_bad_on_phase():
    sums = prompts(3002)
    for first in (1000, 2000, 3000):
        sums[first + 624 : first + 1000, 2:4] = (0, 1000)

    def shows(got):
        closes = np.flatnonzero(got["events"] & EV_WINDOW)
        assert closes.tolist() == [999, 1999, 2999]
        assert got["phase_lock"][closes].tolist() == [1.0, 0.248, 0.248]
        assert np.flatnonzero(got["ended"]).tolist() == [2999, 3000, 3001] and got["ended"][2999] == ENDED_LOCK

    return header(), sums, None, shows


# prompts in phase and across by turns have a lock value of 0 in a window of a thousand
# and of 1 / 995 in one of 995: bad on phase. Eleven dumps lost before record 994 put it
# at epoch 1006, where the first window closes on its 995 prompts: it is still the
# pull-in's, which the phase rule leaves out, and the track ends on the two windows after
@case
def the_pull_in_s_window_closed_late_by_a_gap_is_not_bad_on_phase():
    sums = prompts(3000)
    sums[1::2, 2:4] = (0, 1000)
    lost = np.zeros(len(sums), dtype=np.uint32)
    lost[994] = 11

    def shows(got):
        closes = np.flatnonzero(got["events"] & EV_WINDOW)
        assert closes.tolist() == [994, 1988, 2988] and got["epoch"][closes].tolist() == [1006, 2000, 3000]
        assert got["phase_lock"][closes].tolist() == [1 / 995, 0.0, 0.0]
        assert got["ended"][closes].tolist() == [0, 0, ENDED_LOCK]

    return header(), sums, lost, shows


# a window whose only power is one prompt: the estimate goes halfway to its floor of
# 10 dB-Hz, and a prompt of 1 is power enough for a lock value; then nothing
@case
def a_window_with_one_prompt_has_a_c_n0_and_a_lock_value():
    sums = prompts(4000)
    sums[1000:, 2] = 0
    sums[1500, 2] = 10
    sums[2500, 2] = 1

    def shows(got):
        closes = np.flatnonzero(got["events"] & EV_WINDOW)
        assert closes.tolist() == [999, 1999, 2999, 3999]
        assert np.allclose(got["cn0"][closes], [45.0, 27.5, 18.75, 18.75], rtol=0, atol=1e-9)
        assert got["phase_lock"][closes].tolist() == [1.0, 1.0, 1.0, 0.0]
        assert got["no_power"][closes].tolist() == [0, 0, 0, 1]
        assert np.flatnonzero(got["ended"]).tolist() == [3999] and got["ended"][3999] == ENDED_LOCK

    return header(), sums, None, shows


# The code loop: one early sum of 1 in a 10 ms window is a discriminator
@case
def one_count_on_the_early_tap_moves_the_code():
    sums = prompts(40)
    sums[12, 0] = 1

    def shows(got):
        assert (got["rate_offset"][:19] == 0).all() and got["rate_offset"][19] > 0

    return header(), sums, None, shows


# The search. With the code from record 0 the first alignment it tests, at record 1499, is
# the right one, on the prompts of records 1400 to 1499. Prompts of 3 in phase, three of
# them with 10 across: 600 of coherence against 1,200 of power, exactly the half asked for.
def _across(*records):
    sums = coded(1700, size=3)
    sums[list(records), 3] = 10
    return sums


@case
def a_search_at_half_coherence_takes_the_code():
    def shows(got):
        assert np.flatnonzero(got["events"] & EV_SYNC).tolist() == [1499]

    return l5_header(), _across(1440, 1450, 1460), None, shows


@case
def a_search_counts_its_newest_prompt_once():
    def shows(got):
        assert np.flatnonzero(got["events"] & EV_SYNC).tolist() == [1499]

    return l5_header(), _across(1450, 1460, 1499), None, shows


# with (1, 0), (4, 0) and (9, 18) for three of the prompts the coherence is 647 against
# 1,295 of power, half a count under the half; once the first two have left the ring it is
# 648 against 1,296
UNDER_HALF = ((1, 0), (4, 0), (9, 18))


@case
def a_search_half_a_count_under_half_coherence_waits():
    sums = coded(1700, size=3)
    for record, (ip, qp) in zip((1440, 1450, 1460), UNDER_HALF):
        sums[record, 2:4] = (ip * L5_CODE[record % 20], qp)

    def shows(got):
        assert np.flatnonzero(got["events"] & EV_SYNC).tolist() == [1559]

    return l5_header(), sums, None, shows



# the code's correlation against the prompts' size: with 17 prompts of 992, one of 1 on a
# chip of -1 and two of 937 with the wrong sign, the correlation, 14,991, is a fifth of a
# count under 0.8 of the sizes' sum, 18,739. The period after has the code whole
@case
def a_search_under_the_code_s_correlation_waits():
    sums = coded(1700, size=992)
    last = np.arange(1480, 1500)
    minus = [r for r in last if L5_CODE[r % 20] == -1]
    unit, wrong = minus[0], [r for r in last if r != minus[0]][:2]
    sums[unit, 2] = -1
    sums[wrong, 2] = -937 * L5_CODE[np.array(wrong) % 20]

    def shows(got):
        assert np.flatnonzero(got["events"] & EV_SYNC).tolist() == [1519]

    return l5_header(), sums, None, shows


# prompts of 1: the code's correlation is 1 or, inverted with two chips of the twenty
# wrong, -0.8, and the polarity is its sign
@case
def a_code_of_unit_prompts_has_its_polarity():
    def shows(got):
        at = np.flatnonzero(got["events"] & EV_SYNC)
        assert at.tolist() == [1499] and got["sync_polarity"][1499] == 1

    return l5_header(), coded(1700, size=1), None, shows


@case
def an_inverted_code_of_unit_prompts_has_its_polarity():
    sums = coded(1700, size=-1)
    sums[[1483, 1491], 2] *= -1

    def shows(got):
        at = np.flatnonzero(got["events"] & EV_SYNC)
        assert at.tolist() == [1499] and got["sync_polarity"][1499] == -1

    return l5_header(), sums, None, shows


# prompts of 3 with two chips of the twenty wrong: the code's mean correlation, 48 / 20,
# against 0.8 of the mean size, 0.8 * (60 / 20), which in doubles is one step above it.
# The search waits for the period after, where prompts of 1 with the same chips wrong,
# 16 / 20 against 0.8 * (20 / 20), are taken
@case
def a_search_one_step_of_a_double_under_the_code_s_correlation_waits():
    sums = coded(1700, size=3)
    sums[[1483, 1491], 2] *= -1

    def shows(got):
        assert 48 / 20 < 0.8 * (60 / 20) and 16 / 20 == 0.8 * (20 / 20)
        assert np.flatnonzero(got["events"] & EV_SYNC).tolist() == [1519]

    return l5_header(), sums, None, shows


# one dump lost before record 1420: the search starts again with an empty ring, and the
# 99th dump after the gap, record 1518, completes an alignment (its epoch is 1520). The
# ring is a prompt short there; the code is taken a period later
@case
def a_search_waits_for_a_ring_of_prompts_after_a_gap():
    n = 1700
    lost = np.zeros(n, dtype=np.uint32)
    lost[1420] = 1
    sums = prompts(n, ie=100, il=100)
    epochs = np.arange(n) + np.cumsum(lost).astype(np.int64)  # counted from 0
    sums[:, 2] = 1000 * L5_CODE[epochs % 20]

    def shows(got):
        assert got["epoch"][1518] == 1520
        assert np.flatnonzero(got["events"] & EV_SYNC).tolist() == [1538]

    return l5_header(), sums, lost, shows


# The 20 ms sums count from the record after the sync: records 1500 to 1519 are the first.
# A sum is taken from four times its prompts' power on. Fourteen prompts of 1, four of -1,
# and (1, 2) and (1, 5): the sum (12, 7) has the power 193 against four times 49, three
# counts under, and the loop coasts. (One count under is no sum's: four times a power less
# one is 3 modulo 4, and no sum of two squares is.) Four prompts of 1 and sixteen of
# nothing: the sum (4, 0) has the power 16 against four times 4, on the limit, and is taken
UNDER_COAST = [(1, 0)] * 14 + [(-1, 0)] * 4 + [(1, 2), (1, 5)]
AT_COAST = [(1, 0)] * 4 + [(0, 0)] * 16


@case
def a_sum_at_the_coherence_limit_is_taken():
    sums = coded(1700)
    for n, (ip, qp) in enumerate(AT_COAST):
        record = 1520 + n
        sums[record, 2:4] = (ip * L5_CODE[record % 20], qp * L5_CODE[record % 20])

    def shows(got):
        done = np.flatnonzero(got["events"] & EV_SUM)
        assert done[:3].tolist() == [1519, 1539, 1559]
        assert not (got["events"] & EV_COAST).any() and not got["coasting"].any()
        assert got["phase_valid"][done[:3]].all()

    return l5_header(), sums, None, shows


@case
def a_sum_three_counts_under_the_coherence_limit_coasts():
    sums = coded(1700)
    for n, (ip, qp) in enumerate(UNDER_COAST):
        record = 1520 + n
        sums[record, 2:4] = (ip * L5_CODE[record % 20], qp * L5_CODE[record % 20])

    def shows(got):
        done = np.flatnonzero(got["events"] & EV_SUM)
        assert done[:3].tolist() == [1519, 1539, 1559]
        assert np.flatnonzero(got["events"] & EV_COAST).tolist() == [1539]

    return l5_header(), sums, None, shows

