"""The data sets a running receiver keeps (`fpgamodel.store`): how a set is assembled, which
one is current, when it may be used, and the week the satellites name."""

from dataclasses import replace

import baseline
import handmade
import pytest
from conftest import capture_file
from pyrx.ephemeris import Ionosphere
from pyrx.gpstime import WEEK_S, full_week
from pyrx.lnav import assemble_ephemerides_with_tow, decode_subframe, encode_subframe
from pyrx.navdecode import decode_lnav
from pyrx.orbits import select_ephemeris, usable
from pyrx.rinex import _fit_hours
from pyrx.synth import SF1, SF2, SF3

from fpgamodel import store
from fpgamodel.nav import Block, Decoder
from fpgamodel.store import EVT_DATA_SET, DataSet, Store

FROZEN = "loops/frozen"
WEEK = full_week(SF1["wn"])
assert WEEK == 2190  # the week of 2021-12-26, by a number the store has no part in
COUNT = 4801  # the HOW's count of a subframe that begins at 28,800 s of the week


def block(sf_id: int, count: int, fields: dict, prn: int = 4) -> Block:
    """The block of one hand-made subframe as the decode hands it on."""
    return Block(prn, 0, sf_id, count, 0, 0, encode_subframe(sf_id, count, fields))


def issue(iode: int, count: int = COUNT, prn: int = 4, **changes) -> list[Block]:
    """Subframes 1 to 3 of one data set, the first with the count `count`; `changes`
    replace fields of the subframes that have them."""
    fields = [{**SF1, "iodc": 768 + iode}, {**SF2, "iode": iode}, {**SF3, "iode": iode}]
    return [
        block(i + 1, count + i, {k: changes.get(k, v) for k, v in f.items()}, prn)
        for i, f in enumerate(fields)
    ]


def take(st: Store, blocks) -> list[int]:
    return [st.block(b) for b in blocks]


def subframes_of(blocks):
    return [decode_subframe(b.bits, b.d29, b.d30, b.prn) for b in blocks]


# Assembly


def test_three_blocks_of_one_issue_make_a_set():
    st = Store()
    blocks = issue(149)
    assert take(st, blocks) == [0, 0, EVT_DATA_SET]
    ((eph, tow1),) = assemble_ephemerides_with_tow(subframes_of(blocks))
    assert st.current["G", 4] == DataSet(eph, tow1, WEEK)
    assert tow1 == 28800 and st.usable("G", 4, WEEK, 28800.0) == eph


def test_a_repeat_of_the_set_is_no_new_set():
    st = Store()
    take(st, issue(149))
    assert take(st, issue(149, COUNT + 5)) == [0, 0, 0]
    assert st.current["G", 4].tow1 == 28830  # of the subframe 1 it was last made from


def test_two_issues_interleaved_complete_neither():
    st = Store()
    old, new = issue(149), issue(150, toe=36000, toc=36000)
    assert take(st, [old[0], new[1], old[2], new[0], old[1], new[2]]) == [0] * 6
    assert st.current == {} and st.usable("G", 4, WEEK, 28800.0) is None
    assert assemble_ephemerides_with_tow(subframes_of([old[0], new[1], old[2]])) == []


def test_a_newer_set_replaces_the_older_and_the_older_is_gone():
    st = Store()
    take(st, issue(149))
    new = issue(150, COUNT + 5, toe=43200, toc=43200)
    assert take(st, new) == [0, 0, EVT_DATA_SET]
    assert st.current["G", 4].eph.iode == 150
    # a time the older set served and the newer one does not: nothing is used
    assert st.usable("G", 4, WEEK, 43200.0 - 7200.0).iode == 150
    assert st.usable("G", 4, WEEK, 28800.0 + 7200.0 - 1.0) is None


def test_the_set_under_assembly_does_not_take_the_current_one_away():
    st = Store()
    take(st, issue(149))
    new = issue(150, COUNT + 5, toe=36000, toc=36000)
    assert take(st, new[:2]) == [0, 0]
    assert st.usable("G", 4, WEEK, 28800.0).iode == 149


def test_satellites_are_kept_apart():
    st = Store()
    assert take(st, issue(149, prn=4)[:2] + issue(149, prn=9)[2:]) == [0, 0, 0]
    take(st, issue(149, prn=9))
    assert st.usable("G", 9, WEEK, 28800.0).prn == 9 and st.usable("G", 4, WEEK, 28800.0) is None
    assert st.usable("E", 9, WEEK, 28800.0) is None


# Use


def test_an_unhealthy_newest_set_leaves_the_satellite_out():
    # a new upload cuts in early and says unhealthy: the set before it, healthy and nearer
    # in its reference time, is what pyrx's selection takes; a receiver has dropped it
    st = Store()
    old = issue(149, 301, toe=7200, toc=7200)  # sent from 1,800 s of the week on
    new = issue(150, 601, toe=14400, toc=14400, health=32)  # from 3,600 s on
    assert take(st, old + new) == [0, 0, EVT_DATA_SET, 0, 0, EVT_DATA_SET]
    sets = [e for e, _ in assemble_ephemerides_with_tow(subframes_of(old + new))]
    chosen = select_ephemeris(sets, 4, 5400.0)
    assert chosen.iode == 149 and usable(chosen)
    assert st.current["G", 4].eph.health == 32
    assert st.usable("G", 4, WEEK, 5400.0) is None


def test_an_accuracy_index_of_ten_is_not_usable():
    for ura, served in ((9, True), (10, False)):
        st = Store()
        take(st, issue(149, ura=ura))
        assert (st.usable("G", 4, WEEK, 28800.0) is not None) == served


def test_an_orbit_needs_an_axis_above_zero_and_no_more():
    # the least square root of the semi-major axis a set can carry is one count of its
    # field: far from any satellite's, and an orbit that can be evaluated all the same
    for sqrt_a, served in ((2**-19, True), (1.0, True), (0.0, False)):
        st = Store()
        take(st, issue(149, sqrt_a=sqrt_a))
        assert st.current["G", 4].eph.sqrt_a == sqrt_a
        assert (st.usable("G", 4, WEEK, 28800.0) is not None) == served


def test_the_fit_interval_of_four_hours():
    st = Store()
    take(st, issue(149))  # reference time 28,800 s, the flag clear
    for dt, served in ((7200, True), (7201, False), (-7200, True), (-7201, False)):
        assert (st.usable("G", 4, WEEK, 28800.0 + dt) is not None) == served, dt
    assert st.usable("G", 4, WEEK + 1, 28800.0) is None
    assert st.usable("G", 4, WEEK - 1, 28800.0) is None


@pytest.mark.parametrize(
    "iodc, hours",
    [(0, 6), (239, 6), (240, 8), (247, 8), (248, 14), (255, 14), (256, 6), (495, 6), (496, 14),
     (497, 26), (503, 26), (504, 6), (1020, 6), (1021, 26), (1023, 26)],
)  # fmt: skip
def test_the_fit_interval_with_the_flag_set(iodc, hours):
    st = Store()
    toe = WEEK_S // 2
    fields = [
        {**SF1, "iodc": iodc, "toc": toe},
        {**SF2, "iode": iodc & 0xFF, "fit": 1, "toe": toe},
        {**SF3, "iode": iodc & 0xFF},
    ]
    take(st, [block(i + 1, toe // 6 + 1 + i, f) for i, f in enumerate(fields)])
    eph = st.current["G", 4].eph
    assert _fit_hours(eph) == hours
    half = hours * 1800
    assert store.fit_half(eph) == half
    for dt, served in ((half, True), (half + 1, False), (-half, True), (-half - 1, False)):
        assert (st.usable("G", 4, WEEK, float(toe + dt)) is not None) == served, dt


def test_a_week_ends_under_a_data_set():
    # a set whose reference time is an hour before the end of the week, in the week whose
    # 10-bit number is the last: it serves an hour into the next week, whose number is 0
    last = full_week(1023)
    st = Store()
    toe = WEEK_S - 3600
    take(st, issue(149, (toe - 3600) // 6 + 1, toe=toe, toc=toe, wn=1023))  # sent an hour before
    assert st.current["G", 4].week == last
    assert st.usable("G", 4, last, WEEK_S - 1.0) is not None
    assert st.usable("G", 4, last + 1, 3600.0) is not None
    assert st.usable("G", 4, last + 1, 3601.0) is None
    assert st.usable("G", 4, last, 3600.0) is None  # a week before
    assert st.week(float(toe)) == last and st.week(3600.0) == last + 1
    # the next set is sent after the week's end and names week 0: the week after the last
    take(st, issue(150, 2, toe=7200, toc=7200, wn=0))
    assert st.current["G", 4].week == last + 1
    assert st.usable("G", 4, last + 1, 3600.0).iode == 150
    assert st.week(3600.0) == last + 1 and st.week(WEEK_S - 60.0) == last


def test_a_reference_time_in_the_week_after_the_set_was_sent():
    # sent in the last minutes of a week with its reference time past the week's end
    st = Store()
    take(st, issue(149, 100790, toe=3600, toc=3600))
    assert st.current["G", 4].tow1 == WEEK_S - 66 and st.current["G", 4].week == WEEK
    assert st.usable("G", 4, WEEK, WEEK_S - 30.0) is not None
    assert st.usable("G", 4, WEEK + 1, 3600.0) is not None
    assert st.usable("G", 4, WEEK + 1, 10800.0) is not None
    assert st.usable("G", 4, WEEK + 1, 10801.0) is None
    assert st.usable("G", 4, WEEK, 3600.0) is None  # the week before


# From outside


def loaded(**changes) -> DataSet:
    blocks = issue(149, **changes)
    ((eph, tow1),) = assemble_ephemerides_with_tow(subframes_of(blocks))
    return DataSet(eph, tow1, WEEK)


def test_a_loaded_set_is_the_current_one():
    st = Store()
    ds = loaded()
    st.load(ds)
    assert st.current["G", 4] == ds and st.usable("G", 4, WEEK, 30000.0) == ds.eph
    assert st.week(30000.0) == WEEK
    # and the next decoded one replaces it
    assert take(st, issue(150, COUNT + 5, toe=36000, toc=36000)) == [0, 0, EVT_DATA_SET]
    assert st.current["G", 4].eph.iode == 150


def test_a_loaded_set_that_cannot_be_used_is_kept_and_not_used():
    st = Store()
    ds = loaded(health=1)
    st.load(ds)
    assert st.current["G", 4] == ds and st.usable("G", 4, WEEK, 28800.0) is None
    st = Store()
    st.load(loaded())
    assert ("G", 4) in st.current and st.usable("G", 4, WEEK, 28800.0 + 7201.0) is None


def test_the_fit_table_ends_at_its_last_issue_number():
    # a set from outside can carry an issue number of more than ten bits, which no
    # satellite sends: it has the six hours of every number outside the table's ranges
    ds = loaded()
    for iodc, hours in ((1023, 26), (1024, 6)):
        eph = replace(ds.eph, iodc=iodc, fit=1)
        st = Store()
        st.load(DataSet(eph, ds.tow1, ds.week))
        half = hours * 1800
        assert _fit_hours(eph) == hours and store.fit_half(eph) == half
        assert st.usable("G", 4, WEEK, eph.toe + half) is not None
        assert st.usable("G", 4, WEEK, eph.toe + half + 1) is None


def test_a_decoded_repeat_of_a_loaded_set_is_no_new_set():
    st = Store()
    st.load(loaded())
    assert take(st, issue(149, COUNT + 10)) == [0, 0, 0]
    assert st.current["G", 4].tow1 == 28860


def test_a_loaded_set_dates_the_weeks_that_follow():
    # loaded in the week whose 10-bit number is the last; the next subframe 1 names week 0
    last = full_week(1023)
    st = Store()
    st.load(DataSet(loaded().eph, WEEK_S - 3600, last))
    st.block(sf1(9, 0, 4))
    assert st.weeks(18.0) == {("G", 4): last + 1, ("G", 9): last + 1}


# The ionosphere


def test_a_satellite_without_a_place_is_refused():
    # the store has a place for GPS's PRNs 1 to 32 and Galileo's 1 to 36: a set of another
    # satellite is refused, and its blocks are passed over with the week they name
    ds, st = loaded(), Store()
    for system, prn in (("G", 0), ("G", 33), ("E", 0), ("E", 37), ("R", 4), ("G", 255)):
        with pytest.raises(ValueError):
            st.load(DataSet(replace(ds.eph, system=system, prn=prn), ds.tow1, ds.week))
        assert st.usable(system, prn, ds.week, 28800.0) is None
    for prn in (0, 33, 255):
        assert take(st, issue(149, prn=prn)) == [0, 0, 0]
    assert st.current == {} and st.weeks(28800.0) == {} and st.week(28800.0) is None
    assert take(st, issue(149, prn=32)) == [0, 0, EVT_DATA_SET]


def test_page_18_gives_the_ionosphere_parameters():
    st = Store()
    assert st.iono() is None
    alpha = (2**-30, -3 * 2**-27, 5 * 2**-24, -7 * 2**-24)
    beta = (2**11, -3 * 2**14, 5 * 2**16, -7 * 2**16)
    fields = {"page_sv_id": 56}
    fields.update({f"alpha{i}": v for i, v in enumerate(alpha)})
    fields.update({f"beta{i}": v for i, v in enumerate(beta)})
    assert st.block(block(4, COUNT, handmade.PAGE)) == 0 and st.iono() is None
    assert st.block(block(5, COUNT + 1, handmade.PAGE)) == 0 and st.iono() is None
    assert st.block(block(4, COUNT + 5, fields)) == 0
    assert st.iono() == Ionosphere(alpha, beta)


# The week


def sf1(prn: int, wn: int, count: int = COUNT) -> Block:
    return block(1, count, {**SF1, "wn": wn}, prn)


def test_no_week_before_a_subframe_1():
    st = Store()
    take(st, issue(149)[1:])
    assert st.week(28800.0) is None and st.weeks(28800.0) == {}


def test_the_week_is_the_one_a_subframe_1_names():
    st = Store()
    st.block(sf1(4, 142))
    assert st.week(28800.0) == full_week(142)
    assert st.weeks(28800.0) == {("G", 4): full_week(142)}


def test_a_wrong_week_is_outvoted():
    st = Store()
    for prn, wn in ((4, 142), (9, 142), (16, 586), (27, 142)):
        st.block(sf1(prn, wn))
    assert st.week(28800.0) == full_week(142)
    assert st.weeks(28800.0)["G", 16] == full_week(586)
    # the satellite's next subframe 1 names the week again
    st.block(sf1(16, 142, COUNT + 5))
    assert set(st.weeks(28830.0).values()) == {full_week(142)}


def test_two_slots_that_name_another_week_name_none():
    st = Store()
    st.block(sf1(4, 142))
    st.block(sf1(9, 586))
    assert st.week(28800.0) is None
    st.block(sf1(16, 142))  # two against one is no majority of three
    assert st.week(28800.0) is None
    st.block(sf1(27, 142))
    assert st.week(28800.0) == full_week(142)
    # the week after is another week like any other: no two numbers are near enough
    st = Store()
    st.block(sf1(4, 142))
    st.block(sf1(9, 143))
    assert st.week(28800.0) is None
    st.block(sf1(16, 142))
    assert st.week(28800.0) is None


def test_weeks_named_on_either_side_of_the_end_of_a_week_agree():
    st = Store()
    st.block(sf1(4, 142, 100799))  # begins 12 s before the end of week 142
    st.block(sf1(9, 143, 4))  # begins 18 s into week 143
    st.block(sf1(16, 143, 4))
    assert st.week(WEEK_S - 1.0) == full_week(142)
    assert st.week(0.0) == full_week(143) and st.week(40.0) == full_week(143)


def test_every_satellite_of_both_systems_names_the_week():
    st, ds = Store(), loaded()
    for system, count in (("G", 32), ("E", 36)):
        for prn in range(1, count + 1):
            st.load(DataSet(replace(ds.eph, system=system, prn=prn), ds.tow1, ds.week))
    assert len(st.weeks(float(ds.tow1))) == 68 and st.week(float(ds.tow1)) == ds.week


def test_half_a_week_from_a_subframe_1_is_before_it():
    # a time is dated in the half week on either side of the subframe 1 that names the
    # week; exactly half a week away it is taken as before the subframe
    week, half = full_week(142), WEEK_S // 2
    st = Store()
    st.block(sf1(4, 142, 4))  # begins 18 s into week 142
    assert st.weeks(float(18 + half - 1)) == {("G", 4): week}
    assert st.weeks(float(18 + half)) == {("G", 4): week - 1}
    assert st.week(float(18 + half - 1)) == week and st.week(float(18 + half)) == week - 1
    st = Store()
    st.block(sf1(4, 142, half // 6 + 4))  # begins 18 s past the middle of week 142
    assert st.weeks(18.0) == {("G", 4): week}
    assert st.weeks(17.0) == {("G", 4): week + 1}
    assert st.week(18.0) == week and st.week(17.0) == week + 1


def test_a_week_number_names_the_week_nearest_the_last():
    # a 10-bit number is counted on from the week named last, up to 511 weeks after it
    # and 512 before: the number half the count away, on either side, is the week before
    for last, wn, on in ((142, 653, 511), (142, 654, -512), (600, 88, -512), (600, 87, 511)):
        st = Store()
        st.block(sf1(4, last))
        st.block(sf1(9, wn, COUNT + 5))
        assert st.weeks(28830.0) == {("G", 4): full_week(last), ("G", 9): full_week(last) + on}


# The reference tracks


@pytest.mark.needs_captures(FROZEN)
@pytest.mark.parametrize("prn", [4, 16, 18, 26, 27, 29, 31])
def test_the_sets_of_the_parked_tracks_are_pyrx_s(prn, captures):
    path = capture_file(captures, f"{FROZEN}/tracks/parked-L1CA-{prn:02d}.track")
    track = baseline.to_track(baseline.read(path))
    dec, st, events = Decoder(prn), Store(), []
    for n, p in enumerate(track.corr[:, 0].real.tolist()):
        step = dec.dump(n, p)
        if step.block is not None:
            events.append(st.block(step.block))
    ln = decode_lnav(track)
    found = assemble_ephemerides_with_tow(ln.subframes)
    assert len(found) == 1 and sorted(events)[-2:] == [0, EVT_DATA_SET]
    eph, tow1 = found[-1]
    assert st.current["G", prn] == DataSet(eph, tow1, full_week(eph.wn))
    assert st.week(float(tow1)) == full_week(eph.wn)
