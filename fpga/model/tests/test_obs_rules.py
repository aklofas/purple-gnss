"""The rules of observation of a receiver that runs (`fpgamodel.obs`), on results, decode
steps and strobes made by hand: when a slot gives an observation and a phase, which causes
set the lost-lock bit, the clock, the pilots' times, and sets that come out of order."""

from dataclasses import replace
from math import nextafter

import handmade
import pytest
from pyrx.ephemeris import Ephemeris
from pyrx.observables import NEAR_WRAP

from fpgamodel.loop import ENDED_GAP, ENDED_SUM, EV_COAST, EV_SUM, EV_WINDOW
from fpgamodel.obs import (
    AGREE_MS,
    CAUSE_COAST,
    CAUSE_FADE,
    CAUSE_FIRST,
    CAUSE_GAP,
    CAUSE_LATE,
    CAUSE_NAMED,
    CAUSE_POLARITY,
    CAUSE_START,
    CAUSE_TURNS,
    CAUSE_WINDOW,
    CAUSE_WRAP,
    E5A_WINDOW_MS,
    EVT_CLOCK_RESET,
    EVT_CLOCK_SET,
    EVT_SEQ_REPEAT,
    EVT_SET_LATE,
    EVT_SET_SKIPPED,
    EVT_TAG_DROPPED,
    EVT_TRACK_END,
    GRID_NS,
    HISTORY,
    LLI_HALF_CYCLE,
    LLI_SLIP,
    M_PER_MS,
    SYNC_STANDS,
    TRAVEL_MS,
    TURN_LIMIT,
    Receiver,
    Sampled,
    code_units,
)
from fpgamodel.store import DataSet, Store

P = 24_000  # samples a millisecond
U1, U5 = code_units("L1CA"), code_units("L5")
WEEK_MS = 604_800_000
N = 30_000  # dumps of a hand-made track
TAG_AT, TAG_DUMP, TAG_MS = 12_000, 4_800, 100_000_000
BLOCKS = {d: False for d in range(16_800, N, 6_000)}  # the last dumps of the later blocks


class Rig:
    """A receiver at 24 MHz with hand-made slots. A slot's dump `base` begins at the
    sample `start` and every dump is a millisecond long, so a strobe's sample names the
    dump under way and how far into it."""

    def __init__(self, slots, partners=None, interval=1, store=None, origin=0, seq0=0):
        self.rx = Receiver(24_000_000, 1, interval, slots, partners or {}, store)
        self.slots = slots
        self.results, self.navs, self.fed = {}, {}, {}
        self.start, self.base = {}, {}
        self.origin, self.seq = origin, seq0  # the sample count at the rig's sample 0
        self.events = []

    def load(self, slot, results, navs=None, start=0, base=0):
        self.results[slot], self.navs[slot] = results, navs or {}
        self.start[slot], self.base[slot], self.fed[slot] = start, base, base

    def under_way(self, slot, s):
        return self.base[slot] + (s - self.start[slot]) // P

    def feed(self, slot, through):
        """Give the slot the results of its dumps up to `through`, in order."""
        for d in range(self.fed[slot], through + 1):
            if d in self.results[slot]:
                self.rx.dump(slot, self.results[slot][d], self.navs[slot].get(d - self.base[slot]))
        self.fed[slot] = max(self.fed[slot], through + 1)

    def strobe(self, s, *, more=0, leave=(), code=None, adr=None, residual=None, seq=None):
        """A latch set at the sample `s`: every slot is fed up to the dump under way and
        `more` dumps past it first; `leave` are slots the set does not hold."""
        sampled = {}
        for slot, (signal, _) in self.slots.items():
            n = self.under_way(slot, s)
            self.feed(slot, n + more)
            if slot in leave:
                continue
            if code and slot in code:
                part = code[slot]
            else:
                part, rest = divmod((s - self.start[slot]) % P * code_units(signal), P)
                assert rest == 0, "a code phase that is no whole number of units"
            sampled[slot] = Sampled(
                n,
                part,
                (adr or {}).get(slot, 100.0 + slot + (n - self.base[slot]) / 8),
                (residual or {}).get(slot, 0.0),
            )
        self.seq = self.seq + 1 if seq is None else seq
        epoch, events = self.rx.strobe(self.seq % 2**32, (self.origin + s) % 2**48, sampled)
        self.events += events
        return epoch

    def at_ms(self, ms):
        """The sample at which the receiver's clock reads `ms`."""
        c = self.rx.clock
        return c.sample - self.origin + (ms - c.ms) * P


def l1(slot_prn=4, **marks):
    """An L1 track tagged at dump 12,000, and its decode."""
    navs = marks.pop("navs", None)
    if navs is None:
        navs = handmade.nav_steps(N, [(TAG_AT, TAG_DUMP, TAG_MS)], BLOCKS, prn=slot_prn)
    return handmade.results(N, **marks), navs


def rig_l1(interval=1, **marks):
    """One L1 slot, the clock set at the dump 12,500: the receiver reads TAG_MS + 7,768
    there, and the slot's travel time is 68 ms to the unit."""
    rig = Rig({0: ("L1CA", 4)}, interval=interval)
    rig.load(0, *l1(**marks))
    # the clock is set there; off a grid of more than a millisecond there is no epoch
    assert (rig.strobe(12_500 * P) is not None) == (interval == 1)
    assert rig.rx.clock is not None
    return rig


def cell(epoch, slot_signal="L1CA", prn=4):
    (found,) = [c for c in epoch.cells if (c.signal, c.prn) == (slot_signal, prn)]
    return found


def at_dump(rig, k, **kw):
    """The epoch of the strobe at the first sample of the first slot's dump `k`."""
    return rig.strobe(k * P, **kw)


# When a slot gives an observation and a phase


def test_no_observation_before_the_tag():
    rig = Rig({0: ("L1CA", 4)})
    rig.load(0, *l1())
    assert rig.strobe(TAG_AT * P) is None  # the state before dump 12,000 has no tag
    assert rig.rx.clock is None and rig.events == []
    epoch = rig.strobe((TAG_AT + 1) * P)
    assert rig.events == [(EVT_CLOCK_SET, -1)]
    assert epoch.ms == TAG_MS + TAG_AT + 1 - TAG_DUMP + TRAVEL_MS and epoch.week is None
    c = cell(epoch)
    assert (c.system, c.prn, c.signal) == ("G", 4, "L1CA")
    assert c.pseudorange == TRAVEL_MS * M_PER_MS
    assert c.phase == -(100.0 + (TAG_AT + 1) / 8) and c.lli == LLI_SLIP
    assert c.causes == CAUSE_FIRST and not c.lost


def test_the_first_phase_carries_the_bit_and_the_next_does_not():
    rig = rig_l1()
    c = cell(at_dump(rig, 12_600))
    assert (c.causes, c.lli) == (0, 0) and c.phase is not None


def test_a_phase_in_the_first_two_seconds_of_a_track():
    navs = handmade.nav_steps(N, [(1_200, 0, TAG_MS)], {5_999: False})
    rig = Rig({0: ("L1CA", 4)})
    rig.load(0, handmade.results(N), navs)
    causes = {k: cell(at_dump(rig, k)).causes for k in (1_990, 2_000, 2_001)}
    assert causes == {1_990: CAUSE_FIRST | CAUSE_START, 2_000: CAUSE_START, 2_001: 0}


def test_a_window_that_closes_unlocked():
    rig = rig_l1(unlocked={12_999})
    # a phase inside the window that then closes unlocked is given
    assert cell(at_dump(rig, 12_999)).causes == 0
    # the half cycle is open until the word that ends with dump 13,200 has passed, and no
    # phase is given until a window has closed locked
    for k, lli in ((13_000, LLI_HALF_CYCLE), (13_200, LLI_HALF_CYCLE), (13_201, 0), (13_999, 0)):
        c = cell(at_dump(rig, k))
        assert c.phase is None and c.lli == lli and c.causes == 0, k
    c = cell(at_dump(rig, 14_000))
    assert c.phase is not None and (c.causes, c.lli) == (CAUSE_WINDOW, LLI_SLIP)
    assert cell(at_dump(rig, 14_001)).causes == 0


def test_no_phase_until_the_first_window_has_closed_locked():
    rig = Rig({0: ("L1CA", 4)})
    rig.load(
        0, handmade.results(N, first=11_500), handmade.nav_steps(N, [(TAG_AT, TAG_DUMP, TAG_MS)])
    )
    c = cell(at_dump(rig, 12_499))
    assert c.phase is None and c.lli == 0 and c.pseudorange == TRAVEL_MS * M_PER_MS
    assert cell(at_dump(rig, 12_500)).causes == CAUSE_FIRST  # the window closed at 12,499


@pytest.mark.parametrize("held, flagged", [(50, True), (49, False)])
def test_a_fade_is_fifty_held_dumps_in_five_hundred(held, flagged):
    dumps = set(range(13_300, 13_300 + 2 * held, 2))
    rig = rig_l1(held=dumps)
    up = 13_300 + 2 * (held - 1)  # the dump with which fifty are held
    assert cell(at_dump(rig, up)).causes == 0
    c = cell(at_dump(rig, up + 1))
    if not flagged:
        assert (c.causes, c.lli) == (0, 0) and cell(at_dump(rig, 13_900)).causes == 0
        return
    assert c.phase is None and c.lli == LLI_HALF_CYCLE
    # the word that ends with dump 13,800 passes: the half cycle is the one read before
    assert cell(at_dump(rig, 13_800)).phase is None
    c = cell(at_dump(rig, 13_801))
    assert c.phase is not None and (c.causes, c.lli) == (CAUSE_FADE, LLI_SLIP)
    assert cell(at_dump(rig, 13_802)).causes == 0


@pytest.mark.parametrize("last, flagged", [(13_799, True), (13_800, False)])
def test_the_five_hundred_dumps_end_with_the_held_dump(last, flagged):
    # forty-nine held dumps from 13,300 on and a fiftieth: 500 dumps after the first, the
    # first is no longer one of them
    rig = rig_l1(held={13_300, *range(13_600, 13_648), last})
    c = cell(at_dump(rig, last + 1))
    if flagged:
        assert c.phase is None and c.lli == LLI_HALF_CYCLE
    else:
        assert c.phase is not None and (c.causes, c.lli) == (0, 0)


def test_a_fade_is_an_event_at_its_held_dumps():
    # fifty held dumps to 13,149: the flag stays up to 13,599, and the word that ends with
    # dump 13,200 settles the half cycle all the same
    rig = rig_l1(held=set(range(13_100, 13_150)))
    assert cell(at_dump(rig, 13_200)).phase is None
    assert cell(at_dump(rig, 13_201)).causes == CAUSE_FADE
    # a held dump while the flag is up is an event again; one after it has fallen is not
    rig = rig_l1(held=set(range(13_100, 13_150)) | {13_400, 14_500})
    assert cell(at_dump(rig, 13_400)).causes == CAUSE_FADE
    assert cell(at_dump(rig, 13_401)).phase is None
    assert cell(at_dump(rig, 13_801)).causes == CAUSE_FADE
    assert cell(at_dump(rig, 14_501)).causes == 0


def test_no_phase_from_an_event_until_a_word_of_the_chain_ends_after_it():
    rig = rig_l1(held=set(range(18_000, 18_050)))
    assert cell(at_dump(rig, 18_049)).phase is not None
    for k in (18_050, 18_300, 18_600):
        assert cell(at_dump(rig, k)).phase is None, k
    assert cell(at_dump(rig, 18_601)).causes == CAUSE_FADE


def test_a_word_that_fails_after_an_event_leaves_it_open_to_the_next_first_word():
    # the word that ends with dump 18,600 fails; the words after it pass and settle
    # nothing; the next subframe's first word ends with dump 23,400
    navs = handmade.nav_steps(N, [(TAG_AT, TAG_DUMP, TAG_MS)], BLOCKS, fails={18_600})
    rig = rig_l1(navs=navs, held=set(range(18_000, 18_050)))
    for k in (18_601, 19_201, 22_801, 23_400):
        c = cell(at_dump(rig, k))
        assert c.phase is None and c.lli == LLI_HALF_CYCLE, k
    assert cell(at_dump(rig, 23_401)).causes == CAUSE_FADE


def test_a_word_that_fails_without_an_event_withholds_nothing():
    navs = handmade.nav_steps(N, [(TAG_AT, TAG_DUMP, TAG_MS)], BLOCKS, fails={14_400})
    rig = rig_l1(navs=navs)
    for k in (14_401, 15_000, 17_401):
        c = cell(at_dump(rig, k))
        assert c.phase is not None and c.causes == 0, k


def test_an_event_after_the_chain_broke_waits_for_the_next_first_word():
    navs = handmade.nav_steps(N, [(TAG_AT, TAG_DUMP, TAG_MS)], BLOCKS, fails={18_000})
    rig = rig_l1(navs=navs, unlocked={18_999})
    assert cell(at_dump(rig, 18_999)).phase is not None
    assert cell(at_dump(rig, 23_400)).phase is None  # the window of 19,999 closed locked
    assert cell(at_dump(rig, 23_401)).causes == CAUSE_WINDOW


def test_an_event_under_the_words_the_frame_was_named_on_is_settled_by_them():
    rig = Rig({0: ("L1CA", 4)})
    rig.load(0, *l1(unlocked={11_999}))  # the tag came with the word that ended at 12,000
    assert cell(at_dump(rig, 12_999)).phase is None  # no window has closed locked since
    assert cell(at_dump(rig, 13_000)).causes == CAUSE_FIRST


def test_an_event_after_the_tag_waits_for_a_word():
    rig = Rig({0: ("L1CA", 4)})
    rig.load(0, *l1(first=11_500, held=set(range(12_510, 12_560))))
    c = cell(at_dump(rig, 12_580))
    assert c.phase is None and c.lli == LLI_HALF_CYCLE
    assert cell(at_dump(rig, 12_601)).causes == CAUSE_FIRST


def test_a_change_of_data_polarity():
    # the block that ends with dump 22,800 is the first of the other polarity: its first
    # word, which ends with dump 17,400, reads it
    blocks = {d: d >= 22_800 for d in BLOCKS}
    navs = handmade.nav_steps(N, [(TAG_AT, TAG_DUMP, TAG_MS)], blocks)
    rig = rig_l1(navs=navs)
    before = cell(at_dump(rig, 17_400))
    after = cell(at_dump(rig, 17_401))
    assert before.causes == 0 and (after.causes, after.lli) == (CAUSE_POLARITY, LLI_SLIP)
    assert after.phase - before.phase == -0.125 - 0.5  # the adr's step, and half a cycle
    assert cell(at_dump(rig, 17_402)).causes == 0


def test_a_change_of_data_polarity_and_a_change_back_between_two_phases():
    # the first words that end with the dumps 17,400 and 23,400 read the other polarity
    # and the first one again: the phase after the two is on the half cycle of the phase
    # before them, and a turn and a turn back may be a whole cycle
    blocks = {d: 22_800 <= d < 28_800 for d in BLOCKS}
    navs = handmade.nav_steps(N, [(TAG_AT, TAG_DUMP, TAG_MS)], blocks)
    rig = rig_l1(navs=navs)
    before = cell(at_dump(rig, 17_400))
    after = cell(at_dump(rig, 23_401))
    assert before.causes == 0 and (after.causes, after.lli) == (CAUSE_POLARITY, LLI_SLIP)
    assert (after.phase - before.phase) % 1.0 == 0.875  # 6,001 steps of the adr, no half
    assert cell(at_dump(rig, 23_402)).causes == 0


def test_a_change_of_data_polarity_back_with_a_phase_between_the_two():
    # as above, with a phase after the first change: the change back is a change too
    blocks = {d: 22_800 <= d < 28_800 for d in BLOCKS}
    navs = handmade.nav_steps(N, [(TAG_AT, TAG_DUMP, TAG_MS)], blocks)
    rig = rig_l1(navs=navs)
    assert cell(at_dump(rig, 17_400)).causes == 0
    turned = cell(at_dump(rig, 17_401))
    assert (turned.causes, turned.lli) == (CAUSE_POLARITY, LLI_SLIP)
    before = cell(at_dump(rig, 23_400))
    after = cell(at_dump(rig, 23_401))
    assert before.causes == 0 and (after.causes, after.lli) == (CAUSE_POLARITY, LLI_SLIP)
    assert after.phase - before.phase == -0.125 + 0.5  # the adr's step, and the half cycle back
    assert cell(at_dump(rig, 23_402)).causes == 0


def test_lost_dumps_and_a_late_commit():
    rig = rig_l1(gaps={13_003: 3}, late={13_500})
    assert cell(at_dump(rig, 13_003)).causes == 0
    assert cell(at_dump(rig, 13_004)).causes == CAUSE_GAP
    assert cell(at_dump(rig, 13_500)).causes == 0
    assert cell(at_dump(rig, 13_501)).causes == CAUSE_LATE
    assert cell(at_dump(rig, 13_502)).causes == 0


def test_the_full_turn_check():
    rig = rig_l1()
    assert cell(at_dump(rig, 12_600, residual={0: TURN_LIMIT})).causes == 0
    assert cell(at_dump(rig, 12_601, residual={0: -0.2500001})).causes == CAUSE_TURNS
    assert cell(at_dump(rig, 12_602)).causes == 0
    # a strobe that gives no phase keeps the cause for the next phase
    rig = rig_l1(unlocked={12_999})
    at_dump(rig, 13_500, residual={0: 0.4})
    assert cell(at_dump(rig, 14_000)).causes == CAUSE_WINDOW | CAUSE_TURNS


def test_a_count_not_believed_at_a_set_that_comes_too_late():
    # the count has moved past the set, so what it was off by is kept for the next phase
    rig = rig_l1()
    assert at_dump(rig, 12_600, more=HISTORY, residual={0: 0.4}) is None
    assert rig.events == [(EVT_CLOCK_SET, -1), (EVT_SET_LATE, -1)]
    assert cell(at_dump(rig, 12_700)).causes == CAUSE_TURNS
    assert cell(at_dump(rig, 12_701)).causes == 0
    # of a slot that is in time as well, when another slot makes the set late
    rig = three()
    assert [c.causes for c in at_dump(rig, 12_500).cells] == [CAUSE_FIRST] * 3
    rig.feed(2, 12_600 + HISTORY)
    assert at_dump(rig, 12_600, residual={0: -0.4}) is None
    assert [c.causes for c in at_dump(rig, 12_700).cells] == [CAUSE_TURNS, 0, 0]
    # and at a set that is refused because its sequence number repeats
    rig = rig_l1()
    assert at_dump(rig, 12_600, residual={0: 0.4}, seq=rig.seq) is None
    assert rig.events == [(EVT_CLOCK_SET, -1), (EVT_SEQ_REPEAT, -1)]
    assert cell(at_dump(rig, 12_700)).causes == CAUSE_TURNS


def test_a_tag_named_again():
    tags = [(TAG_AT, TAG_DUMP, TAG_MS), (20_000, 12_800, TAG_MS + 8_000)]
    navs = handmade.nav_steps(N, tags, BLOCKS, drops={14_000})
    rig = rig_l1(navs=navs)
    assert cell(at_dump(rig, 14_000)).causes == 0
    assert at_dump(rig, 14_001) is None and at_dump(rig, 20_000) is None
    c = cell(at_dump(rig, 20_001))
    assert (c.causes, c.lli) == (CAUSE_NAMED, LLI_SLIP) and c.pseudorange == TRAVEL_MS * M_PER_MS


def test_no_cell_after_the_loop_ended():
    rig = rig_l1(ended=13_000)
    assert cell(at_dump(rig, 13_000)).phase is not None
    assert at_dump(rig, 13_001) is None
    # a loop that has ended gives its last result again without events: nothing more,
    # and nothing of a result under a number past the next strobe either
    for epoch in (13_001, 13_001, 13_501):
        rig.rx.dump(0, replace(rig.results[0][13_000], events=0, epoch=epoch))
    assert at_dump(rig, 13_400) is None
    assert rig.events == [(EVT_CLOCK_SET, -1), (EVT_TRACK_END, 0)]


def test_a_track_that_ends_with_its_first_result():
    # the sets that hold the slot go on without it, and nothing after the end is taken
    rig = Rig({0: ("L1CA", 4), 1: ("L1CA", 9)})
    results = handmade.results(N, ended=0)
    rig.load(0, results, handmade.nav_steps(N, [(0, 0, TAG_MS)]))
    rig.load(1, *l1(9))
    assert [c.prn for c in at_dump(rig, 12_500).cells] == [9]
    assert rig.events == [(EVT_TRACK_END, 0), (EVT_CLOCK_SET, -1)]
    rig.rx.dump(0, replace(results[0], epoch=6, ended=handmade.ENDED_LOCK))
    assert [c.prn for c in at_dump(rig, 12_501).cells] == [9]
    assert rig.events == [(EVT_TRACK_END, 0), (EVT_CLOCK_SET, -1)]


@pytest.mark.parametrize("reason", [ENDED_GAP, ENDED_SUM])
def test_a_loop_s_end_without_a_dump_of_its_own_ends_the_track_at_its_last(reason):
    # on more lost dumps than it rides through, or on a sum past the limit, a loop gives
    # its end under the number of its last dump
    rig = rig_l1()
    rig.results[0] = {d: r for d, r in rig.results[0].items() if d <= 13_001}
    assert cell(at_dump(rig, 13_000)).phase is not None
    rig.feed(0, 13_001)
    end = replace(rig.results[0][13_001], ended=reason, events=0)
    with pytest.raises(ValueError, match="after that of dump 13001"):
        rig.rx.dump(0, replace(end, epoch=13_001))  # an end under an earlier number is no end
    assert cell(at_dump(rig, 13_001)).phase is not None
    assert rig.events == [(EVT_CLOCK_SET, -1)]
    rig.rx.dump(0, end)
    assert at_dump(rig, 13_002) is None and at_dump(rig, 13_400) is None
    assert rig.events == [(EVT_CLOCK_SET, -1), (EVT_TRACK_END, 0)]
    # and of a loop that ended on its first dump, before any: the sets go on without it
    rig = Rig({0: ("L1CA", 4), 1: ("L1CA", 9)})
    rig.load(0, {})
    rig.load(1, *l1(9))
    rig.rx.dump(0, replace(end, epoch=0))
    assert [c.prn for c in at_dump(rig, 12_500).cells] == [9]
    assert rig.events == [(EVT_TRACK_END, 0), (EVT_CLOCK_SET, -1)]


# Doppler and C/N0


def test_the_doppler_and_the_level_are_those_of_the_dump_under_way():
    rig = rig_l1(gaps={13_003: 3})
    c = cell(at_dump(rig, 12_700))
    assert (c.doppler, c.cn0, c.lost) == (1000.0 + 12_700 % 4096, 40.0 + 12_700 % 8, False)
    # a lost dump takes the next result and says so
    for k in (13_000, 13_001, 13_002):
        c = cell(at_dump(rig, k, more=3))
        assert (c.doppler, c.cn0, c.lost) == (1000.0 + 13_003 % 4096, 40.0 + 13_003 % 8, True), k
    assert not cell(at_dump(rig, 13_003)).lost


# The clock


def three(tags=None, interval=1, extra=None):
    """Three L1 slots whose dumps begin 3,750 samples apart, tagged alike."""
    slots = {0: ("L1CA", 4), 1: ("L1CA", 9), 2: ("L1CA", 16), **(extra or {})}
    rig = Rig(slots, interval=interval)
    for slot in (0, 1, 2):
        at, dump, ms = (tags or {}).get(slot, (TAG_AT, TAG_DUMP, TAG_MS))
        navs = handmade.nav_steps(N, [(at, dump, ms)], BLOCKS, prn=slots[slot][1])
        rig.load(slot, handmade.results(N), navs, start=3_750 * slot)
    return rig


def test_two_slots_on_one_satellite_come_in_the_slots_order():
    # whichever way the set lists them: slot 1's dumps begin 3,750 samples later
    rig = Rig({1: ("L1CA", 4), 0: ("L1CA", 4)})
    rig.load(1, *l1(), start=3_750)
    rig.load(0, *l1())
    ranges = [c.pseudorange for c in rig.strobe(12_500 * P + 3_750).cells]
    assert ranges == [(TRAVEL_MS + x) * M_PER_MS for x in (-0.15625, 0)]


def test_the_clock_is_the_latest_transmit_time_and_the_travel_time():
    rig = three()
    s = 12_500 * P + 15_000  # slot 0 is 15,000 samples into its dump, slot 2 is 7,500 in
    epoch = rig.strobe(s)
    assert rig.events == [(EVT_CLOCK_SET, -1)]
    # slot 0 names TAG_MS + 7,700.625 ms, the others less than half a millisecond past
    # 7,700: the latest, rounded with the travel time
    assert rig.rx.clock.ms == TAG_MS + 7_701 + TRAVEL_MS
    assert rig.rx.clock.sample == s
    assert epoch.ms == rig.rx.clock.ms and epoch.sample == s
    ranges = [cell(epoch, prn=prn).pseudorange for prn in (4, 9, 16)]
    into = (0.625, 0.46875, 0.3125)
    assert ranges == [(TRAVEL_MS + 1 - x) * M_PER_MS for x in into]


def test_the_rounding_of_the_clock():
    for into, ms in ((11_999, 7_700), (12_000, 7_701)):  # half a millisecond rounds up
        rig = Rig({0: ("L1CA", 4)})
        rig.load(0, *l1())
        rig.strobe(12_500 * P + into, code={0: into * U1 // P})
        assert rig.rx.clock.ms == TAG_MS + ms + TRAVEL_MS


def test_the_clock_is_not_moved_by_a_later_strobe():
    tags = {1: (13_000, TAG_DUMP, TAG_MS + 12)}  # 12 ms ahead of the others, tagged later
    rig = three(tags)
    rig.strobe(12_500 * P)
    clock = rig.rx.clock
    epoch = rig.strobe(13_500 * P)
    assert rig.rx.clock == clock and rig.events == [(EVT_CLOCK_SET, -1)]
    assert cell(epoch, prn=9).pseudorange == (TRAVEL_MS - 12 + 0.15625) * M_PER_MS


def test_an_epoch_is_a_strobe_on_the_grid():
    rig = rig_l1(interval=1000)  # the clock reads TAG_MS + 7,768 at dump 12,500
    assert rig.strobe(rig.at_ms(TAG_MS + 8_000) - 125) is None
    assert rig.strobe(rig.at_ms(TAG_MS + 8_000) + 125) is None  # 125 samples past the grid
    assert rig.strobe(rig.at_ms(TAG_MS + 8_000) + P) is None
    epoch = rig.strobe(rig.at_ms(TAG_MS + 9_000))
    assert epoch.ms == TAG_MS + 9_000 and cell(epoch).causes == CAUSE_FIRST
    assert rig.strobe(rig.at_ms(TAG_MS + 9_100)) is None
    assert cell(rig.strobe(rig.at_ms(TAG_MS + 10_000))).causes == 0


def test_a_fourth_channel_six_seconds_off():
    # it is outvoted: it loses its tag, gives nothing, and gives again after a new tag
    slots = {3: ("L1CA", 27)}
    rig = three(extra=slots)
    navs = handmade.nav_steps(
        N, [(TAG_AT, TAG_DUMP, TAG_MS + 6_000), (20_000, TAG_DUMP, TAG_MS)], BLOCKS, prn=27
    )
    rig.load(3, handmade.results(N), navs)
    epoch = at_dump(rig, 12_500)
    assert rig.events == [(EVT_TAG_DROPPED, 3), (EVT_CLOCK_SET, -1)]
    assert [c.prn for c in epoch.cells] == [4, 9, 16]
    assert rig.rx.clock.ms == TAG_MS + 7_700 + TRAVEL_MS
    assert [c.prn for c in at_dump(rig, 20_000).cells] == [4, 9, 16]
    epoch = at_dump(rig, 20_001)
    assert [c.prn for c in epoch.cells] == [4, 9, 16, 27]
    assert cell(epoch, prn=27).causes == CAUSE_FIRST and len(rig.events) == 2


def test_times_at_the_limit_of_agreement():
    one_on = (TAG_AT, TAG_DUMP, TAG_MS + 1)  # their dump under way is the one before
    for apart, kept in ((AGREE_MS, [4, 9, 16, 27]), (AGREE_MS + 1, [4, 9, 16])):
        rig = three({1: one_on, 2: one_on}, extra={3: ("L1CA", 27)})
        navs = handmade.nav_steps(N, [(TAG_AT, TAG_DUMP, TAG_MS + apart)], BLOCKS, prn=27)
        rig.load(3, handmade.results(N), navs)
        epoch = at_dump(rig, 12_500, code={1: 0, 2: 0})
        assert [c.prn for c in epoch.cells] == kept


def test_times_at_the_limit_of_agreement_by_units():
    # two times 25 ms apart agree; a unit of the code phase further apart they do not, and
    # a unit nearer they do
    for codes, agree in (({0: 0, 1: 0}, True), ({0: 0, 1: 1}, False), ({0: 1, 1: 0}, True)):
        rig = Rig({0: ("L1CA", 4), 1: ("L1CA", 9)})
        rig.load(0, *l1())
        navs = handmade.nav_steps(N, [(TAG_AT, TAG_DUMP, TAG_MS + 25)], BLOCKS, prn=9)
        rig.load(1, handmade.results(N), navs)
        epoch = at_dump(rig, 12_500, code=codes)
        assert (epoch is not None) == agree and (rig.rx.clock is not None) == agree, codes


def test_a_fourth_channel_half_a_week_off():
    # the three that agree lie on both sides of the time half a week from its own
    rig = three(extra={3: ("L1CA", 27)})
    navs = handmade.nav_steps(N, [(TAG_AT, TAG_DUMP, TAG_MS + WEEK_MS // 2)], BLOCKS, prn=27)
    rig.load(3, handmade.results(N), navs)
    assert [c.prn for c in at_dump(rig, 12_500).cells] == [4, 9, 16]
    assert rig.events == [(EVT_TAG_DROPPED, 3), (EVT_CLOCK_SET, -1)]


def test_the_first_channel_half_a_week_off():
    # the same with the lowest slot the one that is off: the three that agree, of which
    # two name the millisecond before the third's, are found all the same
    rig = three({0: (TAG_AT, TAG_DUMP, TAG_MS + WEEK_MS // 2)}, extra={3: ("L1CA", 27)})
    rig.load(3, *l1(27))
    assert [c.prn for c in at_dump(rig, 12_500).cells] == [9, 16, 27]
    assert rig.events == [(EVT_TAG_DROPPED, 0), (EVT_CLOCK_SET, -1)]
    assert rig.rx.clock.ms == TAG_MS + 7_700 + TRAVEL_MS


def test_two_tagged_channels_that_disagree_give_nothing():
    rig = Rig({0: ("L1CA", 4), 1: ("L1CA", 9)})
    rig.load(0, *l1())
    navs = handmade.nav_steps(N, [(TAG_AT, TAG_DUMP, TAG_MS + 6_000)], BLOCKS, prn=9)
    rig.load(1, handmade.results(N), navs)
    assert at_dump(rig, 12_500) is None and rig.rx.clock is None and rig.events == []
    # nor where the second one's time is the earlier
    rig = Rig({0: ("L1CA", 4), 1: ("L1CA", 9)})
    rig.load(0, *l1())
    navs = handmade.nav_steps(N, [(TAG_AT, TAG_DUMP, TAG_MS - 6_000)], BLOCKS, prn=9)
    rig.load(1, handmade.results(N), navs)
    assert at_dump(rig, 12_500) is None and rig.rx.clock is None and rig.events == []


def test_three_channels_without_a_majority_give_nothing():
    tags = {1: (TAG_AT, TAG_DUMP, TAG_MS + 6_000), 2: (TAG_AT, TAG_DUMP, TAG_MS + 12_000)}
    rig = three(tags)
    assert at_dump(rig, 12_500) is None and rig.rx.clock is None and rig.events == []


# tags that the strobe at slot 0's dump 14,001 is the first to see: the dump under way
# of the slots 1 and 2 is the one before
LATER = {
    0: (14_000, TAG_DUMP, TAG_MS),
    1: (13_999, TAG_DUMP, TAG_MS),
    2: (13_999, TAG_DUMP, TAG_MS),
}


def test_a_clock_set_from_a_channel_the_majority_drops_is_set_anew():
    # slot 3 is tagged first, six seconds off, and sets the clock; the three others are
    # tagged later and outvote it
    rig = three(LATER, extra={3: ("L1CA", 27), 4: ("L5", 27)})
    navs = handmade.nav_steps(N, [(TAG_AT, TAG_DUMP, TAG_MS + 6_000)], BLOCKS, prn=27)
    rig.rx = Receiver(24_000_000, 1, 1, rig.slots, {4: 3})
    rig.load(3, handmade.results(N), navs)
    rig.load(4, handmade.results(N, "L5", syncs=[(1_500, 1_480, 1)]), None)
    epoch = at_dump(rig, 13_000)
    assert rig.rx.clock.ms == TAG_MS + 6_000 + 8_200 + TRAVEL_MS
    assert [(c.signal, c.prn) for c in epoch.cells] == [("L1CA", 27), ("L5", 27)]
    assert cell(at_dump(rig, 14_000), prn=27).causes == 0
    rig.events.clear()
    epoch = at_dump(rig, 14_001)
    assert rig.events == [(EVT_TAG_DROPPED, 3), (EVT_CLOCK_RESET, -1)]
    assert rig.rx.clock.ms == TAG_MS + 9_201 + TRAVEL_MS and epoch.ms == rig.rx.clock.ms
    # the dropped slot and the pilot that had its time from it give nothing
    assert [(c.signal, c.prn) for c in epoch.cells] == [("L1CA", 4), ("L1CA", 9), ("L1CA", 16)]
    assert all(c.causes == CAUSE_FIRST for c in epoch.cells)
    assert all(c.causes == 0 for c in at_dump(rig, 14_002).cells)


def alone_first(off, tags=LATER):
    """Three slots tagged at the dump 14,000 and a fourth that is tagged before them,
    `off` ms from their time, sets the clock alone at the dump 13,000 and ends before
    they are tagged: no majority ever sees it."""
    rig = three(tags, extra={3: ("L1CA", 27)})
    navs = handmade.nav_steps(N, [(TAG_AT, TAG_DUMP, (TAG_MS + off) % WEEK_MS)], BLOCKS, prn=27)
    rig.load(3, handmade.results(N, ended=13_500), navs)
    assert [c.prn for c in at_dump(rig, 13_000).cells] == [27]
    assert rig.rx.clock.ms == (TAG_MS + off) % WEEK_MS + 8_200 + TRAVEL_MS
    rig.events.clear()
    return rig


@pytest.mark.parametrize("off", [26, -26, 6_000, -6_000, WEEK_MS // 2])
def test_a_clock_set_without_a_majority_that_the_first_majority_is_far_from(off):
    rig = alone_first(off)
    epoch = at_dump(rig, 14_001)
    assert rig.events == [(EVT_TRACK_END, 3), (EVT_CLOCK_RESET, -1)]
    assert rig.rx.clock.ms == TAG_MS + 9_201 + TRAVEL_MS and epoch.ms == rig.rx.clock.ms
    assert [c.prn for c in epoch.cells] == [4, 9, 16]
    assert all(c.causes == CAUSE_FIRST for c in epoch.cells)
    assert cell(epoch, prn=4).pseudorange == TRAVEL_MS * M_PER_MS


@pytest.mark.parametrize("off", [0, 25, -25])
def test_a_clock_set_without_a_majority_that_the_first_majority_stands_by(off):
    rig = alone_first(off)
    clock = rig.rx.clock
    epoch = at_dump(rig, 14_001)
    assert rig.events == [(EVT_TRACK_END, 3)] and rig.rx.clock == clock
    assert cell(epoch, prn=4).pseudorange == (TRAVEL_MS + off) * M_PER_MS


def test_two_channels_are_no_majority_to_hold_a_clock_to():
    rig = alone_first(6_000)
    clock = rig.rx.clock
    at_dump(rig, 14_001, leave=(2,))
    assert rig.events == [(EVT_TRACK_END, 3)] and rig.rx.clock == clock
    at_dump(rig, 14_002)
    assert rig.events == [(EVT_TRACK_END, 3), (EVT_CLOCK_RESET, -1)]


def test_the_clock_is_held_to_a_majority_whichever_week_it_counts_in():
    # the week ends between the clock's setting and the first majority: the clock
    # counts on past the end, the channels name the new week's times
    week = WEEK_MS - TAG_MS - 8_700  # the channels' times are this much later
    tags = {slot: (at, dump, ms + week) for slot, (at, dump, ms) in LATER.items()}
    rig = alone_first(week, tags)
    clock = rig.rx.clock
    assert clock.ms == WEEK_MS - 500 + TRAVEL_MS
    epoch = at_dump(rig, 14_001)
    assert rig.events == [(EVT_TRACK_END, 3)] and rig.rx.clock == clock
    assert epoch.ms == 501 + TRAVEL_MS


@pytest.mark.parametrize("past, apart", [(10, -20), (-10, 20)])
def test_a_clock_and_a_majority_on_the_two_sides_of_the_week_s_end(past, apart):
    # the majority would set a clock that reads `past` ms after the end of the week
    # at its strobe, the clock set alone reads `apart` ms from that
    week = WEEK_MS + past - (TAG_MS + 9_201 + TRAVEL_MS)
    tags = {slot: (at, dump, ms + week) for slot, (at, dump, ms) in LATER.items()}
    rig = alone_first(week + apart, tags)
    clock = rig.rx.clock
    epoch = at_dump(rig, 14_001)
    assert rig.events == [(EVT_TRACK_END, 3)] and rig.rx.clock == clock
    assert epoch.ms == (past + apart) % WEEK_MS


def test_a_clock_is_held_to_a_majority_once():
    # a majority stood by the clock; when every channel is then tagged anew six
    # seconds off, alike, the clock stays
    again = {
        slot: [(at, dump, ms), (15_000 - (slot > 0), dump, ms + 6_000)]
        for slot, (at, dump, ms) in LATER.items()
    }
    rig = three(extra={3: ("L1CA", 27)})
    for slot in (0, 1, 2):
        navs = handmade.nav_steps(N, again[slot], BLOCKS, prn=rig.slots[slot][1])
        rig.load(slot, handmade.results(N), navs, start=3_750 * slot)
    navs = handmade.nav_steps(N, [(TAG_AT, TAG_DUMP, TAG_MS)], BLOCKS, prn=27)
    rig.load(3, handmade.results(N, ended=13_500), navs)
    at_dump(rig, 13_000)
    clock = rig.rx.clock
    at_dump(rig, 14_001)
    rig.events.clear()
    epoch = at_dump(rig, 15_001)
    assert rig.events == [] and rig.rx.clock == clock
    assert cell(epoch, prn=4).pseudorange == (TRAVEL_MS - 6_000) * M_PER_MS
    # and a clock that a majority set is held to none
    rig = three()
    for slot in (0, 1, 2):
        tags = [(TAG_AT, TAG_DUMP, TAG_MS), again[slot][1]]
        navs = handmade.nav_steps(N, tags, BLOCKS, prn=rig.slots[slot][1])
        rig.load(slot, handmade.results(N), navs, start=3_750 * slot)
    at_dump(rig, 12_500)
    clock = rig.rx.clock
    epoch = at_dump(rig, 15_001)
    assert rig.events == [(EVT_CLOCK_SET, -1)] and rig.rx.clock == clock
    assert cell(epoch, prn=4).pseudorange == (TRAVEL_MS - 6_000) * M_PER_MS


def test_a_reset_clock_is_a_slip_on_every_slot():
    # as above, with a slot that had given phases on the first clock: an E5a pilot
    rig = three(LATER, extra={3: ("L1CA", 27), 4: ("E5A", 13)})
    navs = handmade.nav_steps(N, [(TAG_AT, TAG_DUMP, TAG_MS + 6_030)], BLOCKS, prn=27)
    rig.load(3, handmade.results(N), navs)
    rig.load(4, handmade.results(N, "E5A", syncs=[(1_500, 1_480, 1)]), None)
    c = cell(at_dump(rig, 13_000), "E5A", 13)
    assert (c.causes, c.pseudorange) == (CAUSE_FIRST, 78 * M_PER_MS)
    assert cell(at_dump(rig, 14_000), "E5A", 13).causes == 0
    c = cell(at_dump(rig, 14_001), "E5A", 13)  # its time is named again on the new clock
    assert (c.causes, c.lli, c.pseudorange) == (CAUSE_NAMED, LLI_SLIP, 48 * M_PER_MS)
    assert cell(at_dump(rig, 14_002), "E5A", 13).causes == 0


def test_a_reset_clock_is_a_slip_on_an_l1_slot_that_stays():
    # slots 0 and 1 agree and give phases on a clock set from slot 0; two more slots
    # come in beside them, and slot 0 is then tagged anew six seconds off
    tags = {2: (14_999, TAG_DUMP, TAG_MS)}
    rig = three(tags, extra={3: ("L1CA", 27)})
    again = [(TAG_AT, TAG_DUMP, TAG_MS), (15_000, TAG_DUMP, TAG_MS + 6_000)]
    rig.load(0, handmade.results(N), handmade.nav_steps(N, again, BLOCKS))
    navs = handmade.nav_steps(N, [(14_999, TAG_DUMP, TAG_MS)], BLOCKS, prn=27)
    rig.load(3, handmade.results(N), navs)
    assert [c.causes for c in at_dump(rig, 12_500).cells] == [CAUSE_FIRST] * 2
    assert rig.rx.clock_slot == 0
    assert [c.causes for c in at_dump(rig, 14_999).cells] == [0, 0]
    assert [(c.prn, c.causes) for c in at_dump(rig, 15_000).cells] == [
        (4, 0),
        (9, 0),
        (27, CAUSE_FIRST),
    ]
    rig.events.clear()
    epoch = at_dump(rig, 15_001)
    assert rig.events == [(EVT_TAG_DROPPED, 0), (EVT_CLOCK_RESET, -1)]
    assert [(c.prn, c.causes) for c in epoch.cells] == [
        (9, CAUSE_NAMED),
        (16, CAUSE_FIRST),
        (27, CAUSE_NAMED),
    ]
    assert rig.rx.clock_slot == 3 and rig.rx.clock.ms == TAG_MS + 10_201 + TRAVEL_MS


def test_a_clock_set_anew_from_a_slot_that_was_dropped_once_stays():
    # slot 0 is outvoted and then tagged again as the others are; slot 1, which set the
    # clock, is then tagged anew six seconds off, and the clock is set from slot 0
    slots = {slot: ("L1CA", prn) for slot, prn in enumerate((4, 9, 16, 27))}
    tags = {
        0: [(TAG_AT, TAG_DUMP, TAG_MS + 6_000), (15_000, TAG_DUMP, TAG_MS)],
        1: [(TAG_AT, TAG_DUMP, TAG_MS), (20_000, TAG_DUMP, TAG_MS + 6_000)],
    }
    rig = Rig(slots)
    for slot, (_, prn) in slots.items():
        tagged = tags.get(slot, [(TAG_AT, TAG_DUMP, TAG_MS)])
        rig.load(slot, handmade.results(N), handmade.nav_steps(N, tagged, BLOCKS, prn=prn))
    assert [c.prn for c in at_dump(rig, 12_500).cells] == [9, 16, 27]
    assert rig.events == [(EVT_TAG_DROPPED, 0), (EVT_CLOCK_SET, -1)] and rig.rx.clock_slot == 1
    assert [c.prn for c in at_dump(rig, 15_001).cells] == [4, 9, 16, 27]
    rig.events.clear()
    assert [c.prn for c in at_dump(rig, 20_001).cells] == [4, 16, 27]
    assert rig.events == [(EVT_TAG_DROPPED, 1), (EVT_CLOCK_RESET, -1)] and rig.rx.clock_slot == 0
    assert [c.causes for c in at_dump(rig, 20_002).cells] == [0, 0, 0]
    assert len(rig.events) == 2 and rig.rx.clock_slot == 0


# The week


def data_set(prn, week, tow1):
    values = {f: 0 for f in Ephemeris.__dataclass_fields__}
    return DataSet(
        replace(Ephemeris(**{**values, "system": "G", "ttr": None}), prn=prn), tow1, week
    )


def test_an_epoch_carries_the_week_the_store_names():
    store = Store()
    rig = Rig({0: ("L1CA", 4)}, store=store)
    rig.load(0, *l1())
    assert at_dump(rig, 12_501).week is None
    store.load(data_set(4, 2190, TAG_MS // 1000))
    assert at_dump(rig, 12_502).week == 2190
    # the week is the store's when the set is taken, whichever dump the set names: the
    # set that had none, taken after the name came, has it
    store = Store()
    rig = Rig({0: ("L1CA", 4)}, store=store)
    rig.load(0, *l1())
    rig.feed(0, 12_502)
    store.load(data_set(4, 2190, TAG_MS // 1000))
    assert at_dump(rig, 12_501).week == 2190


@pytest.mark.parametrize("system, prn", [("G", 1), ("G", 32), ("E", 1), ("E", 36)])
def test_the_week_one_satellite_names_whichever_it_is(system, prn):
    store = Store()
    rig = Rig({0: ("L1CA", 4)}, store=store)
    rig.load(0, *l1())
    named = data_set(prn, 2190, TAG_MS // 1000)
    store.load(replace(named, eph=replace(named.eph, system=system)))
    assert at_dump(rig, 12_500).week == 2190


def test_the_week_half_a_week_from_a_subframe_by_the_millisecond():
    # the receiver reads 100,008.000 s at dump 12,732, half a week to the millisecond
    # before the subframe that named week 2189, and is in that week; a millisecond earlier
    # it is less than half a week after the subframe, in the week that follows
    store = Store()
    rig = Rig({0: ("L1CA", 4)}, store=store)
    rig.load(0, *l1())
    store.load(data_set(4, 2189, 100_008 + 302_400))
    before, on = at_dump(rig, 12_731), at_dump(rig, 12_732)
    assert (before.ms, on.ms) == (100_007_999, 100_008_000)
    assert (before.week, on.week) == (2190, 2189)


def test_a_slot_whose_week_is_outvoted_gives_nothing():
    store = Store()
    rig = three()
    rig.rx = Receiver(24_000_000, 1, 1, rig.slots, {}, store)
    for prn, week in ((4, 2190), (9, 2190), (27, 2190), (16, 2634)):
        store.load(data_set(prn, week, TAG_MS // 1000))
    epoch = at_dump(rig, 12_500)
    assert epoch.week == 2190 and [c.prn for c in epoch.cells] == [4, 9]
    store.load(data_set(16, 2190, TAG_MS // 1000 + 30))
    assert [c.prn for c in at_dump(rig, 12_501).cells] == [4, 9, 16]
    # without a majority no L1 observation is given
    store.load(data_set(9, 2634, TAG_MS // 1000 + 30))
    store.load(data_set(27, 2700, TAG_MS // 1000 + 30))
    assert at_dump(rig, 12_502) is None


# Pilots


def with_pilot(signal, prn=4, start=0, interval=1, partner=True, **marks):
    """An L1 slot and a pilot slot whose sync is found at dump 1,500 with origin 1,480."""
    marks.setdefault("syncs", [(1_500, 1_480, 1)])
    rig = Rig(
        {0: ("L1CA", 4), 1: (signal, prn)}, {1: 0} if signal == "L5" and partner else {}, interval
    )
    rig.load(0, *l1())
    rig.load(1, handmade.results(N, signal, **marks), None, start=start)
    return rig


def test_an_l5_pilot_takes_its_time_from_its_l1_slot():
    rig = with_pilot("L5")
    epoch = at_dump(rig, 12_500)
    c = cell(epoch, "L5")
    assert (c.system, c.prn, c.causes) == ("G", 4, CAUSE_FIRST)
    assert c.pseudorange == TRAVEL_MS * M_PER_MS
    assert c.phase == -(101.0 + 12_500 / 8) - 0.25  # the alignment of L5Q
    # its periods may be numbered otherwise than the L1 slot's
    rig = Rig({0: ("L1CA", 4), 1: ("L5", 4)}, {1: 0})
    rig.load(0, *l1())
    rig.load(1, handmade.results(N, "L5", first=500, syncs=[(2_000, 1_980, -1)]), None, base=500)
    c = cell(rig.strobe(12_500 * P + 9_000), "L5")
    assert c.pseudorange == pytest.approx((TRAVEL_MS - 0.375) * M_PER_MS, abs=1e-6)
    assert c.phase == -(101.0 + 12_500 / 8 + 0.5) - 0.25  # the sync's polarity is inverted
    # and its slot may be the one below its L1 slot's
    rig = Rig({0: ("L5", 4), 1: ("L1CA", 4)}, {0: 1})
    rig.load(1, *l1())
    rig.load(0, handmade.results(N, "L5", syncs=[(1_500, 1_480, 1)]), None)
    assert [c.signal for c in at_dump(rig, 12_500).cells] == ["L1CA", "L5"]


def test_an_l5_pilot_is_named_within_a_microsecond_of_the_grid():
    limit = GRID_NS * U5 // 1_000_000  # units of the L5 code phase
    for off, named in (
        (limit, True),
        (limit + 1, False),
        (U5 - limit, True),
        (U5 - limit - 1, False),
    ):
        rig = with_pilot("L5")
        epoch = at_dump(rig, 12_500, code={1: off})
        assert ([c.signal for c in epoch.cells] == ["L1CA", "L5"]) == named, off
        if named:
            # a microsecond after its L1 slot's code start, or one before it in the period
            # before: 299.79 m less or more
            late = 1 if off == limit else -1
            want = TRAVEL_MS * M_PER_MS - late * 299.792458
            assert cell(epoch, "L5").pseudorange == pytest.approx(want, abs=1e-3)
    assert limit * 1_000_000 <= GRID_NS * U5 < (limit + 1) * 1_000_000


def test_an_l5_pilot_whose_period_begins_with_its_l1_slots_next():
    # the L1 slot is one of its units short of a period, which is ten of the pilot's: the
    # pilot is named up to a microsecond into the period that begins there
    limit = GRID_NS * U5 // 1_000_000
    for code, named in ((limit - 10, True), (limit - 9, False)):
        rig = with_pilot("L5")
        epoch = at_dump(rig, 12_500, code={0: U1 - 1, 1: code})
        assert ([c.signal for c in epoch.cells] == ["L1CA", "L5"]) == named, code
        assert cell(epoch).pseudorange == pytest.approx(TRAVEL_MS * M_PER_MS, abs=1e-6)
        if named:
            want = TRAVEL_MS * M_PER_MS - 299.792458
            assert cell(epoch, "L5").pseudorange == pytest.approx(want, abs=1e-3)


def test_a_later_strobe_that_contradicts_ends_the_pilots_cells():
    rig = with_pilot("L5")
    assert cell(at_dump(rig, 12_500), "L5").causes == CAUSE_FIRST
    assert cell(at_dump(rig, 12_501), "L5").causes == 0
    epoch = at_dump(rig, 12_502, code={1: U5 // 2})  # half a millisecond off its L1 slot
    assert [c.signal for c in epoch.cells] == ["L1CA"]
    c = cell(at_dump(rig, 12_503), "L5")  # named again, with a slip
    assert (c.causes, c.lli) == (CAUSE_NAMED, LLI_SLIP)
    # a strobe a whole period off contradicts as well
    rig.base[1] += 1
    assert [c.signal for c in at_dump(rig, 12_504).cells] == ["L1CA"]


def test_an_l5_pilot_goes_on_when_its_l1_slot_ends():
    rig = Rig({0: ("L1CA", 4), 1: ("L1CA", 9), 2: ("L5", 4)}, {2: 0})
    rig.load(0, *l1(ended=13_000))
    rig.load(1, *l1(9))
    rig.load(2, handmade.results(N, "L5", syncs=[(1_500, 1_480, 1)]), None)
    at_dump(rig, 12_500)
    epoch = at_dump(rig, 13_500)
    assert [(c.signal, c.prn) for c in epoch.cells] == [("L5", 4), ("L1CA", 9)]
    assert cell(epoch, "L5").causes == 0 and cell(epoch, "L5").pseudorange == TRAVEL_MS * M_PER_MS


def test_an_l5_pilot_loses_its_time_with_its_l1_slots_tag():
    # four L1 slots that agree, and the pilot of slot 3; slot 3 is then tagged anew six
    # seconds off, and again as it was
    tags = [
        (TAG_AT, TAG_DUMP, TAG_MS),
        (15_000, TAG_DUMP, TAG_MS + 6_000),
        (20_000, TAG_DUMP, TAG_MS),
    ]
    rig = three(extra={3: ("L1CA", 27), 4: ("L5", 27)})
    rig.rx = Receiver(24_000_000, 1, 1, rig.slots, {4: 3})
    rig.load(3, handmade.results(N), handmade.nav_steps(N, tags, BLOCKS, prn=27))
    rig.load(4, handmade.results(N, "L5", syncs=[(1_500, 1_480, 1)]), None)
    at_dump(rig, 12_500)
    assert [(c.signal, c.prn) for c in at_dump(rig, 15_000).cells][3:] == [("L1CA", 27), ("L5", 27)]
    rig.events.clear()
    for k in (15_001, 20_000):
        assert [c.prn for c in at_dump(rig, k).cells] == [4, 9, 16], k
    assert rig.events == [(EVT_TAG_DROPPED, 3)] and rig.rx.clock_slot == 0
    epoch = at_dump(rig, 20_001)
    assert cell(epoch, prn=27).causes == CAUSE_NAMED
    assert cell(epoch, "L5", 27).causes == CAUSE_NAMED
    assert cell(epoch, "L5", 27).pseudorange == TRAVEL_MS * M_PER_MS


def test_an_l5_pilot_in_the_first_slot_loses_its_time_with_its_l1_slots_tag():
    tags = [(TAG_AT, TAG_DUMP, TAG_MS), (15_000, TAG_DUMP, TAG_MS + 6_000)]
    slots = {0: ("L5", 27), 1: ("L1CA", 4), 2: ("L1CA", 9), 3: ("L1CA", 16), 4: ("L1CA", 27)}
    rig = Rig(slots, {0: 4})
    for slot in (1, 2, 3):
        rig.load(slot, *l1(slots[slot][1]))
    rig.load(4, handmade.results(N), handmade.nav_steps(N, tags, BLOCKS, prn=27))
    rig.load(0, handmade.results(N, "L5", syncs=[(1_500, 1_480, 1)]), None)
    assert [(c.signal, c.prn) for c in at_dump(rig, 15_000).cells][3:] == [("L1CA", 27), ("L5", 27)]
    assert [c.prn for c in at_dump(rig, 15_001).cells] == [4, 9, 16]
    assert rig.events == [(EVT_CLOCK_SET, -1), (EVT_TAG_DROPPED, 4)]


def test_an_l5_pilot_without_a_tagged_l1_slot_gives_nothing():
    rig = with_pilot("L5", partner=False)
    assert [c.signal for c in at_dump(rig, 12_500).cells] == ["L1CA"]
    # whichever slot the L1 slot of its satellite is
    rig = Rig({0: ("L5", 4), 1: ("L1CA", 4)})
    rig.load(1, *l1())
    rig.load(0, handmade.results(N, "L5", syncs=[(1_500, 1_480, 1)]), None)
    assert [c.signal for c in at_dump(rig, 12_500).cells] == ["L1CA"]
    rig = with_pilot("L5")
    rig.navs[0] = {}
    assert at_dump(rig, 12_500) is None


def from_the_week_s_start(signal, prn, syncs, **marks):
    """An L1 slot whose dump 0 was sent as the week began, and a pilot slot."""
    navs = handmade.nav_steps(N, [(TAG_AT, TAG_DUMP, TAG_DUMP)], BLOCKS)
    rig = Rig({0: ("L1CA", 4), 1: (signal, prn)}, {1: 0} if signal == "L5" else {})
    rig.load(0, handmade.results(N), navs)
    rig.load(1, handmade.results(N, signal, syncs=syncs, **marks), None)
    return rig


def test_an_l5_pilot_whose_first_period_was_sent_as_the_week_began():
    # the time of its dump 0 is then 0 ms of the week: a time like any other
    rig = from_the_week_s_start("L5", 4, [(1_500, 1_480, 1)])
    c = cell(at_dump(rig, 12_500), "L5")
    assert (c.causes, c.pseudorange) == (CAUSE_FIRST, TRAVEL_MS * M_PER_MS)
    assert cell(at_dump(rig, 12_501), "L5").causes == 0
    epoch = at_dump(rig, 12_502, code={1: U5 // 2})  # contradicted like any other
    assert [c.signal for c in epoch.cells] == ["L1CA"]
    assert cell(at_dump(rig, 12_503), "L5").causes == CAUSE_NAMED


def test_an_e5a_pilot_whose_first_period_was_sent_as_the_week_began():
    # chip 0 of the secondary code left at dump 1,400, a multiple of 100 ms of the week,
    # and the travel time by the clock is 68 ms; the second sync's chip 0 is 7 dumps
    # later, so each dump was sent 7 ms earlier than the first sync has it
    syncs = [(1_500, 1_400, 1), (13_085, 13_007, 1)]
    rig = from_the_week_s_start("E5A", 13, syncs, dropped={13_000})
    c = cell(at_dump(rig, 12_500), "E5A", 13)
    assert (c.causes, c.pseudorange) == (CAUSE_FIRST, TRAVEL_MS * M_PER_MS)
    assert cell(at_dump(rig, 12_501), "E5A", 13).causes == 0
    new = 13_087 + 20 * (SYNC_STANDS - 1)  # its sums end at 13,086, 13,106, ...
    assert [c.signal for c in at_dump(rig, new - 1).cells] == ["L1CA"]
    c = cell(at_dump(rig, new), "E5A", 13)
    assert (c.causes, c.pseudorange) == (CAUSE_NAMED, (TRAVEL_MS + 7) * M_PER_MS)


def test_an_l5_pilot_named_at_the_strobe_its_l1_slot_s_period_began_the_week():
    # the L1 slot's period under way at the first strobe was sent at 0 ms of the week
    start = (TAG_DUMP - 12_500) % WEEK_MS
    rig = Rig({0: ("L1CA", 4), 1: ("L5", 4)}, {1: 0})
    rig.load(0, handmade.results(N), handmade.nav_steps(N, [(TAG_AT, TAG_DUMP, start)], BLOCKS))
    rig.load(1, handmade.results(N, "L5", syncs=[(1_500, 1_480, 1)]), None)
    epoch = at_dump(rig, 12_500)
    assert epoch.ms == TRAVEL_MS and [c.signal for c in epoch.cells] == ["L1CA", "L5"]


def test_no_time_before_the_sync_has_stood():
    # the sync at dump 12,000 with origin 11,990: its sums end at 12,009, 12,029, ...
    rig = with_pilot("E5A", 13, syncs=[(12_000, 11_990, 1)])
    stood = 11_990 + 20 * SYNC_STANDS - 1
    at_dump(rig, 12_100)
    assert [c.signal for c in at_dump(rig, stood).cells] == ["L1CA"]
    assert cell(at_dump(rig, stood + 1), "E5A", 13).causes == CAUSE_FIRST


def test_a_dropped_sync_and_a_new_one():
    rig = with_pilot("E5A", 13, syncs=[(1_500, 1_480, 1), (13_085, 13_060, -1)], dropped={13_000})
    at_dump(rig, 12_900)
    a = cell(at_dump(rig, 13_000), "E5A", 13)
    assert a.causes == 0 and a.pseudorange == 48 * M_PER_MS
    new = 13_080 + 20 * SYNC_STANDS  # ten sums of the new grid after the dump of the sync
    for k in (13_001, 13_086, new - 1):
        assert [c.signal for c in at_dump(rig, k).cells] == ["L1CA"], k
    b = cell(at_dump(rig, new), "E5A", 13)
    assert (b.causes, b.lli) == (CAUSE_NAMED, LLI_SLIP)
    assert b.pseudorange == 28 * M_PER_MS  # the new origin is 20 dumps off the old one's
    assert b.phase - a.phase == -(new - 13_000) / 8 - 0.5  # with the new polarity


def test_a_new_sync_of_an_l5_pilot_keeps_its_time_and_is_a_slip():
    rig = with_pilot("L5", syncs=[(1_500, 1_480, 1), (13_085, 13_060, -1)], dropped={13_000})
    at_dump(rig, 12_900)
    a = cell(at_dump(rig, 13_000), "L5")
    new = 13_080 + 20 * SYNC_STANDS
    for k in (13_001, new - 1):
        assert [c.signal for c in at_dump(rig, k).cells] == ["L1CA"], k
    b = cell(at_dump(rig, new), "L5")
    assert (a.causes, b.causes, b.lli) == (0, CAUSE_NAMED, LLI_SLIP)
    assert a.pseudorange == b.pseudorange == TRAVEL_MS * M_PER_MS
    assert b.phase - a.phase == -(new - 13_000) / 8 - 0.5
    assert cell(at_dump(rig, new + 1), "L5").causes == 0


def test_a_new_sync_without_a_drop_has_to_stand_again():
    rig = with_pilot("L5", syncs=[(1_500, 1_480, 1), (12_400, 12_380, 1)])
    assert cell(at_dump(rig, 12_390), "L5").causes == CAUSE_FIRST
    # the tenth sum of the new sync completes at dump 12,599
    for k in (12_500, 12_599):
        assert [c.signal for c in at_dump(rig, k).cells] == ["L1CA"], k
    assert cell(at_dump(rig, 12_600), "L5").causes == CAUSE_NAMED


def test_sums_after_a_dropped_sync_do_not_make_it_stand():
    # a sync dropped after three sums, and results that go on carrying sums as no loop's
    # do: they are no sums of a sync
    results = handmade.results(N, "E5A", syncs=[(12_000, 11_990, 1)], dropped={12_049})
    for d in range(12_069, 12_400, 20):
        results[d] = replace(results[d], events=results[d].events | EV_SUM | EV_COAST)
    rig = Rig({0: ("L1CA", 4), 1: ("E5A", 13)})
    rig.load(0, *l1())
    rig.load(1, results, None)
    for k in (12_100, 12_300, 12_400):
        assert [c.signal for c in at_dump(rig, k).cells] == ["L1CA"], k


@pytest.mark.parametrize(
    "ahead, travel", [(0, 68), (46, 22), (47, 121), (-53, 121), (-54, 122 - 100)]
)
def test_an_e5a_time_in_its_window(ahead, travel):
    # the code start with secondary chip 0 left on a multiple of 100 ms; the origin is
    # moved so that the pilot's travel time by the clock is 68 ms less `ahead`
    lo, hi = E5A_WINDOW_MS
    assert (lo, hi) == (22, 122) and lo <= travel < hi
    origin = 1_400 + (TAG_DUMP - TAG_MS) % 100 - ahead  # chip 0 at a multiple of 100 ms
    rig = with_pilot("E5A", 13, syncs=[(1_500, origin, 1)])
    c = cell(at_dump(rig, 12_500), "E5A", 13)
    assert (c.system, c.causes) == ("E", CAUSE_FIRST)
    assert c.pseudorange == travel * M_PER_MS


def test_an_e5a_time_at_the_edges_of_its_window_by_units():
    origin = 1_400 + (TAG_DUMP - TAG_MS) % 100 - 46  # a travel time of 22 ms at code phase 0
    for code, travel in ((0, 22.0), (1, 122.0), (U5 - 1, 121.0)):
        rig = with_pilot("E5A", 13, syncs=[(1_500, origin, 1)])
        c = cell(at_dump(rig, 12_500, code={1: code}), "E5A", 13)
        assert c.pseudorange == pytest.approx(travel * M_PER_MS, abs=1.0)
        # one unit short of 122 ms is 122 ms in binary64: the window is kept in integers
        assert 22 * M_PER_MS <= c.pseudorange <= 122 * M_PER_MS
    # with 23 ms at code phase 0, a period that is a unit under way and one that is all
    # but a unit of a millisecond under way are in the window still
    for code, travel in ((1, 23.0), (U5 - 1, 22.0)):
        rig = with_pilot("E5A", 13, syncs=[(1_500, origin + 1, 1)])
        c = cell(at_dump(rig, 12_500, code={1: code}), "E5A", 13)
        assert c.pseudorange == pytest.approx(travel * M_PER_MS, abs=1.0)


def test_a_coasted_sum_and_the_twenty_dumps_after_it():
    rig = with_pilot("E5A", 13, coast={13_019})
    causes = {k: cell(at_dump(rig, k), "E5A", 13).causes for k in (13_019, 13_020, 13_040, 13_041)}
    assert causes == {13_019: CAUSE_FIRST, 13_020: CAUSE_COAST, 13_040: CAUSE_COAST, 13_041: 0}
    # phases further apart: the one before the sum and the first after the twenty dumps
    rig = with_pilot("E5A", 13, coast={13_019})
    at_dump(rig, 13_000)
    assert cell(at_dump(rig, 13_039), "E5A", 13).causes == CAUSE_COAST
    rig = with_pilot("E5A", 13, coast={13_019})
    at_dump(rig, 13_040)
    assert cell(at_dump(rig, 13_060), "E5A", 13).causes == 0
    # a phase in the period of the sum that follows is formed before that sum is whole
    rig = with_pilot("E5A", 13, coast={13_019})
    at_dump(rig, 13_039)
    assert cell(at_dump(rig, 13_060), "E5A", 13).causes == CAUSE_COAST


def test_a_sum_near_the_wrap():
    under = float.fromhex("0x1.6666666666665p-2")  # the next value below 0.35
    assert under < NEAR_WRAP == 0.35
    rig = with_pilot("E5A", 13, errors={13_019: -NEAR_WRAP, 13_039: under})
    causes = {k: cell(at_dump(rig, k), "E5A", 13).causes for k in (13_019, 13_020, 13_021, 13_040)}
    assert causes == {13_019: CAUSE_FIRST, 13_020: CAUSE_WRAP, 13_021: 0, 13_040: 0}
    # a sum that took no phase error has none to be near the wrap
    rig = with_pilot("E5A", 13)
    rig.results[1][13_019] = replace(rig.results[1][13_019], phase_error=0.4, phase_valid=False)
    at_dump(rig, 13_019)
    assert cell(at_dump(rig, 13_020), "E5A", 13).causes == 0


def test_a_pilots_window_and_its_lost_dumps():
    rig = with_pilot("L5", unlocked={12_999}, gaps={14_010: 2}, late={14_020})
    assert cell(at_dump(rig, 12_999), "L5").causes == CAUSE_FIRST
    # a pilot has no half cycle to leave open, and an observation without a phase
    # carries neither bit and no cause
    c = cell(at_dump(rig, 13_000), "L5")
    assert c.phase is None and c.lli == 0 and c.causes == 0
    assert cell(at_dump(rig, 14_000), "L5").causes == CAUSE_WINDOW
    assert cell(at_dump(rig, 14_011), "L5").causes == CAUSE_GAP
    assert cell(at_dump(rig, 14_021), "L5").causes == CAUSE_LATE


# Sets out of order, late, and counters at their ends


def test_sets_out_of_order():
    rig = Rig({0: ("L1CA", 4), 1: ("L1CA", 9)})
    rig.load(0, *l1())
    rig.load(1, *l1(9))
    assert len(at_dump(rig, 12_500).cells) == 2
    rig.events.clear()
    # a sequence repeated: no epoch
    assert at_dump(rig, 12_501, seq=rig.seq) is None and rig.events == [(EVT_SEQ_REPEAT, -1)]
    # one skipped: counted, and the epoch stands
    epoch = at_dump(rig, 12_502, seq=rig.seq + 2)
    assert len(epoch.cells) == 2 and rig.events[1:] == [(EVT_SET_SKIPPED, -1)]
    assert rig.rx.skipped == 1
    # a set that leaves a slot out: no cell of that slot
    assert [c.prn for c in at_dump(rig, 12_503, leave={0}).cells] == [9]
    assert [c.causes for c in at_dump(rig, 12_504).cells] == [0, 0]
    # a sample count that steps back, as after the core was started again: no epoch
    rig.events.clear()
    assert at_dump(rig, 12_400) is None and rig.events == [(EVT_SEQ_REPEAT, -1)]
    assert at_dump(rig, 12_505).ms == TAG_MS + 12_505 - TAG_DUMP + TRAVEL_MS


def test_the_state_of_the_strobes_dump_is_used_whatever_came_after():
    # an event just after the strobe's dump does not reach back into its epoch
    def run(more):
        rig = rig_l1(unlocked={12_999}, late={12_997})
        return rig, [at_dump(rig, k, more=more) for k in (12_990, 12_995, 12_998)]

    _, want = run(0)
    assert [cell(e).causes for e in want] == [0, 0, CAUSE_LATE]
    for more in (5, HISTORY - 1):
        assert run(more)[1] == want
    rig, got = run(HISTORY + 1)
    assert got == [None, None, None]
    assert rig.events == [(EVT_CLOCK_SET, -1)] + [(EVT_SET_LATE, -1)] * 3
    rig, got = run(HISTORY)
    assert got[0] is None
    # sixteen results are kept: a set fifteen behind gives its epoch, one sixteen behind
    # is late
    rig = rig_l1()
    assert cell(at_dump(rig, 12_600, more=15)).causes == 0
    assert at_dump(rig, 12_700, more=16) is None
    assert rig.events == [(EVT_CLOCK_SET, -1), (EVT_SET_LATE, -1)]


def test_a_receiver_a_slot_and_a_set_that_are_refused():
    # an epoch interval that does not divide a week has no grid at the week's end
    for fs_num, fs_den, interval in ((24_000_000, 1, 0), (24_000_000, 1, 11), (0, 1, 1000)):
        with pytest.raises(ValueError):
            Receiver(fs_num, fs_den, interval, {}, {})
    Receiver(24_000_000, 1, 7, {}, {})
    with pytest.raises(ValueError):
        Receiver(24_000_000, 1, 1, {0: ("L1CA", 256)}, {})
    Receiver(24_000_000, 1, 1, {0: ("L1CA", 255)}, {})
    # a set in order that names a slot not started, or a code phase of a period, is
    # refused with nothing changed: the set that follows is not one after a skipped one
    rig = rig_l1()
    rig.feed(0, 12_600)
    units = code_units("L1CA")
    for sampled in ({0: Sampled(12_600, 0, 0.0), 3: Sampled(12_600, 0, 0.0)}, {0: Sampled(12_600, units, 0.0)}):
        with pytest.raises(ValueError):
            rig.rx.strobe(rig.seq + 1, 12_600 * P, sampled)
    epoch, events = rig.rx.strobe(rig.seq + 1, 12_600 * P, {0: Sampled(12_600, units - 1, 0.0)})
    assert epoch is not None and events == []
    # a set out of order is answered as one, whatever it names
    odd = {3: Sampled(12_600, 0, 0.0, 0.4), 0: Sampled(12_600, units, 0.0)}
    assert rig.rx.strobe(rig.seq + 1, 12_600 * P, odd) == (None, [(EVT_SEQ_REPEAT, -1)])


def test_a_strobe_whose_dump_has_not_been_served_is_refused():
    rig = rig_l1()
    with pytest.raises(ValueError, match="not been served"):
        rig.rx.strobe(rig.seq + 1, 13_000 * P, {0: Sampled(13_000, 0, 0.0)})
    # and nothing of the set was taken: with the result there the same set gives its
    # epoch, and the two sets skipped before it are counted once
    early = (rig.seq + 3, 12_600 * P, {0: Sampled(12_600, 0, 100.0)})
    with pytest.raises(ValueError, match="not been served"):
        rig.rx.strobe(*early)
    rig.feed(0, 12_600)
    epoch, events = rig.rx.strobe(*early)
    assert epoch.seq == rig.seq + 3 and events == [(EVT_SET_SKIPPED, -1)]
    assert rig.rx.skipped == 2
    # a set out of order is answered as one, whatever its dumps
    again = (rig.seq + 3, 12_600 * P, {0: Sampled(13_000, 0, 100.0)})
    assert rig.rx.strobe(*again) == (None, [(EVT_SEQ_REPEAT, -1)])
    # the dump before a slot's first is one whose state is not kept: such a set is late
    rx = Receiver(24_000_000, 1, 1, {0: ("L1CA", 4)}, {})
    assert rx.strobe(1, 0, {0: Sampled(-1, 0, 0.0)}) == (None, [(EVT_SET_LATE, -1)])
    # and so is any dump before the one of a slot's first result
    rx.dump(0, handmade.results(1, first=5)[5])
    for seq, n in ((2, 0), (3, 4)):
        assert rx.strobe(seq, seq * P, {0: Sampled(n, 0, 0.0)}) == (None, [(EVT_SET_LATE, -1)])
    # and a dump between two results that neither told as lost
    rx.dump(0, handmade.results(8, first=7)[7])
    assert rx.strobe(4, 4 * P, {0: Sampled(6, 0, 0.0)}) == (None, [(EVT_SET_LATE, -1)])


def unbroken(**kw):
    """The epochs of a run from dump 12,500 to 13,499, one a millisecond."""
    slots = {0: ("L1CA", 4), 1: ("L5", 4), 2: ("E5A", 13)}
    base, origin = kw.get("base", 0), kw.get("origin", 0)
    tag_ms, store = kw.get("tag_ms", TAG_MS), kw.get("store")
    rig = Rig(slots, {1: 0}, store=store, origin=origin, seq0=kw.get("seq0", 0))
    navs = handmade.nav_steps(N, [(TAG_AT, TAG_DUMP + base, tag_ms)], BLOCKS)
    rig.load(0, handmade.results(N, first=base), navs, base=base)
    for slot, signal in ((1, "L5"), (2, "E5A")):
        sync = [(base + 1_500, base + 1_480, 1)]
        rig.load(slot, handmade.results(N, signal, first=base, syncs=sync), None, base=base)
    return rig, [rig.strobe(k * P) for k in range(12_500, 13_500)]


def test_counters_across_their_ends():
    _, want = unbroken()
    # the sequence across 2^32, the sample count across 2^48, the dump count across 2^32
    base = 2**32 - 13_000
    rig, got = unbroken(seq0=2**32 - 400, origin=2**48 - 12_900 * P, base=base)
    assert len(got) == 1000 and None not in got
    for a, b in zip(got, want, strict=True):
        assert (a.ms, a.cells) == (b.ms, b.cells)
    assert got[0].seq == 2**32 - 399 and got[-1].seq == 2**32 + 600
    assert got[0].sample == 2**48 - 400 * P and got[-1].sample == 2**48 + 599 * P
    assert rig.events == [(EVT_CLOCK_SET, -1)]
    # the count of the week across its end, and with it the week
    store = Store()
    store.load(data_set(4, 2190, 604_000))
    start = WEEK_MS - (12_500 - TAG_DUMP) - TRAVEL_MS - 532  # the first epoch 532 ms before
    _, got = unbroken(tag_ms=start, store=store)
    for i, (a, b) in enumerate(zip(got, want, strict=True)):
        assert a.cells == b.cells
        assert (a.ms, a.week) == ((WEEK_MS - 532 + i) % WEEK_MS, 2190 + (i >= 532))


def test_sets_at_the_limits_of_their_counters():
    # a sequence 2^31 - 1 on has gone on by that many; 2^31 on is a step back
    rig = rig_l1()
    rig.events.clear()
    assert cell(at_dump(rig, 12_501, seq=rig.seq + 2**31 - 1)).causes == 0
    assert rig.events == [(EVT_SET_SKIPPED, -1)] and rig.rx.skipped == 2**31 - 2
    assert at_dump(rig, 12_502, seq=rig.seq + 2**31) is None
    assert rig.events[1:] == [(EVT_SEQ_REPEAT, -1)]
    # and the set after the long step is the next one
    rig = rig_l1()
    at_dump(rig, 12_501, seq=rig.seq + 2**31 - 1)
    rig.events.clear()
    assert cell(at_dump(rig, 12_502)).causes == 0 and rig.events == []
    # a sample count goes on by up to 2^47: here by the last whole millisecond under it
    rig = rig_l1()
    rig.events.clear()
    on = (2**47 // P) * P
    assert 2**46 < on < 2**47 < on + P
    rig.origin += on - P
    epoch = at_dump(rig, 12_501)
    assert epoch.sample == on + 12_500 * P and rig.events == []
    assert epoch.ms == (TAG_MS + 7_768 + on // P) % WEEK_MS
    assert at_dump(rig, 12_502).ms == (TAG_MS + 7_769 + on // P) % WEEK_MS and rig.events == []
    # a set on the sample count of the one before is no set
    rig = rig_l1()
    assert rig.strobe(12_500 * P) is None
    assert rig.events == [(EVT_CLOCK_SET, -1), (EVT_SEQ_REPEAT, -1)]
    assert cell(at_dump(rig, 12_501)).causes == 0


def test_two_slots_on_one_signal_are_in_the_slots_order():
    rig = Rig({0: ("L1CA", 9), 1: ("L1CA", 4), 2: ("L1CA", 4)})
    for slot, (_, prn) in rig.slots.items():
        rig.load(slot, *l1(prn))
    cells = at_dump(rig, 12_500).cells
    assert [c.prn for c in cells] == [4, 4, 9]
    assert [c.phase for c in cells[:2]] == [-(101.0 + 12_500 / 8), -(102.0 + 12_500 / 8)]


def test_thirty_two_slots_that_agree():
    # tracks as no loop starts them: a tag at the first dump, a window closed at the next
    slots = {slot: ("L1CA", 32 - slot) for slot in range(32)}
    rig = Rig(slots)
    for slot, (_, prn) in slots.items():
        results = handmade.results(40)
        results[1] = replace(results[1], events=EV_WINDOW, phase_lock=0.9, lock_valid=True)
        rig.load(slot, results, handmade.nav_steps(40, [(0, 0, TAG_MS + slot % 3)], prn=prn))
    for k in (1, 2, 3):
        cells = at_dump(rig, k).cells
        assert [c.prn for c in cells] == list(range(1, 33))
        assert all((c.phase is not None) == (k > 1) for c in cells)
    assert rig.events == [(EVT_CLOCK_SET, -1)] and rig.rx.clock_slot == 2


def test_the_events_of_one_set_at_their_most():
    # every track ends with the dump after the one under way, a set was skipped, three
    # slots agree against twenty-nine that each name a time of their own, and the clock
    # is set
    slots = {slot: ("L1CA", 32 - slot) for slot in range(32)}
    rig = Rig(slots)
    for slot, (_, prn) in slots.items():
        results = handmade.results(40, ended=2)
        results[1] = replace(results[1], events=EV_WINDOW, phase_lock=0.9, lock_valid=True)
        tag = TAG_MS + (0 if slot < 3 else 1000 * slot)
        rig.load(slot, results, handmade.nav_steps(40, [(0, 0, tag)], prn=prn))
    assert at_dump(rig, 0) is None and rig.events == []
    epoch = at_dump(rig, 1, more=1, seq=rig.seq + 2)
    assert rig.events == [
        *((EVT_TRACK_END, slot) for slot in range(32)),
        (EVT_SET_SKIPPED, -1),
        *((EVT_TAG_DROPPED, slot) for slot in range(3, 32)),
        (EVT_CLOCK_SET, -1),
    ]
    assert len(rig.events) == 63 and [c.prn for c in epoch.cells] == [30, 31, 32]


# What a receiver refuses


def test_slots_that_cannot_be():
    rx = Receiver(24_000_000, 1, 1000, {0: ("L1CA", 4), 1: ("L5", 4)}, {1: 0})
    with pytest.raises(ValueError, match="twice"):
        rx.slot(1, "L5", 4)
    for partners, why in (({1: 2}, "no L1"), ({1: 1}, "no L1"), ({0: 1}, "takes no time")):
        with pytest.raises(ValueError, match=why):
            Receiver(24_000_000, 1, 1000, {0: ("L1CA", 4), 1: ("L5", 4)}, partners)
    with pytest.raises(ValueError, match="another satellite"):
        Receiver(24_000_000, 1, 1000, {0: ("L1CA", 9), 1: ("L5", 4)}, {1: 0})
    with pytest.raises(ValueError, match="E1"):
        Receiver(24_000_000, 1, 1000, {0: ("E1", 4)}, {})
    with pytest.raises(KeyError):
        rx.dump(5, handmade.results(1)[0], None)


def test_a_result_numbered_zero_is_no_dumps_and_one_out_of_order_is_refused():
    rig = rig_l1()
    assert cell(at_dump(rig, 12_600)).causes == 0
    last = rig.results[0][12_600]
    # a skipped first dump's result carries the number 0: nothing of it is taken
    rig.rx.dump(
        0, replace(last, epoch=0, events=EV_WINDOW, phase_lock=0.0, ended=handmade.ENDED_LOCK)
    )
    for again in (12_600, 12_599):
        with pytest.raises(ValueError, match="after that of dump 12600"):
            rig.rx.dump(0, rig.results[0][again])
    c = cell(at_dump(rig, 12_601))
    assert c.phase is not None and c.causes == 0


def test_a_window_event_is_what_closes_a_window():
    # a result that carries a lock value without the event changes nothing
    results = handmade.results(N)
    results[12_800] = replace(results[12_800], phase_lock=0.0, lock_valid=False)
    assert not results[12_800].events & EV_WINDOW
    rig = Rig({0: ("L1CA", 4)})
    rig.load(0, results, l1()[1])
    at_dump(rig, 12_500)
    assert cell(at_dump(rig, 12_900)).phase is not None


def test_a_window_without_a_lock_value_is_not_locked():
    results = handmade.results(N)
    results[12_999] = replace(results[12_999], lock_valid=False)
    rig = Rig({0: ("L1CA", 4)})
    rig.load(0, results, l1()[1])
    assert cell(at_dump(rig, 12_999)).phase is not None
    c = cell(at_dump(rig, 13_000))
    assert c.phase is None and c.lli == LLI_HALF_CYCLE


def test_a_window_at_a_quarter_is_locked():
    for value, locked in ((0.25, True), (nextafter(0.25, 0.0), False)):
        results = handmade.results(N)
        results[12_999] = replace(results[12_999], phase_lock=value)
        rig = Rig({0: ("L1CA", 4)})
        rig.load(0, results, l1()[1])
        assert cell(at_dump(rig, 12_999)).phase is not None
        assert (cell(at_dump(rig, 13_000)).phase is not None) == locked


def test_a_word_that_ends_with_the_event_does_not_settle_it():
    # windows that close at the dumps 800, 1,800, ...: one closes unlocked at 16,800, the
    # last dump of a word, and the word that ends at 17,400 is the first after it
    rig = Rig({0: ("L1CA", 4)})
    rig.load(0, handmade.results(N - 801, first=801, unlocked={16_800}), l1()[1])
    assert cell(at_dump(rig, 16_800)).causes == CAUSE_FIRST
    for k in (16_801, 17_400):
        c = cell(at_dump(rig, k))
        assert c.phase is None and c.lli == LLI_HALF_CYCLE, k
    assert cell(at_dump(rig, 17_401)).lli == 0  # settled; the window of 17,800 gives lock
    assert cell(at_dump(rig, 17_801)).causes == CAUSE_WINDOW


# A slot's first dumps, and the numbers of the causes and the events


def early(lock, **marks):
    """An L1 slot as no loop and no decode start one: its first result closes a window
    with the lock value `lock`, and the decode's first step carries a tag."""
    results = handmade.results(N, **marks)
    results[0] = replace(results[0], events=EV_WINDOW, phase_lock=lock, lock_valid=True)
    rig = Rig({0: ("L1CA", 4)})
    rig.load(0, results, handmade.nav_steps(N, [(0, 0, TAG_MS)]))
    return rig


def test_a_slot_that_has_just_started_carries_no_mark():
    rig = early(0.9)
    # the state before the first result has neither the tag nor the lock
    assert at_dump(rig, 0) is None and rig.rx.clock is None and rig.rx.clock_slot is None
    causes = [cell(at_dump(rig, k)).causes for k in (1, 2, 3)]
    assert causes == [CAUSE_FIRST | CAUSE_START, CAUSE_START, CAUSE_START]
    assert rig.events == [(EVT_CLOCK_SET, -1)]


def test_an_event_at_a_slots_first_dump_is_an_event():
    # the window that closes unlocked at dump 0 waits for the word that ends with dump 600
    rig = early(0.1)
    for k, lli in ((1, LLI_HALF_CYCLE), (600, LLI_HALF_CYCLE), (601, 0)):
        c = cell(at_dump(rig, k))
        assert c.phase is None and c.lli == lli, k
    assert cell(at_dump(rig, 1_000)).causes == CAUSE_FIRST | CAUSE_START


def test_a_held_first_dump_leaves_the_five_hundred_like_any_other():
    # the first dump and forty-nine from 600 on are held: by then the first is no longer
    # one of the five hundred, though dump 499, after which it leaves, was lost
    rig = early(0.9, held={0, *range(600, 649)}, gaps={500: 1})
    assert cell(at_dump(rig, 560)).causes == CAUSE_FIRST | CAUSE_START
    c = cell(at_dump(rig, 649))
    assert c.phase is not None and c.causes == CAUSE_START


def test_the_causes_and_the_events_by_number():
    causes = (
        CAUSE_FIRST, CAUSE_START, CAUSE_WINDOW, CAUSE_FADE, CAUSE_COAST, CAUSE_WRAP,
        CAUSE_POLARITY, CAUSE_GAP, CAUSE_LATE, CAUSE_TURNS, CAUSE_NAMED,
    )  # fmt: skip
    assert causes == (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)
    events = (
        EVT_TRACK_END, EVT_TAG_DROPPED, EVT_CLOCK_SET, EVT_CLOCK_RESET,
        EVT_SET_SKIPPED, EVT_SET_LATE, EVT_SEQ_REPEAT,
    )  # fmt: skip
    assert events == (1, 2, 3, 4, 5, 6, 7)
