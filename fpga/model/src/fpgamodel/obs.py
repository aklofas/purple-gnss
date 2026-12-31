"""The observations of a receiver that runs: from the results of the loops, the steps of
the decodes and the latch sets of the measurement strobes to pseudorange, carrier phase,
Doppler and C/N0 with their flags, at the epochs of one receiver clock.

`pyrx.observables` makes observations of whole tracks, and knows at every epoch what came
after it. Here every decision is a function of what a slot has seen up to a dump, and the
state is bounded. The rules are those of the rules page (`docs/receiver-rules.md`, "The
receiver clock, and channels that contradict each other" to "Doppler and C/N0"); what
follows is how they are held here.

Dumps. A dump is one code period, numbered as in `fpgamodel.nav` (a result's `epoch` less
one). A strobe falls into the period of some dump `n`, the period under way. A slot's part
of an epoch is formed from what the slot had seen before the result of dump `n` (an event
at a dump is the business of the phases after it, as in `pyrx`), with the Doppler and the
C/N0 of that result. Results reach a receiver before the latch set they belong to, so a
slot keeps that state for its last `HISTORY` results, and a slot's part of an epoch does
not depend on how far its results have run on: it is the same whenever the set comes, and
there is none when the set comes too late. Two things are not kept by dump number: the
week and the vote on it are the store's when the set is taken (`_week`), and a track's
end is told with the next set taken (`pending`).

Inputs are plain. Per dump: a loop's `StepResult` and, of an L1 slot, the decode's
`NavStep`. Per strobe: the sequence and the sample count of the latch set and, per slot, a
`Sampled`: the dump under way, the code phase in units of `code_units`, the accumulated
carrier phase in cycles and the residual of its count of turns. Two drivers make them: one
from the latches of the channels (`Turns`, `code_time`), one from the tracks of `pyrx`.

The arithmetic of a time is in integers to the last step: whole milliseconds, the samples
into a millisecond and the units into a code period; then binary64 operations in a fixed
order (`pseudorange`), which a Cortex-M7 repeats bit for bit.
"""

from collections import deque
from dataclasses import dataclass
from fractions import Fraction
from math import gcd

from pyrx._obsquality import (
    COAST_RETURN,
    FADE_SLIP,
    FADE_SPAN,
    LLI_HALF_CYCLE,
    LLI_SLIP,
    NEAR_WRAP,
)
from pyrx._obstime import (
    AGREE_MIN,
    AGREE_TIME,
    ANCHOR_TOLERANCE,
    TRAVEL_TIME_MIN,
    TRAVEL_TIME_NOMINAL,
    agreement,
)
from pyrx.codes import CA_PERIOD
from pyrx.gpstime import WEEK_S
from pyrx.observables import T_LOCK
from pyrx.signalspec import SIGNALS
from pyrx.tracking import PLI_LOCKED

from fpgamodel.channel import Measurement
from fpgamodel.loop import (
    EV_COAST,
    EV_GAP,
    EV_LATE,
    EV_SUM,
    EV_SYNC,
    EV_SYNC_DROPPED,
    EV_WINDOW,
    SYNC_CONFIRM_SUMS,
    StepResult,
)
from fpgamodel.nav import NAV_EV_TAG, NavStep
from fpgamodel.store import Store

TRAVEL_MS = round(TRAVEL_TIME_NOMINAL * 1000)  # the travel time that sets the clock
AGREE_MS = round(
    AGREE_TIME * 1000
)  # transmit times this close agree, AGREE_MIN and more outvote the others
HISTORY = 16  # results back for which a slot keeps the state an epoch is formed from
GRID_NS = round(ANCHOR_TOLERANCE * 1e9)  # an L5 pilot's distance from its L1 slot's periods
SYNC_STANDS = SYNC_CONFIRM_SUMS  # coherent sums after which a pilot's sync has stood
# the travel times a Galileo E5a pilot's time is chosen in, in ms: 100 ms of them
E5A_WINDOW_MS = (round(TRAVEL_TIME_MIN * 1000), round(TRAVEL_TIME_MIN * 1000) + 100)
TURN_LIMIT = 0.25  # cycles of residual past which the count of turns is not believed
START_DUMPS = round(T_LOCK / CA_PERIOD)  # dumps of a track whose phases carry the bit
FADE_DUMPS = round(FADE_SLIP / CA_PERIOD)  # held dumps within FADE_SPAN_DUMPS that are a fade
FADE_SPAN_DUMPS = round(FADE_SPAN / CA_PERIOD)
WEEK_MS = 1000 * WEEK_S
M_PER_MS = 299_792.458  # the speed of light in m/ms

# Why a phase carries the lost-lock bit: the slot's first phase; a phase in the first two
# seconds of its track; a lock window that closed unlocked; a fade (L1); a coasted sum or
# the 20 dumps after one, and a sum taken near the wrap (pilots); a change of the data
# polarity (L1); lost dumps; a late commit; the count of turns not believed; a tag, a
# clock or a pilot's time named again
CAUSE_FIRST, CAUSE_START, CAUSE_WINDOW, CAUSE_FADE, CAUSE_COAST, CAUSE_WRAP = 1, 2, 4, 8, 16, 32
CAUSE_POLARITY, CAUSE_GAP, CAUSE_LATE, CAUSE_TURNS, CAUSE_NAMED = 64, 128, 256, 512, 1024

# What a receiver reports beside its epochs (`fpgamodel.store` has the eighth): a slot's
# track ended; a slot was outvoted and lost its tag; the clock was set; it was set anew;
# latch sets were skipped; a set came too late for an epoch; a set was not after the one
# before
EVT_TRACK_END, EVT_TAG_DROPPED, EVT_CLOCK_SET, EVT_CLOCK_RESET = 1, 2, 3, 4
EVT_SET_SKIPPED, EVT_SET_LATE, EVT_SEQ_REPEAT = 5, 6, 7

SYSTEMS = {"L1CA": "G", "L5": "G", "E5A": "E"}
U_L1 = 4 * SIGNALS["L1CA"].code_length * 2**32  # `code_units` of L1 C/A


# Latches


class Extender:
    """A counter of `bits` bits extended by its differences: a word that lies more than
    half the range behind the one before has gone on past the counter's end; one that
    lies half the range or less behind is a step back."""

    def __init__(self, bits: int):
        self.range = 1 << bits
        self.last: int | None = None

    def at(self, word: int) -> int:
        """The word extended, the counter left as it is."""
        if self.last is None:
            return word
        back = (self.last - word) % self.range
        return self.last + (-back if back <= self.range // 2 else self.range - back)

    def take(self, word: int) -> int:
        self.last = self.at(word)
        return self.last


def code_units(signal: str) -> int:
    """The units of code phase in one code period: a latch counts quarter chips and 2^-32
    of one."""
    return 4 * SIGNALS[signal].code_length * 2**32


def code_time(signal: str, latch: Measurement) -> tuple[int, int]:
    """(The latched count of dumps, the code phase in units of `code_units`). The count
    is that of the dump under way when the channel's first dump was a whole period, and
    one more when a loop skipped a partial first dump."""
    if not 0 <= latch.chip_q < 4 * SIGNALS[signal].code_length:
        raise ValueError(f"{signal}: no quarter chip {latch.chip_q}")
    return latch.epoch, latch.chip_q * 2**32 + latch.code_frac


@dataclass(frozen=True)
class Clock:
    """The receiver clock: `ms` milliseconds of the week at the sample count `sample`,
    and from there on samples at the nominal rate `fs_num / fs_den` Hz. (In 64 bits the
    product in `at` holds for 2^63 / q samples from the clock's setting.)"""

    ms: int
    sample: int
    fs_num: int
    fs_den: int

    @property
    def p(self) -> int:
        """The parts of a millisecond `at` counts in: the samples in a millisecond, for a
        rate that has a whole number of them; for any other the samples in the fewest
        milliseconds that hold a whole number (the rate over 1 kHz in lowest terms is
        `p / q`)."""
        return self.fs_num // gcd(self.fs_num, 1000 * self.fs_den)

    def at(self, sample: int) -> tuple[int, int]:
        """Receiver time at a sample count: (whole milliseconds, counted on past the end
        of the week; parts of `p` into the millisecond)."""
        q = 1000 * self.fs_den // gcd(self.fs_num, 1000 * self.fs_den)
        whole, part = divmod((sample - self.sample) * q, self.p)
        return self.ms + whole, part

    def ms_at(self, sample: int) -> Fraction:
        whole, part = self.at(sample)
        return whole + Fraction(part, self.p)


def pseudorange(w_ms: int, part: int, p: int, code: int, units: int) -> float:
    """The pseudorange in m of a receive time `w_ms` whole milliseconds and `part / p` of
    one after the start of a code period, `code / units` of a millisecond into that
    period. The two parts of a millisecond are subtracted over their common denominator,
    which with the numerator fits 64 bits at 38.4 MHz and a code of 10,230 chips; then
    the two are made binary64 (a numerator above 2^53 rounds, to the nearest with ties to
    even; the denominator is a power of two times an odd number far under 2^53 and is
    exact) and one division, one sum and one product follow in binary64."""
    num = part * units - code * p
    return (w_ms + float(num) / float(p * units)) * M_PER_MS


# The carrier's whole turns


class Turns:
    """The accumulated carrier phase of one slot, counted between its strobes from the
    step words the loop gave, with the IF `f_if_num / f_if_den` of the sample rate removed.

    The word of dump j's result is in force from the period of dump j + 2; before that,
    the word the channel was started with. Between two strobes every code period is taken
    as equally long, which gives an estimate of the phase's advance good to a small part
    of a cycle; the latched phases give its fraction exactly, so the estimate only has to
    name the whole turns. What it is off by after that is the residual. Kept: the sum of
    the words in force over whole periods, and the last few periods' own.
    """

    def __init__(self, carr_step0: int, f_if_num: int, f_if_den: int):
        if f_if_den <= 0 or not 0 <= f_if_num < f_if_den:
            raise ValueError(f"an IF of {f_if_num}/{f_if_den} of the sample rate is no ratio")
        self.num, self.den = f_if_num, f_if_den
        self.word_now = _signed(carr_step0)
        self.next = 0  # the first period whose word is not yet known
        self.total = 0  # the words in force over the periods before `next`
        self.periods: deque[tuple[int, int, int]] = deque(maxlen=HISTORY + 3)
        self.turns = 0
        self.before: tuple | None = None  # the strobe before

    def word(self, n: int, carr_step: int) -> None:
        """Take the step word of dump `n`'s result; results come in order."""
        if n + 2 < self.next:
            raise ValueError(f"the word of dump {n} after that of dump {self.next - 3}: in order")
        self._until(n + 2)
        self.word_now = _signed(carr_step)
        self._until(n + 3)

    def _until(self, period: int) -> None:
        while self.next < period:
            self.periods.append((self.next, self.total, self.word_now))
            self.total += self.word_now
            self.next += 1

    def at(self, n: int, f: float, carr_phase: int, sample: int) -> tuple[float, float]:
        """(The accumulated phase in cycles, the residual in cycles) at a strobe on the
        sample count `sample`, `f` of the way through the period of dump `n`, with the
        latched NCO phase `carr_phase`. With nothing changed: KeyError for a period too
        long ago; ValueError for one whose word is not known yet (the word of dump
        `n - 2` or a later one has not come); ZeroDivisionError when the two strobes are
        no time apart that a count could be made over."""
        if n >= self.next:
            raise ValueError(f"the word of period {n} has not come")
        for period, total, word in self.periods:
            if period == n:
                break
        else:
            raise KeyError(n)
        if_turns, if_part = divmod(sample * self.num, self.den)
        residual = 0.0
        if self.before is not None:
            n0, f0, phase0, sample0, total0, word0, if_turns0 = self.before
            periods = (n - n0) + (f - f0)
            if periods == 0:
                raise ZeroDivisionError("the same strobe again: no time to count turns over")
            length = (sample - sample0) / periods  # samples a period
            whole = total - (total0 + word0)  # the periods between the two
            estimate = (word0 * (1.0 - f0) + whole + word * f) * length / 2.0**32
            part = (carr_phase - phase0) / 2.0**32
            nco_turns = round(estimate - part)
            residual = estimate - part - nco_turns
            self.turns += nco_turns - (if_turns - if_turns0)
        self.before = (n, f, carr_phase, sample, total, word, if_turns)
        return self.turns + (carr_phase / 2.0**32 - if_part / self.den), residual


def _signed(word: int) -> int:
    """A step word as a frequency either way: one of 2^31 and more is a negative one."""
    return word - 2**32 if word >= 2**31 else word


# A slot's state, dump by dump


@dataclass(frozen=True)
class SlotState:
    """What a slot had seen before the result of dump `n`, with that result's Doppler and
    C/N0. `first` is the first of the lost dumps before `n` that this state serves too.
    The dumps of the last events are -1 while there was none."""

    n: int
    first: int
    doppler: float
    cn0: float
    lock: bool = False  # the last lock window that closed was locked
    window: int = -1  # the last dump at which a window closed unlocked
    fade: int = -1  # the last held dump with the fade flag up
    coast: int = -1  # the last dump that completed a coasted sum
    wrap: int = -1  # the last dump that completed a sum taken near the wrap
    gap: int = -1  # the last dump with lost dumps before it
    late: int = -1  # the last dump whose step words reached the channel late
    flip: int = -1  # the last dump at which the decode read the other data polarity
    tagged: bool = False
    inverted: bool = False
    tag_dump: int = 0
    tag_ms: int = 0
    tags: int = 0  # how many times a tag came
    chain_end: int = -1  # the last dump of the last word of the chain of words
    stood: bool = False  # a pilot's sync has stood
    origin: int = 0
    polarity: int = 0
    syncs: int = 0  # how many times a sync was found


@dataclass(frozen=True)
class Sampled:
    """One slot at one strobe: the dump `n` whose period is under way, the code phase
    into it in units of `code_units`, the accumulated carrier phase in cycles and the
    residual of its count of turns."""

    n: int
    code: int
    adr: float
    residual: float = 0.0


class SlotRules:
    """The marks of one slot's results and decode steps, kept as the dumps of the last
    events, and the state before each of the last `HISTORY` results."""

    def __init__(self, signal: str, prn: int):
        self.signal, self.prn = signal, prn
        self.pilot = SIGNALS[signal].pilot
        self.now = SlotState(-1, -1, 0.0, 0.0)  # what the next result will find
        self.last = -1  # the dump of the last result
        self.history: deque[SlotState] = deque(maxlen=HISTORY)
        self.held: deque[int] = deque()  # the held dumps of the last FADE_SPAN_DUMPS
        self.sums = 0  # coherent sums since the sync
        self.synced = False
        # the dump whose result ended the track; of a loop that ended without a dump of
        # its own, its last one, which is -1 where it had none
        self.ended: int | None = None

    def dump(self, r: StepResult, nav: NavStep | None = None) -> None:
        """Take the result of a dump and, of an L1 slot, the decode's step at it. A loop
        that ends on lost dumps or on a sum past the limit gives its end under the number
        of its last dump: the track ends at that dump and nothing else of the result is
        taken."""
        n = r.epoch - 1
        if self.ended is not None:
            return
        if r.ended and n == self.last:
            self.ended = n
            return
        if n < 0:
            return
        if n <= self.last:
            raise ValueError(f"the result of dump {n} after that of dump {self.last}")
        s, self.last = self.now, n
        self.history.append(_with(s, n=n, first=n - r.gap, doppler=r.doppler, cn0=r.cn0))
        new = {}
        if r.events & EV_WINDOW:
            new["lock"] = bool(r.lock_valid and r.phase_lock >= PLI_LOCKED)
            if not new["lock"]:
                new["window"] = n
        if r.events & EV_GAP:
            new["gap"] = n
        if r.events & EV_LATE:
            new["late"] = n
        if self.pilot:
            new.update(self._pilot(r, n))
        else:
            if r.fading:
                self.held.append(n)
            while self.held and self.held[0] <= n - FADE_SPAN_DUMPS:
                self.held.popleft()
            if r.fading and len(self.held) >= FADE_DUMPS:
                new["fade"] = n
            if nav is not None:
                if nav.inverted != s.inverted:
                    new["flip"] = n
                new.update(tagged=nav.tagged, inverted=nav.inverted)
                new.update(tag_dump=nav.tag_dump, tag_ms=nav.tag_ms, chain_end=nav.chain_end)
                if nav.events & NAV_EV_TAG:
                    new["tags"] = s.tags + 1
        if new:
            self.now = _with(s, **new)
        if r.ended:
            self.ended = n

    def _pilot(self, r: StepResult, n: int) -> dict:
        new = {}
        if r.events & EV_SYNC:
            self.synced, self.sums = True, 0
            new.update(origin=r.sync_origin, polarity=r.sync_polarity, syncs=self.now.syncs + 1)
            new["stood"] = False
        elif self.synced and r.events & EV_SUM:
            self.sums += 1
            if r.events & EV_COAST:
                new["coast"] = n
            elif r.phase_valid and abs(r.phase_error) >= NEAR_WRAP:
                new["wrap"] = n
            if self.sums == SYNC_STANDS:
                new["stood"] = True
        if r.events & EV_SYNC_DROPPED:
            self.synced = False
            new["stood"] = False
        return new

    def state(self, n: int) -> SlotState:
        """The state an epoch in the period of dump `n` is formed from. KeyError when it
        is no longer kept; ValueError when the dump's result has not come."""
        if n > self.last:
            raise ValueError(f"{self.signal} PRN {self.prn}: dump {n} has not been served")
        for s in self.history:
            if s.first <= n <= s.n:
                return s
        raise KeyError(n)


def _with(s: SlotState, **changes) -> SlotState:
    return SlotState(**{**s.__dict__, **changes})


# Epochs


@dataclass(frozen=True)
class Cell:
    """One slot's observation at an epoch. `phase` is None when none is given; `causes`
    are the CAUSE_ bits behind the lost-lock bit of `lli`; `lost` says that the dump
    under way was lost and the next result's Doppler and C/N0 were taken."""

    system: str
    prn: int
    signal: str
    pseudorange: float
    phase: float | None
    doppler: float
    cn0: float
    lli: int
    causes: int
    lost: bool


@dataclass(frozen=True)
class EpochRecord:
    """The observations of one epoch: the latch set's sequence and sample count, both
    extended, receiver time in ms of the week, the week when known, and the cells in the
    order of system, PRN and signal, two that share all three in the order of their
    slots."""

    seq: int
    sample: int
    ms: int
    week: int | None
    cells: tuple[Cell, ...]


class _Slot:
    """A slot's rules, and what its time and its last phase rest on."""

    def __init__(self, signal: str, prn: int, partner: int | None):
        self.signal, self.prn, self.partner = signal, prn, partner
        self.rules = SlotRules(signal, prn)
        self.units = code_units(signal)
        self.spec = SIGNALS[signal]
        self.prev: int | None = None  # the dump of the last phase given
        self.tags = 0  # the count of tags at that phase
        self.syncs = 0  # the count of syncs at that phase
        self.turns = False  # the count of turns was not believed since
        self.named = False  # the clock or the slot's time was named again since
        self.refused: int | None = None  # the count of tags when the slot was outvoted
        self.time0: int | None = None  # a pilot's time: ms of the week at its dump 0
        self.time_syncs = 0  # the count of syncs that time was named under
        self.was_named = False  # the pilot has had a time


class Receiver:
    """The clock and the observations of a set of slots.

    `slots` gives each slot's signal and PRN, `partners` the L1 slot of each GPS L5 slot
    that has one. `interval_ms` is the epoch grid. Without a `store` no epoch has a week.
    """

    def __init__(
        self,
        fs_num: int,
        fs_den: int,
        interval_ms: int,
        slots: dict[int, tuple[str, int]],
        partners: dict[int, int],
        store: Store | None = None,
    ):
        if fs_num <= 0 or fs_den <= 0:
            raise ValueError(f"a sample rate of {fs_num} / {fs_den} Hz is none")
        if interval_ms <= 0 or WEEK_MS % interval_ms:
            raise ValueError(f"an epoch interval of {interval_ms} ms does not divide a week")
        self.fs = (fs_num, fs_den)
        self.interval = interval_ms
        self.store = store
        self.slots: dict[int, _Slot] = {}
        self.clock: Clock | None = None
        self.clock_slot: int | None = None  # the slot whose transmit time set the clock
        self.clock_sure = False  # a majority set the clock or has been compared with it
        self.seq, self.samples = Extender(32), Extender(48)
        self.last: tuple[int, int] | None = None  # the last set's sequence and sample count
        self.skipped = 0  # sequence numbers between two sets taken, for which none was
        self.pending: list[tuple[int, int]] = []
        for slot in partners:
            if slot not in slots:
                raise ValueError(f"slot {slot} has a partner and no signal")
        for slot in sorted(slots, key=lambda s: slots[s][0] != "L1CA"):  # L1 slots first
            self.slot(slot, *slots[slot], partners.get(slot))

    def slot(self, slot: int, signal: str, prn: int, partner: int | None = None) -> None:
        """Start a slot."""
        if slot in self.slots:
            raise ValueError(f"slot {slot} started twice")
        if signal not in SYSTEMS:
            raise ValueError(f"no rule gives a slot of {signal} its observations")
        if not 0 <= prn <= 255:
            raise ValueError(f"slot {slot}: a record holds no PRN {prn}")
        if partner is not None:
            if SIGNALS[signal].time_source != "l1":
                raise ValueError(f"slot {slot}: a {signal} slot takes no time from another")
            other = self.slots.get(partner)
            if other is None or other.signal != "L1CA":
                raise ValueError(f"slot {slot}: its partner {partner} is no L1 C/A slot")
            if other.prn != prn:
                raise ValueError(f"slot {slot}: its partner {partner} tracks another satellite")
        self.slots[slot] = _Slot(signal, prn, partner)

    def dump(self, slot: int, r: StepResult, nav: NavStep | None = None) -> None:
        """Take a slot's result of a dump and, of an L1 slot, the decode's step at it."""
        rules = self.slots[slot].rules
        going = rules.ended is None
        rules.dump(r, nav)
        if going and rules.ended is not None:
            self.pending.append((EVT_TRACK_END, slot))

    def strobe(
        self, seq: int, sample: int, sampled: dict[int, Sampled], late: bool = False
    ) -> tuple[EpochRecord | None, list[tuple[int, int]]]:
        """Take a latch set: its sequence and sample count as the core counts them, and
        every slot it holds. Returns the epoch, or None where there is none (before the
        clock, off the grid, a set out of order or too late, no slot with an observation),
        and the events since the last set as (EVT_ code, slot or -1). `late` says that a
        slot's count of turns no longer reaches back to the set. ValueError, with nothing
        changed, for a set in order that names a slot not started, a code phase of a
        period or more, or a slot whose dump's result has not come: such a set can be
        given again after the result."""
        seq, sample = self.seq.at(seq), self.samples.at(sample)
        if self.last is None or (seq > self.last[0] and sample > self.last[1]):
            for slot, sm in sampled.items():
                if slot not in self.slots:
                    raise ValueError(f"slot {slot} is not started")
                if not 0 <= sm.code < self.slots[slot].units:
                    raise ValueError(f"slot {slot}: a code phase of {sm.code} units")
                rules = self.slots[slot].rules
                if sm.n > rules.last and not (rules.ended is not None and sm.n > rules.ended):
                    rules.state(sm.n)  # raises
        events, self.pending = self.pending, []
        seq, sample = self.seq.take(seq), self.samples.take(sample)
        for slot, sm in sampled.items():  # the count has moved on, whatever becomes of the set
            if slot in self.slots and abs(sm.residual) > TURN_LIMIT:
                self.slots[slot].turns = True
        if self.last is not None:
            if seq <= self.last[0] or sample <= self.last[1]:
                return None, [*events, (EVT_SEQ_REPEAT, -1)]
            if seq > self.last[0] + 1:
                self.skipped += seq - self.last[0] - 1
                events.append((EVT_SET_SKIPPED, -1))
        self.last = (seq, sample)
        if late:
            return None, [*events, (EVT_SET_LATE, -1)]
        states: dict[int, SlotState] = {}
        for slot, sm in sampled.items():
            rules = self.slots[slot].rules
            if rules.ended is not None and sm.n > rules.ended:
                continue  # the slot's observations ended with its loop
            try:
                states[slot] = rules.state(sm.n)
            except KeyError:
                return None, [*events, (EVT_SET_LATE, -1)]
        kept, latest, majority = self._agreeing(states, sampled, events)
        if kept:
            self._set_clock(kept[latest], sampled[latest].code, latest, sample, majority, events)
        if self.clock is None:
            return None, events
        rx_ms, part = self.clock.at(sample)
        self._name_pilots(states, sampled, kept, rx_ms, part)
        if part or rx_ms % self.interval:
            return None, events
        week, others = self._week(rx_ms)
        cells = []
        for slot, s in sorted(states.items()):
            x = self.slots[slot]
            if x.signal == "L1CA":
                if slot not in kept or others is None or ("G", x.prn) in others:
                    continue
                tx_ms = kept[slot]
            elif x.time0 is None or not s.stood:
                continue
            else:
                tx_ms = (x.time0 + sampled[slot].n) % WEEK_MS
            cells.append(self._cell(x, s, sampled[slot], rx_ms, part, tx_ms))
        if not cells:
            return None, events
        cells.sort(key=lambda c: (c.system, c.prn, c.signal))
        return EpochRecord(seq, sample, rx_ms % WEEK_MS, week, tuple(cells)), events

    def _agreeing(self, states, sampled, events) -> tuple[dict[int, int], int | None, bool]:
        """The agreement of the L1 slots with a tag on the time. Returns, for the slots
        whose times stand, the whole milliseconds of the week at which each one's period
        under way was sent, the slot whose time is the latest, and whether enough
        slots were compared for a majority."""
        named = {}
        for slot, s in states.items():
            x = self.slots[slot]
            if x.signal != "L1CA" or not s.tagged:
                continue
            if x.refused is not None:
                if s.tags <= x.refused:
                    continue
                x.refused = None  # the frame rule has tagged it again
            named[slot] = (s.tag_ms + sampled[slot].n - s.tag_dump) % WEEK_MS
        if not named:
            return {}, None, False
        order = sorted(named)
        # Each slot's time in ms after the one that follows the widest gap between the
        # times around the week, whichever week each is counted in: times that agree
        # are then never on both sides of the place where the count starts over.
        gaps = [
            min(
                (
                    (named[slot] - named[other]) % WEEK_MS
                    for other in order
                    if named[other] != named[slot]
                ),
                default=WEEK_MS,
            )
            for slot in order
        ]
        first = order[gaps.index(max(gaps))]
        whole = [(named[slot] - named[first]) % WEEK_MS for slot in order]
        times = [w + sampled[slot].code / U_L1 for w, slot in zip(whole, order, strict=True)]
        keep = agreement(times, AGREE_MS)
        if keep is None:
            return {}, None, False
        if len(order) >= AGREE_MIN:  # a majority: a slot outside it loses its tag
            for slot, stands in zip(order, keep, strict=True):
                if not stands:
                    self.slots[slot].refused = states[slot].tags
                    events.append((EVT_TAG_DROPPED, slot))
                    for pilot in self.slots.values():
                        if pilot.partner == slot:
                            pilot.time0 = None
        kept = {slot: named[slot] for slot, stands in zip(order, keep, strict=True) if stands}
        if not kept:
            return {}, None, False
        at = {slot: (w, sampled[slot].code) for w, slot in zip(whole, order, strict=True)}
        return kept, max(kept, key=at.get), len(order) >= AGREE_MIN

    def _set_clock(
        self, tx_ms: int, code: int, slot: int, sample: int, majority: bool, events
    ) -> None:
        """Set the clock, at the first strobe with a time that stands, to the latest
        transmit time and the nominal travel time, rounded to the millisecond; and anew
        when the slot it was set from has been outvoted, or when a clock set without a
        majority is further than times that agree from what the first majority would
        set."""
        again = self.clock is not None
        ms = tx_ms + TRAVEL_MS + (1 if 2 * code >= U_L1 else 0)
        if again and self.slots[self.clock_slot].refused is None:
            if self.clock_sure or not majority:
                return
            self.clock_sure = True
            apart = (self.clock.at(sample)[0] - ms) % WEEK_MS
            if min(apart, WEEK_MS - apart) <= AGREE_MS:
                return
        self.clock, self.clock_slot, self.clock_sure = Clock(ms, sample, *self.fs), slot, majority
        events.append((EVT_CLOCK_RESET if again else EVT_CLOCK_SET, -1))
        if again:  # every time that rested on the old clock is named again
            for x in self.slots.values():
                x.named = True
                if x.signal != "L1CA":
                    x.time0 = None

    def _name_pilots(self, states, sampled, kept, rx_ms: int, part: int) -> None:
        """Give the pilots their times: a GPS L5 pilot from its L1 slot's code phase at
        the same strobe, checked at every later one at which its L1 slot's time stands;
        a Galileo E5a pilot from its secondary code and the clock, once a sync."""
        for slot, s in states.items():
            x, sm = self.slots[slot], sampled[slot]
            if x.signal == "L1CA" or not s.stood:
                continue
            time0 = None
            if x.spec.time_source == "l1":
                if x.partner not in kept:
                    continue
                # the L1 slot's code phase in the pilot's units, less the pilot's own: a
                # whole number of the pilot's periods
                numer = sampled[x.partner].code * (x.units // U_L1) - sm.code
                periods = (2 * numer + x.units) // (2 * x.units)
                if abs(numer - periods * x.units) <= GRID_NS * x.units // 1_000_000:
                    time0 = (kept[x.partner] + periods - sm.n) % WEEK_MS
                if x.time0 is not None and time0 != x.time0:
                    x.time0 = None  # contradicted: no observation at this strobe
                    continue
            else:
                if x.time0 is not None:
                    if s.syncs == x.time_syncs:
                        continue
                    x.time0 = None  # a new sync: the time is named from its origin
                # the period under way began on a millisecond that is `sm.n - s.origin`
                # past a multiple of the secondary code's length: the latest such one
                # that leaves a travel time of E5A_WINDOW_MS[0] or more
                span = E5A_WINDOW_MS[1] - E5A_WINDOW_MS[0]
                before = 1 if part * x.units < sm.code * self.clock.p else 0
                latest = rx_ms - E5A_WINDOW_MS[0] - before
                time0 = (latest - (latest - (sm.n - s.origin)) % span - sm.n) % WEEK_MS
                x.time_syncs = s.syncs
            if time0 is not None and x.time0 is None:
                x.time0 = time0
                x.named = x.named or x.was_named
                x.was_named = True

    def _week(self, rx_ms: int) -> tuple[int | None, set | None]:
        """(The week of the receiver time, the satellites that name another); the second
        is None when the satellites name weeks without a majority for one."""
        if self.store is None:
            return None, set()
        tow = (rx_ms % WEEK_MS) / 1000
        weeks = self.store.weeks(tow)
        if not weeks:
            return None, set()
        week = self.store.week(tow)
        if week is None:
            return None, None
        return week, {key for key, named in weeks.items() if named != week}

    def _cell(self, x: _Slot, s: SlotState, sm: Sampled, rx_ms: int, part: int, tx_ms: int):
        """A slot's observation, and the note of its phase for the next one's causes."""
        travel = (rx_ms - tx_ms + WEEK_MS // 2) % WEEK_MS - WEEK_MS // 2
        rho = pseudorange(travel, part, self.clock.p, sm.code, x.units)
        pilot = x.rules.pilot
        # an L1 phase has its half cycle from the data: after an event that can turn the
        # loop by one, none is given until a word has ended after it that the chain of
        # words from a subframe's first word took in
        event = max(s.window, s.fade)
        settled = pilot or event < 0 or s.chain_end > event
        phase, causes, lli = None, 0, 0
        if s.lock and settled:
            half = s.polarity < 0 if pilot else s.inverted
            phase = -(sm.adr + (0.5 if half else 0.0)) + x.spec.phase_align
            if x.prev is None:
                causes = CAUSE_FIRST
            else:
                for cause, last in (
                    (CAUSE_WINDOW, s.window),
                    (CAUSE_FADE, s.fade),
                    (CAUSE_WRAP, s.wrap),
                    (CAUSE_GAP, s.gap),
                    (CAUSE_LATE, s.late),
                    (CAUSE_POLARITY, s.flip),
                ):
                    if last >= x.prev:
                        causes |= cause
                if s.coast >= 0 and s.coast + COAST_RETURN >= x.prev:
                    causes |= CAUSE_COAST
                if x.turns:
                    causes |= CAUSE_TURNS
                if x.named or s.tags != x.tags or s.syncs != x.syncs:
                    causes |= CAUSE_NAMED
            if sm.n <= START_DUMPS:
                causes |= CAUSE_START
            x.prev, x.tags, x.syncs = sm.n, s.tags, s.syncs
            x.turns = x.named = False
            lli = LLI_SLIP if causes else 0
        elif not settled:
            lli = LLI_HALF_CYCLE
        return Cell(
            SYSTEMS[x.signal],
            x.prn,
            x.signal,
            rho,
            phase,
            s.doppler,
            s.cn0,
            lli,
            causes,
            sm.n != s.n,
        )
