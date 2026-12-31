"""A running receiver's rules in the core, built for the host, against the model.

The navigation data decode, the data set store, the observations, the fix and the log are
the model's (`fpgamodel.nav`, `fpgamodel.store`, `fpgamodel.obs`, `fpgamodel.fix`,
`fpgamodel.obslog`) in C. The
model's own cases on prompts, blocks, results and skies made by hand run here once more
with the core beside the model: every dump, block, set, epoch and question goes to both,
each answer of the core's must be the model's in every field, a double by its bits, and
the case's own assertions are then made of what the core gave. The reference tracks' prompts likewise, as integers. Two
builds are held to it, as the loops' are: the one that does not optimize and the one with
-O2; a third, built under the sanitizers, runs this file once more (`test_sanitized.py`).

The sessions of record are the whole of it: each one's streams and latch sets go through
the loops, the decode, the store, the observations, the fix and the log in C, and the
bytes that come out are the session's log of record.
"""

import ctypes
import functools
import itertools
import os
import zlib
from collections import Counter
from ctypes import byref, c_double, c_int32, c_uint32
from dataclasses import replace
from fractions import Fraction
from math import inf, nan, nextafter, pi
from pathlib import Path
from types import SimpleNamespace

import baseline
import handmade
import numpy as np
import pytest
import record_sessions
import test_fix
import test_nav
import test_obs_latch
import test_obs_rules
import test_store
from conftest import capture_file, needs_record, skip_or_fail
from pyrx import lnav
from pyrx.gpstime import WEEK_S
from pyrx.signalspec import SIGNALS

import corelib
import obslib
from fpgamodel import fix, nav, obslog, session, store, stream
from fpgamodel import obs as rules
from fpgamodel.channel import Measurement, nco_step
from fpgamodel.loop import (
    ENDED_GAP,
    ENDED_SUM,
    EV_COAST,
    EV_GAP,
    EV_SUM,
    GAP_LIMIT,
    SUM_LIMIT,
    PilotTracker,
    Tracker,
)
from fpgamodel.nav import (
    NAV_EV_BLOCK,
    NAV_EV_PHASE,
    NAV_EV_RESTART,
    NAV_EV_TAG,
    NAV_EV_TAG_DROPPED,
)
from fpgamodel.store import EVT_DATA_SET, DataSet

# the sanitizers' run names its own build by its path
BUILDS = (
    (Path(os.environ["OBS_LIB"]),) if os.environ.get("OBS_LIB") else ("libcore.so", "libcore_o2.so")
)
# and takes two of the sessions of record
SESSIONS = ("parked-1s", "drive-100ms") if os.environ.get("OBS_LIB") else record_sessions.OF_RECORD
NAV_BYTES = 8200  # sizeof(struct nav)
STORE_BYTES = 20808  # sizeof(struct eph_store)
RX_BYTES = 93064  # sizeof(struct obs_rx) with its 32 slots
RULES, LATCHES = 90, 17  # the model's cases on the observations and on the latches
FIX_BYTES = 4896  # sizeof(struct fix_state) with its 32 satellites
FIXES = 41  # the model's cases on the fix that need no recording
FROZEN = "loops/frozen"
PLAIN = ("events", "phase", "tagged", "inverted", "tag_dump", "tag_ms", "chain_end")
BLOCK = ("prn", "first_dump", "sf_id", "tow_count", "d29", "d30")
_libraries: dict[str | Path, obslib.Obs] = {}


def same_step(got: nav.NavStep, want: nav.NavStep) -> bool:
    """Whether two steps are one in every field, a block's bits among them."""
    if any(getattr(got, name) != getattr(want, name) for name in PLAIN):
        return False
    if got.block is None or want.block is None:
        return got.block is None and want.block is None
    if any(getattr(got.block, name) != getattr(want.block, name) for name in BLOCK):
        return False
    return np.array_equal(got.block.bits, want.block.bits)


def same_sets(got: dict, want: dict) -> bool:
    return got.keys() == want.keys() and all(
        obslib.bits_of(got[key].eph) == obslib.bits_of(want[key].eph)
        and (got[key].tow1, got[key].week) == (want[key].tow1, want[key].week)
        for key in want
    )


class Decoder:
    """The model's decoder and the core's, fed together: each step of the core's is the
    model's, and is the one the caller gets. What a case reads of a decoder's state is the
    model's."""

    obs: obslib.Obs
    taken = 0  # the dumps every pair has taken

    def __init__(self, prn: int):
        self.model, self.core = nav.Decoder(prn), obslib.Nav(self.obs, prn)

    def dump(self, n: int, prompt_i: int) -> nav.NavStep:
        want = self.model.dump(n, prompt_i)
        got = self.core.dump(n, prompt_i)
        assert same_step(got, want), (n, got, want)
        Decoder.taken += 1
        return got

    def __getattr__(self, name):
        return getattr(self.model, name)


class Store:
    """The model's store and the core's, given the same blocks and sets and asked the same
    questions: each answer of the core's is the model's, and is the one the caller gets."""

    obs: obslib.Obs
    compared = 0  # the times every pair's sets were compared

    def __init__(self):
        self.model, self.core = store.Store(), obslib.Store(self.obs)

    def _same(self) -> None:
        assert same_sets(self.core.current, self.model.current)
        assert self.core.weeks(0.0) == self.model.weeks(0.0)
        Store.compared += 1

    def block(self, b: nav.Block) -> int:
        want, got = self.model.block(b), self.core.block(b)
        assert got == want
        self._same()
        return got

    def load(self, ds: DataSet) -> None:
        self.model.load(ds)
        self.core.load(ds)
        self._same()

    def usable(self, system: str, prn: int, week: int, tow: float):
        want, got = (s.usable(system, prn, week, tow) for s in (self.model, self.core))
        assert (got is None) == (want is None), (got, want)
        assert got is None or obslib.bits_of(got) == obslib.bits_of(want)
        return got

    def weeks(self, tow: float) -> dict:
        want, got = self.model.weeks(tow), self.core.weeks(tow)
        assert got == want
        return got

    def week(self, tow: float) -> int | None:
        want, got = self.model.week(tow), self.core.week(tow)
        assert got == want, (got, want)
        return got

    def iono(self):
        want, got = self.model.iono(), self.core.iono()
        assert (got is None) == (want is None)
        if got is not None:
            for a, b in zip((*got.alpha, *got.beta), (*want.alpha, *want.beta), strict=True):
                assert float(a).hex() == float(b).hex()
        return got

    @property
    def current(self) -> dict:
        self._same()
        return self.core.current


def same_epoch(got, want) -> bool:
    """Whether two epochs are one in every field, a double by its value and its zero's
    sign (`float.hex`: one not-a-number is like another)."""
    if got is None or want is None:
        return got is None and want is None
    if (got.seq, got.sample, got.ms, got.week) != (want.seq, want.sample, want.ms, want.week):
        return False
    if len(got.cells) != len(want.cells):
        return False
    for a, b in zip(got.cells, want.cells, strict=True):
        if (a.system, a.prn, a.signal, a.lli, a.causes, a.lost) != (
            b.system, b.prn, b.signal, b.lli, b.causes, b.lost,
        ):  # fmt: skip
            return False
        if (a.phase is None) != (b.phase is None):
            return False
        doubles = [(a.pseudorange, b.pseudorange), (a.doppler, b.doppler), (a.cn0, b.cn0)]
        doubles += [] if a.phase is None else [(a.phase, b.phase)]
        if any(float(x).hex() != float(y).hex() for x, y in doubles):
            return False
    return True


def both(model_call, core_call, *refusals):
    """What the model gives and what the core gives of the same call. Where the model
    raises one of `refusals`, the core must refuse as well, and the model's exception is
    the caller's."""
    try:
        want = model_call()
    except refusals as refused:
        with pytest.raises(type(refused)):
            core_call()
        raise
    return core_call(), want


class Receiver:
    """The model's receiver and the core's, given the same results and the same sets: each
    epoch and each event of the core's is the model's, and is the one the caller gets."""

    obs: obslib.Obs
    strobes = 0  # the sets every pair has taken

    def __init__(self, fs_num, fs_den, interval_ms, slots, partners, store=None):
        args = (fs_num, fs_den, interval_ms, slots, partners)
        of_model, of_core = (None, None) if store is None else (store.model, store.core)
        self.core, self.model = both(
            lambda: rules.Receiver(*args, of_model),
            lambda: obslib.Receiver(self.obs, *args, of_core),
            ValueError,
        )

    def slot(self, slot, signal, prn, partner=None):
        both(
            lambda: self.model.slot(slot, signal, prn, partner),
            lambda: self.core.slot(slot, signal, prn, partner),
            ValueError,
        )

    def dump(self, slot, r, step=None):
        self.model.dump(slot, r, step)
        self.core.dump(slot, r, step)

    def strobe(self, seq, sample, sampled):
        got, want = both(
            lambda: self.model.strobe(seq, sample, sampled),
            lambda: self.core.strobe(seq, sample, sampled),
            ValueError,
        )
        assert got[1] == want[1], (seq, got[1], want[1])
        assert same_epoch(got[0], want[0]), (seq, got[0], want[0])
        Receiver.strobes += 1
        return got

    def _same(self, name: str):
        got, want = getattr(self.core, name), getattr(self.model, name)
        assert got == want, (name, got, want)
        return got

    clock = property(lambda self: self._same("clock"))
    clock_slot = property(lambda self: self._same("clock_slot"))
    skipped = property(lambda self: self._same("skipped"))


class Extender:
    """The model's counter and the core's."""

    obs: obslib.Obs

    def __init__(self, bits: int):
        self.model, self.core = rules.Extender(bits), obslib.Counter(self.obs, bits)

    def take(self, word: int) -> int:
        got, want = self.core.take(word), self.model.take(word)
        assert got == want, (word, got, want)
        return got


class Clock:
    """The model's clock and the core's."""

    obs: obslib.Obs

    def __init__(self, ms: int, sample: int, fs_num: int, fs_den: int):
        self.model = rules.Clock(ms, sample, fs_num, fs_den)
        self.core = obslib.Clock(self.obs, ms, sample, fs_num, fs_den)

    @property
    def p(self) -> int:
        assert self.core.p == self.model.p
        return self.core.p

    def at(self, sample: int) -> tuple[int, int]:
        got, want = self.core.at(sample), self.model.at(sample)
        assert got == want, (sample, got, want)
        return got

    def ms_at(self, sample: int) -> Fraction:
        whole, part = self.at(sample)
        assert whole + Fraction(part, self.p) == self.model.ms_at(sample)
        return whole + Fraction(part, self.p)


class Turns:
    """The model's count of a carrier's turns and the core's."""

    obs: obslib.Obs
    counted = 0  # the strobes every pair has counted over

    def __init__(self, carr_step0: int, f_if_num: int, f_if_den: int):
        self.core, self.model = both(
            lambda: rules.Turns(carr_step0, f_if_num, f_if_den),
            lambda: obslib.Turns(self.obs, carr_step0, f_if_num, f_if_den),
            ValueError,
        )

    def word(self, n: int, carr_step: int) -> None:
        both(
            lambda: self.model.word(n, carr_step),
            lambda: self.core.word(n, carr_step),
            ValueError,
        )

    def at(self, n: int, f: float, carr_phase: int, sample: int) -> tuple[float, float]:
        got, want = both(
            lambda: self.model.at(n, f, carr_phase, sample),
            lambda: self.core.at(n, f, carr_phase, sample),
            ValueError,
            KeyError,
            ZeroDivisionError,
        )
        assert [x.hex() for x in got] == [x.hex() for x in want], (n, got, want)
        Turns.counted += 1
        return got


def pseudorange(w_ms: int, part: int, p: int, code: int, units: int) -> float:
    got = Receiver.obs.lib.obs_pseudorange(w_ms, part, p, code, units)
    assert got.hex() == rules.pseudorange(w_ms, part, p, code, units).hex()
    return got


def code_units(signal: str) -> int:
    got = Receiver.obs.lib.obs_code_units(corelib.SIGNALS[signal])
    assert got == rules.code_units(signal)
    return got


def same_fix(got: fix.Fix, want: fix.Fix) -> bool:
    plain = ("ms", "week", "status", "used")
    if any(getattr(got, name) != getattr(want, name) for name in plain):
        return False
    # a clock for each system used: the model lists them as the systems come in the
    # epoch, the core in the order of its record
    if {s: c.hex() for s, c in got.clock.items()} != {s: c.hex() for s, c in want.clock.items()}:
        return False
    rest = [[x.hex() for x in (*f.position, *f.velocity, f.drift)] for f in (got, want)]
    return rest[0] == rest[1]


class FixState:
    """The model's state of the fix and the core's: what each fix leaves the next is the
    same on both sides."""

    obs: obslib.Obs
    solved = 0  # the fixes compared

    def __init__(self):
        self.model, self.core = fix.FixState(), obslib.FixState(self.obs)

    @property
    def position(self):
        got, want = self.core.position, self.model.position
        assert (got is None) == (want is None)
        assert got is None or [x.hex() for x in got] == [x.hex() for x in want]
        return got

    @property
    def passes(self) -> int:
        assert self.core.passes == self.model.passes
        return self.core.passes


def solve(state: FixState, epoch, sets: Store) -> fix.Fix:
    """An epoch's fix by the model and by the core, from the same state with the same
    store: the core's fix is the model's in every field and bit, and is the one given."""
    want = fix.solve(state.model, epoch, sets.model)
    got = obslib.solve(state.core, epoch, sets.core)
    assert same_fix(got, want), (got, want)
    assert state.passes == state.model.passes
    assert state.position == state.core.position  # the property holds it to the model's
    FixState.solved += 1
    return got


PAIRS = (Decoder, Store, Receiver, Extender, Clock, Turns, FixState)


@pytest.fixture(autouse=True, params=BUILDS)
def obs(request, monkeypatch) -> obslib.Obs:
    """A build of the core, and the model's cases given the pairs above in place of the
    model's classes and functions."""
    if request.param not in _libraries:
        _libraries[request.param] = obslib.Obs(request.param)
    library = _libraries[request.param]
    for pair in PAIRS:
        monkeypatch.setattr(pair, "obs", library, raising=False)
    monkeypatch.setattr(test_nav, "Decoder", Decoder)
    monkeypatch.setattr(test_store, "Store", Store)
    monkeypatch.setattr(test_obs_rules, "Receiver", Receiver)
    monkeypatch.setattr(test_obs_rules, "Store", Store)
    for name, pair in (
        ("Extender", Extender),
        ("Clock", Clock),
        ("Turns", Turns),
        ("pseudorange", pseudorange),
        ("code_units", code_units),
    ):
        monkeypatch.setattr(test_obs_latch, name, pair)
    for name, pair in (("Store", Store), ("FixState", FixState), ("solve", solve)):
        monkeypatch.setattr(test_fix, name, pair)
    return library


def _by_hand(module, prefix: str) -> dict:
    """The cases of one of the model's test modules that need no recording, under names of
    this module."""
    return {
        f"test_{prefix}_{name[5:]}": case
        for name, case in vars(module).items()
        if name.startswith("test_")
        and not any(mark.name == "needs_captures" for mark in getattr(case, "pytestmark", ()))
    }


# pytest collects them here as this module's own
DECODE_CASES, STORE_CASES = _by_hand(test_nav, "the_decode"), _by_hand(test_store, "the_store")
RULES_CASES = _by_hand(test_obs_rules, "the_rules")
LATCH_CASES = _by_hand(test_obs_latch, "the_latches")
# one of the fix's cases puts a store of its own making in the model's place, which the
# core has no equal of: its two skies are run below
FIX_CASES = _by_hand(test_fix, "the_fix")
del FIX_CASES["test_the_fix_health_and_the_fit_interval_reach_the_fix_through_the_store"]
# cases on the model's own pieces and constants reach the core through none of the
# pairs: they are the model's alone
del RULES_CASES["test_the_rules_the_causes_and_the_events_by_number"]
del LATCH_CASES["test_the_latches_a_millisecond_of_light"]
for _name in (
    "test_the_fix_a_satellite_s_place_and_clock_are_pyrx_s",
    "test_the_fix_a_time_is_brought_within_half_a_week_of_the_reference_time",
    "test_the_fix_the_azimuth_runs_from_north_through_east",
    "test_the_fix_the_calls_the_fix_may_make",
    "test_the_fix_the_constants_are_pyrx_s",
    "test_the_fix_the_direction_and_the_delays_are_pyrx_s",
    "test_the_fix_the_height_is_that_of_the_eighth_round",
    "test_the_fix_the_limits_of_the_ionosphere_s_model",
    "test_the_fix_the_limits_of_the_standard_atmosphere",
    "test_the_fix_the_place_on_the_earth_is_pyrx_s",
    "test_the_fix_the_solver_of_the_normal_equations",
):
    del FIX_CASES[_name]
globals().update(DECODE_CASES | STORE_CASES | RULES_CASES | LATCH_CASES | FIX_CASES)


def test_the_model_s_cases_are_run():
    # by number, so that a case renamed or marked in the model's files is noticed here
    assert len(DECODE_CASES) == 43 and len(STORE_CASES) == 28
    assert not set(DECODE_CASES) & set(STORE_CASES)
    # and a case run from here goes through the core: its dumps and its blocks are counted
    dumps, sets = Decoder.taken, Store.compared
    DECODE_CASES["test_the_decode_a_block_is_what_pyrx_decodes"]()
    STORE_CASES["test_the_store_three_blocks_of_one_issue_make_a_set"]()
    assert Decoder.taken > dumps + 10_000 and Store.compared >= sets + 3
    assert len(RULES_CASES) == RULES and len(LATCH_CASES) == LATCHES
    strobes, counted = Receiver.strobes, Turns.counted
    RULES_CASES["test_the_rules_sets_out_of_order"]()
    LATCH_CASES["test_the_latches_two_strobes_in_one_period_and_many_periods_apart"]()
    assert Receiver.strobes == strobes + 7 and Turns.counted == counted + 3
    assert len(FIX_CASES) == FIXES
    solved = FixState.solved
    FIX_CASES["test_the_fix_a_fix_that_cannot_be_had"]()
    assert FixState.solved == solved + 7


# The structures


def test_the_sizes_of_the_structures(obs):
    sizes = obs.sizes()
    print(sizes)
    assert sizes["nav"] == NAV_BYTES and sizes["eph_store"] == STORE_BYTES
    assert sizes["obs_rx"] == RX_BYTES and obs.slots == 32
    assert sizes["fix_state"] == FIX_BYTES
    for name, mirror in obslib.MIRRORS.items():
        assert sizes[name] == ctypes.sizeof(mirror), name
    assert sizes["obs_epoch"] == ctypes.sizeof(obs.Epoch)
    assert sizes["obs_latch_set"] == ctypes.sizeof(obs.LatchSet)


# The decode


def test_a_dump_that_is_not_after_the_last_is_not_taken(obs):
    # a dump before the last one the model refuses; the core, which has no one to tell,
    # leaves its state as it is
    prompts = handmade.lnav_prompts(handmade.subframes(4801, 3), 7, 4007)
    dec = obslib.Nav(obs, 4)
    last = None
    for n, p in enumerate(prompts.tolist()):
        last = dec.step(n, p)
    assert last.tagged and last.chain_end > 0
    before = dec.state.raw
    for n in (len(prompts) - 1, 0, 4007):
        step = dec.step(n, -1000)
        assert dec.state.raw == before
        assert (step.events, step.has_block) == (0, 0)
        assert all(getattr(step, name) == getattr(last, name) for name in PLAIN[1:])
    # the last dump's number again, which a loop that has ended gives, is taken by neither:
    # both say what the decoder holds, and the next dump in order is taken alike
    model = nav.Decoder(4)
    for n, p in enumerate(prompts.tolist()):
        want = model.dump(n, p)
    again = model.dump(len(prompts) - 1, -1000)
    assert again == replace(want, events=0, block=None)
    assert same_step(dec.dump(len(prompts) - 1, -1000), again) and dec.state.raw == before
    assert same_step(dec.dump(len(prompts), 1000), model.dump(len(prompts), 1000))
    with pytest.raises(ValueError, match="in order"):
        model.dump(len(prompts) - 1, 1000)


def test_a_decoder_begun_again_begins_as_a_new_one(obs):
    # a structure that has decoded one channel is given to another: nothing of the first
    # is left in it, the last dump it took among it
    prompts = handmade.lnav_prompts(handmade.subframes(4801, 3), 7, 4007).tolist()
    dec = obslib.Nav(obs, 4)
    for n, p in enumerate(prompts):
        last = dec.step(n, -p)
    assert last.tagged and last.inverted
    obs.lib.nav_init(dec.state, 9)
    assert dec.state.raw == obslib.Nav(obs, 9).state.raw
    model = nav.Decoder(9)
    for n, p in enumerate(prompts):
        assert same_step(dec.dump(n, p), model.dump(n, p)), n
    assert model.tagged and not model.inverted


def test_the_core_s_step_without_a_phase_and_with_a_block(obs):
    # what the model has as None and as a block the core's step has as numbers: a phase of
    # -1 until one is committed, and has_block at 1 with a block and at 0 without
    prompts = handmade.lnav_prompts(handmade.subframes(4801, 3), 7, 4007).tolist()
    dec = obslib.Nav(obs, 4)
    steps = [dec.step(n, p) for n, p in enumerate(prompts)]
    assert {s.phase for s in steps[:3499]} == {-1} and {s.phase for s in steps[3499:]} == {7}
    blocks = [n for n, s in enumerate(steps) if s.events & NAV_EV_BLOCK]
    assert blocks == [4007 + 7200 - 1, 4007 + 12000 - 1, 4007 + 18000 - 1]
    assert [s.has_block for s in steps] == [int(n in blocks) for n in range(len(steps))]


def test_a_prompt_outside_32_bits_does_not_reach_the_core(obs):
    dec = obslib.Nav(obs, 4)
    for prompt in (2**31, -(2**31) - 1):
        with pytest.raises(OverflowError):
            dec.step(0, prompt)
    # the largest that do are summed without a wrap: twenty of them make a bit
    both = Decoder(4)
    for n in range(4000):
        both.dump(n, 2**31 - 1 if n // 20 % 2 else -(2**31))
    assert both.model.phase is not None and both.model.nbits > 20


@pytest.mark.parametrize(
    "seed, noise, wrong, framed, tagged",
    [(1, 0, 0.0, True, True), (2, 400, 0.002, True, True), (3, 600, 0.002, True, False),
     (4, 400, 0.01, True, False), (5, 700, 0.02, False, False)],
)  # fmt: skip
def test_the_decode_through_noise_lost_dumps_and_turns(seed, noise, wrong, framed, tagged):
    # what no case made by hand puts together: prompts of the wrong sign, bits that are
    # wrong and words that fail parity by them, dumps lost one at a time and in runs up to
    # and past the limit, the signs turned
    rng = np.random.default_rng(seed)
    start = 4000 + int(rng.integers(0, 20))
    frames = handmade.subframes(int(rng.integers(1, 100_000)), 14, int(rng.integers(1, 6)))
    prompts = handmade.lnav_prompts(frames, start % 20, start).astype(np.int64)
    for k in np.flatnonzero(rng.random((len(prompts) - start) // 20) < wrong).tolist():
        prompts[start + 20 * k : start + 20 * k + 20] *= -1
    prompts += np.rint(rng.normal(0, noise, len(prompts))).astype(np.int64)
    for at in rng.integers(start, len(prompts), 3):
        prompts[at:] *= -1
    taken = np.ones(len(prompts), dtype=bool)
    taken[rng.integers(0, len(prompts), 300)] = False
    for run in (GAP_LIMIT - 1, GAP_LIMIT, GAP_LIMIT + 1, 3 * GAP_LIMIT):
        at = int(rng.integers(start, len(prompts) - 400))
        taken[at : at + run] = False
    both, seen, chained = Decoder(int(rng.integers(1, 33))), 0, False
    for n in np.flatnonzero(taken).tolist():
        step = both.dump(n, int(prompts[n]))
        seen |= step.events
        chained = chained or step.chain_end >= 0
    assert seen & NAV_EV_PHASE and seen & NAV_EV_RESTART
    # the cases differ in how far a decoder gets: a tag, a frame whose blocks all fail, none
    assert chained == framed
    assert bool(seen & NAV_EV_TAG) == bool(seen & NAV_EV_BLOCK) == tagged


def test_a_tag_dropped_and_found_again():
    # a second stream that begins a subframe off the first's frame, as test_nav's case
    # makes it, run on with noise: the frame is dropped and named again
    first = handmade.lnav_prompts(handmade.subframes(4801, 4), 7, 4007)
    second = handmade.lnav_prompts(handmade.subframes(9000, 6), 7, 4007)[4007 + 200 :]
    both, seen = Decoder(9), 0
    for n, p in enumerate(np.concatenate([first, second]).tolist()):
        seen |= both.dump(n, p).events
    assert seen & NAV_EV_TAG_DROPPED and both.model.tagged


def edges(own: int, others: int, phase: int = 7) -> list[int]:
    """Prompts of the dumps 0 to 3,499 whose sign changes in the first window, which begins
    at dump 1,500, are `own` at the dumps that are `phase` past a multiple of 20 from
    there and `others` at each other one."""
    rng = np.random.default_rng(own * 100 + others)
    change = np.zeros(2000, dtype=bool)
    for k in range(20):
        at = np.arange(k, 2000, 20)
        at = at[at > 0]  # the window's first dump has no prompt before it to differ from
        change[rng.permutation(at)[: own if k == phase else others]] = True
    signs = np.where(np.cumsum(change) % 2, -1000, 1000)
    return [1000] * 1500 + signs.tolist()


@pytest.mark.parametrize(
    "own, others, clear",
    [(57, 19, True), (56, 19, False), (58, 19, True), (5, 0, True), (4, 0, False), (6, 2, True),
     (6, 3, False), (99, 33, True), (98, 33, False), (3, 1, False)],
)  # fmt: skip
def test_a_window_on_the_limit_of_standing_out(own, others, clear):
    # by integers: a phase stands out with five sign changes and three times the mean of
    # the other nineteen phases' counts, the limit included
    both = Decoder(4)
    steps = [both.dump(n, p) for n, p in enumerate(edges(own, others))]
    assert [n for n, s in enumerate(steps) if s.events & NAV_EV_PHASE] == ([3499] if clear else [])
    assert steps[-1].phase == ((1500 + 7) % 20 if clear else None)


@pytest.mark.parametrize("turned", [False, True], ids=["zeros", "ones"])
def test_a_block_of_all_zeros_or_all_ones_is_not_taken(turned):
    # a subframe 1 whose words 3 to 10 are all zeros passes parity as it stands, and
    # received with its signs turned it is all ones: an alarm of the signal, not data
    flat = {name: 0 for name in handmade.SF1}
    frames = handmade.subframes(4801, 7, 5, **flat)
    bits = handmade.lnav_bits(frames)
    assert not bits[300 + 60 : 600].any() and bits[600 + 60 : 900].any()
    prompts = handmade.lnav_prompts(frames, 7, 4007) * (-1 if turned else 1)
    both = Decoder(4)
    blocks = [s.block for s in (both.dump(n, p) for n, p in enumerate(prompts.tolist())) if s.block]
    # the two subframes 1 are missing; the frame, the tag and the chain go on through them
    assert [b.sf_id for b in blocks] == [5, 2, 3, 4, 5]
    assert both.model.tagged and both.model.inverted == turned
    assert both.model.chain_end == len(prompts) - 1


def page(sf_id: int, count: int, data_id: int) -> np.ndarray:
    """The bits of a subframe 4 or 5 as `pyrx.lnav.encode_subframe` makes one after a word
    that ends in zeros, with the data ID `data_id` in place of the only one defined."""
    d = np.zeros(300, dtype=np.uint8)
    d[:8] = lnav.PREAMBLE
    lnav._set(d, *lnav._TOW_COUNT, count)
    lnav._set(d, *lnav._SF_ID, sf_id)
    lnav._set(d, *lnav._DATA_ID, data_id)
    lnav._pack(d, [lnav._PAGE], handmade.PAGE)
    words, d29, d30 = [], 0, 0
    for w in range(10):
        data = d[30 * w : 30 * w + 24]
        for free in range(4) if w in (1, 9) else (0,):
            if w in (1, 9):  # the two bits that make the word end in zeros
                data[22], data[23] = free >> 1, free & 1
            word = lnav.encode_word(data, d29, d30)
            if not (word[28] or word[29]):
                break
        words.append(word)
        d29, d30 = int(word[28]), int(word[29])
    return np.concatenate(words)


@pytest.mark.parametrize("data_id", [0, 1, 2, 3])
@pytest.mark.parametrize("sf_id", [4, 5])
def test_a_page_with_another_data_id_is_not_taken(sf_id, data_id):
    assert np.array_equal(page(sf_id, 77, 1), lnav.encode_subframe(sf_id, 77, handmade.PAGE))
    frames = handmade.subframes(4801, 7, 3)  # subframes 3, 4, 5, 1, 2, 3, 4
    bits = handmade.lnav_bits(frames).reshape(7, 300)
    at = [f[0] for f in frames].index(sf_id)
    assert np.array_equal(bits[at], page(sf_id, frames[at][1], 1))
    bits[at] = page(sf_id, frames[at][1], data_id)
    both = Decoder(4)
    prompts = handmade.bit_prompts(bits.ravel(), 4007).tolist()
    blocks = [s.block for s in (both.dump(n, p) for n, p in enumerate(prompts)) if s.block]
    # every block but that one; the frame goes on through it on its TLM and HOW
    assert [b.sf_id for b in blocks] == [
        f[0] for i, f in enumerate(frames) if data_id == 1 or i != at
    ]


@pytest.mark.parametrize("at", [0, 2], ids=["first", "third"])
@pytest.mark.parametrize("sf_id", [0, 6, 7])
def test_a_block_whose_id_is_no_subframe_s_is_not_taken(sf_id, at):
    # a HOW can pass parity with an ID of 0, 6 or 7 and the count of its place, here with a
    # page's words behind it: that is no block and no header to name a frame by
    frames = handmade.subframes(4801, 7, 3)
    bits = handmade.lnav_bits(frames).reshape(7, 300)
    bits[at] = page(sf_id, frames[at][1], 1)
    both = Decoder(4)
    prompts = handmade.bit_prompts(bits.ravel(), 4007).tolist()
    steps = [both.dump(n, p) for n, p in enumerate(prompts)]
    assert [s.block.first_dump for s in steps if s.block] == [
        handmade.first_dump(4007, i) for i in range(7) if i != at
    ]
    # as the stream's first subframe it leaves the frame to the next pair of headers; in
    # a frame that stands it is dropped alone
    named = handmade.first_dump(4007, 1 if at == 0 else 0) + 7200 - 1
    assert steps[named - 1].chain_end == -1 and steps[named].chain_end == named
    assert [n for n, s in enumerate(steps) if s.events & NAV_EV_TAG] == [named]
    assert not any(s.events & NAV_EV_TAG_DROPPED for s in steps) and steps[-1].tagged


@pytest.mark.parametrize("turned", [False, True], ids=["zeros", "ones"])
@pytest.mark.parametrize("sf_id", [1, 2, 3])
def test_a_flat_block_in_a_frame_that_stands_is_not_taken(sf_id, turned):
    # the fourth subframe, a 1, a 2 or a 3, is sent with every field zero. With the signs
    # turned inside the third it is received as all ones against the polarity the frame
    # was named in, and is no more a block than as all zeros
    frames = handmade.subframes(4801, 7, (sf_id + 1) % 5 + 1)
    frames[3] = (sf_id, frames[3][1], {name: 0 for name in handmade.FIELDS[sf_id]})
    bits = handmade.lnav_bits(frames)
    assert frames[3][0] == sf_id and not bits[3 * 300 + 60 : 4 * 300].any()
    prompts = handmade.lnav_prompts(frames, 7, 4007)
    if turned:
        prompts[handmade.first_dump(4007, 2) + 2000 :] *= -1  # the third fails by it
    both = Decoder(4)
    blocks = [s.block for s in (both.dump(n, p) for n, p in enumerate(prompts.tolist())) if s.block]
    assert [b.first_dump for b in blocks] == [
        handmade.first_dump(4007, i) for i in (0, 1, 2, 4, 5, 6) if not (turned and i == 2)
    ]
    assert both.model.tagged and both.model.inverted == turned


def ending_in_zeros() -> np.ndarray:
    """A word that is not all zeros, follows a word that ends in two zeros and ends in two
    itself: it passes parity wherever a word of zeros does."""
    for value in range(1, 2**24):
        data = np.array([value >> (23 - i) & 1 for i in range(24)], dtype=np.uint8)
        word = lnav.encode_word(data, 0, 0)
        if not (word[28] or word[29]):
            return word
    raise AssertionError("no such word")


@pytest.mark.parametrize(
    "words, taken",
    [("00000000", False), ("W0000000", True), ("0W000000", True), ("0000000W", True),
     ("0WWWWWWW", True), ("WWWWWWWW", True)],
)  # fmt: skip
def test_a_block_is_flat_only_with_eight_words_of_zeros(words, taken):
    # words 3 to 10 of a subframe 1 as zeros and as one other word: with a word that is
    # not zeros anywhere among the eight, and with eight equal words that are not zeros,
    # the block is data
    word, zeros = ending_in_zeros(), np.zeros(30, dtype=np.uint8)
    frames = handmade.subframes(4801, 7, 5)
    bits = handmade.lnav_bits(frames).reshape(7, 300)
    bits[1, 60:] = np.concatenate([word if w == "W" else zeros for w in words])
    both = Decoder(4)
    prompts = handmade.bit_prompts(bits.ravel(), 4007).tolist()
    blocks = [s.block for s in (both.dump(n, p) for n, p in enumerate(prompts)) if s.block]
    assert [b.first_dump for b in blocks] == [
        handmade.first_dump(4007, i) for i in range(7) if taken or i != 1
    ]
    assert both.model.tagged and both.model.chain_end == len(prompts) - 1


@pytest.mark.parametrize("sign", [1, -1], ids=["as sent", "inverted"])
def test_a_tlm_that_fails_parity_is_no_header_whichever_of_its_bits_fail(sign):
    # the first two TLMs with some of their six parity bits turned, every choice of them
    # in turn (one of them is the word that would pass, received inverted, if the two bits
    # before it were not turned with it): neither is a header in either polarity, and the
    # frame is named by the third and the fourth
    frames = handmade.subframes(4801, 4)
    named = handmade.first_dump(4007, 2) + 7200 - 1
    for turned in range(1, 64):
        bits = handmade.lnav_bits(frames)
        for first in (0, 300):
            bits[first + 24 : first + 30] ^= np.array([turned >> k & 1 for k in range(6)], dtype=np.uint8)
        both = Decoder(4)
        prompts = (sign * handmade.bit_prompts(bits, 4007)).tolist()
        steps = [both.dump(n, p) for n, p in enumerate(prompts)]
        assert steps[named - 1].chain_end == -1 and steps[named].chain_end == named, turned
        assert [n for n, s in enumerate(steps) if s.events & NAV_EV_TAG] == [named], turned
        assert [s.block.first_dump for s in steps if s.block] == [
            handmade.first_dump(4007, i) for i in (2, 3)
        ], turned


def frozen(name: str):
    captures = os.environ.get("PYRX_CAPTURES")
    if not captures:
        skip_or_fail("PYRX_CAPTURES not set")
    capture_file(Path(captures), f"{FROZEN}/tracks/{name}.track")
    return baseline.to_track(baseline.read(baseline.frozen(captures, f"tracks/{name}.track")))


@pytest.mark.parametrize("name", test_nav.l1_tracks())
def test_the_reference_tracks_prompts(name):
    # pyrx's prompts are real numbers and the core's integers: both sides take them rounded
    track = frozen(name)
    both, sets, blocks, events = Decoder(track.prn), Store(), 0, 0
    for n, p in enumerate(np.rint(track.corr[:, 0].real).astype(np.int64).tolist()):
        step = both.dump(n, p)
        events |= step.events
        if step.block is not None:
            blocks += 1
            sets.block(step.block)
    assert events & NAV_EV_PHASE
    if name.startswith("parked"):
        # 30 s of a strong signal: a tag, at least three blocks, and for most a data set
        assert step.tagged and blocks >= 3 and step.chain_end > len(track.corr) - 700
        assert sets.week(float(step.tag_ms // 1000)) is not None


# The store


def drawn(rng, prn: int, count: int, usable: bool) -> list[nav.Block]:
    """Subframes 1 to 3 of one data set with every bit of every field drawn; `usable` makes
    it say healthy with an accuracy index the store uses."""
    sets = [
        lnav._unpack(rng.integers(0, 2, 300), spec) for spec in (lnav._SF1, lnav._SF2, lnav._SF3)
    ]
    sets[2]["iode"] = sets[1]["iode"]
    sets[0]["iodc"] = sets[0]["iodc"] & 0x300 | sets[1]["iode"]
    if usable:
        sets[0]["health"], sets[0]["ura"] = 0, sets[0]["ura"] % 10
    blocks = []
    for i, fields in enumerate(sets):
        bits = lnav.encode_subframe(i + 1, count + i, fields)
        assert lnav.decode_subframe(bits, 0, 0).fields == fields
        blocks.append(nav.Block(prn, 0, i + 1, count + i, 0, 0, bits))
    return blocks


def test_every_bit_of_every_field():
    rng = np.random.default_rng(18)
    st, served = Store(), 0
    for k in range(400):
        prn = int(rng.integers(1, 33))
        blocks = drawn(rng, prn, int(rng.integers(1, 100_790)), usable=k % 2 == 0)
        assert [st.block(b) for b in blocks][2] == EVT_DATA_SET
        ds = st.current["G", prn]
        for dt in (0.0, 7200.0, -7200.0, 7201.0, 46800.0, 46801.0, -WEEK_S / 2, WEEK_S / 2 - 1.0):
            tow = ds.eph.toe + dt
            week = (
                ds.week
                + int(ds.eph.toe - ds.tow1 < -WEEK_S / 2)
                - int(ds.eph.toe - ds.tow1 >= WEEK_S / 2)
            )
            served += st.usable("G", prn, week + int(tow // WEEK_S), tow % WEEK_S) is not None
        st.week(float(ds.tow1))
    assert served > 300  # the sets that may be used were, inside their fit intervals


def test_a_block_s_parity_bits_and_polarity_do_not_reach_the_fields():
    # the store takes a block's words as the decode hands them on, each with the last bit
    # of the word before it: a block that follows a word ending in ones is the same data
    rng = np.random.default_rng(3)
    st = Store()
    for prn, (d29, d30) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1)), 1):
        fields = [f for _, _, f in handmade.subframes(4801, 3)]
        for i, f in enumerate(fields):
            bits = lnav.encode_subframe(i + 1, 4801 + i, f, d29, d30)
            st.block(nav.Block(prn, int(rng.integers(0, 2**40)), i + 1, 4801 + i, d29, d30, bits))
    sets = st.current
    assert len(sets) == 4
    assert len({obslib.bits_of(replace(ds.eph, prn=0)) for ds in sets.values()}) == 1


FIELDS = (*obslib.DOUBLES, *obslib.INTS)


@pytest.mark.parametrize("field", FIELDS)
def test_a_loaded_set_that_differs_in_one_field_is_replaced_as_a_new_one(field):
    ds = test_store.loaded()
    value = getattr(ds.eph, field)
    other = replace(
        ds.eph, **{field: value + (1 if field in obslib.INTS else abs(value) * 2**-40 + 2**-60)}
    )
    st = Store()
    st.load(DataSet(other, ds.tow1, ds.week))
    assert [st.block(b) for b in test_store.issue(149, test_store.COUNT + 5)] == [
        0,
        0,
        EVT_DATA_SET,
    ]
    assert obslib.bits_of(st.current["G", 4].eph) == obslib.bits_of(ds.eph)


def test_a_zero_of_either_sign_is_one_value():
    # as the model's records compare: a set loaded with -0.0 is the set decoded with 0.0
    ds = test_store.loaded(crs=0.0, af2=0.0)
    st = Store()
    st.load(DataSet(replace(ds.eph, crs=-0.0, af2=-0.0), ds.tow1, ds.week))
    assert [st.block(b) for b in test_store.issue(149, crs=0.0, af2=0.0)] == [0, 0, 0]


@pytest.mark.parametrize(
    "changed",
    [{"sqrt_a": 0.0}, {"sqrt_a": -5153.0}, {"e": 1.0}, {"e": -1e-9}, {"e": -0.0}, {"health": 1},
     {"ura": 10}, {"ura": 9}, {"fit": 1}, {"toe": 600000.0}, {"toe": -3600.0}]
    + [{name: inf} for name in obslib.DOUBLES] + [{"af0": -inf}],
    ids=lambda changed: "-".join(f"{k}={v}" for k, v in changed.items()),
)  # fmt: skip
def test_a_loaded_set_is_used_as_the_model_uses_it(changed):
    ds = test_store.loaded()
    eph = replace(ds.eph, **changed)
    st = Store()
    st.load(DataSet(eph, ds.tow1, ds.week))
    used = [
        st.usable("G", 4, ds.week + dw, eph.toe % WEEK_S + dt) is not None
        for dw in (-1, 0, 1)
        for dt in (0.0, 7200.0, 7201.0, 14400.0, 14401.0)
    ]
    if (
        any(v in (inf, -inf) for v in changed.values())
        or "sqrt_a" in changed
        or "health" in changed
    ):
        assert not any(used)
    if changed in ({"e": -0.0}, {"ura": 9}, {"fit": 1}):
        assert any(used)


def test_sets_of_both_systems_are_kept_apart():
    ds = test_store.loaded()
    st = Store()
    for system, prn in (("G", 1), ("G", 32), ("E", 1), ("E", 32), ("E", 36)):
        st.load(DataSet(replace(ds.eph, system=system, prn=prn, iode=prn), ds.tow1, ds.week + prn))
    assert {key: s.eph.iode for key, s in st.current.items()} == {
        ("G", 1): 1, ("G", 32): 32, ("E", 1): 1, ("E", 32): 32, ("E", 36): 36,
    }  # fmt: skip
    assert st.usable("E", 36, ds.week + 36, 28800.0).system == "E"
    assert st.usable("G", 36, ds.week + 36, 28800.0) is None


def test_a_block_whose_subframe_number_is_none_is_passed_over(obs):
    # a block is a decoder's and is not checked again; one that names a subframe 0, 6 or
    # 7 all the same must not reach the places of the subframes 1 to 3
    st = obslib.Store(obs)
    one = test_store.issue(149)[0]
    assert tuple(one.bits[49:52]) == (0, 0, 1)
    fresh = st.state.raw
    for sf_id in (0, 6, 7):
        bits = one.bits.copy()
        bits[49:52] = [sf_id >> 2 & 1, sf_id >> 1 & 1, sf_id & 1]
        assert st.block(replace(one, sf_id=sf_id, bits=bits)) == 0
        assert st.state.raw == fresh, sf_id
    assert st.block(one) == 0 and st.state.raw != fresh and st.weeks(28800.0) == {("G", 4): test_store.WEEK}


def test_a_satellite_the_store_has_no_place_for(obs):
    # the core has a place for the PRNs of the two systems, and so has the model
    ds = test_store.loaded()
    st = obslib.Store(obs)
    for system, prn in (("G", 0), ("G", 33), ("E", 0), ("E", 37), ("R", 4), ("C", 1), ("G", 255)):
        with pytest.raises(ValueError, match="no place"):
            st.load(DataSet(replace(ds.eph, system=system, prn=prn), ds.tow1, ds.week))
        assert st.usable(system, prn, ds.week, 28800.0) is None
    assert st.current == {} and st.weeks(0.0) == {} and st.week(0.0) is None
    for prn in (0, 33, 255, 2**31):
        assert [st.block(b) for b in test_store.issue(149, prn=prn)] == [0, 0, 0]
    assert st.current == {} and st.weeks(0.0) == {}


def test_the_store_s_answers_are_the_header_s(obs):
    # the binding reads them as true or false: each is the number the header gives
    st, lib, week = obslib.Store(obs), obs.lib, c_int32(-7)
    ds = test_store.loaded()
    assert lib.eph_block(st.state, byref(obslib.Step())) == 0  # a step without a block
    for system, prn in (("G", 0), ("G", 33), ("E", 0), ("E", 37), ("R", 4)):
        outside = DataSet(replace(ds.eph, system=system, prn=prn), ds.tow1, ds.week)
        assert lib.eph_load(st.state, byref(obslib.set_c(outside))) == -1
        assert lib.eph_named(st.state, ord(system), prn, 0.0, byref(week)) == 0
    assert lib.eph_week(st.state, 0.0, byref(week)) == 0 and week.value == -7
    for count, prn in enumerate((4, 9, 16), 1):  # one satellite, then two and a majority
        named = DataSet(replace(ds.eph, prn=prn), ds.tow1, ds.week)
        assert lib.eph_load(st.state, byref(obslib.set_c(named))) == 0
        assert lib.eph_named(st.state, ord("G"), prn, float(ds.tow1), byref(week)) == 1
        assert lib.eph_week(st.state, float(ds.tow1), byref(week)) == 1, count
        assert week.value == ds.week


def test_a_set_the_structure_does_not_hold_is_refused_by_the_binding(obs):
    ds = test_store.loaded()
    st = obslib.Store(obs)
    for changed in ({"ttr": 28800.0}, {"iodc": 2**31}, {"wn": -(2**31) - 1}):
        with pytest.raises(ValueError, match="does not hold"):
            st.load(DataSet(replace(ds.eph, **changed), ds.tow1, ds.week))
    assert st.current == {}


def test_the_ionosphere_parameters_in_every_bit():
    rng = np.random.default_rng(4)
    st = Store()
    for count in range(20):
        fields = lnav._unpack(rng.integers(0, 2, 300), lnav._SF4_PAGE18) | {"page_sv_id": 56}
        st.block(nav.Block(7, 0, 4, count + 1, 0, 0, lnav.encode_subframe(4, count + 1, fields)))
        got = st.iono()
        assert got.alpha == tuple(fields[f"alpha{i}"] for i in range(4))
        assert got.beta == tuple(fields[f"beta{i}"] for i in range(4))
    # a page of another number, or of subframe 5, leaves them
    for sf_id, page in ((4, 55), (4, 57), (5, 56)):
        fields = lnav._unpack(rng.integers(0, 2, 300), lnav._SF4_PAGE18) | {"page_sv_id": page}
        bits = lnav.encode_subframe(sf_id, 30, fields if page == 56 else {"page_sv_id": page})
        st.block(nav.Block(7, 0, sf_id, 30, 0, 0, bits))
        assert st.iono() == got


def test_the_weeks_through_many_satellites():
    # a majority of three among up to 32 that name weeks, the era carried on from the last
    rng = np.random.default_rng(11)
    for _ in range(40):
        st = Store()
        for prn in rng.permutation(np.arange(1, 33))[: int(rng.integers(1, 12))].tolist():
            wn = int(rng.choice([142, 142, 142, 143, 586, 1023, 0]))
            count = int(rng.choice([4, 4801, 100_799]))
            st.block(test_store.sf1(prn, wn, count))
            for tow in (0.0, 18.0, 28800.0, WEEK_S - 1.0, WEEK_S / 2, WEEK_S / 2 - 6.0):
                st.week(tow)
                st.weeks(tow)


def test_half_a_week_on_by_integers():
    # a time half a week after a subframe 1 is in the week before the one a later time
    # would be in: the limit belongs to the far side, and half a week back does not
    st = Store()
    st.block(test_store.sf1(4, 142, 4))  # begins 18 s into week 142
    week = test_store.full_week(142)
    assert st.weeks(18.0 + WEEK_S / 2 - 1.0) == {("G", 4): week}
    assert st.weeks(18.0 + WEEK_S / 2) == {("G", 4): week - 1}
    assert st.week(18.0 + WEEK_S / 2) == week - 1
    st = Store()
    st.block(test_store.sf1(9, 142, 50_404))  # begins 18 s past the middle of the week
    assert st.weeks(18.0) == {("G", 9): week} and st.weeks(17.0) == {("G", 9): week + 1}
    assert st.week(18.0) == week and st.week(17.0) == week + 1
    # and a set whose reference time is half a week after it was sent
    st = Store()
    for b in test_store.issue(149, 9, toe=48 + WEEK_S // 2, toc=48 + WEEK_S // 2):
        st.block(b)
    ds = st.current["G", 4]
    assert (ds.tow1, ds.eph.toe - ds.tow1) == (48, WEEK_S / 2)
    assert st.usable("G", 4, week - 1, ds.eph.toe) is not None
    assert st.usable("G", 4, week, ds.eph.toe) is None


def test_a_scaled_angle_is_rounded_once():
    # semicircles times the scale, exact, then times pi: the one product that rounds
    ds = test_store.loaded()
    raw = round(test_store.SF2["m0"] / pi / 2**-31)
    assert ds.eph.m0.hex() == (raw * 2**-31 * pi).hex()
    st = Store()
    for b in test_store.issue(149):
        st.block(b)
    assert st.current["G", 4].eph.m0.hex() == ds.eph.m0.hex()


# The observations

P = 24_000  # samples a millisecond
UNITS = {name: rules.code_units(name) for name in corelib.SIGNALS}
R = test_obs_rules  # the model's cases' constants and their rig, which here drives a pair


def test_a_receiver_the_core_has_no_arithmetic_for(obs):
    # a millisecond's parts times the units of a code period must fit 63 bits, and a
    # millisecond must be a whole number of samples within 32,767 in lowest terms
    assert UNITS["L5"] * 52_480 < 2**63 <= UNITS["L5"] * 52_481
    for fs_num, fs_den, interval in (
        (24_000_000, 1, 0),
        (24_000_000, 1, 11),  # no grid at the week's end
        (24_000_000, 1, 604_800_001),
        (0, 1, 1000),
        (24_000_000, 0, 1000),
        (52_481_000, 1, 1000),
        (16_367_600, 1, 1000),  # 81,838 parts in a millisecond
        (1000, 32_768, 1000),
    ):
        with pytest.raises(ValueError):
            obslib.Receiver(obs, fs_num, fs_den, interval, {}, {})
    for fs_num, fs_den in ((52_480_000, 1), (38_400_000, 1), (16_368_000, 1), (1000, 32_767)):
        obslib.Receiver(obs, fs_num, fs_den, 100, {}, {})


def test_the_core_s_answers_are_the_header_s(obs):
    # the binding takes any answer but 0 as a refusal: each is the number the header gives
    lib, sizes = obs.lib, obs.sizes()
    for fs_num, fs_den in ((0, 1), (24_000_000, 0), (1000, 32_768)):
        assert lib.obs_clock_rate(byref(obslib.ClockC()), fs_num, fs_den) == -1
    turns = ctypes.create_string_buffer(sizes["obs_turns"])
    adr, residual = c_double(), c_double()
    assert lib.obs_turns_init(turns, 0, 1, 0) == -1
    assert lib.obs_turns_init(turns, 0, 1, 4) == 0
    assert (lib.obs_turns_word(turns, 5, 0), lib.obs_turns_word(turns, 4, 0)) == (0, -1)
    assert lib.obs_turns_at(turns, 8, 0.5, 0, 0, byref(adr), byref(residual)) == -1
    rx = ctypes.create_string_buffer(sizes["obs_rx"])
    for fs_num, interval in ((24_000_000, 0), (24_000_000, 11), (52_481_000, 1)):
        assert lib.obs_init(rx, byref(obslib.Config(fs_num, 1, interval, None))) == -1
    assert lib.obs_init(rx, byref(obslib.Config(24_000_000, 1, 604_800_000, None))) == 0
    assert lib.obs_init(rx, byref(obslib.Config(24_000_000, 1, 1, None))) == 0

    def slot(at, signal, prn, partner=-1, if_den=1):
        start = obslib.SlotConfig(corelib.SIGNALS.get(signal, 3), prn, partner, 0, 0, if_den, False)
        return lib.obs_slot(rx, at, byref(start))

    assert slot(0, "L1CA", 4) == 0
    refused = [
        slot(obs.slots, "L1CA", 5),
        slot(0, "L1CA", 5),
        slot(1, "E1", 5),
        slot(1, "L1CA", 256),
        slot(1, "E5A", 4, 0),
        slot(1, "L5", 4, 2),
        slot(1, "L5", 9, 0),
        slot(1, "L1CA", 5, if_den=0),
    ]
    assert refused == [-1] * 8
    entries, out, word = (obslib.SampledC * obs.slots)(), obs.Epoch(), c_uint32()
    assert lib.obs_strobe(rx, 1, 0, 1 << 3, entries, byref(out)) == -1  # a slot not started
    assert lib.obs_strobe(rx, 1, 0, 1, entries, byref(out)) == -1  # dump 0 has not come
    entries[0] = obslib.SampledC(-1, UNITS["L1CA"], 0.0, 0.0)
    assert lib.obs_strobe(rx, 1, 0, 1, entries, byref(out)) == -1  # a code phase of a period
    entries[0] = obslib.SampledC(-1, 0, 0.0, 0.0)
    assert lib.obs_strobe(rx, 1, 0, 1, entries, byref(out)) == 0  # too late: an event
    assert [lib.obs_event(rx, byref(word)) for _ in range(2)] == [1, 0]
    # a set that is not after the one before is an event, whatever slots it names
    for seq, sample in ((2, 0), (1, P)):
        assert lib.obs_strobe(rx, seq, sample, 1 << 3, entries, byref(out)) == 0
        assert lib.obs_event(rx, byref(word)) == 1
        assert obslib.event_of(word.value) == (rules.EVT_SEQ_REPEAT, -1)
    latches = obs.LatchSet(seq_raw=2, sample_raw=P, mask=1)
    latches.slot[0] = obslib.LatchC(0, 4 * 1023, 0, 0)
    assert lib.obs_set(rx, byref(latches)) == -1  # a quarter chip past the code
    latches.slot[0] = obslib.LatchC(0, 0, 0, 0)
    assert [lib.obs_set(rx, byref(latches)) for _ in range(obs.queue + 1)] == [0] * obs.queue + [-1]


def test_a_receiver_begun_again_begins_as_a_new_one(obs):
    # a receiver and a count of turns that have run are started again where they lie:
    # nothing of the run is left in them
    rig = R.early(0.9)
    assert R.cell(R.at_dump(rig, 3)).phase is not None
    used, new = rig.rx.core, obslib.Receiver(obs, 24_000_000, 1, 1, {0: ("L1CA", 4)}, {})
    assert used.state.raw != new.state.raw
    assert obs.lib.obs_init(used.state, byref(obslib.Config(24_000_000, 1, 1, None))) == 0
    used.slot(0, "L1CA", 4)
    assert used.state.raw == new.state.raw
    turns = obslib.Turns(obs, 1000, 1, 4)
    for d in range(8):
        turns.word(d, 1000 + d)
    turns.at(4, 0.25, 77, 100_000)
    assert obs.lib.obs_turns_init(turns.state, 1000, 1, 4) == 0
    assert turns.state.raw == obslib.Turns(obs, 1000, 1, 4).state.raw


def test_a_cell_without_a_phase_holds_a_phase_of_zero(obs):
    # the binding gives no phase without the flag: the field is 0.0, whatever the
    # caller's epoch held before
    rx = obslib.Receiver(obs, 24_000_000, 1, 1, {0: ("L1CA", 4)}, {})
    steps = handmade.nav_steps(8, [(0, 0, R.TAG_MS)])
    for d, r in handmade.results(8).items():
        rx.dump(0, r, steps[d])
    entries, out = (obslib.SampledC * obs.slots)(), obs.Epoch()
    for k in (1, 2, 3):
        out.cell[0].phase = 7.5
        entries[0] = obslib.SampledC(k, 0, 1.5, 0.0)
        assert obs.lib.obs_strobe(rx.state, k, k * P, 1, entries, byref(out)) == 1
        assert out.count == 1 and not out.cell[0].flags & obslib.FLAG_PHASE
        assert out.cell[0].phase.hex() == (0.0).hex()


def test_slots_the_core_refuses(obs):
    rx = obslib.Receiver(obs, 24_000_000, 1, 1000, {0: ("L1CA", 4)}, {})
    for slot in (-1, obs.slots):
        with pytest.raises(ValueError):
            rx.slot(slot, "L1CA", 5)
    rx.slot(1, "L1CA", 255)
    with pytest.raises(ValueError):
        rx.slot(2, "L1CA", 256)  # a cell holds a PRN in eight bits
    for ratio in ((1, 0), (4, 4), (5, 4), (1, 2**31 + 1)):  # an IF that is no ratio below one
        rx.starts[2] = (0, *ratio, False)
        with pytest.raises(ValueError):
            rx.slot(2, "L1CA", 7)
    rx.starts[2] = (0, 2**31 - 1, 2**31, True)
    rx.slot(2, "L1CA", 7)  # a slot that was refused is free still
    rx.slot(obs.slots - 1, "L5", 4, 0)
    with pytest.raises(ValueError):
        rx.slot(3, "L5", 4, obs.slots)  # a partner that is no slot
    # whatever lies behind the last slot: here the bytes of a started L1 slot of PRN 4
    blank = obslib.Receiver(obs, 24_000_000, 1, 1000, {}, {})
    raw = [blank.state.raw]
    for slot in (0, 1):
        blank.slot(slot, "L1CA", 4)
        raw.append(blank.state.raw)
    first = [
        next(i for i, (a, b) in enumerate(zip(x, y, strict=True)) if a != b)
        for x, y in itertools.pairwise(raw)
    ]
    size, behind = first[1] - first[0], first[0] + obs.slots * (first[1] - first[0])
    assert behind + size <= len(raw[2])
    ctypes.memmove(ctypes.addressof(blank.state) + behind, raw[2][first[0] : first[0] + size], size)
    with pytest.raises(ValueError):
        blank.slot(3, "L5", 4, obs.slots)
    with pytest.raises(ValueError):
        rx.slot(3, "E5A", 4, 0)  # only a GPS L5 slot takes its time from an L1 slot


def test_a_result_that_is_not_after_the_last_is_not_taken(obs):
    # the model refuses it; the core, which has no one to tell, leaves its state as it is.
    # A skipped first dump's result, numbered 0, is no dump's. Only an end under the last
    # dump's number is taken (the cases of a track that ends without a dump of its own)
    results, steps = R.l1()
    pair = [obslib.Receiver(obs, 24_000_000, 1, 1, {0: ("L1CA", 4)}, {}) for _ in range(2)]
    stale = replace(results[11_000], events=R.EV_WINDOW, phase_lock=0.0, ended=1, fading=True)
    pair[1].dump(0, replace(stale, epoch=0, carr_step=12_345, ended=0), None)
    for no_slot in (-1, obs.slots):
        obs.lib.obs_dump(pair[1].state, no_slot, byref(obslib.result_c(stale)), None)
    for d in range(12_600):
        for rx in pair:
            rx.dump(0, results[d], steps[d])
        if d % 1000 == 500:
            pair[1].dump(0, replace(stale, epoch=d + 1, ended=0), steps[d])
            for back in (1, d):
                pair[1].dump(0, replace(stale, epoch=d + 1 - back), steps[d])
            pair[1].dump(0, replace(stale, epoch=0), None)
            assert pair[0].state.raw == pair[1].state.raw
    epochs = [rx.strobe(1, 12_599 * P, {0: rules.Sampled(12_599, 0, 1.5)}) for rx in pair]
    assert same_epoch(epochs[0][0], epochs[1][0]) and epochs[0][0].cells[0].phase is not None


def test_a_window_on_the_limit_of_lock(obs):
    for value, locked in ((rules.PLI_LOCKED, True), (nextafter(rules.PLI_LOCKED, 0.0), False)):
        results = handmade.results(R.N)
        results[12_999] = replace(results[12_999], phase_lock=value)
        rig = R.Rig({0: ("L1CA", 4)})
        rig.load(0, results, R.l1()[1])
        assert R.cell(R.at_dump(rig, 12_999)).phase is not None
        assert (R.cell(R.at_dump(rig, 13_000)).phase is not None) == locked


def test_two_sets_of_three_that_agree_name_no_time(obs):
    # four tags 10 ms apart: the first three agree and so do the last three
    def tagged(*offsets):
        slots = {slot: ("L1CA", prn) for slot, prn in enumerate((4, 9, 16, 27))}
        rig = R.Rig(slots)
        for slot, off in enumerate(offsets):
            tag = (R.TAG_AT, R.TAG_DUMP, R.TAG_MS + off)
            steps = handmade.nav_steps(R.N, [tag], R.BLOCKS, prn=slots[slot][1])
            rig.load(slot, handmade.results(R.N), steps)
        return rig

    rig = tagged(0, 10, 20, 30)
    assert R.at_dump(rig, 12_500) is None and rig.rx.clock is None and rig.events == []
    rig = tagged(0, 10, 20, 46)
    assert [c.prn for c in R.at_dump(rig, 12_500).cells] == [4, 9, 16]
    assert rig.events == [(rules.EVT_TAG_DROPPED, 3), (rules.EVT_CLOCK_SET, -1)]
    assert rig.rx.clock_slot == 2


def test_two_tags_on_the_limit_of_agreement(obs):
    def two(off: int):
        rig = R.Rig({0: ("L1CA", 4), 1: ("L1CA", 9)})
        for slot, (prn, ms) in enumerate(((4, R.TAG_MS), (9, R.TAG_MS + off))):
            steps = handmade.nav_steps(R.N, [(R.TAG_AT, R.TAG_DUMP, ms)], R.BLOCKS, prn=prn)
            rig.load(slot, handmade.results(R.N), steps)
        return R.at_dump(rig, 12_500), rig

    epoch, rig = two(rules.AGREE_MS)
    assert [c.prn for c in epoch.cells] == [4, 9] and rig.rx.clock_slot == 1
    epoch, rig = two(rules.AGREE_MS + 1)
    assert epoch is None and rig.rx.clock is None and rig.events == []


def test_times_on_both_sides_of_the_week_s_end_agree(obs):
    # at the strobe one slot's period was sent 3 ms before the week's end, the other's
    # 4 ms after it
    rig = R.Rig({0: ("L1CA", 4), 1: ("L1CA", 9)})
    for slot, (prn, ms) in enumerate(((4, -3), (9, 4))):
        tag = (R.TAG_AT, R.TAG_DUMP, (ms - (12_500 - R.TAG_DUMP)) % rules.WEEK_MS)
        rig.load(slot, handmade.results(R.N), handmade.nav_steps(R.N, [tag], R.BLOCKS, prn=prn))
    epoch = R.at_dump(rig, 12_500)
    assert epoch.ms == 4 + rules.TRAVEL_MS and rig.rx.clock_slot == 1
    assert [c.pseudorange for c in epoch.cells] == [
        (rules.TRAVEL_MS + 7) * rules.M_PER_MS,
        rules.TRAVEL_MS * rules.M_PER_MS,
    ]


def test_a_satellite_s_signals_are_in_the_signals_order(obs):
    # whichever slot holds which: the pilot's slot is below its L1 slot here
    rig = R.Rig({0: ("L5", 4), 1: ("L1CA", 4)}, {0: 1})
    rig.load(1, *R.l1())
    rig.load(0, handmade.results(R.N, "L5", syncs=[(1_500, 1_480, 1)]), None)
    assert [c.signal for c in R.at_dump(rig, 12_500).cells] == ["L1CA", "L5"]


def test_a_new_sync_has_to_stand_again(obs):
    rig = R.with_pilot("L5", syncs=[(1_500, 1_480, 1), (12_400, 12_380, 1)])
    assert R.cell(R.at_dump(rig, 12_390), "L5").causes == rules.CAUSE_FIRST
    # the tenth sum of the new sync completes at dump 12,599
    for k in (12_500, 12_599):
        assert [c.signal for c in R.at_dump(rig, k).cells] == ["L1CA"]
    assert R.cell(R.at_dump(rig, 12_600), "L5").causes == rules.CAUSE_NAMED


def test_a_coasted_sum_is_not_counted_near_the_wrap(obs):
    results = handmade.results(R.N, "L5", syncs=[(1_500, 1_480, 1)])
    coasted = results[12_539]
    assert coasted.events & EV_SUM
    results[12_539] = replace(
        coasted, events=coasted.events | EV_COAST, phase_valid=True, phase_error=0.45
    )
    rig = R.Rig({0: ("L1CA", 4), 1: ("L5", 4)}, {1: 0})
    rig.load(0, *R.l1())
    rig.load(1, results, None)
    assert R.cell(R.at_dump(rig, 12_500), "L5").causes == rules.CAUSE_FIRST
    assert R.cell(R.at_dump(rig, 12_560), "L5").causes == rules.CAUSE_COAST


def test_a_code_phase_of_a_whole_period_is_refused(obs):
    # the core's refusal by its own answer (the model's is among the rules' cases)
    units = rules.code_units("L1CA")
    rx = obslib.Receiver(obs, 24_000_000, 1, 1, {0: ("L1CA", 4)}, {})
    for r in handmade.results(40).values():
        rx.dump(0, r, None)
    with pytest.raises(ValueError):
        rx.strobe(0, 30 * P, {0: rules.Sampled(30, units, 0.0, 0.0)})
    assert rx.strobe(0, 30 * P, {0: rules.Sampled(30, units - 1, 0.0, 0.0)}) == (None, [])


def signed(word: int) -> int:
    return word - 2**32 if word >= 2**31 else word


class Channels:
    """Hand-made channels behind a receiver that is fed latch sets. A slot's code periods
    are a millisecond of 24,000 samples each from its sample `start` on, the first of
    them a partial dump without a result where the loop skips one; its carrier NCO runs
    on the words of its results, the word of dump j's result from the period of dump
    j + 2 on. A set's latches are what such channels hold at the strobe's sample."""

    def __init__(self, slots: dict, partners: dict | None = None):
        self.slots, self.partners, self.tracks = slots, partners or {}, {}

    def load(self, slot, results, steps=None, *, start=0, doppler=1500.0, f_if=(1, 4), skip=False):
        center = 24e6 * f_if[0] / f_if[1] + doppler
        carr0 = nco_step(center, 24e6)
        results = {
            d: replace(r, carr_step=nco_step(center + 0.4 * (d % 97), 24e6))
            for d, r in results.items()
        }
        words, word = [], carr0  # by period, from the first; a channel runs on past its track
        for k in range(R.N + 40):
            if k - skip - 2 in results:
                word = results[k - skip - 2].carr_step
            words.append(signed(word))
        phase = [0]
        for w in words:
            phase.append(phase[-1] + w * P)
        self.tracks[slot] = SimpleNamespace(
            results=results, steps=steps or {}, start=start, carr0=carr0, f_if=f_if,
            skip=int(skip), words=words, phase=phase, signal=self.slots[slot][0], end=None,
        )  # fmt: skip

    def ends(self, slot: int, last: int, reason: int, told: int) -> None:
        """The slot's loop ends without a dump of its own: its last result is dump
        `last`'s (-1: it has none), and its end comes under that number when the dump
        `told` does, as a loop gives it on more lost dumps than it rides through or on a
        sum past the limit."""
        t = self.tracks[slot]
        like = t.results[max(last, min(t.results))]
        t.results = {d: r for d, r in t.results.items() if d <= last}
        gap = GAP_LIMIT + 1 if reason == ENDED_GAP else 0
        events = EV_GAP if gap else 0
        t.end = (told, replace(like, epoch=last + 1, ended=reason, events=events, gap=gap))

    def starts(self) -> dict:
        return {s: (t.carr0, *t.f_if, bool(t.skip)) for s, t in self.tracks.items()}

    def under_way(self, slot: int, s: int) -> int:
        t = self.tracks[slot]
        return (s - t.start) // P - t.skip

    def serves(self, slot: int, n: int) -> int:
        """The dump whose result serves dump `n`: its own, or after lost dumps the next."""
        results = self.tracks[slot].results
        while n not in results and n < max(results, default=-1):
            n += 1
        return n

    def latches(self, s: int, leave=()) -> dict[int, Measurement]:
        out = {}
        for slot, t in self.tracks.items():
            if slot in leave or s < t.start:
                continue
            k, into = divmod(s - t.start, P)
            code, rest = divmod(into * UNITS[t.signal], P)
            assert rest == 0, "a code phase that is no whole number of units"
            out[slot] = Measurement(
                carr_phase=(t.phase[k] + t.words[k] * into) % 2**32,
                code_frac=code % 2**32,
                chip_q=code >> 32,
                epoch=k % 2**32,
                sample=0,
            )
        return out


def records(epoch, events) -> list:
    """An epoch and its set's events as the core's queue gives them."""
    out = [(obslib.OBS_EVENT, event) for event in events]
    return out + ([(obslib.OBS_EPOCH, epoch)] if epoch is not None else [])


def same_records(got: list, want: list) -> bool:
    return len(got) == len(want) and all(
        a[0] == b[0] and (same_epoch(a[1], b[1]) if a[0] == obslib.OBS_EPOCH else a[1] == b[1])
        for a, b in zip(got, want, strict=True)
    )


class ByTheModel:
    """The model's receiver fed from latch sets as the model's session feeds one: before
    a set every slot it holds is given its results up to the dump under way and `more`
    after it, then each slot's code time and count of turns, then the strobe. Where the
    dump under way was lost, the results go on to the one that tells so; a slot whose
    track has ended is counted no further. A loop's end without a dump of its own is
    given with its last result, as the session's driver reads a stream."""

    def __init__(self, ch: Channels, interval: int = 1, store=None):
        self.ch = ch
        self.rx = rules.Receiver(24_000_000, 1, interval, ch.slots, ch.partners, store)
        self.turns = {s: rules.Turns(t.carr0, *t.f_if) for s, t in ch.tracks.items()}
        self.count = {s: rules.Extender(32) for s in ch.tracks}
        self.samples = rules.Extender(48)
        self.fed = dict.fromkeys(ch.tracks, 0)

    def feed(self, slot: int, through: int) -> None:
        t = self.ch.tracks[slot]
        for d in range(self.fed[slot], through + 1):
            if d in t.results:
                self.rx.dump(slot, t.results[d], t.steps.get(d))
                self.turns[slot].word(d, t.results[d].carr_step)
        if t.end is not None and through > max(t.results, default=-1):
            self.rx.dump(slot, t.end[1])
        self.fed[slot] = max(self.fed[slot], through + 1)

    def set(self, seq: int, sample: int, latches: dict, more: int = 0) -> list:
        at, sampled = self.samples.take(sample), {}
        for slot in sorted(latches):
            t, m = self.ch.tracks[slot], latches[slot]
            n = self.count[slot].take(m.epoch) - t.skip
            if n < 0:
                continue
            self.feed(slot, max(n + more, self.ch.serves(slot, n)))
            _, code = rules.code_time(t.signal, m)
            ended = self.rx.slots[slot].rules.ended
            adr, residual = 0.0, 0.0
            if ended is None or n <= ended:
                adr, residual = self.turns[slot].at(n, code / UNITS[t.signal], m.carr_phase, at)
            sampled[slot] = rules.Sampled(n, code, adr, residual)
        return records(*self.rx.strobe(seq, sample, sampled))


class ByTheCore:
    """The core's receiver behind the same channels: results and latch sets are given as
    the case orders them. A loop's end without a dump of its own comes with the dump
    that told the loop."""

    def __init__(self, obs, ch: Channels, interval: int = 1, store=None):
        self.ch = ch
        self.rx = obslib.Receiver(
            obs, 24_000_000, 1, interval, ch.slots, ch.partners, store, starts=ch.starts()
        )
        self.fed = dict.fromkeys(ch.tracks, 0)

    def feed(self, slot: int, through: int) -> None:
        t = self.ch.tracks[slot]
        for d in range(self.fed[slot], through + 1):
            if d in t.results:
                self.rx.dump(slot, t.results[d], t.steps.get(d))
            if t.end is not None and d == t.end[0]:
                self.rx.dump(slot, t.end[1], None)
        self.fed[slot] = max(self.fed[slot], through + 1)

    def served(self, s: int, more: int = 0, only=None) -> None:
        """Every slot (or those of `only`) has the results up to the one that serves the
        dump under way at the sample `s`, and up to `more` dumps after that dump."""
        for slot, t in self.ch.tracks.items():
            if s >= t.start and (only is None or slot in only):
                n = self.ch.under_way(slot, s)
                self.feed(slot, max(n + more, self.ch.serves(slot, n)))


def four_channels(**marks) -> Channels:
    """Two L1 slots, the first one's L5 pilot and an E5a pilot, with lost dumps, a late
    commit and a window that closes unlocked among their results."""
    ch = Channels({0: ("L1CA", 4), 1: ("L1CA", 9), 2: ("L5", 4), 3: ("E5A", 13)}, {2: 0})
    sync = [(1_500, 1_480, 1)]
    ch.load(0, *R.l1(late={12_450}, **marks.get("first", {})), doppler=2100.0)
    ch.load(1, *R.l1(9, gaps={12_430: 3}, unlocked={11_999}), start=3_750, doppler=-900.0)
    ch.load(2, handmade.results(R.N, "L5", syncs=sync), f_if=(0, 1), doppler=-1570.0, skip=True)
    ch.load(3, handmade.results(R.N, "E5A", syncs=sync), start=9_000, f_if=(0, 1), doppler=820.0)
    return ch


STROBES = [k * P + 3_000 + (6_000 if k % 5 == 4 else 0) for k in range(12_380, 12_640)]


def test_the_order_of_arrival_does_not_matter(obs):
    # a set that comes before the results of its dumps, between them, and when the
    # results of 1, 8 and 16 dumps from the one under way on have come gives the same
    # records each time; with a 17th there, it is too late
    def by_model(more: int) -> list:
        ref = ByTheModel(four_channels())
        return [ref.set(i, s, ref.ch.latches(s), more) for i, s in enumerate(STROBES)]

    want = by_model(0)
    epochs = [r for r in want if r and r[-1][0] == obslib.OBS_EPOCH]
    assert len(epochs) > 150 and max(len(r[-1][1].cells) for r in epochs) == 4
    assert any(c.causes == 0 and c.phase is not None for r in epochs for c in r[-1][1].cells)
    for after in (1, 8, 16):
        assert all(map(same_records, by_model(after - 1), want)), after
        core = ByTheCore(obs, four_channels())
        for i, s in enumerate(STROBES):
            core.served(s, after - 1)
            core.rx.set(i, s, core.ch.latches(s))
            assert same_records(core.rx.ready(), want[i]), (after, i)
    late = by_model(16)
    assert late[40:] == [[(obslib.OBS_EVENT, (rules.EVT_SET_LATE, -1))]] * (len(STROBES) - 40)
    core = ByTheCore(obs, four_channels())
    for i, s in enumerate(STROBES):
        core.served(s, 16)
        core.rx.set(i, s, core.ch.latches(s))
        assert same_records(core.rx.ready(), late[i]), i
    # no slot, then two of the four, then all but the first, served before the set comes
    for only in ((), (0, 2), (1, 2, 3)):
        core, waited = ByTheCore(obs, four_channels()), 0
        late = (1, 3) if len(only) < 3 else (0,)
        for i, s in enumerate(STROBES):
            new = any(core.ch.under_way(slot, s) >= core.fed[slot] for slot in late)
            core.served(s, only=only)
            core.rx.set(i, s, core.ch.latches(s))
            if new:
                assert core.rx.ready() == []
                waited += 1
            core.served(s)
            assert same_records(core.rx.ready(), want[i]), (only, i)
        assert waited > 200


def test_the_queue_holds_four_sets(obs):
    ref, core = ByTheModel(four_channels()), ByTheCore(obs, four_channels())
    assert obs.queue == 4
    waiting = STROBES[:4]
    for i, s in enumerate(waiting):
        core.rx.set(i, s, core.ch.latches(s))
    assert core.rx.ready() == []
    with pytest.raises(ValueError):
        core.rx.set(4, STROBES[4], core.ch.latches(STROBES[4]))  # a fifth: not taken
    core.served(waiting[-1])
    got = core.rx.ready()
    want = [r for i, s in enumerate(waiting) for r in ref.set(i, s, ref.ch.latches(s))]
    assert same_records(got, want) and len(want) >= 4
    # the set that was not taken left nothing: the next one finds one skipped
    core.served(STROBES[5])
    core.rx.set(5, STROBES[5], core.ch.latches(STROBES[5]))
    want = ref.set(5, STROBES[5], ref.ch.latches(STROBES[5]))
    assert want[0] == (obslib.OBS_EVENT, (rules.EVT_SET_SKIPPED, -1))
    assert same_records(core.rx.ready(), want) and core.rx.skipped == 1


def test_every_slot_started_and_a_set_that_waits_for_the_last(obs):
    slots = {slot: ("L1CA", 32 - slot) for slot in range(obs.slots)}
    assert len(slots) == 32

    def channels() -> Channels:
        ch = Channels(slots)
        for slot, (_, prn) in slots.items():
            ch.load(slot, *R.l1(prn), start=750 * slot, doppler=100.0 * slot - 1_500.0)
        return ch

    ref, core, waited, seen = ByTheModel(channels()), ByTheCore(obs, channels()), 0, []
    for i, s in enumerate(STROBES[:60]):
        new = core.ch.under_way(31, s) >= core.fed[31]
        core.served(s, only=range(31))
        core.rx.set(i, s, core.ch.latches(s))
        if new:  # every result is there but the last slot's
            assert core.rx.ready() == []
            waited += 1
        core.served(s)
        want = ref.set(i, s, ref.ch.latches(s))
        got = core.rx.ready()
        assert same_records(got, want), i
        seen += got
    assert waited == 60
    assert [r[1] for r in seen if r[0] == obslib.OBS_EVENT] == [(rules.EVT_CLOCK_SET, -1)]
    epochs = [r[1] for r in seen if r[0] == obslib.OBS_EPOCH]
    assert len(epochs) == 48  # a strobe in five is off the grid
    assert all([c.prn for c in e.cells] == list(range(1, 33)) for e in epochs)
    assert all(c.phase is not None for c in epochs[-1].cells)


def test_a_latch_set_that_cannot_be_and_slots_it_leaves_out(obs):
    ref, core = ByTheModel(four_channels()), ByTheCore(obs, four_channels())

    def step(i, s, change=None, **kw):
        core.served(s)
        latches = core.ch.latches(s)
        core.rx.set(i, s, change(latches) if change else latches)
        want = ref.set(i, s, ref.ch.latches(s, **kw))
        assert same_records(core.rx.ready(), want), i
        return want

    for i, s in enumerate(STROBES[:40]):
        step(i, s)
    # a quarter chip past the code's end: the set is not taken, and leaves nothing
    s = STROBES[40]
    for slot, chips in ((1, 4 * 1023), (2, 4 * 10230), (3, 2**32 - 1)):
        spoiled = core.ch.latches(s)
        spoiled[slot] = replace(spoiled[slot], chip_q=chips)
        with pytest.raises(ValueError):
            core.rx.set(40, s, spoiled)
    step(40, s)
    # a slot that was never started is left out of a set; so is one the set does not hold
    step(41, STROBES[41], lambda held: held | {7: held[1], obs.slots - 1: held[0]})
    step(42, STROBES[42], lambda held: {k: v for k, v in held.items() if k != 1}, leave={1})
    step(43, STROBES[43])
    # a slot whose latches are those of the set before has no count of turns over the
    # two sets: it is left out of the second, and counted on from the first after it
    step(44, STROBES[44])
    before = core.ch.latches(STROBES[44])
    ((kind, epoch),) = step(45, STROBES[45], lambda held: held | {3: before[3]}, leave={3})
    assert kind == obslib.OBS_EPOCH and [c.signal for c in epoch.cells] == ["L1CA", "L5", "L1CA"]
    assert len(step(46, STROBES[46])[0][1].cells) == 4


def test_a_count_of_dumps_before_the_first_whole_dump(obs):
    # the pilot's loop skips a partial first dump: a set in it holds no dump of the slot
    ref, core = ByTheModel(four_channels()), ByTheCore(obs, four_channels())
    for i, s in enumerate((500, 12_000, 25_000, 30_000)):
        latches = core.ch.latches(s)
        assert latches[2].epoch == s // P and core.ch.under_way(2, s) == s // P - 1
        core.served(s)
        core.rx.set(i, s, latches)
        assert same_records(core.rx.ready(), ref.set(i, s, ref.ch.latches(s)))
    assert ref.turns[2].before[0] == 0 and ref.turns[0].before[0] == 1
    # a set in a slot's first whole dump holds it: the turns are counted from there
    ref, core = ByTheModel(four_channels()), ByTheCore(obs, four_channels())
    phases = 0
    for i, s in enumerate((500, *STROBES[:30])):
        assert i > 0 or core.ch.under_way(0, s) == 0
        core.served(s)
        core.rx.set(i, s, core.ch.latches(s))
        want = ref.set(i, s, ref.ch.latches(s))
        assert same_records(core.rx.ready(), want)
        phases += sum(
            c.phase is not None for kind, e in want if kind == obslib.OBS_EPOCH for c in e.cells
        )
    assert phases > 50


def test_a_track_that_ended_is_not_waited_for(obs):
    ch = four_channels(first={"ended": 12_500})  # a loop that has ended gives no more results
    assert max(ch.tracks[0].results) == 12_500
    ref, core = ByTheModel(ch), ByTheCore(obs, ch)
    seen = []
    for i, s in enumerate(STROBES):
        core.served(s)
        core.rx.set(i, s, ch.latches(s))
        got = core.rx.ready()
        assert same_records(got, ref.set(i, s, ch.latches(s))), i
        seen += got
    events = [r[1] for r in seen if r[0] == obslib.OBS_EVENT]
    assert (rules.EVT_TRACK_END, 0) in events
    last = [r[1] for r in seen if r[0] == obslib.OBS_EPOCH][-1]
    # its L5 pilot goes on with the time it has
    assert [(c.signal, c.prn) for c in last.cells] == [("E5A", 13), ("L5", 4), ("L1CA", 9)]
    # nor is one that ended with its first result
    ch = four_channels(first={"ended": 0})
    ref, core, epochs = ByTheModel(ch), ByTheCore(obs, ch), 0
    for i, s in enumerate(STROBES[:30]):
        core.served(s)
        core.rx.set(i, s, ch.latches(s))
        want = ref.set(i, s, ch.latches(s))
        assert same_records(core.rx.ready(), want), i
        epochs += sum(kind == obslib.OBS_EPOCH for kind, _ in want)
    assert epochs == 24


@pytest.mark.parametrize("reason", [ENDED_GAP, ENDED_SUM])
def test_a_track_that_ends_without_a_dump_of_its_own_ends_at_its_last(obs, reason):
    # the loop's last result is dump 12,500's and its end comes under that number. Its
    # channel counts on, so every later set names a dump whose result will not come:
    # each is formed without the slot
    ch = four_channels()
    ch.ends(0, 12_500, reason, 12_501)
    ref, core = ByTheModel(ch), ByTheCore(obs, ch)
    strobes = STROBES[::25]
    seen = []
    for i, s in enumerate(strobes):
        core.served(s)
        core.rx.set(i, s, ch.latches(s))
        got = core.rx.ready()
        assert same_records(got, ref.set(i, s, ch.latches(s))), i
        seen += got
    assert [r[1] for r in seen if r[0] == obslib.OBS_EVENT].count((rules.EVT_TRACK_END, 0)) == 1
    epochs = [r[1] for r in seen if r[0] == obslib.OBS_EPOCH]
    assert len(epochs) == len(strobes)
    with_it = [("L1CA", 4) in {(c.signal, c.prn) for c in e.cells} for e in epochs]
    assert with_it == [s < 12_501 * P for s in strobes] and with_it.count(False) >= 5
    # its L5 pilot goes on with the time it has
    assert [(c.signal, c.prn) for c in epochs[-1].cells] == [("E5A", 13), ("L5", 4), ("L1CA", 9)]


def test_the_sets_that_wait_for_a_loop_in_a_gap_are_let_go_by_its_end(obs):
    # a loop is told of its lost dumps by the next dump that comes: with more of them
    # than it rides through, 102 dumps after its last result. The sets in between wait
    # for the slot, and its end lets them go: too late by then for the other slots,
    # whose states are kept for sixteen dumps. Every set after them is formed
    ch = four_channels()
    told = 12_500 + GAP_LIMIT + 2
    ch.ends(0, 12_500, ENDED_GAP, told)
    core = ByTheCore(obs, ch)
    strobes = STROBES[::25]
    waits = [12_501 * P <= s < told * P for s in strobes]
    assert sum(waits) == obs.queue  # no room for one more
    let_go, epochs = None, 0
    for i, s in enumerate(strobes):
        core.served(s)
        if s >= told * P and let_go is None:
            let_go = core.rx.ready()
        core.rx.set(i, s, ch.latches(s))
        got = core.rx.ready()
        assert (got == []) == waits[i]
        epochs += bool(got) and got[-1][0] == obslib.OBS_EPOCH
        if s >= told * P:
            assert ("L1CA", 4) not in {(c.signal, c.prn) for c in got[-1][1].cells}
    late = (obslib.OBS_EVENT, (rules.EVT_SET_LATE, -1))
    assert let_go == [(obslib.OBS_EVENT, (rules.EVT_TRACK_END, 0))] + [late] * obs.queue
    assert epochs == len(strobes) - obs.queue and sum(s >= told * P for s in strobes) >= 2


@pytest.mark.parametrize("reason", [ENDED_GAP, ENDED_SUM])
def test_a_track_that_ends_before_its_first_dump_gives_nothing(obs, reason):
    ch = four_channels()
    ch.ends(1, -1, reason, 0)
    ref, core = ByTheModel(ch), ByTheCore(obs, ch)
    seen, want = [], []
    for i, s in enumerate(STROBES[:40]):
        core.served(s)
        core.rx.set(i, s, ch.latches(s))
        seen += core.rx.ready()
        want += ref.set(i, s, ch.latches(s))
    assert same_records(seen, want)
    assert [r[1] for r in seen if r[0] == obslib.OBS_EVENT].count((rules.EVT_TRACK_END, 1)) == 1
    epochs = [r[1] for r in seen if r[0] == obslib.OBS_EPOCH]
    assert len(epochs) > 20
    assert all(("L1CA", 9) not in {(c.signal, c.prn) for c in e.cells} for e in epochs)


def test_a_set_whose_turns_are_no_longer_kept_is_late(obs):
    # after lost dumps sixteen results reach further back than the periods a count of
    # turns keeps: the state of the set's dump is there, its carrier words are not
    core, epochs = ByTheCore(obs, four_channels()), 0
    for i, s in enumerate(STROBES[:40]):
        core.served(s)
        core.rx.set(i, s, core.ch.latches(s))
        epochs += sum(kind == obslib.OBS_EPOCH for kind, _ in core.rx.ready())
    assert epochs > 30
    core.feed(1, 12_444)  # the results of 12,426 and, after three lost dumps, 12,430 to 12,444
    s = 12_426 * P + 3_750 + 1_000
    assert core.ch.under_way(1, s) == 12_426 and s > STROBES[39]
    core.rx.set(40, s, core.ch.latches(s, leave={0, 2, 3}))
    assert core.rx.ready() == [(obslib.OBS_EVENT, (rules.EVT_SET_LATE, -1))]
    s = 12_446 * P + 3_000
    core.served(s)
    core.rx.set(41, s, core.ch.latches(s))
    (found,) = core.rx.ready()
    assert found[0] == obslib.OBS_EPOCH and len(found[1].cells) == 4
    assert not any(c.causes & rules.CAUSE_TURNS for c in found[1].cells)
    # a count that is not believed at such a set, of a slot whose words are kept, is
    # not forgotten: the E5a pilot's phase is 0.4 cycle on from that set
    core = ByTheCore(obs, four_channels())
    for i, s in enumerate(STROBES[:40]):
        core.served(s)
        core.rx.set(i, s, core.ch.latches(s))
        core.rx.ready()
    core.feed(1, 12_444)
    for seq, s in ((40, 12_426 * P + 3_750 + 1_000), (41, 12_446 * P + 3_000)):
        core.served(s, only=None if seq == 41 else {3})
        latches = core.ch.latches(s, leave={0, 2} if seq == 40 else ())
        moved = (latches[3].carr_phase + 2 * 2**32 // 5) % 2**32
        core.rx.set(seq, s, latches | {3: replace(latches[3], carr_phase=moved)})
        if seq == 40:
            assert core.rx.ready() == [(obslib.OBS_EVENT, (rules.EVT_SET_LATE, -1))]
    (found,) = core.rx.ready()
    turns = {(c.signal, c.prn): c.causes & rules.CAUSE_TURNS for c in found[1].cells}
    assert turns.pop(("E5A", 13)) == rules.CAUSE_TURNS and not any(turns.values()) and len(turns) == 3


def test_the_queue_s_counters_across_their_ends_and_half_their_range_on(obs):
    # latch sets of channels at rest (every carrier word and every code phase is 0)
    # against the same sets sampled by hand: the sequence across 2^32, the sample count
    # across 2^48 and the dump counts across 2^32; then each counter all but half its
    # range on between two sets, and a set after it
    base, far = 2**32 - 13_000, 2**31 - 1
    slots = {0: ("L1CA", 4), 1: ("L5", 4), 2: ("E5A", 13)}
    rig = R.Rig(slots, {1: 0}, origin=2**48 - 12_900 * P, seq0=2**32 - 400)
    core = obslib.Receiver(obs, 24_000_000, 1, 1, slots, {1: 0})
    navs = handmade.nav_steps(R.N, [(R.TAG_AT, R.TAG_DUMP + base, R.TAG_MS)], R.BLOCKS)
    sync = [(base + 1_500, base + 1_480, 1)]
    rig.load(0, handmade.results(R.N, first=base), navs, base=base)
    for slot, signal in ((1, "L5"), (2, "E5A")):
        rig.load(slot, handmade.results(R.N, signal, first=base, syncs=sync), None, base=base)
    fed = dict.fromkeys(slots, base)

    def step(k: int, **kw) -> list:
        events = len(rig.events)
        epoch = rig.strobe(k * P, adr=dict.fromkeys(slots, 0.0), **kw)
        want = records(epoch, rig.events[events:])
        latches = {}
        for slot in slots:
            n = rig.under_way(slot, k * P)
            for d in range(fed[slot], n + 1):
                core.dump(slot, rig.results[slot][d], rig.navs[slot].get(d - base))
            fed[slot] = n + 1
            latches[slot] = Measurement(0, 0, 0, n % 2**32, 0)
        core.set(rig.seq % 2**32, (rig.origin + k * P) % 2**48, latches)
        got = core.ready()
        assert same_records(got, want), (k, got, want)
        return want

    cells = sum(len(step(k)[-1][1].cells) for k in range(12_500, 13_500))
    assert cells == 3000 and rig.seq == 2**32 + 600 and fed[0] == 2**32 + 500
    assert step(13_500, seq=rig.seq + far)[0] == (obslib.OBS_EVENT, (rules.EVT_SET_SKIPPED, -1))
    assert len(step(13_501)) == 1
    rig.origin += (2**47 // P) * P - P
    assert len(step(13_502)[-1][1].cells) == 3 and len(step(13_503)) == 1
    for slot in slots:  # a result, and the next set's dump, all but 2^31 dumps on
        n = rig.under_way(slot, 13_503 * P) + far
        result = replace(rig.results[slot][fed[slot]], epoch=n + 1)
        rig.rx.dump(slot, result, None)
        core.dump(slot, result, None)
        rig.base[slot] += far - 1
        rig.results[slot][n], rig.fed[slot], fed[slot] = result, n + 1, n + 1
    assert len(step(13_504)[-1][1].cells) == 3


def drawn_run(seed: int, store) -> tuple:
    """A rig of the model's cases with slots, marks and strobes drawn at random."""
    rng = np.random.default_rng(seed)
    n = R.N

    def some(count, low=11_000, high=14_200):
        return {int(x) for x in rng.integers(low, high, count)}

    slots = {
        0: ("L1CA", 4), 1: ("L1CA", 9), 2: ("L1CA", 16), 3: ("L1CA", 27), 4: ("L1CA", 30),
        5: ("L5", 4), 6: ("L5", 9), 7: ("E5A", 13), 8: ("E5A", 2), 9: ("L5", 30),
    }  # fmt: skip
    rig = R.Rig(slots, {5: 0, 6: 1}, interval=1 if seed < 4 else 20, store=store)
    rig.lost = set()  # (slot, dump) of every lost dump
    for slot in range(5):
        # three tags that agree and two that may not, a track that ends, fades and windows
        off = [0, 1, -1] if slot < 3 else [0, 0, 1, 6_000, -6_000, 40]
        tag_ms = R.TAG_MS + int(rng.choice(off))
        held = set()
        for start in some(3):
            held |= set(range(start, start + int(rng.integers(20, 120))))
        steps = handmade.nav_steps(
            n, [(R.TAG_AT, R.TAG_DUMP, tag_ms)], {d: bool(rng.integers(2)) for d in R.BLOCKS},
            drops=some(1, 12_900, 30_000) if rng.random() < 0.3 else (),
            prn=slots[slot][1], fails={d for d in range(12_600, n, 600) if rng.random() < 0.2},
        )  # fmt: skip
        results = handmade.results(
            n, held=held, unlocked={d for d in range(999, n, 1000) if rng.random() < 0.15},
            late=some(4), gaps={d: int(rng.integers(1, 12)) for d in some(3)},
            ended=int(rng.integers(12_600, 14_000)) if rng.random() < 0.2 else None,
        )  # fmt: skip
        rig.lost |= {(slot, d) for d in range(n) if d not in results}
        rig.load(slot, results, steps, start=125 * int(rng.integers(0, 190)))
    for slot in range(5, 10):
        signal = slots[slot][0]
        origin = int(rng.integers(1_000, 1_400))
        syncs = [(origin + 20, origin, int(rng.choice([1, -1])))]
        dropped = some(1, 12_500, 13_500) if rng.random() < 0.4 else set()
        syncs += [(d + 400, d + 380 + int(rng.integers(20)), 1) for d in dropped]
        sums = [d for d in range(origin + 19, n, 20) if 11_000 < d < 14_200]
        results = handmade.results(
            n, signal, syncs=syncs, dropped=dropped,
            coast={d for d in sums if rng.random() < 0.05},
            errors={d: float(rng.choice([0.34, 0.35, -0.36, 0.5])) for d in sums if rng.random() < 0.05},
            unlocked={d for d in range(999, n, 1000) if rng.random() < 0.1},
            late=some(2), gaps={d: int(rng.integers(1, 12)) for d in some(2)},
        )  # fmt: skip
        rig.lost |= {(slot, d) for d in range(n) if d not in results}
        start = rig.start.get(slot - 5, 0) if signal == "L5" and rng.random() < 0.8 else 0
        rig.load(slot, results, None, start=start + 125 * int(rng.choice([0, 0, 1, 96])))
    return rig, rng


@pytest.mark.parametrize("seed", range(6))
def test_runs_drawn_at_random_through_model_and_core(seed):
    # every set goes through a pair: the core's epoch and events are the model's each time
    paired = Store()
    for prn, week in ((4, 2190), (9, 2190), (16, 2190), (27, 2634 if seed % 2 else 2190)):
        paired.load(R.data_set(prn, week, R.TAG_MS // 1000))
    rig, rng = drawn_run(seed, paired if seed % 3 else None)
    before, cells, causes, events = Receiver.strobes, 0, 0, set()
    # a strobe a millisecond, some left out, and some more between them
    at = [k * P + j for k in range(12_300, 14_150) for j in (0, 125 * int(rng.integers(1, 192)))]
    for s in (s for s in at if rng.random() < (0.9 if s % P == 0 else 0.1 * (s > 12_320 * P))):
        kw = {"more": int(rng.integers(0, rules.HISTORY + 2)) if rng.random() < 0.1 else 0}
        # a lost dump under way is served by the result that tells of it
        while any((slot, rig.under_way(slot, s) + kw["more"]) in rig.lost for slot in rig.slots):
            kw["more"] += 1
        if rng.random() < 0.03:
            kw["seq"] = rig.seq + int(rng.integers(0, 4))
        if rng.random() < 0.05:
            kw["leave"] = {int(rng.integers(0, 10))}
        if rng.random() < 0.05:
            kw["residual"] = {int(rng.integers(0, 10)): float(rng.choice([0.25, 0.26, -0.3]))}
        epoch = rig.strobe(s, **kw)
        if epoch is not None:
            cells += len(epoch.cells)
            for c in epoch.cells:
                causes |= c.causes
    events = {code for code, _ in rig.events}
    print(f"seed {seed}: {cells} cells, causes {causes:#x}, events {sorted(events)}")
    assert Receiver.strobes - before > 1500 and cells > (2000 if seed < 4 else 100)
    assert causes & rules.CAUSE_TURNS and causes & rules.CAUSE_FIRST
    assert rules.EVT_CLOCK_SET in events and rig.rx.skipped > 20


# The count of turns


def test_two_strobes_no_time_apart_are_no_count(obs):
    # the model divides by nothing; the core gives no count and keeps what it had
    a, b = Turns(1000, 1, 4), Turns(1000, 1, 4)
    for t in (a, b):
        for d in range(8):
            t.word(d, 1000 + d)
        t.at(4, 0.25, 77, 100_000)
    with pytest.raises(ZeroDivisionError):
        a.at(4, 0.25, 99, 100_040)
    assert a.core.state.raw == b.core.state.raw
    # nor of a place in the period that is no number
    for f in (nan, inf, -inf):
        with pytest.raises(ZeroDivisionError):
            a.core.at(5, f, 99, 130_000)
    assert a.core.state.raw == b.core.state.raw
    # the model of `a` has taken none of them either, and `b` never saw them
    assert a.at(6, 0.5, 5, 148_500) == b.core.at(6, 0.5, 5, 148_500)
    # a strobe a whole period before the last one is a count like any other
    assert a.at(5, 0.5, 9, 124_500)[0] != 0.0


def test_the_words_run_on_through_many_lost_dumps_at_once(obs):
    # the core does not walk through periods it would not keep: the same count as the
    # model's, which does
    a = Turns(nco_step(6e6 + 900.0, 24e6), 1, 4)
    a.word(0, nco_step(6e6 + 910.0, 24e6))
    a.at(1, 0.5, 123, 36_000)
    for n in (20, 21, 5_000, 5_019, 5_038, 5_058, 90_000):
        a.word(n, nco_step(6e6 + 900.0 + n / 100, 24e6))
        phase = (n * 7919) % 2**32
        with pytest.raises(KeyError):
            a.at(n - 17, 0.5, phase, (n - 17) * P + 12_000)
        a.at(n - 16, 0.5, phase, (n - 16) * P + 12_000)  # the oldest period kept
        assert abs(a.at(n + 1, 0.125, phase, (n + 1) * P + 3_000)[1]) <= 0.5


def test_the_sums_of_words_run_past_64_bits(obs):
    # the core keeps the sums modulo 2^64 and reads their differences alone. The model is
    # put where the core arrives: 2^34 periods on a word near the top
    word, far = 2**31 - 5, 2**34
    core, ref = obslib.Turns(obs, word, 0, 1), rules.Turns(word, 0, 1)
    core.word(far - 2, word - 3)
    ref.next = far
    ref.total = word * far
    ref.periods.extend((k, word * k, word) for k in range(far - 19, far))
    ref.word_now = word - 3
    ref._until(far + 1)
    assert ref.total > 2**64
    for n, f, sample in ((far - 3, 0.5, 10**9), (far, 0.25, 10**9 + 3 * P - 6_000)):
        phase = (n * 104_729) % 2**32
        got, want = core.at(n, f, phase, sample), ref.at(n, f, phase, sample)
        assert [x.hex() for x in got] == [x.hex() for x in want]
    assert 30_000 < got[0] < 40_000  # three periods at all but half a turn a sample


def test_an_if_that_is_a_third_of_the_sample_rate(obs):
    # the IF's part of a turn at a strobe is then no binary fraction: the phase is the
    # whole turns and the difference of the two fractions, in that order. The carrier is
    # put 6 MHz off the IF, so that the turns are millions and the order shows in the
    # last bit
    rng = np.random.default_rng(3)
    turns, before = Turns(nco_step(2e6 + 1234.5, 24e6), 1, 3), Turns.counted
    for n in range(3_000):
        turns.word(n, nco_step(2e6 + 1234.5 + n % 7, 24e6))
        if n % 3 == 2:
            into = int(rng.integers(0, P))
            phase = int(rng.integers(0, 2**32))
            adr, _ = turns.at(n - 1, into / P, phase, (n - 1) * P + into)
    assert Turns.counted - before == 1_000 and adr < -1.7e7


def test_a_counter_steps_back_below_its_first_word(obs):
    x = Extender(32)
    assert [x.take(w) for w in (0, 2**32 - 1, 2**31, 5)] == [0, -1, -(2**31), 5 - 2**32]
    y = Extender(48)
    assert [y.take(w) for w in (3, 2**48 - 1, 2**47 + 3, 2)] == [3, -1, -(2**47) + 3, 2]


@pytest.mark.parametrize("name", ["parked-L1CA-04", "drive-E5A-13"])
def test_the_turns_of_a_stream_of_record_in_the_core(name):
    # the model's case on a recorded loop's words, its count of turns through the pair
    needs_record()
    counted = Turns.counted
    test_obs_latch.test_the_turns_of_a_stream_of_record(name, Path(os.environ["PYRX_CAPTURES"]))
    assert Turns.counted > counted + 100


# The fix


def test_health_and_the_fit_interval_reach_the_fix(obs):
    sets, _ = test_fix.fix_cases.CASES["unhealthy"]()
    (f,), _ = test_fix.run("unhealthy")
    test_fix.right(f)
    assert test_fix.prns(f) == sorted(e.prn for e in sets if e.health == 0)
    (f,), _ = test_fix.run("past-its-fit")
    test_fix.no_fix(f, fix.FIX_FEW)


def test_an_epoch_as_full_as_the_build(obs):
    # ten satellites, each with a second cell and a cell of another signal, and more
    # second cells up to the build's count: the fix is that of the ten
    cases = test_fix.fix_cases
    sets = cases.sky(10)
    first = [cases.cell(e, cases.TOW) for e in sets]
    pilots = [replace(c, signal="L5", pseudorange=c.pseudorange + 9.0) for c in first]
    again = [replace(c, pseudorange=c.pseudorange + 50.0) for c in first]
    cells = [c for group in zip(first, pilots, again, strict=True) for c in group]
    cells = (cells + again)[: obs.slots]
    assert len(cells) == obs.slots == 32
    held = Store()
    for e in sets:
        held.load(cases.data_set(e))
    f = solve(FixState(), cases.epoch(cells), held)
    test_fix.right(f)
    assert len(test_fix.prns(f)) == 10
    with pytest.raises(ValueError):  # one cell more than the build holds
        obslib.solve(obslib.FixState(obs), cases.epoch([*cells, first[0]]), held.core)


def test_an_epoch_is_read_up_to_its_count_and_the_build_s(obs):
    cases = test_fix.fix_cases
    sets = cases.sky(7)
    held = obslib.Store(obs)
    for s in sets:
        held.load(cases.data_set(s))
    cells = [cases.cell(s, cases.TOW) for s in sets]

    def solved(c) -> tuple[int, bytes]:
        out = obslib.FixC()
        status = obs.lib.fix_solve(obslib.FixState(obs).state, byref(c), held.state, byref(out))
        return status, bytes(out)

    # the cell after the last is not read: here it is a seventh satellite's, 500 m off
    six = solved(obslib.epoch_c(obs, cases.epoch(cells[:6])))
    stale = replace(cells[6], pseudorange=cells[6].pseudorange + 500.0)
    seven = obslib.epoch_c(obs, cases.epoch([*cells[:6], stale]))
    assert six[0] == fix.FIX_OK and solved(seven)[0] == fix.FIX_RESIDUAL
    seven.count = 6
    assert solved(seven) == six
    # and a count past the build's cells is read up to them
    full = obslib.epoch_c(obs, cases.epoch((cells * 5)[: obs.slots]))
    want = solved(full)
    full.count = 255
    assert want[0] == fix.FIX_OK and solved(full) == want


def test_a_fix_keeps_its_seed_through_an_epoch_without_one(obs):
    fixes, _ = test_fix.run("moving")
    state, held = FixState(), Store()
    sets, epochs = test_fix.fix_cases.CASES["moving"]()
    for e in sets:
        held.load(test_fix.fix_cases.data_set(e))
    assert same_fix(solve(state, epochs[0], held), fixes[0])
    seed = state.position
    few = replace(epochs[1], cells=epochs[1].cells[:3])
    test_fix.no_fix(solve(state, few, held), fix.FIX_FEW)
    assert state.position == seed and state.passes == 0
    assert same_fix(solve(state, epochs[1], held), fixes[1])


def test_a_pseudorange_that_is_no_number_is_no_satellite(obs):
    # nor is the satellite's second cell then taken: its first cell alone counts
    cases = test_fix.fix_cases
    sets, (e,) = cases.CASES["six"]()
    held = Store()
    for s in sets:
        held.load(cases.data_set(s))
    first = e.cells[0]
    for bad in (nan, inf, -inf):
        cells = (replace(first, pseudorange=bad), first, *e.cells[1:])
        f = solve(FixState(), replace(e, cells=cells), held)
        test_fix.right(f)
        assert test_fix.prns(f) == sorted(s.prn for s in sets[1:])


def evening():
    """Six satellites whose sets are of the end of a week, seen 100 s into the next week:
    twenty past five of the local afternoon, when the ionosphere's delay has its cosine
    term. (The epoch, the data sets.)"""
    cases = test_fix.fix_cases
    toe, tow = float(WEEK_S - 100), 100.0
    sets = [
        replace(s, toe=toe, toc=toe, omega0=s.omega0 + fix.OMEGA_E * (toe - cases.TOW))
        for s in cases.sky(6)
    ]
    cells = [cases.cell(s, tow) for s in sets]
    return cases.epoch(cells, tow, cases.WEEK + 1), [
        DataSet(s, int(toe) - 18, cases.WEEK) for s in sets
    ]


def test_a_fix_across_the_week_s_end(obs):
    epoch, sets = evening()
    held = Store()
    for ds in sets:
        held.load(ds)
    f = solve(FixState(), epoch, held)
    test_fix.right(f)
    assert len(test_fix.prns(f)) == 6 and (f.ms, f.week) == (100_000, test_fix.WEEK + 1)


def test_the_store_s_ionosphere_parameters_reach_the_fix(obs):
    epoch, sets = evening()

    def fixed(alpha=None, beta=None) -> list[float]:
        held = Store()
        for ds in sets:
            held.load(ds)
        if alpha is not None:
            fields = {"page_sv_id": 56}
            fields.update({f"alpha{i}": v for i, v in enumerate(alpha)})
            fields.update({f"beta{i}": v for i, v in enumerate(beta)})
            assert held.block(test_store.block(4, test_store.COUNT + 5, fields)) == 0
            assert held.core.iono() == held.model.iono() is not None
        f = solve(FixState(), epoch, held)
        assert f.status == fix.FIX_OK
        return test_fix.numbers(f)

    none, zeros = fixed(), (0.0, 0.0, 0.0, 0.0)
    assert fixed(zeros, zeros) == none  # a page of zeros is no parameters
    usual = fixed((20 * 2**-30, 0.0, 0.0, 0.0), (45 * 2.0**11, 0.0, 0.0, 0.0))
    assert usual != none
    # an amplitude below zero counts as zero, a period under 72,000 s as that
    flat = fixed((-(2**-30), 0.0, 0.0, 0.0), (45 * 2.0**11, 0.0, 0.0, 0.0))
    short = fixed((20 * 2**-30, 0.0, 0.0, 0.0), (2.0**11, 0.0, 0.0, 0.0))
    assert flat != usual and short != usual and flat != short
    assert fixed(zeros, (2.0**11, 0.0, 0.0, 0.0)) == flat


@pytest.mark.parametrize("height", [12_000.0, -50.0, -150.0])
def test_a_receiver_off_the_ground(obs, height):
    # over 10 km and under -100 m the standard atmosphere gives no delay, and between
    # -100 m and the ellipsoid the delay of height zero
    cases = test_fix.fix_cases
    x = cases.RX * (1.0 + (height - 300.0) / float(np.sqrt(cases.RX @ cases.RX)))
    sets = cases.sky(6)
    held = Store()
    for s in sets:
        held.load(cases.data_set(s))
    f = solve(FixState(), cases.epoch([cases.cell(s, cases.TOW, x=x) for s in sets]), held)
    assert f.status == fix.FIX_OK and test_fix.off(f.position, x) < 1e-5
    assert abs(fix.geodetic(f.position)[2] - height) < 2.0


def held_of(sets) -> Store:
    held = Store()
    for s in sets:
        held.load(test_fix.fix_cases.data_set(s))
    return held


def test_the_limit_of_the_residuals(obs):
    # one pseudorange of six off by more and more: the fix stands up to a limit
    cases = test_fix.fix_cases
    sets, (e,) = cases.CASES["six"]()
    held, statuses = held_of(sets), []
    for d in np.arange(20.0, 30.0, 0.25).tolist():
        off = replace(e.cells[2], pseudorange=e.cells[2].pseudorange + d)
        f = solve(FixState(), replace(e, cells=(*e.cells[:2], off, *e.cells[3:])), held)
        statuses.append(f.status)
    assert sorted(set(statuses)) == [fix.FIX_OK, fix.FIX_RESIDUAL]
    assert statuses == sorted(statuses)


def test_the_limit_of_the_geometry(obs):
    # five satellites in a patch of the sky that is wider and wider
    cases, statuses = test_fix.fix_cases, []
    for spread in np.arange(14.0, 16.01, 0.1).tolist():
        sets, (e,) = cases.bunched(spread)
        statuses.append(solve(FixState(), e, held_of(sets)).status)
    assert sorted(set(statuses)) == [fix.FIX_OK, fix.FIX_GDOP]
    assert statuses == sorted(statuses, reverse=True)


def test_a_receiver_at_rest_with_a_clock_that_keeps_time(obs):
    # the first pass of the velocity is then the last
    cases = test_fix.fix_cases
    sets = cases.sky(6)
    cells = [cases.cell(s, cases.TOW, v=np.zeros(3), drift=0.0) for s in sets]
    f = solve(FixState(), cases.epoch(cells), held_of(sets))
    assert f.status == fix.FIX_OK and test_fix.off(f.position, cases.RX) < 1e-5
    assert max(abs(v) for v in (*f.velocity, f.drift)) < 1e-9


@pytest.mark.filterwarnings("ignore:invalid value:RuntimeWarning")
@pytest.mark.parametrize("bad", [nan, inf])
def test_a_doppler_that_is_no_number_leaves_no_fix(obs, bad):
    cases = test_fix.fix_cases
    sets, (e,) = cases.CASES["six"]()
    cells = (e.cells[0], replace(e.cells[1], doppler=bad), *e.cells[2:])
    test_fix.no_fix(solve(FixState(), replace(e, cells=cells), held_of(sets)), fix.FIX_DIVERGED)


def test_a_clock_with_a_square_term(obs):
    cases = test_fix.fix_cases
    tow = cases.TOW + 7000
    sets = [replace(s, af2=s.prn * 1e-10) for s in cases.sky(8)]
    f = solve(FixState(), cases.epoch([cases.cell(s, tow) for s in sets], tow), held_of(sets))
    test_fix.right(f)
    assert len(test_fix.prns(f)) == 6  # two have set by then


def test_orbits_at_the_edge_of_settling(obs):
    # a data set that says an eccentricity of 0.98: at some mean anomalies the last step
    # of Kepler's equation decides whether there is a satellite
    cases = test_fix.fix_cases
    sets, (e,) = cases.CASES["six"]()
    seen = set()
    for m0 in np.arange(-0.4, 0.4, 0.004).tolist():
        bad = cases.eph(sets[2].prn, sets[2].omega0, m0, e=0.98)
        f = solve(FixState(), e, held_of([*sets[:2], bad, *sets[3:]]))
        seen.add((f.status, len(test_fix.prns(f))))
    assert seen == {(fix.FIX_OK, 5), (fix.FIX_RESIDUAL, 0), (fix.FIX_DIVERGED, 0)}


@pytest.mark.parametrize("latitude", [80.0, -80.0])
def test_a_receiver_far_north_and_far_south(obs, latitude):
    # where the ionosphere's pierce points are at the model's bound of latitude
    cases = test_fix.fix_cases
    lat, lon = np.radians(latitude), np.radians(-100.0)
    n = fix.WGS84_A / np.sqrt(1.0 - fix.WGS84_E2 * np.sin(lat) ** 2)
    x = np.array(
        [
            (n + 300.0) * np.cos(lat) * np.cos(lon),
            (n + 300.0) * np.cos(lat) * np.sin(lon),
            (n * (1.0 - fix.WGS84_E2) + 300.0) * np.sin(lat),
        ]
    )
    up = sorted(
        ((cases.seen(cases.eph(1, o, m), x=x)[1], o, m) for _, _, o, m in cases.CANDIDATES),
        reverse=True,
    )
    up = [u for u in up if u[0] > np.radians(15.0)]
    sets = [cases.eph(3 + 2 * k, o, m) for k, (_, o, m) in enumerate(up[:: len(up) // 8][:8])]
    f = solve(FixState(), cases.epoch([cases.cell(s, cases.TOW, x=x) for s in sets]), held_of(sets))
    assert f.status == fix.FIX_OK and test_fix.off(f.position, x) < 1e-5
    assert len(test_fix.prns(f)) == 8


# The log


def logged(slots: int) -> list[tuple[int, object]]:
    """Records made by hand, some of each type, as (type, the model's value); one epoch has
    `slots` cells."""
    cells = (
        rules.Cell("G", 4, "L1CA", 21_234_567.125, -1234.5, 1500.25, 44.5, 1, 0x21, False),
        rules.Cell("G", 4, "L5", 21_234_568.5, None, 1120.0, 39.0, 0, 0, True),
        rules.Cell("E", 36, "E5A", 2.5e7, 0.0, -3000.0, 51.5, 3, 0xFFFF, True),
    )
    full = tuple(replace(cells[0], prn=k + 1, pseudorange=2e7 + k / 7) for k in range(slots))
    b = test_store.block(4, test_store.COUNT, handmade.PAGE)
    zeros = (0.0, 0.0, 0.0)
    return [
        (obslog.REC_HEADER, obslog.LogHeader(0x001F0500, 24_000_000, 1, 1000, 10)),
        (obslog.REC_HEADER, obslog.LogHeader(0xFEDCBA98, 81_838_000, 5, 100, 0xFF)),
        (obslog.REC_EPOCH, rules.EpochRecord(2**33 + 5, 2**47 + 123, 208_800_000, 2400, cells)),
        (obslog.REC_EPOCH, rules.EpochRecord(1, 2, 3, None, ())),
        (obslog.REC_EPOCH, rules.EpochRecord(7, 8, 604_799_999, 0xFFFE, full)),
        (obslog.REC_BLOCK, (0, b)),
        (obslog.REC_BLOCK, (31, replace(b, prn=32, first_dump=2**40 + 3, d29=1, d30=0))),
        (obslog.REC_BLOCK, (9, replace(b, d29=0, d30=1, bits=1 - b.bits))),
        (
            obslog.REC_FIX,
            fix.Fix(
                208_800_000, 2400, fix.FIX_OK, {"G": 0x15, "E": 0x80000001},
                (-849649.5, -4818602.25, 4078178.125), {"G": 4321.0, "E": 4351.5},
                (3.0, -4.0, 1.5), 87.5,
            ),
        ),
        (obslog.REC_FIX, fix.Fix(5, None, fix.FIX_FEW, {}, zeros, {}, zeros, 0.0)),
        (obslog.REC_FIX, fix.Fix(6, 1, fix.FIX_OK, {"G": 1}, (1.0, 2.0, 3.0), {"G": -0.5}, zeros, -1.0)),
        (obslog.REC_EVENT, (rules.EVT_CLOCK_SET, -1)),
        (obslog.REC_EVENT, (EVT_DATA_SET, 7)),
        (obslog.REC_EVENT, (rules.EVT_TRACK_END, 31)),
    ]  # fmt: skip


def test_a_record_s_frame_is_the_model_s(obs):
    longest = 0
    for kind, content in logged(obs.slots):
        want = obslog.frame(kind, obslog.encode(kind, content))
        assert obslib.frame(obs, kind, content) == want, (kind, content)
        assert obslib.frame(obs, kind, content, room=len(want)) == want
        # a buffer one byte short takes nothing of it
        assert obslib.frame(obs, kind, content, room=len(want) - 1) == b""
        assert obslib.frame(obs, kind, content, room=0) == b""
        longest = max(longest, len(want))
    assert longest == obs.log_max  # the epoch with a cell a slot


def test_an_epoch_with_more_cells_than_slots_has_no_frame(obs):
    cell = rules.Cell("G", 4, "L1CA", 21_234_567.125, -1234.5, 1500.25, 44.5, 1, 0x21, False)
    whole = rules.EpochRecord(1, 2, 3, 4, (cell,) * obs.slots)
    room = 1 << 16
    for count in (obs.slots + 1, 255):
        e = obslib.epoch_c(obs, whole)
        e.count = count
        out = (ctypes.c_uint8 * room)(*([obslib.GUARD] * room))
        assert obs.lib.olog_epoch(out, room, byref(e)) == 0
        assert set(out) == {obslib.GUARD}
    e.count = obs.slots
    assert obs.lib.olog_epoch(out, room, byref(e)) == obs.log_max


def test_what_the_core_writes_of_an_epoch_the_model_would_not(obs):
    # the model's writer refuses a value that is no number and a week of 65,535; the core
    # writes what it is given, and the reader gives the value back and reads no week
    cell = rules.Cell("G", 4, "L1CA", 21_234_567.125, -1234.5, 1500.25, 44.5, 1, 0x21, False)
    room = 1 << 12
    for bad in (nan, inf, -inf):
        for field in ("pseudorange", "phase", "doppler", "cn0"):
            given = rules.EpochRecord(1, 2, 3, 2400, (replace(cell, **{field: bad}),))
            with pytest.raises(ValueError, match="not a number"):
                obslog.encode(obslog.REC_EPOCH, given)
            e = obslib.epoch_c(obs, given)
            out = (ctypes.c_uint8 * room)()
            n = obs.lib.olog_epoch(out, room, byref(e))
            records, text, dropped = obslog.parse(bytes(out[:n]))
            (back,) = obslog.epochs(records)
            assert (text, dropped) == (b"", []) and same_epoch(back, given), (field, bad)
    e = obslib.epoch_c(obs, rules.EpochRecord(1, 2, 3, 2400, (cell,)))
    e.week = 0xFFFF
    with pytest.raises(ValueError, match="week"):
        obslog.encode(obslog.REC_EPOCH, rules.EpochRecord(1, 2, 3, 0xFFFF, (cell,)))
    out = (ctypes.c_uint8 * room)()
    n = obs.lib.olog_epoch(out, room, byref(e))
    (back,) = obslog.epochs(obslog.parse(bytes(out[:n]))[0])
    assert same_epoch(back, rules.EpochRecord(1, 2, 3, None, (cell,)))


def test_the_library_s_sincos_is_its_sin_and_cos():
    # the -O2 build calls sincos where the model takes a sine and a cosine of one angle
    libm = ctypes.CDLL("libm.so.6")
    libm.sin.restype = libm.cos.restype = c_double
    libm.sin.argtypes = libm.cos.argtypes = [c_double]
    libm.sincos.argtypes = [c_double, ctypes.POINTER(c_double), ctypes.POINTER(c_double)]
    libm.sincos.restype = None
    rng = np.random.default_rng(73)
    angles = np.concatenate([
        rng.uniform(-2 * pi, 2 * pi, 60_000),  # an anomaly, a latitude, an inclination
        rng.uniform(-50.0, 50.0, 20_000),  # twice a latitude's argument, a node's angle
        rng.uniform(-1e-3, 1e-3, 10_000),
        rng.uniform(-1e6, 1e6, 10_000),
        [0.0, -0.0, pi, pi / 2, pi / 4, 1e-320, 1e300],
    ])  # fmt: skip
    s, c = c_double(), c_double()
    for x in angles.tolist():
        libm.sincos(x, byref(s), byref(c))
        assert (s.value.hex(), c.value.hex()) == (libm.sin(x).hex(), libm.cos(x).hex()), x


def test_the_crc_is_zlib_s(obs):
    rng = np.random.default_rng(21)
    for n in (0, 1, 2, 3, 4, 5, 8, 255, 256, 4000):
        data = rng.bytes(n)
        assert obs.lib.olog_crc(data, n) == zlib.crc32(data)


NAMES = {
    obslog.REC_HEADER: ("HEADER", obslog.HEADER),
    obslog.REC_EPOCH: ("EPOCH", None),
    obslog.REC_BLOCK: ("BLOCK", obslog.BLOCK),
    obslog.REC_FIX: ("FIX", obslog.FIX),
    obslog.REC_EVENT: ("EVENT", obslog.EVENT),
}


def _field(kind: int, got: bytes, want: bytes) -> str:
    """The first field in which two payloads of one type differ."""
    if len(got) != len(want):
        return f"{len(got)} bytes where {len(want)} are due"
    cells = (len(want) - obslog.EPOCH.itemsize) // obslog.OBSERVATION.itemsize
    dtype = obslog.epoch_dtype(cells) if kind == obslog.REC_EPOCH else NAMES[kind][1]
    g, w = np.frombuffer(got, dtype)[0], np.frombuffer(want, dtype)[0]
    for name in dtype.names:
        if name != "obs":
            if g[name].tobytes() != w[name].tobytes():
                return f"{name} {g[name].tolist()!r} where {w[name].tolist()!r} is due"
            continue
        for i, (x, y) in enumerate(zip(g["obs"], w["obs"], strict=True)):
            for field in obslog.OBSERVATION.names:
                if x[field].tobytes() != y[field].tobytes():
                    return f"cell {i}, {field} {x[field].item()!r} where {y[field].item()!r} is due"
    raise AssertionError("payloads that differ in no field")


def first_difference(got: bytes, want: bytes) -> str | None:
    """Where the log `got` first differs from `want`: the record by its type and its index
    among the records of that type, and the field. None for two logs that are one."""
    if got == want:
        return None
    ours, theirs = obslog.split(got)[0], obslog.split(want)[0]
    seen = Counter()
    for (_, kind, payload), (_, due, payload_due) in zip(ours, theirs, strict=False):
        if kind != due:
            return f"record {sum(seen.values())}: {NAMES[kind][0]} where {NAMES[due][0]} is due"
        if payload != payload_due:
            return f"{NAMES[kind][0]} {seen[kind]}: {_field(kind, payload, payload_due)}"
        seen[kind] += 1
    if len(ours) != len(theirs):
        return f"{len(ours)} records where {len(theirs)} are due"
    return "bytes that are no whole frame"


def test_a_difference_of_two_logs_is_named():
    records = logged(4)
    want = obslog.pack(records)
    assert first_difference(want, want) is None
    at = next(i for i, (kind, _) in enumerate(records) if kind == obslog.REC_EPOCH)
    e = records[at][1]
    cells = (e.cells[0], replace(e.cells[1], doppler=1.0), *e.cells[2:])
    other = [*records[:at], (obslog.REC_EPOCH, replace(e, cells=cells)), *records[at + 1 :]]
    named = first_difference(obslog.pack(other), want)
    assert named.startswith("EPOCH 0: cell 1, doppler") and named.endswith("where 1120.0 is due")
    other = [
        *records[: at + 1],
        (obslog.REC_EPOCH, replace(records[at + 1][1], week=7)),
        *records[at + 2 :],
    ]
    assert first_difference(obslog.pack(other), want).startswith("EPOCH 1: week")
    other = [*records[:-2], (obslog.REC_EVENT, (EVT_DATA_SET, 8)), records[-1]]
    assert first_difference(obslog.pack(other), want).startswith("EVENT 1: slot")
    other = [*records[:at], records[-1], *records[at + 1 :]]
    assert first_difference(obslog.pack(other), want) == f"record {at}: EVENT where EPOCH is due"
    short = obslog.pack(records[:-1])
    assert (
        first_difference(short, want) == f"{len(records) - 1} records where {len(records)} are due"
    )
    assert first_difference(want + b"\xa5", want) == "bytes that are no whole frame"
    longer = (e.cells[0], *e.cells)
    other = [*records[:at], (obslog.REC_EPOCH, replace(e, cells=longer)), *records[at + 1 :]]
    assert "bytes where" in first_difference(obslog.pack(other), want)


_streams = functools.cache(record_sessions.streams_of)


def test_a_session_of_record_with_another_byte_is_refused_by_name(tmp_path, monkeypatch):
    # the files of record are read by their digests: a changed one stops the test that
    # asks for it, with its name
    needs_record()
    for kind, name, read in (("sessions", "parked-1s.session", record_sessions.session_file),
                             ("logs", "parked-1s.log", record_sessions.log_file)):  # fmt: skip
        data = bytearray(read("parked-1s").read_bytes())
        data[100] ^= 1
        changed = tmp_path / "loops" / "record" / kind / name
        changed.parent.mkdir(parents=True)
        changed.write_bytes(data)
    monkeypatch.setenv("PYRX_CAPTURES", str(tmp_path))
    for name, read in (("parked-1s.session", record_sessions.session_file), ("parked-1s.log", record_sessions.log_file)):
        with pytest.raises(ValueError, match=f"{name} is not the listed file"):
            read("parked-1s")


@pytest.mark.parametrize("name", SESSIONS)
def test_every_byte_of_every_session(obs, name):
    needs_record()
    header, sets = session.read(record_sessions.session_file(name))
    warm = test_fix.warm_sets() if header.warm else ()
    got = obslib.run_session(obs, header, sets, _streams(header.set_name), warm)
    want = record_sessions.log_file(name).read_bytes()
    assert got == want, first_difference(got, want)


@functools.cache
def made_session():
    """The parked session with what the sessions of record do not have: a track that is
    told of lost dumps, one of late commits, one whose loop skips no first dump, a slot
    that some sets do not hold, a set that latched a slot one dump before a block of its
    decodes, and three tracks whose loops end without a dump of their own while their
    channels count on: one on more lost dumps than a loop rides through, one on a sum
    past the limit, one on its first dump. And three sets: one whose strobe fell in a
    lost dump of a slot, one that comes twice, and one that names a dump of a slot so far
    back that the slot's carrier words are no longer kept while its state still is. The
    changed tracks' records are the model's loop's on what they are told. (Header, sets,
    streams, the model's log.)"""
    header, sets = session.read(record_sessions.session_file("parked-1s"))
    streams = dict(_streams(header.set_name))
    lost, late, absent, early, plain = 0, 1, 2, 3, len(header.tracks) - 1
    gone, big, never = 4, 13, 17
    under, back = 5, 6  # the slots of the set in a lost dump and of the set that reaches back
    UNDER, TWICE, BACK = 20, 22, 18  # those sets and the one that comes twice

    def again(slot: int, told: np.ndarray, **start) -> None:
        name = header.tracks[slot][0]
        h = replace(streams[name][0], **start)
        args = (h.fs, h.f_if, h.doppler0, h.cn0_0, h.skip_first)
        spec = SIGNALS[h.signal]
        tracker = PilotTracker(spec, h.prn, *args) if spec.pilot else Tracker(*args)
        streams[name] = (h, stream.replay(tracker, told))

    records = streams[header.tracks[lost][0]][1]
    under_way = {s.slots[lost].epoch for s in sets}
    first = next(i for i in range(9000, 9900) if not under_way & set(range(i - 5, i + 10)))
    told = np.concatenate([records[:first], records[first + 3 :]])
    told["lost"][first] = 3
    again(lost, told)
    told = streams[header.tracks[late][0]][1].copy()
    told["late"][[7000, 7001, 15000]] = 1
    again(late, told)
    again(plain, streams[header.tracks[plain][0]][1], skip_first=False)
    # the loops that end: each stream's last record is the end, under the number before
    records = streams[header.tracks[gone][0]][1]
    told = np.concatenate([records[:21_000], records[21_000 + GAP_LIMIT + 1 :][:1]])
    told["lost"][-1] = GAP_LIMIT + 1
    again(gone, told)
    told = streams[header.tracks[big][0]][1][:17_001].copy()
    told["sums"][-1, 2] = SUM_LIMIT + 1
    again(big, told)
    told = streams[header.tracks[never][0]][1][:1].copy()
    told["sums"][-1, 2] = SUM_LIMIT + 1
    again(never, told)
    # three dumps lost, the middle one under way at the set UNDER: a record's epoch is
    # the count its channel latches
    records = streams[header.tracks[under][0]][1]
    i = int(np.flatnonzero(records["epoch"] == sets[UNDER].slots[under].epoch)[0])
    told = np.concatenate([records[: i - 1], records[i + 2 :]])
    told["lost"][i - 1] = 3
    again(under, told)
    # ten dumps lost that end sixteen results before the dump under way at the set
    # before BACK: the state that serves them is the oldest one kept then, and the
    # words of their periods, more than nineteen back, are gone
    records = streams[header.tracks[back][0]][1]
    i = int(np.flatnonzero(records["epoch"] == sets[BACK - 1].slots[back].epoch)[0])
    told = np.concatenate([records[: i - 25], records[i - 15 :]])
    told["lost"][i - 25] = 10
    again(back, told)
    reached = sets[BACK - 1].slots[back].epoch - 20
    for slot, reason in ((gone, ENDED_GAP), (big, ENDED_SUM), (never, ENDED_SUM)):
        ends = streams[header.tracks[slot][0]][1]
        assert ends["ended"][-1] == reason and not ends["ended"][:-1].any()
        assert ends["epoch"][-1] == (ends["epoch"][-2] if len(ends) > 1 else 0)
    # the dump at which the slot's third block decodes, after the clock is set
    h, records = streams[header.tracks[early][0]]
    decoder = nav.Decoder(h.prn)
    blocks = [
        n
        for n, p in enumerate(records["sums"][1:, 2].tolist())
        if decoder.dump(n, p).block is not None
    ]
    decodes = blocks[2]
    k = next(i for i, s in enumerate(sets) if s.slots[early].epoch - 1 >= decodes)
    assert sets[k - 1].slots[early].epoch - 1 < decodes - 1
    made = []
    for i, s in enumerate(sets):
        slots = dict(s.slots)
        if i % 3 == 1:
            del slots[absent]
        if i == k:
            slots[early] = replace(slots[early], epoch=decodes)  # the dump before is under way
        if i == BACK:
            slots[back] = replace(slots[back], epoch=reached)
        made.append(session.LatchSet(s.seq, s.sample, slots))
        if i == TWICE:
            made.append(made[-1])
    assert k not in (UNDER, TWICE, BACK) and absent not in (under, back)
    run = session.run(header, made, streams)
    log = session.log(header, run)
    kinds = Counter(kind for _, kind, _ in obslog.split(log)[0])
    assert kinds[obslog.REC_EPOCH] >= 10 and kinds[obslog.REC_BLOCK] > 20, kinds
    events = [content for kind, content in run if kind == obslog.REC_EVENT]
    ended = [slot for code, slot in events if code == rules.EVT_TRACK_END]
    assert ended == [never, big, gone], ended
    epochs = {content.seq: content for kind, content in run if kind == obslog.REC_EPOCH}
    # the set in the lost dump has its epoch, with the slot's cell from the next result;
    # the one that comes twice has one epoch; the one that reaches back has none
    name = session.parse(header.tracks[under][0])
    lossy = [(c.signal, c.prn) for c in epochs[sets[UNDER].seq].cells if c.lost]
    assert lossy == [name], lossy
    assert not any(c.lost for seq, e in epochs.items() for c in e.cells if seq != sets[UNDER].seq)
    assert events.count((rules.EVT_SEQ_REPEAT, -1)) == 1 and sets[TWICE].seq in epochs
    assert events.count((rules.EVT_SET_LATE, -1)) == 1 and sets[BACK].seq not in epochs
    assert sets[BACK - 1].seq in epochs and sets[BACK + 1].seq in epochs
    return header, made, streams, log


def test_a_session_with_what_the_sessions_of_record_do_not_have(obs):
    needs_record()
    header, sets, streams, want = made_session()
    got = obslib.run_session(obs, header, sets, streams)
    assert got == want, first_difference(got, want)
    assert want != record_sessions.log_file("parked-1s").read_bytes()


def test_a_session_the_core_does_not_take(obs):
    needs_record()
    header, sets = session.read(record_sessions.session_file("parked-1s"))
    streams = _streams(header.set_name)
    with pytest.raises(ValueError, match="a start the core refuses"):
        obslib.run_session(obs, replace(header, fs_den=0), sets, streams)
    with pytest.raises(ValueError, match="a start the core refuses"):
        obslib.run_session(obs, replace(header, tracks=header.tracks * 4), sets, streams)
    # a quarter chip past the code of the first slot the set holds
    slot, m = min(sets[5].slots.items())
    past = replace(sets[5], slots=sets[5].slots | {slot: replace(m, chip_q=2**31)})
    with pytest.raises(ValueError, match="a latch set the receiver does not take"):
        obslib.run_session(obs, header, [*sets[:5], past, *sets[6:]], streams)
    whole = obslib.run_session(obs, header, sets, streams)
    assert obslib.run_session(obs, header, sets, streams, room=len(whole)) == whole
    for short in (len(whole) - 1, len(whole) - 100, 20, 0):
        with pytest.raises(ValueError, match="a log longer than its buffer"):
            obslib.run_session(obs, header, sets, streams, room=short)
