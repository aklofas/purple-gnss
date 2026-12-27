"""A running receiver's rules in the core, built for the host, against the model.

The navigation data decode and the data set store are the model's (`fpgamodel.nav`,
`fpgamodel.store`) in C. The model's own cases on prompts and blocks made by hand run here
once more with the core beside the model: every dump, block and question goes to both,
each answer of the core's must be the model's in every field, a double by its bits, and
the case's own assertions are then made of what the core gave. The reference tracks'
prompts likewise, as integers. Two builds are held to it, as the loops' are: the one that
does not optimize and the one with -O2; a third, built under the sanitizers, runs this
file once more (`test_sanitized.py`).
"""

import ctypes
import os
from dataclasses import replace
from math import inf, pi
from pathlib import Path

import baseline
import handmade
import numpy as np
import pytest
import test_nav
import test_store
from conftest import capture_file, skip_or_fail
from pyrx import lnav
from pyrx.gpstime import WEEK_S

import obslib
from fpgamodel import nav, store
from fpgamodel.loop import GAP_LIMIT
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
NAV_BYTES = 8200  # sizeof(struct nav)
STORE_BYTES = 20808  # sizeof(struct eph_store)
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


@pytest.fixture(autouse=True, params=BUILDS)
def obs(request, monkeypatch) -> obslib.Obs:
    """A build of the core, and the model's cases given the pairs above in place of the
    model's classes."""
    if request.param not in _libraries:
        _libraries[request.param] = obslib.Obs(request.param)
    library = _libraries[request.param]
    monkeypatch.setattr(Decoder, "obs", library, raising=False)
    monkeypatch.setattr(Store, "obs", library, raising=False)
    monkeypatch.setattr(test_nav, "Decoder", Decoder)
    monkeypatch.setattr(test_store, "Store", Store)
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
globals().update(DECODE_CASES | STORE_CASES)


def test_the_model_s_cases_are_run():
    # by number, so that a case renamed or marked in the model's files is missed here
    assert len(DECODE_CASES) == 30 and len(STORE_CASES) == 22
    assert not set(DECODE_CASES) & set(STORE_CASES)
    # and a case run from here goes through the core: its dumps and its blocks are counted
    dumps, sets = Decoder.taken, Store.compared
    DECODE_CASES["test_the_decode_a_block_is_what_pyrx_decodes"]()
    STORE_CASES["test_the_store_three_blocks_of_one_issue_make_a_set"]()
    assert Decoder.taken > dumps + 10_000 and Store.compared >= sets + 3


# The structures


def test_the_sizes_of_the_structures(obs):
    sizes = obs.sizes()
    print(sizes)
    assert sizes["nav"] == NAV_BYTES and sizes["eph_store"] == STORE_BYTES
    for name, mirror in obslib.MIRRORS.items():
        assert sizes[name] == ctypes.sizeof(mirror), name


# The decode


def test_a_dump_that_is_not_after_the_last_is_not_taken(obs):
    # the model refuses it; the core, which has no one to tell, leaves its state as it is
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
    # and the next dump in order is taken as the model takes it
    model = nav.Decoder(4)
    for n, p in enumerate(prompts.tolist()):
        model.dump(n, p)
    assert same_step(dec.dump(len(prompts), 1000), model.dump(len(prompts), 1000))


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


def frozen(name: str):
    captures = os.environ.get("PYRX_CAPTURES")
    if not captures:
        skip_or_fail("PYRX_CAPTURES not set")
    path = capture_file(Path(captures), f"{FROZEN}/tracks/{name}.track")
    return baseline.to_track(baseline.read(path))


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


def test_a_satellite_the_store_has_no_place_for(obs):
    # the model keeps any; the core has a place for the PRNs of the two systems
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
