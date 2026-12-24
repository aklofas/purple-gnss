"""A secondary sync whose first ten sums all coast is dropped: pyrx's cases as dumps made by
hand, the events of every result worked out.

The pilot's secondary code runs from epoch index 1472 (indices from zero, as a result's
`sync_origin` counts; the dump of index k is the loop's epoch k + 1), while the first
search, on the dump of index 1499, tests the alignment that starts at 1480. The code and
itself eight chips on agree in twelve chips of twenty. Where the prompts of the other eight
are a tenth of the size, the wrong alignment passes the search's ratio; once the prompts
are of one size again its coherent sums cancel to a fifth of their size or less.
"""

from math import cos, pi, sin

import pytest
import scripted
from pyrx.signalspec import SIGNALS
from pyrx.tracking import B_PLL, COAST_COHERENCE, SEC_SYNC_RATIO, SYNC_CONFIRM_SUMS, T_PILOT_COH

from fpgamodel.channel import Dump
from fpgamodel.loop import (
    EV_COAST,
    EV_GAP,
    EV_SUM,
    EV_SYMBOL,
    EV_SYNC,
    EV_SYNC_DROPPED,
    EV_WINDOW,
    PilotTracker,
)

L5 = SIGNALS["L5"]
NH20 = [int(c) for c in L5.secondary(1)]
TRUE_ORIGIN, WRONG_ORIGIN = 1472, 1480
FS = 24e6
W = B_PLL / 0.7845
SIZE = 1000


def _wrong_first(k: int, unequal=((1400, 1500),)) -> int:
    """The in-phase prompt of the dump of index `k`: the code from TRUE_ORIGIN, at a tenth
    of its size during the spans of `unequal` where it differs from the code from
    WRONG_ORIGIN."""
    chip = NH20[(k - TRUE_ORIGIN) % 20]
    weak = chip != NH20[(k - WRONG_ORIGIN) % 20] and any(a <= k < b for a, b in unequal)
    return chip * (SIZE // 10 if weak else SIZE)


def _dump(k: int, ip: int, qp: int = 0) -> Dump:
    return Dump(k + 1, 500, 0, ip, qp, 500, 0, 0)


def _run(prompt, n=3000, lost=None) -> list:
    """The results, by dump index, of an L5 loop whose prompt of index k is `prompt(k)`: an
    integer, or the two parts. `lost` is an index whose dump never comes."""
    loop = PilotTracker(L5, 1, FS, 0.0, 0.0)
    results = {}
    for k in range(n):
        if k == lost:
            continue
        z = prompt(k)
        parts = z if isinstance(z, tuple) else (z, 0)
        results[k] = loop.update(_dump(k, *parts), 1 if k - 1 == lost else 0)
    return results


def _with(results, event) -> list[int]:
    return [k for k, r in results.items() if r.events & event]


def test_the_wrong_alignment_of_these_cases_passes_the_search_and_then_cancels():
    assert sum(a == b for a, b in zip(NH20, NH20[-8:] + NH20[:-8])) == 12
    last = [_wrong_first(k) for k in range(1480, 1500)]
    match = abs(sum(c * x for c, x in zip(NH20, last))) / 20
    assert match >= SEC_SYNC_RATIO * sum(abs(x) for x in last) / 20
    equal = [_wrong_first(k) for k in range(1500, 1520)]
    total = sum(c * x for c, x in zip(NH20, equal))
    assert total * total < COAST_COHERENCE * 20 * sum(x * x for x in equal)
    assert SYNC_CONFIRM_SUMS == 10


def test_a_sync_whose_first_ten_sums_all_coast_is_dropped():
    r = _run(_wrong_first)
    # the wrong sync at index 1499, ten sums that all coast, and the drop with the tenth
    assert _with(r, EV_SYNC) == [1499, 1711]
    assert (r[1499].sync_origin, r[1499].sync_polarity) == (WRONG_ORIGIN, 1)
    assert _with(r, EV_COAST) == [*range(1519, 1700, 20)]
    assert _with(r, EV_SYNC_DROPPED) == [1699]
    assert r[1699].events & (EV_SUM | EV_COAST | EV_SYNC_DROPPED | EV_SYNC) == EV_SUM | EV_COAST | EV_SYNC_DROPPED
    # with the drop the sync is forgotten and the loop has not coasted
    assert all(r[k].coasting for k in range(1519, 1699))
    assert (r[1699].sync_origin, r[1699].sync_polarity, r[1699].coasting) == (0, 0, False)
    # the loop is on single prompts again until the code is taken where it is, at the first
    # dump that ends a period of it
    assert all(r[k].phase_valid for k in range(1700, 1712))
    assert (r[1711].sync_origin, r[1711].sync_polarity) == (1692, 1)
    assert (r[1711].sync_origin - TRUE_ORIGIN) % 20 == 0
    # and then on sums counted from the new sync, all taken
    assert _with(r, EV_SUM) == [*range(1519, 1700, 20), *range(1731, 3000, 20)]
    assert [k for k in range(1712, 3000) if r[k].phase_valid] == [*range(1731, 3000, 20)]
    assert not r[2999].ended and [r[k].phase_lock for k in (999, 1999, 2999)] == [1.0, 1.0, 1.0]
    assert r[2999].doppler == 0.0  # nothing moved the loop


def test_a_reader_that_honors_the_drop_counts_no_symbol_of_the_dropped_sync():
    r = _run(_wrong_first)
    # symbols end every ten epochs from the wrong sync on, the last with the drop itself,
    # and are void with it
    assert _with(r, EV_SYMBOL)[:20] == [*range(1509, 1700, 10)]
    assert r[1699].events & EV_SYMBOL and r[1699].events & EV_SYNC_DROPPED
    kept = []
    for k, x in r.items():
        if x.events & EV_SYNC:
            since = len(kept)
        if x.events & EV_SYMBOL:
            kept.append(k)
        if x.events & EV_SYNC_DROPPED:
            del kept[since:]
    # what is left counts from the sync that stands, as pyrx's symbols do
    assert kept == [*range(1721, 3000, 10)] and len(kept) == (3000 - 1712) // 10


def test_a_drop_clears_the_coast_state():
    # the first sum after the new sync stands 0.02 cycle off. A loop that still remembered
    # the ten coasted sums would treat it as the first sum after a coast and move the
    # Doppler by its proportional term alone; it is a first sum, and takes the whole update
    def prompt(k):
        z = _wrong_first(k)
        if k < 1712:
            return z
        return round(z * cos(2 * pi * 0.02)), round(z * sin(2 * pi * 0.02))

    r = _run(prompt)
    assert _with(r, EV_SYNC) == [1499, 1711]
    assert r[1730].doppler == 0.0  # nothing has moved the loop until then
    e, dt = r[1731].phase_error, T_PILOT_COH
    assert r[1731].phase_valid and e == pytest.approx(0.02, rel=5e-3)  # of rounded sums
    whole = 2.4 * W * e + 1.1 * W * W * e * dt + (W**3 * e * dt) * dt
    assert r[1731].doppler == pytest.approx(whole, rel=1e-12)
    assert whole > 1.05 * 2.4 * W * e


def test_the_search_does_not_run_on_the_epoch_of_a_drop():
    # the dump that completes the tenth sum of a sync is the one at which that very
    # alignment ends a period of the code again. Here its last twenty prompts pass the
    # search once more (their in-phase parts are unequal again) and still coast as a sum
    # (they carry more power on the other axis, where it cancels): the sync is dropped,
    # and not taken again on the spot
    def prompt(k):
        z = _wrong_first(k, unequal=((1400, 1500), (1680, 1700)))
        if 1680 <= k < 1700:
            return z, 1100 * NH20[(k - WRONG_ORIGIN) % 20] * (1 if k % 2 else -1)
        return z

    r = _run(prompt)
    assert _with(r, EV_COAST)[:10] == [*range(1519, 1700, 20)]
    assert _with(r, EV_SYNC_DROPPED) == [1699] and _with(r, EV_SYNC) == [1499, 1711]
    assert r[1711].sync_origin == 1692


def test_a_second_wrong_sync_is_dropped_as_the_first():
    # after the drop the same wrong alignment passes the search again, the prompts being
    # unequal once more (and the true alignment's first window holding a prompt without an
    # in-phase part): the ten sums are counted afresh from each sync
    def prompt(k):
        return 0 if k == 1695 else _wrong_first(k, unequal=((1400, 1500), (1700, 1720)))

    r = _run(prompt)
    assert _with(r, EV_SYNC) == [1499, 1719, 1931]
    assert _with(r, EV_COAST) == [*range(1519, 1700, 20), *range(1739, 1920, 20)]
    assert _with(r, EV_SYNC_DROPPED) == [1699, 1919]
    assert (r[1931].sync_origin, r[1931].sync_polarity) == (1912, 1)


def test_a_weak_correct_sync_is_kept():
    # the right alignment, whose sums do not add up for nine sums after the sync (a sign
    # that turns every epoch) and do from the tenth: nine coasted sums of ten are no drop
    def prompt(k):
        chip = NH20[(k - WRONG_ORIGIN) % 20] * SIZE
        return chip * (-1 if 1500 <= k < 1680 and k % 2 else 1)

    r = _run(prompt)
    assert _with(r, EV_SYNC) == [1499] and _with(r, EV_SYNC_DROPPED) == []
    assert _with(r, EV_COAST) == [*range(1519, 1680, 20)] and r[1699].phase_valid
    assert (r[2999].sync_origin, r[2999].sync_polarity) == (WRONG_ORIGIN, 1)


def test_an_outage_after_the_tenth_sum_coasts_as_before():
    # ten sums taken, then nothing for 0.4 s: every sum of the outage coasts and the sync
    # stands; only the first ten sums after a sync are counted
    def prompt(k):
        return 0 if 1700 <= k < 2100 else NH20[(k - WRONG_ORIGIN) % 20] * SIZE

    r = _run(prompt)
    assert _with(r, EV_SYNC) == [1499] and _with(r, EV_SYNC_DROPPED) == []
    assert _with(r, EV_COAST) == [*range(1719, 2100, 20)] and not r[2999].ended


@pytest.mark.parametrize(
    ("unequal", "coasted"),
    [
        (((1400, 10**9),), []),  # unequal for good: every sum adds up on the wrong alignment
        (((1400, 1500), (1690, 1790)), [*range(1519, 1680, 20), *range(1799, 3000, 20)]),
    ],
)
def test_a_wrong_sync_with_one_taken_sum_stands(unequal, coasted):
    # what the rule leaves: a wrong alignment one of whose first ten sums is taken, here
    # the tenth, is kept for the track
    r = _run(lambda k: _wrong_first(k, unequal))
    assert _with(r, EV_SYNC) == [1499] and _with(r, EV_SYNC_DROPPED) == []
    assert r[2999].sync_origin == WRONG_ORIGIN and (WRONG_ORIGIN - TRUE_ORIGIN) % 20 != 0
    assert _with(r, EV_COAST) == coasted and not r[2999].ended


def test_the_lock_window_goes_on_across_a_drop():
    # the window of the dumps 1000 to 1999 takes the single prompts to the wrong sync, its
    # ten coasted sums, the single prompts after the drop to the new sync, and that sync's
    # sums: one window, closed once, on what it was formed from
    def prompt(k):  # a third of the prompt on the other axis, so that the value says what it took
        return _wrong_first(k), _wrong_first(k) // 3

    r = _run(prompt)
    assert _with(r, EV_SYNC) == [1499, 1711] and _with(r, EV_SYNC_DROPPED) == [1699]
    assert _with(r, EV_WINDOW) == [999, 1999, 2999]

    def prompts(first, last):  # of the dumps first..last: (sum of I^2 - Q^2, of I^2 + Q^2)
        d = p = 0
        for k in range(first, last + 1):
            i, q = prompt(k)
            d, p = d + i * i - q * q, p + i * i + q * q
        return d, p

    def sums(ends, origin):  # the same of the 20 ms sums that end at the dumps `ends`
        d = p = 0
        for end in ends:
            i = q = 0
            for k in range(end - 19, end + 1):
                chip = NH20[(k - origin) % 20]
                i, q = i + chip * prompt(k)[0], q + chip * prompt(k)[1]
            d, p = d + i * i - q * q, p + i * i + q * q
        return d, p

    parts = [
        prompts(1000, 1499),
        sums(range(1519, 1700, 20), WRONG_ORIGIN),
        prompts(1700, 1711),
        sums(range(1731, 2000, 20), 1692),
    ]
    want = sum(d for d, _ in parts) / sum(p for _, p in parts)
    assert r[1999].lock_valid and r[1999].phase_lock == want
    assert want == pytest.approx(0.8, abs=1e-3)  # cos 2φ of a prompt a third off its axis
    # and left out, any of the four would show
    for n in range(4):
        rest = parts[:n] + parts[n + 1 :]
        assert sum(d for d, _ in rest) / sum(p for _, p in rest) != want


def test_a_sum_lost_to_a_gap_is_not_one_of_the_ten():
    # a dump lost of the fourth sum after the wrong sync: that sum is none, the tenth sum
    # is the one a period later, and the drop comes with it. The ring has its 100 prompts
    # in a row again by then, and the code is taken at the next dump that ends a period
    r = _run(_wrong_first, lost=1570)
    assert _with(r, EV_GAP) == [1571]
    assert _with(r, EV_COAST) == [1519, 1539, 1559, *range(1599, 1720, 20)]
    assert _with(r, EV_SYNC_DROPPED) == [1719]
    assert _with(r, EV_SYNC) == [1499, 1731] and r[1731].sync_origin == 1712


def test_a_seeded_loop_s_sync_is_not_on_trial():
    # a loop that takes over a synced track holds a sync that stood: ten coasted sums in
    # a row are an outage, not a drop
    from pyrx.tracking import CarrierLoop

    from fpgamodel.loop import PilotSeed

    seed = PilotSeed(4000, 0.0, 45.0, 1480, 1, CarrierLoop(), 0j, 0.0, 0, 0.0, 0.0, 0.0)
    loop = PilotTracker(L5, 1, FS, 0.0, seed=seed)
    results = [loop.update(d) for d in scripted.tone(400, size=0, first=4001)]
    assert sum(bool(r.events & EV_COAST) for r in results) == 20
    assert not any(r.events & EV_SYNC_DROPPED for r in results) and results[-1].sync_polarity == 1
