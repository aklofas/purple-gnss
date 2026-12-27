"""The arithmetic between a latch and an observation (`fpgamodel.obs`): counters extended
by their differences, the code as a time, the receiver clock, the pseudorange in integers,
and the carrier's whole turns counted between strobes from the step words."""

from bisect import bisect_right
from fractions import Fraction

import freeze_set
import numpy as np
import pytest
from conftest import capture_file
from pyrx.gpstime import C_LIGHT

from fpgamodel import stream
from fpgamodel.channel import Measurement, nco_step
from fpgamodel.obs import (
    M_PER_MS,
    TURN_LIMIT,
    Clock,
    Extender,
    Turns,
    code_time,
    code_units,
    pseudorange,
)

RECORD = "loops/record"
U1, U5 = code_units("L1CA"), code_units("L5")


# Counters


@pytest.mark.parametrize("bits", [32, 48])
def test_a_counter_goes_on_past_its_end(bits):
    x = Extender(bits)
    top = 1 << bits
    assert [x.take(w) for w in (top - 3, top - 1, 0, 2, top - 1, 5)] == [
        top - 3, top - 1, top, top + 2, top - 1, top + 5,
    ]  # fmt: skip
    at = top + 5
    for _ in range(7):  # three turns in steps of one less than half the range
        at += top // 2 - 1
        assert x.take(at % top) == at


def test_a_step_back_of_half_the_range_or_less_is_a_step_back():
    x = Extender(32)
    assert x.take(2**31 + 10) == 2**31 + 10
    assert x.take(10) == 10  # exactly half the range back
    assert x.take(2**31 + 9) == 2**31 + 9
    assert x.take(8) == 2**32 + 8  # one more than half: the counter went on
    assert x.take(2**32 - 1) == 2**32 - 1  # back by nine
    y = Extender(32)
    assert y.take(5) == 5 and y.take(3) == 3  # never below the first turn's zero by a wrap


# The code


def test_the_code_as_a_count_and_a_part_of_a_period():
    assert U1 == 4 * 1023 * 2**32 and U5 == 4 * 10230 * 2**32 and code_units("E5A") == U5
    latch = Measurement(carr_phase=1, code_frac=2**31, chip_q=4091, epoch=77, sample=5)
    assert code_time("L1CA", latch) == (77, 4091 * 2**32 + 2**31)
    assert code_time("L5", latch) == (77, 4091 * 2**32 + 2**31)
    # the quarter chips of a period are 0 to its last one
    first = {"carr_phase": 0, "code_frac": 7, "epoch": 3, "sample": 0}
    assert code_time("L1CA", Measurement(chip_q=0, **first)) == (3, 7)
    assert code_time("L5", Measurement(chip_q=40_919, **first)) == (3, 40_919 * 2**32 + 7)
    for signal, chip_q in (("L1CA", 4_092), ("L5", 40_920), ("L1CA", -1)):
        with pytest.raises(ValueError, match="no quarter chip"):
            code_time(signal, Measurement(chip_q=chip_q, **first))


# The clock


def test_the_clock_counts_samples_at_the_nominal_rate():
    c = Clock(ms=518_400_000, sample=7_000_011, fs_num=24_000_000, fs_den=1)
    assert c.p == 24_000
    assert c.at(7_000_011) == (518_400_000, 0)
    assert c.at(7_000_011 + 24_000 * 1000) == (518_401_000, 0)
    assert c.at(7_000_011 + 24_001) == (518_400_001, 1)
    assert c.at(7_000_010) == (518_399_999, 23_999)  # before the anchor: no negative part
    assert c.ms_at(7_000_011 + 12_000) == Fraction(1_036_800_001, 2)
    c = Clock(ms=5, sample=0, fs_num=38_400_000, fs_den=1)
    assert c.p == 38_400 and c.at(38_400 * 7 + 3) == (12, 3)
    c = Clock(ms=0, sample=0, fs_num=16_368_000, fs_den=1)
    assert c.p == 16_368 and c.at(16_368 * 3) == (3, 0)


def test_a_rate_that_is_no_whole_number_of_samples_a_millisecond_keeps_its_ratio():
    c = Clock(ms=0, sample=0, fs_num=16_367_600, fs_den=1)  # 16,367.6 samples a millisecond
    assert c.p == 81_838
    assert c.at(81_838) == (5, 0) and c.at(16_368) == (1, 2)
    assert c.ms_at(16_368) == Fraction(16_368 * 5, 81_838)
    # a hertz over 24 MHz: the first whole millisecond of samples is a second on
    c = Clock(ms=0, sample=0, fs_num=24_000_001, fs_den=1)
    assert c.p == 24_000_001 and c.at(24_000_001) == (1000, 0)
    assert c.at(24_000) == (0, 24_000_000)


# The pseudorange


def test_a_millisecond_of_light():
    assert M_PER_MS == C_LIGHT / 1000 == 299_792.458


@pytest.mark.parametrize("p, units", [(24_000, U1), (24_000, U5), (38_400, U1), (38_400, U5)])
def test_the_pseudorange_is_the_exact_rational(p, units):
    rng = np.random.default_rng(p + units % 1000)
    worst = 0.0
    for _ in range(200):
        w, rem, code = (
            int(rng.integers(60, 131)),
            int(rng.integers(0, p)),
            int(rng.integers(0, units)),
        )
        got = pseudorange(w, rem, p, code, units)
        exact = (w + Fraction(rem, p) - Fraction(code, units)) * Fraction(299_792_458, 1000)
        worst = max(worst, abs(Fraction(got) - exact) / Fraction(np.spacing(got)))
        # the same bits from 64-bit integers: nothing overflows
        with np.errstate(over="raise"):
            num = np.int64(rem) * np.int64(units) - np.int64(code) * np.int64(p)
            den = np.int64(p) * np.int64(units)
        assert int(num) == rem * units - code * p and int(den) == p * units
        assert (w + float(num) / float(den)) * M_PER_MS == got
    assert worst <= 2.0


def test_the_pseudorange_at_the_ends_of_its_inputs():
    # the largest products the integers hold: a remainder and a code phase at their tops
    p, units = 38_400, U5
    for w, rem, code in ((130, p - 1, 0), (130, 0, units - 1), (-130, p - 1, units - 1)):
        with np.errstate(over="raise"):
            num = np.int64(rem) * np.int64(units) - np.int64(code) * np.int64(p)
        got = pseudorange(w, rem, p, code, units)
        exact = (w + Fraction(rem, p) - Fraction(code, units)) * Fraction(299_792_458, 1000)
        assert int(num) == rem * units - code * p
        assert abs(Fraction(got) - exact) <= 2 * Fraction(np.spacing(abs(got)))
    assert pseudorange(68, 0, 24_000, 0, U1) == 68 * M_PER_MS
    assert pseudorange(68, 12_000, 24_000, U1 // 2, U1) == 68 * M_PER_MS


# The carrier's turns


def signed(word: int) -> int:
    return word - 2**32 if word >= 2**31 else word


def nco_phase(words, bounds, s: int) -> int:
    """The carrier NCO's phase before sample `s`, turns and all, in 2^-32 cycle: `words[r]`
    is in force over the samples `bounds[r]` to `bounds[r + 1]`."""
    r = bisect_right(bounds, s) - 1
    whole = sum(signed(w) * (bounds[i + 1] - bounds[i]) for i, w in enumerate(words[:r]))
    return whole + signed(words[r]) * (s - bounds[r])


class Bench:
    """A carrier NCO run by the words of a loop's results, with periods of `length` samples
    (a list, or one number for all): the word of dump j's result is in force from the
    period of dump j + `lag`."""

    def __init__(self, carr0, results, length, lag=2, glitch=None):
        n = len(results)
        lengths = [length] * n if isinstance(length, int) else list(length)
        self.bounds = [0]
        for x in lengths:
            self.bounds.append(self.bounds[-1] + x)
        self.results = results
        self.words = [carr0] * lag + list(results[: n - lag])
        if glitch is not None:
            self.words[glitch[0]] = (self.words[glitch[0]] + glitch[1]) % 2**32

    def strobe(self, turns: Turns, s: int, fed: list, late: int = 0):
        """`turns` at sample `s`, fed the results of every dump that ended before it and
        `late` more; `fed` holds the count fed so far."""
        n = bisect_right(self.bounds, s) - 1
        for j in range(fed[0], n + late):
            turns.word(j, self.results[j])
        fed[0] = max(fed[0], n + late)
        f = (s - self.bounds[n]) / (self.bounds[n + 1] - self.bounds[n])
        phase = nco_phase(self.words, self.bounds, s)
        return turns.at(n, f, phase % 2**32, s), phase


def drifting(n: int, f0: float, fs: float, seed: int = 2, step_hz: float = 30.0) -> list[int]:
    """`n` step words of a loop that follows a slow drift with noise of `step_hz` a dump."""
    rng = np.random.default_rng(seed)
    f = f0 + np.linspace(0.0, 40.0, n) + rng.uniform(-step_hz, step_hz, n)
    return [nco_step(float(x), fs) for x in f]


@pytest.mark.parametrize("fs, f_if, num, den", [(24e6, 6e6, 1, 4), (38.4e6, 0.0, 0, 1)])
@pytest.mark.parametrize("doppler", [2500.0, -3100.0])
def test_the_turns_are_the_exact_sum_of_the_words(fs, f_if, num, den, doppler):
    # at zero IF a negative Doppler is a word of 2^31 and more: it counts down
    p = round(fs / 1000)
    rng = np.random.default_rng(1)
    results = drifting(3000, f_if + doppler, fs)
    assert (results[0] >= 2**31) == (f_if + doppler < 0)
    bench = Bench(
        nco_step(f_if + doppler, fs), results, [p + int(x) for x in rng.integers(-2, 3, 3000)]
    )
    turns, fed = Turns(nco_step(f_if + doppler, fs), num, den), [0]
    first = None
    for s in range(5 * p + 777, 2900 * p, 100 * p + 13):
        (adr, residual), phase = bench.strobe(turns, s, fed)
        exact = Fraction(phase, 2**32) - Fraction(s * num, den)
        if first is None:
            first = exact - Fraction(adr)
            assert abs(adr) < 1.0 and residual == 0.0  # no turns yet: a part of a cycle
        assert abs(float(Fraction(adr) + first - exact)) < 1e-9
        assert abs(residual) < 1e-3
    assert abs(adr) > 150 and (adr > 0) == (doppler > 0)  # 0.29 s of the Doppler alone
    assert abs(float(first - round(first))) < 1e-9  # whole turns before the first strobe


def test_two_strobes_in_one_period_and_many_periods_apart():
    p = 24_000
    results = drifting(2500, 6e6 + 1800.0, 24e6)
    bench = Bench(results[0], results, p)
    turns, fed = Turns(results[0], 1, 4), [0]
    at = (10 * p + 100, 10 * p + 9000, 2400 * p + 5)
    out = [bench.strobe(turns, s, fed) for s in at]
    for i in (1, 2):
        (adr, residual), phase = out[i]
        want = Fraction(phase - out[0][1], 2**32) - Fraction(at[i] - at[0], 4)
        assert abs(float(Fraction(adr) - Fraction(out[0][0][0]) - want)) < 1e-9
        assert abs(residual) < 1e-3


def test_the_first_periods_and_those_after_lost_dumps_keep_the_word_before():
    # words that step by 100 Hz a dump: one taken a period early or late is a tenth of a
    # turn. The dumps 100 to 102 are lost, so the periods 102 to 104 run on dump 99's word
    p = 24_000
    results = [nco_step(6e6 + 100.0 * j, 24e6) for j in range(300)]
    carr0 = nco_step(6e6 - 700.0, 24e6)
    bench = Bench(carr0, results, p)
    for period in (102, 103, 104):
        bench.words[period] = results[99]
    turns = Turns(carr0, 1, 4)
    fed, first = 0, None
    for s in (
        p // 2,
        p + p // 2,
        2 * p + p // 2,
        101 * p + 5,
        103 * p + 9_000,
        104 * p + 9_000,
        107 * p,
    ):
        n = s // p
        if n == 103:  # the last word is dump 99's: nothing says yet that dumps were lost
            with pytest.raises(ValueError, match="has not come"):
                turns.at(n, 0.5, 0, s)
        for j in range(fed, n + 1):
            if j not in (100, 101, 102):
                turns.word(j, results[j])
        fed = n + 1
        adr, residual = turns.at(n, s % p / p, nco_phase(bench.words, bench.bounds, s) % 2**32, s)
        exact = Fraction(nco_phase(bench.words, bench.bounds, s), 2**32) - Fraction(s, 4)
        first = exact - Fraction(adr) if first is None else first
        assert abs(float(Fraction(adr) + first - exact)) < 1e-9
        assert abs(residual) < 1e-6, s


def test_a_set_that_comes_late_reads_the_words_of_its_own_period():
    p = 24_000
    results = drifting(400, 6e6 - 900.0, 24e6)
    bench = Bench(results[0], results, p)
    on_time, late = Turns(results[0], 1, 4), Turns(results[0], 1, 4)
    fed_a, fed_b = [0], [0]
    for s in range(50 * p + 31, 380 * p, 50 * p):
        a, _ = bench.strobe(on_time, s, fed_a)
        b, _ = bench.strobe(late, s, fed_b, late=15)
        assert a == b
    with pytest.raises(KeyError):
        late.at(100, 0.5, 0, 100 * p + 12_000)  # long gone


def test_every_word_a_dump_late_is_seen_as_a_small_residual():
    # the channel took every word a period later than the rule says: the count of turns
    # stands and the residual shows a part of a cycle
    p = 24_000
    results = drifting(3000, 6e6 + 2500.0, 24e6)
    bench = Bench(results[0], results, p, lag=3)
    turns, fed = Turns(results[0], 1, 4), [0]
    first, worst = None, 0.0
    for s in range(5 * p + 777, 2900 * p, 100 * p):
        (adr, residual), phase = bench.strobe(turns, s, fed)
        exact = Fraction(phase, 2**32) - Fraction(s, 4)
        first = exact - Fraction(adr) if first is None else first
        assert abs(float(Fraction(adr) + first - exact)) < 1e-9
        worst = max(worst, abs(residual))
    assert 1e-3 < worst < 0.1 < TURN_LIMIT


def test_a_word_the_channel_did_not_take_as_given():
    # one period ran on a word 2^25 away from the one the results name. At 24 MHz that is
    # 187.5 turns: half a cycle of residual, past the limit. At 38.4 MHz it is 300 turns
    # to the sample: the latched phases are those of the true words, the residual is
    # nothing and the count is 300 off, which is why a late commit is a cause of its own
    for fs, p, off, seen in ((24e6, 24_000, 187.5, True), (38.4e6, 38_400, 300.0, False)):
        results = [nco_step(4.0e6 + 1000.0, fs)] * 600
        assert 2**25 * p / 2**32 == off
        bench = Bench(results[0], results, p, glitch=(350, 2**25))
        turns, fed = Turns(results[0], 0, 1), [0]
        (a0, _), ph0 = bench.strobe(turns, 300 * p + 5, fed)
        (a1, residual), ph1 = bench.strobe(turns, 400 * p + 5, fed)
        assert (abs(residual) > TURN_LIMIT) == seen
        error = (a1 - a0) - (ph1 - ph0) / 2**32
        assert abs(abs(error) - (187.0 if seen else 300.0)) < 1.01


def test_an_if_that_is_no_ratio_of_integers_is_refused():
    with pytest.raises(ValueError, match="ratio"):
        Turns(0, 1, 0)
    with pytest.raises(ValueError, match="ratio"):
        Turns(0, 5, 4)  # an IF over the sample rate
    for num in (4, -1):  # the sample rate itself, and a ratio below zero
        with pytest.raises(ValueError, match="ratio"):
            Turns(0, num, 4)


def test_words_come_in_order():
    turns = Turns(1000, 0, 1)
    turns.word(0, 1000)
    turns.word(3, 1000)  # dumps 1 and 2 were lost: their periods ran on the word before
    with pytest.raises(ValueError, match="in order"):
        turns.word(3, 1000)
    assert turns.at(4, 0.0, 4 * 24_000 * 1000 % 2**32, 4 * 24_000)[1] == 0.0


def test_the_periods_whose_words_are_kept():
    p = 24_000
    turns = Turns(1000, 0, 1)
    with pytest.raises(ValueError, match="has not come"):
        turns.at(0, 0.0, 0, 0)  # before any result the word of no period is known
    with pytest.raises(KeyError):
        turns.at(-1, 0.0, 0, 0)  # and no period is before the first
    for j in range(41):
        turns.word(j, 1000)
    # the word of dump 40 is in force from period 42 on: the periods 24 to 42 are kept
    with pytest.raises(ValueError, match="has not come"):
        turns.at(43, 0.0, 0, 43 * p)
    with pytest.raises(KeyError):
        turns.at(23, 0.0, 0, 23 * p)
    assert turns.at(24, 0.0, 24 * p * 1000 % 2**32, 24 * p)[1] == 0.0
    assert turns.at(42, 0.0, 42 * p * 1000 % 2**32, 42 * p)[1] == 0.0
    with pytest.raises(ValueError, match="of dump 39 after that of dump 40: in order"):
        turns.word(39, 1000)


def test_a_word_of_half_the_range_is_a_frequency_below_zero():
    # half a turn a sample leaves the same phases either way: the count goes down
    p = 24_000
    turns = Turns(2**31, 0, 1)
    for j in range(8):
        turns.word(j, 2**31)
    assert turns.at(2, 0.0, 0, 2 * p) == (0.0, 0.0)
    assert turns.at(5, 0.5, 0, 5 * p + p // 2) == (-(3 * p + p // 2) / 2, 0.0)


# The streams of record


@pytest.mark.needs_captures(RECORD)
@pytest.mark.parametrize("name", ["parked-L1CA-04", "drive-E5A-13"])
def test_the_turns_of_a_stream_of_record(name, captures):
    header, rows = stream.read(capture_file(captures, f"{RECORD}/{name}.stream"))
    assert header.skip_first  # row r is the dump numbered r - 1
    first = freeze_set.first_sample(freeze_set.parse(name)[0])
    count = (rows["sample"].astype(np.int64) - first).tolist()  # samples up to a row's end
    carr0 = nco_step(header.f_if + header.doppler0, header.fs)
    assert int(rows["carr_step"][0]) == carr0
    # the word of row j's result is in force from the end of row j + 1 on
    words = [carr0] + [int(w) for w in rows["carr_step"][:-1]]
    bounds = [0] + count[1:]
    num, den = Fraction(header.f_if / header.fs).limit_denominator(64).as_integer_ratio()
    turns = Turns(carr0, num, den)
    fed, origin, worst = 1, None, 0.0
    for s in range(24_000_000, count[-2], 2_400_000):
        r = bisect_right(count, s)  # the row under way
        while fed < r:
            turns.word(fed - 1, int(rows["carr_step"][fed]))
            fed += 1
        f = (s - count[r - 1]) / (count[r] - count[r - 1])
        phase = nco_phase(words, bounds, s)
        adr, residual = turns.at(r - 1, f, phase % 2**32, first + s)
        exact = Fraction(phase, 2**32) - Fraction((first + s) * num, den)
        origin = exact - Fraction(adr) if origin is None else origin
        assert abs(float(Fraction(adr) + origin - exact)) < 2e-6
        worst = max(worst, abs(residual))
    assert worst < 2e-5
