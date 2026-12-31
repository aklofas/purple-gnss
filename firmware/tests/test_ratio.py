"""The ratio of the two clocks from the FPGA's event stamps: timer ticks per sample as a
number of 32 fraction bits."""

from ctypes import POINTER, Structure, byref, c_int, c_uint32, c_uint64

import pytest

from linklib import load

EDGE = 26_000_000  # ticks between two edges: 100 ms of a 260 MHz timer


class Ratio(Structure):
    _fields_ = [("seq", c_uint32), ("sample", c_uint64), ("valid", c_int), ("q32", c_uint64),
                ("rated", c_uint64), ("last", c_uint64), ("misses", c_uint32)]  # fmt: skip


@pytest.fixture(scope="module")
def lib():
    lib = load()
    lib.link_ratio_update.argtypes = [POINTER(Ratio), c_uint32, c_uint64, c_uint32]
    lib.link_ratio_update.restype = c_int
    lib.link_ratio_words.argtypes = [POINTER(Ratio), POINTER(c_uint32), c_uint32]
    lib.link_ratio_words.restype = c_int
    return lib


def exact(seqs: int, samples: int, edge: int = EDGE) -> int:
    return (seqs * edge << 32) // samples


def test_two_stamps_give_the_ratio(lib):
    r = Ratio()
    # the first stamp is only a place to measure from
    assert lib.link_ratio_update(byref(r), 5, 1_000_000, EDGE) == 0
    assert (r.valid, r.seq, r.sample) == (0, 5, 1_000_000)
    # ten edges later, a second of a 37.5 MHz sample clock
    assert lib.link_ratio_update(byref(r), 15, 38_500_000, EDGE) == 1
    assert r.valid == 1 and r.q32 == exact(10, 37_500_000)
    assert abs(r.q32 / 2**32 - 260 / 37.5) < 1e-7
    # each stamp is measured from the one before it
    assert lib.link_ratio_update(byref(r), 16, 38_500_000 + 3_750_001, EDGE) == 1
    assert r.q32 == exact(1, 3_750_001) and (r.seq, r.sample) == (16, 42_250_001)


def test_the_division_is_exact_where_the_products_are_wide(lib):
    # 1,000 edges, 100 s: the ticks are a 35-bit number, and their product with 2^32 has 67
    r = Ratio()
    lib.link_ratio_update(byref(r), 1, 7, EDGE)
    assert lib.link_ratio_update(byref(r), 1001, 7 + 3_750_000_123, EDGE) == 1
    assert r.q32 == exact(1000, 3_750_000_123)
    # the simulation's clocks: a tick is a nanosecond, a sample ten, an edge 20 microseconds
    r = Ratio()
    lib.link_ratio_update(byref(r), 3, 12_345, 20_000)
    assert lib.link_ratio_update(byref(r), 4, 14_345, 20_000) == 1
    assert r.q32 == 10 << 32
    # a 64-bit sample count
    r = Ratio()
    lib.link_ratio_update(byref(r), 3, (1 << 40) + 5, EDGE)
    assert lib.link_ratio_update(byref(r), 13, (1 << 40) + 5 + 37_500_000, EDGE) == 1
    assert r.q32 == exact(10, 37_500_000)


def test_a_stamp_torn_between_its_words_is_refused(lib):
    r = Ratio()
    first = 0xFFFF_0000

    def stamp(*words):  # EVT_SEQ, the sample's two words, EVT_SEQ again
        return (c_uint32 * 4)(*words)

    assert lib.link_ratio_words(byref(r), stamp(5, first, 0, 5), EDGE) == 0
    assert (r.seq, r.sample) == (5, first)
    # an event landed between the words: the sample may be half of one stamp and half of
    # the next, and nothing of it is used
    low = (first + 3_750_000) & 0xFFFF_FFFF
    assert lib.link_ratio_words(byref(r), stamp(6, low, 1, 7), EDGE) == 0
    assert (r.valid, r.seq, r.sample) == (0, 5, first)
    # the high word counts
    low = (first + 7_500_000) & 0xFFFF_FFFF
    assert lib.link_ratio_words(byref(r), stamp(7, low, 1, 7), EDGE) == 1
    assert r.q32 == exact(2, 7_500_000) and r.sample == first + 7_500_000


@pytest.mark.parametrize(("seqs", "samples"), [
    (10, 0),  # the sample count stood still
    (10, 26_000_000 * 10 + 1),  # under one tick a sample
    (10, 26_000_000 * 10 // 16 - 1),  # over sixteen
    (10, 5),
    (1, 1 << 32),  # too far apart to divide
    (1, (1 << 40) + 3),
    (1000, 5_000_000_000),  # and that with a ratio that would do
])  # fmt: skip
def test_a_wild_ratio_is_refused_and_the_old_one_kept(lib, seqs, samples):
    r = Ratio()
    lib.link_ratio_update(byref(r), 5, 1_000_000, EDGE)
    lib.link_ratio_update(byref(r), 15, 38_500_000, EDGE)
    good = r.q32
    assert lib.link_ratio_update(byref(r), 15 + seqs, 38_500_000 + samples, EDGE) == 0
    assert (r.valid, r.q32) == (1, good)
    # the refused stamp is the place the next one is measured from: a core that was reset
    # counts from zero again, and its old stamps would never fit a new one
    assert (r.seq, r.sample) == (15 + seqs, 38_500_000 + samples)
    assert lib.link_ratio_update(byref(r), 16 + seqs, 38_500_000 + samples + 3_750_000, EDGE) == 1
    assert r.q32 == exact(1, 3_750_000)


def test_the_limits_are_one_and_sixteen_ticks_a_sample(lib):
    for samples, taken in ((EDGE, 1), (EDGE + 1, 0), (EDGE // 16, 1), (EDGE // 16 - 1, 0)):
        r = Ratio()
        lib.link_ratio_update(byref(r), 1, 100, EDGE)
        assert lib.link_ratio_update(byref(r), 2, 100 + samples, EDGE) == taken, samples
        assert r.valid == taken


def test_the_same_stamp_again_changes_nothing(lib):
    r = Ratio()
    lib.link_ratio_update(byref(r), 5, 1_000_000, EDGE)
    assert lib.link_ratio_update(byref(r), 5, 1_000_000, EDGE) == 0
    assert lib.link_ratio_update(byref(r), 15, 38_500_000, EDGE) == 1
    good = r.q32
    assert lib.link_ratio_update(byref(r), 15, 38_500_000, EDGE) == 0
    assert (r.valid, r.q32, r.seq, r.sample) == (1, good, 15, 38_500_000)


def test_no_event_yet_is_no_stamp(lib):
    # EVT_SEQ reads zero until the first edge, with whatever the sample words hold
    r = Ratio()
    assert lib.link_ratio_update(byref(r), 0, 0, EDGE) == 0
    assert lib.link_ratio_update(byref(r), 0, 0, EDGE) == 0
    assert lib.link_ratio_update(byref(r), 1, 4_000_000, EDGE) == 0
    assert r.valid == 0
    assert lib.link_ratio_update(byref(r), 2, 7_750_000, EDGE) == 1
    assert r.q32 == exact(1, 3_750_000)


def test_seq_wraps(lib):
    r = Ratio()
    lib.link_ratio_update(byref(r), 0xFFFF_FFFB, 1_000_000, EDGE)
    assert lib.link_ratio_update(byref(r), 5, 38_500_000, EDGE) == 1
    assert r.q32 == exact(10, 37_500_000)


@pytest.mark.parametrize("on", [-1, -3_750_000, 1 << 32, (1 << 32) + 3_750_000])
def test_a_sample_count_that_stepped_back_or_ran_far_on_gives_no_ratio(lib, on):
    # a core that was reset counts its samples from zero again, and a difference of 2^32
    # samples or more is none this program measures: nothing is taken over the step, the
    # ratio in use stays, and the next is measured from the stamp after it
    r = Ratio()
    lib.link_ratio_update(byref(r), 5, 1_000_000_000, EDGE)
    assert lib.link_ratio_update(byref(r), 6, 1_003_750_000, EDGE) == 1
    good, at = r.q32, 1_003_750_000 + on
    assert lib.link_ratio_update(byref(r), 1006, at, EDGE) == 0
    assert (r.valid, r.q32, r.misses, r.seq, r.sample) == (1, good, 1, 1006, at)
    assert lib.link_ratio_update(byref(r), 1007, at + 3_750_000, EDGE) == 1
    assert (r.q32, r.misses) == (exact(1, 3_750_000), 0)


def test_one_sample_short_of_2_32_is_measured(lib):
    r = Ratio()
    lib.link_ratio_update(byref(r), 5, 1_000_000_000, EDGE)
    assert lib.link_ratio_update(byref(r), 1005, 1_000_000_000 + (1 << 32) - 1, EDGE) == 1
    assert r.q32 == exact(1000, (1 << 32) - 1)


# ---- with the rated ratio given ----

PERIOD = 3_834_619  # samples between two edges on the bench: a sample clock of 38.35 MHz
RATED = (260_000_000 << 32) // 37_500_000  # the fabric clock is rated 37.5 MHz, to 7 %


def rated(lib) -> tuple[Ratio, object]:
    """A structure with the rated ratio and its first stamp, and a function that takes the
    next stamp `seqs` edges and `samples` samples on."""
    r = Ratio(rated=RATED)
    at = [7, 1_000_000]
    assert lib.link_ratio_update(byref(r), *at, EDGE) == 0

    def step(samples: int, seqs: int = 1) -> int:
        at[0] += seqs
        at[1] += samples
        return lib.link_ratio_update(byref(r), *at, EDGE)

    return r, step


def test_with_a_rated_ratio_a_measurement_is_taken_when_the_next_agrees(lib):
    r, step = rated(lib)
    # one measurement is not taken: an edge the timer did not make gives one as well
    assert step(PERIOD) == 0 and r.valid == 0
    assert step(PERIOD + 1) == 1
    assert (r.valid, r.q32) == (1, exact(1, PERIOD + 1))
    # from here on each is compared with the ratio in use
    assert step(10 * PERIOD + 3, 10) == 1
    assert r.q32 == exact(10, 10 * PERIOD + 3)


def test_a_ratio_far_from_the_rated_one_is_never_taken(lib):
    # what the bench showed: two edges counted in one edge period and 12 microseconds, time
    # after time, which is a ratio of 13.56 between the limits of 1 and 16
    r, step = rated(lib)
    for _ in range(5):
        assert step(PERIOD + 453, 2) == 0
    assert r.valid == 0
    # after it two measurements are needed again
    assert step(PERIOD) == 0
    assert step(PERIOD) == 1 and r.q32 == exact(1, PERIOD)
    # during a run it changes nothing either
    assert step(PERIOD + 453, 2) == 0
    assert (r.valid, r.q32) == (1, exact(1, PERIOD))


@pytest.mark.parametrize(("off", "taken"), [(1 / 8.1, 1), (-1 / 8.1, 1), (1 / 7.9, 0), (-1 / 7.9, 0)])
def test_the_window_is_an_eighth_of_the_rated_ratio(lib, off, taken):
    r, step = rated(lib)
    samples = round(EDGE / (RATED / 2**32 * (1 + off)))
    assert step(samples) == 0
    assert step(samples) == taken
    assert r.valid == taken


@pytest.mark.parametrize(("apart", "taken"), [(1 / 1100, 1), (-1 / 1100, 1), (1 / 950, 0), (-1 / 950, 0)])
def test_the_first_two_measurements_agree_to_one_part_in_1024(lib, apart, taken):
    r, step = rated(lib)
    assert step(PERIOD) == 0
    assert step(round(PERIOD * (1 + apart))) == taken
    assert r.valid == taken
    # a measurement that did not agree is the one the next is compared with
    assert step(round(PERIOD * (1 + apart))) == 1


def test_a_refused_measurement_leaves_the_ratio_in_use(lib):
    r, step = rated(lib)
    assert step(PERIOD) == 0
    assert step(PERIOD) == 1
    good = r.q32
    # one edge too many between two good measurements: the one after it is near the ratio
    # in use and is taken
    assert step(PERIOD, 2) == 0
    assert (r.valid, r.q32) == (1, good)
    assert step(PERIOD - 20) == 1 and r.q32 == exact(1, PERIOD - 20)
    # the same with a ratio outside the limits of 1 and 16
    assert step(PERIOD, 400) == 0
    assert step(PERIOD) == 1


@pytest.mark.parametrize(("off", "taken"), [(1 / 560, 1), (-1 / 560, 1), (1 / 470, 0), (-1 / 470, 0)])
def test_a_measurement_is_taken_within_one_part_in_512_of_the_ratio_in_use(lib, off, taken):
    r, step = rated(lib)
    step(PERIOD)
    assert step(PERIOD) == 1
    good = r.q32
    assert step(round(PERIOD * (1 + off))) == taken
    assert (r.q32 == good) != bool(taken)


def test_two_measurements_with_an_edge_too_many_do_not_replace_the_ratio(lib):
    # a stamp a second, ten edges of the timer and one that it did not make: 10 % off, inside
    # the window, and the two agree with each other
    r, step = rated(lib)
    step(PERIOD)
    assert step(PERIOD) == 1
    good = r.q32
    for _ in range(2):
        assert step(10 * PERIOD, 11) == 0
        assert (r.valid, r.q32) == (1, good)
    assert step(10 * PERIOD, 10) == 1


def test_a_ratio_is_dropped_after_four_stamps_that_gave_none(lib):
    r, step = rated(lib)
    step(PERIOD)
    assert step(PERIOD) == 1
    good = r.q32
    # refused for its ratio, the same stamp again, refused, and a good one between
    for samples, seqs in ((10 * PERIOD, 11), (0, 0), (10 * PERIOD, 11)):
        assert step(samples, seqs) == 0
    assert (r.valid, r.q32) == (1, good)
    assert step(10 * PERIOD, 10) == 1
    # four in a row: the ratio is as old as the clock may have moved since
    for _ in range(3):
        assert step(10 * PERIOD, 11) == 0
    assert (r.valid, r.q32) == (1, good)
    assert step(10 * PERIOD, 11) == 0
    assert (r.valid, r.q32) == (0, 0)
    # the next one that the measurement before it confirms is taken: here the clock has
    # moved by a part in 300, which the ratio in use would not have followed
    moved = PERIOD + PERIOD // 300
    assert step(10 * moved, 10) == 0
    assert step(10 * moved, 10) == 1 and r.q32 == exact(10, 10 * moved)


def test_a_ratio_without_a_rated_one_is_dropped_after_four_too(lib):
    r = Ratio()
    lib.link_ratio_update(byref(r), 5, 1_000_000, EDGE)
    assert lib.link_ratio_update(byref(r), 15, 38_500_000, EDGE) == 1
    for _ in range(3):
        assert lib.link_ratio_update(byref(r), 15, 38_500_000, EDGE) == 0
    assert r.valid == 1
    assert lib.link_ratio_update(byref(r), 15, 38_500_000, EDGE) == 0
    assert (r.valid, r.q32) == (0, 0)


def test_torn_stamp_words_count_toward_the_drop(lib):
    r, step = rated(lib)
    step(PERIOD)
    assert step(PERIOD) == 1
    torn = (c_uint32 * 4)(9, 5, 0, 10)
    for _ in range(3):
        assert lib.link_ratio_words(byref(r), torn, EDGE) == 0
    assert r.valid == 1
    assert lib.link_ratio_words(byref(r), torn, EDGE) == 0
    assert (r.valid, r.q32) == (0, 0)


def test_seventeen_ticks_a_sample_are_past_the_limit(lib):
    r = Ratio()
    lib.link_ratio_update(byref(r), 1, 100, EDGE)
    assert lib.link_ratio_update(byref(r), 2, 100 + EDGE // 17 - 1000, EDGE) == 0 and r.valid == 0


def test_the_window_and_the_agreement_take_their_last_value(lib):
    # a rated ratio of 8: nine and seven ticks a sample are an eighth away, and are taken
    for ticks in (9, 7):
        r = Ratio(rated=8 << 32)
        lib.link_ratio_update(byref(r), 1, 0, 1000 * ticks)
        assert lib.link_ratio_update(byref(r), 2, 1000, 1000 * ticks) == 0
        assert lib.link_ratio_update(byref(r), 3, 2000, 1000 * ticks) == 1 and r.q32 == ticks << 32
    # 8 + 1/128 and then 8: one part in 1024 of the second apart, and the second is taken
    r = Ratio(rated=8 << 32)
    lib.link_ratio_update(byref(r), 1, 0, 1025)
    assert lib.link_ratio_update(byref(r), 2, 128, 1025) == 0
    assert lib.link_ratio_update(byref(r), 3, 256, 1024) == 1 and r.q32 == 8 << 32
    # 8 in use and then 8 + 1/64: one part in 512 of the ratio in use away, and taken
    assert lib.link_ratio_update(byref(r), 4, 320, 513) == 1 and r.q32 == (8 << 32) + (1 << 26)
