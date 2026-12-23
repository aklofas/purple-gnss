"""The ratio of the two clocks from the FPGA's event stamps: timer ticks per sample as a
number of 32 fraction bits."""

from ctypes import POINTER, Structure, byref, c_int, c_uint32, c_uint64

import pytest

from linklib import load

EDGE = 26_000_000  # ticks between two edges: 100 ms of a 260 MHz timer


class Ratio(Structure):
    _fields_ = [("seq", c_uint32), ("sample", c_uint64), ("valid", c_int), ("q32", c_uint64)]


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
