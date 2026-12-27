"""The session file (`fpgamodel.session`): what is written is read back, a file that is
not a whole session of this version is refused by name, and the strobes a header names."""

import zlib

import pytest

from fpgamodel import session
from fpgamodel.channel import Measurement

TRACKS = (
    ("parked-L1CA-04", "11" * 32),
    ("parked-L1CA-09", "22" * 32),
    ("parked-L5-04", "33" * 32),
    ("parked-L5-18", "44" * 32),
    ("parked-E5A-13", "55" * 32),
)
HEADER = session.Header(
    "parked", 100, False, 24_000_000, 1, 30_271_580, 288_000_000, 2_400_000, 2_400_000, TRACKS
)


def made_sets():
    return [
        session.LatchSet(0, 2_400_000, {}),
        session.LatchSet(1, 4_800_000, {0: Measurement(2**32 - 1, 7, 4091, 199, 0)}),
        session.LatchSet(
            2**32 - 1,
            2**48 - 1,
            {4: Measurement(1, 2, 3, 2**32 - 1, 0), 2: Measurement(5, 6, 7, 8, 0)},
        ),
    ]


def test_what_is_written_is_read_back(tmp_path):
    path = tmp_path / "made.session"
    session.write(path, HEADER, made_sets())
    header, sets = session.read(path)
    assert header == HEADER and sets == made_sets()
    session.write(path, HEADER, [])
    assert session.read(path) == (HEADER, [])


def test_a_dump_count_is_kept_as_the_core_counts_it(tmp_path):
    path = tmp_path / "made.session"
    session.write(path, HEADER, [session.LatchSet(0, 5, {1: Measurement(1, 2, 3, 2**32 + 9, 77)})])
    assert session.read(path)[1][0].slots == {1: Measurement(1, 2, 3, 9, 0)}


@pytest.mark.parametrize(
    "change, reason",
    [
        (lambda d: b"PGLS" + d[4:], "not a session file"),
        (lambda d: d[:40], "cut short"),
        (lambda d: d[:-9], "cut short or not whole"),
        (lambda d: d + b"\x00", "cut short or not whole"),
        (lambda d: d[:100] + bytes([d[100] ^ 1]) + d[101:], "damaged"),
        (lambda d: d[:-1] + bytes([d[-1] ^ 0x80]), "damaged"),
    ],
)
def test_a_file_that_is_not_a_whole_session_is_refused(tmp_path, change, reason):
    path = tmp_path / "made.session"
    session.write(path, HEADER, made_sets())
    path.write_bytes(change(path.read_bytes()))
    with pytest.raises(ValueError, match=reason) as refused:
        session.read(path)
    assert "made.session" in str(refused.value)


def test_another_version_is_refused(tmp_path):
    path = tmp_path / "made.session"
    session.write(path, HEADER, made_sets())
    data = bytearray(path.read_bytes()[:-4])
    data[4] = session.VERSION + 1
    path.write_bytes(bytes(data) + zlib.crc32(bytes(data)).to_bytes(4, "little"))
    with pytest.raises(ValueError, match=f"version {session.VERSION + 1}"):
        session.read(path)


def test_what_does_not_fit_is_not_written(tmp_path):
    path = tmp_path / "made.session"
    for seq, sample in ((2**32, 5), (-1, 5), (0, 2**48), (0, -1)):
        with pytest.raises(ValueError, match="as the core counts"):
            session.write(path, HEADER, [session.LatchSet(seq, sample, {})])
    long_name = (("x" * 25, "11" * 32),)
    for header, reason in (
        (session.Header("", 100, False, 24_000_000, 1, 0, 0, 0, 1, TRACKS), "name"),
        (session.Header("parked", 100, False, 24_000_000, 1, 0, 0, 0, 1, long_name), "name"),
        (
            session.Header("parked", 100, False, 24_000_000, 1, 0, 0, 0, 1, (("a", "11" * 31),)),
            "digest",
        ),
    ):
        with pytest.raises(ValueError, match=reason):
            session.write(path, header, [])
    assert not path.exists()


def test_the_strobes_run_free_to_the_clock_and_then_on_its_grid():
    # the clock reads 30,271,580 ms at the 120th free strobe: the next strobe is 20 ms on
    got = session.strobes(HEADER, 300_000_000)
    free = list(range(2_400_000, 288_000_001, 2_400_000))
    grid = [288_000_000 + 20 * 24_000 + i * 2_400_000 for i in range(5)]
    assert got == free + grid and grid[-1] < 300_000_000 <= grid[-1] + 2_400_000
    clock = HEADER.clock
    assert [clock.at(s) for s in grid[:2]] == [(30_271_600, 0), (30_271_700, 0)]
    # a clock on the grid already: the grid goes on one interval later
    on = session.Header(
        "parked", 1000, False, 24_000_000, 1, 30_272_000, 48_000_000, 24_000_000, 24_000_000, TRACKS
    )
    assert session.strobes(on, 100_000_000) == [24_000_000, 48_000_000, 72_000_000, 96_000_000]
    # before the clock's strobe the strobes are the free ones alone
    assert session.strobes(HEADER, 7_200_001) == [2_400_000, 4_800_000, 7_200_000]
    assert session.strobes(HEADER, 7_200_000) == [2_400_000, 4_800_000]


def test_strobes_that_cannot_be():
    off = session.Header(
        "parked", 100, False, 24_000_000, 1, 0, 288_000_001, 2_400_000, 2_400_000, TRACKS
    )
    with pytest.raises(ValueError, match="none of the free strobes"):
        session.strobes(off, 300_000_000)
    odd = session.Header("parked", 1, False, 16_367_600, 1, 0, 0, 0, 16_368, TRACKS)
    with pytest.raises(ValueError, match="no whole number of samples"):
        session.strobes(odd, 1_000_000)


def test_the_slots_and_the_l5_slots_partners():
    by_slot, partners = session.slots(HEADER)
    assert by_slot == {0: ("L1CA", 4), 1: ("L1CA", 9), 2: ("L5", 4), 3: ("L5", 18), 4: ("E5A", 13)}
    assert partners == {2: 0}  # PRN 18 has no L1 C/A slot; an E5a slot takes none
