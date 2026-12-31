"""The model's loops against pyrx's, on the sets' recordings: the streams of record beside
pyrx's frozen reference tracks. Nothing is tracked here; the files are read.

Two loops on one signal differ: pyrx correlates floating-point samples at the exact code
phase and the channel sign-and-magnitude samples with NCO words, pyrx's pull-in for L1 is
on coherent sums and the model's on single periods, and each Costas loop settles on its own
half cycle. What is held:

- a **budget** on the parked recordings, where nothing fades, for satellites at 35 dB-Hz and
  above: the code within 1 m on L1 C/A and 0.5 m on L5 and E5a, the Doppler within 5 cm/s
  RMS; L1 from 2 s into the track, a pilot from its secondary sync, to the end;
- a **pin** per track, 1.5 times what was measured when the streams were made and never
  above the budget, or on the drive, which has no budget, a ceiling of its signal: a change
  of a loop that moves a track shows here. A pin may lie under 1.5 times today's figure,
  and one above it is listed with its reason (`RAISED`);
- the **decisions**: the secondary sync at pyrx's epoch on pyrx's alignment, a loss in
  pyrx's window or among the listed differences, the held dumps and coasted sums near
  pyrx's counts, and the pilots' data symbols: the model has one wherever pyrx has, on
  the parked recordings every one with pyrx's sign, on the drive every clear one but the
  listed few.

On the drive there is no budget: in a fade two loops hold at different dumps, and the
difference is an error of neither.
"""

from dataclasses import dataclass
from pathlib import Path

import baseline
import freeze_set
import numpy as np
import pytest
from conftest import capture_file
from freeze_set import FS
from pyrx.signalspec import SIGNALS

from fpgamodel import stream
from fpgamodel.loop import (
    ENDED_LOCK,
    EV_COAST,
    EV_SUM,
    EV_SYMBOL,
    EV_SYNC,
    EV_SYNC_DROPPED,
    N_CN0,
    compare_with_pyrx,
)

RECORD = "loops/record"
FROZEN = "loops/frozen"
C = 299_792_458.0
BUDGET_CN0 = 35.0  # dB-Hz, pyrx's mean over the track
BUDGET_CODE = {"L1CA": 1.0, "L5": 0.5, "E5A": 0.5}  # m
BUDGET_DOPPLER = 0.05  # m/s RMS
L1_FROM = 2.0  # s into the track: the pull-ins differ by design, and the second after them
PIN_FACTOR = 1.5

pytestmark = pytest.mark.needs_captures(RECORD, FROZEN)


@dataclass(frozen=True)
class Measured:
    """A stream of record beside pyrx's track of the same satellite. The Doppler RMS in Hz
    and the largest code difference in chips are over the dumps both loops have from
    `L1_FROM` or the sync on (None when there are none); the rest are the decisions of the
    two: the sync that stood (epoch counted from 1, origin), the epoch the track ended at
    (None when it ran to the end of the samples), the dumps held in a fade and the sums
    coasted (pyrx's over the dumps both loops have), and the data symbols: pyrx's from its sync on, those of them the model has
    none at, the clear ones both have (above a tenth of pyrx's median size), and those
    of the clear ones the two give different signs."""

    cn0: float
    doppler: float | None
    code: float | None
    sync: tuple[int, int] | None
    pyrx_sync: tuple[int, int] | None
    dropped: int
    ended: int | None
    pyrx_ended: int | None
    held: int
    pyrx_held: int
    coasted: int
    pyrx_coasted: int
    pyrx_symbols: int
    symbols_missing: int
    symbols: int
    symbols_differ: int


def budget(signal: str) -> tuple[float, float]:
    """(Doppler RMS in Hz, code in chips) of the budget for a signal."""
    spec = SIGNALS[signal]
    return BUDGET_DOPPLER * spec.carrier / C, BUDGET_CODE[signal] * spec.chip_rate / C


def measure(name: str, records: np.ndarray, ref) -> Measured:
    set_name, signal, _ = freeze_set.parse(name)
    spec = SIGNALS[signal]
    events = records["events"]
    synced = np.flatnonzero(events & EV_SYNC)
    dropped = np.flatnonzero(events & EV_SYNC_DROPPED)
    stands = len(synced) > len(dropped)
    sync = (int(records["epoch"][synced[-1]]), int(records["sync_origin"][synced[-1]])) if stands else None
    pyrx_sync = None if ref.sec_sync is None else (ref.sec_sync + 1, ref.sec_origin)
    # the dumps both have: record i ends the model's epoch i, where pyrx's window i starts
    both = min(len(records), len(ref.t))
    if spec.pilot:
        first = synced[-1] + 1 if stands else both
    else:
        first = int(np.searchsorted(records["sample"], freeze_set.first_sample(set_name) + L1_FROM * FS))
    doppler = code = None
    if first < both:
        t_from = float(records["sample"][first]) / FS
        doppler, code = compare_with_pyrx(records[first:both], ref, FS, t_from, spec)
    last = records[-1]
    held = np.asarray(ref.held, dtype=bool)[:both]  # where the model's track ends first, to there
    if spec.pilot:
        # pyrx marks a coasted sum in `held`; a pilot's fade hold is the model's to count
        pyrx_held, pyrx_coasted = 0, int(held.sum())
    else:
        pyrx_held, pyrx_coasted = int(held.sum()), 0
    symbols = differ = pyrx_symbols = missing = 0
    if spec.pilot and stands and ref.sec_sync is not None and len(ref.symbols):
        ends = np.flatnonzero(events & EV_SYMBOL)
        ends = ends[ends > synced[-1]]
        mine = dict(zip(records["epoch"][ends].tolist(), records["symbol"][ends].tolist()))
        n = spec.symbol_epochs
        theirs = {ref.symbol_epoch + (i + 1) * n: float(v) for i, v in enumerate(ref.symbols)}
        floor = 0.1 * float(np.median(np.abs(ref.symbols)))
        clear = [e for e in theirs if e in mine and abs(theirs[e]) > floor]
        pyrx_symbols = len(theirs)
        missing = sum(e not in mine for e in theirs)
        symbols = len(clear)
        differ = sum((mine[e] > 0) != (theirs[e] > 0) for e in clear)
    return Measured(
        cn0=float(np.mean(ref.cn0)),
        doppler=doppler,
        code=code,
        sync=sync,
        pyrx_sync=pyrx_sync,
        dropped=len(dropped),
        ended=int(last["epoch"]) if last["ended"] else None,
        pyrx_ended=None if ref.lost_at is None else len(ref.t),
        held=int(records["fading"].sum()) if not spec.pilot else 0,
        pyrx_held=pyrx_held,
        coasted=int(((events & EV_COAST) != 0).sum()),
        pyrx_coasted=pyrx_coasted,
        pyrx_symbols=pyrx_symbols,
        symbols_missing=missing,
        symbols=symbols,
        symbols_differ=int(differ),
    )


def measured(captures: Path, name: str) -> Measured:
    _, records = stream.read(capture_file(captures, f"{RECORD}/{name}.stream"))
    ref = baseline.to_track(baseline.read(capture_file(captures, f"{FROZEN}/tracks/{name}.track")))
    return measure(name, records, ref)


DIGESTS = Path(__file__).parent / "streams_of_record.sha256"
STREAMS = [Path(line.split()[1]).stem for line in DIGESTS.read_text().splitlines()]
PARKED = [n for n in STREAMS if n.startswith("parked-")]
DRIVE = [n for n in STREAMS if n.startswith("drive-")]
PILOTS = [n for n in STREAMS if "-L1CA-" not in n]

# (Doppler RMS in Hz, largest code difference in chips) per track: PIN_FACTOR times what the
# streams of record measure, rounded up, and the budget where that is lower
PINS = {
    "parked-L1CA-04": (0.154, 0.00163),
    "parked-L1CA-16": (0.104, 0.00121),
    "parked-L1CA-18": (0.18, 0.00207),
    "parked-L1CA-26": (0.0795, 0.000963),
    "parked-L1CA-27": (0.0901, 0.000871),
    "parked-L1CA-29": (0.219, 0.00228),
    "parked-L1CA-31": (0.0874, 0.00105),
    "parked-L5-04": (0.0627, 0.00235),
    "parked-L5-08": (0.131, 0.012),
    "parked-L5-18": (0.078, 0.00454),
    "parked-L5-26": (0.0606, 0.00548),
    "parked-L5-27": (0.0475, 0.00234),
    "parked-E5A-02": (0.0545, 0.00304),
    "parked-E5A-07": (0.0869, 0.00283),
    "parked-E5A-08": (0.103, 0.00408),
    "parked-E5A-11": (0.196, 0.0135),
    "parked-E5A-25": (0.126, 0.0117),
    "parked-E5A-30": (0.0532, 0.00289),
    "parked-E5A-36": (0.074, 0.00197),
    "drive-L1CA-06": (1.41, 0.00303),
    "drive-L1CA-11": (0.324, 0.00253),
    "drive-L1CA-12": (0.427, 0.00314),
    "drive-L1CA-13": (1.68, 0.00514),
    "drive-L1CA-19": (3.19, 0.00449),
    "drive-L1CA-22": (1.68, 0.00498),
    "drive-L1CA-24": (0.327, 0.00232),
    "drive-L5-06": (0.0465, 0.00409),
    "drive-L5-11": (0.0527, 0.0104),
    "drive-L5-13": (0.104, 0.00573),
    "drive-L5-24": (0.0868, 0.00477),
    "drive-E5A-13": (0.179, 0.0079),
    "drive-E5A-15": (0.0641, 0.00698),
    "drive-E5A-18": (0.0913, 0.00791),
    "drive-E5A-21": (0.643, 0.0121),
    "drive-E5A-27": (0.0843, 0.00811),
    "drive-E5A-30": (0.516, 0.00733),
    "drive-E5A-34": (0.55, 0.0094),
}

# The drive has no budget: its fades move a track's figures. What stands above its pins
# is a ceiling a signal, twice the largest figure of the signal's tracks when the streams
# were made (2.12 Hz and 0.00341 chip on L1 C/A, 0.069 Hz and 0.00689 chip on L5, 0.426 Hz
# and 0.00802 chip on E5a): loose, and no function of what a stream made again measures.
DRIVE_CEILING = {"L1CA": (4.3, 0.0069), "L5": (0.14, 0.014), "E5A": (0.86, 0.017)}
# A pin is lowered freely, and may lie under PIN_FACTOR times what its stream measures
# today: it then keeps the figure it was set from. A pin above that is listed here with
# what raised it, as LOSSES lists a lost track, and so is a pin that had to rise when its
# stream was made again. None is.
RAISED: dict[str, str] = {}

# the tracks one loop loses and the other does not: the epoch the model's ends at, and why
LOSSES = {
    # in the obstruction of the drive the model's estimate of C/N0 falls to 23.5 and
    # 16.8 dB-Hz in two windows that both have no phase lock; pyrx's second window has
    # 36.2 dB-Hz and a lock value of 0.64, and its track goes on
    "drive-L1CA-22": 12000,
}
# the two loops' counts, on a track both keep to the same end: the dumps of an L1 track held
# in a fade differ by at most 20 (two windows of the hold), the coasted sums of a pilot by
# at most 6, as measured on the drive; on the parked recordings neither loop holds or coasts
HELD_WITHIN = 20
COASTED_WITHIN = 6


@pytest.mark.parametrize("name", PARKED)
def test_the_parked_tracks_are_inside_the_budget(name, captures):
    m = measured(captures, name)
    doppler, code = budget(freeze_set.parse(name)[1])
    # every parked satellite is at 35 dB-Hz or more (the lowest at 35.7)
    assert m.cn0 >= BUDGET_CN0
    assert m.doppler <= doppler and m.code <= code


def _inside_its_pin(captures, name: str, limit: tuple[float, float]) -> None:
    m = measured(captures, name)
    pin = PINS[name]
    print(f"{name}: Doppler RMS {m.doppler:.4f} Hz (pin {pin[0]}), code {m.code:.5f} chip (pin {pin[1]})")
    assert m.doppler <= pin[0] and m.code <= pin[1]
    # the pin is at most the rule's: PIN_FACTOR times the measurement or the limit where
    # that is lower, written with three digits (rounded up, a limit down). One above it is
    # a listed one, and still inside the limit
    assert all(held_to <= at_most for held_to, at_most in zip(pin, limit))
    above = [
        held_to > 1.01 * min(PIN_FACTOR * value, at_most)
        for value, held_to, at_most in zip((m.doppler, m.code), pin, limit)
    ]
    assert any(above) == (name in RAISED), above


@pytest.mark.parametrize("name", PARKED)
def test_the_parked_tracks_are_inside_their_pins(name, captures):
    _inside_its_pin(captures, name, budget(freeze_set.parse(name)[1]))


@pytest.mark.parametrize("name", DRIVE)
def test_the_drive_s_tracks_are_inside_their_pins(name, captures):
    _inside_its_pin(captures, name, DRIVE_CEILING[freeze_set.parse(name)[1]])


@pytest.mark.parametrize("name", STREAMS)
def test_the_decisions_are_pyrx_s(name, captures):
    m = measured(captures, name)
    # the secondary sync: at pyrx's epoch, on pyrx's alignment, and none dropped
    assert m.sync == m.pyrx_sync and (m.sync is not None) == (name in PILOTS) and m.dropped == 0
    # the end of the track: in pyrx's window, or a listed difference
    if name in LOSSES:
        assert m.ended == LOSSES[name] and m.pyrx_ended is None
        # up to where the model's ends, the two held alike (1,000 dumps and 1,010)
        assert m.held > 0 and abs(m.held - m.pyrx_held) <= HELD_WITHIN
        return
    assert m.ended == m.pyrx_ended and (m.ended is None or m.ended % N_CN0 == 0)
    assert abs(m.held - m.pyrx_held) <= HELD_WITHIN
    assert abs(m.coasted - m.pyrx_coasted) <= COASTED_WITHIN
    if name in PARKED:
        assert m.held == m.pyrx_held == 0 and m.coasted == m.pyrx_coasted == 0


def test_the_listed_losses_are_losses_of_lock(captures):
    for name in LOSSES:
        _, records = stream.read(capture_file(captures, f"{RECORD}/{name}.stream"))
        assert records["ended"][-1] == ENDED_LOCK


# the fewest symbols a parked pilot has from its sync to the end: 10 ms symbols on L5,
# 20 ms on E5a, over 28.7 s
SYMBOLS = {"L5": 2871, "E5A": 1431}
# on the drive: the largest share of a track's symbols under the floor (74 of the 1,250 of
# L5 PRN 13, which ends after 14 s), and the clear symbols the two loops give different
# signs, in fades
SMALL = 0.06
SIGNS_DIFFER = {"drive-E5A-21": 2, "drive-E5A-34": 2}


@pytest.mark.parametrize("name", PILOTS)
def test_the_data_signs_are_pyrx_s(name, captures):
    m = measured(captures, name)
    # every symbol of pyrx's from the sync to the end has the model's at its epoch
    assert m.symbols_missing == 0
    if name in PARKED:
        # none is under the floor, a tenth of pyrx's median size, and none differs
        assert m.symbols == m.pyrx_symbols >= SYMBOLS[freeze_set.parse(name)[1]]
        assert m.symbols_differ == 0
    else:
        assert m.pyrx_symbols >= 1250 and m.symbols >= (1 - SMALL) * m.pyrx_symbols
        assert m.symbols_differ == SIGNS_DIFFER.get(name, 0)


def test_a_doubled_discriminator_slope_fails(captures, monkeypatch):
    # a DLL whose discriminator is twice as steep is only a faster loop, which bounds on
    # Doppler and code like the pins above need not see; against a stream of record it is
    # found at the first window whose early and late sums differ
    import record_streams

    import fpgamodel.loop

    plain = fpgamodel.loop.dll_update

    def doubled(*args):
        error, advance = plain(*args)
        return error, 2.0 * advance

    for name in ("parked-L1CA-29", "parked-L5-18", "parked-E5A-11"):
        header, records = stream.read(capture_file(captures, f"{RECORD}/{name}.stream"))
        records = records[:3000]
        with monkeypatch.context() as patched:
            patched.setattr(fpgamodel.loop, "dll_update", doubled)
            got = stream.replay(record_streams.loop_of(header), records)
        index, field = stream.first_difference(got, records)
        # the rate offset, and with it the code word once the offset is a word's worth
        assert field in ("code_lo", "rate_offset") and index <= 20
        assert (got["code_lo"] != records["code_lo"]).sum() > 2000
        assert stream.first_difference(stream.replay(record_streams.loop_of(header), records), records) is None


def test_a_measurement_reads_the_two_files_as_they_are(captures):
    # a stream whose Doppler is moved by 1 Hz from 10 s on, and one whose sync is a dump
    # late: the figures and the decision follow
    name = "parked-L5-18"
    _, records = stream.read(capture_file(captures, f"{RECORD}/{name}.stream"))
    ref = baseline.to_track(baseline.read(capture_file(captures, f"{FROZEN}/tracks/{name}.track")))
    m = measure(name, records, ref)
    moved = records.copy()
    moved["doppler"][10000:] += 1.0
    off = measure(name, moved, ref)
    share = (len(records) - 10000) / (len(records) - m.sync[0] - 1)
    assert off.doppler == pytest.approx((m.doppler**2 + share) ** 0.5, rel=0.02) and off.code == m.code
    late = records.copy()
    at = int(np.flatnonzero(records["events"] & EV_SYNC)[0])
    late["events"][at] ^= EV_SYNC
    late["events"][at + 1] |= EV_SYNC
    late["sync_origin"][at + 1] = records["sync_origin"][at]
    assert measure(name, late, ref).sync == (m.sync[0] + 1, m.sync[1]) != m.pyrx_sync
    # a stream that gives a symbol only every other time: half of pyrx's have none
    sparse = records.copy()
    ends = np.flatnonzero(records["events"] & EV_SYMBOL)
    ends = ends[ends > at]
    sparse["events"][ends[1::2]] ^= EV_SYMBOL
    half = measure(name, sparse, ref)
    assert (m.symbols_missing, m.symbols) == (0, m.pyrx_symbols) and m.pyrx_symbols == len(ends)
    assert (half.symbols_missing, half.symbols, half.symbols_differ) == (len(ends) // 2, (len(ends) + 1) // 2, 0)
    # the sums are counted where the loop says it completed one
    assert m.coasted == 0 and int(((records["events"] & EV_SUM) != 0).sum()) == (len(records) - 1 - m.sync[0]) // 20
