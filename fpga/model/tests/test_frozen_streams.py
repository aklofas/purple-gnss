"""The model's loops against their recorded dump streams.

The streams were made once (`freeze_streams.py`) on the sets' recordings and are kept beside
them, under `loops/frozen/streams/` of the captures directory; `frozen_streams.sha256` lists
their digests. A loop fed a stream's sums, dump for dump, must give the stream's step words,
flags and Doppler, and its other doubles within the bounds of `WITHIN`: the streams were
made by loops that formed a power through `hypot` and a mean in pairs, forms a loop in
another language does not have, and today's loops keep to forms it has. The streams are
never made again to fit a change of the loops.
"""

import hashlib
from pathlib import Path

import baseline
import freeze_streams
import numpy as np
import pytest
from conftest import capture_file
from pyrx.signalspec import SIGNALS

from fpgamodel import stream
from fpgamodel.channel import Dump
from fpgamodel.loop import ENDED_NO, PilotTracker, Tracker

FROZEN = "loops/frozen"
DIGESTS = Path(__file__).parent / "frozen_streams.sha256"
LISTED = dict(reversed(line.split()) for line in DIGESTS.read_text().splitlines())
STREAMS = [Path(name).stem for name in LISTED]
L1 = [n for n in STREAMS if "-L1CA-" in n]
PILOTS = [n for n in STREAMS if "-L1CA-" not in n]
EXACT = ("carr_step", "code_lo", "code_hi", "locked", "fading", "coasting", "doppler")
# dB-Hz, chips per second, a ratio; the largest differences over the streams are 2.1e-12,
# 1.1e-16 and 2.2e-16
WITHIN = {"cn0": 1e-9, "rate_offset": 1e-12, "phase_lock": 1e-12}
LOOP_FIELDS = (*EXACT, *WITHIN)

pytestmark = pytest.mark.needs_captures(FROZEN)


def _replay(tracker, records: np.ndarray) -> np.ndarray:
    """The records a loop gives when fed the sums of `records`, dump for dump: the channel's
    fields as they are, the loop's fields from each update's result. A stream's lock value
    is nan where a result has none."""
    got = records.copy()
    for name in LOOP_FIELDS:
        got[name] = 0
    counts, samples = records["count"].tolist(), records["sample"].tolist()
    rows = []
    for count, sample, sums in zip(counts, samples, records["sums"].tolist()):
        ie, qe, ip, qp, il, ql, ipd, qpd = sums
        r = tracker.update(Dump(count, ie, qe, ip, qp, il, ql, sample, ipd, qpd))
        rows.append(
            (
                r.carr_step,
                *stream.split_code(r.code_step),
                r.ended == ENDED_NO,
                r.fading,
                r.coasting,
                r.doppler,
                r.cn0,
                r.rate_offset,
                r.phase_lock if r.lock_valid else np.nan,
            )
        )
    for name, column in zip(LOOP_FIELDS, zip(*rows)):
        got[name] = column
    return got


def _bits(column: np.ndarray) -> np.ndarray:
    """A column's values as unsigned integers of their width: equal bits, equal values."""
    column = np.ascontiguousarray(column)
    return column.view(f"<u{column.dtype.itemsize}")


def compare(got: np.ndarray, want: np.ndarray) -> tuple[int | None, dict[str, float]]:
    """(The index of the first record that differs, None when none does; the largest
    difference of each bounded double.) The step words, the flags and the Doppler must be
    equal bit for bit; a bounded double must lie within its bound of `WITHIN`, and be nan
    where and only where the stream's is."""
    differs = np.zeros(len(want), dtype=bool)
    for name in EXACT:
        differs |= _bits(got[name]) != _bits(want[name])
    largest = {}
    for name, bound in WITHIN.items():
        a, b = got[name], want[name]
        valid = ~np.isnan(b)
        differs |= np.isnan(a) == valid
        off = np.abs(a[valid & ~np.isnan(a)] - b[valid & ~np.isnan(a)])
        largest[name] = float(off.max()) if len(off) else 0.0
        differs[valid & ~np.isnan(a)] |= off > bound
    first = np.flatnonzero(differs)
    return (int(first[0]) if len(first) else None), largest


def replay_l1(header: stream.Header, records: np.ndarray) -> tuple[int | None, dict]:
    """The model's L1 loop from a stream's starting values, fed the stream's sums, against
    the stream as `compare` judges it."""
    tracker = Tracker(header.fs, header.f_if, header.doppler0, header.cn0_0, header.skip_first)
    return compare(_replay(tracker, records), records)


def replay_seeded(header: stream.Header, records: np.ndarray, ref) -> tuple[int | None, dict]:
    """The same for a seeded pilot stream; the seed is taken from `ref`, pyrx's reference
    track of the satellite, at the epoch the stream was made from."""
    seed = freeze_streams.seeded_start(ref, header.signal, header.prn, header.f_if)[0]
    assert (seed.doppler, seed.cn0) == (header.doppler0, header.cn0_0)
    spec = SIGNALS[header.signal]
    tracker = PilotTracker(spec, header.prn, header.fs, header.f_if, skip_first=header.skip_first, seed=seed)
    return compare(_replay(tracker, records), records)


def _stream(captures, name: str):
    return stream.read(capture_file(captures, f"{FROZEN}/streams/{name}.stream"))


def _reference_track(captures, name: str):
    return baseline.to_track(baseline.read(capture_file(captures, f"{FROZEN}/tracks/{name}.track")))


def test_the_frozen_streams_are_the_ones_recorded(captures):
    assert (len(L1), len(PILOTS)) == (14, 23)
    for name, digest in LISTED.items():
        path = capture_file(captures, f"{FROZEN}/{name}")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, name
    kept = {f"streams/{p.name}" for p in (captures / FROZEN / "streams").iterdir()}
    assert kept == set(LISTED)  # nothing beside the listed files


@pytest.mark.parametrize("name", L1)
def test_the_l1_loop_gives_its_frozen_stream(name, captures):
    header, records = _stream(captures, name)
    assert header.version == 1 and header.signal == "L1CA" and header.skip_first
    first, largest = replay_l1(header, records)
    print(name, largest)
    assert first is None


@pytest.mark.parametrize("name", PILOTS)
def test_the_seeded_pilot_loop_gives_its_frozen_stream(name, captures):
    header, records = _stream(captures, name)
    assert header.version == 1 and header.signal in ("L5", "E5A") and not header.skip_first
    first, largest = replay_seeded(header, records, _reference_track(captures, name))
    print(name, largest)
    assert first is None


def test_one_bit_of_a_step_word_is_found(captures):
    header, records = _stream(captures, L1[0])
    for field, bit in (("carr_step", 0), ("code_lo", 31), ("carr_step", 17)):
        changed = records.copy()
        changed[field][4321] ^= 1 << bit
        assert replay_l1(header, changed)[0] == 4321


def test_a_changed_flag_and_a_changed_double_are_found(captures):
    header, records = _stream(captures, PILOTS[0])
    ref = _reference_track(captures, PILOTS[0])
    changed = records.copy()
    changed["fading"][777] ^= 1
    assert replay_seeded(header, changed, ref)[0] == 777
    changed = records.copy()
    changed["doppler"][10] = np.nextafter(changed["doppler"][10], np.inf)
    assert replay_seeded(header, changed, ref)[0] == 10
    changed = records.copy()
    assert np.isnan(changed["phase_lock"][0])  # no window has closed yet
    changed["phase_lock"][0] = 0.0
    assert replay_seeded(header, changed, ref)[0] == 0
    changed = records.copy()
    assert not np.isnan(changed["phase_lock"][5000])
    changed["phase_lock"][5000] = np.nan
    assert replay_seeded(header, changed, ref)[0] == 5000


def test_a_bounded_double_is_held_to_its_bound(captures):
    header, records = _stream(captures, PILOTS[0])
    ref = _reference_track(captures, PILOTS[0])
    for name, bound in WITHIN.items():
        changed = records.copy()
        changed[name][6000] += 2.0 * bound
        first, largest = replay_seeded(header, changed, ref)
        assert first == 6000 and largest[name] == pytest.approx(2.0 * bound, rel=0.01)
        changed = records.copy()
        changed[name][6000] += 0.5 * bound
        first, largest = replay_seeded(header, changed, ref)
        assert first is None and largest[name] == pytest.approx(0.5 * bound, rel=0.01)


def test_one_input_sign_is_found(captures):
    # an in-phase prompt sum with its sign turned moves the loop at that dump, in the
    # pull-in and in the Costas loop alike
    header, records = _stream(captures, L1[0])
    for index in (250, 5000):
        changed = records.copy()
        assert changed["sums"][index, 2] != 0
        changed["sums"][index, 2] = -changed["sums"][index, 2]
        assert replay_l1(header, changed)[0] == index


def test_a_stream_holds_every_dump_from_the_first(captures):
    for name in (L1[0], PILOTS[0]):
        header, records = _stream(captures, name)
        assert np.array_equal(records["count"], np.arange(1, len(records) + 1))
        assert np.all(np.diff(records["sample"].astype(np.int64)) > 0)
        whole = records[1:] if header.skip_first else records
        assert np.all(np.abs(np.diff(whole["sample"].astype(np.int64)) - 24_000) < 24)
