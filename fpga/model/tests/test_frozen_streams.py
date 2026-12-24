"""The model's loops against their recorded dump streams.

The streams were made once (`freeze_streams.py`) on the sets' recordings and are kept beside
them, under `loops/frozen/streams/` of the captures directory; `frozen_streams.sha256` lists
their digests. A loop fed a stream's sums, dump for dump, must give the stream's step words,
flags and doubles. The streams are never made again to fit a change of the loops.
"""

import hashlib
from pathlib import Path

import baseline
import freeze_streams
import numpy as np
import pytest
import streamfile
from conftest import capture_file
from pyrx.signalspec import SIGNALS

from fpgamodel.channel import Dump
from fpgamodel.loop import PilotTracker, Tracker

FROZEN = "loops/frozen"
DIGESTS = Path(__file__).parent / "frozen_streams.sha256"
LISTED = dict(reversed(line.split()) for line in DIGESTS.read_text().splitlines())
STREAMS = [Path(name).stem for name in LISTED]
L1 = [n for n in STREAMS if "-L1CA-" in n]
PILOTS = [n for n in STREAMS if "-L1CA-" not in n]
LOOP_FIELDS = (
    "carr_step", "code_lo", "code_hi", "locked", "fading", "coasting",
    "doppler", "cn0", "rate_offset", "phase_lock",
)  # fmt: skip

pytestmark = pytest.mark.needs_captures(FROZEN)


def _replay(tracker, records: np.ndarray) -> np.ndarray:
    """The records a loop gives when fed the sums of `records`, dump for dump: the channel's
    fields as they are, the loop's fields as the loop has them after each update."""
    got = records.copy()
    for name in LOOP_FIELDS:
        got[name] = 0
    counts, samples = records["count"].tolist(), records["sample"].tolist()
    rows = []
    for count, sample, sums in zip(counts, samples, records["sums"].tolist()):
        ie, qe, ip, qp, il, ql, ipd, qpd = sums
        steps = tracker.update(Dump(count, ie, qe, ip, qp, il, ql, sample, ipd, qpd))
        rows.append(
            (
                steps[0],
                *streamfile.split_code(steps[1]),
                tracker.locked,
                tracker.fading,
                getattr(tracker, "coasting", False),
                tracker.doppler,
                tracker.cn0,
                tracker.rate_offset,
                tracker.phase_lock,
            )
        )
    for name, column in zip(LOOP_FIELDS, zip(*rows)):
        got[name] = column
    return got


def first_difference(got: np.ndarray, want: np.ndarray) -> int | None:
    """The index of the first record whose bytes differ, None when all are equal."""
    size = want.dtype.itemsize
    a = np.frombuffer(got.tobytes(), dtype=np.uint8).reshape(-1, size)
    b = np.frombuffer(want.tobytes(), dtype=np.uint8).reshape(-1, size)
    differs = np.flatnonzero((a != b).any(axis=1))
    return int(differs[0]) if len(differs) else None


def replay_l1(header: streamfile.Header, records: np.ndarray) -> int | None:
    """The model's L1 loop from a stream's starting values, fed the stream's sums: the first
    record whose step words, flags or doubles differ from the stream's, None when none does."""
    tracker = Tracker(header.fs, header.f_if, header.doppler0, header.cn0_0, header.skip_first)
    return first_difference(_replay(tracker, records), records)


def replay_seeded(header: streamfile.Header, records: np.ndarray, ref) -> int | None:
    """The same for a seeded pilot stream; the seed is taken from `ref`, pyrx's reference
    track of the satellite, at the epoch the stream was made from."""
    seed = freeze_streams.seeded_start(ref, header.signal, header.prn, header.f_if)[0]
    assert (seed.doppler, seed.cn0) == (header.doppler0, header.cn0_0)
    spec = SIGNALS[header.signal]
    tracker = PilotTracker(spec, header.prn, header.fs, header.f_if, seed, header.skip_first)
    return first_difference(_replay(tracker, records), records)


def _stream(captures, name: str):
    return streamfile.read(capture_file(captures, f"{FROZEN}/streams/{name}.stream"))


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
    assert replay_l1(header, records) is None


@pytest.mark.parametrize("name", PILOTS)
def test_the_seeded_pilot_loop_gives_its_frozen_stream(name, captures):
    header, records = _stream(captures, name)
    assert header.version == 1 and header.signal in ("L5", "E5A") and not header.skip_first
    assert replay_seeded(header, records, _reference_track(captures, name)) is None


def test_one_bit_of_a_step_word_is_found(captures):
    header, records = _stream(captures, L1[0])
    for field, bit in (("carr_step", 0), ("code_lo", 31), ("carr_step", 17)):
        changed = records.copy()
        changed[field][4321] ^= 1 << bit
        assert replay_l1(header, changed) == 4321


def test_a_changed_flag_and_a_changed_double_are_found(captures):
    header, records = _stream(captures, PILOTS[0])
    ref = _reference_track(captures, PILOTS[0])
    changed = records.copy()
    changed["fading"][777] ^= 1
    assert replay_seeded(header, changed, ref) == 777
    changed = records.copy()
    changed["doppler"][10] = np.nextafter(changed["doppler"][10], np.inf)
    assert replay_seeded(header, changed, ref) == 10
    changed = records.copy()
    assert np.isnan(changed["phase_lock"][0])  # no window has closed yet
    changed["phase_lock"][0] = 0.0
    assert replay_seeded(header, changed, ref) == 0


def test_one_input_sign_is_found(captures):
    # an in-phase prompt sum with its sign turned moves the loop at that dump, in the
    # pull-in and in the Costas loop alike
    header, records = _stream(captures, L1[0])
    for index in (250, 5000):
        changed = records.copy()
        assert changed["sums"][index, 2] != 0
        changed["sums"][index, 2] = -changed["sums"][index, 2]
        assert replay_l1(header, changed) == index


def test_a_stream_holds_every_dump_from_the_first(captures):
    for name in (L1[0], PILOTS[0]):
        header, records = _stream(captures, name)
        assert np.array_equal(records["count"], np.arange(1, len(records) + 1))
        assert np.all(np.diff(records["sample"].astype(np.int64)) > 0)
        whole = records[1:] if header.skip_first else records
        assert np.all(np.abs(np.diff(whole["sample"].astype(np.int64)) - 24_000) < 24)
