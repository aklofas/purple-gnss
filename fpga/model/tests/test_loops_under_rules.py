"""Loops against loops: the recorded sessions (the model's loops on the model channel,
taken the way firmware takes them) against the same rules on `pyrx`'s reference tracks,
cell by cell on the same strobes.

Parked, every track that gives a cell is held to a budget: the pseudoranges within 1 m
(L1 C/A) and 0.5 m (the pilots), the phase difference constant within 0.05 cycle and
within 0.01 cycle of a whole number of cycles, each side's data or secondary polarity
applied, the Dopplers within 5 cm/s RMS and the C/N0 within 3 dB. Each track's own limit
is pinned at one and a half times what it measures, where that is inside the budget. The
budget is said to hold from 5 s into a track; on these sets a slot's first cell comes
11.7 s in (the clock waits for the first tag), so every cell is under it, a slot's first
ones too. One track of the parked set gives no cell on either side and is in no table:
`parked-L5-08`, whose satellite has no L1 slot to take its time from.

On the drive the two sets of loops do not see the same fades: what is pinned there, track
by track, is what each side gives, the slips each side takes and the cells whose flags
differ; the model's loop loses PRN 22, which `pyrx`'s holds. The values of the cells both
sides give are held to limits by signal, the phase difference within each stretch between
two slips of either side: one and a half times what the drive measures.
"""

from functools import cache

import numpy as np
import pytest
import record_sessions
from pyrx.signalspec import SIGNALS

from fpgamodel import session
from fpgamodel.obs import EVT_TRACK_END, LLI_SLIP, M_PER_MS

pytestmark = pytest.mark.needs_captures

C_LIGHT = M_PER_MS * 1000
FROM_S = 5  # seconds into a track from which the budget holds
# The budgets are limits chosen before the comparison was run, for what two sets of loops
# on one parked signal may differ by; they are not what these tracks gave. The pins below
# are: one and a half times each track's measurement.
BUDGET_RANGE = {"L1CA": 1.0, "L5": 0.5, "E5A": 0.5}  # m
BUDGET_PHASE = 0.05  # cycles, the spread of the difference
BUDGET_ORIGIN = 0.01  # cycles from a whole number
BUDGET_DOPPLER = 0.05  # m/s RMS
BUDGET_CN0 = 3.0  # dB

# Parked, per session and track: the limits of (pseudorange in m, phase spread in cycles,
# Doppler in m/s RMS, C/N0 in dB)
PINS = {
    "parked-1s": {
        "parked-L1CA-04": (0.235, 0.00398, 0.0342, 1.97),
        "parked-L1CA-16": (0.244, 0.00338, 0.0217, 2.37),
        "parked-L1CA-18": (0.437, 0.00451, 0.0365, 1.59),
        "parked-L1CA-26": (0.177, 0.00196, 0.0151, 1.91),
        "parked-L1CA-27": (0.153, 0.0026, 0.0166, 1.13),
        "parked-L1CA-29": (0.49, 0.00449, 0.0336, 1.28),
        "parked-L1CA-31": (0.159, 0.00221, 0.0223, 1.78),
        "parked-L5-04": (0.057, 0.00537, 0.0114, 2.62),
        "parked-L5-18": (0.0664, 0.0066, 0.0147, 2.25),
        "parked-L5-26": (0.0326, 0.00383, 0.0093, 3),
        "parked-L5-27": (0.0279, 0.0034, 0.013, 2.49),
        "parked-E5A-02": (0.0276, 0.0052, 0.0146, 2.75),
        "parked-E5A-07": (0.0614, 0.00701, 0.0232, 2.84),
        "parked-E5A-08": (0.112, 0.0126, 0.0167, 2.38),
        "parked-E5A-11": (0.199, 0.0234, 0.05, 2.73),
        "parked-E5A-25": (0.0861, 0.0126, 0.0373, 2.72),
        "parked-E5A-30": (0.0191, 0.0058, 0.0151, 2.35),
        "parked-E5A-36": (0.0278, 0.00825, 0.0174, 2.69),
    },
    "parked-100ms": {
        "parked-L1CA-04": (0.432, 0.00547, 0.0298, 1.97),
        "parked-L1CA-16": (0.244, 0.0034, 0.0203, 2.37),
        "parked-L1CA-18": (0.494, 0.0086, 0.0353, 1.59),
        "parked-L1CA-26": (0.193, 0.00293, 0.0148, 1.91),
        "parked-L1CA-27": (0.186, 0.00361, 0.0182, 1.13),
        "parked-L1CA-29": (0.53, 0.00623, 0.0416, 1.28),
        "parked-L1CA-31": (0.194, 0.003, 0.0164, 1.78),
        "parked-L5-04": (0.0663, 0.0107, 0.0156, 2.62),
        "parked-L5-18": (0.0731, 0.00923, 0.0163, 2.25),
        "parked-L5-26": (0.0371, 0.00675, 0.01, 3),
        "parked-L5-27": (0.0325, 0.00829, 0.012, 2.49),
        "parked-E5A-02": (0.0478, 0.00876, 0.0134, 2.75),
        "parked-E5A-07": (0.0634, 0.0092, 0.0194, 2.84),
        "parked-E5A-08": (0.112, 0.0147, 0.0236, 2.44),
        "parked-E5A-11": (0.218, 0.0323, 0.05, 2.73),
        "parked-E5A-25": (0.11, 0.0212, 0.0298, 2.72),
        "parked-E5A-30": (0.0246, 0.00852, 0.0131, 2.35),
        "parked-E5A-36": (0.0447, 0.0116, 0.0175, 2.69),
    },
}

# Drive, per session and track: (cells of the model's loops, of `pyrx`'s, phases of the
# model's, of `pyrx`'s, slips of the model's, of `pyrx`'s, cells both give with other flags)
DRIVE = {
    "drive-1s": {
        "drive-L1CA-06": (0, 0, 0, 0, 0, 0, 0),
        "drive-L1CA-11": (40, 40, 40, 40, 1, 1, 0),
        "drive-L1CA-12": (33, 33, 33, 33, 1, 1, 0),
        "drive-L1CA-13": (0, 0, 0, 0, 0, 0, 0),
        "drive-L1CA-19": (0, 0, 0, 0, 0, 0, 0),
        "drive-L1CA-22": (0, 40, 0, 40, 0, 3, 0),
        "drive-L1CA-24": (39, 39, 39, 39, 1, 1, 0),
        "drive-L5-06": (0, 0, 0, 0, 0, 0, 0),
        "drive-L5-11": (40, 40, 40, 40, 1, 1, 0),
        "drive-L5-13": (0, 0, 0, 0, 0, 0, 0),
        "drive-L5-24": (39, 39, 39, 39, 1, 1, 0),
        "drive-E5A-13": (40, 40, 40, 40, 1, 1, 0),
        "drive-E5A-15": (40, 40, 40, 40, 2, 2, 0),
        "drive-E5A-18": (40, 40, 40, 40, 1, 1, 0),
        "drive-E5A-21": (40, 40, 40, 40, 1, 1, 0),
        "drive-E5A-27": (40, 40, 40, 40, 2, 2, 0),
        "drive-E5A-30": (40, 40, 40, 40, 1, 1, 0),
        "drive-E5A-34": (40, 40, 40, 40, 1, 1, 0),
    },
    "drive-100ms": {
        "drive-L1CA-06": (0, 0, 0, 0, 0, 0, 0),
        "drive-L1CA-11": (408, 408, 408, 408, 1, 1, 0),
        "drive-L1CA-12": (337, 337, 337, 337, 1, 1, 0),
        "drive-L1CA-13": (0, 0, 0, 0, 0, 0, 0),
        "drive-L1CA-19": (0, 0, 0, 0, 0, 0, 0),
        "drive-L1CA-22": (0, 408, 0, 398, 0, 4, 0),
        "drive-L1CA-24": (397, 397, 397, 397, 1, 1, 0),
        "drive-L5-06": (0, 0, 0, 0, 0, 0, 0),
        "drive-L5-11": (408, 408, 408, 408, 1, 1, 0),
        "drive-L5-13": (0, 0, 0, 0, 0, 0, 0),
        "drive-L5-24": (397, 397, 397, 397, 1, 1, 0),
        "drive-E5A-13": (408, 408, 408, 408, 1, 1, 0),
        "drive-E5A-15": (408, 408, 408, 408, 2, 2, 0),
        "drive-E5A-18": (408, 408, 408, 408, 1, 1, 0),
        "drive-E5A-21": (408, 408, 408, 408, 1, 1, 0),
        "drive-E5A-27": (408, 408, 408, 408, 2, 2, 0),
        "drive-E5A-30": (408, 408, 408, 408, 1, 1, 0),
        "drive-E5A-34": (408, 408, 408, 408, 1, 1, 0),
    },
}

# Drive, per signal, over the cells both sides give: the limits of (pseudorange in m, the
# spread of the phase difference within a stretch in cycles, Doppler in m/s RMS of a
# track, C/N0 in dB), one and a half times the largest a track of the two sessions
# measures. The drive has no budget: in motion the C/N0 of two sets of loops is further
# apart than the parked 3 dB.
DRIVE_PINS = {
    "L1CA": (0.33, 0.023, 0.023, 4.8),
    "L5": (0.14, 0.013, 0.013, 6.5),
    "E5A": (0.19, 0.017, 0.027, 5.8),
}

# Drive: the slots whose track ends within the session, by track
ENDED = {
    "drive-1s": ["drive-L1CA-06", "drive-L1CA-13", "drive-L1CA-19", "drive-L1CA-22", "drive-L5-13"],
    "drive-100ms": [
        "drive-L1CA-06",
        "drive-L1CA-13",
        "drive-L1CA-19",
        "drive-L1CA-22",
        "drive-L5-13",
    ],
}


@cache
def both(name: str):
    """(The session's header, its records, the epochs of the rules on `pyrx`'s tracks,
    the streams)."""
    set_name, _ = record_sessions.parse(name)
    header, sets = session.read(record_sessions.session_file(name))
    streams = record_sessions.streams_of(set_name)
    records = session.run(header, sets, streams)
    return (
        header,
        records,
        session.from_tracks(header, record_sessions.frozen_tracks(set_name)),
        streams,
    )


def cells_of(epochs) -> dict:
    return {(c.signal, c.prn, e.sample): c for e in epochs for c in e.cells}


def by_track(name: str) -> dict:
    """Per track: the cells of the session and of `pyrx`'s tracks by the strobe's sample."""
    header, records, tracks, _ = both(name)
    run = cells_of(e for kind, e in records if kind == session.REC_EPOCH)
    ref = cells_of(tracks)
    out = {}
    for track, _ in header.tracks:
        key = session.parse(track)
        out[track] = (
            {s: c for (signal, prn, s), c in run.items() if (signal, prn) == key},
            {s: c for (signal, prn, s), c in ref.items() if (signal, prn) == key},
        )
    return out


def measured(name: str) -> dict:
    """Per track of a parked session, from 5 s into the track: (pseudoranges apart at
    most, m; the spread of the phase difference, cycles; its mean's distance from a whole
    number of cycles; the Dopplers' difference, m/s RMS; the C/N0 apart at most, dB)."""
    header, _, _, streams = both(name)
    fs = header.fs_num / header.fs_den
    out = {}
    for track, (run, ref) in by_track(name).items():
        if not run and not ref:
            continue  # a slot without its time on either side
        signal, _ = session.parse(track)
        start = int(streams[track][1]["sample"][0]) + FROM_S * fs
        at = sorted(s for s in set(run) & set(ref) if s >= start)
        assert len(at) >= 10, track
        ranges = [run[s].pseudorange - ref[s].pseudorange for s in at]
        phases = np.array([run[s].phase - ref[s].phase for s in at if run[s].phase is not None])
        assert len(phases) == len(at), track  # parked: both give every phase
        dopplers = np.array([run[s].doppler - ref[s].doppler for s in at])
        dopplers *= C_LIGHT / SIGNALS[signal].carrier
        cn0 = [run[s].cn0 - ref[s].cn0 for s in at]
        mean = float(phases.mean())
        out[track] = (
            float(np.abs(ranges).max()),
            float(phases.max() - phases.min()),
            abs(mean - round(mean)),
            float(np.sqrt(np.mean(dopplers**2))),
            float(np.abs(cn0).max()),
        )
    return out


def stretched(name: str) -> dict:
    """Per track of a drive session of which both sides give cells: (pseudoranges apart
    at most, m; the largest spread of the phase difference within a stretch between two
    slips of either side, cycles; the largest distance of a stretch's mean from a whole
    number of cycles; the Dopplers' difference, m/s RMS; the C/N0 apart at most, dB)."""
    out = {}
    for track, (run, ref) in by_track(name).items():
        at = sorted(set(run) & set(ref))
        if not at:
            continue
        signal, _ = session.parse(track)
        assert all(c[s].phase is not None for s in at for c in (run, ref)), track
        stretches = [[]]
        for s in at:
            if (run[s].lli | ref[s].lli) & LLI_SLIP and stretches[-1]:
                stretches.append([])
            stretches[-1].append(s)
        phases = [np.array([run[s].phase - ref[s].phase for s in st]) for st in stretches]
        dopplers = np.array([run[s].doppler - ref[s].doppler for s in at])
        dopplers *= C_LIGHT / SIGNALS[signal].carrier
        out[track] = (
            max(abs(run[s].pseudorange - ref[s].pseudorange) for s in at),
            max(float(p.max() - p.min()) for p in phases),
            max(abs(float(p.mean()) - round(float(p.mean()))) for p in phases),
            float(np.sqrt(np.mean(dopplers**2))),
            max(abs(run[s].cn0 - ref[s].cn0) for s in at),
        )
    return out


def counted(name: str) -> dict:
    """Per track of a drive session: what `DRIVE` pins."""
    out = {}
    for track, (run, ref) in by_track(name).items():
        flags = sum(1 for s in set(run) & set(ref) if run[s].lli != ref[s].lli)
        sides = [(len(c), _phases(c), _slips(c)) for c in (run, ref)]
        out[track] = (*(side[i] for i in range(3) for side in sides), flags)
    return out


def _phases(cells: dict) -> int:
    return sum(1 for c in cells.values() if c.phase is not None)


def _slips(cells: dict) -> int:
    return sum(1 for c in cells.values() if c.lli & LLI_SLIP)


PARKED = [n for n in record_sessions.NAMES if n.startswith("parked")]
DRIVES = [n for n in record_sessions.NAMES if n.startswith("drive")]


@pytest.mark.parametrize("name", record_sessions.NAMES)
def test_the_session_clock_is_pyrx_s(captures, name):
    # the clock the receiver sets from the model's loops reads at sample 0 what `pyrx`
    # computes for it from its own tracks
    rx0_ms, _ = record_sessions.baseline_cells(name)
    header, records, tracks, _ = both(name)
    assert header.clock.ms_at(0) == rx0_ms
    epochs = [e for kind, e in records if kind == session.REC_EPOCH]
    assert [(e.sample, e.ms, e.week) for e in epochs] == [(e.sample, e.ms, e.week) for e in tracks]


@pytest.mark.parametrize("name", PARKED)
def test_a_parked_track_is_inside_its_pin_and_the_budget(captures, name):
    got = measured(name)
    assert set(got) == set(PINS[name])
    for track, (rng, phase, origin, doppler, cn0) in got.items():
        signal, _ = session.parse(track)
        pin = PINS[name][track]
        budget = (BUDGET_RANGE[signal], BUDGET_PHASE, BUDGET_DOPPLER, BUDGET_CN0)
        assert all(0 < p <= b for p, b in zip(pin, budget, strict=True)), track
        assert all(m <= p for m, p in zip((rng, phase, doppler, cn0), pin, strict=True)), track
        assert origin <= BUDGET_ORIGIN, track


@pytest.mark.parametrize("name", PARKED)
def test_a_parked_session_gives_the_cells_and_flags_of_pyrx_s_tracks(captures, name):
    for track, (run, ref) in by_track(name).items():
        assert set(run) == set(ref), track
        assert all(run[s].lli == ref[s].lli for s in run), track
        assert all((run[s].phase is None) == (ref[s].phase is None) for s in run), track


@pytest.mark.parametrize("name", record_sessions.NAMES)
def test_an_l5_slot_is_given_the_time_the_second_driver_names(captures, name):
    header, _, _, _ = both(name)
    _, partners = session.slots(header)
    tracks = by_track(name)
    named = 0
    for slot, partner in partners.items():
        run, ref = tracks[header.tracks[slot][0]]
        assert set(run) == set(ref)
        if not tracks[header.tracks[partner][0]][0]:
            assert not run  # a partner without its time names none
            continue
        named += 1
        # another code period named would be a millisecond of range
        assert run and all(abs(run[s].pseudorange - ref[s].pseudorange) < 1.0 for s in run)
    assert named >= 2


@pytest.mark.parametrize("name", DRIVES)
def test_what_each_side_gives_on_the_drive(captures, name):
    got = counted(name)
    assert got == DRIVE[name]


def test_a_drive_track_s_values_are_inside_the_signal_s_pin(captures):
    worst = {signal: [0.0] * 4 for signal in DRIVE_PINS}
    for name in DRIVES:
        got = stretched(name)
        both_give = {t for t, counts in DRIVE[name].items() if counts[0] and counts[1]}
        assert set(got) == both_give and len(got) == 12
        for track, (rng, phase, origin, doppler, cn0) in got.items():
            signal, _ = session.parse(track)
            values = (rng, phase, doppler, cn0)
            assert all(v <= p for v, p in zip(values, DRIVE_PINS[signal], strict=True)), track
            assert origin <= BUDGET_ORIGIN, track
            worst[signal] = [max(w, v) for w, v in zip(worst[signal], values, strict=True)]
    # and a pin is no looser than one and a half times the worst track needs, rounded up
    for signal, pin in DRIVE_PINS.items():
        assert all(p <= 1.6 * w for p, w in zip(pin, worst[signal], strict=True)), signal


@pytest.mark.parametrize("name", DRIVES)
def test_the_tracks_that_end_on_the_drive(captures, name):
    header, records, _, _ = both(name)
    ended = [
        header.tracks[slot][0] for kind, (code, slot) in _events(records) if code == EVT_TRACK_END
    ]
    assert sorted(ended) == ENDED[name]
    # the model's loop loses PRN 22 before the clock is set; `pyrx`'s holds it to the end
    run, ref = by_track(name)["drive-L1CA-22"]
    assert not run and len(ref) == max(len(r) for _, r in by_track(name).values())


def _events(records):
    return [(kind, content) for kind, content in records if kind == session.REC_EVENT]
