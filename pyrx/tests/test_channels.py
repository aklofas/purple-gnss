from types import SimpleNamespace

import numpy as np
import pytest
from support import assert_tracks_equal

from pyrx import channels
from pyrx.acquisition import AcqResult, acquire_l1ca
from pyrx.channels import track_prn, track_prns
from pyrx.navdecode import decode_lnav, ephemerides_by_prn
from pyrx.observables import LLI_HALF_CYCLE, LLI_SLIP, make_observables
from pyrx.samples import ArraySamples, SampleFile, read_samples
from pyrx.signalspec import E1, L5
from pyrx.synth import synth_l1ca, synth_pilot, write_iq_int8
from pyrx.tracking import PLI_LOCKED, track_l1ca

FS = 2.5e6


def test_track_prn_returns_two_segments_around_a_gap(gap_file):
    segs = track_prn(gap_file, FS, True, 0.0, 4, interval=5.0)
    assert len(segs) == 2
    a, b = segs
    assert a.t[0] < 0.01 and 15.0 <= a.lost_at <= 18.0 and not a.locked
    assert 25.0 <= b.t[0] < 25.0 + 0.001 + 0.02 and b.locked  # grid 0,5,..: 20 is noise, 25 detects
    assert b.t[0] > a.t[-1]


def test_track_prns_is_independent_of_the_worker_count(gap_file):
    one = track_prns(gap_file, FS, True, 0.0, [4, 9], workers=1, interval=5.0)
    two = track_prns(gap_file, FS, True, 0.0, [4, 9], workers=2, interval=5.0)
    assert [s.prn for s in one] == [4, 4]  # PRN 9 is not in the file
    assert len(two) == len(one)
    for s1, s2 in zip(one, two):
        assert_tracks_equal(s1, s2)


def test_absent_prn_is_probed_on_every_grid_instant(gap_file, monkeypatch):
    calls = []
    real = channels.acquire_l1ca

    def counting(samples, fs, f_if, prn, **kw):
        calls.append(len(samples))
        return real(samples, fs, f_if, prn, **kw)

    monkeypatch.setattr(channels, "acquire_l1ca", counting)
    assert track_prn(gap_file, FS, True, 0.0, 9) == []
    assert len(calls) == 4 and set(calls) == {round(FS * 0.020)}  # 0, 10, 20, 30 s fit; 40 does not


def test_false_alarm_seed_is_dropped_and_the_grid_kept(gap_file, monkeypatch):
    # a "detection" of the absent PRN 9 at every probe: the trial never bit-syncs
    tracked = []
    real = channels.track_l1ca

    def recording(*a, **kw):
        tracked.append(kw["t_start"])
        return real(*a, **kw)

    monkeypatch.setattr(channels, "acquire_l1ca", lambda *a, **k: _always_detected(9))
    monkeypatch.setattr(channels, "track_l1ca", recording)
    assert track_prn(gap_file, FS, True, 0.0, 9, duration=22.0) == []
    assert tracked == [0.0, 10.0, 20.0]  # one trial per grid instant, no full track


def test_track_prn_short_duration_makes_no_probe(gap_file, monkeypatch):
    monkeypatch.setattr(channels, "acquire_l1ca", lambda *a, **k: pytest.fail("probed"))
    assert track_prn(gap_file, FS, True, 0.0, 4, duration=0.015) == []


def test_probe_grid_anchors_at_t_start(gap_file, monkeypatch):
    starts = []
    real = channels.read_samples

    def recording(path, fs, iq, t, d):
        starts.append(t)
        return real(path, fs, iq, t, d)

    monkeypatch.setattr(channels, "read_samples", recording)
    track_prn(gap_file, FS, True, 0.0, 9, t_start=3.0, interval=10.0)
    assert starts == [3.0, 13.0, 23.0, 33.0]
    # after a lost segment the walk resumes on the same grid: PRN 4 found at 3 s is lost near
    # 16 s, 23 s falls in the gap, 33 s finds it again
    starts.clear()
    segs = track_prn(gap_file, FS, True, 0.0, 4, t_start=3.0, interval=10.0)
    assert starts == [3.0, 23.0, 33.0]
    assert [round(s.t[0]) for s in segs] == [3, 33] and 15.0 <= segs[0].lost_at <= 18.0


def test_a_loss_exactly_on_a_grid_instant_is_probed_there(gap_file, monkeypatch):
    # (32.002 - 2.002) / 10 is 3.0000000000000004 in floating point: a ceil of that quotient
    # skipped the probe at 32.002 s and went to 42.002 s
    starts = []
    real = channels.read_samples

    def recording(path, fs, iq, t, d):
        starts.append(t)
        return real(path, fs, iq, t, d)

    lost = iter([32.002, 32.002, None, None])  # trial and segment per accepted probe
    monkeypatch.setattr(channels, "read_samples", recording)
    monkeypatch.setattr(channels, "acquire_l1ca", lambda *a, **k: _always_detected(9))
    monkeypatch.setattr(channels, "track_l1ca", lambda *a, **k: SimpleNamespace(lost_at=next(lost)))
    monkeypatch.setattr(channels, "_bit_syncs", lambda trial: True)
    track_prn(gap_file, FS, True, 0.0, 9, t_start=2.002, interval=10.0)
    assert [round(t * FS) for t in starts] == [5_005_000, 80_005_000]


@pytest.mark.parametrize("off", [-1, 0, 1])
def test_a_loss_on_the_sample_of_a_grid_instant_is_probed_there(tmp_path, monkeypatch, off):
    # at 4 MHz from 0.351 s: a loss at sample 41,404,000 is 10.351000000000001 s and the grid
    # instant 0.351 + 10 is 10.350999999999999 s, the same sample. Compared as times the
    # instant lay before the loss, and the walk went on to 20.351 s
    fs = 4e6
    starts = []
    source = SimpleNamespace(n_samples=int(fs * 35.0))
    lost = iter([(41_404_000 + off) / fs] * 2 + [None] * 2)  # trial and segment per probe
    monkeypatch.setattr(channels, "SampleFile", lambda *a: source)
    monkeypatch.setattr(channels, "read_samples", lambda path, fs, iq, t, d: starts.append(t))
    monkeypatch.setattr(channels, "acquire_l1ca", lambda *a, **k: _always_detected(9))
    monkeypatch.setattr(channels, "track_l1ca", lambda *a, **k: SimpleNamespace(lost_at=next(lost)))
    monkeypatch.setattr(channels, "_bit_syncs", lambda trial: True)
    track_prn(tmp_path / "none.bin", fs, True, 0.0, 9, t_start=0.351, interval=10.0)
    second = 81_404_000 if off > 0 else 41_404_000  # a loss one sample later: the next instant
    assert [round(t * fs) for t in starts] == [1_404_000, second]


def test_probes_and_seeds_are_on_the_sample_grid(tmp_path, monkeypatch):
    # half a sample into the file the read starts at sample 0 or 1, and the seed's code
    # offset counts from that sample: handed on with the instant asked for, it was half a
    # sample off
    fs = 4e6
    reads, tracks = [], []
    monkeypatch.setattr(channels, "SampleFile", lambda *a: SimpleNamespace(n_samples=int(fs * 25.0)))
    monkeypatch.setattr(channels, "read_samples", lambda path, fs, iq, t, d: reads.append(t))
    monkeypatch.setattr(channels, "acquire_l1ca", lambda *a, **k: _always_detected(9))
    monkeypatch.setattr(
        channels, "track_l1ca",
        lambda *a, t_start, **k: tracks.append(t_start) or SimpleNamespace(lost_at=t_start + 1.0),
    )  # fmt: skip
    monkeypatch.setattr(channels, "_bit_syncs", lambda trial: True)
    track_prn(tmp_path / "none.bin", fs, True, 0.0, 9, t_start=0.3e-6, interval=7.0000001)
    assert len(reads) == 4 and tracks == [t for t in reads for _ in range(2)]
    assert [t * fs for t in reads] == [round(fs * (0.3e-6 + 7.0000001 * k)) for k in range(4)]
    assert reads[1] * fs == 28_000_002.0


@pytest.mark.parametrize("short", [0, 1])
def test_the_default_grid_is_unchanged_by_the_sample_grid(tmp_path, monkeypatch, short):
    reads = []
    source = SimpleNamespace(n_samples=720_480_000 - short)
    monkeypatch.setattr(channels, "SampleFile", lambda *a: source)
    monkeypatch.setattr(channels, "read_samples", lambda path, fs, iq, t, d: reads.append(t))
    monkeypatch.setattr(channels, "acquire_l1ca", lambda *a, **k: SimpleNamespace(detected=False))
    track_prn(tmp_path / "none.bin", 24e6, False, 6e6, 9)
    # the last 20 ms window ends with the file; one sample short of that it is not probed
    assert reads == [0.0, 10.0, 20.0, 30.0][: 4 - short]


def test_the_sample_rate_of_a_walk_may_be_single_precision(gap_file):
    one = track_prn(gap_file, FS, True, 0.0, 4, interval=5.0)
    other = track_prn(gap_file, np.float32(FS), True, 0.0, 4, interval=5.0)
    assert len(one) == len(other) == 2
    for a, b in zip(one, other, strict=True):
        assert_tracks_equal(a, b)


def _always_detected(prn):
    return AcqResult(prn, 0.0005, 0.0, 36.0, True, np.zeros((1, 1), np.float32), np.zeros(1))


def test_ephemeris_assembles_across_the_gap(gap_file):
    segs = track_prn(gap_file, FS, True, 0.0, 4, interval=5.0)
    lnavs = [decode_lnav(s) for s in segs]
    assert [[sf.sf_id for sf in ln.subframes] for ln in lnavs] == [[1, 2], [3]]
    assert all(ln.ephemeris is None for ln in lnavs)
    assert ephemerides_by_prn(lnavs)[4].iode == 149


def test_observables_cover_both_segments_with_a_fresh_carrier_on_the_second(gap_file):
    segs = track_prn(gap_file, FS, True, 0.0, 4, interval=5.0)
    lnavs = [decode_lnav(s) for s in segs]
    epochs = make_observables(segs, lnavs)
    per_epoch = [(e.tow, [o for o in e.obs if o.prn == 4]) for e in epochs]
    assert all(len(obs) == 1 for _, obs in per_epoch)
    t0 = per_epoch[0][0]
    first = [o for tow, (o,) in per_epoch if tow - t0 < 17.0]
    second = [o for tow, (o,) in per_epoch if tow - t0 >= 17.0]
    assert first and second
    gap_start = per_epoch[len(first)][0] - per_epoch[len(first) - 1][0]
    assert 8.0 <= gap_start <= 14.0  # loss near 16 s, bit sync of the new segment near 28.5 s
    assert second[0].lli & LLI_SLIP and second[0].lli & LLI_HALF_CYCLE and second[-1].lli == 0
    assert not (second[1].lli & LLI_SLIP)
    assert abs(second[0].pseudorange - first[-1].pseudorange) < 3e3  # 800 Hz for about 12 s


def test_short_tail_segment_yields_no_observations(gap_file):
    # a segment too short to decode a subframe adds nothing and breaks nothing
    segs = track_prn(gap_file, FS, True, 0.0, 4, interval=5.0)[:1]
    acq = acquire_l1ca(read_samples(gap_file, FS, True, 37.0, 0.02), FS, 0.0, 4)
    tail = track_l1ca(
        SampleFile(gap_file, FS, True), 0.0, 4, acq.code_offset, acq.doppler, acq.cn0, t_start=37.0
    )
    assert tail.locked and decode_lnav(tail).subframes == []
    lnavs = [decode_lnav(s) for s in segs]
    with_tail = make_observables(segs + [tail], lnavs + [decode_lnav(tail)])
    assert with_tail == make_observables(segs, lnavs)


PILOT_FS = 6e6


def _pilot_file(tmp_path, parts):
    """An I/Q file of the given (PRN, seconds) stretches of L5, one after the other."""
    x = np.concatenate(
        [
            synth_pilot(L5, prn, PILOT_FS, 0.0, 900.0, 350, int(PILOT_FS * seconds), 45.0, seed=i)
            for i, (prn, seconds) in enumerate(parts)
        ]
    )
    path = tmp_path / "pilot.bin"
    write_iq_int8(x, path)
    return path


def test_pilot_walk_rejects_a_seed_that_never_syncs(tmp_path, monkeypatch):
    # a "detection" of PRN 11 in a file that holds PRN 6: its trial finds no secondary code
    path = _pilot_file(tmp_path, [(6, 3.2)])
    monkeypatch.setattr(channels, "acquire_signal", lambda *a, **k: _always_detected(11))
    rejected = []
    segs = track_prn(path, PILOT_FS, True, 0.0, 11, interval=20.0, rejected=rejected, signal="L5")
    assert segs == [] and rejected == [(11, 0.0)]


def test_pilot_walk_finds_a_late_signal(tmp_path):
    # PRN 6 appears 3 s into the file: nothing at the first probe, a segment from the second
    path = _pilot_file(tmp_path, [(11, 3.0), (6, 4.2)])
    rejected = []
    segs = track_prn(path, PILOT_FS, True, 0.0, 6, interval=3.0, rejected=rejected, signal="L5")
    assert len(segs) == 1 and rejected == []
    seg = segs[0]
    assert seg.signal == "L5" and 3.0 <= seg.t[0] < 3.0 + 0.0011 and seg.locked
    assert seg.sec_sync is not None and seg.t[-1] > 7.1
    assert np.nanmin(seg.phase_lock[seg.sec_sync :]) > PLI_LOCKED


def test_pilot_walk_through_track_prns(tmp_path):
    path = _pilot_file(tmp_path, [(6, 2.6)])
    segs = track_prns(path, PILOT_FS, True, 0.0, [6, 11], workers=2, signal="L5")
    assert [s.prn for s in segs] == [6] and segs[0].sec_sync is not None


def _e1_file(tmp_path, seconds=3.4, code_offset=4321):
    x = synth_pilot(E1, 11, PILOT_FS, 0.0, 700.0, code_offset, int(PILOT_FS * seconds), 45.0, seed=3)
    path = tmp_path / "e1.bin"
    write_iq_int8(x, path)
    return path


def test_e1_walk_finds_the_pilot_at_its_code_start(tmp_path):
    path = _e1_file(tmp_path)
    rejected = []
    segs = track_prn(path, PILOT_FS, True, 0.0, 11, interval=20.0, rejected=rejected, signal="E1")
    assert len(segs) == 1 and rejected == []
    seg = segs[0]
    assert seg.signal == "E1" and seg.sec_sync is not None and not seg.side_peak and seg.locked
    # the segment's first epoch begins a code period of the generated signal
    start = (seg.t[0] * PILOT_FS - 4321) / (PILOT_FS * 4e-3)
    assert abs(start - round(start)) < 2e-4
    assert abs(seg.doppler[-1] - 700.0) < 2.0 and abs(np.median(seg.cn0[2000:]) - 45.0) < 1.5


@pytest.mark.parametrize("half", [0.5, -0.5])
def test_e1_walk_turns_away_a_seed_on_a_side_peak(tmp_path, monkeypatch, half):
    # a detection half a chip from the code start: its trial ends on the side peak
    path = _e1_file(tmp_path)
    chip = 1.0 / E1.chip_rate
    seed = AcqResult(11, 4321 / PILOT_FS + half * chip, 700.0, 45.0, True, np.zeros((1, 1), np.float32), np.zeros(1))
    monkeypatch.setattr(channels, "acquire_signal", lambda *a, **k: seed)
    rejected = []
    segs = track_prn(path, PILOT_FS, True, 0.0, 11, interval=20.0, rejected=rejected, signal="E1")
    assert segs == [] and rejected == [(11, 0.0)]


def test_pilot_trial_needs_the_sync_and_a_locked_last_window():
    def trial(sec_sync, windows, side_peak=False):
        n = 1000 * len(windows) + 300  # an incomplete last window has no indicator
        lock = np.full(n, np.nan)
        for i, value in enumerate(windows):
            lock[1000 * i : 1000 * (i + 1)] = value
        return SimpleNamespace(sec_sync=sec_sync, phase_lock=lock, side_peak=side_peak)

    assert channels._pilot_holds(trial(1500, [-0.3, 0.9, 0.95]))
    # ended on a side peak of its correlation, however well it was locked before
    assert not channels._pilot_holds(trial(1500, [-0.3, 0.9, 0.95], side_peak=True))
    assert not channels._pilot_holds(trial(None, [-0.3, 0.9, 0.95]))  # never synced
    assert not channels._pilot_holds(trial(1500, [-0.3, 0.9, 0.1]))  # synced, then gone
    assert not channels._pilot_holds(trial(1500, []))  # too short to judge
    # a whole window without an indicator (no power in it) is the last one all the same:
    # the lock of the window before it does not stand for it
    assert not channels._pilot_holds(trial(1500, [-0.3, 0.9, np.nan]))
    assert not channels._pilot_holds(trial(1500, [np.nan]))
    assert channels._pilot_holds(trial(1500, [-0.3, np.nan, 0.9]))


def test_pilot_walk_turns_away_a_trial_that_ends_without_signal(tmp_path):
    # the signal stops 2 s into the file: the third second holds no power, its window has
    # no indicator, and the second window's lock passed the trial for it
    x = synth_pilot(L5, 6, PILOT_FS, 0.0, 900.0, 350, int(PILOT_FS * 3.3), 45.0, seed=0)
    x[int(PILOT_FS * 1.97) :] = 0
    path = tmp_path / "pilot.bin"
    write_iq_int8(x, path)
    rejected = []
    segs = track_prn(path, PILOT_FS, True, 0.0, 6, interval=20.0, rejected=rejected, signal="L5")
    assert segs == [] and rejected == [(6, 0.0)]


@pytest.mark.parametrize("interval", [0.0, -1.0])
def test_a_probe_interval_that_does_not_advance_is_refused(tmp_path, interval):
    # the walk steps along the probe grid: with a step of zero or less it would never end
    path = tmp_path / "short.bin"
    path.write_bytes(bytes(1000))  # too short for one probe, so nothing is searched
    with pytest.raises(ValueError, match="interval"):
        track_prn(path, 2.5e6, False, 0.0, 1, interval=interval)
    with pytest.raises(ValueError, match="interval"):
        track_prns(path, 2.5e6, False, 0.0, [1, 2], interval=interval)


@pytest.mark.parametrize("doppler", [4760.0, 4800.0, 4850.0, -4800.0])
def test_a_satellite_near_the_edge_of_the_doppler_search_is_tracked(doppler):
    # acquisition answered 5000 Hz for anything past 4750: the FLL settled a fold away and
    # the trial ended the channel
    fs = 4e6
    bits = np.random.default_rng(5).integers(0, 2, 400)
    x = synth_l1ca(7, fs, 0.0, doppler, 1000, int(fs * 5.0), 45.0, True, seed=1, bits=bits)
    acq = acquire_l1ca(x[:80000], fs, 0.0, 7)
    track = track_l1ca(ArraySamples(x, fs), 0.0, 7, acq.code_offset, acq.doppler, acq.cn0)
    assert track.locked and channels._bit_syncs(track)
    assert abs(float(track.doppler[-100:].mean()) - doppler) < 2.0
