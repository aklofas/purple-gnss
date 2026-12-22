"""Tracking compared with Pocket SDR's pocket_trk.py on two 30 s recordings.

Each PRN is acquired on the first 10 ms, tracked through the file, and compared
with Pocket SDR's log at its 0.1 s cadence over t >= 2 s (after pull-in).
"""

import numpy as np
import pytest
from conftest import capture_file
from pocketsdr_log import load_pocketsdr_trk

from pyrx.acquisition import acquire_l1ca
from pyrx.codes import CA_CHIP_RATE
from pyrx.samples import SampleFile, read_samples
from pyrx.tracking import PLI_LOCKED, track_channels, track_l1ca

CASES = [
    ("L1_20211226_082401_24MHz_I.bin", 24e6, 6.0e6, [4, 16, 18, 26, 27, 29, 31]),
    ("L1_20220114_004440_8MHz_I.bin", 8e6, 2.0e6, [10, 12, 15, 23, 24, 32]),
]
ABSENT_PRN = 1  # about 33.5 dB-Hz (noise) in both recordings


def _at(r, times):
    return np.clip(np.searchsorted(r.t, times), 0, len(r.t) - 1)


@pytest.mark.parametrize("name,fs,f_if,prns", CASES, ids=[c[0] for c in CASES])
def test_tracking_matches_pocketsdr(captures, name, fs, f_if, prns):
    path = capture_file(captures, name)
    ref = load_pocketsdr_trk(capture_file(captures, f"pocketsdr-trk/{name[:-4]}.trk.log"))
    head = read_samples(path, fs, iq=False, duration=0.010)
    seeds = []
    for prn in prns + [ABSENT_PRN]:
        acq = acquire_l1ca(head, fs, f_if, prn)
        assert acq.detected == (prn != ABSENT_PRN), prn
        seeds.append((prn, acq.code_offset, acq.doppler, acq.cn0))
    results = track_channels(path, fs, False, f_if, seeds)
    assert [r.prn for r in results] == prns + [ABSENT_PRN]  # none dropped, none twice
    for r in results[:-1]:
        prn = r.prn
        assert r.locked, prn
        theirs = ref[prn]
        m = theirs[:, 0] >= 2.0
        tt = theirs[m, 0]
        # the reference's rows are a line per 0.1 s to the end of the file, each once
        assert np.all(np.diff(tt) > 0.05) and tt[-1] - tt[0] > 25.0, prn
        idx = _at(r, tt)
        assert r.t[-1] >= tt[-1] - 0.2, prn  # tracked to the end
        assert abs(np.mean(r.cn0[idx]) - np.mean(theirs[m, 1])) <= 2.0, prn
        # phase-locked: the indicator is rho / (1 + rho) with rho the linear C/N0 over one
        # 1 ms epoch (0.86 at 38 dB-Hz, 0.98 at 47), within 0.1
        rho = 10 ** (np.mean(theirs[m, 1]) / 10) * 1e-3
        pli = r.phase_lock[idx]
        pli = pli[np.isfinite(pli)]
        assert abs(np.mean(pli) - rho / (1 + rho)) <= 0.1, prn
        assert pli.min() > PLI_LOCKED, prn
        d_dop = r.doppler[idx] - theirs[m, 3]
        assert abs(np.mean(d_dop)) <= 5.0, prn
        assert np.max(np.abs(d_dop)) <= 10.0, prn
        d_coff = (r.code_offset[idx] - theirs[m, 2] + 0.5e-3) % 1e-3 - 0.5e-3
        assert np.max(np.abs(d_coff)) * CA_CHIP_RATE <= 0.1, prn
        # accumulated carrier phase, interpolated to the log times: a constant apart from
        # the reference's, with no cycle slip it does not show (0.009 cycle largest step
        # and 0.014 cycle spread measured over the file)
        k = np.searchsorted(r.t, tt, side="right") - 1  # the epoch holding each log time
        ours = r.carrier_phase[k - 1] + (tt - r.t[k]) * r.doppler[k - 1]
        d = ours - theirs[m, 4]
        d -= d[0]
        assert np.abs(np.diff(d)).max() <= 0.1 and d.max() - d.min() <= 0.1, prn
    # No false lock: acquisition rejected the absent PRN (asserted above, the default
    # 36 dB-Hz threshold on 10 ms). A channel forced onto it stays well below that threshold
    # but can stay above the tracker's 25 dB-Hz C/N0 limit: cross-correlation from the strong
    # satellites holds its estimate near 30 dB-Hz (noise alone reads 16 to 20); the
    # phase-lock rule ends such a channel after two windows, and the walk's bit-sync trial
    # keeps it out at the probe.
    absent = results[-1]
    assert not absent.locked or np.max(absent.cn0[absent.t >= 2.0]) < 35.0


def test_pll_holds_through_the_driving_onset(captures):
    # the car-roof driving capture's G12 at the second obstruction's onset (222 s, C/N0 47 to 41 dB-Hz):
    # the loop without the integrator hold slipped and was lost at 224 s; with it the window ending at
    # 224 s reads below the threshold alone and the track holds
    path = capture_file(captures, "sky/20261103_031515_carroof-driving/ch1.bin")
    acq = acquire_l1ca(read_samples(path, 24e6, False, 210.0, 0.020), 24e6, 6.0e6, 12)
    assert acq.detected
    r = track_l1ca(
        SampleFile(path, 24e6, False),
        6.0e6,
        12,
        acq.code_offset,
        acq.doppler,
        acq.cn0,
        t_start=210.0,
        duration=20.0,
    )
    assert r.locked, r.lost_at
    assert r.t[-1] > 229.99  # tracked through the event to the end of the 20 s
    bad = r.phase_lock[np.arange(999, len(r.t), 1000)] < PLI_LOCKED
    assert not np.any(bad[:-1] & bad[1:])
