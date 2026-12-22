"""Our standalone fix against RTKLIB's, on our recordings and on a day of the IGS station USUD."""

from datetime import datetime

import numpy as np
import pymap3d as pm
import pytest
from conftest import capture_file
from rtklib import rnx2rtkp_models
from test_observables_reference import CASES, _chain

from pyrx import pvt
from pyrx.models import geodetic
from pyrx.observables import make_observables
from pyrx.pvt import solve
from pyrx.rinex import read_rinex_nav, read_rinex_obs, write_rinex_obs

USUD_OBS = "igs/USUD00JPN_R_20213600000_01D_30S_MO.crx.gz"
USUD_NAV = "igs/USUD00JPN_R_20213600000_01D_GN.rnx.gz"
USUD_XYZ = np.array([-3855263.0361, 3427432.5571, 3741020.2929])  # ITRF, IGS site log
# navigation file with ionosphere coefficients per recording (the worldwide GPS-only files have none)
NAVS = {2190: USUD_NAV, 2192: "brdc/BRDC00IGS_R_20220140000_01D_MN.rnx"}


def _key(sol):
    return (sol.week, round(sol.tow, 1))


def _enu_velocity(solution):
    lat, lon, _ = geodetic(solution.position)
    return np.array(pm.ecef2enuv(*solution.velocity, lat, lon, deg=False))


@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_fix_matches_rtklib_on_our_recordings(captures, tmp_path, monkeypatch, case):
    week = case[6]
    tracks, lnavs = _chain(captures, case)
    epochs = make_observables(tracks, lnavs, week=week)
    obs = tmp_path / "pyrx.obs"
    write_rinex_obs(obs, epochs)
    nav = capture_file(captures, NAVS[week])
    ephs, iono = read_rinex_nav(nav)
    assert iono is not None
    ours = solve(epochs, ephs, iono)
    # RTKLIB carries the Earth-rotation term of the range rate with the other sign
    monkeypatch.setattr(pvt, "OMEGA_E", -pvt.OMEGA_E)
    as_rtklib = solve(epochs, ephs, iono)
    ref, vel = rnx2rtkp_models(obs, nav, tmp_path / "rtk")
    assert len(epochs) == {2190: 28, 2192: 29}[week]
    assert len(ours) == len(epochs) and set(ref) == set(vel) == {_key(s) for s in ours}
    apart = []
    for s, t in zip(ours, as_rtklib, strict=True):
        r = ref[_key(s)]
        assert r["q"] == 5 and r["ns"] == len(s.prns) >= 5, s.tow
        # measured 1.7 and 2.4 mm at worst: RTKLIB reads the observations from a file
        # written to the millimeter (0.08 mm when pyrx reads that file too)
        assert np.linalg.norm(s.position - r["xyz"]) < 0.005, (s.tow, s.position - r["xyz"])
        np.testing.assert_array_equal(s.position, t.position)
        # with RTKLIB's sign the velocities agree: measured 0.6 mm/s at worst on both
        assert np.linalg.norm(_enu_velocity(t) - vel[_key(s)]) < 0.002, s.tow
        apart.append(np.linalg.norm(_enu_velocity(s) - vel[_key(s)]))
    # and with the term as the rate of the range they stand twice the term's effect on
    # the velocity apart: 23 mm/s at worst on the first recording, 10 mm/s on the second
    assert 0.005 < max(apart) < 0.03, max(apart)


def test_fix_matches_rtklib_and_the_marker_on_usud(captures, tmp_path):
    obs = capture_file(captures, USUD_OBS)
    nav = capture_file(captures, USUD_NAV)
    epochs = read_rinex_obs(obs)
    assert 2870 <= len(epochs) <= 2880
    ephs, iono = read_rinex_nav(nav)
    ours = solve(epochs, ephs, iono)
    ref, _ = rnx2rtkp_models(obs, nav, tmp_path / "rtk")
    assert len(ours) >= 2870 and len(ref) >= 2870
    common = [(s, ref[_key(s)]) for s in ours if _key(s) in ref]
    assert len(common) >= 2860
    # a satellite crossing the mask within the elevation resolution of a 1 m position
    # difference may be counted by one solver and not the other: allow two such epochs
    mismatched = [s.tow for s, r in common if r["ns"] != len(s.prns)]
    assert len(mismatched) <= 2, mismatched
    for s, r in common:
        if r["ns"] != len(s.prns):
            assert np.linalg.norm(s.position - r["xyz"]) < 5.0, (s.tow, s.position - r["xyz"])
    # same models number for number: the two solvers differ by 0.05 mm in the mean, 0.07 mm
    # at the 99th percentile and 0.08 mm at worst (a model applied differently shifts every
    # epoch by more, and another record at an epoch midway between two moves that epoch by
    # decimeters)
    d = np.array(
        [np.linalg.norm(s.position - r["xyz"]) for s, r in common if r["ns"] == len(s.prns)]
    )
    assert d.max() < 1e-3, (d.max(), d.mean(), np.percentile(d, 99))
    assert all(s.velocity is None for s in ours)
    mean = np.mean([s.position for s in ours], axis=0)
    assert np.linalg.norm(mean - USUD_XYZ) < 5.0, mean - USUD_XYZ


def test_fix_without_ionosphere_coefficients_matches_rtklib_on_usud(captures, tmp_path):
    # the worldwide GPS-only broadcast file has no GPSA/GPSB: both solvers fall back to the
    # same default Klobuchar coefficients (0.05 mm mean and 0.08 mm worst measured over the
    # hour; 5.4 m mean without the defaults)
    obs = capture_file(captures, USUD_OBS)
    nav = capture_file(captures, "brdc/BRDC00WRD_R_20213600000_01D_GN.rnx")
    window = (datetime(2021, 12, 26, 8, 0), datetime(2021, 12, 26, 9, 0))
    epochs = read_rinex_obs(obs, tlim=window)
    ephs, iono = read_rinex_nav(nav)
    assert iono is None and len(epochs) == 121
    ours = solve(epochs, ephs, iono)
    ref, _ = rnx2rtkp_models(
        obs, nav, tmp_path / "rtk", ts="2021/12/26 08:00:00", te="2021/12/26 09:00:00"
    )
    common = [(s, ref[_key(s)]) for s in ours if _key(s) in ref]
    assert len(common) == 121 and all(r["ns"] == len(s.prns) for s, r in common)
    d = np.array([np.linalg.norm(s.position - r["xyz"]) for s, r in common])
    assert d.max() < 1e-3, (d.max(), d.mean(), np.percentile(d, 99))
