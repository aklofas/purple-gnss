from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.stats import chi2
from support import IONO

from pyrx import models, pvt
from pyrx.ephemeris import Ionosphere
from pyrx.gpstime import C_LIGHT
from pyrx.models import azimuth_elevation
from pyrx.observations import Epoch, Observation
from pyrx.orbits import satellite_state
from pyrx.pvt import (
    IONO_DEFAULT,
    _variance,
    chi2_threshold,
    solve,
    solve_epoch,
)
from pyrx.signals import wavelength
from pyrx.synth import TOW, USUD, constellation, truth_epoch


def test_constellation_is_visible_from_usud():
    for eph in constellation():
        assert np.degrees(azimuth_elevation(USUD, satellite_state(eph, TOW).position)[1]) > 15


def test_solve_epoch_recovers_position_clock_and_velocity():
    ephs = constellation()
    vel, ddtr = np.array([3.0, -4.0, 1.0]), 2e-9
    ep = truth_epoch(ephs, USUD, 1.5e-4, vel, ddtr, iono=IONO)
    sol = solve_epoch(ep, ephs, IONO)
    assert sol is not None and sol.prns == (1, 2, 3, 4, 5, 6)
    np.testing.assert_allclose(sol.position, USUD, atol=1e-3, rtol=0)
    assert sol.clock_bias == pytest.approx(1.5e-4, abs=1e-12)
    np.testing.assert_allclose(sol.velocity, vel, atol=1e-3, rtol=0)
    assert sol.clock_drift == pytest.approx(ddtr, abs=1e-12)
    assert np.abs(sol.residuals).max() < 1e-3 and 0 < sol.gdop < 30
    assert (sol.week, sol.tow) == (2190, TOW)


def test_the_doppler_model_is_the_rate_of_the_range_model():
    # Dopplers made by differencing the package's own range (with its Earth-rotation term)
    # along the straight motion of receiver and satellite over a second: the velocity
    # solved from them is the receiver's. The Earth-rotation term of the rate is up to
    # 2 mm/s per satellite here; with its sign turned the velocity is off by 5 mm/s
    ephs = constellation()
    vel = np.array([12.0, -30.0, 5.0])
    ep = truth_epoch(ephs, USUD, 0.0, vel, 0.0)
    obs, terms = [], []
    for o in ep.obs:
        eph = next(e for e in ephs if e.prn == o.prn)
        s = satellite_state(eph, TOW - o.pseudorange / C_LIGHT)

        def range_at(dt, s=s):
            return models.geometric_range(USUD + vel * dt, s.position + s.velocity * dt)[0]

        rate = range_at(0.5) - range_at(-0.5)
        line_of_sight = models.geometric_range(USUD, s.position)[1]
        terms.append(rate - line_of_sight @ (s.velocity - vel))
        obs.append(replace(o, doppler=-(rate - C_LIGHT * s.clock_drift) / wavelength("G1C")))
    assert 1e-3 < np.abs(terms).max() < 3e-3  # m/s: the term the test is about
    sol = solve_epoch(Epoch(ep.week, ep.tow, obs), ephs)
    np.testing.assert_allclose(sol.velocity, vel, atol=2e-5, rtol=0)
    assert sol.clock_drift == pytest.approx(0.0, abs=1e-13)
    # and the generated Dopplers of the test sky have the same term (0.1 mm/s; the two take
    # the satellite at instants a fraction of a millisecond apart)
    for o, made in zip(ep.obs, obs):
        assert o.doppler == pytest.approx(made.doppler, abs=5e-4)  # Hz


def test_a_doppler_set_without_full_rank_gives_no_velocity():
    # four satellites at one elevation: the up component and the clock drift cannot be told
    # apart, and a least-squares routine still returns numbers
    el = np.radians(40.0)
    used = []
    for az in np.radians([0.0, 80.0, 170.0, 260.0]):
        e = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        s = SimpleNamespace(velocity=np.zeros(3), position=2e7 * e, clock_drift=0.0)
        used.append((SimpleNamespace(doppler=-1.0 / wavelength("G1C")), None, s, e))
    x = np.array([6.4e6, 0.0, 0.0, 0.0])
    assert pvt._velocity(x, used) is None
    # a fifth at another elevation settles it: 1 m/s of range rate on all is clock drift
    e = np.array([0.0, 0.0, 1.0])
    s = SimpleNamespace(velocity=np.zeros(3), position=2e7 * e, clock_drift=0.0)
    used.append((SimpleNamespace(doppler=-1.0 / wavelength("G1C")), None, s, e))
    np.testing.assert_allclose(pvt._velocity(x, used), [0.0, 0.0, 0.0, 1.0], atol=1e-9)


@pytest.mark.parametrize("mask", [20.0, 25.0, 26.0])
def test_a_cold_start_solves_what_a_seeded_start_solves(mask):
    # from the Earth's center the second iterate is some 1400 km above the receiver, where
    # a 25 degree mask leaves three of the six satellites: the mask waits for a position
    ephs = constellation()
    solved = 0
    for k in range(0, 600, 60):
        ep = truth_epoch(ephs, USUD, 1e-4, tow=TOW + 1.0 + k)
        seeded = solve_epoch(ep, ephs, None, mask, USUD + 5.0)
        cold = solve_epoch(ep, ephs, None, mask)
        if seeded is None:
            assert cold is None
            continue
        solved += 1
        assert cold is not None and cold.prns == seeded.prns, (mask, k)
        np.testing.assert_allclose(cold.position, seeded.position, atol=1e-6, rtol=0)
        assert cold.clock_bias == pytest.approx(seeded.clock_bias, abs=1e-14)
    assert solved == 10


def test_solve_epoch_without_doppler():
    ephs = constellation()
    sol = solve_epoch(truth_epoch(ephs, USUD, 0.0), ephs)
    np.testing.assert_allclose(sol.position, USUD, atol=1e-3, rtol=0)
    assert sol.velocity is None and sol.clock_drift is None


def test_zero_doppler_is_a_missing_observation():
    # RINEX writes a missing value as 0.000 and some readers keep it: a zero Doppler is
    # left out of the velocity solution, as RTKLIB leaves it out
    ephs = constellation()
    vel, ddtr = np.array([3.0, -4.0, 1.0]), 2e-9
    ep = truth_epoch(ephs, USUD, 1.5e-4, vel, ddtr)
    one = Epoch(ep.week, ep.tow, [replace(ep.obs[0], doppler=0.0)] + ep.obs[1:])
    sol = solve_epoch(one, ephs)
    np.testing.assert_allclose(sol.velocity, vel, atol=1e-3, rtol=0)
    none = Epoch(ep.week, ep.tow, [replace(o, doppler=0.0) for o in ep.obs])
    assert solve_epoch(none, ephs).velocity is None


def test_solve_epoch_without_coefficients_uses_rtklib_defaults():
    # a navigation file without GPSA/GPSB gets RTKLIB's default Klobuchar coefficients, so
    # the two solvers still agree on such files; the broadcast set, when present, is used
    ephs = constellation()
    ep = truth_epoch(ephs, USUD, 0.0, iono=IONO_DEFAULT)
    np.testing.assert_allclose(solve_epoch(ep, ephs, None).position, USUD, atol=1e-3, rtol=0)
    zeros = Ionosphere((0.0,) * 4, (0.0,) * 4)  # a file carrying all-zero lines, as RTKLIB reads it
    assert np.array_equal(solve_epoch(ep, ephs, zeros).position, solve_epoch(ep, ephs).position)
    strong = Ionosphere(tuple(3 * a for a in IONO.alpha), IONO.beta)
    ep = truth_epoch(ephs, USUD, 0.0, iono=strong)
    off = solve_epoch(ep, ephs, None).position  # the defaults leave meters, mostly up
    assert 1.0 < np.linalg.norm(off - USUD) < 30.0
    np.testing.assert_allclose(solve_epoch(ep, ephs, strong).position, USUD, atol=1e-3, rtol=0)


def test_solve_epoch_applies_the_elevation_mask():
    ephs = constellation()
    ep = truth_epoch(ephs, USUD, 0.0)
    lowest = min(ephs, key=lambda e: azimuth_elevation(USUD, satellite_state(e, TOW).position)[1])
    el = np.degrees(azimuth_elevation(USUD, satellite_state(lowest, TOW).position)[1])
    sol = solve_epoch(ep, ephs, mask_deg=el + 0.5)
    assert lowest.prn not in sol.prns and len(sol.prns) == 5


def test_solve_epoch_excludes_unhealthy_stale_and_unknown():
    ephs = constellation()
    ep = truth_epoch(ephs, USUD, 0.0)
    ephs[0] = replace(ephs[0], health=1)
    ephs[1] = replace(ephs[1], toe=TOW - 7300.0)
    ep = Epoch(ep.week, ep.tow, ep.obs + [Observation(7, 2.2e7, float("nan"), float("nan"), 40.0)])
    sol = solve_epoch(ep, ephs)
    assert sol.prns == (3, 4, 5, 6)
    np.testing.assert_allclose(sol.position, USUD, atol=1e-3, rtol=0)


def test_degenerate_records_and_geometry_lose_the_satellite_or_the_epoch_not_the_run():
    ephs = constellation()
    ep = truth_epoch(ephs, USUD, 0.0)
    ephs[0] = replace(ephs[0], sqrt_a=0.0)  # a blank orbit field in a navigation file
    ephs[1] = replace(ephs[1], e=float("nan"))
    sol = solve_epoch(ep, ephs)
    assert sol.prns == (3, 4, 5, 6)
    np.testing.assert_allclose(sol.position, USUD, atol=1e-3, rtol=0)
    # five copies of one observation: a singular normal matrix, no solution, no exception
    same = Epoch(ep.week, ep.tow, [ep.obs[0]] * 5)
    assert solve_epoch(same, constellation()) is None
    assert [s.tow for s in solve([same, ep], constellation())] == [TOW]


def test_solve_epoch_needs_four_satellites():
    ephs = constellation()[:3]
    assert solve_epoch(truth_epoch(ephs, USUD, 0.0), ephs) is None


def test_chi_square_threshold_is_rtklib_table():
    # RTKLIB's rounded table (alpha 0.001), not the exact quantiles, so the two solvers
    # accept and reject the same epochs at the boundaries
    assert [chi2_threshold(n) for n in (1, 2, 3, 10, 60, 100)] == [10.8, 13.8, 16.3, 29.6, 100, 149]
    assert chi2_threshold(1) < chi2.isf(0.001, 1) < 10.9


def test_solve_epoch_rejects_blunder():
    ephs = constellation()
    ep = truth_epoch(ephs, USUD, 0.0)
    o = ep.obs[2]
    bad = ep.obs[:2] + [replace(o, pseudorange=o.pseudorange + 1000.0)] + ep.obs[3:]
    assert (
        solve_epoch(Epoch(ep.week, ep.tow, bad), ephs) is None
    )  # chi-square, 2 degrees of freedom


def test_solve_converges_from_the_earth_centre_and_seeds_the_next_epoch():
    ephs = constellation()
    ep0 = truth_epoch(ephs, USUD, 1e-3)
    ep1 = truth_epoch(ephs, USUD + np.array([1.0, 2.0, 3.0]), 1e-3, tow=TOW + 2.0)
    # an epoch of three satellites between them has no fix and takes no seed away
    none = truth_epoch(ephs[:3], USUD, 1e-3, tow=TOW + 1.0)
    sols = solve([ep0, none, ep1], ephs)
    assert [s.tow for s in sols] == [TOW, TOW + 2.0]
    np.testing.assert_allclose(
        sols[1].position - sols[0].position, [1.0, 2.0, 3.0], atol=1e-3, rtol=0
    )
    # the seed saves iterations and decides nothing: the same epoch from the center, which
    # finds its first position without a mask, has the same fix
    cold = solve_epoch(ep1, ephs)
    np.testing.assert_allclose(sols[1].position, cold.position, atol=1e-6, rtol=0)
    assert sols[1].prns == cold.prns


def test_solve_skips_unsolvable_epochs():
    ephs = constellation()
    good = truth_epoch(ephs, USUD, 0.0)
    few = Epoch(good.week, good.tow + 1.0, good.obs[:3])
    sols = solve([good, few, good], ephs)
    assert [s.tow for s in sols] == [TOW, TOW]


def test_variance_floors_only_the_weight_term_at_five_degrees():
    # RTKLIB floors the elevation of its a priori error at 5 degrees but takes the
    # troposphere term at the raw elevation; below the mask both stay finite and positive
    def expected(el):
        s = np.sin(max(el, np.radians(5.0)))
        return 0.3**2 * (1 + 1 / s) + 2.4**2 + 0.3**2 + (0.3 / (np.sin(el) + 0.1)) ** 2

    for el in (np.radians(2.0), 0.0, -0.001, np.radians(15.0)):
        assert _variance(0, el, 0.0) == pytest.approx(expected(el), rel=1e-12)
    assert _variance(0, np.radians(2.0), 0.0) > _variance(0, np.radians(5.0), 0.0)
    assert _variance(0, np.radians(15.0), 0.0) < _variance(0, np.radians(5.0), 0.0)


def test_variance_gains_the_cn0_term_only_when_given_one():
    base = _variance(0, np.radians(40.0), 3.0)
    assert _variance(0, np.radians(40.0), 3.0, np.nan) == base
    # (1.5 m)^2 at 45 dB-Hz and ten times the variance for every 10 dB down, in numbers of
    # their own and not the solver's constants
    for cn0, term in ((45.0, 2.25), (35.0, 22.5), (55.0, 0.225)):
        assert _variance(0, np.radians(40.0), 3.0, cn0) - base == pytest.approx(term, rel=1e-9)


def _epoch_with_a_weak_biased_satellite(error=20.0, cn0=30.0):
    ephs = constellation()
    ep = truth_epoch(ephs, USUD, 1e-4)
    bad = replace(ep.obs[2], pseudorange=ep.obs[2].pseudorange + error, cn0=cn0)
    return ephs, Epoch(ep.week, ep.tow, ep.obs[:2] + [bad] + ep.obs[3:])


def test_cn0_weights_make_a_weak_satellite_count_for_less():
    ephs, ep = _epoch_with_a_weak_biased_satellite()
    by_elevation = solve_epoch(ep, ephs)
    by_cn0 = solve_epoch(ep, ephs, weights="cn0")
    assert by_cn0.prns == by_elevation.prns  # still in the solution, with less say
    off_elevation = np.linalg.norm(by_elevation.position - USUD)
    off_cn0 = np.linalg.norm(by_cn0.position - USUD)
    assert off_elevation > 5.0 and off_cn0 < 0.6 * off_elevation
    assert [s.position.tolist() for s in solve([ep], ephs, weights="cn0")] == [
        by_cn0.position.tolist()
    ]


def test_cn0_weights_without_cn0_values_are_rtklibs():
    ephs, ep = _epoch_with_a_weak_biased_satellite(cn0=np.nan)
    blank = Epoch(ep.week, ep.tow, [replace(o, cn0=np.nan) for o in ep.obs])
    a, b = solve_epoch(blank, ephs), solve_epoch(blank, ephs, weights="cn0")
    assert a.position.tolist() == b.position.tolist() and a.clock_bias == b.clock_bias


def test_unknown_weights_are_rejected():
    ephs = constellation()
    with pytest.raises(ValueError, match="weights"):
        solve_epoch(truth_epoch(ephs, USUD, 0.0), ephs, weights="snr")


def test_the_solver_converts_its_position_to_geodetic_once_per_iteration(monkeypatch):
    # the azimuths of an iteration are all taken from one receiver position: each is handed
    # the latitude, longitude and height of that iterate, converted once
    ephs = constellation()
    ep = truth_epoch(ephs, USUD, 1e-4)
    converted, inside, handed = [], [], []
    geodetic, azimuth = models.geodetic, models.azimuth_elevation

    def azimuth_recorded(rx, sat, rx_geodetic=None):
        handed.append((rx.copy(), rx_geodetic))
        return azimuth(rx, sat, rx_geodetic)

    monkeypatch.setattr(pvt, "geodetic", lambda xyz: converted.append(1) or geodetic(xyz))
    monkeypatch.setattr(models, "geodetic", lambda xyz: inside.append(1) or geodetic(xyz))
    monkeypatch.setattr(pvt, "azimuth_elevation", azimuth_recorded)
    fix = solve_epoch(ep, ephs)
    assert np.linalg.norm(fix.position - USUD) < 1.0
    assert len(converted) >= 2 and len(handed) == len(ephs) * len(converted)
    assert inside == []  # no azimuth converted the position again
    assert all(given == geodetic(rx) for rx, given in handed)  # and each got its own iterate's
