"""The model's standalone fix: against `pyrx`'s solver on the recorded sessions and on
skies made by hand, the fixes that cannot be had, and the forms its arithmetic keeps to."""

import ast
import inspect
from dataclasses import replace
from functools import cache
from math import cos, isfinite, pi, radians, sin, sqrt

import fix_cases
import numpy as np
import pytest
import record_sessions
from fix_cases import CLOCK, DRIFT, E_CLOCK, RX, TOW, VELOCITY, WEEK
from pyrx import models, orbits, pvt
from pyrx.gpstime import C_LIGHT
from pyrx.observations import Epoch, Observation

from fpgamodel import fix, session
from fpgamodel.fix import (
    FIX_DIVERGED,
    FIX_FEW,
    FIX_GDOP,
    FIX_OK,
    FIX_RESIDUAL,
    FIX_SIGNAL,
    Fix,
    FixState,
    solve,
)
from fpgamodel.store import Store

needs_captures = pytest.mark.needs_captures
POSITION, RANGE, SPEED = 1e-3, 3e-3, 1e-3  # m, m of range, m/s: the tolerances of a fix


def run(name: str) -> tuple[list[Fix], list[int]]:
    """A case's fixes on one state, and the passes each took."""
    sets, epochs = fix_cases.CASES[name]()
    store = Store()
    for e in sets:
        store.load(fix_cases.data_set(e))
    state = FixState()
    out, passes = [], []
    for epoch in epochs:
        out.append(solve(state, epoch, store))
        passes.append(state.passes)
    return out, passes


def prns(f: Fix, system: str = "G") -> list[int]:
    return [p for p in range(1, 33) if f.used.get(system, 0) >> (p - 1) & 1]


def numbers(f: Fix) -> list[float]:
    return [*f.position, *f.clock.values(), *f.velocity, f.drift]


def off(a, b) -> float:
    return sqrt(sum((x - y) ** 2 for x, y in zip(a, b, strict=True)))


def no_fix(f: Fix, status: int) -> None:
    assert f.status == status
    assert (f.used, f.clock) == ({}, {})
    assert f.position == f.velocity == (0.0, 0.0, 0.0) and f.drift == 0.0


def right(f: Fix, clock=None) -> None:
    """The fix is the receiver the case was measured at."""
    assert f.status == FIX_OK
    assert off(f.position, RX) < 1e-5
    assert f.clock == pytest.approx(clock or {"G": CLOCK}, abs=1e-5)
    assert off(f.velocity, VELOCITY) < 1e-5 and abs(f.drift - DRIFT) < 1e-5


def pyrx_epoch(e) -> Epoch:
    obs = [
        Observation(c.prn, c.pseudorange, 0.0, c.doppler, c.cn0)
        for c in e.cells
        if (c.system, c.signal) == ("G", FIX_SIGNAL["G"])
    ]
    return Epoch(e.week, e.ms / 1000.0, obs)


def same(f: Fix, sol) -> None:
    """The model's fix is `pyrx`'s solution inside the tolerances, or neither has one."""
    assert (f.status == FIX_OK) == (sol is not None), f
    if sol is None:
        return
    assert prns(f) == sorted(sol.prns)
    assert off(f.position, sol.position) < POSITION
    assert abs(f.clock["G"] - C_LIGHT * sol.clock_bias) < RANGE
    assert off(f.velocity, sol.velocity) < SPEED
    assert abs(f.drift - C_LIGHT * sol.clock_drift) < SPEED


# ---------------------------------------------------------------- the recorded sessions


@cache
def records(name: str):
    header, sets = session.read(record_sessions.session_file(name))
    streams = record_sessions.streams_of(record_sessions.parse(name)[0])
    return session.run(header, sets, streams, warm_sets() if header.warm else ())


def warm_sets() -> tuple:
    """The data sets the warm session starts with: those of the cold one's log."""
    return record_sessions.data_sets(record_sessions.log_file(record_sessions.COLD).read_bytes())


def against_pyrx(recs, warm=()) -> tuple[int, int]:
    """Hold every fix of a session's records to `pyrx`'s solver on the same observations
    and the data sets the blocks before the epoch give; (epochs, fixes)."""
    store = Store()
    for ds in warm:
        store.load(ds)
    x0 = None
    epochs = fixes = 0
    for (kind, content), after in zip(recs, [*recs[1:], (None, None)], strict=True):
        if kind == session.REC_BLOCK:
            store.block(content[1])
        if kind != session.REC_EPOCH:
            continue
        assert after[0] == session.REC_FIX, "an epoch without its fix"
        f = after[1]
        assert (f.ms, f.week) == (content.ms, content.week)
        ephs = [ds.eph for ds in store.current.values()]
        sol = pvt.solve_epoch(pyrx_epoch(content), ephs, store.iono(), x0=x0, weights="cn0")
        same(f, sol)
        epochs += 1
        if sol is not None:
            fixes += 1
            x0 = sol.position
    assert sum(kind == session.REC_FIX for kind, _ in recs) == epochs
    return epochs, fixes


@needs_captures
@pytest.mark.parametrize(("name", "counts"), [("parked-1s", (18, 1)), ("parked-100ms", (186, 18))])
def test_a_parked_session_s_fixes_are_pyrx_s(captures, name, counts):
    assert against_pyrx(records(name)) == counts


@needs_captures
def test_the_warm_session_fixes_from_its_first_epoch(captures):
    # its seven slots are tagged at its first epoch, and the sets it starts with name the
    # week; five satellites are above the mask
    recs = records(record_sessions.WARM)
    assert against_pyrx(recs, warm_sets()) == (18, 18)
    fixes = [c for kind, c in recs if kind == session.REC_FIX]
    assert {tuple(prns(f)) for f in fixes} == {(4, 16, 18, 26, 31)}


@needs_captures
@pytest.mark.parametrize("name", ["drive-1s", "drive-100ms"])
def test_the_drive_has_no_fix_on_either_side(captures, name):
    recs = records(name)
    epochs, fixes = against_pyrx(recs)
    assert epochs > 0 and fixes == 0
    assert {c.status for kind, c in recs if kind == session.REC_FIX} == {FIX_FEW}


# ---------------------------------------------------------------- skies made by hand


def test_six_satellites_give_the_receiver():
    (f,), _ = run("six")
    right(f)
    assert len(prns(f)) == 6 and (f.ms, f.week) == (TOW * 1000, WEEK)


def test_four_satellites_are_enough():
    (f,), _ = run("four")
    right(f)


@pytest.mark.parametrize("name", ["six", "four", "noisy", "one-low", "moving", "bunched"])
def test_a_made_sky_s_fixes_are_pyrx_s(name):
    sets, epochs = fix_cases.CASES[name]()
    fixes, _ = run(name)
    x0 = None
    for f, e in zip(fixes, epochs, strict=True):
        sol = pvt.solve_epoch(pyrx_epoch(e), sets, None, x0=x0, weights="cn0")
        same(f, sol)
        if sol is not None:
            assert off(f.position, sol.position) < 1e-6
            x0 = sol.position


def test_the_weights_are_the_command_s_with_the_strength_term():
    # on pseudoranges meters off, the solution moves by meters with the weights
    sets, (e,) = fix_cases.CASES["noisy"]()
    (f,), _ = run("noisy")
    plain = pvt.solve_epoch(pyrx_epoch(e), sets, None, weights="rtklib")
    by_cn0 = pvt.solve_epoch(pyrx_epoch(e), sets, None, weights="cn0")
    assert off(plain.position, by_cn0.position) > 0.5
    assert off(f.position, by_cn0.position) < 1e-6


def test_a_fix_that_cannot_be_had():
    # three satellites, and four cells of three
    for name in ("three", "twice-three"):
        (f,), _ = run(name)
        no_fix(f, FIX_FEW)
    # one satellite twice counts once, by its first cell
    (f,), _ = run("twice-five")
    right(f)
    assert len(prns(f)) == 5
    # a pseudorange of 9e9 m: no fix, by the residuals or because the solution left the sky
    (f,), _ = run("wrong-tag")
    assert f.status in (FIX_RESIDUAL, FIX_FEW, FIX_DIVERGED)
    no_fix(f, f.status)
    # a root of the axis of 0: the store does not give the set
    (f,), _ = run("no-axis")
    right(f)
    assert len(prns(f)) == 5
    # five satellites in one patch of the sky
    (f,), _ = run("bunched")
    no_fix(f, FIX_GDOP)
    # the satellites and the receiver in one plane: the unknowns are not determined, which
    # shows as a pivot of the normal equations or as the GDOP
    (f,), _ = run("in-a-plane")
    assert f.status in (FIX_GDOP, FIX_DIVERGED)
    no_fix(f, f.status)


def test_an_orbit_that_is_no_gps_orbit_gives_no_nan():
    # an eccentricity of 0.99: the satellite has no position where the iteration for its
    # place on the orbit does not settle, and a place far from where it is where it does
    left_out = 0
    for k in range(16):
        (f,), _ = run(f"eccentric-{k}")
        assert all(isfinite(v) for v in numbers(f))
        sets, _ = fix_cases.CASES[f"eccentric-{k}"]()
        if fix.satellite(sets[2], TOW - 0.07) is None:
            right(f)
            assert sets[2].prn not in prns(f) and len(prns(f)) == 5
            left_out += 1
        else:
            assert f.status != FIX_OK
            no_fix(f, f.status)
    assert left_out > 0


def test_a_good_epoch_after_those_without_a_fix_starts_from_the_center():
    fixes, passes = run("cannot-then-can")
    assert [f.status for f in fixes[:2]] == [FIX_FEW, fixes[1].status] != [FIX_FEW, FIX_OK]
    right(fixes[2])
    _, (from_the_center,) = run("six")
    assert passes[2] == from_the_center


def test_the_fix_is_seeded_by_the_last():
    fixes, passes = run("moving")
    for f in fixes:
        right(f)
    # the first goes out from the Earth's center, the next from the fix before
    # (a seeded fix: a pass for the clock, one for a step under the limit, one to see it)
    assert passes[1] < passes[0] and passes[2] == passes[1] == 3


def test_the_passes_are_bounded():
    for name in fix_cases.CASES:
        fixes, passes = run(name)
        assert max(passes) <= 2 * (fix.FIX_MAX_ITER + 1)
        for f in fixes:
            assert f.status in (FIX_OK, FIX_FEW, FIX_GDOP, FIX_RESIDUAL, FIX_DIVERGED)
            assert all(isfinite(v) for v in numbers(f))


def test_a_second_system_adds_a_clock_and_needs_a_satellite_more():
    (f,), _ = run("two-systems-4-2")
    right(f, {"G": CLOCK, "E": E_CLOCK})
    assert (len(prns(f)), len(prns(f, "E"))) == (4, 2)
    (f,), _ = run("two-systems-4-1")
    right(f, {"G": CLOCK, "E": E_CLOCK})
    (f,), _ = run("two-systems-3-1")
    no_fix(f, FIX_FEW)
    # a system whose satellites are all under the mask has no clock in the fix
    (f,), _ = run("second-system-low")
    right(f)
    assert f.used == {"G": f.used["G"]}


def test_a_satellite_under_the_mask_is_left_out():
    sets, _ = fix_cases.CASES["one-low"]()
    assert radians(6.0) < fix_cases.seen(sets[-1])[1] < radians(fix.FIX_MASK_DEG)
    (f,), _ = run("one-low")
    right(f)
    assert prns(f) == sorted(e.prn for e in sets[:-1])


def test_health_and_the_fit_interval_reach_the_fix_through_the_store():
    sets, _ = fix_cases.CASES["unhealthy"]()
    (f,), _ = run("unhealthy")
    right(f)
    assert prns(f) == sorted(e.prn for e in sets if e.health == 0)
    # two hours and a second after the reference time only the set of the long fit is left
    (f,), _ = run("past-its-fit")
    no_fix(f, FIX_FEW)

    class Refusing(Store):
        def usable(self, system, prn, week, tow):
            return None if prn == sets[0].prn else super().usable(system, prn, week, tow)

    sets, (epoch,) = fix_cases.CASES["six"]()
    store = Refusing()
    for e in sets:
        store.load(fix_cases.data_set(e))
    f = solve(FixState(), epoch, store)
    assert prns(f) == sorted(e.prn for e in sets[1:])


def test_a_satellite_needs_a_bit_among_those_used():
    # Galileo's PRNs go on to 36; a system's satellites used are a mask of 32 bits
    sets, (e,) = fix_cases.CASES["two-systems-4-2"]()
    last = sets[-1]
    assert (last.system, fix.MAX_PRN) == ("E", 32)
    cells = tuple(
        replace(c, prn=33) if (c.system, c.prn) == ("E", last.prn) else c for c in e.cells
    )
    store = Store()
    for s in (*sets[:-1], replace(last, prn=33)):
        store.load(fix_cases.data_set(s))
    assert store.usable("E", 33, WEEK, float(TOW)) is not None
    f = solve(FixState(), replace(e, cells=cells), store)
    right(f, {"G": CLOCK, "E": E_CLOCK})
    assert (len(prns(f)), f.used["E"].bit_count()) == (4, 1)


def test_an_accuracy_index_below_zero_counts_as_zero():
    # no decoded set has one (the field is four bits); a set from outside might
    def fixed(ura: int) -> list[float]:
        sets, (e,) = fix_cases.CASES["noisy"]()
        store = Store()
        for s in sets:
            store.load(fix_cases.data_set(replace(s, ura=ura)))
        f = solve(FixState(), e, store)
        assert f.status == FIX_OK
        return numbers(f)

    assert fixed(-1) == fixed(0) != fixed(3)


def test_an_epoch_without_a_week_has_no_fix():
    (f,), _ = run("no-week")
    no_fix(f, FIX_FEW)
    assert f.week is None


def test_a_strength_that_is_not_a_number_gets_no_term():
    sets, (e,) = fix_cases.CASES["noisy"]()
    nan = float("nan")
    cells = tuple(type(c)(c.system, c.prn, c.signal, c.pseudorange, None, c.doppler, nan, 0, 0, 0)
                  for c in e.cells)  # fmt: skip
    store = Store()
    for s in sets:
        store.load(fix_cases.data_set(s))
    f = solve(FixState(), type(e)(e.seq, e.sample, e.ms, e.week, cells), store)
    plain = pvt.solve_epoch(pyrx_epoch(e), sets, None, weights="rtklib")
    assert off(f.position, plain.position) < 1e-6


# ---------------------------------------------------------------- the parts, against pyrx's


def test_a_satellite_s_place_and_clock_are_pyrx_s():
    for k, e in enumerate(fix_cases.sky(8)):
        for t in (TOW - 7000.0, TOW - 0.07, TOW + 1234.5 + k, TOW + 7000.0):
            ours = fix.satellite(e, t)
            ref = orbits.satellite_state(e, t)
            assert off(ours[0], ref.position) < 1e-6
            assert off(ours[1], ref.velocity) < 1e-6
            assert abs(ours[2] - ref.clock) < 1e-18 and abs(ours[3] - ref.clock_drift) < 1e-18
    # across the end of the week
    e = fix_cases.eph(5, 1.0, 2.0, toe=604_000.0, toc=604_000.0)
    assert off(fix.satellite(e, 500.0)[0], orbits.satellite_state(e, 500.0).position) < 1e-6


def test_the_place_on_the_earth_is_pyrx_s():
    for x in (RX, RX * 1.01, RX * 0.97, np.array([0.0, 0.0, 6.4e6]), np.array([6.4e6, 0, 0]),
              np.array([-3e6, 4e6, -4.5e6]), RX * 3.0):  # fmt: skip
        lat, lon, h = fix.geodetic(x)
        n = fix.WGS84_A / sqrt(1.0 - fix.WGS84_E2 * sin(lat) ** 2)
        back = [
            (n + h) * cos(lat) * cos(lon),
            (n + h) * cos(lat) * sin(lon),
            (n * (1.0 - fix.WGS84_E2) + h) * sin(lat),
        ]
        assert off(back, x) < 1e-8
        # (the library `pyrx` asks is a meter off three radii out and exact on the ground)
        ref = models.geodetic(x)
        if abs(h) < 1e3:
            assert abs(lat - ref[0]) < 1e-13 and abs(h - ref[2]) < 1e-8
            assert abs(lon - ref[1]) < 1e-13 or abs(lat) > 1.57


def test_the_direction_and_the_delays_are_pyrx_s():
    lat, lon, _ = fix.geodetic(RX)
    for el_, _, omega0, m0 in fix_cases.CANDIDATES[::7]:
        if el_ < radians(2.0):
            continue
        s = orbits.satellite_state(fix_cases.eph(1, omega0, m0), TOW - 0.07).position
        az, el = fix.direction(RX, s, lat, lon)
        ref = models.azimuth_elevation(RX, s)
        assert abs(az - ref[0]) < 1e-11 and abs(el - ref[1]) < 1e-11
        assert 0.0 <= az < 2 * pi
        for tow in (0.0, 43_000.0, TOW, 604_799.0):
            ours = fix.klobuchar(pvt.IONO_DEFAULT, lat, lon, az, el, tow)
            assert abs(ours - models.klobuchar(pvt.IONO_DEFAULT, lat, lon, az, el, tow)) < 1e-9
        for height in (-200.0, -50.0, 0.0, 300.0, 9000.0, 20000.0):
            ours = fix.saastamoinen(lat, height, el)
            assert abs(ours - models.saastamoinen(lat, height, el)) < 1e-9
        for ura, cn0 in ((0, 45.0), (3, 28.5), (15, 51.0), (2, float("nan"))):
            ours = fix.variance(ura, el, 3.1, cn0)
            assert ours == pytest.approx(pvt._variance(ura, el, 3.1, cn0), rel=1e-13)


def test_the_solver_of_the_normal_equations():
    rng = np.random.default_rng(7)
    for n in (4, 5):
        a = rng.normal(size=(9, n))
        normal, rhs = a.T @ a, a.T @ rng.normal(size=9)
        x = fix.cholesky_solve(n, normal.tolist(), rhs.tolist())
        assert np.allclose(x, np.linalg.solve(normal, rhs), rtol=1e-11, atol=0.0)
        assert fix.inverse_trace(n, normal.tolist()) == pytest.approx(
            np.trace(np.linalg.inv(normal)), rel=1e-11
        )
    # a pivot at or under zero, and one that is not a number
    flat = [[1.0, 1.0], [1.0, 1.0]]
    assert fix.cholesky_solve(2, flat, [1.0, 1.0]) is None
    assert fix.inverse_trace(2, flat) is None
    assert fix.cholesky_solve(2, [[float("nan"), 0.0], [0.0, 1.0]], [1.0, 1.0]) is None


def test_the_constants_are_pyrx_s():
    assert (fix.FIX_MASK_DEG, fix.FIX_MAX_GDOP, fix.FIX_MAX_ITER) == (15.0, 30.0, 10)
    assert (fix.FIX_MASK_DEG, fix.FIX_MAX_GDOP, fix.FIX_MAX_ITER) == (
        pvt.ELEVATION_MASK,
        pvt.MAX_GDOP,
        pvt.MAX_ITER,
    )
    assert (FIX_OK, FIX_FEW, FIX_GDOP, FIX_RESIDUAL, FIX_DIVERGED) == (0, 1, 2, 3, 4)
    assert FIX_SIGNAL == {"G": "L1CA", "E": "E1"}


def test_the_calls_the_fix_may_make():
    """The library gives the fix `sqrt`, `sin`, `cos`, `atan2`, `exp` and `pow` and the
    exact `fmod`, `isfinite` and `isnan`; a power is a product or `pow`, never the operator."""
    tree = ast.parse(inspect.getsource(fix))
    imported = {
        (node.module, alias.name)
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }
    from_math = {name for module, name in imported if module == "math"}
    assert from_math == {"atan2", "cos", "exp", "fmod", "isfinite", "isnan", "pow", "sin", "sqrt"}
    assert not any(isinstance(n, ast.Import) for n in ast.walk(tree))
    assert {module.split(".")[0] for module, _ in imported} == {"dataclasses", "math", "pyrx", "fpgamodel"}  # fmt: skip
    assert not any(isinstance(n, ast.Pow) for n in ast.walk(tree))
    called = {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}  # fmt: skip
    assert not called & {"sum", "hypot", "abs", "round", "divmod"}
