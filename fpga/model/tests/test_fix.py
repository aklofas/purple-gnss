"""The model's standalone fix: against `pyrx`'s solver on the recorded sessions and on
skies made by hand, the fixes that cannot be had, and the forms its arithmetic keeps to."""

import ast
import inspect
from dataclasses import replace
from functools import cache
from math import cos, inf, isfinite, nextafter, pi, radians, sin, sqrt

import fix_cases
import numpy as np
import pytest
import record_sessions
from fix_cases import CLOCK, DRIFT, E_CLOCK, RX, TOW, VELOCITY, WEEK
from pyrx import models, orbits, pvt
from pyrx.ephemeris import Ionosphere
from pyrx.gpstime import C_LIGHT
from pyrx.lnav import encode_subframe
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
from fpgamodel.nav import Block
from fpgamodel.store import Store

needs_captures = pytest.mark.needs_captures
# m, m of range, m/s: the tolerances of a fix against `pyrx`'s solution of the same
# epoch. The two differ in the order of their sums and in the satellites' velocities
# (central differences here); the fixes of the recorded sessions are within 2e-8 m and
# 1.1e-5 m/s.
POSITION, RANGE, SPEED = 1e-6, 1e-6, 1e-4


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


def held(sets) -> Store:
    store = Store()
    for e in sets:
        store.load(fix_cases.data_set(e))
    return store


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


def place(latitude: float, longitude: float, height: float) -> np.ndarray:
    """ECEF (m) of a place given in degrees and in m over the ellipsoid."""
    lat, lon = radians(latitude), radians(longitude)
    n = fix.WGS84_A / sqrt(1.0 - fix.WGS84_E2 * sin(lat) ** 2)
    return np.array(
        [
            (n + height) * cos(lat) * cos(lon),
            (n + height) * cos(lat) * sin(lon),
            (n * (1.0 - fix.WGS84_E2) + height) * sin(lat),
        ]
    )


def overhead(x, count: int = 8) -> list:
    """Data sets of `count` satellites over the mask at `x`, from the highest down."""
    orbit = [
        (fix_cases.seen(fix_cases.eph(1, omega0, m0), x=x)[1], omega0, m0)
        for _, _, omega0, m0 in fix_cases.CANDIDATES
    ]
    up = sorted(o for o in orbit if o[0] > radians(fix.FIX_MASK_DEG))[::-1]
    step = len(up) // count
    return [fix_cases.eph(3 + 2 * k, o, m) for k, (_, o, m) in enumerate(up[::step][:count])]


def later(sets, to: float) -> list:
    """The same sky at the time `to` of the week: the sets' reference times moved there."""
    turned = orbits.OMEGA_E * (to - TOW)
    return [replace(s, toe=float(to), toc=float(to), omega0=s.omega0 + turned) for s in sets]


def fixed_at(x, sets, tow=TOW, **how) -> Fix:
    """The fix of the satellites `sets` measured at `x` at the time `tow`: it is there."""
    e = fix_cases.epoch([fix_cases.cell(s, tow, x=x, **how) for s in sets], tow)
    f = solve(FixState(), e, held(sets))
    assert f.status == FIX_OK and off(f.position, x) < 1e-5
    return f


def page(alpha, beta) -> Block:
    """A subframe 4 page 18 with the ionosphere parameters."""
    fields = {"page_sv_id": 56}
    fields.update({f"alpha{i}": v for i, v in enumerate(alpha)})
    fields.update({f"beta{i}": v for i, v in enumerate(beta)})
    return Block(4, 0, 4, 4806, 0, 0, encode_subframe(4, 4806, fields))


def gdop(sets) -> float:
    """The GDOP of the satellites at the receiver, worked out apart from the fix."""
    rows = []
    for e in sets:
        to = orbits.satellite_state(e, TOW - 0.07).position - RX
        rows.append([*(-to / np.linalg.norm(to)), 1.0])
    rows = np.array(rows)
    return sqrt(np.trace(np.linalg.inv(rows.T @ rows)))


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
        (f,), (passes,) = run(name)
        no_fix(f, FIX_FEW)
        assert passes == 0  # the satellites are counted before a pass is made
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


def test_a_set_whose_field_overflows_has_no_position():
    # a set from outside passes the store's test with a field so large or so small that
    # the satellite's time, its anomaly, an angle or its place is no number: it has no
    # position, and the other five give the fix
    at = TOW + 100
    sets = fix_cases.sky(6)
    e = fix_cases.epoch([fix_cases.cell(s, at) for s in sets], at)
    right(solve(FixState(), e, held(sets)))
    for change in (
        {"sqrt_a": 1e-52},  # the mean motion is an infinity
        {"sqrt_a": 1e155},  # the axis is
        {"delta_n": 1e307},  # the mean anomaly overflows 100 s from the reference time
        {"af1": 1e307},  # the clock's polynomial is an infinity: so is the time
        {"af2": 1e305},
        {"omega": 1e308},  # twice the argument of latitude
        {"idot": 1e307},  # the inclination
        {"omega_dot": 1e307},  # the node
    ):
        odd = replace(sets[2], **change)
        assert fix.satellite(odd, at - 0.07) is None, change
        store = held([*sets[:2], odd, *sets[3:]])
        assert store.usable("G", odd.prn, WEEK, float(at)) is not None
        f = solve(FixState(), e, store)
        right(f)
        assert odd.prn not in prns(f) and len(prns(f)) == 5, change


def test_a_c_n0_whose_term_overflows_weighs_nothing():
    # no channel gives a C/N0 of -4,000 dB-Hz; its term of the variance is an infinity,
    # the satellite's weight nothing, and the fix is the other satellites'
    assert fix.variance(0, 1.0, 0.0, -3000.0) < inf
    assert fix.variance(0, 1.0, 0.0, -3037.0) == fix.variance(0, 1.0, 0.0, -4000.0) == inf
    sets = fix_cases.sky(6)
    cells = [fix_cases.cell(s, TOW) for s in sets]
    faint = [replace(c, cn0=-4000.0) if k == 2 else c for k, c in enumerate(cells)]
    f = solve(FixState(), fix_cases.epoch(faint, TOW), held(sets))
    assert f.status == FIX_OK and all(isfinite(v) for v in numbers(f))
    assert off(f.position, RX) < 1e-5 and len(prns(f)) == 6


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
    # nor has an orbit a place whose axis is so short that its cube is nothing, though the
    # store gives the set; an axis of a meter has one
    sets, (e,) = fix_cases.CASES["six"]()
    short = replace(sets[2], sqrt_a=1e-60)
    assert fix.satellite(short, TOW - 0.07) is None
    assert fix.satellite(replace(sets[2], sqrt_a=1.0), TOW - 0.07) is not None
    store = held([*sets[:2], short, *sets[3:]])
    assert store.usable("G", short.prn, WEEK, float(TOW)) is not None
    f = solve(FixState(), e, store)
    right(f)
    assert short.prn not in prns(f) and len(prns(f)) == 5
    # the satellite with an axis of a meter is used: its range fits no receiver
    no_fix(
        solve(FixState(), e, held([*sets[:2], replace(sets[2], sqrt_a=1.0), *sets[3:]])),
        FIX_DIVERGED,
    )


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
    fresh = FixState()
    assert fresh.position is None and fresh.passes == 0  # before its first fix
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


def test_a_lone_satellite_of_the_second_system_first_in_the_epoch():
    for gps in (4, 3):
        sets, (e,) = fix_cases.two_systems(gps, 1)
        f = solve(FixState(), replace(e, cells=(e.cells[-1], *e.cells[:-1])), held(sets))
        if gps == 4:
            right(f, {"G": CLOCK, "E": E_CLOCK})
        else:
            no_fix(f, FIX_FEW)


def test_a_system_that_sets_leaves_no_unknown_behind():
    sets, (e,) = fix_cases.two_systems(4, 1)
    state, store = FixState(), held(sets)
    right(solve(state, e, store), {"G": CLOCK, "E": E_CLOCK})
    # the next epoch has the first system's four alone: enough for its four unknowns
    alone = fix_cases.epoch([fix_cases.cell(s, TOW + 1) for s in sets[:4]], TOW + 1)
    right(solve(state, alone, store))


def test_a_cell_of_another_signal_is_no_satellite():
    # a satellite's pilot cell, 9 m off: alone, and before the satellite's L1 cell
    sets = fix_cases.sky(7)
    cells = [fix_cases.cell(s, TOW) for s in sets]
    pilot = replace(cells[6], signal="L5", pseudorange=cells[6].pseudorange + 9.0)
    f = solve(FixState(), fix_cases.epoch([*cells[:6], pilot]), held(sets))
    right(f)
    assert prns(f) == sorted(s.prn for s in sets[:6])
    f = solve(FixState(), fix_cases.epoch([pilot, *cells]), held(sets))
    right(f)
    assert len(prns(f)) == 7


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
    # the first and the last bit are PRN 1 and PRN 32
    six = fix_cases.sky(6)
    sets = [replace(six[0], prn=1), replace(six[1], prn=32), *six[2:]]
    epoch = fix_cases.epoch([fix_cases.cell(s, TOW) for s in sets])
    f = solve(FixState(), epoch, held(sets))
    right(f)
    assert prns(f) == sorted(s.prn for s in sets) and f.used["G"] >> 31 == f.used["G"] & 1 == 1
    # a satellite outside a system's PRNs has no place in the store
    for system, prn in (("G", 0), ("G", 33), ("E", 0), ("E", 37), ("R", 1)):
        with pytest.raises(ValueError):
            held([replace(six[0], system=system, prn=prn)])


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


def test_a_satellite_on_the_mask_is_taken():
    # a sixth satellite is brought to the mask by halving its argument of perigee down to
    # two neighbors of which one is in the fix, on one orbit after another a single step
    # of the mean anomaly apart: it is in the fix when its elevation at the fix is the
    # mask or more, and on many of the orbits that elevation is the mask to the bit
    five = fix_cases.sky(5)
    cells = [fix_cases.cell(e, TOW) for e in five]
    mask = radians(fix.FIX_MASK_DEG)

    def taken(omega0: float, m0: float, omega: float) -> tuple[bool, float]:
        """Whether the sixth satellite is in the fix, and its elevation at the fix."""
        # (with no clock polynomial its time of transmission is the epoch's less the range)
        sixth = fix_cases.eph(30, omega0, m0, omega=omega, af0=0.0, af1=0.0)
        c = fix_cases.cell(sixth, TOW)
        f = solve(FixState(), fix_cases.epoch([*cells, c]), held([*five, sixth]))
        assert f.status == FIX_OK
        place = fix.satellite(sixth, TOW - c.pseudorange / C_LIGHT)[0]
        lat, lon, _ = fix.geodetic(f.position)
        return 30 in prns(f), fix.direction(f.position, place, lat, lon)[1]

    _, _, omega0, m0 = min(fix_cases.CANDIDATES, key=lambda c: abs(c[0] - mask))
    on_the_mask, under, over = 0, 0.55, 0.65
    if taken(omega0, m0, under)[0]:
        under, over = over, under
    for _ in range(24):
        assert taken(omega0, m0, over)[0] and not taken(omega0, m0, under)[0]
        while nextafter(under, over) != over:
            middle = (under + over) / 2.0
            if taken(omega0, m0, middle)[0]:
                over = middle
            else:
                under = middle
        for omega in (under, over):
            used, el = taken(omega0, m0, omega)
            assert used == (el >= mask)
            on_the_mask += el == mask
        m0 = nextafter(m0, inf)
        wider = 64.0 * (over - under)
        under, over = under - wider, over + wider
    assert on_the_mask > 8


def test_the_earth_begins_over_6000_km_from_the_center():
    # a receiver 370 km under the ground: 6000 km from the center or nearer, the fix is
    # the solution of the geometry alone, with the satellite under the mask in it
    sets, _ = fix_cases.CASES["one-low"]()
    store, low = held(sets), sets[-1].prn
    up = RX / sqrt(RX @ RX)

    def fixed(cells) -> tuple[bool, float]:
        """Whether the low satellite is in the fix, and the fix's distance from the center."""
        f = solve(FixState(), fix_cases.epoch(cells), store)
        x = f.position
        return low in prns(f), sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2])

    # the receiver is brought to the limit by halving its radius
    inside, outside = 6e6 - 100.0, 6e6 + 100.0
    while outside - inside > 2e-8:
        middle = (inside + outside) / 2.0
        if fixed([fix_cases.cell(e, TOW, x=up * middle) for e in sets])[0]:
            inside = middle
        else:
            outside = middle
    cells = [fix_cases.cell(e, TOW, x=up * inside) for e in sets]

    def stepped(k: int, steps: int):
        """The cells with the pseudorange of one moved by so many of its last places."""
        p = cells[k].pseudorange
        last_place = nextafter(p, inf) - p
        return [*cells[:k], replace(cells[k], pseudorange=p + steps * last_place), *cells[k + 1 :]]

    # and the fix across it by the pseudorange that moves it least, a hundredth of its own
    # step or so: halved to two neighbors, then by single last places for a hundred on
    # either side. Each fix is then a few last places from the limit, on one side or the
    # other as the rounding has it, and some are on it to the bit
    here = fixed(cells)[1]
    least = min(range(len(cells)), key=lambda k: abs(fixed(stepped(k, 4096))[1] - here))
    under, over = -8192, 8192
    if not fixed(stepped(least, under))[0]:
        under, over = over, under
    assert fixed(stepped(least, under))[0] and not fixed(stepped(least, over))[0]
    while abs(over - under) > 1:
        middle = (under + over) // 2
        if fixed(stepped(least, middle))[0]:
            under = middle
        else:
            over = middle
    on_the_limit = 0
    for steps in range(under - 100, under + 100):
        used, r = fixed(stepped(least, steps))
        assert abs(r - 6e6) < 1e-7 and used == (r <= 6e6)
        on_the_limit += r == 6e6
    assert on_the_limit > 2


def test_an_estimate_at_a_satellite_ends_the_fix():
    # a data set that has its satellite at the Earth's center at its reference time (a
    # circle whose radius its harmonic takes away again), and a pseudorange of nothing
    # then: the first pass, from the center, is at the satellite
    five = fix_cases.sky(5)
    cells = [fix_cases.cell(e, TOW) for e in five]
    nothing = replace(cells[0], prn=30, pseudorange=0.0, doppler=0.0)
    axis = five[0].sqrt_a * five[0].sqrt_a

    def centered(lift: float):
        return fix_cases.eph(
            30, 0.0, 0.0, e=0.0, omega=0.0, cuc=0.0, crc=lift - axis, af0=0.0, af1=0.0, tgd=0.0
        )

    assert fix.satellite(centered(0.0), float(TOW))[0] == (0.0, 0.0, 0.0)
    state = FixState()
    f = solve(state, fix_cases.epoch([*cells, nothing]), held([*five, centered(0.0)]))
    no_fix(f, FIX_DIVERGED)
    assert state.passes == 1
    # half a meter from the center it is not at it, and the passes go on
    assert off(fix.satellite(centered(0.5), float(TOW))[0], (0.0, 0.0, 0.0)) == 0.5
    solve(state, fix_cases.epoch([*cells, nothing]), held([*five, centered(0.5)]))
    assert state.passes > 1


def test_a_system_s_clock_is_solved_from_nothing_when_its_satellite_rises():
    # a satellite of the second system, alone of its system, a little over the mask at
    # the receiver and under it three meters away, from where the fix starts: the first
    # pass has no row of that system, the second has, and with a receiver on that
    # system's time the second's step is under the limit
    five = fix_cases.sky(5)
    mask = radians(fix.FIX_MASK_DEG)
    _, az, omega0, m0 = min(fix_cases.CANDIDATES, key=lambda c: abs(c[0] - mask))
    lat, lon, _ = fix.geodetic(RX)
    north = np.array([-sin(lat) * cos(lon), -sin(lat) * sin(lon), cos(lat)])
    east = np.array([-sin(lon), cos(lon), 0.0])
    away = RX - 3.0 * (cos(az) * north + sin(az) * east)

    def risen(omega: float):
        """The satellite, its cell at the receiver, and its elevation there and away."""
        e = fix_cases.eph(7, omega0, m0, "E", omega=omega, af0=0.0, af1=0.0)
        c = fix_cases.cell(e, TOW, clock=0.0)
        place = fix.satellite(e, TOW - c.pseudorange / C_LIGHT)[0]
        at = [fix.direction(x, place, *fix.geodetic(x)[:2])[1] for x in (RX, away)]
        return e, c, at

    under, over = 0.55, 0.65
    if risen(under)[2][0] > mask:
        under, over = over, under
    for _ in range(40):
        middle = (under + over) / 2.0
        if risen(middle)[2][0] < mask + 1.5e-7:
            under = middle
        else:
            over = middle
    rising, cell, (here, there) = risen(over)
    assert there < mask - 1e-7 and mask + 1e-7 < here

    store, state = held([*five, rising]), FixState()
    first = solve(state, fix_cases.epoch([fix_cases.cell(e, TOW, x=away) for e in five]), store)
    assert first.status == FIX_OK and off(first.position, away) < 1e-5
    f = solve(state, fix_cases.epoch([*(fix_cases.cell(e, TOW) for e in five), cell]), store)
    assert f.status == FIX_OK and off(f.position, RX) < 1e-5
    assert f.used["E"] == 1 << 6 and abs(f.clock["E"]) < 1e-5
    assert state.passes == 3


def test_as_many_rows_as_unknowns_have_no_test_of_their_residuals():
    # five satellites, the fifth a hundred meters long and so near the mask that the last
    # pass alone finds it under it: the fix is the solution of the five with the rows of
    # four, which have nothing to be tested against, and it stands as `pyrx`'s does
    four = fix_cases.sky(4)
    cells = [fix_cases.cell(e, TOW) for e in four]
    mask = radians(fix.FIX_MASK_DEG)
    _, _, omega0, m0 = min(fix_cases.CANDIDATES, key=lambda c: abs(c[0] - mask))

    def fixed(omega: float):
        fifth = fix_cases.eph(30, omega0, m0, omega=omega)
        long = fix_cases.cell(fifth, TOW)
        long = replace(long, pseudorange=long.pseudorange + 100.0)
        epoch = fix_cases.epoch([*cells, long])
        return solve(FixState(), epoch, held([*four, fifth])), epoch, [*four, fifth]

    # over the mask the five fail the test of their residuals; far under it the four are
    # the receiver
    over, under = 0.55, 0.65
    no_fix(fixed(over)[0], FIX_RESIDUAL)
    right(fixed(under)[0])
    while nextafter(over, under) != under:
        middle = (over + under) / 2.0
        if fixed(middle)[0].status == FIX_RESIDUAL:
            over = middle
        else:
            under = middle
    f, epoch, sets = fixed(over + 1000 * (under - over))
    assert f.status == FIX_OK and len(prns(f)) == 4 and 50.0 < off(f.position, RX) < 70.0
    same(f, pvt.solve_epoch(pyrx_epoch(epoch), sets, None, weights="cn0"))


def test_the_limit_of_the_geometry_is_a_gdop_of_30():
    # five satellites in a patch of the sky 15.0 and 15.1 degrees wide: the GDOP, worked
    # out apart from the fix, is a little over 30 and a little under
    sets, (e,) = fix_cases.bunched(15.0)
    assert 30.0 < gdop(sets) < 30.3
    no_fix(solve(FixState(), e, held(sets)), FIX_GDOP)
    sets, (e,) = fix_cases.bunched(15.1)
    assert 29.7 < gdop(sets) < 30.0
    right(solve(FixState(), e, held(sets)))


def test_the_limit_of_the_geometry_is_met_where_the_gdop_is_30():
    # by halving between the two patches, 44 times: the patch at which the fix's answer
    # changes is the one whose GDOP is 30
    least, most = 15.0, 15.1
    for _ in range(44):
        mid = (least + most) / 2.0
        sets, (e,) = fix_cases.bunched(mid)
        if solve(FixState(), e, held(sets)).status == FIX_OK:
            most = mid
        else:
            least = mid
    assert most - least < 1e-13
    assert abs(gdop(fix_cases.bunched(most)[0]) - 30.0) < 1e-3


def test_the_eleventh_pass_is_the_last():
    # the pseudorange of the satellite under the mask is made thousands of kilometers
    # longer: the solution of the geometry alone, which has that satellite in it, closes
    # in slowly
    sets, (e,) = fix_cases.CASES["one-low"]()
    store = held(sets)

    def fixed(longer: float) -> tuple[Fix, int]:
        low = replace(e.cells[-1], pseudorange=e.cells[-1].pseudorange + longer)
        state = FixState()
        return solve(state, replace(e, cells=(*e.cells[:-1], low)), store), state.passes

    # by 4000 km: its tenth step is the first under the limit, which the eleventh pass
    # sees, and the solution proper is the receiver
    f, passes = fixed(4e6)
    right(f)
    assert passes > fix.FIX_MAX_ITER + 1
    # by 6000 km: the eleventh step would be, which a twelfth pass would see
    f, passes = fixed(6e6)
    no_fix(f, FIX_DIVERGED)
    assert passes == fix.FIX_MAX_ITER + 1


def test_a_step_of_nothing_is_a_step_under_the_limit():
    # pseudoranges that are, to the bit, what the fix's own parts give at its last place
    # with a clock of nothing: the first pass of the next fix has nothing to add, and the
    # second sees a step under the limit
    sets = [replace(e, tgd=0.0, af0=0.0, af1=0.0) for e in fix_cases.sky(6)]
    store, state = held(sets), FixState()
    cells = [fix_cases.cell(e, TOW) for e in sets]
    first = solve(state, fix_cases.epoch(cells), store)
    right(first)
    x = first.position
    lat, lon, h = fix.geodetic(x)
    own = []
    for e, c in zip(sets, cells, strict=True):
        p = c.pseudorange
        for _ in range(3):  # the time of transmission follows the range
            place, _, clock, _ = fix.satellite(e, TOW - p / C_LIGHT)
            dx, dy, dz = place[0] - x[0], place[1] - x[1], place[2] - x[2]
            turn = fix.OMEGA_E * (place[0] * x[1] - place[1] * x[0]) / C_LIGHT
            az, el = fix.direction(x, place, lat, lon)
            dion = fix.klobuchar(pvt.IONO_DEFAULT, lat, lon, az, el, float(TOW))
            dtrp = fix.saastamoinen(lat, h, el)
            p = sqrt(dx * dx + dy * dy + dz * dz) + turn - C_LIGHT * clock + dion + dtrp
        own.append(replace(c, pseudorange=p))
    second = solve(state, fix_cases.epoch(own), store)
    assert second.status == FIX_OK and state.passes == 2
    assert second.position == first.position and second.clock == {"G": 0.0}


def test_the_store_s_ionosphere_parameters_reach_the_fix():
    # the sky of "six" ten and a half hours later in the day, at ten to two of the local
    # afternoon, when the ionosphere's delay has its cosine term
    later = TOW + 37_800
    sets = [
        replace(s, toe=float(later), toc=float(later), omega0=s.omega0 + orbits.OMEGA_E * 37_800)
        for s in fix_cases.sky(6)
    ]
    epoch = fix_cases.epoch([fix_cases.cell(s, later) for s in sets], later)

    def fixed(alpha=None, beta=None) -> Fix:
        store = held(sets)
        if alpha is not None:
            fields = {"page_sv_id": 56}
            fields.update({f"alpha{i}": v for i, v in enumerate(alpha)})
            fields.update({f"beta{i}": v for i, v in enumerate(beta)})
            assert store.block(Block(4, 0, 4, 4806, 0, 0, encode_subframe(4, 4806, fields))) == 0
            assert store.iono() == Ionosphere(alpha, beta)
        return solve(FixState(), epoch, store)

    # the cells were measured with the parameters the fix takes when the store has none
    without, zeros = fixed(), (0.0, 0.0, 0.0, 0.0)
    right(without)
    assert numbers(fixed(zeros, zeros)) == numbers(without)  # a page of zeros is none
    other = fixed((20 * 2.0**-30, 0.0, 0.0, 0.0), (45 * 2.0**11, 0.0, 0.0, 0.0))
    assert other.status == FIX_OK and off(other.position, RX) > 0.1
    # a page whose fourth amplitude or fourth period alone is not zero is a page
    for alpha, beta in (((0.0, 0.0, 0.0, 2.0**-24), zeros), (zeros, (0.0, 0.0, 0.0, 2.0**16))):
        assert numbers(fixed(alpha, beta)) != numbers(without)


def test_a_fix_in_the_evening():
    # half past eight of the local evening, when the delay has no cosine term
    to = 97_800
    right(fixed_at(RX, later(fix_cases.sky(6), to), to))


@pytest.mark.parametrize("latitude", [80.0, 70.0])
def test_a_receiver_far_north_in_the_afternoon(latitude):
    # ten to two of the local afternoon: the pierce points' latitude is bounded while the
    # delay has its cosine term
    to = TOW + 37_800
    x = place(latitude, -100.0, 300.0)
    fixed_at(x, later(overhead(x), to), to)


def test_the_ionosphere_s_local_time_runs_from_midnight():
    # parameters with a period of 149,504 s, and two epochs: the local time at the first
    # satellite's pierce point is half a second before midnight and half a second after
    iono = Ionosphere((21 * 2.0**-30, 0.0, 0.0, 0.0), (73 * 2.0**11, 0.0, 0.0, 0.0))
    sets = later(fix_cases.sky(6), 24_000)
    lat, lon = radians(40.0), radians(-100.0)
    for past in (-0.5, 0.5):
        tow = 24_000.0
        for _ in range(6):
            az, el = fix_cases.seen(sets[0], tow)
            psi = 0.0137 / (el / pi + 0.11) - 0.022
            phi = min(max(lat / pi + psi * cos(az), -0.416), 0.416)
            east = lon / pi + psi * sin(az) / cos(phi * pi)
            tow = round((past - 43_200.0 * east) * 1000) / 1000
        assert abs(43_200.0 * east + tow - past) < 2e-3 and abs(tow - 24_000) < 3_000
        store = held(sets)
        assert store.block(page(iono.alpha, iono.beta)) == 0 and store.iono() == iono
        e = fix_cases.epoch([fix_cases.cell(s, tow, iono=iono) for s in sets], tow)
        right(solve(FixState(), e, store))


@pytest.mark.parametrize(("latitude", "longitude"), [(0.0, 120.0), (-60.0, 0.0)])
def test_a_receiver_on_the_equator_and_in_the_south(latitude, longitude):
    x = place(latitude, longitude, 300.0)
    fixed_at(x, overhead(x))


def test_the_latitude_s_last_round_reaches_the_fix():
    # a place at which the last of the latitude's eight rounds still moves its last bit,
    # and that bit one of the fix
    x = place(-8.444617333367773, 113.73728946707394, 4408.234540875219)
    fixed_at(x, overhead(x))


@pytest.mark.parametrize("height", [10_000.5, 9_998.0, -99.5, -100.5])
def test_a_receiver_at_the_limits_of_the_atmosphere(height):
    # half a meter over 10 km and two meters under it, half a meter on either side of
    # 100 m under the ellipsoid
    f = fixed_at(place(40.0, -100.0, height), fix_cases.sky(6))
    assert abs(fix.geodetic(f.position)[2] - height) < 1e-5


@pytest.mark.parametrize("before", [43_082, 41_000])
def test_a_set_is_used_half_a_day_from_its_reference_time(before):
    # sets of the longest fit, and a receiver half a turn round the Earth's axis, which
    # has their sky half a sidereal day before their reference time
    x = np.array([-RX[0], -RX[1], RX[2]])
    long = [replace(s, fit=1, iodc=1021 + k % 3) for k, s in enumerate(fix_cases.sky(6))]
    up = [s for s in long if fix_cases.seen(s, TOW - before, x)[1] > radians(20.0)]
    assert len(up) >= 5
    fixed_at(x, up, TOW - before)


@pytest.mark.parametrize("past", [0.43, -0.57])
def test_a_clock_s_reference_time_half_a_week_from_the_orbit_s(past):
    # the time of transmission is half a second on either side of half a week before the
    # clock's reference time; a rate a hundred times the usual shows which way it counts
    sets = [replace(s, toc=TOW + 302_400.0 + past, af1=s.af1 * 100) for s in fix_cases.sky(6)]
    right(fixed_at(RX, sets))


def test_a_doppler_that_is_no_number_leaves_no_fix():
    # the position is had, and the velocity does not settle
    sets, (e,) = fix_cases.CASES["six"]()
    cells = (e.cells[0], replace(e.cells[1], doppler=float("nan")), *e.cells[2:])
    no_fix(solve(FixState(), replace(e, cells=cells), held(sets)), FIX_DIVERGED)


def test_the_limit_of_the_residuals_is_pyrx_s():
    # one pseudorange of six is made longer. Where `pyrx`'s solver gives up is found by
    # halving, and a millimeter on either side of it the fix does as `pyrx` does
    sets, (e,) = fix_cases.CASES["six"]()
    store = held(sets)

    def longer(by: float):
        cell = replace(e.cells[2], pseudorange=e.cells[2].pseudorange + by)
        return replace(e, cells=(*e.cells[:2], cell, *e.cells[3:]))

    fits, fails = 0.0, 100.0  # m
    while fails - fits > 1e-6:
        middle = (fits + fails) / 2.0
        if pvt.solve_epoch(pyrx_epoch(longer(middle)), sets, None, weights="cn0") is None:
            fails = middle
        else:
            fits = middle
    assert 20.0 < fits < 30.0
    assert solve(FixState(), longer(fits - 1e-3), store).status == FIX_OK
    no_fix(solve(FixState(), longer(fails + 1e-3), store), FIX_RESIDUAL)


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
    # a clock with a square term, on an orbit more eccentric than any satellite's
    e = fix_cases.eph(5, 1.0, 2.0, e=0.3, af2=2.0**-55)
    for t in (TOW - 7000.0, TOW + 7000.0):
        ours, ref = fix.satellite(e, t), orbits.satellite_state(e, t)
        assert off(ours[0], ref.position) < 1e-6 and abs(ours[2] - ref.clock) < 1e-18


def test_a_time_is_brought_within_half_a_week_of_the_reference_time():
    # a set on a circular orbit whose clock gains a second a second: its clock's error is
    # the time since the reference time as the orbit and the clock are given it
    e = fix_cases.eph(5, 1.0, 2.0, e=0.0, af0=0.0, af1=1.0, toe=302_400.0, toc=302_400.0)

    def since(t: float) -> float:
        return fix.satellite(e, t)[2]

    # half a week before is itself, half a week after is half a week before
    assert [since(t) for t in (-0.5, 0.0, 0.5)] == [302_399.5, -302_400.0, -302_399.5]
    assert [since(t) for t in (604_799.5, 604_800.0, 604_800.5)] == [302_399.5, -302_400.0, -302_399.5]  # fmt: skip
    assert [since(t) for t in (302_399.5, 302_400.0, 302_400.5)] == [-0.5, 0.0, 0.5]
    # and to the bit as `pyrx` brings it, which adds the half week before it takes it off
    for t in (0.123456789, 123_456.789012345, 211_111.111111111, 567_890.987654321):
        assert since(t) == orbits.wrap_week(t - e.toc)


def test_the_tenth_step_of_kepler_s_equation_is_the_last():
    # on an orbit nearly as eccentric as a parabola, Newton's steps from the mean anomaly
    # shrink slowly at first. At this anomaly the ninth is of 1e-10 rad and the tenth the
    # first under the limit: the place is the orbit's
    t = TOW - 0.07
    settled = fix_cases.eph(9, 1.0, 0.027, e=0.99)
    assert off(fix.satellite(settled, t)[0], orbits.satellite_state(settled, t).position) < 1e-6
    # at this one the tenth step is of 1e-8 rad, and an eleventh would be the first under
    # the limit: no place, and the fix is that of the other five
    sets, (e,) = fix_cases.CASES["six"]()
    late = fix_cases.eph(sets[2].prn, sets[2].omega0, 0.0015, e=0.999)
    assert fix.satellite(late, t) is None
    assert isfinite(orbits.satellite_state(late, t).position.sum())
    f = solve(FixState(), e, held([*sets[:2], late, *sets[3:]]))
    right(f)
    assert late.prn not in prns(f) and len(prns(f)) == 5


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


def test_the_height_is_that_of_the_eighth_round():
    # the rounds end by trading the height's last bit back and forth: here the seventh
    # and the ninth give 467.0291298702359 m. (Roots, products and quotients alone are in
    # the height, which every library rounds alike.)
    assert fix.geodetic((3_955_000.0, -2_897_000.0, -4_067_000.0))[2] == 467.0291298693046


def test_the_azimuth_runs_from_north_through_east():
    # from the equator at longitude zero, where up is x, east is y and north is z
    x = (fix.WGS84_A, 0.0, 0.0)

    def seen(east: float, north: float, up: float = 0.0) -> tuple[float, float]:
        return fix.direction(x, (x[0] + up, east, north), 0.0, 0.0)

    assert seen(0.0, 1.0) == (0.0, 0.0)  # due north, on the horizon
    assert seen(1.0, 2.0)[0] == pytest.approx(0.4636476090008061, abs=1e-15)
    assert seen(1.0, 0.0)[0] == pytest.approx(pi / 2, abs=1e-15)
    assert seen(0.0, -1.0)[0] == pytest.approx(pi, abs=1e-15)
    assert seen(-1.0, 0.0)[0] == pytest.approx(3 * pi / 2, abs=1e-15)
    assert seen(-1.0, 2.0)[0] == pytest.approx(2 * pi - 0.4636476090008061, abs=1e-15)
    assert seen(0.0, 1.0, 1.0)[1] == pytest.approx(pi / 4, abs=1e-15)
    assert seen(0.0, 1.0, -1.0)[1] == pytest.approx(-pi / 4, abs=1e-15)


def test_the_limits_of_the_ionosphere_s_model():
    def delay(iono, lat, lon, az, el, tow) -> float:
        ours = fix.klobuchar(iono, lat, lon, az, el, tow)
        assert abs(ours - models.klobuchar(iono, lat, lon, az, el, tow)) < 1e-9
        return ours

    zeros = (0.0, 0.0, 0.0, 0.0)
    # at and under the horizon there is none
    assert delay(pvt.IONO_DEFAULT, 0.7, 0.0, 0.0, 0.0, 50_400.0) == 0.0
    assert delay(pvt.IONO_DEFAULT, 0.7, 0.0, 0.0, -0.5, 50_400.0) == 0.0
    # the cosine term is there while the phase is inside 1.57 rad on either side of two in
    # the afternoon. A satellite due north of longitude zero has its local time from the
    # time of the week alone, and this period puts the phase on 1.57 five hours away
    period = 2.0 * fix.PI * 18_000.0 / 1.57
    assert 2.0 * fix.PI * 18_000.0 / period == 1.57 and period > 72_000.0
    day, night = Ionosphere((2e-8, 0.0, 0.0, 0.0), (period, 0.0, 0.0, 0.0)), Ionosphere(zeros, (period, 0.0, 0.0, 0.0))  # fmt: skip
    for inside, on, outside in ((32_401.0, 32_400.0, 32_399.0), (68_399.0, 68_400.0, 68_401.0)):
        dark = delay(night, 0.7, 0.0, 0.0, 1.0, on)
        assert delay(day, 0.7, 0.0, 0.0, 1.0, inside) > dark
        assert delay(day, 0.7, 0.0, 0.0, 1.0, on) == dark
        assert delay(day, 0.7, 0.0, 0.0, 1.0, outside) == dark
    # the local time is counted from 0 to a day: at 90 degrees west, half a second before
    # local midnight is late evening (inside the term of a period this long), midnight
    # and half a second after it are early morning
    long = (150_000.0, 0.0, 0.0, 0.0)
    day, night = Ionosphere((2e-8, 0.0, 0.0, 0.0), long), Ionosphere(zeros, long)
    dark = delay(night, 0.7, -fix.PI / 2.0, 0.0, 1.0, 21_600.0)
    assert delay(day, 0.7, -fix.PI / 2.0, 0.0, 1.0, 21_599.5) > dark
    assert delay(day, 0.7, -fix.PI / 2.0, 0.0, 1.0, 21_600.0) == dark
    assert delay(day, 0.7, -fix.PI / 2.0, 0.0, 1.0, 21_600.5) == dark
    # an amplitude below zero counts as zero
    below = Ionosphere((-1e-8, 0.0, 0.0, 0.0), long)
    assert delay(below, 0.7, 0.0, 0.0, 1.0, 50_400.0) == delay(night, 0.7, 0.0, 0.0, 1.0, 50_400.0)
    # the point under the ionosphere stops at 0.416 half circles of latitude: nearer a
    # pole than that the receiver's latitude no longer counts
    sloped = Ionosphere((2e-8, 1e-8, 0.0, 0.0), long)
    for pole, az in ((1.0, 0.0), (-1.0, pi)):
        at = [delay(sloped, lat * pole, 0.0, az, 1.0, 50_400.0) for lat in (1.0, 1.05, 1.4, 1.45)]
        assert at[0] != at[1] and at[1] != at[2] and at[2] == at[3]


def test_the_limits_of_the_standard_atmosphere():
    lat = radians(40.0)

    def delay(height: float, el: float = radians(30.0)) -> float:
        ours = fix.saastamoinen(lat, height, el)
        assert abs(ours - models.saastamoinen(lat, height, el)) < 1e-9
        return ours

    # from 100 m under the ellipsoid to it the delay of the ellipsoid, under that none
    ground = delay(0.0)
    assert ground > 4.0
    assert [delay(h) for h in (-100.5, -100.0, -99.5)] == [0.0, ground, ground]
    # up to 10 km a delay, over that none
    assert delay(9_999.5) > delay(10_000.0) > 1.0 and delay(10_000.5) == 0.0
    # and none at or under the horizon
    assert delay(300.0, 0.0) == 0.0 and delay(300.0, -0.5) == 0.0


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
    assert (FIX_OK, FIX_FEW, FIX_GDOP, FIX_RESIDUAL, FIX_DIVERGED) == (0, 1, 2, 3, 4)
    assert FIX_SIGNAL == {"G": "L1CA", "E": "E1"}


def test_the_calls_the_fix_may_make():
    """The library gives the fix `sqrt`, `sin`, `cos`, `atan2`, `exp` and `pow`, the exact
    `fmod`, `isfinite` and `isnan` and the infinity; a power is a product or `pow`, never
    the operator, and a remainder is `fmod`, never `%` or `//` (whose results take the
    divisor's sign where C's take the dividend's). From `pyrx` it takes constants and the
    two records of a data set, no function."""
    tree = ast.parse(inspect.getsource(fix))
    imported = {
        (node.module, alias.name)
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }
    from_math = {name for module, name in imported if module == "math"}
    assert from_math == {"atan2", "cos", "exp", "fmod", "inf", "isfinite", "isnan", "pow", "sin", "sqrt"}  # fmt: skip
    assert not any(isinstance(n, ast.Import) for n in ast.walk(tree))
    assert {module.split(".")[0] for module, _ in imported} == {"dataclasses", "math", "pyrx", "fpgamodel"}  # fmt: skip
    assert not any(isinstance(n, (ast.Pow, ast.Mod, ast.FloorDiv)) for n in ast.walk(tree))
    from_pyrx = {name for module, name in imported if module.split(".")[0] == "pyrx"}
    assert from_pyrx == {
        "URA_BOUNDS", "Ephemeris", "Ionosphere", "C_LIGHT", "WEEK_S", "_DT", "F_REL", "F_REL_GAL",
        "MU_GAL", "MU_GPS", "OMEGA_E", "_CHI2", "_CONVERGED_POS", "_CONVERGED_VEL", "_ERR_BRDCI",
        "_ERR_CBIAS", "_ERR_CODE", "_ERR_SAAS", "_MIN_EL_WEIGHT", "_ON_EARTH", "CN0_REF",
        "CN0_SIGMA", "ELEVATION_MASK", "IONO_DEFAULT", "LAMBDA_L1", "MAX_GDOP", "MAX_ITER",
    }  # fmt: skip
    called = {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}  # fmt: skip
    assert not called & {"sum", "hypot", "abs", "round", "divmod"}
