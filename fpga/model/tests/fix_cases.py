"""Skies made by hand for the fix: data sets on invented orbits, a receiver at an invented
place, and the pseudoranges and Dopplers that receiver would measure, computed with
`pyrx`'s orbit and atmosphere functions.

A case is a function that returns the data sets a store is loaded with and the epochs a
fix is asked for, in order, on one state. The model's fix is held to the cases here, and
every build of the core to the model.
"""

from dataclasses import replace
from math import asin, atan2, cos, pi, radians, sin, sqrt

import numpy as np
from pyrx.ephemeris import Ephemeris
from pyrx.gpstime import C_LIGHT
from pyrx.models import azimuth_elevation, geodetic, geometric_range, klobuchar, saastamoinen
from pyrx.orbits import OMEGA_E, satellite_clock, satellite_state
from pyrx.pvt import IONO_DEFAULT, LAMBDA_L1

from fpgamodel.fix import FIX_SIGNAL
from fpgamodel.obs import Cell, EpochRecord
from fpgamodel.store import DataSet

WEEK = 2400
TOW = 208_800  # s of the week: the sets' reference time and the first epoch
INCLINATION = radians(55.0)
# the receiver: 40 degrees north, 100 degrees west, 300 m up
_LAT, _LON, _H = radians(40.0), radians(-100.0), 300.0
_N = 6378137.0 / sqrt(1.0 - 6.69437999014e-3 * sin(_LAT) ** 2)
RX = np.array(
    [
        (_N + _H) * cos(_LAT) * cos(_LON),
        (_N + _H) * cos(_LAT) * sin(_LON),
        (_N * (1.0 - 6.69437999014e-3) + _H) * sin(_LAT),
    ]
)
CLOCK = 4321.0  # m, the receiver clock's error
E_CLOCK = 4351.0  # m, the same against the second system's time
VELOCITY = np.array([3.0, -4.0, 1.5])  # m/s
DRIFT = 87.5  # m/s


def eph(prn: int, omega0: float, m0: float, system: str = "G", **changed) -> Ephemeris:
    """A data set on a near-circular orbit of GPS's size, `omega0` and `m0` in rad."""
    made = Ephemeris(
        prn=prn, wn=WEEK % 1024, code_l2=1, ura=0, health=0, iodc=prn, l2p=0,
        tgd=(prn - 16) * 1e-9, toc=float(TOW), af2=0.0, af1=prn * 1e-12, af0=prn * 1e-5,
        iode=prn, crs=20.0, delta_n=4.5e-9, m0=m0, cuc=1e-6, e=0.01, cus=5e-6,
        sqrt_a=5153.7, toe=float(TOW), fit=0, aodo=0.0, cic=1e-7, omega0=omega0, cis=-1e-7,
        i0=INCLINATION, crc=250.0, omega=0.6, omega_dot=-8e-9, idot=1e-10, system=system,
    )  # fmt: skip
    return replace(made, **changed)


def data_set(e: Ephemeris) -> DataSet:
    return DataSet(e, TOW - 18, WEEK)


def seen(e: Ephemeris, tow: float = TOW, x=RX) -> tuple[float, float]:
    """Azimuth and elevation (rad) of the satellite from `x`."""
    return azimuth_elevation(x, satellite_state(e, tow - 0.07).position)


def measure(
    e: Ephemeris, tow: float, x=RX, clock=CLOCK, v=VELOCITY, drift=DRIFT, iono=IONO_DEFAULT
):
    """The pseudorange (m) and the L1 Doppler (Hz) of the satellite at a receiver at `x`
    with the clock error `clock`, moving at `v` with the clock drift `drift`, under the
    ionosphere parameters `iono`."""
    lat, lon, h = geodetic(x)
    p = 2.2e7
    for _ in range(5):
        t = tow - p / C_LIGHT
        s = satellite_state(e, t - satellite_clock(e, t))
        rho, los = geometric_range(x, s.position)
        az, el = azimuth_elevation(x, s.position, (lat, lon, h))
        delay = klobuchar(iono, lat, lon, az, el, tow) + saastamoinen(lat, h, el)
        p = rho + clock - C_LIGHT * s.clock + C_LIGHT * e.tgd + delay
    rate = los @ (s.velocity - v) + OMEGA_E / C_LIGHT * (
        s.velocity[0] * x[1] + s.position[0] * v[1] - s.velocity[1] * x[0] - s.position[1] * v[0]
    )
    return p, -(rate + drift - C_LIGHT * s.clock_drift) / LAMBDA_L1


def cell(e: Ephemeris, tow: float, cn0: float = 45.0, **how) -> Cell:
    p, doppler = measure(e, tow, **how)
    return Cell(e.system, e.prn, FIX_SIGNAL[e.system], p, None, doppler, cn0, 0, 0, False)


def epoch(cells, tow: float = TOW, week: int | None = WEEK) -> EpochRecord:
    return EpochRecord(0, 0, round(tow * 1000), week, tuple(cells))


def _candidates() -> list[tuple[float, float, float, float]]:
    """(elevation, azimuth, omega0, m0) of the orbits of a grid, highest first."""
    out = []
    for i in range(12):
        for j in range(18):
            omega0, m0 = i * pi / 6, j * pi / 9
            az, el = seen(eph(1, omega0, m0))
            out.append((el, az, omega0, m0))
    return sorted(out, reverse=True)


CANDIDATES = _candidates()


def _apart(a, b) -> float:
    """The angle between two directions given as (elevation, azimuth, ...)."""
    c = sin(a[0]) * sin(b[0]) + cos(a[0]) * cos(b[0]) * cos(a[1] - b[1])
    return atan2(sqrt(max(0.0, 1.0 - c * c)), c)


def sky(n: int, first_prn: int = 3, system: str = "G", above: float = 25.0, skip: int = 0):
    """`n` data sets of satellites above `above` degrees, spread over the sky: the highest
    one (the `skip`-th highest), then each time the one farthest from those taken."""
    up = [c for c in CANDIDATES if c[0] > radians(above)]
    taken = [up[skip]]
    while len(taken) < n:
        taken.append(max(up, key=lambda c: min(_apart(c, t) for t in taken)))
    return [eph(first_prn + 2 * k, c[2], c[3], system) for k, c in enumerate(taken)]


def low(prn: int = 30) -> Ephemeris:
    """A data set of a satellite between 6 and 12 degrees up."""
    _, _, omega0, m0 = next(c for c in CANDIDATES if radians(6.0) < c[0] < radians(12.0))
    return eph(prn, omega0, m0)


def plane(tilt_deg: float) -> list[Ephemeris]:
    """Five data sets on one orbit whose plane is `tilt_deg` degrees of right ascension off
    the plane that holds the receiver."""
    node = atan2(RX[1], RX[0]) + asin(
        -RX[2] * cos(INCLINATION) / (sin(INCLINATION) * sqrt(RX[0] ** 2 + RX[1] ** 2))
    )
    omega0 = node + OMEGA_E * TOW + radians(tilt_deg)
    orbit = [eph(1, omega0, j * pi / 12) for j in range(24)]
    orbit = sorted((e for e in orbit if seen(e)[1] > radians(20.0)), key=lambda e: -seen(e)[1])
    assert len(orbit) >= 5
    return [eph(3 + 2 * k, omega0, e.m0) for k, e in enumerate(orbit[:5])]


def _epochs(sets, tows=(TOW,), **how):
    return [epoch([cell(e, t, **how) for e in sets], t) for t in tows]


def three():
    sets = sky(3)
    return sets, _epochs(sets)


def four():
    sets = sky(4)
    return sets, _epochs(sets)


def six():
    sets = sky(6)
    return sets, _epochs(sets)


def twice_three():
    """Four cells of three satellites."""
    sets = sky(3)
    cells = [cell(e, TOW) for e in sets]
    return sets, [epoch([cells[0], cells[0], cells[1], cells[2]])]


def twice_five():
    """Six cells of five satellites, the second of one a kilometer off."""
    sets = sky(5)
    cells = [cell(e, TOW) for e in sets]
    c = cells[1]
    other = Cell(c.system, c.prn, c.signal, c.pseudorange + 1e3, None, c.doppler, c.cn0, 0, 0, 0)
    return sets, [epoch([cells[0], c, other, *cells[2:]])]


def wrong_tag():
    """Six satellites, one pseudorange of 9e9 m."""
    sets = sky(6)
    cells = [cell(e, TOW) for e in sets]
    c = cells[2]
    cells[2] = Cell(c.system, c.prn, c.signal, 9e9, None, c.doppler, c.cn0, 0, 0, False)
    return sets, [epoch(cells)]


def eccentric(m0: float):
    """Six satellites; the data set of one says an eccentricity of 0.99 at the mean
    anomaly `m0`, its cell is the true orbit's."""
    sets = sky(6)
    cells = [cell(e, TOW) for e in sets]
    bad = eph(sets[2].prn, sets[2].omega0, m0, e=0.99)
    return [*sets[:2], bad, *sets[3:]], [epoch(cells)]


def no_axis():
    """Six satellites; the data set of one says a root of the axis of 0."""
    sets = sky(6)
    cells = [cell(e, TOW) for e in sets]
    bad = eph(sets[2].prn, sets[2].omega0, sets[2].m0, sqrt_a=0.0)
    return [*sets[:2], bad, *sets[3:]], [epoch(cells)]


def in_a_plane(tilt_deg: float = 0.0):
    sets = plane(tilt_deg)
    return sets, _epochs(sets)


def bunched(spread_deg: float = 8.0):
    """Five satellites in one patch of the sky, `spread_deg` degrees of right ascension
    and of mean anomaly about the highest one."""
    _, _, omega0, m0 = CANDIDATES[0]
    step = radians(spread_deg)
    around = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))
    sets = [eph(3 + 2 * k, omega0 + i * step, m0 + j * step) for k, (i, j) in enumerate(around)]
    return sets, _epochs(sets)


def cannot_then_can():
    """Epochs without a fix (three satellites, a wrong tag), then a good one."""
    sets = sky(6)
    cells = [cell(e, TOW + 2) for e in sets]
    c = cells[2]
    wrong = Cell(c.system, c.prn, c.signal, 9e9, None, c.doppler, c.cn0, 0, 0, False)
    return sets, [
        epoch([cell(e, TOW) for e in sets[:3]], TOW),
        epoch([*cells[:2], wrong, *cells[3:]], TOW + 2),
        epoch([cell(e, TOW + 4) for e in sets], TOW + 4),
    ]


def two_systems(gps: int, galileo: int):
    """`gps` and `galileo` satellites, the second system's time `E_CLOCK - CLOCK` off."""
    g = sky(gps)
    e = sky(galileo, first_prn=2, system="E", skip=1)
    cells = [cell(s, TOW) for s in g] + [cell(s, TOW, clock=E_CLOCK) for s in e]
    return g + e, [epoch(cells)]


def second_system_low():
    """Four GPS satellites and one of the second system, which is under the mask."""
    g = sky(4)
    under = low()
    e = eph(2, under.omega0, under.m0, "E")
    return [*g, e], [epoch([cell(s, TOW) for s in g] + [cell(e, TOW, clock=E_CLOCK)])]


def one_low():
    sets = [*sky(5), low()]
    return sets, _epochs(sets)


def unhealthy():
    sets = sky(6)
    cells = [cell(e, TOW) for e in sets]
    bad = eph(sets[4].prn, sets[4].omega0, sets[4].m0, health=1)
    return [*sets[:4], bad, sets[5]], [epoch(cells)]


def past_its_fit():
    """Six satellites two hours and a second after the sets' reference time; one set says
    the longer fit interval."""
    sets = sky(6)
    long = eph(sets[0].prn, sets[0].omega0, sets[0].m0, fit=1)
    sets = [long, *sets[1:]]
    return sets, _epochs(sets, (TOW + 7201,))


def moving():
    """Three epochs a second apart of a receiver that keeps its place (the Dopplers are a
    moving one's)."""
    sets = sky(7)
    return sets, _epochs(sets, (TOW, TOW + 1, TOW + 2))


def noisy():
    """Seven satellites at unequal strengths with errors of meters on the pseudoranges."""
    sets = sky(7)
    cells = []
    for k, e in enumerate(sets):
        c = cell(e, TOW, cn0=30.0 + 3.0 * k)
        p = c.pseudorange + (-1) ** k * (1.0 + 0.6 * k)
        cells.append(Cell(c.system, c.prn, c.signal, p, None, c.doppler + k, c.cn0, 0, 0, 0))
    return sets, [epoch(cells)]


def no_week():
    sets = sky(6)
    return sets, [epoch([cell(e, TOW) for e in sets], week=None)]


CASES = {
    "three": three,
    "four": four,
    "six": six,
    "twice-three": twice_three,
    "twice-five": twice_five,
    "wrong-tag": wrong_tag,
    **{f"eccentric-{k}": (lambda k=k: eccentric(k * pi / 8)) for k in range(16)},
    "no-axis": no_axis,
    "in-a-plane": in_a_plane,
    "bunched": bunched,
    "cannot-then-can": cannot_then_can,
    "two-systems-4-2": lambda: two_systems(4, 2),
    "two-systems-4-1": lambda: two_systems(4, 1),
    "two-systems-3-1": lambda: two_systems(3, 1),
    "second-system-low": second_system_low,
    "one-low": one_low,
    "unhealthy": unhealthy,
    "past-its-fit": past_its_fit,
    "moving": moving,
    "noisy": noisy,
    "no-week": no_week,
}
