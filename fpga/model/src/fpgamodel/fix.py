"""A standalone fix of one epoch: position, the receiver clock against each system's time,
velocity and clock drift, by least squares on the epoch's pseudoranges and Dopplers.

It is `pyrx.pvt.solve_epoch`'s sequence with the weights of the `pyrx-pvt` command (the
C/N0 term on the receiver's own C/N0), written so that another language can repeat it
operation for operation. The sequence:

- The satellites. Of each system the cells of its signal on 1575.42 MHz (`FIX_SIGNAL`), in
  the epoch's order, a satellite's first cell alone; a satellite needs a PRN of 1 to
  `MAX_PRN` (its bit among the satellites used), a finite pseudorange P, a data set the
  store gives for the epoch's time (`Store.usable`: health, accuracy and the fit interval
  are the store's business) and a position. The time of
  transmission is `t = tow - P / c`, less the clock polynomial at `t`; there the position,
  the clock with the relativistic term, and the velocity and the clock's drift as central
  differences over 1 ms (`satellite`). Without a week there is no satellite.
- The unknowns are the position and one clock for each system that has a satellite in the
  pass, in the order of `FIX_SIGNAL`; a fix needs as many satellites as unknowns.
- The start. From the last fix's position with the clocks at zero; without one, from the
  Earth's center by a solution of the geometry alone (every satellite, equal weights, no
  atmosphere), whose position and clocks start the solution proper.
- A pass (`FIX_MAX_ITER` + 1 at most): the residuals at the estimate; when the last step
  was under 0.1 mm they are the solution's, else the normal equations are solved and the
  step added. An estimate farther than 6,000 km from the center leaves out the satellites
  under 15 degrees and applies the Klobuchar and Saastamoinen delays and the variances.
- The checks: with more satellites than unknowns the weighted squares of the residuals
  against RTKLIB's table; the GDOP of the solution's satellites against 30.
- The velocity and the drift from the Dopplers of the solution's satellites, with equal
  weights, iterated until a step is under 1e-6 m/s.

The arithmetic (the contract a C repeats line for line):

- binary64 throughout, every expression in the order written here, left to right. A
  square or a cube is a product; a sum runs in the order of the satellites.
- The library gives `sqrt`, which every library rounds correctly, and `sin`, `cos`,
  `atan2`, `exp` and `pow`, which two libraries may round differently in the last place: a
  fix on the same library is the same doubles, and a fix on another has values inside
  tolerances and, in every run compared so far, the same status and satellites (a test
  that falls within a last place of its limit, an elevation at the mask, may fall the
  other way there). `pow` is called for the two powers that are not whole (the standard
  atmosphere's pressure, the C/N0 term) and `exp` once (the water vapor's pressure).
  `fmod`, the larger and the smaller of two and the comparisons are exact. No `hypot`,
  no `asin`, no sum in pairs.
- Kepler's equation by Newton's iteration from the mean anomaly, `KEPLER_ITER` times; a
  last step that is not under `KEPLER_LIMIT` means no position (an orbit as eccentric as
  no GPS or Galileo orbit is). Nor has a satellite a position whose time, anomaly, angles
  or place are not finite: a set from outside can hold a field that overflows one, and
  where C computes on with no number, the library here would raise.
- Latitude and height by `GEODETIC_ITER` rounds of the fixed-point iteration on the
  height above the equator's plane (RTKLIB's `ecef2pos`), which gains more than two
  digits a round.
- The normal equations are summed over the satellites in the upper triangle and solved by
  Cholesky's factorization in plain loops; a pivot that is not above zero ends the fix
  (`FIX_DIVERGED`; `FIX_GDOP` where it is the geometry's matrix). The GDOP is the root of
  the trace of the inverse, from the inverse of the factor.
- A fix that cannot be had says why and holds zeros: no value of a fix is ever not a
  number, because every loop is bounded and a step that is not a number never passes the
  test of convergence.
- What a status stands for. `FIX_FEW`: fewer satellites than unknowns, among those the
  epoch gives (none without a week; a satellite needs its PRN's bit, a finite
  pseudorange, a data set of the store's and a position) or, in a pass on the Earth,
  among those the mask leaves. `FIX_DIVERGED`: the position's passes ran out before a
  step was under the limit, a pass's normal equations had no solution or its estimate
  lay on a satellite, or the velocity's iteration did not settle or its equations had no
  solution. A velocity that is not had costs the position, which the pseudoranges alone
  had given: a fix is whole or it is none (`pyrx.pvt.solve_epoch` keeps the position
  there). `FIX_GDOP` and `FIX_RESIDUAL` are the two checks.

Not built: a second system has its clock and its place in the masks, but the receiver has
no channel for a signal of `FIX_SIGNAL` other than GPS's and no decode of Galileo's data,
so only made cells exercise it. A Doppler is used as it stands (`pyrx` reads one of
exactly zero as missing, as RINEX writes it).
"""

from dataclasses import dataclass
from math import atan2, cos, exp, fmod, inf, isfinite, isnan, pow, sin, sqrt

from pyrx.ephemeris import URA_BOUNDS, Ephemeris, Ionosphere
from pyrx.gpstime import C_LIGHT, WEEK_S
from pyrx.orbits import _DT, F_REL, F_REL_GAL, MU_GAL, MU_GPS, OMEGA_E
from pyrx.pvt import (
    _CHI2,
    _CONVERGED_POS,
    _CONVERGED_VEL,
    _ERR_BRDCI,
    _ERR_CBIAS,
    _ERR_CODE,
    _ERR_SAAS,
    _MIN_EL_WEIGHT,
    _ON_EARTH,
    CN0_REF,
    CN0_SIGMA,
    ELEVATION_MASK,
    IONO_DEFAULT,
    LAMBDA_L1,
    MAX_GDOP,
    MAX_ITER,
)

from fpgamodel.obs import Cell, EpochRecord
from fpgamodel.store import Store

FIX_OK = 0
FIX_FEW = 1  # fewer satellites than unknowns, in the epoch or above the mask
FIX_GDOP = 2  # the satellites' geometry is too weak
FIX_RESIDUAL = 3  # the pseudoranges contradict each other
FIX_DIVERGED = 4  # the position's or the velocity's iteration did not settle
# a system's signal on 1575.42 MHz; the order is that of the clocks among the unknowns
FIX_SIGNAL = {"G": "L1CA", "E": "E1"}
FIX_MASK_DEG = ELEVATION_MASK
FIX_MAX_GDOP = MAX_GDOP
FIX_MAX_ITER = MAX_ITER
MAX_PRN = 32  # a system's satellites used are a mask of 32 bits
KEPLER_ITER = 10
KEPLER_LIMIT = 1e-12  # rad
GEODETIC_ITER = 8
PI = 3.141592653589793
MASK = FIX_MASK_DEG * (PI / 180.0)
WGS84_A = 6378137.0  # m
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)
HUMIDITY = 0.7  # of the standard atmosphere, as `pyrx.models.saastamoinen`
_SYSTEMS = tuple(FIX_SIGNAL)
_WEEK = float(WEEK_S)
_HALF_WEEK = _WEEK / 2.0
_ZERO = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class Fix:
    """An epoch's fix: receiver time in ms of the week, the week, the status, and when it
    is `FIX_OK` the satellites used (a mask a system, bit PRN - 1), the position (ECEF,
    m), the receiver clock's error against each system's time (m), the velocity (m/s) and
    the clock's drift (m/s). Any other status holds no satellites and zeros."""

    ms: int
    week: int | None
    status: int
    used: dict[str, int]
    position: tuple[float, float, float]
    clock: dict[str, float]
    velocity: tuple[float, float, float]
    drift: float


class FixState:
    """What one fix leaves the next: the last fix's position, and the passes the last
    call made (those of the solution from the center and of the solution proper)."""

    def __init__(self):
        self.position: tuple[float, float, float] | None = None
        self.passes = 0


@dataclass(frozen=True)
class _Sat:
    system: int  # the index of its system in `FIX_SIGNAL`
    cell: Cell
    eph: Ephemeris
    pos: tuple[float, float, float]
    vel: tuple[float, float, float]
    clock: float
    drift: float


def _wrap_week(dt: float) -> float:
    """A difference of two times of the week, into [-302400, 302400)."""
    r = fmod(dt + _HALF_WEEK, _WEEK)
    if r < 0.0:
        r += _WEEK
    return r - _HALF_WEEK


def _clock_polynomial(e: Ephemeris, t: float) -> float:
    dtc = _wrap_week(t - e.toc)
    return e.af0 + e.af1 * dtc + e.af2 * (dtc * dtc)


def _place(e: Ephemeris, t: float) -> tuple[float, float, float, float] | None:
    """The satellite's position (ECEF, m) and clock error (s) at the time `t` of the week,
    None when its orbit gives none."""
    if not isfinite(t):
        return None
    tk = _wrap_week(t - e.toe)
    a = e.sqrt_a * e.sqrt_a
    a3 = a * a * a
    if not a3 > 0.0:
        return None
    n = sqrt((MU_GAL if e.system == "E" else MU_GPS) / a3) + e.delta_n
    m = e.m0 + n * tk
    big_e = m
    d = 0.0
    for _ in range(KEPLER_ITER):
        if not isfinite(big_e):
            return None
        d = (big_e - e.e * sin(big_e) - m) / (1.0 - e.e * cos(big_e))
        big_e -= d
    if not -KEPLER_LIMIT < d < KEPLER_LIMIT:
        return None
    sin_e, cos_e = sin(big_e), cos(big_e)
    nu = atan2(sqrt(1.0 - e.e * e.e) * sin_e, cos_e - e.e)
    phi = nu + e.omega
    if not isfinite(2.0 * phi):
        return None
    s2, c2 = sin(2.0 * phi), cos(2.0 * phi)
    u = phi + e.cus * s2 + e.cuc * c2
    r = a * (1.0 - e.e * cos_e) + e.crs * s2 + e.crc * c2
    i = e.i0 + e.cis * s2 + e.cic * c2 + e.idot * tk
    big_omega = e.omega0 + (e.omega_dot - OMEGA_E) * tk - OMEGA_E * e.toe
    if not (isfinite(u) and isfinite(i) and isfinite(big_omega)):
        return None
    xp, yp = r * cos(u), r * sin(u)
    sin_o, cos_o, cos_i = sin(big_omega), cos(big_omega), cos(i)
    f_rel = F_REL_GAL if e.system == "E" else F_REL
    out = (
        xp * cos_o - yp * cos_i * sin_o,
        xp * sin_o + yp * cos_i * cos_o,
        yp * sin(i),
        _clock_polynomial(e, t) + f_rel * e.e * e.sqrt_a * sin_e,
    )
    return out if all(isfinite(v) for v in out) else None


def satellite(e: Ephemeris, t: float):
    """(Position, velocity, clock error, clock drift) of the satellite at the time `t` of
    the week, the rates as central differences; None when its orbit gives no position."""
    at, before, after = _place(e, t), _place(e, t - _DT), _place(e, t + _DT)
    if at is None or before is None or after is None:
        return None
    span = 2.0 * _DT
    velocity = (
        (after[0] - before[0]) / span,
        (after[1] - before[1]) / span,
        (after[2] - before[2]) / span,
    )
    return (at[0], at[1], at[2]), velocity, at[3], (after[3] - before[3]) / span


def geodetic(x) -> tuple[float, float, float]:
    """Latitude and longitude (rad) and the height over the ellipsoid (m) of an ECEF
    position off the Earth's center."""
    r2 = x[0] * x[0] + x[1] * x[1]
    z = x[2]
    v = WGS84_A
    for _ in range(GEODETIC_ITER):
        sin_lat = z / sqrt(r2 + z * z)
        v = WGS84_A / sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
        z = x[2] + v * WGS84_E2 * sin_lat
    return atan2(z, sqrt(r2)), atan2(x[1], x[0]), sqrt(r2 + z * z) - v


def direction(x, s, lat: float, lon: float) -> tuple[float, float]:
    """Azimuth in [0, 2 pi] and elevation (rad) of the point `s` from `x`, whose latitude
    and longitude are given."""
    dx, dy, dz = s[0] - x[0], s[1] - x[1], s[2] - x[2]
    sin_lon, cos_lon, sin_lat, cos_lat = sin(lon), cos(lon), sin(lat), cos(lat)
    t = cos_lon * dx + sin_lon * dy
    east = cos_lon * dy - sin_lon * dx
    north = cos_lat * dz - sin_lat * t
    up = cos_lat * t + sin_lat * dz
    az = atan2(east, north)
    if az < 0.0:
        az += 2.0 * PI
    return az, atan2(up, sqrt(east * east + north * north))


def klobuchar(iono: Ionosphere, lat: float, lon: float, az: float, el: float, tow: float) -> float:
    """The ionosphere's delay on 1575.42 MHz (m) by the broadcast model, in the order of
    `pyrx.models.klobuchar`."""
    if el <= 0.0:
        return 0.0
    e = el / PI
    psi = 0.0137 / (e + 0.11) - 0.022
    phi_i = lat / PI + psi * cos(az)
    phi_i = min(max(phi_i, -0.416), 0.416)
    lam_i = lon / PI + psi * sin(az) / cos(phi_i * PI)
    phi_m = phi_i + 0.064 * cos((lam_i - 1.617) * PI)
    t = fmod(4.32e4 * lam_i + tow, 86400.0)
    if t < 0.0:
        t += 86400.0
    u = 0.53 - e
    f = 1.0 + 16.0 * (u * u * u)
    p2 = phi_m * phi_m
    p3 = p2 * phi_m
    amp = iono.alpha[0] + iono.alpha[1] * phi_m + iono.alpha[2] * p2 + iono.alpha[3] * p3
    amp = max(amp, 0.0)
    per = iono.beta[0] + iono.beta[1] * phi_m + iono.beta[2] * p2 + iono.beta[3] * p3
    per = max(per, 72000.0)
    x = 2.0 * PI * (t - 50400.0) / per
    delay = 5e-9
    if -1.57 < x < 1.57:
        x2 = x * x
        delay += amp * (1.0 - x2 / 2.0 + x2 * x2 / 24.0)
    return C_LIGHT * f * delay


def saastamoinen(lat: float, height: float, el: float) -> float:
    """The troposphere's delay (m) in the standard atmosphere, in the order of
    `pyrx.models.saastamoinen`; zero off the Earth or under the horizon."""
    if height < -100.0 or height > 1e4 or el <= 0.0:
        return 0.0
    h = max(height, 0.0)
    p = 1013.25 * pow(1.0 - 2.2557e-5 * h, 5.2568)
    temp = 15.0 - 6.5e-3 * h + 273.16
    e = 6.108 * HUMIDITY * exp((17.15 * temp - 4684.0) / (temp - 38.45))
    z = PI / 2.0 - el
    dry = 0.0022768 * p / (1.0 - 0.00266 * cos(2.0 * lat) - 0.00028 * h / 1e3) / cos(z)
    wet = 0.002277 * (1255.0 / temp + 0.05) * e / cos(z)
    return dry + wet


def variance(ura: int, el: float, dion: float, cn0: float) -> float:
    """A pseudorange's variance (m^2): RTKLIB's single-point variance and the term of the
    C/N0, which a C/N0 that is not a number does not get and which is an infinity where
    the power overflows (a C/N0 no channel gives). An accuracy index below zero, which no
    decoded set has, counts as zero."""
    s = sin(max(el, _MIN_EL_WEIGHT))
    bound = URA_BOUNDS[min(max(ura, 0), 14)]
    iono = _ERR_BRDCI * dion
    trop = _ERR_SAAS / (sin(el) + 0.1)
    var = (
        _ERR_CODE * _ERR_CODE * (1.0 + 1.0 / s)
        + bound * bound
        + _ERR_CBIAS * _ERR_CBIAS
        + iono * iono
        + trop * trop
    )
    if isnan(cn0):
        return var
    try:
        term = pow(10.0, -0.1 * (cn0 - CN0_REF))
    except OverflowError:  # the library's pow raises where C's gives the infinity
        term = inf
    return var + CN0_SIGMA * CN0_SIGMA * term


def _factor(n: int, a) -> list[list[float]] | None:
    """The upper factor R of the symmetric matrix `a` = R' R, read from its upper
    triangle; None when a pivot is not above zero."""
    r = [[0.0] * n for _ in range(n)]
    for j in range(n):
        for i in range(j + 1):
            s = a[i][j]
            for k in range(i):
                s -= r[k][i] * r[k][j]
            if i < j:
                r[i][j] = s / r[i][i]
            elif not s > 0.0:
                return None
            else:
                r[j][j] = sqrt(s)
    return r


def cholesky_solve(n: int, a, b) -> list[float] | None:
    """The solution of `a` x = `b` for a symmetric positive definite `a` of `n` rows, None
    when a pivot is not above zero."""
    r = _factor(n, a)
    if r is None:
        return None
    x = [0.0] * n
    for i in range(n):  # R' y = b
        s = b[i]
        for k in range(i):
            s -= r[k][i] * x[k]
        x[i] = s / r[i][i]
    for i in range(n - 1, -1, -1):  # R x = y
        s = x[i]
        for k in range(i + 1, n):
            s -= r[i][k] * x[k]
        x[i] = s / r[i][i]
    return x


def inverse_trace(n: int, a) -> float | None:
    """The trace of the inverse of a symmetric positive definite `a`: the sum of the
    squares of the inverse of its factor; None when a pivot is not above zero."""
    r = _factor(n, a)
    if r is None:
        return None
    trace = 0.0
    inv = [[0.0] * n for _ in range(n)]
    for j in range(n):
        inv[j][j] = 1.0 / r[j][j]
        trace += inv[j][j] * inv[j][j]
        for i in range(j - 1, -1, -1):
            s = 0.0
            for k in range(i + 1, j + 1):
                s += r[i][k] * inv[k][j]
            inv[i][j] = -s / r[i][i]
            trace += inv[i][j] * inv[i][j]
    return trace


def _rows(tow: float, sats: list[_Sat], iono: Ionosphere, masked: bool, x: list[float]):
    """A pass's rows at the estimate `x`: (satellite, line of sight, residual, variance)
    of each satellite taken; None when the estimate is at a satellite."""
    on_earth = masked and sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]) > _ON_EARTH
    lat = lon = h = 0.0
    if on_earth:
        lat, lon, h = geodetic(x)
    rows = []
    for s in sats:
        dx, dy, dz = s.pos[0] - x[0], s.pos[1] - x[1], s.pos[2] - x[2]
        norm = sqrt(dx * dx + dy * dy + dz * dz)
        if not norm > 0.0:
            return None
        rho = norm + OMEGA_E * (s.pos[0] * x[1] - s.pos[1] * x[0]) / C_LIGHT
        dion = dtrp = 0.0
        var = 1.0
        if on_earth:
            az, el = direction(x, s.pos, lat, lon)
            if el < MASK:
                continue
            dion = klobuchar(iono, lat, lon, az, el, tow)
            dtrp = saastamoinen(lat, h, el)
            var = variance(s.eph.ura, el, dion, s.cell.cn0)
        p = s.cell.pseudorange - C_LIGHT * s.eph.tgd
        res = p - (rho + x[3 + s.system] - C_LIGHT * s.clock + dion + dtrp)
        rows.append((s, (dx / norm, dy / norm, dz / norm), res, var))
    return rows


def _columns(rows) -> tuple[list[int], int]:
    """The column of each system's clock among a pass's unknowns (-1 for a system without
    a row), and the count of the unknowns."""
    col = [-1] * len(_SYSTEMS)
    n = 3
    for k in range(len(_SYSTEMS)):
        for row in rows:
            if row[0].system == k:
                col[k] = n
                n += 1
                break
    return col, n


def _normal(rows, col: list[int], n: int, weighted: bool):
    """The upper triangle of the normal equations' matrix and their right side."""
    a = [[0.0] * n for _ in range(n)]
    b = [0.0] * n
    for s, los, res, var in rows:
        row = [0.0] * n
        row[0], row[1], row[2], row[col[s.system]] = -los[0], -los[1], -los[2], 1.0
        w = 1.0 / var if weighted else 1.0
        for i in range(n):
            b[i] += row[i] * res * w
            for j in range(i, n):
                a[i][j] += row[i] * row[j] * w
    return a, b


def _position(state: FixState, tow: float, sats, iono, masked: bool, x: list[float]):
    """Iterate the pseudoranges' solution from `x`, which is moved: (status, the rows of
    the solution, their clocks' columns, the count of the unknowns)."""
    step = -1.0
    for _ in range(FIX_MAX_ITER + 1):
        state.passes += 1
        rows = _rows(tow, sats, iono, masked, x)
        if rows is None:
            break
        col, n = _columns(rows)
        if len(rows) < n:
            return FIX_FEW, rows, col, n
        if 0.0 <= step < _CONVERGED_POS:
            return FIX_OK, rows, col, n
        dx = cholesky_solve(n, *_normal(rows, col, n, True))
        if dx is None:
            break
        x[0] += dx[0]
        x[1] += dx[1]
        x[2] += dx[2]
        for k in range(len(_SYSTEMS)):
            if col[k] >= 0:
                x[3 + k] += dx[col[k]]
        square = 0.0
        for i in range(n):
            square += dx[i] * dx[i]
        step = sqrt(square)
    return FIX_DIVERGED, None, None, 0


def _velocity(x: list[float], rows) -> list[float] | None:
    """The velocity and the clock's drift from the Dopplers of the solution's rows, None
    when the iteration does not settle."""
    a = [[0.0] * 4 for _ in range(4)]
    for _, los, _, _ in rows:
        row = (-los[0], -los[1], -los[2], 1.0)
        for i in range(4):
            for j in range(i, 4):
                a[i][j] += row[i] * row[j]
    xv = [0.0, 0.0, 0.0, 0.0]
    for _ in range(FIX_MAX_ITER):
        b = [0.0, 0.0, 0.0, 0.0]
        for s, los, _, _ in rows:
            rate = (
                los[0] * (s.vel[0] - xv[0])
                + los[1] * (s.vel[1] - xv[1])
                + los[2] * (s.vel[2] - xv[2])
            ) + OMEGA_E / C_LIGHT * (
                s.vel[0] * x[1] + s.pos[0] * xv[1] - s.vel[1] * x[0] - s.pos[1] * xv[0]
            )
            res = -LAMBDA_L1 * s.cell.doppler - (rate + xv[3] - C_LIGHT * s.drift)
            b[0] += -los[0] * res
            b[1] += -los[1] * res
            b[2] += -los[2] * res
            b[3] += res
        dx = cholesky_solve(4, a, b)
        if dx is None:
            return None
        square = 0.0
        for i in range(4):
            xv[i] += dx[i]
            square += dx[i] * dx[i]
        if sqrt(square) < _CONVERGED_VEL:
            return xv
    return None


def _satellites(epoch: EpochRecord, store: Store, tow: float) -> list[_Sat]:
    sats: list[_Sat] = []
    taken = set()
    for cell in epoch.cells:
        if FIX_SIGNAL.get(cell.system) != cell.signal or (cell.system, cell.prn) in taken:
            continue
        taken.add((cell.system, cell.prn))
        if epoch.week is None or not isfinite(cell.pseudorange) or not 1 <= cell.prn <= MAX_PRN:
            continue
        eph = store.usable(cell.system, cell.prn, epoch.week, tow)
        if eph is None:
            continue
        t = tow - cell.pseudorange / C_LIGHT
        at = satellite(eph, t - _clock_polynomial(eph, t))
        if at is not None:
            sats.append(_Sat(_SYSTEMS.index(cell.system), cell, eph, *at))
    return sats


def solve(state: FixState, epoch: EpochRecord, store: Store) -> Fix:
    """The fix of an epoch with the store's data sets, started from the state's last fix,
    which a new fix replaces."""
    state.passes = 0
    tow = epoch.ms / 1000.0
    iono = store.iono()
    if iono is None or not any(iono.alpha + iono.beta):
        iono = IONO_DEFAULT
    status, rows, x = _solution(state, tow, _satellites(epoch, store, tow), iono)
    xv = _velocity(x, rows) if status == FIX_OK else None
    if status == FIX_OK and xv is None:
        status = FIX_DIVERGED
    if status != FIX_OK:
        return Fix(epoch.ms, epoch.week, status, {}, _ZERO, {}, _ZERO, 0.0)
    used: dict[str, int] = {}
    clock: dict[str, float] = {}
    for s, _, _, _ in rows:
        name = _SYSTEMS[s.system]
        used[name] = used.get(name, 0) | 1 << (s.cell.prn - 1)
        clock[name] = x[3 + s.system]
    state.position = (x[0], x[1], x[2])
    return Fix(epoch.ms, epoch.week, status, used, state.position, clock, (xv[0], xv[1], xv[2]), xv[3])  # fmt: skip


def _solution(state: FixState, tow: float, sats: list[_Sat], iono: Ionosphere):
    """The position and the clocks with their checks: (status, the solution's rows, the
    estimate)."""
    x = [0.0] * (3 + len(_SYSTEMS))
    if len(sats) < 3 + len({s.system for s in sats}):
        return FIX_FEW, None, x
    if state.position is None:
        status, _, _, _ = _position(state, tow, sats, iono, False, x)
        if status != FIX_OK:
            return status, None, x
    else:
        x[0], x[1], x[2] = state.position
    status, rows, col, n = _position(state, tow, sats, iono, True, x)
    if status != FIX_OK:
        return status, None, x
    if len(rows) > n:
        squares = 0.0
        for _, _, res, var in rows:
            squares += res * res / var
        if squares > _CHI2[len(rows) - n - 1]:
            return FIX_RESIDUAL, None, x
    trace = inverse_trace(n, _normal(rows, col, n, False)[0])
    if trace is None or not sqrt(trace) <= FIX_MAX_GDOP:
        return FIX_GDOP, None, x
    return FIX_OK, rows, x
