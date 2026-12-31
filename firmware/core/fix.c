#include <float.h>
#include <math.h>
#include <string.h>

#include "fix.h"

#define PI 3.141592653589793
#define C_LIGHT FIX_C_LIGHT
#define OMEGA_E FIX_OMEGA_E
#define WEEK ((double)NAV_WEEK_S)
#define HALF_WEEK (WEEK / 2.0)

/* the model's arithmetic is binary64 with every expression rounded as it is written */
_Static_assert(sizeof(double) == 8 && DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024,
               "a double is a binary64");
_Static_assert(FLT_EVAL_METHOD == 0, "an expression is evaluated in its own type");
_Static_assert(OBS_SLOTS <= 255, "a row names its satellite in a byte");
_Static_assert(FIX_MAX_PRN == 32, "the satellites used of a system are a word of 32 bits");
_Static_assert(sizeof FIX_IONO_DEFAULT == 8 * sizeof(double), "four of the amplitude, four of the period");
_Static_assert(OBS_SLOTS <= sizeof FIX_CHI2 / sizeof FIX_CHI2[0] + 4,
               "the table has a limit for every count of satellites over the unknowns");

static const uint8_t SYSTEM[FIX_SYSTEMS] = {EPH_GPS, EPH_GALILEO};
static const uint8_t SIGNAL[FIX_SYSTEMS] = {FIX_SIGNAL_GPS, FIX_SIGNAL_GALILEO};

/* The larger and the smaller of two as the model's `max` and `min` give them: the first
   unless the second is beyond it. */
static double larger(double a, double b)
{
    return b > a ? b : a;
}

static double smaller(double a, double b)
{
    return b < a ? b : a;
}

/* A difference of two times of the week, into [-302400, 302400). */
static double wrap_week(double dt)
{
    double r = fmod(dt + HALF_WEEK, WEEK);

    if (r < 0.0)
        r += WEEK;
    return r - HALF_WEEK;
}

static double clock_polynomial(const struct eph_set *e, double t)
{
    const double dtc = wrap_week(t - e->toc);

    return e->af0 + e->af1 * dtc + e->af2 * (dtc * dtc);
}

/* The satellite's position (ECEF, m) and clock error (s) at the time `t` of the week;
   false when its orbit gives none: a set from outside can hold a field that overflows
   the time, the anomaly, an angle or the place, and what is not finite is no position. */
static bool place(const struct eph_set *e, double t, double *out)
{
    const bool galileo = e->system == EPH_GALILEO;
    const double tk = wrap_week(t - e->toe);
    const double a = e->sqrt_a * e->sqrt_a;
    const double a3 = a * a * a;
    double n, m, big_e, d = 0.0, sin_e, cos_e, nu, phi, s2, c2, u, r, i, big_omega, xp, yp;
    double sin_o, cos_o, cos_i;
    unsigned k;

    if (!(a3 > 0.0))
        return false;
    n = sqrt((galileo ? FIX_MU_GAL : FIX_MU_GPS) / a3) + e->delta_n;
    m = e->m0 + n * tk;
    big_e = m;
    for (k = 0; k < FIX_KEPLER_ITER; k++) { /* Kepler's equation by Newton's iteration */
        d = (big_e - e->e * sin(big_e) - m) / (1.0 - e->e * cos(big_e));
        big_e -= d;
    }
    if (!(-FIX_KEPLER_LIMIT < d && d < FIX_KEPLER_LIMIT))
        return false;
    sin_e = sin(big_e);
    cos_e = cos(big_e);
    nu = atan2(sqrt(1.0 - e->e * e->e) * sin_e, cos_e - e->e);
    phi = nu + e->omega;
    s2 = sin(2.0 * phi);
    c2 = cos(2.0 * phi);
    u = phi + e->cus * s2 + e->cuc * c2;
    r = a * (1.0 - e->e * cos_e) + e->crs * s2 + e->crc * c2;
    i = e->i0 + e->cis * s2 + e->cic * c2 + e->idot * tk;
    big_omega = e->omega0 + (e->omega_dot - OMEGA_E) * tk - OMEGA_E * e->toe;
    xp = r * cos(u);
    yp = r * sin(u);
    sin_o = sin(big_omega);
    cos_o = cos(big_omega);
    cos_i = cos(i);
    out[0] = xp * cos_o - yp * cos_i * sin_o;
    out[1] = xp * sin_o + yp * cos_i * cos_o;
    out[2] = yp * sin(i);
    out[3] = clock_polynomial(e, t) + (galileo ? FIX_F_REL_GAL : FIX_F_REL) * e->e * e->sqrt_a * sin_e;
    return isfinite(out[0]) && isfinite(out[1]) && isfinite(out[2]) && isfinite(out[3]);
}

/* Position, velocity, clock error and clock drift of the satellite at the time `t` of
   the week, the rates as central differences; false when its orbit gives no position. */
static bool satellite(const struct eph_set *e, double t, struct fix_sat *s)
{
    const double span = 2.0 * FIX_DT;
    double at[4], before[4], after[4];
    unsigned k;

    if (!place(e, t, at) || !place(e, t - FIX_DT, before) || !place(e, t + FIX_DT, after))
        return false;
    for (k = 0; k < 3; k++) {
        s->pos[k] = at[k];
        s->vel[k] = (after[k] - before[k]) / span;
    }
    s->clock = at[3];
    s->drift = (after[3] - before[3]) / span;
    return true;
}

/* Latitude and longitude (rad) and the height over the ellipsoid (m) of an ECEF position
   off the Earth's center. */
static void geodetic(const double *x, double *lat, double *lon, double *height)
{
    const double r2 = x[0] * x[0] + x[1] * x[1];
    double z = x[2], v = FIX_WGS84_A;
    unsigned k;

    for (k = 0; k < FIX_GEODETIC_ITER; k++) {
        const double sin_lat = z / sqrt(r2 + z * z);

        v = FIX_WGS84_A / sqrt(1.0 - FIX_WGS84_E2 * sin_lat * sin_lat);
        z = x[2] + v * FIX_WGS84_E2 * sin_lat;
    }
    *lat = atan2(z, sqrt(r2));
    *lon = atan2(x[1], x[0]);
    *height = sqrt(r2 + z * z) - v;
}

/* Azimuth in [0, 2 pi] and elevation (rad) of the point `s` from `x`, whose latitude and
   longitude are given. */
static void direction(const double *x, const double *s, double lat, double lon, double *az, double *el)
{
    const double dx = s[0] - x[0], dy = s[1] - x[1], dz = s[2] - x[2];
    const double sin_lon = sin(lon), cos_lon = cos(lon), sin_lat = sin(lat), cos_lat = cos(lat);
    const double t = cos_lon * dx + sin_lon * dy;
    const double east = cos_lon * dy - sin_lon * dx;
    const double north = cos_lat * dz - sin_lat * t;
    const double up = cos_lat * t + sin_lat * dz;

    *az = atan2(east, north);
    if (*az < 0.0)
        *az += 2.0 * PI;
    *el = atan2(up, sqrt(east * east + north * north));
}

/* The ionosphere's delay on 1575.42 MHz (m) by the broadcast model. */
static double klobuchar(const double *alpha, const double *beta, double lat, double lon, double az,
                        double el, double tow)
{
    double e, psi, phi_i, lam_i, phi_m, t, u, f, p2, p3, amp, per, x, delay = 5e-9;

    if (el <= 0.0)
        return 0.0;
    e = el / PI;
    psi = 0.0137 / (e + 0.11) - 0.022;
    phi_i = lat / PI + psi * cos(az);
    phi_i = smaller(larger(phi_i, -0.416), 0.416);
    lam_i = lon / PI + psi * sin(az) / cos(phi_i * PI);
    phi_m = phi_i + 0.064 * cos((lam_i - 1.617) * PI);
    t = fmod(4.32e4 * lam_i + tow, 86400.0);
    if (t < 0.0)
        t += 86400.0;
    u = 0.53 - e;
    f = 1.0 + 16.0 * (u * u * u);
    p2 = phi_m * phi_m;
    p3 = p2 * phi_m;
    amp = alpha[0] + alpha[1] * phi_m + alpha[2] * p2 + alpha[3] * p3;
    amp = larger(amp, 0.0);
    per = beta[0] + beta[1] * phi_m + beta[2] * p2 + beta[3] * p3;
    per = larger(per, 72000.0);
    x = 2.0 * PI * (t - 50400.0) / per;
    if (-1.57 < x && x < 1.57) {
        const double x2 = x * x;

        delay += amp * (1.0 - x2 / 2.0 + x2 * x2 / 24.0);
    }
    return C_LIGHT * f * delay;
}

/* The troposphere's delay (m) in the standard atmosphere; zero off the Earth or under
   the horizon. */
static double saastamoinen(double lat, double height, double el)
{
    double h, p, temp, e, z, dry, wet;

    if (height < -100.0 || height > 1e4 || el <= 0.0)
        return 0.0;
    h = larger(height, 0.0);
    p = 1013.25 * pow(1.0 - 2.2557e-5 * h, 5.2568);
    temp = 15.0 - 6.5e-3 * h + 273.16;
    e = 6.108 * FIX_HUMIDITY * exp((17.15 * temp - 4684.0) / (temp - 38.45));
    z = PI / 2.0 - el;
    dry = 0.0022768 * p / (1.0 - 0.00266 * cos(2.0 * lat) - 0.00028 * h / 1e3) / cos(z);
    wet = 0.002277 * (1255.0 / temp + 0.05) * e / cos(z);
    return dry + wet;
}

/* A pseudorange's variance (m^2): RTKLIB's single-point variance and the term of the
   C/N0, which a C/N0 that is not a number does not get. An accuracy index below zero,
   which no decoded set has, counts as zero. */
static double variance(int32_t ura, double el, double dion, double cn0)
{
    const double s = sin(larger(el, FIX_MIN_EL_WEIGHT));
    const double bound = FIX_URA_BOUNDS[ura < 0 ? 0 : ura < 14 ? ura : 14];
    const double iono = FIX_ERR_BRDCI * dion;
    const double trop = FIX_ERR_SAAS / (sin(el) + 0.1);
    const double var = FIX_ERR_CODE * FIX_ERR_CODE * (1.0 + 1.0 / s) + bound * bound
                       + FIX_ERR_CBIAS * FIX_ERR_CBIAS + iono * iono + trop * trop;

    if (isnan(cn0))
        return var;
    return var + FIX_CN0_SIGMA * FIX_CN0_SIGMA * pow(10.0, -0.1 * (cn0 - FIX_CN0_REF));
}

/* The upper factor R of the symmetric matrix `a` = R' R, read from its upper triangle;
   false when a pivot is not above zero. */
static bool factor(unsigned n, double a[][FIX_UNKNOWNS], double r[][FIX_UNKNOWNS])
{
    unsigned i, j, k;

    for (j = 0; j < n; j++)
        for (i = 0; i <= j; i++) {
            double s = a[i][j];

            for (k = 0; k < i; k++)
                s -= r[k][i] * r[k][j];
            if (i < j)
                r[i][j] = s / r[i][i];
            else if (!(s > 0.0))
                return false;
            else
                r[j][j] = sqrt(s);
        }
    return true;
}

/* The solution of `a` x = `b` for a symmetric positive definite `a` of `n` rows; false
   when a pivot is not above zero. */
static bool cholesky_solve(unsigned n, double a[][FIX_UNKNOWNS], const double *b, double *x)
{
    double r[FIX_UNKNOWNS][FIX_UNKNOWNS];
    unsigned i, k;

    if (!factor(n, a, r))
        return false;
    for (i = 0; i < n; i++) { /* R' y = b */
        double s = b[i];

        for (k = 0; k < i; k++)
            s -= r[k][i] * x[k];
        x[i] = s / r[i][i];
    }
    for (i = n; i-- > 0;) { /* R x = y */
        double s = x[i];

        for (k = i + 1; k < n; k++)
            s -= r[i][k] * x[k];
        x[i] = s / r[i][i];
    }
    return true;
}

/* The trace of the inverse of a symmetric positive definite `a`: the sum of the squares
   of the inverse of its factor; false when a pivot is not above zero. */
static bool inverse_trace(unsigned n, double a[][FIX_UNKNOWNS], double *trace)
{
    double r[FIX_UNKNOWNS][FIX_UNKNOWNS], inv[FIX_UNKNOWNS][FIX_UNKNOWNS];
    unsigned i, j, k;

    if (!factor(n, a, r))
        return false;
    *trace = 0.0;
    for (j = 0; j < n; j++) {
        inv[j][j] = 1.0 / r[j][j];
        *trace += inv[j][j] * inv[j][j];
        for (i = j; i-- > 0;) {
            double s = 0.0;

            for (k = i + 1; k <= j; k++)
                s += r[i][k] * inv[k][j];
            inv[i][j] = -s / r[i][i];
            *trace += inv[i][j] * inv[i][j];
        }
    }
    return true;
}

/* A pass's rows at the estimate `x`, one of each satellite taken; false when the
   estimate is at a satellite. */
static bool rows(struct fix_state *st, double tow, const double *alpha, const double *beta,
                 bool masked, const double *x)
{
    const bool on_earth = masked && sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]) > FIX_ON_EARTH;
    double lat = 0.0, lon = 0.0, h = 0.0;
    unsigned i;

    if (on_earth)
        geodetic(x, &lat, &lon, &h);
    st->n_rows = 0;
    for (i = 0; i < st->n_sats; i++) {
        const struct fix_sat *s = &st->sat[i];
        struct fix_row *row = &st->row[st->n_rows];
        const double dx = s->pos[0] - x[0], dy = s->pos[1] - x[1], dz = s->pos[2] - x[2];
        const double norm = sqrt(dx * dx + dy * dy + dz * dz);
        double rho, p, dion = 0.0, dtrp = 0.0, var = 1.0;

        if (!(norm > 0.0))
            return false;
        rho = norm + OMEGA_E * (s->pos[0] * x[1] - s->pos[1] * x[0]) / C_LIGHT;
        if (on_earth) {
            double az, el;

            direction(x, s->pos, lat, lon, &az, &el);
            if (el < FIX_MASK)
                continue;
            dion = klobuchar(alpha, beta, lat, lon, az, el, tow);
            dtrp = saastamoinen(lat, h, el);
            var = variance(s->ura, el, dion, s->cn0);
        }
        p = s->pseudorange - C_LIGHT * s->tgd;
        row->res = p - (rho + x[3 + s->system] - C_LIGHT * s->clock + dion + dtrp);
        row->var = var;
        row->los[0] = dx / norm;
        row->los[1] = dy / norm;
        row->los[2] = dz / norm;
        row->sat = (uint8_t)i;
        st->n_rows++;
    }
    return true;
}

/* The column of each system's clock among a pass's unknowns (-1 for a system without a
   row); returns the count of the unknowns. */
static unsigned columns(const struct fix_state *st, int *col)
{
    unsigned n = 3, k, i;

    for (k = 0; k < FIX_SYSTEMS; k++) {
        col[k] = -1;
        for (i = 0; i < st->n_rows && col[k] < 0; i++)
            if (st->sat[st->row[i].sat].system == k)
                col[k] = (int)n++;
    }
    return n;
}

/* The upper triangle of the normal equations' matrix and their right side. */
static void normal(const struct fix_state *st, const int *col, unsigned n, bool weighted,
                   double a[][FIX_UNKNOWNS], double *b)
{
    unsigned r, i, j;

    memset(a, 0, FIX_UNKNOWNS * sizeof a[0]);
    memset(b, 0, FIX_UNKNOWNS * sizeof b[0]);
    for (r = 0; r < st->n_rows; r++) {
        const struct fix_row *row = &st->row[r];
        const double w = weighted ? 1.0 / row->var : 1.0;
        double line[FIX_UNKNOWNS] = {-row->los[0], -row->los[1], -row->los[2]};

        line[col[st->sat[row->sat].system]] = 1.0;
        for (i = 0; i < n; i++) {
            b[i] += line[i] * row->res * w;
            for (j = i; j < n; j++)
                a[i][j] += line[i] * line[j] * w;
        }
    }
}

/* Iterate the pseudoranges' solution from `x`, which is moved. With FIX_OK and FIX_FEW
   the state's rows are the last pass's, `col` their clocks' columns and `*n` the count
   of the unknowns. */
static int position(struct fix_state *st, double tow, const double *alpha, const double *beta,
                    bool masked, double *x, int *col, unsigned *n)
{
    double a[FIX_UNKNOWNS][FIX_UNKNOWNS], b[FIX_UNKNOWNS], dx[FIX_UNKNOWNS], step = -1.0, square;
    unsigned pass, i, k;

    for (pass = 0; pass <= FIX_MAX_ITER; pass++) {
        st->passes++;
        if (!rows(st, tow, alpha, beta, masked, x))
            break;
        *n = columns(st, col);
        if (st->n_rows < *n)
            return FIX_FEW;
        if (0.0 <= step && step < FIX_CONVERGED_POS)
            return FIX_OK;
        normal(st, col, *n, true, a, b);
        if (!cholesky_solve(*n, a, b, dx))
            break;
        x[0] += dx[0];
        x[1] += dx[1];
        x[2] += dx[2];
        for (k = 0; k < FIX_SYSTEMS; k++)
            if (col[k] >= 0)
                x[3 + k] += dx[col[k]];
        square = 0.0;
        for (i = 0; i < *n; i++)
            square += dx[i] * dx[i];
        step = sqrt(square);
    }
    return FIX_DIVERGED;
}

/* The velocity and the clock's drift from the Dopplers of the solution's rows; false
   when the iteration does not settle. */
static bool velocity(const struct fix_state *st, const double *x, double *xv)
{
    double a[FIX_UNKNOWNS][FIX_UNKNOWNS], b[4], dx[4], square;
    unsigned pass, r, i, j;

    memset(a, 0, sizeof a);
    for (r = 0; r < st->n_rows; r++) {
        const double *los = st->row[r].los;
        const double line[4] = {-los[0], -los[1], -los[2], 1.0};

        for (i = 0; i < 4; i++)
            for (j = i; j < 4; j++)
                a[i][j] += line[i] * line[j];
    }
    xv[0] = xv[1] = xv[2] = xv[3] = 0.0;
    for (pass = 0; pass < FIX_MAX_ITER; pass++) {
        b[0] = b[1] = b[2] = b[3] = 0.0;
        for (r = 0; r < st->n_rows; r++) {
            const struct fix_sat *s = &st->sat[st->row[r].sat];
            const double *los = st->row[r].los;
            const double rate =
                (los[0] * (s->vel[0] - xv[0]) + los[1] * (s->vel[1] - xv[1]) + los[2] * (s->vel[2] - xv[2]))
                + OMEGA_E / C_LIGHT
                      * (s->vel[0] * x[1] + s->pos[0] * xv[1] - s->vel[1] * x[0] - s->pos[1] * xv[0]);
            const double res = -FIX_LAMBDA_L1 * s->doppler - (rate + xv[3] - C_LIGHT * s->drift);

            b[0] += -los[0] * res;
            b[1] += -los[1] * res;
            b[2] += -los[2] * res;
            b[3] += res;
        }
        if (!cholesky_solve(4, a, b, dx))
            return false;
        square = 0.0;
        for (i = 0; i < 4; i++) {
            xv[i] += dx[i];
            square += dx[i] * dx[i];
        }
        if (sqrt(square) < FIX_CONVERGED_VEL)
            return true;
    }
    return false;
}

/* The place of a cell's system among the clocks when the cell is of the system's signal
   on 1575.42 MHz, else -1. */
static int system_of(const struct obs_cell *c)
{
    unsigned k;

    for (k = 0; k < FIX_SYSTEMS; k++)
        if (c->system == SYSTEM[k] && c->signal == SIGNAL[k])
            return (int)k;
    return -1;
}

/* The epoch's satellites with a data set and a position, in the epoch's order. */
static void satellites(struct fix_state *st, const struct obs_epoch *epoch,
                       const struct eph_store *store, double tow)
{
    unsigned i, j;

    st->n_sats = 0;
    if (epoch->week == OBS_NO_WEEK)
        return;
    for (i = 0; i < epoch->count && i < OBS_SLOTS; i++) {
        const struct obs_cell *c = &epoch->cell[i];
        struct fix_sat *s = &st->sat[st->n_sats];
        const struct eph_set *e;
        const int k = system_of(c);
        double t;

        if (k < 0 || c->prn < 1 || c->prn > FIX_MAX_PRN)
            continue;
        for (j = 0; j < i; j++) /* a satellite's first cell alone */
            if (system_of(&epoch->cell[j]) == k && epoch->cell[j].prn == c->prn)
                break;
        if (j < i || !isfinite(c->pseudorange))
            continue;
        e = eph_usable(store, c->system, c->prn, epoch->week, tow);
        if (e == NULL)
            continue;
        t = tow - c->pseudorange / C_LIGHT;
        if (!satellite(e, t - clock_polynomial(e, t), s))
            continue;
        s->pseudorange = c->pseudorange;
        s->doppler = c->doppler;
        s->cn0 = c->cn0;
        s->tgd = e->tgd;
        s->ura = e->ura;
        s->system = (uint8_t)k;
        s->prn = c->prn;
        st->n_sats++;
    }
}

/* The position and the clocks with their checks. With FIX_OK the state's rows are the
   solution's. */
static int solution(struct fix_state *st, double tow, const double *alpha, const double *beta, double *x)
{
    double a[FIX_UNKNOWNS][FIX_UNKNOWNS], b[FIX_UNKNOWNS], trace;
    int col[FIX_SYSTEMS], status;
    unsigned n = 3, i, k;

    for (k = 0; k < FIX_SYSTEMS; k++)
        for (i = 0; i < st->n_sats; i++)
            if (st->sat[i].system == k) {
                n++;
                break;
            }
    if (st->n_sats < n)
        return FIX_FEW;
    if (!st->has_position) {
        status = position(st, tow, alpha, beta, false, x, col, &n);
        if (status != FIX_OK)
            return status;
    } else {
        x[0] = st->position[0];
        x[1] = st->position[1];
        x[2] = st->position[2];
    }
    status = position(st, tow, alpha, beta, true, x, col, &n);
    if (status != FIX_OK)
        return status;
    if (st->n_rows > n) {
        double squares = 0.0;

        for (i = 0; i < st->n_rows; i++)
            squares += st->row[i].res * st->row[i].res / st->row[i].var;
        if (squares > FIX_CHI2[st->n_rows - n - 1])
            return FIX_RESIDUAL;
    }
    normal(st, col, n, false, a, b);
    if (!inverse_trace(n, a, &trace) || !(sqrt(trace) <= FIX_MAX_GDOP))
        return FIX_GDOP;
    return FIX_OK;
}

void fix_init(struct fix_state *state)
{
    memset(state, 0, sizeof *state);
}

int fix_solve(struct fix_state *state, const struct obs_epoch *epoch, const struct eph_store *store,
              struct fix *out)
{
    const double tow = (double)epoch->ms / 1000.0;
    const struct eph_iono *iono = eph_iono(store);
    const double *alpha = FIX_IONO_DEFAULT, *beta = FIX_IONO_DEFAULT + 4;
    double x[FIX_UNKNOWNS] = {0.0}, xv[4];
    bool any = false;
    int status;
    unsigned i;

    for (i = 0; iono != NULL && i < 4; i++) /* parameters that are all zero are none */
        any = any || iono->alpha[i] != 0.0 || iono->beta[i] != 0.0;
    if (any) {
        alpha = iono->alpha;
        beta = iono->beta;
    }
    state->passes = 0;
    satellites(state, epoch, store, tow);
    status = solution(state, tow, alpha, beta, x);
    if (status == FIX_OK && !velocity(state, x, xv))
        status = FIX_DIVERGED;
    memset(out, 0, sizeof *out);
    out->ms = epoch->ms;
    out->week = epoch->week;
    out->status = (uint8_t)status;
    if (status != FIX_OK)
        return status;
    for (i = 0; i < state->n_rows; i++) {
        const struct fix_sat *s = &state->sat[state->row[i].sat];

        out->used[s->system] |= UINT32_C(1) << (s->prn - 1);
        out->clock[s->system] = x[3 + s->system];
    }
    for (i = 0; i < 3; i++) {
        state->position[i] = out->position[i] = x[i];
        out->velocity[i] = xv[i];
    }
    state->has_position = true;
    out->drift = xv[3];
    return status;
}
