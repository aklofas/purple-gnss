/* The data sets a running receiver keeps: the model's store (fpga/model, fpgamodel.store)
   in C. See eph.h. */
#include "eph.h"

#include <math.h>
#include <string.h>

#define PI 3.141592653589793
#define HALF_WEEK ((double)NAV_WEEK_S / 2.0)
#define HOUR 3600

/* A satellite's place in the store, the GPS PRNs first; -1 for one it has none for. */
static int place(uint8_t system, uint32_t prn)
{
    if (system == EPH_GPS && prn >= 1 && prn <= EPH_GPS_PRNS)
        return (int)(prn - 1u);
    if (system == EPH_GALILEO && prn >= 1 && prn <= EPH_GALILEO_PRNS)
        return (int)(EPH_GPS_PRNS + prn - 1u);
    return -1;
}

/* A field of a subframe: `bits` bits from its bit `start`, counted from 1 with the parity
   bits as IS-GPS-200's figure 20-1 counts them, out of the words' data bits. A field lies
   inside one word; one in two parts has the higher part first. */
static uint32_t raw(const uint32_t d[NAV_WORDS], unsigned start, unsigned bits)
{
    const unsigned at = (start - 1u) % NAV_WORD_BITS;

    return d[(start - 1u) / NAV_WORD_BITS] >> (24u - at - bits) & ((1u << bits) - 1u);
}

static uint32_t raw2(const uint32_t d[NAV_WORDS], unsigned high, unsigned start)
{
    return raw(d, high, 8) << 24 | raw(d, start, 24);
}

/* A field of `bits` bits as the two's complement number it is. */
static double twos(uint32_t v, unsigned bits)
{
    return v >> (bits - 1u) & 1u ? (double)((int64_t)v - ((int64_t)1 << bits)) : (double)v;
}

static double num(const uint32_t d[NAV_WORDS], unsigned start, unsigned bits)
{
    return twos(raw(d, start, bits), bits);
}

static double num2(const uint32_t d[NAV_WORDS], unsigned high, unsigned start)
{
    return twos(raw2(d, high, start), 32);
}

/* The set of a satellite's subframes 1 to 3 (IS-GPS-200, tables 20-I and 20-III). Every
   value is the broadcast integer times its scale, which is exact; an angle, broadcast in
   semicircles, is then multiplied by pi, and that product rounds. */
static void assemble(const uint32_t sub[3][NAV_WORDS], uint8_t prn, struct eph_set *e)
{
    const uint32_t *d = sub[0];

    e->system = EPH_GPS;
    e->prn = prn;
    e->tgd2 = 0.0;
    e->wn = (int32_t)raw(d, 61, 10);
    e->code_l2 = (int32_t)raw(d, 71, 2);
    e->ura = (int32_t)raw(d, 73, 4);
    e->health = (int32_t)raw(d, 77, 6);
    e->iodc = (int32_t)(raw(d, 83, 2) << 8 | raw(d, 211, 8));
    e->l2p = (int32_t)raw(d, 91, 1);
    e->tgd = num(d, 197, 8) * 0x1p-31;
    e->toc = (double)(raw(d, 219, 16) * 16u);
    e->af2 = num(d, 241, 8) * 0x1p-55;
    e->af1 = num(d, 249, 16) * 0x1p-43;
    e->af0 = num(d, 271, 22) * 0x1p-31;
    d = sub[1];
    e->iode = (int32_t)raw(d, 61, 8);
    e->crs = num(d, 69, 16) * 0x1p-5;
    e->delta_n = num(d, 91, 16) * 0x1p-43 * PI;
    e->m0 = num2(d, 107, 121) * 0x1p-31 * PI;
    e->cuc = num(d, 151, 16) * 0x1p-29;
    e->e = (double)raw2(d, 167, 181) * 0x1p-33;
    e->cus = num(d, 211, 16) * 0x1p-29;
    e->sqrt_a = (double)raw2(d, 227, 241) * 0x1p-19;
    e->toe = (double)(raw(d, 271, 16) * 16u);
    e->fit = (int32_t)raw(d, 287, 1);
    e->aodo = (double)(raw(d, 288, 5) * 900u);
    d = sub[2];
    e->cic = num(d, 61, 16) * 0x1p-29;
    e->omega0 = num2(d, 77, 91) * 0x1p-31 * PI;
    e->cis = num(d, 121, 16) * 0x1p-29;
    e->i0 = num2(d, 137, 151) * 0x1p-31 * PI;
    e->crc = num(d, 181, 16) * 0x1p-5;
    e->omega = num2(d, 197, 211) * 0x1p-31 * PI;
    e->omega_dot = num(d, 241, 24) * 0x1p-43 * PI;
    e->idot = num(d, 279, 14) * 0x1p-43 * PI;
}

/* Whether two sets say the same, as two of the model's records are equal: field by field,
   a zero of either sign one value. Where and when a set was made is not part of it. */
static bool same(const struct eph_set *a, const struct eph_set *b)
{
    return a->system == b->system && a->prn == b->prn && a->wn == b->wn
           && a->code_l2 == b->code_l2 && a->ura == b->ura && a->health == b->health
           && a->iodc == b->iodc && a->l2p == b->l2p && a->iode == b->iode && a->fit == b->fit
           && a->tgd == b->tgd && a->toc == b->toc && a->af2 == b->af2 && a->af1 == b->af1
           && a->af0 == b->af0 && a->crs == b->crs && a->delta_n == b->delta_n && a->m0 == b->m0
           && a->cuc == b->cuc && a->e == b->e && a->cus == b->cus && a->sqrt_a == b->sqrt_a
           && a->toe == b->toe && a->aodo == b->aodo && a->cic == b->cic
           && a->omega0 == b->omega0 && a->cis == b->cis && a->i0 == b->i0 && a->crc == b->crc
           && a->omega == b->omega && a->omega_dot == b->omega_dot && a->idot == b->idot
           && a->tgd2 == b->tgd2;
}

/* A set whose orbit can be evaluated: finite fields, a positive semi-major axis, an
   eccentricity of an ellipse. */
static bool evaluable(const struct eph_set *e)
{
    const double all[] = {
        e->tgd, e->toc, e->af2, e->af1, e->af0, e->crs, e->delta_n, e->m0, e->cuc, e->e,
        e->cus, e->sqrt_a, e->toe, e->aodo, e->cic, e->omega0, e->cis, e->i0, e->crc,
        e->omega, e->omega_dot, e->idot, e->tgd2,
    };

    for (unsigned k = 0; k < sizeof all / sizeof all[0]; k++)
        if (!isfinite(all[k]))
            return false;
    return e->sqrt_a > 0.0 && 0.0 <= e->e && e->e < 1.0;
}

/* Half the curve fit interval of a set in s, from its fit flag and its issue of data,
   clock (IS-GPS-200N, table 20-XII). */
static int32_t fit_half(const struct eph_set *e)
{
    if (e->fit == 0)
        return 2 * HOUR;
    if (e->iodc >= 240 && e->iodc <= 247)
        return 4 * HOUR;
    if ((e->iodc >= 248 && e->iodc <= 255) || e->iodc == 496)
        return 7 * HOUR;
    if ((e->iodc >= 497 && e->iodc <= 503) || (e->iodc >= 1021 && e->iodc <= 1023))
        return 13 * HOUR;
    return 3 * HOUR;
}

/* The weeks from one time to another that are less than half a week apart, `dt` being
   the second's time of the week less the first's. */
static int weeks_on(double dt)
{
    return (dt < -HALF_WEEK) - (dt >= HALF_WEEK);
}

/* The week a 10-bit week number names: in the era of EPH_WEEK_ROLLOVER for the first, and
   for every later one the week of that number nearest the last. */
static int32_t name_week(struct eph_store *s, uint32_t wn)
{
    int64_t week = (int64_t)wn + EPH_WEEK_ROLLOVER;

    if (s->has_week) {
        const int64_t half = EPH_WEEKS_10_BIT / 2;
        int64_t on = (week - s->last_week + half) % EPH_WEEKS_10_BIT;

        if (on < 0)
            on += EPH_WEEKS_10_BIT;
        week = s->last_week + on - half;
    }
    s->last_week = (int32_t)week;
    s->has_week = true;
    return s->last_week;
}

void eph_init(struct eph_store *s)
{
    memset(s, 0, sizeof *s);
}

int eph_block(struct eph_store *s, const struct nav_step *step)
{
    const struct nav_block *b = &step->block;
    uint32_t d[NAV_WORDS], id, iode;
    unsigned d30;
    struct eph_sat *sat;
    struct eph_set set;
    uint32_t (*sub)[NAV_WORDS];
    bool repeat;

    if (!step->has_block)
        return 0;
    d30 = b->d30;
    for (unsigned w = 0; w < NAV_WORDS; w++) {
        d[w] = nav_data(b->words[w], d30);
        d30 = b->words[w] & 1u;
    }
    id = raw(d, 50, 3);
    if (id == 4 && raw(d, 63, 6) == EPH_IONO_PAGE) {
        s->iono.alpha[0] = num(d, 69, 8) * 0x1p-30;
        s->iono.alpha[1] = num(d, 77, 8) * 0x1p-27;
        s->iono.alpha[2] = num(d, 91, 8) * 0x1p-24;
        s->iono.alpha[3] = num(d, 99, 8) * 0x1p-24;
        s->iono.beta[0] = num(d, 107, 8) * 0x1p11;
        s->iono.beta[1] = num(d, 121, 8) * 0x1p14;
        s->iono.beta[2] = num(d, 129, 8) * 0x1p16;
        s->iono.beta[3] = num(d, 137, 8) * 0x1p16;
        s->has_iono = true;
    }
    if (id < 1 || id > 3 || place(EPH_GPS, b->prn) < 0)
        return 0;
    sat = &s->sat[b->prn - 1u];
    sub = s->sub[b->prn - 1u];
    for (unsigned w = 0; w < NAV_WORDS; w++)
        sub[id - 1u][w] = d[w];
    s->held[b->prn - 1u] |= (uint8_t)(1u << (id - 1u));
    if (id == 1) {
        sat->week = name_week(s, raw(d, 61, 10));
        sat->tow1 = (int32_t)nav_tow_s(raw(d, 31, 17));
        sat->named = true;
    }
    if (s->held[b->prn - 1u] != 7u)
        return 0;
    /* the three are of one issue: the issue of data of subframes 2 and 3, and the low
       eight bits of subframe 1's */
    iode = raw(sub[1], 61, 8);
    if (iode != raw(sub[2], 271, 8) || iode != raw(sub[0], 211, 8))
        return 0;
    assemble(sub, (uint8_t)b->prn, &set);
    set.week = sat->week;
    set.tow1 = sat->tow1;
    repeat = sat->has_current && same(&sat->current, &set);
    sat->current = set;
    sat->has_current = true;
    return repeat ? 0 : EVT_DATA_SET;
}

int eph_load(struct eph_store *s, const struct eph_set *set)
{
    const int at = place(set->system, set->prn);

    if (at < 0)
        return -1;
    s->sat[at].current = *set;
    s->sat[at].has_current = true;
    s->sat[at].week = set->week;
    s->sat[at].tow1 = set->tow1;
    s->sat[at].named = true;
    s->last_week = set->week;
    s->has_week = true;
    return 0;
}

const struct eph_set *eph_usable(const struct eph_store *s, uint8_t system, uint8_t prn,
                                 int32_t week, double tow)
{
    const int at = place(system, prn);
    const struct eph_set *e;
    int64_t toe_week;
    double dt;

    if (at < 0 || !s->sat[at].has_current)
        return NULL;
    e = &s->sat[at].current;
    if (e->health != 0 || e->ura > EPH_MAX_URA || !evaluable(e))
        return NULL;
    toe_week = (int64_t)e->week + weeks_on(e->toe - (double)e->tow1);
    dt = (double)((week - toe_week) * (int64_t)NAV_WEEK_S) + (tow - e->toe);
    return fabs(dt) <= (double)fit_half(e) ? e : NULL;
}

int eph_named(const struct eph_store *s, uint8_t system, uint8_t prn, double tow, int32_t *week)
{
    const int at = place(system, prn);

    if (at < 0 || !s->sat[at].named)
        return 0;
    *week = s->sat[at].week + weeks_on(tow - (double)s->sat[at].tow1);
    return 1;
}

int eph_week(const struct eph_store *s, double tow, int32_t *week)
{
    int32_t named[EPH_SATS], value = 0;
    unsigned n = 0, most = 0;
    bool tie = false;

    for (unsigned at = 0; at < EPH_SATS; at++)
        if (s->sat[at].named)
            named[n++] = s->sat[at].week + weeks_on(tow - (double)s->sat[at].tow1);
    if (n == 0)
        return 0;
    if (n < EPH_AGREE_MIN) {
        /* one stands as it is; two stand when they are one week */
        if (named[0] != named[n - 1u])
            return 0;
        *week = named[0];
        return 1;
    }
    /* the week most satellites name, which needs a majority of its own */
    for (unsigned i = 0; i < n; i++) {
        unsigned count = 0;

        for (unsigned j = 0; j < n; j++)
            count += named[j] == named[i];
        if (count > most) {
            most = count;
            value = named[i];
            tie = false;
        } else if (count == most && named[i] != value) {
            tie = true;
        }
    }
    if (most < EPH_AGREE_MIN || tie)
        return 0;
    *week = value;
    return 1;
}

const struct eph_iono *eph_iono(const struct eph_store *s)
{
    return s->has_iono ? &s->iono : NULL;
}
