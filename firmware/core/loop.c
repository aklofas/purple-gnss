#include <math.h>
#include <string.h>

#include "loop.h"
#include "loop_codes.h"

/* pyrx's tracking constants under its names, and the model's counts of dumps. One name
   is not pyrx's: L1_PULL_IN here is its MODEL_L1_PULL_IN, the schedule on single dumps
   that the channel's loop runs; pyrx's own table of that name is its tracker's. */
#define T 1e-3                       /* s, a dump: one code period */
#define TWO_PI (2.0 * 3.141592653589793)
#define B_PLL 5.0                    /* Hz, the Costas loop's noise bandwidth */
#define W (B_PLL / 0.7845)           /* its natural frequency, third order */
#define FADE_HOLD 0.5
#define T_DLL 0.010                  /* s */
#define FADE_REF_GAIN (T_DLL / 0.5)  /* T_DLL / T_FADE_REF */
#define B_DLL 0.25                   /* Hz */
#define CN0_LOST 25.0                /* dB-Hz */
#define PLI_LOCKED 0.25
#define LOST_WINDOWS 2u              /* consecutive bad windows that end a track */
#define T_PILOT_COH 0.020            /* s, a pilot's coherent sum */
#define COAST_COHERENCE 0.20
#define SEC_SYNC_RATIO 0.8
#define SEC_SYNC_LOCK 0.5
#define SEC_SYNC_LOCK_EPOCHS 100u
#define SEC_SEARCH_FROM 1500u        /* the first epoch a secondary code is searched at */
#define SYNC_CONFIRM_SUMS 10u        /* a sync whose first sums all coast is dropped */
#define N_DLL 10u                    /* dumps a 10 ms window */
#define N_COH 20u                    /* dumps a coherent sum */
#define N_CN0 1000u                  /* dumps a lock window */

_Static_assert(LOOP_SEC_MAX <= LOOP_RING && SEC_SYNC_LOCK_EPOCHS <= LOOP_RING,
               "the ring holds a whole secondary code and the prompts of the phase lock");

/* The pull-in's stages: the last epoch of each, its bandwidth in Hz, and whether its
   first prompt has no predecessor. Every stage takes a difference per epoch. */
struct stage {
    uint32_t last;
    double bandwidth;
    bool afresh;
};
static const struct stage L1_PULL_IN[] = {{499, 5.0, false}, {1000, 2.0, false}};
static const struct stage PILOT_PULL_IN[] = {{500, 5.0, true}, {1000, 2.0, true}};
#define PULL_IN_LAST 1000u

/* I*I + Q*Q of a sum's two parts: exact, and converted once. */
static double sum_power(int64_t i, int64_t q)
{
    return (double)((uint64_t)(i * i) + (uint64_t)(q * q));
}

/* The step words of the Doppler and the rate offset as they stand. False where no word
   says them, which the model refuses: a carrier at or past the sample rate, a chip rate
   that is negative, reaches it or rounds to the whole turn. Nothing is then written. */
static bool words(const struct loop *l, uint32_t *carr, uint64_t *code)
{
    const struct loop_codes *c = &LOOP_CODES[l->signal];
    const double freq = l->f_if + l->doppler;
    const double chip_rate = c->chip_rate * (1.0 + l->doppler / c->carrier) + l->rate_offset;
    double word;

    if (!(fabs(freq) < l->fs) || !(chip_rate >= 0.0 && chip_rate < l->fs))
        return false;
    word = rint(chip_rate / l->fs * 17179869184.0);
    if (word >= 17179869184.0)
        return false;
    /* a negative frequency wraps, and so does the whole turn one just below the sample
       rate rounds to */
    *carr = (uint32_t)(int64_t)rint(freq / l->fs * 4294967296.0);
    *code = (uint64_t)word;
    return true;
}

/* A result, field by field. The programs link the C library's small memcpy, which moves a
   byte at a time: a copy of the structure through it costs more than a dump's arithmetic. */
static void copy_result(struct loop_result *to, const struct loop_result *from)
{
    to->epoch = from->epoch;
    to->code_step = from->code_step;
    to->sync_origin = from->sync_origin;
    to->doppler = from->doppler;
    to->rate_offset = from->rate_offset;
    to->phase_error = from->phase_error;
    to->cn0 = from->cn0;
    to->phase_lock = from->phase_lock;
    to->symbol = from->symbol;
    to->carr_step = from->carr_step;
    to->gap = from->gap;
    to->no_power = from->no_power;
    to->events = from->events;
    to->ended = from->ended;
    to->sync_polarity = from->sync_polarity;
    to->phase_valid = from->phase_valid;
    to->fading = from->fading;
    to->coasting = from->coasting;
    to->lock_valid = from->lock_valid;
}

/* The result of the update under way: the words of the Doppler and the rate offset as
   they now stand. A code word off the channel's high part ends the track, and the result
   has that word; a rate no word says ends it as well, and the result keeps the last
   words. A track that has ended on this dump keeps its reason: the lock lost on the dump
   whose rate no word says ends it for the lock. Every field is set. */
static void give(struct loop *l, uint64_t epoch, uint16_t events, bool valid, double error,
                 uint32_t gap, double symbol, struct loop_result *r) /* error: 0.0 unless valid */
{
    struct loop_result *last = &l->result;
    uint32_t carr = last->carr_step;
    uint64_t code = last->code_step;

    if (!words(l, &carr, &code) || code >> 32 != l->code_hi) {
        if (!l->ended)
            l->ended = LOOP_ENDED_CODE_HIGH;
    }
    last->epoch = epoch;
    last->carr_step = carr;
    last->code_step = code;
    last->doppler = l->doppler;
    last->rate_offset = l->rate_offset;
    last->ended = l->ended;
    last->events = events;
    last->sync_origin = l->sec_origin;
    last->sync_polarity = l->sec_polarity;
    last->gap = gap;
    last->phase_error = error;
    last->phase_valid = valid;
    last->fading = l->fading;
    last->coasting = l->coasting;
    last->cn0 = l->cn0;
    last->phase_lock = l->lock;
    last->lock_valid = l->lock_valid;
    last->no_power = l->no_power;
    last->symbol = symbol;
    copy_result(r, last);
}

/* Take one epoch's prompt power into the hold's power window; `closes` marks the epoch
   that ends a 10 ms window. The integrator is held while the window's power is below
   FADE_HOLD of its running mean. */
static void fade_window(struct loop *l, double power, bool closes)
{
    l->fade_sum += power;
    if (closes) {
        l->fading = l->fade_ref > 0.0 && l->fade_sum < FADE_HOLD * l->fade_ref;
        l->fade_ref = l->fade_ref == 0.0
                          ? l->fade_sum
                          : l->fade_ref + FADE_REF_GAIN * (l->fade_sum - l->fade_ref);
        l->fade_sum = 0.0;
    }
}

/* The third-order Costas loop on one epoch's prompt: the Doppler's increment in Hz. A
   prompt without an in-phase part leaves the discriminator undefined: nothing but the
   fade window moves, and *valid stays false. */
static double costas_update(struct loop *l, double re, double im, double power, bool closes,
                            double *error, bool *valid)
{
    double err, increment;

    fade_window(l, power, closes);
    if (re == 0.0)
        return 0.0;
    err = atan(im / re) / TWO_PI;
    if (!l->fading)
        l->phase_acc += W * W * W * err * T;
    increment = 2.4 * W * (err - l->err_prev) + 1.1 * W * W * err * T + l->phase_acc * T;
    l->err_prev = err;
    *error = err;
    *valid = true;
    return increment;
}

/* The third-order update on the four-quadrant phase of a pilot's 20 ms sum: its two parts,
   its power and the power of its prompts. A sum whose coherence is below COAST_COHERENCE
   carries no signal the loop can use: the loop coasts on it, the discriminator reading
   zero and the integrated term still steering, and *valid stays false. The first sum
   taken after a coasted one moves the Doppler by its proportional term and by the
   integrated term as it stood: its error is not integrated. */
static double coherent_update(struct loop *l, double re, double im, double total_power,
                              double power, double *error, bool *valid)
{
    double err, increment;

    if (!(power > 0.0 && total_power >= COAST_COHERENCE * (double)N_COH * power)) {
        increment = -2.4 * W * l->err_prev + l->phase_acc * T_PILOT_COH;
        l->err_prev = 0.0;
        l->coasting = true;
        return increment;
    }
    err = atan2(im, re) / TWO_PI;
    if (l->coasting) {
        increment = 2.4 * W * (err - l->err_prev) + l->phase_acc * T_PILOT_COH;
    } else {
        if (!l->fading)
            l->phase_acc += W * W * W * err * T_PILOT_COH;
        increment = 2.4 * W * (err - l->err_prev) + 1.1 * W * W * err * T_PILOT_COH
                    + l->phase_acc * T_PILOT_COH;
    }
    l->err_prev = err;
    l->coasting = false;
    *error = err;
    *valid = true;
    return increment;
}

/* A synced pilot's prompt of the epoch after `k`: into the hold's window, into the data
   symbol and into the 20 ms sum, each on its grid; the dump that completes a sum updates
   the carrier loop. A sync whose first SYNC_CONFIRM_SUMS sums all coast is dropped. */
static void synced_update(struct loop *l, const struct loop_codes *c, uint64_t k,
                          const int32_t sums[8], double power, bool whole, uint16_t *events,
                          double *error, bool *valid, double *symbol)
{
    const int64_t ip = sums[2], qp = sums[3];
    uint64_t at;

    fade_window(l, power, whole);
    /* the data symbol this epoch is part of, on the grid of the secondary code */
    at = (k - l->sec_origin) % c->symbol_epochs;
    if (at == 0) {
        l->symbol = 0.0;
        l->in_symbol = true;
    }
    if (l->in_symbol) {
        const int chip = loop_data_secondary(c, l->prn)[(k - l->sec_origin) % c->n_data_sec]
                         * l->sec_polarity;

        l->symbol += (double)chip
                     * ((double)sums[6] * c->data_axis_re + (double)sums[7] * c->data_axis_im);
        if (at == c->symbol_epochs - 1u) {
            *events |= LOOP_EV_SYMBOL;
            *symbol = l->symbol;
            l->in_symbol = false;
        }
    }
    /* the 20 ms sum this epoch is part of, on the grid counted from the sync */
    at = (k - l->coh_from) % N_COH;
    if (at == 0) {
        l->coh_i = l->coh_q = 0;
        l->coh_pow = 0.0;
        l->in_sum = true;
    }
    if (l->in_sum) {
        const int chip = loop_secondary(c, l->prn)[(k - l->sec_origin) % c->n_sec]
                         * l->sec_polarity;

        l->coh_i += chip * ip;
        l->coh_q += chip * qp;
        l->coh_pow += power;
    }
    if (l->in_sum && at == N_COH - 1u) {
        const double total = sum_power(l->coh_i, l->coh_q);

        l->doppler += coherent_update(l, (double)l->coh_i, (double)l->coh_q, total, l->coh_pow,
                                      error, valid);
        *events |= LOOP_EV_SUM | (l->coasting ? LOOP_EV_COAST : 0);
        l->sum_d += (double)(l->coh_i * l->coh_i - l->coh_q * l->coh_q);
        l->sum_ps += total;
        l->in_sum = false;
        if (l->sync_sums < SYNC_CONFIRM_SUMS) {
            l->sync_sums++;
            l->sync_coasts += l->coasting ? 1u : 0u;
            if (l->sync_sums == SYNC_CONFIRM_SUMS && l->sync_coasts == SYNC_CONFIRM_SUMS) {
                /* every sum since the sync coasted: it is dropped. The loop is the one
                   before a sync again, on single prompts from the next dump, and has not
                   coasted. No symbol is under way: a sum of the sync's grid ends where a
                   symbol ends */
                l->synced = false;
                l->sec_origin = 0;
                l->sec_polarity = 0;
                l->coasting = false;
                *events |= LOOP_EV_SYNC_DROPPED;
            }
        }
    }
}

/* pyrx's test of the secondary code on the ring: the polarity, or 0 for no sync. The code
   against the last in-phase prompts, one a chip, every one of them nonzero, and the phase
   lock of the last SEC_SYNC_LOCK_EPOCHS prompts; the sums are exact. */
static int search(const struct loop *l, const struct loop_codes *c)
{
    const int8_t *sec = loop_secondary(c, l->prn);
    const uint32_t n_sec = c->n_sec, at = l->ring_at;
    int64_t match = 0, size = 0, coherent = 0, power = 0;
    bool whole = true;
    double mean_match;

    for (uint32_t j = 0; j < n_sec; j++) {
        const int64_t i = l->ring_i[(at + LOOP_RING - n_sec + j) % LOOP_RING];

        match += sec[j] * i;
        size += i < 0 ? -i : i;
        whole = whole && i != 0;
    }
    for (uint32_t j = 0; j < SEC_SYNC_LOCK_EPOCHS; j++) {
        const int64_t i = l->ring_i[(at + LOOP_RING - 1u - j) % LOOP_RING];
        const int64_t q = l->ring_q[(at + LOOP_RING - 1u - j) % LOOP_RING];

        coherent += i * i - q * q;
        power += i * i + q * q;
    }
    mean_match = (double)match / (double)n_sec;
    if (whole && fabs(mean_match) >= SEC_SYNC_RATIO * ((double)size / (double)n_sec)
        && (double)coherent >= SEC_SYNC_LOCK * (double)power)
        return mean_match > 0.0 ? 1 : -1;
    return 0;
}

/* The FLL pull-in on the prompt of `epoch`: the Doppler's increment from the turn since
   the prompt before, zero without one or for two prompts at a right angle. */
static double pull_in(struct loop *l, uint64_t epoch, double re, double im)
{
    const struct stage *stages = LOOP_CODES[l->signal].n_sec ? PILOT_PULL_IN : L1_PULL_IN;
    double increment = 0.0;

    while (epoch > stages[l->pull_stage].last) {
        l->pull_stage++;
        if (stages[l->pull_stage].afresh)
            l->pull_has_prev = false;
    }
    if (l->pull_has_prev) {
        const double dot = re * l->pull_re + im * l->pull_im;
        const double cross = re * l->pull_im - im * l->pull_re;

        if (dot != 0.0)
            increment = -(stages[l->pull_stage].bandwidth / 0.25 * atan(cross / dot) / TWO_PI);
    }
    l->pull_re = re;
    l->pull_im = im;
    l->pull_has_prev = true;
    return increment;
}

/* The DLL's update from the early and late magnitudes summed over 10 ms: the advance of
   the code in seconds of code time. A window without early or late power moves nothing. */
static double dll_update(double sum_e, double sum_l, double epoch_chips, double slope)
{
    double err_code;

    if (!(sum_e + sum_l > 0.0))
        return 0.0;
    err_code = (sum_e - sum_l) / (sum_e + sum_l) / 2.0 * T / epoch_chips;
    if (slope != 1.0)
        err_code /= slope;
    return B_DLL / 0.25 * err_code * T * (double)N_DLL;
}

/* The C/N0 estimate moved halfway to that of one window of 1 ms prompts, given the means
   of their powers and of the powers' squares; unchanged for a window without noise. */
static double cn0_from_moments(double cn0, double m2, double m4)
{
    double s = sqrt(fmax(2.0 * m2 * m2 - m4, 0.0));
    const double n = m2 - s;

    if (n > 0.0) {
        s = fmax(s, 0.01 * n);
        cn0 += 0.5 * (10.0 * log10(s / n / T) - cn0);
    }
    return cn0;
}

/* Move on by `lost` dumps that never came and drop what they leave incomplete. */
static void lose(struct loop *l, uint32_t lost)
{
    l->epoch += lost;
    l->pull_has_prev = false;
    l->window_void = l->epoch % N_DLL != 0; /* the next dump does not start a 10 ms window */
    l->fade_sum = 0.0;
    l->sum_e = l->sum_l = 0.0;
    l->in_sum = l->in_symbol = false;
    l->ring_n = 0;
}

int loop_init(struct loop *l, const struct loop_config *c)
{
    uint32_t carr;
    uint64_t code;

    if ((unsigned)c->signal >= LOOP_SIGNALS)
        return -1;
    if (LOOP_CODES[c->signal].n_sec && loop_secondary(&LOOP_CODES[c->signal], c->prn) == NULL)
        return -1;
    if (!isfinite(c->doppler) || !isfinite(c->cn0) || !isfinite(c->fs))
        return -1;
    if (!(fabs(c->f_if + c->doppler) < 0.5 * c->fs))
        return -1;
    memset(l, 0, sizeof *l);
    l->signal = (uint8_t)c->signal;
    l->prn = c->prn;
    l->fs = c->fs;
    l->f_if = c->f_if;
    l->doppler = c->doppler;
    l->cn0 = c->cn0;
    l->skip = c->skip_first;
    l->close = N_CN0;
    if (!words(l, &carr, &code))
        return -1;
    l->code_hi = (uint8_t)(code >> 32); /* the part of the code word a channel keeps */
    l->result.carr_step = carr;
    l->result.code_step = code;
    l->result.doppler = l->doppler;
    l->result.cn0 = l->cn0;
    return 0;
}

void loop_late_commit(struct loop *l)
{
    l->late = true;
}

/* A sum is larger than a channel's can be: the bounds of the arithmetic rest on that
   size. */
static bool past_limit(const int32_t sums[8])
{
    for (int i = 0; i < 8; i++)
        if (sums[i] > LOOP_SUM_LIMIT || sums[i] < -LOOP_SUM_LIMIT)
            return true;
    return false;
}

void loop_update(struct loop *l, const int32_t sums[8], uint32_t lost, struct loop_result *r)
{
    const struct loop_codes *c = &LOOP_CODES[l->signal];
    const int64_t ip = sums[2], qp = sums[3];
    const double re = (double)ip, im = (double)qp;
    double power, error = 0.0, symbol = 0.0;
    bool valid = false, closes, whole, single;
    uint16_t events;
    uint64_t k, epoch;

    if (l->ended) {
        copy_result(r, &l->result);
        r->events = 0;
        return;
    }
    events = l->late ? LOOP_EV_LATE : 0;
    l->late = false;
    if (lost > LOOP_GAP_LIMIT) {
        l->ended = LOOP_ENDED_GAP; /* nothing is taken from the dump, no count moves */
        give(l, l->epoch, events | LOOP_EV_GAP, false, 0.0, lost, 0.0, r);
        return;
    }
    if (past_limit(sums)) {
        l->ended = LOOP_ENDED_SUM; /* nothing is taken from the dump, no count moves */
        give(l, l->epoch, events | (lost ? LOOP_EV_GAP : 0), false, 0.0, lost, 0.0, r);
        return;
    }
    power = sum_power(ip, qp);
    if (lost) {
        lose(l, lost);
        events |= LOOP_EV_GAP;
    }
    if (l->skip) {
        l->skip = false; /* the partial first period: no update, no epoch */
        give(l, l->epoch, events, false, 0.0, lost, 0.0, r);
        return;
    }
    k = l->epoch;
    epoch = ++l->epoch;
    closes = epoch % N_DLL == 0;
    whole = closes && !l->window_void; /* this dump ends a 10 ms window seen whole */
    single = !l->synced;               /* the carrier loop works on this prompt alone */

    if (epoch <= PULL_IN_LAST)
        l->doppler += pull_in(l, epoch, re, im); /* a turn, not a phase error */
    else if (single)
        l->doppler += costas_update(l, re, im, power, whole, &error, &valid);
    else
        synced_update(l, c, k, sums, power, whole, &events, &error, &valid, &symbol);
    if (single) { /* before a sync the lock value is formed from the prompts */
        l->sum_d += (double)(ip * ip - qp * qp);
        l->sum_ps += power;
    }

    if (c->n_sec) {
        /* the secondary code against the prompts up to this one; the chip is removed from
           the next epoch on. Not on the dump that drops a sync: `single` is of its start */
        l->ring_i[l->ring_at] = sums[2];
        l->ring_q[l->ring_at] = sums[3];
        l->ring_at = (l->ring_at + 1u) % LOOP_RING;
        if (l->ring_n < LOOP_RING)
            l->ring_n++;
        if (single && epoch >= SEC_SEARCH_FROM && l->ring_n == LOOP_RING) {
            const int polarity = search(l, c);

            if (polarity) {
                l->synced = true;
                l->sec_origin = k - (c->n_sec - 1u);
                l->sec_polarity = (int8_t)polarity;
                l->coh_from = k + 1u;
                l->sync_sums = l->sync_coasts = 0;
                events |= LOOP_EV_SYNC;
            }
        }
    }

    l->sum_e += sqrt(sum_power(sums[0], sums[1]));
    l->sum_l += sqrt(sum_power(sums[4], sums[5]));
    if (whole)
        l->rate_offset =
            dll_update(l->sum_e, l->sum_l, c->epoch_chips, c->dll_slope) * c->chip_rate / T_DLL;
    if (closes) {
        l->sum_e = l->sum_l = 0.0;
        if (l->window_void) { /* a window with dumps lost: nothing of it is used */
            l->fade_sum = 0.0;
            l->window_void = false;
        }
    }

    /* C/N0 from the moments of the prompt's power, and the phase-lock indicator (from
       the prompts before a sync, from the 20 ms sums after it), over the lock window: it
       closes at the first dump at or after its scheduled close */
    l->m2 += power;
    l->m4 += power * power;
    l->n_window++;
    if (epoch >= l->close) {
        const double n = (double)l->n_window;
        bool bad;

        l->cn0 = cn0_from_moments(l->cn0, l->m2 / n, l->m4 / n);
        l->lock_valid = l->sum_ps > 0.0; /* a window without power has no lock value */
        l->lock = l->lock_valid ? l->sum_d / l->sum_ps : 0.0;
        l->no_power = l->lock_valid ? 0 : l->no_power + 1;
        events |= LOOP_EV_WINDOW;
        /* the carrier spins by design in the window that holds the pull-in: the first */
        bad = l->cn0 < CN0_LOST || (l->close > N_CN0 && l->lock_valid && l->lock < PLI_LOCKED);
        l->bad_windows = bad ? l->bad_windows + 1 : 0;
        if (l->bad_windows >= LOST_WINDOWS)
            l->ended = LOOP_ENDED_LOCK;
        l->m2 = l->m4 = 0.0;
        l->sum_d = l->sum_ps = 0.0;
        l->n_window = 0;
        l->close = (epoch / N_CN0 + 1) * N_CN0;
    }
    give(l, epoch, events, valid, error, lost, symbol, r);
}
