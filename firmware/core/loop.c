#include <math.h>
#include <string.h>

#include "loop.h"
#include "loop_codes.h"

/* pyrx's tracking constants under its names, and the model's counts of dumps */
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
#define N_DLL 10u                    /* dumps a 10 ms window */
#define N_CN0 1000u                  /* dumps a lock window */

/* The pull-in's stages: the last epoch of each, its bandwidth in Hz, and whether its
   first prompt has no predecessor. Every stage takes a difference per epoch. */
struct stage {
    uint32_t last;
    double bandwidth;
    bool afresh;
};
static const struct stage L1_PULL_IN[] = {{499, 5.0, false}, {1000, 2.0, false}};
#define PULL_IN_LAST 1000u

/* I*I + Q*Q of a sum's two parts: exact, and converted once. */
static double sum_power(int64_t i, int64_t q)
{
    return (double)((uint64_t)(i * i) + (uint64_t)(q * q));
}

/* The step words of the Doppler and the rate offset as they stand. False where no word
   says them, which the model refuses: a carrier at or past the sample rate, a chip rate
   that is negative or reaches it. */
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

/* The result of the update under way: the words of the Doppler and the rate offset as
   they now stand. A code word off the channel's high part ends the track, and so does a
   rate no word says; the words then stay the last ones. */
static void give(struct loop *l, uint64_t epoch, uint16_t events, bool valid, double error,
                 uint32_t gap, struct loop_result *r) /* error: 0.0 unless valid */
{
    uint32_t carr = l->result.carr_step;
    uint64_t code = l->result.code_step;

    if (!words(l, &carr, &code) || code >> 32 != l->code_hi) {
        if (!l->ended)
            l->ended = LOOP_ENDED_CODE_HIGH;
    }
    memset(r, 0, sizeof *r);
    r->epoch = epoch;
    r->carr_step = carr;
    r->code_step = code;
    r->doppler = l->doppler;
    r->rate_offset = l->rate_offset;
    r->ended = l->ended;
    r->events = events;
    r->gap = gap;
    r->phase_error = error;
    r->phase_valid = valid;
    r->fading = l->fading;
    r->cn0 = l->cn0;
    r->phase_lock = l->lock;
    r->lock_valid = l->lock_valid;
    r->no_power = l->no_power;
    l->result = *r;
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

/* The FLL pull-in on the prompt of `epoch`: the Doppler's increment from the turn since
   the prompt before, zero without one or for two prompts at a right angle. */
static double pull_in(struct loop *l, uint64_t epoch, double re, double im)
{
    const struct stage *stages = L1_PULL_IN;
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
}

int loop_init(struct loop *l, const struct loop_config *c)
{
    uint32_t carr;
    uint64_t code;

    if (c->signal != LOOP_L1CA)
        return -1;
    if (!isfinite(c->doppler) || !isfinite(c->cn0))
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

void loop_update(struct loop *l, const int32_t sums[8], uint32_t lost, struct loop_result *r)
{
    const struct loop_codes *c = &LOOP_CODES[l->signal];
    const int64_t ip = sums[2], qp = sums[3];
    const double re = (double)ip, im = (double)qp;
    const double power = sum_power(ip, qp);
    double error = 0.0;
    bool valid = false, closes, whole;
    uint16_t events;
    uint64_t epoch;

    if (l->ended) {
        *r = l->result;
        r->events = 0;
        return;
    }
    events = l->late ? LOOP_EV_LATE : 0;
    l->late = false;
    if (lost > LOOP_GAP_LIMIT) {
        l->ended = LOOP_ENDED_GAP; /* nothing is taken from the dump, no count moves */
        give(l, l->epoch, events | LOOP_EV_GAP, false, 0.0, lost, r);
        return;
    }
    if (lost) {
        lose(l, lost);
        events |= LOOP_EV_GAP;
    }
    if (l->skip) {
        l->skip = false; /* the partial first period: no update, no epoch */
        give(l, l->epoch, events, false, 0.0, lost, r);
        return;
    }
    epoch = ++l->epoch;
    closes = epoch % N_DLL == 0;
    whole = closes && !l->window_void; /* this dump ends a 10 ms window seen whole */

    if (epoch <= PULL_IN_LAST)
        l->doppler += pull_in(l, epoch, re, im); /* a turn, not a phase error */
    else
        l->doppler += costas_update(l, re, im, power, whole, &error, &valid);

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

    /* C/N0 from the moments of the prompt's power, and the phase-lock indicator, over the
       lock window: it closes at the first dump at or after its scheduled close */
    l->m2 += power;
    l->m4 += power * power;
    l->sum_d += (double)(ip * ip - qp * qp);
    l->n_window++;
    if (epoch >= l->close) {
        const double n = (double)l->n_window;
        bool bad;

        l->cn0 = cn0_from_moments(l->cn0, l->m2 / n, l->m4 / n);
        l->lock_valid = l->m2 > 0.0; /* a window without power has no lock value */
        l->lock = l->lock_valid ? l->sum_d / l->m2 : 0.0;
        l->no_power = l->lock_valid ? 0 : l->no_power + 1;
        events |= LOOP_EV_WINDOW;
        /* the carrier spins by design in the window that holds the pull-in: the first */
        bad = l->cn0 < CN0_LOST || (l->close > N_CN0 && l->lock_valid && l->lock < PLI_LOCKED);
        l->bad_windows = bad ? l->bad_windows + 1 : 0;
        if (l->bad_windows >= LOST_WINDOWS)
            l->ended = LOOP_ENDED_LOCK;
        l->m2 = l->m4 = l->sum_d = 0.0;
        l->n_window = 0;
        l->close = (epoch / N_CN0 + 1) * N_CN0;
    }
    give(l, epoch, events, valid, error, lost, r);
}
