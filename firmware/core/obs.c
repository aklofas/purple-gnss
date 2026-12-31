#include <math.h>
#include <string.h>

#include "obs.h"

#define HELD_BITS 512 /* the ring of held dumps, a power of two */
#define U_L1 ((uint64_t)(4u * OBS_CHIPS_L1CA) << 32)
#define NO_SLOT OBS_NO_SLOT

_Static_assert(OBS_SLOTS >= 1 && OBS_SLOTS <= 32, "a set names its slots in a word of 32 bits");
_Static_assert(OBS_FADE_SPAN_DUMPS <= HELD_BITS, "the ring holds a bit for each dump of the span");
_Static_assert(sizeof ((struct obs_slot *)0)->held * 8 == HELD_BITS, "the ring's words");
_Static_assert(OBS_EVENTS <= 255, "the count of events is kept in a byte");

static const uint32_t CHIPS[] = {
    [LOOP_L1CA] = OBS_CHIPS_L1CA, [LOOP_L5] = OBS_CHIPS_L5, [LOOP_E5A] = OBS_CHIPS_E5A,
};
static const double PHASE_ALIGN[] = {
    [LOOP_L1CA] = OBS_PHASE_ALIGN_L1CA, [LOOP_L5] = OBS_PHASE_ALIGN_L5, [LOOP_E5A] = OBS_PHASE_ALIGN_E5A,
};
static const uint8_t SYSTEM[] = {[LOOP_L1CA] = EPH_GPS, [LOOP_L5] = EPH_GPS, [LOOP_E5A] = EPH_GALILEO};

/* Division that rounds down, and its remainder, by a positive number. */
static int64_t floor_div(int64_t a, int64_t b)
{
    return a / b - (a % b < 0);
}

static int64_t floor_mod(int64_t a, int64_t b)
{
    const int64_t m = a % b;

    return m < 0 ? m + b : m;
}

/* Latches */

static int64_t extended(const struct obs_counter *c, unsigned bits, uint64_t word)
{
    const uint64_t range = UINT64_C(1) << bits;
    uint64_t back;

    if (!c->any)
        return (int64_t)word;
    back = ((uint64_t)c->last - word) & (range - 1u);
    return back <= range / 2u ? c->last - (int64_t)back : c->last + (int64_t)(range - back);
}

int64_t obs_extend(struct obs_counter *c, unsigned bits, uint64_t word)
{
    c->last = extended(c, bits, word);
    c->any = true;
    return c->last;
}

uint64_t obs_code_units(enum loop_signal signal)
{
    if ((unsigned)signal >= sizeof CHIPS / sizeof CHIPS[0])
        return 0;
    return (uint64_t)(4u * CHIPS[signal]) << 32;
}

int obs_clock_rate(struct obs_clock *c, uint32_t fs_num, uint32_t fs_den)
{
    uint64_t a = fs_num, b = UINT64_C(1000) * fs_den;

    if (fs_num == 0 || fs_den == 0)
        return -1;
    while (b != 0) { /* their greatest common divisor */
        const uint64_t rest = a % b;

        a = b;
        b = rest;
    }
    if (UINT64_C(1000) * fs_den / a > 32767u)
        return -1;
    c->p = (uint32_t)(fs_num / a);
    c->q = (uint32_t)(UINT64_C(1000) * fs_den / a);
    return 0;
}

void obs_clock_at(const struct obs_clock *c, int64_t sample, int64_t *ms, uint32_t *part)
{
    const int64_t parts = (sample - c->sample) * (int64_t)c->q;

    *ms = c->ms + floor_div(parts, c->p);
    *part = (uint32_t)floor_mod(parts, c->p);
}

double obs_pseudorange(int64_t w_ms, uint32_t part, uint32_t p, uint64_t code, uint64_t units)
{
    const int64_t num = (int64_t)(part * units) - (int64_t)(code * p);

    return ((double)w_ms + (double)num / (double)(p * units)) * OBS_M_PER_MS;
}

/* The carrier's whole turns */

int obs_turns_init(struct obs_turns *t, uint32_t carr_step0, uint32_t if_num, uint32_t if_den)
{
    if (if_den == 0 || if_den > 0x80000000u || if_num >= if_den)
        return -1;
    memset(t, 0, sizeof *t);
    t->num = if_num;
    t->den = if_den;
    t->word_now = (int32_t)carr_step0; /* a word of 2^31 and more is a frequency below zero */
    return 0;
}

/* Run the word in force over the periods before `period`. The sums of words are kept
   modulo 2^64: only their differences are read. */
static void until(struct obs_turns *t, int64_t period)
{
    int64_t ahead = period - t->next;

    if (ahead > (int64_t)OBS_TURN_PERIODS) { /* those the ring would not keep */
        ahead -= OBS_TURN_PERIODS;
        t->total += (uint64_t)(int64_t)t->word_now * (uint64_t)ahead;
        t->next += ahead;
    }
    while (t->next < period) {
        const unsigned at = (unsigned)(t->next % OBS_TURN_PERIODS);

        t->ring_total[at] = t->total;
        t->ring_word[at] = t->word_now;
        t->total += (uint64_t)(int64_t)t->word_now;
        t->next++;
    }
}

int obs_turns_word(struct obs_turns *t, int64_t n, uint32_t carr_step)
{
    if (n + 2 < t->next)
        return -1;
    until(t, n + 2);
    t->word_now = (int32_t)carr_step;
    until(t, n + 3);
    return 0;
}

int obs_turns_at(struct obs_turns *t, int64_t n, double f, uint32_t carr_phase, int64_t sample,
                 double *adr, double *residual)
{
    const int64_t den = t->den;
    int64_t nco_turns = 0, if_turns = 0;
    uint64_t total;
    uint32_t part;
    int32_t word;
    double left = 0.0;

    if (n >= t->next)
        return -1;
    if (n < 0 || n < t->next - (int64_t)OBS_TURN_PERIODS)
        return -2;
    total = t->ring_total[n % OBS_TURN_PERIODS];
    word = t->ring_word[n % OBS_TURN_PERIODS];
    if (!t->before) {
        part = (uint32_t)(floor_mod(sample, den) * t->num % den);
    } else {
        /* Between the two strobes every code period is taken as equally long: the words
           in force over them, each for its part of the time, estimate the NCO's advance
           to a small part of a cycle, and the latched phases give its fraction exactly */
        const double periods = (double)(n - t->n0) + (f - t->f0);
        const int64_t apart = sample - t->sample0;
        const int64_t whole = (int64_t)(total - (t->total0 + (uint64_t)(int64_t)t->word0));
        const int64_t rest = floor_mod(apart, den) * t->num + t->part0;
        double length, estimate, fraction;

        if (periods == 0.0)
            return -3;
        length = (double)apart / periods; /* samples a period */
        estimate = ((double)t->word0 * (1.0 - t->f0) + (double)whole + (double)word * f) * length
                   / 4294967296.0;
        fraction = (double)((int64_t)carr_phase - (int64_t)t->phase0) / 4294967296.0;
        left = estimate - fraction;
        if (!(left > -0x1p62 && left < 0x1p62))
            return -3;
        nco_turns = (int64_t)rint(left);
        left -= (double)nco_turns;
        /* the IF's turns over the samples between, with the part of a turn carried on */
        if_turns = floor_div(apart, den) * t->num + rest / den;
        part = (uint32_t)(rest % den);
    }
    t->turns += nco_turns - if_turns;
    t->before = true;
    t->n0 = n;
    t->f0 = f;
    t->phase0 = carr_phase;
    t->sample0 = sample;
    t->total0 = total;
    t->word0 = word;
    t->part0 = part;
    *adr = (double)t->turns + ((double)carr_phase / 4294967296.0 - (double)part / (double)den);
    *residual = left;
    return 0;
}

/* A slot's state, dump by dump */

/* Keep the held dumps of the span that ends at dump `n`, and `n` among them when held. */
static void hold(struct obs_slot *x, int64_t n, bool fading)
{
    const int64_t out = n - OBS_FADE_SPAN_DUMPS < x->last ? n - OBS_FADE_SPAN_DUMPS : x->last;
    int64_t d = x->last - OBS_FADE_SPAN_DUMPS + 1;

    for (d = d < 0 ? 0 : d; d <= out; d++) { /* those that have left the span */
        const unsigned bit = (unsigned)d % HELD_BITS;

        if (x->held[bit / 32] >> bit % 32 & 1u) {
            x->held[bit / 32] &= ~(1u << bit % 32);
            x->n_held--;
        }
    }
    if (fading) {
        const unsigned bit = (unsigned)n % HELD_BITS;

        x->held[bit / 32] |= 1u << bit % 32;
        x->n_held++;
    }
}

static void pilot(struct obs_slot *x, const struct loop_result *r, int64_t n)
{
    if (r->events & LOOP_EV_SYNC) {
        x->synced = true;
        x->sums = 0;
        x->stand.origin = (int64_t)r->sync_origin;
        x->stand.polarity = r->sync_polarity;
        x->stand.syncs++;
        x->stand.stood = false;
    } else if (x->synced && r->events & LOOP_EV_SUM) {
        x->sums++;
        if (r->events & LOOP_EV_COAST)
            x->marks.coast = n;
        else if (r->phase_valid && fabs(r->phase_error) >= OBS_NEAR_WRAP)
            x->marks.wrap = n;
        if (x->sums == OBS_SYNC_STANDS)
            x->stand.stood = true;
    }
    if (r->events & LOOP_EV_SYNC_DROPPED) {
        x->synced = false;
        x->stand.stood = false;
    }
}

/* The slot's track has ended, at the dump `n`. */
static void end(struct obs_rx *rx, int slot, int64_t n)
{
    rx->slot[slot].over = true;
    rx->slot[slot].ended = n;
    rx->ended[rx->n_ended++] = (uint8_t)slot;
}

void obs_dump(struct obs_rx *rx, int slot, const struct loop_result *r, const struct nav_step *nav)
{
    const int64_t n = (int64_t)r->epoch - 1;
    struct obs_slot *x;
    struct obs_state *s;

    if (slot < 0 || slot >= OBS_SLOTS || !rx->slot[slot].started)
        return;
    x = &rx->slot[slot];
    if (n >= 0)
        obs_turns_word(&x->carrier, n, r->carr_step);
    if (x->over)
        return;
    if (n <= x->last) {
        if (r->ended && n == x->last) /* a loop that ended without a dump of its own */
            end(rx, slot, n);
        return;
    }
    /* the state before this result, with its Doppler and its C/N0 */
    s = &x->history[x->at];
    x->at = (uint8_t)((x->at + 1u) % OBS_HISTORY);
    x->kept += x->kept < OBS_HISTORY;
    s->stand = x->stand;
    s->marks = x->marks;
    s->n = n;
    s->first = n - (int64_t)r->gap;
    s->doppler = r->doppler;
    s->cn0 = r->cn0;
    if (r->events & LOOP_EV_WINDOW) {
        x->stand.lock = r->lock_valid && r->phase_lock >= OBS_PLI_LOCKED;
        if (!x->stand.lock)
            x->marks.window = n;
    }
    if (r->events & LOOP_EV_GAP)
        x->marks.gap = n;
    if (r->events & LOOP_EV_LATE)
        x->marks.late = n;
    if (x->signal != LOOP_L1CA) {
        pilot(x, r, n);
    } else {
        hold(x, n, r->fading);
        if (r->fading && x->n_held >= OBS_FADE_DUMPS)
            x->marks.fade = n;
        if (nav != NULL) {
            x->stand.tagged = nav->tagged;
            if ((nav->inverted != 0) != x->stand.inverted)
                x->marks.flip = n;
            x->stand.inverted = nav->inverted;
            x->stand.tag_dump = (int64_t)nav->tag_dump;
            x->stand.tag_ms = nav->tag_ms;
            x->marks.chain_end = nav->chain_end;
            if (nav->events & NAV_EV_TAG)
                x->stand.tags++;
        }
    }
    x->last = n;
    if (r->ended)
        end(rx, slot, n);
}

/* The state an epoch in the period of dump `n` is formed from; NULL when it is no longer
   kept. */
static const struct obs_state *state_of(const struct obs_slot *x, int64_t n)
{
    unsigned i;

    for (i = 0; i < x->kept; i++) { /* from the oldest on */
        const struct obs_state *s = &x->history[(x->at + OBS_HISTORY - x->kept + i) % OBS_HISTORY];

        if (s->first <= n && n <= s->n)
            return s;
    }
    return NULL;
}

/* Epochs */

int obs_init(struct obs_rx *rx, const struct obs_config *c)
{
    memset(rx, 0, sizeof *rx);
    /* a millisecond's parts times a code period's units must fit 63 bits */
    if (c->interval_ms == 0 || OBS_WEEK_MS % c->interval_ms != 0
        || obs_clock_rate(&rx->clock, c->fs_num, c->fs_den) != 0
        || rx->clock.p > INT64_MAX / (int64_t)obs_code_units(LOOP_L5))
        return -1;
    rx->interval = c->interval_ms;
    rx->store = c->store;
    rx->clock_slot = -1;
    return 0;
}

int obs_slot(struct obs_rx *rx, int slot, const struct obs_slot_config *c)
{
    struct obs_slot *x;

    if (slot < 0 || slot >= OBS_SLOTS || rx->slot[slot].started)
        return -1;
    if (obs_code_units(c->signal) == 0 || c->prn > 255u)
        return -1;
    if (c->partner >= 0) {
        const struct obs_slot *other;

        if (c->signal != LOOP_L5 || c->partner >= OBS_SLOTS)
            return -1;
        other = &rx->slot[c->partner];
        if (!other->started || other->signal != LOOP_L1CA || other->prn != c->prn)
            return -1;
    }
    x = &rx->slot[slot];
    memset(x, 0, sizeof *x);
    if (obs_turns_init(&x->carrier, c->carr_step0, c->if_num, c->if_den) != 0)
        return -1;
    x->marks.window = x->marks.fade = x->marks.coast = x->marks.wrap = x->marks.gap = -1;
    x->marks.late = x->marks.flip = x->marks.chain_end = -1;
    x->units = obs_code_units(c->signal);
    x->last = x->ended = x->prev = x->time0 = -1;
    x->prn = c->prn;
    x->signal = (uint8_t)c->signal;
    x->partner = (int8_t)(c->partner < 0 ? -1 : c->partner);
    x->skip_first = c->skip_first;
    x->started = true;
    return 0;
}

/* One set gives at most OBS_EVENTS: a track's end of each slot, sets skipped, then either
   a set out of order or too late, or a tag dropped of each slot and the clock set. */
static void tell(struct obs_rx *rx, unsigned code, unsigned slot)
{
    rx->events[rx->n_events++] = (uint16_t)(code | slot << 8);
}

/* Which of `n` values that slots name for one thing agree: `keep` marks the largest set
   whose members lie within `tolerance` of each other. Among OBS_AGREE_MIN values and
   more that set needs OBS_AGREE_MIN members and must be the only one of its size;
   otherwise false, as nothing says which slots are right. One or two values stand as
   they are, unless the two lie further apart, when neither does. */
static bool agreement(const double *v, unsigned n, double tolerance, bool *keep)
{
    uint8_t order[OBS_SLOTS];
    unsigned sizes[OBS_SLOTS], size = 0, first = 0, of_size = 0, i, j;

    if (n < OBS_AGREE_MIN) {
        double low = v[0], high = v[0];

        for (i = 1; i < n; i++) {
            low = v[i] < low ? v[i] : low;
            high = v[i] > high ? v[i] : high;
        }
        for (i = 0; i < n; i++)
            keep[i] = high - low <= tolerance;
        return true;
    }
    for (i = 0; i < n; i++) { /* ascending, equal values in their order */
        for (j = i; j > 0 && v[order[j - 1]] > v[i]; j--)
            order[j] = order[j - 1];
        order[j] = (uint8_t)i;
    }
    for (i = 0; i < n; i++) { /* the size of the set that begins at each value */
        sizes[i] = 0;
        for (j = i; j < n; j++)
            sizes[i] += v[order[j]] - v[order[i]] <= tolerance;
        if (sizes[i] > size) {
            size = sizes[i];
            first = i;
            of_size = 0;
        }
        of_size += sizes[i] == size;
    }
    if (size < OBS_AGREE_MIN || of_size > 1)
        return false;
    for (i = 0; i < n; i++)
        keep[i] = false;
    for (j = first; j < first + size; j++)
        keep[order[j]] = true;
    return true;
}

/* The agreement of the L1 slots with a tag on the time. For the slots whose times
   stand, `kept` gets the whole milliseconds of the week at which each one's period under
   way was sent, and -1 for every other slot. Returns the slot whose time is the latest,
   -1 when none stands. */
static int agreeing(struct obs_rx *rx, uint32_t present, const struct obs_state *const *state,
                    const struct obs_sampled *sampled, int64_t *kept, bool *majority)
{
    uint8_t order[OBS_SLOTS];
    int64_t named[OBS_SLOTS], whole[OBS_SLOTS];
    double times[OBS_SLOTS];
    bool keep[OBS_SLOTS];
    unsigned n = 0, first = 0, i, k;
    int64_t widest = -1;
    int latest = -1;

    for (i = 0; i < OBS_SLOTS; i++) {
        struct obs_slot *x = &rx->slot[i];

        kept[i] = -1;
        if (!(present >> i & 1u) || x->signal != LOOP_L1CA || !state[i]->stand.tagged)
            continue;
        if (x->has_refused) {
            if (state[i]->stand.tags <= x->refused)
                continue;
            x->has_refused = false; /* the frame rule has tagged it again */
        }
        named[n] = floor_mod((int64_t)state[i]->stand.tag_ms + sampled[i].n - state[i]->stand.tag_dump, OBS_WEEK_MS);
        order[n++] = (uint8_t)i;
    }
    if (n == 0)
        return -1;
    /* Each slot's time in ms after the one that follows the widest gap between the times
       around the week, whichever week each is counted in: times that agree are then
       never on both sides of the place where the count starts over. */
    for (i = 0; i < n; i++) {
        int64_t gap = OBS_WEEK_MS;

        for (k = 0; k < n; k++) {
            if (named[k] != named[i] && floor_mod(named[i] - named[k], OBS_WEEK_MS) < gap)
                gap = floor_mod(named[i] - named[k], OBS_WEEK_MS);
        }
        if (gap > widest) {
            widest = gap;
            first = i;
        }
    }
    for (i = 0; i < n; i++) {
        whole[i] = floor_mod(named[i] - named[first], OBS_WEEK_MS);
        times[i] = (double)whole[i] + (double)sampled[order[i]].code / (double)U_L1;
    }
    if (!agreement(times, n, OBS_AGREE_MS, keep))
        return -1;
    *majority = n >= OBS_AGREE_MIN;
    for (i = 0; i < n; i++) {
        if (keep[i]) {
            kept[order[i]] = named[i];
            if (latest < 0 || whole[i] > whole[latest]
                || (whole[i] == whole[latest] && sampled[order[i]].code > sampled[order[latest]].code))
                latest = (int)i;
        } else if (n >= OBS_AGREE_MIN) { /* a majority: a slot outside it loses its tag */
            rx->slot[order[i]].has_refused = true;
            rx->slot[order[i]].refused = state[order[i]]->stand.tags;
            tell(rx, EVT_TAG_DROPPED, order[i]);
            for (k = 0; k < OBS_SLOTS; k++)
                if (rx->slot[k].started && rx->slot[k].partner == (int8_t)order[i])
                    rx->slot[k].time0 = -1;
        }
    }
    return latest < 0 ? -1 : order[latest];
}

/* Set the clock, at the first strobe with a time that stands, to the latest transmit
   time and the nominal travel time, rounded to the millisecond; and anew when the slot
   it was set from has been outvoted, or when a clock set without a majority is further
   than times that agree from what the first majority would set. */
static void set_clock(struct obs_rx *rx, int64_t tx_ms, uint64_t code, int slot, int64_t sample,
                      bool majority)
{
    const bool again = rx->has_clock;
    const int64_t ms = tx_ms + OBS_TRAVEL_MS + (2u * code >= U_L1);
    unsigned i;

    if (again && !rx->slot[rx->clock_slot].has_refused) {
        int64_t now, apart;
        uint32_t part;

        if (rx->clock_sure || !majority)
            return;
        rx->clock_sure = true;
        obs_clock_at(&rx->clock, sample, &now, &part);
        apart = floor_mod(now - ms, OBS_WEEK_MS);
        if ((apart < OBS_WEEK_MS - apart ? apart : OBS_WEEK_MS - apart) <= OBS_AGREE_MS)
            return;
    }
    rx->clock.ms = ms;
    rx->clock.sample = sample;
    rx->clock_slot = slot;
    rx->clock_sure = majority;
    rx->has_clock = true;
    tell(rx, again ? EVT_CLOCK_RESET : EVT_CLOCK_SET, NO_SLOT);
    if (again) /* every time that rested on the old clock is named again */
        for (i = 0; i < OBS_SLOTS; i++) {
            rx->slot[i].named = true;
            if (rx->slot[i].signal != LOOP_L1CA)
                rx->slot[i].time0 = -1;
        }
}

/* Give the pilots their times: a GPS L5 pilot from its L1 slot's code phase at the same
   strobe, checked at every later one; a Galileo E5a pilot from its secondary code and
   the clock, once a sync. */
static void name_pilots(struct obs_rx *rx, uint32_t present, const struct obs_state *const *state,
                        const struct obs_sampled *sampled, const int64_t *kept, int64_t rx_ms,
                        uint32_t part)
{
    unsigned i;

    for (i = 0; i < OBS_SLOTS; i++) {
        struct obs_slot *x = &rx->slot[i];
        const struct obs_state *s = state[i];
        const int64_t units = (int64_t)x->units;
        int64_t time0 = -1;

        if (!(present >> i & 1u) || x->signal == LOOP_L1CA || !s->stand.stood)
            continue;
        if (x->signal == LOOP_L5) {
            int64_t numer, periods, off;

            if (x->partner < 0 || kept[x->partner] < 0)
                continue;
            /* the L1 slot's code phase in the pilot's units, less the pilot's own: a
               whole number of the pilot's periods */
            numer = (int64_t)sampled[x->partner].code * (units / (int64_t)U_L1) - (int64_t)sampled[i].code;
            periods = floor_div(2 * numer + units, 2 * units);
            off = numer - periods * units;
            if ((off < 0 ? -off : off) <= OBS_GRID_NS * units / 1000000)
                time0 = floor_mod(kept[x->partner] + periods - sampled[i].n, OBS_WEEK_MS);
            if (x->time0 >= 0 && time0 != x->time0) {
                x->time0 = -1; /* contradicted: no observation at this strobe */
                continue;
            }
        } else {
            int64_t latest;

            if (x->time0 >= 0) {
                if (s->stand.syncs == x->time_syncs)
                    continue;
                x->time0 = -1; /* a new sync: the time is named from its origin */
            }
            /* the period under way began on a millisecond that is n less the origin past
               a multiple of the secondary code's length: the latest such one that leaves
               a travel time of OBS_E5A_TRAVEL_MS or more */
            latest = rx_ms - OBS_E5A_TRAVEL_MS - (part * x->units < sampled[i].code * rx->clock.p);
            time0 = floor_mod(latest - floor_mod(latest - (sampled[i].n - s->stand.origin), OBS_E5A_SPAN_MS)
                              - sampled[i].n, OBS_WEEK_MS);
            x->time_syncs = s->stand.syncs;
        }
        if (time0 >= 0 && x->time0 < 0) {
            x->time0 = time0;
            x->named = x->named || x->was_named;
            x->was_named = true;
        }
    }
}

/* A slot's observation, and the note of its phase for the next one's causes. */
static void cell(struct obs_cell *c, const struct obs_rx *rx, struct obs_slot *x,
                 const struct obs_state *s, const struct obs_sampled *sm, int64_t rx_ms,
                 uint32_t part, int64_t tx_ms)
{
    const int64_t travel = floor_mod(rx_ms - tx_ms + OBS_WEEK_MS / 2, OBS_WEEK_MS) - OBS_WEEK_MS / 2;
    const bool is_pilot = x->signal != LOOP_L1CA;
    /* an L1 phase has its half cycle from the data: after an event that can turn the
       loop by one, none is given until a word has ended after it that the chain of words
       from a subframe's first word took in */
    const int64_t turned = s->marks.window > s->marks.fade ? s->marks.window : s->marks.fade;
    const bool settled = is_pilot || turned < 0 || s->marks.chain_end > turned;
    unsigned causes = 0, flags = 0;

    c->pseudorange = obs_pseudorange(travel, part, rx->clock.p, sm->code, x->units);
    c->phase = 0.0;
    if (s->stand.lock && settled) {
        const bool half = is_pilot ? s->stand.polarity < 0 : s->stand.inverted;

        c->phase = -(sm->adr + (half ? 0.5 : 0.0)) + PHASE_ALIGN[x->signal];
        if (!x->has_prev) {
            causes = OBS_CAUSE_FIRST;
        } else {
            causes |= s->marks.window >= x->prev ? OBS_CAUSE_WINDOW : 0;
            causes |= s->marks.fade >= x->prev ? OBS_CAUSE_FADE : 0;
            causes |= s->marks.wrap >= x->prev ? OBS_CAUSE_WRAP : 0;
            causes |= s->marks.gap >= x->prev ? OBS_CAUSE_GAP : 0;
            causes |= s->marks.late >= x->prev ? OBS_CAUSE_LATE : 0;
            causes |= s->marks.coast >= 0 && s->marks.coast + OBS_COAST_RETURN >= x->prev ? OBS_CAUSE_COAST : 0;
            causes |= s->marks.flip >= x->prev ? OBS_CAUSE_POLARITY : 0;
            causes |= x->turns ? OBS_CAUSE_TURNS : 0;
            causes |= x->named || s->stand.tags != x->tags || s->stand.syncs != x->syncs ? OBS_CAUSE_NAMED : 0;
        }
        causes |= sm->n <= OBS_START_DUMPS ? OBS_CAUSE_START : 0;
        x->has_prev = true;
        x->prev = sm->n;
        x->tags = s->stand.tags;
        x->syncs = s->stand.syncs;
        x->turns = x->named = false;
        flags = OBS_FLAG_PHASE | (causes ? OBS_LLI_SLIP : 0);
    } else if (!settled) {
        flags = OBS_LLI_HALF_CYCLE;
    }
    c->doppler = s->doppler;
    c->cn0 = s->cn0;
    c->causes = (uint16_t)causes;
    c->system = SYSTEM[x->signal];
    c->prn = (uint8_t)x->prn;
    c->signal = x->signal;
    c->flags = (uint8_t)(flags | (sm->n != s->n ? OBS_FLAG_LOST : 0));
}

static bool before(const struct obs_cell *a, const struct obs_cell *b)
{
    if (a->system != b->system)
        return a->system < b->system;
    return a->prn != b->prn ? a->prn < b->prn : a->signal < b->signal;
}

/* A set whose sequence and sample count are extended: the model's Receiver.strobe from
   there on. `late` says that a slot's count of turns no longer reaches back to the set. */
static int strobe(struct obs_rx *rx, int64_t seq, int64_t sample, uint32_t mask,
                  const struct obs_sampled *sampled, bool late, struct obs_epoch *out)
{
    const struct obs_state *state[OBS_SLOTS];
    int64_t kept[OBS_SLOTS], rx_ms;
    uint32_t present = 0, part;
    int32_t week = 0;
    bool any_week = false, has_week = false, majority = false;
    double tow;
    unsigned i, j, count = 0;
    int latest;

    for (i = 0; i < rx->n_ended; i++)
        tell(rx, EVT_TRACK_END, rx->ended[i]);
    rx->n_ended = 0;
    for (i = 0; i < OBS_SLOTS; i++) /* the count has moved on, whatever becomes of the set */
        if (mask >> i & 1u && fabs(sampled[i].residual) > OBS_TURN_LIMIT)
            rx->slot[i].turns = true;
    if (rx->any_set) {
        if (seq <= rx->last_seq || sample <= rx->last_sample) {
            tell(rx, EVT_SEQ_REPEAT, NO_SLOT);
            return 0;
        }
        if (seq > rx->last_seq + 1) {
            rx->skipped += (uint64_t)(seq - rx->last_seq - 1);
            tell(rx, EVT_SET_SKIPPED, NO_SLOT);
        }
    }
    rx->any_set = true;
    rx->last_seq = seq;
    rx->last_sample = sample;
    for (i = 0; i < OBS_SLOTS; i++) {
        const struct obs_slot *x = &rx->slot[i];

        state[i] = NULL;
        if (!(mask >> i & 1u) || (x->over && sampled[i].n > x->ended))
            continue; /* the slot's observations ended with its loop */
        state[i] = state_of(x, sampled[i].n);
        late = late || state[i] == NULL;
        present |= 1u << i;
    }
    if (late) {
        tell(rx, EVT_SET_LATE, NO_SLOT);
        return 0;
    }
    latest = agreeing(rx, present, state, sampled, kept, &majority);
    if (latest >= 0)
        set_clock(rx, kept[latest], sampled[latest].code, latest, sample, majority);
    if (!rx->has_clock)
        return 0;
    obs_clock_at(&rx->clock, sample, &rx_ms, &part);
    name_pilots(rx, present, state, sampled, kept, rx_ms, part);
    if (part != 0 || floor_mod(rx_ms, rx->interval) != 0)
        return 0;
    /* the week of the receiver time; while the satellites name weeks without a majority
       for one, no L1 slot gives an observation, and one that names another week gives none */
    tow = (double)floor_mod(rx_ms, OBS_WEEK_MS) / 1000.0;
    if (rx->store != NULL) {
        for (i = 1; i <= EPH_GPS_PRNS && !any_week; i++)
            any_week = eph_named(rx->store, EPH_GPS, (uint8_t)i, tow, &week);
        for (i = 1; i <= EPH_GALILEO_PRNS && !any_week; i++)
            any_week = eph_named(rx->store, EPH_GALILEO, (uint8_t)i, tow, &week);
        has_week = any_week && eph_week(rx->store, tow, &week);
    }
    for (i = 0; i < OBS_SLOTS; i++) {
        struct obs_slot *x = &rx->slot[i];
        struct obs_cell made;
        int32_t named;
        int64_t tx_ms;

        if (!(present >> i & 1u))
            continue;
        if (x->signal == LOOP_L1CA) {
            if (kept[i] < 0 || (any_week && !has_week))
                continue;
            if (has_week && eph_named(rx->store, EPH_GPS, (uint8_t)x->prn, tow, &named) && named != week)
                continue;
            tx_ms = kept[i];
        } else if (x->time0 < 0 || !state[i]->stand.stood) {
            continue;
        } else {
            tx_ms = floor_mod(x->time0 + sampled[i].n, OBS_WEEK_MS);
        }
        cell(&made, rx, x, state[i], &sampled[i], rx_ms, part, tx_ms);
        for (j = count++; j > 0 && before(&made, &out->cell[j - 1]); j--)
            out->cell[j] = out->cell[j - 1];
        out->cell[j] = made;
    }
    if (count == 0)
        return 0;
    out->seq = (uint64_t)seq;
    out->sample = (uint64_t)sample;
    out->ms = (uint32_t)floor_mod(rx_ms, OBS_WEEK_MS);
    out->week = has_week ? (uint16_t)week : OBS_NO_WEEK;
    out->count = (uint8_t)count;
    return 1;
}

int obs_strobe(struct obs_rx *rx, uint32_t seq, uint64_t sample, uint32_t mask,
               const struct obs_sampled *sampled, struct obs_epoch *out)
{
    const int64_t seq_x = extended(&rx->seq, 32, seq);
    const int64_t sample_x = extended(&rx->samples, 48, sample);
    unsigned i;

    if (!rx->any_set || (seq_x > rx->last_seq && sample_x > rx->last_sample)) {
        if (OBS_SLOTS < 32 && mask >> (OBS_SLOTS % 32) != 0)
            return -1;
        for (i = 0; i < OBS_SLOTS; i++) {
            const struct obs_slot *x = &rx->slot[i];

            if (!(mask >> i & 1u))
                continue;
            if (!x->started || sampled[i].code >= x->units)
                return -1;
            if (sampled[i].n > x->last && !(x->over && sampled[i].n > x->ended))
                return -1;
        }
    }
    obs_extend(&rx->seq, 32, seq);
    obs_extend(&rx->samples, 48, sample);
    rx->n_events = rx->event_at = 0;
    rx->has_epoch = false;
    return strobe(rx, seq_x, sample_x, mask, sampled, false, out);
}

int obs_event(struct obs_rx *rx, uint32_t *event)
{
    if (rx->event_at >= rx->n_events)
        return 0;
    *event = rx->events[rx->event_at++];
    return 1;
}

int obs_set(struct obs_rx *rx, const struct obs_latch_set *set)
{
    struct obs_queued *q = &rx->queue[(rx->queue_at + rx->queued) % OBS_QUEUE];
    unsigned i;

    if (rx->queued == OBS_QUEUE)
        return -1;
    for (i = 0; i < OBS_SLOTS; i++)
        if (set->mask >> i & 1u && rx->slot[i].started
            && set->slot[i].code_chip >= 4u * CHIPS[rx->slot[i].signal])
            return -1;
    q->seq_raw = set->seq_raw;
    q->sample_raw = set->sample_raw;
    q->mask = 0;
    for (i = 0; i < OBS_SLOTS; i++) {
        struct obs_slot *x = &rx->slot[i];
        int64_t n;

        if (!(set->mask >> i & 1u) || !x->started)
            continue;
        n = obs_extend(&x->count, 32, set->slot[i].dump_cnt) - x->skip_first;
        if (n < 0)
            continue;
        q->slot[i].n = n;
        q->slot[i].code = (uint64_t)set->slot[i].code_chip << 32 | set->slot[i].code_frac;
        q->slot[i].carr_phase = set->slot[i].carr_phase;
        q->mask |= 1u << i;
    }
    rx->queued++;
    return 0;
}

/* Take the first set of the queue when every slot it holds has had the result of the
   dump under way or has ended: false while one has not. */
static bool unqueue(struct obs_rx *rx)
{
    const struct obs_queued *q = &rx->queue[rx->queue_at];
    struct obs_sampled sampled[OBS_SLOTS];
    uint32_t mask = q->mask;
    int64_t seq, sample;
    bool late = false;
    unsigned i;

    for (i = 0; i < OBS_SLOTS; i++)
        if (mask >> i & 1u && rx->slot[i].last < q->slot[i].n && !rx->slot[i].over)
            return false;
    seq = obs_extend(&rx->seq, 32, q->seq_raw);
    sample = obs_extend(&rx->samples, 48, q->sample_raw);
    for (i = 0; i < OBS_SLOTS; i++) {
        struct obs_slot *x = &rx->slot[i];
        int found;

        if (!(mask >> i & 1u))
            continue;
        sampled[i].n = q->slot[i].n;
        sampled[i].code = q->slot[i].code;
        sampled[i].adr = sampled[i].residual = 0.0;
        if (x->over && sampled[i].n > x->ended)
            continue;
        found = obs_turns_at(&x->carrier, sampled[i].n, (double)sampled[i].code / (double)x->units,
                             q->slot[i].carr_phase, sample, &sampled[i].adr, &sampled[i].residual);
        if (found == -2)
            late = true;
        else if (found != 0)
            mask &= ~(1u << i); /* no count of turns over this strobe: no observation at it */
    }
    rx->queue_at = (uint8_t)((rx->queue_at + 1u) % OBS_QUEUE);
    rx->queued--;
    rx->n_events = rx->event_at = 0;
    rx->has_epoch = strobe(rx, seq, sample, mask, sampled, late, &rx->epoch) == 1;
    return true;
}

int obs_epoch_ready(struct obs_rx *rx, struct obs_epoch *out, uint32_t *event)
{
    for (;;) {
        if (obs_event(rx, event))
            return OBS_EVENT;
        if (rx->has_epoch) {
            rx->has_epoch = false;
            *out = rx->epoch;
            return OBS_EPOCH;
        }
        if (rx->queued == 0 || !unqueue(rx))
            return OBS_NONE;
    }
}
