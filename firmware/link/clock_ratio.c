#include "clock_ratio.h"

#define MISSES 4u   /* stamps that gave no ratio before the one in use is too old */

static uint64_t apart(uint64_t a, uint64_t b)
{
    return a > b ? a - b : b - a;
}

/* A stamp that gave no ratio: 0. */
static int missed(struct link_ratio *r)
{
    if (r->valid && ++r->misses >= MISSES) {
        r->valid = 0;
        r->q32 = 0;
    }
    return 0;
}

int link_ratio_update(struct link_ratio *r, uint32_t evt_seq, uint64_t evt_sample,
                      uint32_t ticks_per_edge)
{
    const uint32_t edges = evt_seq - r->seq;        /* the sequence number wraps */
    const uint64_t samples = evt_sample - r->sample;
    const int first = r->seq == 0u;
    const uint64_t before = r->last;
    uint64_t ticks, whole, rest, q32;

    r->seq = evt_seq;
    r->sample = evt_sample;
    /* the same stamp again has no samples between; so has a core that has stamped
       nothing, whose words all read zero */
    if (first || samples == 0u || samples >> 32) {
        return missed(r);
    }
    /* ticks x 2^32 / samples in two steps: the remainder is under 2^32, so its product
       with 2^32 fits */
    ticks = (uint64_t)edges * ticks_per_edge;
    whole = ticks / samples;
    rest = ticks % samples;
    r->last = 0;
    if (whole < 1u || whole > 16u || (whole == 16u && rest != 0u)) {
        return missed(r);
    }
    q32 = (whole << 32) + (rest << 32) / samples;
    if (r->rated) {
        /* An edge the timer did not make gives a ratio too: between the limits when it is
           one edge among few, and time after time when the reads of the stamp make it.
           One far from the rated ratio is not a measurement. One near it is taken when it
           is near the ratio in use, which the clock does not leave from one stamp to the
           next; without a ratio in use, when the measurement before it says the same. */
        if (apart(q32, r->rated) > r->rated / 8u) {
            return missed(r);
        }
        r->last = q32;
        if (r->valid ? apart(q32, r->q32) > r->q32 >> 9 : before == 0u || apart(q32, before) > q32 >> 10) {
            return missed(r);
        }
    }
    r->q32 = q32;
    r->valid = 1;
    r->misses = 0;
    return 1;
}

int link_ratio_words(struct link_ratio *r, const uint32_t words[4], uint32_t ticks_per_edge)
{
    if (words[0] != words[3]) {
        return missed(r);
    }
    return link_ratio_update(r, words[0], ((uint64_t)words[2] << 32) | words[1], ticks_per_edge);
}
