#include "clock_ratio.h"

int link_ratio_update(struct link_ratio *r, uint32_t evt_seq, uint64_t evt_sample,
                      uint32_t ticks_per_edge)
{
    const uint32_t edges = evt_seq - r->seq;        /* the sequence number wraps */
    const uint64_t samples = evt_sample - r->sample;
    const int first = r->seq == 0u;
    uint64_t ticks, whole, rest;

    r->seq = evt_seq;
    r->sample = evt_sample;
    /* the same stamp again has no samples between; so has a core that has stamped
       nothing, whose words all read zero */
    if (first || samples == 0u || samples >> 32) {
        return 0;
    }
    /* ticks x 2^32 / samples in two steps: the remainder is under 2^32, so its product
       with 2^32 fits */
    ticks = (uint64_t)edges * ticks_per_edge;
    whole = ticks / samples;
    rest = ticks % samples;
    if (whole < 1u || whole > 16u || (whole == 16u && rest != 0u)) {
        return 0;
    }
    r->q32 = (whole << 32) + (rest << 32) / samples;
    r->valid = 1;
    return 1;
}

int link_ratio_words(struct link_ratio *r, const uint32_t words[4], uint32_t ticks_per_edge)
{
    if (words[0] != words[3]) {
        return 0;
    }
    return link_ratio_update(r, words[0], ((uint64_t)words[2] << 32) | words[1], ticks_per_edge);
}
