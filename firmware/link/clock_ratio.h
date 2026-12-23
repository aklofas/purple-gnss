/*
 * The ratio of the two clocks. The processor's timer puts an edge on the FPGA's event
 * input at a period it knows in its own ticks, and the FPGA stamps each edge with its
 * sample count: two stamps give timer ticks per sample.
 */
#ifndef CLOCK_RATIO_H
#define CLOCK_RATIO_H

#include <stdint.h>

/* The stamp measured from, and the ratio once two stamps gave one: timer ticks per sample
   as a number of 32 fraction bits. Zeroed before its first use. */
struct link_ratio {
    uint32_t seq;       /* EVT_SEQ of the stamp; 0 while there is none */
    uint64_t sample;
    int valid;
    uint64_t q32;
};

/* Take a stamp: the event's number and its sample count, with the timer's ticks between
   two edges. 1 when q32 is new: (edges x ticks_per_edge x 2^32) / samples since the stamp
   before, rounded down. 0, with `valid` and q32 as they were, for the first stamp, for the
   same stamp again (EVT_SEQ 0, no event yet, is a zeroed structure's own), and for a pair
   that gives no ratio between 1 and 16 ticks per sample or lies 2^32 samples or more
   apart; a stamp refused for its ratio is still the one the next is measured from. */
int link_ratio_update(struct link_ratio *r, uint32_t evt_seq, uint64_t evt_sample,
                      uint32_t ticks_per_edge);

/* The same from the four words as they are read: EVT_SEQ, EVT_SAMPLE_LO, EVT_SAMPLE_HI
   and EVT_SEQ again. 0, and nothing taken, when the two sequence numbers differ: an event
   landed between the words. */
int link_ratio_words(struct link_ratio *r, const uint32_t words[4], uint32_t ticks_per_edge);

#endif
