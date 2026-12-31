/*
 * The ratio of the two clocks. The processor's timer puts an edge on the FPGA's event
 * input at a period it knows in its own ticks, and the FPGA stamps each edge with its
 * sample count: two stamps give timer ticks per sample.
 */
#ifndef CLOCK_RATIO_H
#define CLOCK_RATIO_H

#include <stdint.h>

/* The stamp measured from, and the ratio once two stamps gave one: timer ticks per sample
   as a number of 32 fraction bits. Zeroed before its first use; `rated` may be set then. */
struct link_ratio {
    uint32_t seq;       /* EVT_SEQ of the stamp; 0 while there is none */
    uint64_t sample;
    int valid;
    uint64_t q32;
    /* The ratio of the two clocks' rated frequencies in the same form, or 0. The event
       input takes any edge, and an edge the timer did not make counts like one it made:
       with a rated ratio, a measurement is refused when it lies more than an eighth of
       the rated ratio from it (an oscillator without a crystal is rated to several
       percent). With a ratio in use it is taken when it lies within one part in 512 of
       that one; without, when the measurement before it was not refused for the rated
       ratio and the two agree to one part in 1024. */
    uint64_t rated;
    uint64_t last;      /* the measurement before, when it was near the rated ratio; kept
                           over a stamp that gave no measurement at all (the same stamp
                           again, a torn one, one 2^32 samples or more on) */
    uint32_t misses;    /* stamps in a row that gave no ratio while one was in use */
};

/* The window in which a measurement is taken for a ratio in use, one part in 512, in
   parts per million rounded up. A ratio in use can be that far from what the clocks do
   now without being replaced: whoever turns samples into ticks with it allows for no
   less (the in-time rule's margin_ppm). */
#define LINK_RATIO_WINDOW_PPM 1954u

/* Take a stamp: the event's number and its sample count, with the timer's ticks between
   two edges. 1 when q32 is new: (edges x ticks_per_edge x 2^32) / samples since the stamp
   before, rounded down. 0 for the first stamp, for the same stamp again (EVT_SEQ 0, no
   event yet, is a zeroed structure's own), and for a pair that gives no ratio between 1
   and 16 ticks per sample or lies 2^32 samples or more apart, and with a rated ratio for a
   measurement that is far from it, far from the ratio in use or, without one in use, not
   confirmed by the one before; a stamp refused for its ratio is still the one the next is
   measured from. `valid` and q32 stay as they were, until four stamps in a row have given
   no ratio: the one in use is then as old as the clock may have moved, and `valid` and
   q32 are 0 until a ratio is taken again. Only stamps given here are counted: a caller
   whose stamps can fail to arrive ages the ratio in use by its own clock as well. */
int link_ratio_update(struct link_ratio *r, uint32_t evt_seq, uint64_t evt_sample,
                      uint32_t ticks_per_edge);

/* The same from the four words as they are read: EVT_SEQ, EVT_SAMPLE_LO, EVT_SAMPLE_HI
   and EVT_SEQ again. 0, and no stamp taken, when the two sequence numbers differ: an
   event landed between the words. It counts as a stamp that gave no ratio. */
int link_ratio_words(struct link_ratio *r, const uint32_t words[4], uint32_t ticks_per_edge);

#endif
