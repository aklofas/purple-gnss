/*
 * The navigation data decode of one GPS L1 C/A channel, as the dumps arrive: the bit
 * phase, the frame, the time tag, the blocks and the chain of words that pass parity.
 *
 * This is the model's decoder (fpga/model, fpgamodel.nav) in C, and it gives the model's
 * step at every dump, field for field. The rules, which the receiver's rules page
 * states:
 *
 * - Sign changes of the in-phase prompt are counted per dump modulo 20 in windows of
 *   2,000 dumps from dump 1,500 on. The first window in which one phase stands out
 *   commits the bit phase, and the bits are formed from that window's own prompts on,
 *   which are kept until then. Three clear windows in a row that name another phase start
 *   the decoder over.
 * - A frame is named where the preamble stands at a bit and 300 bits later, in one
 *   polarity, both pairs of TLM and HOW pass parity and the second HOW's count is the
 *   first's plus one. From then on every 300 bits are a block, decoded when its words
 *   pass parity and its HOW carries the count its place requires. The first block that
 *   decodes tags the channel's time. A pair of headers off the frame, or with a count the
 *   frame does not give, drops the frame and the tag.
 * - With a frame every word is checked as it ends. A subframe's first word that passes
 *   parity and begins with the preamble, in either polarity, begins or carries on the
 *   chain of words and reads the data polarity; a later word that passes carries it on;
 *   a word that fails breaks it until the next such first word.
 * - A lost dump is a prompt of zero. More lost dumps in a row than a loop rides through
 *   (LOOP_GAP_LIMIT) start the decoder over at the dump after them.
 *
 * Nothing here allocates, waits or calls a kernel; the arithmetic is in integers but for
 * one comparison of a window's counts, in doubles as the model makes it.
 */
#ifndef NAV_H
#define NAV_H

#include <stdbool.h>
#include <stdint.h>

#include "obs_consts.h"

#define NAV_WORDS (NAV_SUBFRAME_BITS / NAV_WORD_BITS)
#define NAV_RING_BITS 512u /* the bits a decoder's ring holds: NAV_HISTORY_BITS at least */

/* One subframe that passed parity. Its words are 30 bits each, the first bit received the
   highest, with the data polarity applied: the first begins with the preamble. d29 and d30
   are the two bits before the block in that polarity, which the parity of its first word
   chains from. */
struct nav_block {
    uint32_t prn;
    uint64_t first_dump;   /* the dump of its first bit's first prompt */
    uint8_t sf_id, d29, d30;
    uint32_t tow_count;    /* the count its place in the frame gives it; its HOW says
                              the same time */
    uint32_t words[NAV_WORDS];
};

/* The decoder after one dump, the model's NavStep field for field. */
struct nav_step {
    uint32_t events;       /* NAV_EV_ bits of this dump alone */
    int32_t phase;         /* the dump number modulo 20 at which a bit begins; -1 before
                              a bit phase is committed */
    uint8_t tagged;        /* the first sample of dump tag_dump was transmitted tag_ms
                              milliseconds into the week */
    uint8_t inverted;      /* the prompt carries the data with its sign turned */
    uint8_t has_block;     /* `block` is the block that decoded at this dump */
    uint64_t tag_dump;
    uint32_t tag_ms;
    int64_t chain_end;     /* the last dump of the last word taken into the chain of words;
                              -1 while the frame has none */
    struct nav_block block; /* written only with has_block */
};

/* One decoder's state, all of it: the caller keeps one per channel. */
struct nav {
    uint64_t last;         /* the last dump taken, once `any` */
    uint64_t start;        /* the dump the windows are counted from */
    uint64_t bit0;         /* the first dump of the first bit */
    uint64_t nbits;        /* the bits formed since the phase was committed */
    uint64_t frame_start;  /* the bit at which a subframe of the frame begins */
    uint64_t tag_dump;
    int64_t acc;           /* the bit under way */
    int64_t chain_end;
    uint32_t prn;
    uint32_t frame_count;  /* that subframe's count */
    uint32_t tag_ms;
    uint32_t others;       /* clear windows in a row that named another phase */
    int32_t phase;         /* the committed phase, counted from `start`; -1 before */
    int32_t kept[NAV_SYNC_WINDOW]; /* the window's prompts, until the phase is committed */
    uint16_t counts[NAV_EPOCHS_PER_BIT]; /* the window's sign changes by phase */
    uint8_t ring[NAV_RING_BITS / 8];     /* the last bits as received, by bit number */
    int8_t prev;           /* the sign of the prompt before */
    bool any, framed, frame_inv, tagged, inverted, chain;
};

/* A word's 24 data bits, the first the highest, with the inversion by the last bit of
   the word before it undone. */
static inline uint32_t nav_data(uint32_t word, unsigned d30)
{
    return (word >> 6) ^ (d30 ? 0xFFFFFFu : 0u);
}

/* The time of the week in s at which the subframe begins whose HOW carries `count`: the
   count names the start of the subframe after it. */
static inline uint32_t nav_tow_s(uint32_t count)
{
    return (count * NAV_SUBFRAME_S + NAV_WEEK_S - NAV_SUBFRAME_S) % NAV_WEEK_S;
}

/* Start the decoder of a channel that tracks the satellite `prn`. */
void nav_init(struct nav *v, uint32_t prn);

/* Take the in-phase prompt of dump `n` and say what the decoder holds after it. Dumps are
   taken in order, and a dump that is missing between two is a lost one: a dump that is
   not after the last one taken is not taken, and the step is the decoder's as it stands,
   without events and without a block. */
void nav_dump(struct nav *v, uint64_t n, int32_t prompt_i, struct nav_step *out);

#endif
