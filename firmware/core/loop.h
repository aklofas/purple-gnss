/*
 * The tracking loops of one channel: from the sums of each dump, the carrier and code
 * step words for the next code period.
 *
 * This is the model's loop (fpga/model, fpgamodel.loop) in C, line for line, and it keeps
 * to the arithmetic that module states: binary64 throughout, every operation rounded once
 * in the order written, nothing fused; powers of the integer sums formed in 64-bit
 * integers and converted once; sqrt for a magnitude, rint for the words. Built with the
 * model's C library it gives the model's results in every field, the doubles bit for bit;
 * on another library the words and the decisions.
 *
 * A dump is one code period of 1 ms. GPS L1 C/A is tracked on its one component; GPS L5
 * and Galileo E5a on their pilot, whose secondary code the loop finds in the prompts
 * itself, and from that sync on it sums the prompts over 20 ms with the secondary chips
 * removed and gives the data component's symbols.
 *
 * The loop is told how many dumps were lost before the one it is given, never a dump
 * count, and its own count of epochs is 64 bits wide: it does not wrap. Nothing here
 * allocates, waits or calls a kernel.
 */
#ifndef LOOP_H
#define LOOP_H

#include <stdbool.h>
#include <stdint.h>

enum loop_signal { LOOP_L1CA, LOOP_L5, LOOP_E5A };

/* Why a track has ended: the lock was lost; more dumps were lost than a loop rides
   through; a step word a running channel is not given; a dump held a sum larger than a
   channel's can be.

   The step word is one of two. A code word whose high part is not the one the channel
   was started with: the two words written with a dump are the carrier's and the code
   word's low part, and the high part, a write of its own, is not sent while a channel
   runs. The result then has the new word, high part and all. Or a carrier or a chip rate
   that no word says, which the model refuses: a carrier at or past the sample rate, a
   chip rate that is negative, reaches the sample rate or rounds to the whole turn of
   2^34. The result then keeps the last words, beside the Doppler and the rate offset
   that have none.

   The first reason of a dump stands: a track whose lock is lost on the dump whose rate
   no word says has ended for its lock, with its last words. */
enum { LOOP_ENDED_NO, LOOP_ENDED_LOCK, LOOP_ENDED_GAP, LOOP_ENDED_CODE_HIGH, LOOP_ENDED_SUM };

/* What happened at one dump: a lock window closed; a coherent sum was completed, and the
   loop coasted on it; the secondary code was found, or its sync dropped; dumps were lost
   before this one; the step words of the dump before reached the channel late; a data
   symbol ended. */
enum {
    LOOP_EV_WINDOW = 1, LOOP_EV_SUM = 2, LOOP_EV_COAST = 4, LOOP_EV_SYNC = 8,
    LOOP_EV_SYNC_DROPPED = 16, LOOP_EV_GAP = 32, LOOP_EV_LATE = 64, LOOP_EV_SYMBOL = 128
};

#define LOOP_GAP_LIMIT 100u /* lost dumps in a row a loop rides through */
#define LOOP_SUM_LIMIT (1 << 24) /* the largest size of a channel's sum */
/* The last prompts a pilot loop keeps to find its secondary code in: the phase lock is
   read off 100 of them, and no secondary code is longer. */
#define LOOP_RING 100u

/* A loop's start: the signal and its PRN, the sample rate and the IF in Hz, the
   acquisition's Doppler in Hz and C/N0 in dB-Hz. skip_first drops the first dump: a
   channel started in mid-period dumps a partial period first. */
struct loop_config {
    enum loop_signal signal;
    uint32_t prn;
    double fs, f_if, doppler, cn0;
    bool skip_first;
};

/* What one update gives, the model's StepResult field for field. No double is ever nan: a
   value that is not valid is 0.0 and its flag says so. */
struct loop_result {
    uint64_t epoch;        /* the loop's count of this dump, the lost ones before it counted;
                              a skipped first dump adds none: 0, or the count of those lost */
    uint64_t code_step;    /* 34 bits */
    uint64_t sync_origin;  /* the secondary code's, set with LOOP_EV_SYNC and kept until
                              LOOP_EV_SYNC_DROPPED, whose result has it 0 again */
    double doppler;        /* Hz, the loop's estimate: what the words are made from */
    double rate_offset;    /* chips/s, added to the chip rate the Doppler gives */
    double phase_error;    /* cycles, the error this update took */
    double cn0;            /* dB-Hz, of the last lock window; the start's before the first */
    double phase_lock;     /* cos 2 phi over the last lock window */
    double symbol;         /* the data symbol's sum, with LOOP_EV_SYMBOL */
    uint32_t carr_step;
    uint32_t gap;          /* the dumps lost, with LOOP_EV_GAP */
    uint32_t no_power;     /* the lock windows in a row without a lock value */
    uint16_t events;       /* LOOP_EV_ bits of this dump alone */
    uint8_t ended;         /* LOOP_ENDED_NO while the track goes on, else why it ended */
    int8_t sync_polarity;  /* +1 or -1 with a sync, else 0: before one and from its drop */
    bool phase_valid;      /* the update took a phase error */
    bool fading;           /* level: the carrier loop's integrator is held */
    bool coasting;         /* level: the last coherent sum was not taken; a dropped sync
                              clears it, on the result that has that sum's LOOP_EV_COAST */
    bool lock_valid;       /* the last lock window has a lock value */
};

/* One loop's state, all of it: the caller keeps one per channel. Its fields are the
   loop's own, except `result`. */
struct loop {
    struct loop_result result; /* the last update's; after loop_init the words of the start */
    double fs, f_if;
    double doppler, cn0, rate_offset;
    uint64_t epoch;
    uint64_t close;            /* the epoch at which the lock window under way is due */
    double pull_re, pull_im;   /* the pull-in: the prompt before */
    /* the Costas loop and its integrator hold */
    double err_prev, phase_acc, fade_sum, fade_ref;
    double sum_e, sum_l;       /* early and late magnitudes over the 10 ms window */
    /* over the lock window: the prompt's power, its square, and I*I - Q*Q */
    double m2, m4, sum_d;
    double sum_ps;             /* and I*I + Q*Q of what the lock value is formed from */
    double lock;               /* the last lock window's value */
    /* a pilot: the 20 ms sum under way, its two parts and its prompts' power, counted
       from the epoch coh_from, the one after the sync; the data symbol under way */
    int64_t coh_i, coh_q;
    double coh_pow, symbol;
    uint64_t sec_origin, coh_from;
    int32_t ring_i[LOOP_RING], ring_q[LOOP_RING]; /* the last prompts */
    uint32_t ring_at, ring_n;  /* where the next goes, how many the ring holds */
    uint32_t sync_sums, sync_coasts; /* the sums since the sync, to ten, and those coasted */
    uint32_t n_window;         /* the dumps of the lock window under way */
    uint32_t bad_windows, no_power;
    uint32_t prn;
    uint8_t signal, code_hi, pull_stage, ended;
    int8_t sec_polarity;
    bool skip, late, pull_has_prev, fading, coasting, window_void, lock_valid;
    bool synced, in_sum, in_symbol;
};

/* Start a loop. 0, or -1 for a start it refuses: a signal it has no loop for, a pilot's
   PRN whose secondary code it does not have, a Doppler or a C/N0 that is not finite, a
   carrier that is not inside half the sample rate, a chip rate the sample rate cannot
   step. After 0 l->result holds the words to start the channel with; after -1 the loop
   is not one to update. */
int loop_init(struct loop *l, const struct loop_config *c);

/* Take one dump's sums (ie qe ip qp il ql ipd qpd, each the channel's: at most 2^24 in
   size) with the count of dumps lost before it, and give the result with the words for
   the next period. A dump with a larger sum ends the track, and nothing is taken from
   it. A loop that has ended changes nothing and gives its last result again
   without its events: every other field is the ending dump's still, `gap`, `symbol` and
   `phase_valid` among them, so `ended` is the field to read first.

   `r` is the caller's own result, not `&l->result`: the loop keeps the ending dump's
   events there, and an ended loop asked to write over it would clear them. */
void loop_update(struct loop *l, const int32_t sums[8], uint32_t lost, struct loop_result *r);

/* The step words of the last result reached the channel after its next period had begun:
   the next result says so, once. Nothing else changes. A loop that has ended gives no
   events, this one neither. */
void loop_late_commit(struct loop *l);

#endif
