/* The observations of a receiver that runs: from the results of the loops, the steps of
   the navigation data decodes and the latch sets of the measurement strobes to
   pseudorange, carrier phase, Doppler and C/N0 with their flags, at the epochs of one
   receiver clock. The model's rules (fpgamodel.obs) in C, with the model's names where C
   allows; docs/receiver-rules.md says what the rules are, and names where their reasons
   are.

   Dumps. A dump is one code period, numbered as the decode numbers them (a result's
   `epoch` less one). A strobe falls into the period of some dump n, the period under way.
   A slot's part of an epoch is formed from what the slot had seen before the result of
   dump n, with the Doppler and the C/N0 of that result. A slot keeps that state for its
   last OBS_HISTORY results, so a slot's part of a set's epoch is the same whenever the
   set comes, and there is none when it comes too late. Not kept by dump number: the week
   and the vote on it are the store's when the epoch is formed, and a track's end is told
   with the next set taken.

   Two ways in. A latch set as the core gives it goes to obs_set, which queues it; its
   epoch comes out of obs_epoch_ready once every slot the set holds has had the result of
   the dump under way. A set already sampled (the dump, the code phase and the
   accumulated carrier phase of each slot) goes to obs_strobe at once.

   The arithmetic of a time is in integers to the last step: whole milliseconds, the
   parts of a millisecond and the units of a code period; then binary64 operations in a
   fixed order. Nothing is allocated and no kernel call is made.

   Returns. A function that takes something in (a configuration, a slot's start, a set)
   answers 0, or a negative number when it refuses, with nothing changed: a caller checks
   it. A function that asks (obs_event, obs_epoch_ready) answers what it found.

   One caller. Nothing here locks. obs_slot, obs_dump, obs_set, obs_strobe and
   obs_epoch_ready are one caller's, and none may run inside another: an epoch is formed
   from the states a dump writes, so a program that takes dumps in one task and forms
   epochs in another gives no dump while an epoch is formed.

   Against the model. What the model refuses by raising is refused here by the answer.
   Three things differ: obs_dump answers nothing, so a result for a slot that does not
   exist or is not started is passed over; obs_set refuses a set for a quarter chip past
   the code of any started slot it names, also of a slot it would then leave out, where
   the model's driver looks at the slots it takes; and the model has no limit of size,
   so it takes the slot numbers, the sample rates and the lengths of run that are
   refused or bounded here. */
#ifndef OBS_H
#define OBS_H

#include <stdbool.h>
#include <stdint.h>

#include "eph.h"
#include "loop.h"
#include "nav.h"
#include "obs_consts.h"

#ifndef OBS_SLOTS
#define OBS_SLOTS 32 /* at most 32: a set names its slots in a word */
#endif
#define OBS_QUEUE 4u                          /* latch sets that can wait for their results */
#define OBS_TURN_PERIODS (OBS_HISTORY + 3u)   /* periods back whose carrier words are kept */
#define OBS_EVENTS (2 * OBS_SLOTS + 3)        /* no fewer than one set can give */

/* What obs_epoch_ready gives. */
enum { OBS_NONE, OBS_EVENT, OBS_EPOCH };

/* An event as one word: an EVT_ code and the slot it is of, OBS_NO_SLOT for none. */
#define OBS_EVENT_CODE(event) ((event) & 0xFFu)
#define OBS_EVENT_SLOT(event) ((event) >> 8 & 0xFFu)

/* A counter of the core's extended by its differences: a word that lies more than half
   the range behind the one before has gone on past the counter's end; one that lies half
   the range or less behind is a step back. */
struct obs_counter {
    int64_t last;
    bool any;
};

/* The receiver clock: `ms` milliseconds of the week at the sample count `sample`, and
   from there on `q` milliseconds every `p` samples. */
struct obs_clock {
    int64_t ms, sample;
    uint32_t p, q;
};

/* The accumulated carrier phase of one slot, counted between its strobes from the step
   words the loop gave, with the IF `num / den` of the sample rate removed. The word of
   dump j's result is in force from the period of dump j + 2; before that, the word the
   channel was started with. Kept: the sum of the words in force over whole periods, the
   last periods' own, and the strobe before. */
struct obs_turns {
    int64_t next;   /* the first period whose word is not yet known */
    uint64_t total; /* the words in force over the periods before `next`, modulo 2^64 */
    int64_t turns;
    uint64_t ring_total[OBS_TURN_PERIODS]; /* by period: the total before it, and its word */
    int32_t ring_word[OBS_TURN_PERIODS];
    int32_t word_now;
    uint32_t num, den;
    /* the strobe before */
    int64_t n0, sample0;
    uint64_t total0;
    double f0;
    uint32_t phase0, part0;
    int32_t word0;
    bool before;
};

/* The dumps of a slot's last events, -1 while there was none. */
struct obs_marks {
    int64_t window;    /* the last dump at which a lock window closed unlocked */
    int64_t fade;      /* the last held dump with the fade up */
    int64_t coast;     /* the last dump that completed a coasted sum */
    int64_t wrap;      /* the last dump that completed a sum taken near the wrap */
    int64_t gap;       /* the last dump with lost dumps before it */
    int64_t late;      /* the last dump whose step words reached the channel late */
    int64_t flip;      /* the last dump at which the decode read the other data polarity */
    int64_t chain_end; /* the last dump of the last word of the chain of words */
};

/* How a slot stands: its lock, its tag or its sync. */
struct obs_stand {
    int64_t tag_dump, origin;
    uint32_t tag_ms;
    uint32_t tags;  /* how many times a tag came */
    uint32_t syncs; /* how many times a sync was found */
    int8_t polarity;
    bool lock;      /* the last lock window that closed was locked */
    bool tagged, inverted;
    bool stood;     /* a pilot's sync has stood */
};

/* What a slot had seen before the result of dump `n`, with that result's Doppler and
   C/N0. `first` is the first of the lost dumps before `n` that this state serves too.
   Its two parts are small, so that a dump copies them without a call of the C library. */
struct obs_state {
    int64_t n, first;
    double doppler, cn0;
    struct obs_stand stand;
    struct obs_marks marks;
};

/* One slot: its rules dump by dump, what its time and its last phase rest on, and its
   latches. */
struct obs_slot {
    struct obs_stand stand; /* what the next result will find */
    struct obs_marks marks;
    struct obs_state history[OBS_HISTORY];
    struct obs_turns carrier;
    struct obs_counter count; /* the channel's count of dumps */
    uint64_t units;           /* of code phase in one code period */
    int64_t last;             /* the dump of the last result, -1 before the first */
    int64_t ended;            /* where `over`: the dump whose result ended the track; of a
                                 loop that ended without a dump of its own, its last one,
                                 which is -1 where it had none */
    int64_t prev;             /* the dump of the last phase given */
    int64_t time0;            /* a pilot's time: ms of the week at its dump 0, -1 for none */
    uint32_t held[16];        /* the held dumps of the last OBS_FADE_SPAN_DUMPS, a bit each */
    uint32_t n_held;
    uint32_t sums;            /* coherent sums since the sync */
    uint32_t prn;
    uint32_t tags, syncs;     /* the counts of tags and syncs at the last phase given */
    uint32_t refused;         /* the count of tags when the slot was outvoted */
    uint32_t time_syncs;      /* the count of syncs a pilot's time was named under */
    uint8_t signal, at, kept; /* where the next state goes, how many the history holds */
    int8_t partner;           /* the L1 slot an L5 slot takes its time from, -1 for none */
    bool started, skip_first, synced;
    bool over;                /* the track has ended */
    bool has_prev;
    bool turns;               /* the count of turns was not believed since */
    bool named;               /* the clock or the slot's time was named again since */
    bool has_refused;
    bool was_named;           /* the pilot has had a time */
};

struct obs_config {
    uint32_t fs_num, fs_den;       /* the sample rate in Hz, a ratio */
    uint32_t interval_ms;          /* the epoch grid */
    const struct eph_store *store; /* names the week; NULL: no epoch has one */
};

struct obs_slot_config {
    enum loop_signal signal;
    uint32_t prn;
    int partner;             /* of a GPS L5 slot: its satellite's L1 slot, -1 for none */
    uint32_t carr_step0;     /* the carrier word the channel is started with */
    uint32_t if_num, if_den; /* the IF as a ratio of the sample rate */
    bool skip_first;         /* the loop skips a partial first dump: the channel's count of
                                dumps is one ahead of the results' */
};

/* A latch set as the core gives it: the raw 32-bit sequence and 48-bit sample count, the
   slots it holds, and each one's latched code phase, carrier phase and count of dumps. */
struct obs_latch_set {
    uint64_t seq_raw, sample_raw;
    uint32_t mask;
    struct {
        uint32_t code_frac, code_chip, carr_phase, dump_cnt;
    } slot[OBS_SLOTS];
};

/* One slot at one strobe: the dump `n` whose period is under way, the code phase into it
   in the units of the slot's signal, the accumulated carrier phase in cycles and the
   residual of its count of turns. */
struct obs_sampled {
    int64_t n;
    uint64_t code;
    double adr, residual;
};

/* One slot's observation at an epoch, the log's fields: m, cycles (0.0 when no phase is
   given), Hz, dB-Hz; the OBS_CAUSE_ bits behind the lost-lock bit; the system's letter,
   the signal as the loops number it, and the flags: OBS_LLI_ and OBS_FLAG_ bits. */
struct obs_cell {
    double pseudorange, phase, doppler, cn0;
    uint16_t causes;
    uint8_t system, prn, signal, flags;
};

/* The observations of one epoch: the latch set's sequence and sample count, both
   extended, receiver time in ms of the week, the week (OBS_NO_WEEK while none is known)
   and the cells in the order of system, PRN and signal. */
struct obs_epoch {
    uint64_t seq, sample;
    uint32_t ms;
    uint16_t week;
    uint8_t count;
    struct obs_cell cell[OBS_SLOTS];
};

/* A latch set that waits for its results. */
struct obs_queued {
    uint64_t seq_raw, sample_raw;
    uint32_t mask;
    struct {
        int64_t n;
        uint64_t code;
        uint32_t carr_phase;
    } slot[OBS_SLOTS];
};

/* The receiver's state, all of it. */
struct obs_rx {
    struct obs_slot slot[OBS_SLOTS];
    struct obs_queued queue[OBS_QUEUE];
    struct obs_epoch epoch;        /* an epoch that waits for its events to be read */
    const struct eph_store *store;
    struct obs_clock clock;
    struct obs_counter seq, samples;
    int64_t last_seq, last_sample; /* the last set's */
    uint64_t skipped;              /* latch sets that never came */
    uint32_t interval;
    int32_t clock_slot;            /* the slot whose transmit time set the clock */
    uint16_t events[OBS_EVENTS];
    uint8_t n_events, event_at;
    uint8_t ended[OBS_SLOTS];      /* the slots whose tracks ended since the last set */
    uint8_t n_ended;
    uint8_t queue_at, queued;
    bool has_clock, any_set, has_epoch;
    bool clock_sure;               /* a majority set the clock or has been compared with it */
};

/* The pieces, as the model has them. */

/* Take a word of a counter of `bits` bits; the counter extended. */
int64_t obs_extend(struct obs_counter *c, unsigned bits, uint64_t word);

/* The units of code phase in one code period: a latch counts quarter chips and 2^-32 of
   one. 0 for a signal without observations. */
uint64_t obs_code_units(enum loop_signal signal);

/* Give a clock its rate. 0, or -1 for a rate of zero or one of which the fewest
   milliseconds that hold a whole number of samples are more than 32,767. */
int obs_clock_rate(struct obs_clock *c, uint32_t fs_num, uint32_t fs_den);

/* Receiver time at a sample count: whole milliseconds, counted on past the end of the
   week, and parts of `p` into the millisecond. The count of samples since the clock was
   set times q, the milliseconds of the rate in lowest terms, must fit 63 bits: no limit
   in practice at q = 1 (every rate of whole kilohertz), 2^63 / 32,767 samples at the
   largest q, 85 days at a rate near 38.4 MHz. */
void obs_clock_at(const struct obs_clock *c, int64_t sample, int64_t *ms, uint32_t *part);

/* The pseudorange in m of a receive time `w_ms` whole milliseconds and `part / p` of one
   after the start of a code period, `code / units` of a millisecond into that period.
   The two parts of a millisecond are subtracted over their common denominator, which
   must fit 63 bits; then one division, one sum and one product in binary64. */
double obs_pseudorange(int64_t w_ms, uint32_t part, uint32_t p, uint64_t code, uint64_t units);

/* Start a count of turns. 0, or -1 for an IF that is no ratio below one or whose
   denominator is above 2^31. */
int obs_turns_init(struct obs_turns *t, uint32_t carr_step0, uint32_t if_num, uint32_t if_den);

/* Take the step word of dump `n`'s result. 0, or -1 for a word that is not after the
   last one taken, which changes nothing. */
int obs_turns_word(struct obs_turns *t, int64_t n, uint32_t carr_step);

/* The accumulated phase and the residual of the count, in cycles, at a strobe on the
   sample count `sample`, `f` of the way through the period of dump `n`, with the latched
   NCO phase `carr_phase`. 0; or, with nothing changed, -1 for a period whose word is not
   known yet, -2 for one too long ago, -3 when the two strobes are no time apart that a
   count could be made over. */
int obs_turns_at(struct obs_turns *t, int64_t n, double f, uint32_t carr_phase, int64_t sample,
                 double *adr, double *residual);

/* The receiver. */

/* Start a receiver without slots. 0, or -1 for a grid of zero or one that does not
   divide a week (the grid is counted on the clock's milliseconds, which run on past the
   week's end), a sample rate obs_clock_rate refuses, or one whose times the 64-bit
   arithmetic does not hold: more than 52,480 parts in a millisecond. */
int obs_init(struct obs_rx *rx, const struct obs_config *c);

/* Start a slot. 0, or -1 for one it refuses: a slot that does not exist or is started
   already, a signal without observations, a PRN past 255, an IF that is no ratio below
   one with a denominator up to 2^31, a partner of a slot that is no GPS L5 slot, a
   partner that is no started L1 C/A slot of the same satellite. */
int obs_slot(struct obs_rx *rx, int slot, const struct obs_slot_config *c);

/* Take a slot's result of a dump and, of an L1 slot, the decode's step at it (NULL for
   none). The step word of every result that has a dump goes to the count of turns,
   after the track's end too. A result without a dump (`epoch` 0), or one that is not
   after the slot's last one, is not taken, but for its end: a
   loop that ends on lost dumps or on a sum past the limit gives its end under the number
   of its last dump, and the track ends at that dump. */
void obs_dump(struct obs_rx *rx, int slot, const struct loop_result *r, const struct nav_step *nav);

/* Take a set already sampled: its sequence and sample count as the core counts them and
   the slots of `mask`, each with its entry of `sampled` (an array of OBS_SLOTS). 1 with
   the epoch in *out; 0 where there is none (before the clock, off the grid, a set out of
   order or too late, no slot with an observation); -1, with nothing changed, for a set
   in order that names a slot not started, a code phase past its period, or a dump whose
   result has not come. The events since the set before are read with obs_event. */
int obs_strobe(struct obs_rx *rx, uint32_t seq, uint64_t sample, uint32_t mask,
               const struct obs_sampled *sampled, struct obs_epoch *out);

/* The next event of the last set taken: 1 with *event, 0 when there is no more. */
int obs_event(struct obs_rx *rx, uint32_t *event);

/* Queue a latch set. Slots that are not started and slots whose count of dumps is before
   their first whole dump are left out of it. 0, or -1 for a set that is not taken: the
   queue is full, or a quarter chip lies past the slot's code. */
int obs_set(struct obs_rx *rx, const struct obs_latch_set *set);

/* Go on with the queued sets, in order. OBS_EVENT with one event in *event; OBS_EPOCH
   with an epoch in *out, after its set's events; OBS_NONE when the queue is empty or its
   first set still waits: a slot it holds has neither had the result of the dump under
   way nor ended. Call it until it says OBS_NONE. */
int obs_epoch_ready(struct obs_rx *rx, struct obs_epoch *out, uint32_t *event);

#endif
