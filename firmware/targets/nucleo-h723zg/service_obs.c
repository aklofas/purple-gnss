#include <stdbool.h>
#include <string.h>

#include "board.h"
#include "eph.h"
#include "fix.h"
#include "fpga_regs.h"
#include "loop.h"
#include "nav.h"
#include "obs.h"
#include "obs_consts.h"
#include "olog.h"
#include "service_obs.h"
#include "session.h"

_Static_assert(SESSION_SLOTS <= OBS_SLOTS && SESSION_SLOTS <= FPGA_N_SLOTS && SESSION_L1 <= SESSION_SLOTS,
               "the excerpt's slots are the core's and the program's");

/* where a slot is in its part of the excerpt */
struct slot {
    uint32_t at;                        /* the dump it takes next */
    uint32_t word;                      /* the carrier word before that dump */
    uint32_t i_word, i_mark, i_escape;  /* the next change, mark and escaped word */
    uint32_t lost;                      /* dumps lost that the core has not been told of */
    bool late, fading, has_block;
    struct nav_step block;              /* the block decoded since the set before */
};

/* Everything the chain keeps, in one piece: obsx_setup clears it, and a linker script can
   place it. */
static struct {
    struct obs_rx rx;
    struct eph_store store;
    struct fix_state fix;
    struct obs_epoch epoch;
    struct obs_latch_set latched;
    struct nav nav[SESSION_L1];
    struct slot slot[SESSION_SLOTS];
    uint8_t frame[OLOG_MAX];
    uint32_t set;           /* the excerpt's next set */
    int strobed;            /* a strobe found a slot that did not wait yet */
    volatile int owed;      /* the set is obsx_work's: no slot takes a dump */
    volatile int refused;   /* 1 and the set the core refused: nothing more is taken */
    struct obsx_report now;
} x_;

static void timed(struct obsx_times *t, link_ticks since)
{
    const link_ticks took = board_now() - since;

    t->ticks += took;
    t->n++;
    if (took > t->longest) {
        t->longest = took;
    }
}

/* A record of n bytes goes to the console, whole or not at all. One without bytes is a
   frame that did not fit the buffer: dropped as well. */
static void record(size_t n)
{
    if (n && console_frame(x_.frame, n)) {
        x_.now.records++;
    } else {
        x_.now.dropped++;
    }
}

/* The core at the excerpt's start: 0, or what refused, as obsx_setup returns it. */
static int start(void)
{
    const struct obs_config config = {.fs_num = SESSION_FS_NUM, .fs_den = SESSION_FS_DEN,
                                      .interval_ms = SESSION_INTERVAL_MS, .store = &x_.store};
    const struct olog_header head = {.identity = FPGA_VERSION_ALL, .fs_num = SESSION_FS_NUM,
                                     .fs_den = SESSION_FS_DEN, .interval_ms = SESSION_INTERVAL_MS,
                                     .slots = SESSION_SLOTS};

    eph_init(&x_.store);
    fix_init(&x_.fix);
    if (obs_init(&x_.rx, &config) != 0) {
        return OBSX_INIT;
    }
    /* the L1 slots are the first, so an L5 slot's partner is started before it */
    for (int k = 0; k < SESSION_SLOTS; k++) {
        struct slot *s = &x_.slot[k];

        if (obs_slot(&x_.rx, k, &session_slots[k].start) != 0) {
            return OBSX_SLOT + k;
        }
        if (k < SESSION_L1) {
            nav_init(&x_.nav[k], session_slots[k].start.prn);
        }
        s->at = s->i_word = s->i_mark = s->i_escape = 0;
        s->word = session_slots[k].start.carr_step0;
        s->fading = s->has_block = false;
    }
    x_.set = 0;
    record(olog_header(x_.frame, sizeof x_.frame, &head));
    return 0;
}

/* The dump of slot k under way at the excerpt's next set, counted as the slot's part of
   the excerpt counts them; before 0 when the set does not hold the slot. */
static int64_t under_way(int k)
{
    const struct session_set *set = &session_sets[x_.set];

    if (!(set->mask >> k & 1u)) {
        return -1;
    }
    return (int64_t)set->cell[k].dump_cnt - (session_slots[k].start.skip_first ? 1 : 0);
}

/* 1 when the slot takes no dump: it has had the one under way at the next set. */
static int waits(int k)
{
    return x_.owed || (int64_t)x_.slot[k].at > under_way(k);
}

/* Go past the slot's next dump of the excerpt: its marks, with the carrier word and the
   level of the fade brought up to it, and an L1 slot's prompt. */
static uint32_t pass(int k, int32_t *prompt)
{
    const struct session_slot *e = &session_slots[k];
    struct slot *s = &x_.slot[k];
    const uint32_t n = s->at++;
    uint32_t bits = 0;
    int change = 0;

    if (k < SESSION_L1) {
        *prompt = e->l1[n].prompt;
        change = e->l1[n].word;
    } else if (s->i_word < e->n_words && e->words[s->i_word].dump == n) {
        change = e->words[s->i_word++].change;
    }
    s->word = change == SESSION_ESCAPE ? e->escapes[s->i_escape++] : s->word + (uint32_t)change;
    if (s->i_mark < e->n_marks && e->marks[s->i_mark].dump == n) {
        bits = e->marks[s->i_mark++].bits;
    }
    if (bits & SESSION_FADE) {
        s->fading = !s->fading;
    }
    return bits;
}

/* The slot takes the excerpt's next dump: what the excerpt holds of it goes to the core in
   a loop's result. */
static void give(int k)
{
    const struct session_slot *e = &session_slots[k];
    struct slot *s = &x_.slot[k];
    struct loop_result r;
    struct nav_step step;
    int32_t prompt = 0;
    link_ticks t;
    uint32_t n, bits;

    /* a dump that was lost took its place in the excerpt */
    for (uint32_t i = 0; i < s->lost && s->at + 1u < e->dumps; i++) {
        (void)pass(k, &prompt);
    }
    n = s->at;
    bits = pass(k, &prompt);
    memset(&r, 0, sizeof r);
    r.epoch = (uint64_t)n + 1u;
    r.carr_step = s->word;
    r.fading = s->fading;
    if (bits & SESSION_WINDOW) {
        r.events |= LOOP_EV_WINDOW;
        r.lock_valid = true;
        r.phase_lock = bits & SESSION_LOCKED ? 1.0 : 0.0;
    }
    if (bits & SESSION_SUM) {
        r.events |= LOOP_EV_SUM | (bits & SESSION_COAST ? LOOP_EV_COAST : 0);
        r.phase_valid = (bits & SESSION_WRAP) != 0;
        r.phase_error = r.phase_valid ? OBS_NEAR_WRAP : 0.0;
    }
    if (bits & SESSION_SYNC) {
        r.events |= LOOP_EV_SYNC;
        r.sync_origin = e->sync_origin;
        r.sync_polarity = bits & SESSION_NEGATIVE ? -1 : 1;
    }
    if (bits & SESSION_DROPPED) {
        r.events |= LOOP_EV_SYNC_DROPPED;
    }
    if (s->lost) {
        r.events |= LOOP_EV_GAP;
        r.gap = s->lost;
        x_.now.lost += s->lost;
        s->lost = 0;
    }
    if (s->late) {
        r.events |= LOOP_EV_LATE;
        x_.now.late++;
        s->late = false;
    }
    /* An observation's Doppler and C/N0 are those of the result of the dump under way.
       After a lost dump the result that stands for it is a later one, whose two values
       the excerpt does not hold: they stay zero. */
    if (under_way(k) == (int64_t)n) {
        r.doppler = session_sets[x_.set].cell[k].doppler;
        r.cn0 = session_sets[x_.set].cell[k].cn0;
    }
    x_.now.dumps++;
    if (k >= SESSION_L1) {
        t = board_now();
        obs_dump(&x_.rx, k, &r, NULL);
        timed(&x_.now.rules, t);
        return;
    }
    t = board_now();
    nav_dump(&x_.nav[k], n, prompt, &step);
    timed(&x_.now.decode, t);
    if (step.has_block) {
        s->block = step;    /* for the log and the store, with the next set */
        s->has_block = true;
    }
    t = board_now();
    obs_dump(&x_.rx, k, &r, &step);
    timed(&x_.now.rules, t);
}

/* The set is obsx_work's when a strobe has come and every slot waits. */
static void hand_over(void)
{
    for (int k = 0; k < SESSION_SLOTS; k++) {
        if (!waits(k)) {
            return;
        }
    }
    x_.strobed = 0;
    x_.owed = 1;
}

int obsx_setup(int slots)
{
    memset(&x_, 0, sizeof x_);
    return slots < SESSION_SLOTS ? OBSX_SLOTS : start();
}

void obsx_dump(int slot, uint32_t lost)
{
    if (slot >= SESSION_SLOTS) {
        return;
    }
    x_.slot[slot].lost += lost;
    if (waits(slot)) {
        return;
    }
    give(slot);
    if (x_.strobed) {
        hand_over();
    }
}

void obsx_late(int slot)
{
    if (slot < SESSION_SLOTS) {
        x_.slot[slot].late = true;
    }
}

void obsx_strobe(void)
{
    if (!x_.owed && !x_.refused) {
        x_.strobed = 1;
        hand_over();
    }
}

int obsx_waiting(void)
{
    return x_.owed;
}

int obsx_refused(void)
{
    return x_.refused;
}

int obsx_work(void)
{
    const struct session_set *set = &session_sets[x_.set];
    link_ticks t;

    if (!x_.owed) {
        return 0;
    }
    /* the blocks decoded since the set before, in the slots' order: into the log, and
       into the store before the epoch asks it for the week */
    for (int k = 0; k < SESSION_L1; k++) {
        struct slot *s = &x_.slot[k];
        int event;

        if (!s->has_block) {
            continue;
        }
        s->has_block = false;
        record(olog_block(x_.frame, sizeof x_.frame, (unsigned)k, &s->block.block));
        event = eph_block(&x_.store, &s->block);
        if (event != 0) {
            record(olog_event(x_.frame, sizeof x_.frame, (unsigned)event, (unsigned)k));
        }
    }
    x_.latched.seq_raw = set->seq;
    x_.latched.sample_raw = set->sample;
    x_.latched.mask = set->mask;
    for (int k = 0; k < SESSION_SLOTS; k++) {
        x_.latched.slot[k].code_frac = set->cell[k].code_frac;
        x_.latched.slot[k].code_chip = set->cell[k].code_chip;
        x_.latched.slot[k].carr_phase = set->cell[k].carr_phase;
        x_.latched.slot[k].dump_cnt = set->cell[k].dump_cnt;
    }
    t = board_now();
    x_.now.sets++;
    if (obs_set(&x_.rx, &x_.latched) != 0) {
        /* A code phase past the slot's code: the excerpt is not one the core can run.
           The set stays the next one, so every slot goes on waiting for it. */
        x_.refused = 1 + (int)x_.set;
        x_.owed = 0;
        return 1;
    }
    for (;;) {
        struct fix f;
        uint32_t event;
        const int kind = obs_epoch_ready(&x_.rx, &x_.epoch, &event);

        if (kind == OBS_NONE) {
            break;
        }
        if (kind == OBS_EVENT) {
            record(olog_event(x_.frame, sizeof x_.frame, OBS_EVENT_CODE(event), OBS_EVENT_SLOT(event)));
            continue;
        }
        timed(&x_.now.epoch, t);
        x_.now.epochs++;
        record(olog_epoch(x_.frame, sizeof x_.frame, &x_.epoch));
        t = board_now();
        fix_solve(&x_.fix, &x_.epoch, &x_.store, &f);
        timed(&x_.now.fix, t);
        x_.now.fixes += f.status == FIX_OK;
        record(olog_fix(x_.frame, sizeof x_.frame, &f));
        t = board_now();
    }
    if (++x_.set == SESSION_SETS) {
        x_.now.restarts++;
        (void)start();      /* as at the setup, which it passed */
    }
    x_.owed = 0;
    return 1;
}

void obsx_second(struct obsx_report *r)
{
    *r = x_.now;
}
