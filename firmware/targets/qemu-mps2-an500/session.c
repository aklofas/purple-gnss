/* Replays a session through the core on a Cortex-M7 and writes the receiver's log, for
   the comparison with the model's.

   The input, `session.in`: a `struct start`; a `struct track` a slot; the data sets the
   store starts with, each a `struct eph_set`; then the steps in the order the model's
   session takes them (before each latch set the results of every slot it holds, through
   the dump under way), each a `struct step`: a dump of a slot with what its loop is
   told, or a latch set, whose `struct obs_latch_set` follows. The output, `session.out`:
   the log. `session.counts`: for the decode of a dump, the observations' part of a dump,
   a latch set (its queueing and what the receiver then gives), a fix, nothing at all and
   a record of the log (its bytes made, not their way out), the timer's counts spent and
   how many times, as 64-bit words; the store's part of a block is in none of them. Everything is little endian, as the processor has
   it. */
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "eph.h"
#include "fix.h"
#include "host.h"
#include "loop.h"
#include "nav.h"
#include "obs.h"
#include "obs_consts.h"
#include "olog.h"

struct start {
    uint32_t identity, fs_num, fs_den, interval_ms, slots, n_warm;
};

struct track {
    uint32_t signal, prn, skip_first;
    int32_t partner;
    uint32_t carr_step0, if_num, if_den, pad;
    double fs, f_if, doppler, cn0;
};

enum { STEP_END, STEP_DUMP, STEP_SET };

struct step {
    uint8_t kind, slot, late, pad; /* late: a late commit is told before this dump's update */
    uint32_t lost;
    int32_t sums[8];
};

_Static_assert(sizeof(struct start) == 24 && sizeof(struct track) == 64
               && sizeof(struct step) == 40 && sizeof(struct eph_set) == 232
               && sizeof(struct obs_latch_set) == 24 + 16 * OBS_SLOTS,
               "the layouts the comparison writes");

enum { DECODE, DUMP, SET, FIX, NOTHING, LOG, COUNTED };

#define BUFFER 16384u

static struct obs_rx rx_;
static struct eph_store store_;
static struct fix_state fix_;
static struct obs_epoch epoch_;
static struct loop loop_[OBS_SLOTS];
static struct nav nav_[OBS_SLOTS];
static bool decodes_[OBS_SLOTS];
static uint32_t slots_; /* the session's count: a dump names one of them */
static uint8_t buffer_[BUFFER];
static uint32_t held_, at_;
static uint8_t frame_[OLOG_MAX];
static uint64_t counts_[2 * COUNTED];
static int in_, out_;

/* The next n bytes of the input; the run ends with an error where they are not there. */
static void take(void *to, uint32_t n)
{
    uint8_t *p = to;

    while (n) {
        uint32_t m;

        if (at_ == held_) {
            held_ = host_read(in_, buffer_, BUFFER);
            at_ = 0;
            if (held_ == 0)
                host_exit(1);
        }
        m = held_ - at_ < n ? held_ - at_ : n;
        memcpy(p, buffer_ + at_, m);
        at_ += m;
        p += m;
        n -= m;
    }
}

/* The timer's counts since t0 to `what`, n times more of it done. */
static void count(int what, uint32_t t0, uint32_t n)
{
    counts_[2 * what] += (t0 - timer_now()) & TIMER_MASK;
    counts_[2 * what + 1] += n;
}

/* A record of n bytes, begun at t0, goes out. */
static void wrote(uint32_t t0, size_t n)
{
    count(LOG, t0, 1);
    if (n == 0)
        host_exit(1);
    host_write(out_, frame_, (uint32_t)n);
}

static void dump(const struct step *s)
{
    struct loop_result r;
    struct nav_step nav;
    uint32_t t0;
    int64_t n;

    if (s->late)
        loop_late_commit(&loop_[s->slot]);
    loop_update(&loop_[s->slot], s->sums, s->lost, &r);
    n = (int64_t)r.epoch - 1;
    if (n < 0 && !r.ended)
        return; /* a first dump that is no whole one */
    t0 = timer_now();
    count(NOTHING, t0, 1);
    if (n < 0 || !decodes_[s->slot]) { /* of a loop that ended on its first dump, the end */
        t0 = timer_now();
        obs_dump(&rx_, s->slot, &r, NULL);
        count(DUMP, t0, 1);
        return;
    }
    t0 = timer_now();
    nav_dump(&nav_[s->slot], (uint64_t)n, s->sums[2], &nav);
    count(DECODE, t0, 1);
    if (nav.has_block) {
        int event;

        t0 = timer_now();
        wrote(t0, olog_block(frame_, sizeof frame_, s->slot, &nav.block));
        event = eph_block(&store_, &nav);
        t0 = timer_now();
        if (event != 0)
            wrote(t0, olog_event(frame_, sizeof frame_, (unsigned)event, s->slot));
    }
    t0 = timer_now();
    obs_dump(&rx_, s->slot, &r, &nav);
    count(DUMP, t0, 1);
}

static void set(void)
{
    static struct obs_latch_set latched;
    uint32_t event, t0;
    int kind;

    take(&latched, sizeof latched);
    t0 = timer_now();
    if (obs_set(&rx_, &latched) != 0)
        host_exit(1);
    for (;;) {
        struct fix f;

        kind = obs_epoch_ready(&rx_, &epoch_, &event);
        count(SET, t0, kind == OBS_NONE);
        if (kind == OBS_NONE)
            return;
        t0 = timer_now();
        if (kind == OBS_EVENT) {
            wrote(t0, olog_event(frame_, sizeof frame_, OBS_EVENT_CODE(event),
                                 OBS_EVENT_SLOT(event)));
        } else {
            wrote(t0, olog_epoch(frame_, sizeof frame_, &epoch_));
            t0 = timer_now();
            fix_solve(&fix_, &epoch_, &store_, &f);
            count(FIX, t0, 1);
            t0 = timer_now();
            wrote(t0, olog_fix(frame_, sizeof frame_, &f));
        }
        t0 = timer_now();
    }
}

static void start(void)
{
    static struct track tracks[OBS_SLOTS];
    struct start s;
    struct olog_header head;
    struct obs_config config;
    uint32_t t0;

    take(&s, sizeof s);
    if (s.slots > OBS_SLOTS || s.interval_ms > 0xFFFFu) /* the header's interval is 16 bits */
        host_exit(1);
    slots_ = s.slots;
    take(tracks, s.slots * sizeof tracks[0]);
    for (uint32_t slot = 0; slot < s.slots; slot++) {
        /* as it was read: the enumeration is a byte here, in which 256 would be L1 C/A */
        if (tracks[slot].signal > (uint32_t)LOOP_E5A)
            host_exit(1);
    }
    eph_init(&store_);
    for (uint32_t i = 0; i < s.n_warm; i++) {
        struct eph_set loaded;

        take(&loaded, sizeof loaded);
        (void)eph_load(&store_, &loaded);
    }
    fix_init(&fix_);
    config.fs_num = s.fs_num;
    config.fs_den = s.fs_den;
    config.interval_ms = s.interval_ms;
    config.store = &store_;
    if (obs_init(&rx_, &config) != 0)
        host_exit(1);
    /* the L1 slots first: an L5 slot names its partner */
    for (int pilots = 0; pilots < 2; pilots++) {
        for (uint32_t slot = 0; slot < s.slots; slot++) {
            const struct track *t = &tracks[slot];
            struct loop_config l;
            struct obs_slot_config o;

            if ((t->signal != LOOP_L1CA) != pilots)
                continue;
            l.signal = o.signal = (enum loop_signal)t->signal;
            l.prn = o.prn = t->prn;
            l.fs = t->fs;
            l.f_if = t->f_if;
            l.doppler = t->doppler;
            l.cn0 = t->cn0;
            l.skip_first = o.skip_first = t->skip_first != 0;
            o.partner = t->partner;
            o.carr_step0 = t->carr_step0;
            o.if_num = t->if_num;
            o.if_den = t->if_den;
            if (loop_init(&loop_[slot], &l) != 0 || obs_slot(&rx_, (int)slot, &o) != 0)
                host_exit(1);
            nav_init(&nav_[slot], t->prn);
            decodes_[slot] = t->signal == LOOP_L1CA;
        }
    }
    head.identity = s.identity;
    head.fs_num = s.fs_num;
    head.fs_den = s.fs_den;
    head.interval_ms = (uint16_t)s.interval_ms;
    head.slots = (uint8_t)s.slots;
    t0 = timer_now();
    wrote(t0, olog_header(frame_, sizeof frame_, &head));
}

int main(void)
{
    struct step s;
    int counts;

    in_ = host_open("session.in", 0);
    out_ = host_open("session.out", 1);
    timer_start();
    start();
    for (;;) {
        take(&s, sizeof s);
        if (s.kind == STEP_DUMP && s.slot >= slots_)
            host_exit(1); /* a slot the start did not name has no loop */
        if (s.kind == STEP_DUMP)
            dump(&s);
        else if (s.kind == STEP_SET)
            set();
        else
            break;
    }
    host_close(out_);
    counts = host_open("session.counts", 1);
    host_write(counts, counts_, sizeof counts_);
    host_close(counts);
    return s.kind == STEP_END ? 0 : 1;
}
