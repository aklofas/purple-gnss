/* A session on the host: every track's dumps through its loop, the decode, the store and
   the observations, the latch sets through the receiver, each epoch through the fix, and
   every record through the log into one buffer.

   The order is the one the model goes through a session in: before each latch set every
   slot the set holds, slots ascending, is given its dumps up to the one under way at the
   strobe, and where that one was lost, the next. */
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#include "eph.h"
#include "fix.h"
#include "loop.h"
#include "nav.h"
#include "obs.h"
#include "obs_consts.h"
#include "olog.h"

/* A track: its loop's start, its slot's, and what its loop is told with each of n dumps
   (sums holds eight a dump; a late flag is told before its dump's update). */
struct session_track {
    struct loop_config loop;
    struct obs_slot_config slot;
    const int32_t *sums;
    const uint32_t *lost;
    const uint8_t *late;
    size_t n;
};

struct track {
    struct loop loop;
    struct nav nav;
    struct obs_counter count; /* the channel's count of dumps, as the latch sets give it */
    struct loop_result next;  /* the result after those given, when has_next */
    int64_t last;             /* the dump of the last result given, -1 before the first */
    size_t at;
    bool has_next;
};

struct session {
    struct obs_rx rx;
    struct eph_store store;
    struct fix_state fix;
    struct obs_epoch epoch;
    struct track track[OBS_SLOTS];
    uint8_t *out;
    size_t room, used;
    bool full;
};

const uint32_t obs_host_sizeof_session_track = sizeof(struct session_track);
const uint32_t obs_host_sizeof_olog_header = sizeof(struct olog_header);
const uint32_t obs_host_log_max = OLOG_MAX;

/* Count a frame that was written; one that did not fit ends the log. */
static void wrote(struct session *s, size_t n)
{
    if (n == 0)
        s->full = true;
    s->used += n;
}

#define LOG(s, function, ...) \
    wrote(s, (s)->full ? 0 : function((s)->out + (s)->used, (s)->room - (s)->used, __VA_ARGS__))

/* Give a slot its dumps up to the result of the dump `through`, or, where that dump was
   lost, up to the next result, which serves it. */
static void feed(struct session *s, const struct session_track *in, unsigned slot, int64_t through)
{
    struct track *t = &s->track[slot];

    for (;;) {
        struct nav_step step;
        int64_t n;

        if (!t->has_next) {
            if (t->at == in->n)
                return;
            if (in->late[t->at])
                loop_late_commit(&t->loop);
            loop_update(&t->loop, in->sums + 8 * t->at, in->lost[t->at], &t->next);
            t->at++;
            t->has_next = true;
        }
        n = (int64_t)t->next.epoch - 1;
        if (n > through && t->last >= through)
            return;
        t->has_next = false;
        if (n >= 0)
            t->last = n;
        if (n < 0 || in->slot.signal != LOOP_L1CA) {
            /* nothing to decode: a pilot's, or a first dump that is no whole one, of
               which the rules take only the end of a loop that ended on it */
            obs_dump(&s->rx, (int)slot, &t->next, NULL);
            continue;
        }
        nav_dump(&t->nav, (uint64_t)n, in->sums[8 * (t->at - 1) + 2], &step);
        if (step.has_block) {
            int event;

            LOG(s, olog_block, slot, &step.block);
            event = eph_block(&s->store, &step);
            if (event != 0)
                LOG(s, olog_event, (unsigned)event, slot);
        }
        obs_dump(&s->rx, (int)slot, &t->next, &step);
    }
}

static int start(struct session *s, const struct olog_header *head,
                 const struct session_track *tracks, const struct eph_set *warm, size_t n_warm)
{
    const struct obs_config config = {head->fs_num, head->fs_den, head->interval_ms, &s->store};

    eph_init(&s->store);
    for (size_t i = 0; i < n_warm; i++)
        (void)eph_load(&s->store, &warm[i]);
    fix_init(&s->fix);
    if (head->slots > OBS_SLOTS || obs_init(&s->rx, &config) != 0)
        return -1;
    /* the L1 slots first: an L5 slot names its partner */
    for (int pilots = 0; pilots < 2; pilots++) {
        for (unsigned slot = 0; slot < head->slots; slot++) {
            const struct session_track *in = &tracks[slot];

            if ((in->slot.signal != LOOP_L1CA) != pilots)
                continue;
            if (loop_init(&s->track[slot].loop, &in->loop) != 0
                || obs_slot(&s->rx, (int)slot, &in->slot) != 0)
                return -1;
            nav_init(&s->track[slot].nav, in->slot.prn);
            s->track[slot].last = -1;
        }
    }
    return 0;
}

/* The log of a session, written to `out`: its length; -1 for a start the core refuses,
   -2 for a log longer than `room`, -3 for a latch set the receiver does not take. `head`
   is the log's header, whose count of slots is the count of `tracks`. */
int64_t session_host_run(const struct olog_header *head, const struct session_track *tracks,
                         const struct obs_latch_set *sets, size_t n_sets,
                         const struct eph_set *warm, size_t n_warm, uint8_t *out, size_t room)
{
    struct session *s = calloc(1, sizeof *s);
    int64_t status = -1;

    if (s == NULL)
        return -1;
    s->out = out;
    s->room = room;
    if (start(s, head, tracks, warm, n_warm) != 0)
        goto done;
    LOG(s, olog_header, head);
    for (size_t k = 0; k < n_sets; k++) {
        const struct obs_latch_set *set = &sets[k];
        uint32_t event;
        int kind;

        for (unsigned slot = 0; slot < head->slots; slot++) {
            int64_t n;

            if (!(set->mask >> slot & 1u))
                continue;
            n = obs_extend(&s->track[slot].count, 32, set->slot[slot].dump_cnt)
                - (tracks[slot].slot.skip_first ? 1 : 0);
            if (n >= 0)
                feed(s, &tracks[slot], slot, n);
        }
        if (obs_set(&s->rx, set) != 0) {
            status = -3;
            goto done;
        }
        while ((kind = obs_epoch_ready(&s->rx, &s->epoch, &event)) != OBS_NONE) {
            struct fix f;

            if (kind == OBS_EVENT) {
                LOG(s, olog_event, OBS_EVENT_CODE(event), OBS_EVENT_SLOT(event));
                continue;
            }
            LOG(s, olog_epoch, &s->epoch);
            fix_solve(&s->fix, &s->epoch, &s->store, &f);
            LOG(s, olog_fix, &f);
        }
    }
    status = s->full ? -2 : (int64_t)s->used;
done:
    free(s);
    return status;
}
