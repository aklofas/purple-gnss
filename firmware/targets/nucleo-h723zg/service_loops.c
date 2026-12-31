#include "service_loops.h"

#include <string.h>
#include "board.h"
#include "loop.h"
#include "excerpt.h"

struct slot {
    struct loop loop;
    uint32_t at;        /* the excerpt's next dump */
    int started;        /* the loop took the excerpt's start */
    int checking;       /* no dump was lost since the excerpt's start */
    int differed;       /* the slot's first difference has been kept */
};

static struct slot slot_[FPGA_N_SLOTS];
static struct loops_report now_;

static void start(struct slot *s, const struct excerpt *e)
{
    s->at = 0;
    s->checking = 1;
    s->started = loop_init(&s->loop, &e->start) == 0;
}

void loops_setup(void)
{
    memset(&now_, 0, sizeof now_);
    for (uint32_t k = 0; k < FPGA_N_SLOTS; k++) {
        slot_[k].differed = 0;
        start(&slot_[k], &excerpts[k % EXCERPTS]);
    }
}

void loops_dump(int slot, const struct link_dump *d, uint32_t lost)
{
    struct slot *s = &slot_[slot];
    const struct excerpt *e = &excerpts[(uint32_t)slot % EXCERPTS];
    const struct excerpt_dump *x = &e->dumps[s->at];
    uint32_t carr_step = 0, code_step = 0;
    int same = 0;

    now_.updates++;
    /* a loop whose start was refused gives no words: every dump differs */
    if (s->started) {
        struct loop_result r;
        int32_t sums[8];
        link_ticks t;

        for (int i = 0; i < 8; i++) {
            sums[i] = x->sums[i];
        }
        t = board_now();
        loop_update(&s->loop, sums, lost, &r);
        t = board_now() - t;
        now_.ticks += t;
        if (t > now_.longest) {
            now_.longest = t;
        }
        now_.events |= r.events & (uint32_t)(LOOP_EV_GAP | LOOP_EV_LATE);
        if (r.no_power > now_.no_power) {
            now_.no_power = r.no_power;
        }
        carr_step = r.carr_step;
        code_step = (uint32_t)r.code_step;
        same = carr_step == x->carr_step
               && r.code_step == (((uint64_t)e->code_step_hi << 32) | x->code_step);
    }
    if (lost && s->started) {
        s->checking = 0;    /* a loop that runs: its words are no longer the excerpt's */
    }
    if (s->checking) {
        now_.checked++;
        if (!same) {
            now_.differences++;
            if (!s->differed) {
                s->differed = 1;
                now_.differing |= 1u << slot;
                now_.first[slot] = (struct loops_difference){
                    .count = d->count, .dump = s->at, .carr_step = carr_step, .code_step = code_step,
                    .excerpt_carr = x->carr_step, .excerpt_code = x->code_step,
                };
            }
        }
    }
    if (++s->at == EXCERPT_DUMPS) {
        now_.restarts++;
        start(s, e);
    }
}

uint32_t loops_excerpt_dumps(void)
{
    return EXCERPT_DUMPS;
}

void loops_verdict(int slot, int in_time)
{
    if (!in_time && slot_[slot].started) {
        loop_late_commit(&slot_[slot].loop);
    }
}

void loops_second(struct loops_report *r)
{
    *r = now_;
    now_.ticks = now_.longest = 0;
    now_.updates = now_.events = now_.differing = 0;
}
