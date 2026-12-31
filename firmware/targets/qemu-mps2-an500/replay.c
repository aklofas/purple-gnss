/* Replays a dump stream through the tracking loops' core on a Cortex-M7 and writes the
   words and decisions of every result, for the comparison with the model's.

   The input, `replay.in`: a `struct start`, then n times a `struct told`. The output,
   `replay.out`: two 32-bit words, the first loop_init's status; for a start the loop
   takes, a `struct given` of the start's result, one of each update's, and two 64-bit
   counts: the timer's counts spent in the updates, and the updates. Everything is little
   endian, as the processor has it. The doubles of a result are not written: they are not
   held to another C library's.

   With `empty` set no update is called and each update's result is zero (the start's is
   written as it is): the counts are then the timer's own cost. */
#include <stdint.h>
#include <string.h>

#include "host.h"
#include "loop.h"

struct start {
    uint32_t signal, prn, skip_first, empty, n, pad;
    double fs, f_if, doppler, cn0;
};

struct told {
    int32_t sums[8];
    uint32_t lost, late; /* late: a late commit is told before this dump's update */
};

struct given {
    uint64_t epoch, code_step, sync_origin;
    uint32_t carr_step, gap, no_power;
    uint16_t events;
    uint8_t ended;
    int8_t sync_polarity;
    uint8_t flags; /* bit 0 phase_valid, 1 fading, 2 coasting, 3 lock_valid */
    uint8_t pad[7];
};

_Static_assert(sizeof(struct start) == 56 && sizeof(struct told) == 40
               && sizeof(struct given) == 48, "the layouts the comparison reads and writes");

#define BLOCK 256u

static struct told told_[BLOCK];
static struct given given_[BLOCK];
static struct loop loop_;

static void give(const struct loop_result *r, struct given *g)
{
    memset(g, 0, sizeof *g);
    g->epoch = r->epoch;
    g->code_step = r->code_step;
    g->sync_origin = r->sync_origin;
    g->carr_step = r->carr_step;
    g->gap = r->gap;
    g->no_power = r->no_power;
    g->events = r->events;
    g->ended = r->ended;
    g->sync_polarity = r->sync_polarity;
    g->flags = (uint8_t)((r->phase_valid ? 1u : 0u) | (r->fading ? 2u : 0u)
                         | (r->coasting ? 4u : 0u) | (r->lock_valid ? 8u : 0u));
}

int main(void)
{
    const int in = host_open("replay.in", 0);
    struct start s;
    struct loop_config c;
    int32_t status[2] = {0, 0};
    uint64_t counts[2] = {0, 0};
    int out;

    if (host_read(in, &s, sizeof s) != sizeof s)
        return 1;
    c.signal = (enum loop_signal)s.signal;
    c.prn = s.prn;
    c.fs = s.fs;
    c.f_if = s.f_if;
    c.doppler = s.doppler;
    c.cn0 = s.cn0;
    c.skip_first = s.skip_first != 0;
    /* the signal is held to the three as it was read: the enumeration is a byte here,
       in which 256 would be L1 C/A */
    status[0] = s.signal > (uint32_t)LOOP_E5A ? -1 : loop_init(&loop_, &c);
    out = host_open("replay.out", 1);
    host_write(out, status, sizeof status);
    if (status[0] != 0) {
        host_close(out);
        return 0;
    }
    give(&loop_.result, &given_[0]);
    host_write(out, given_, sizeof given_[0]);
    timer_start();
    for (uint32_t left = s.n; left;) {
        const uint32_t m = left < BLOCK ? left : BLOCK;

        if (host_read(in, told_, m * sizeof told_[0]) != m * sizeof told_[0])
            return 1;
        for (uint32_t i = 0; i < m; i++) {
            struct loop_result r;
            uint32_t t0, t1;

            memset(&r, 0, sizeof r);
            t0 = timer_now();
            if (!s.empty) {
                if (told_[i].late)
                    loop_late_commit(&loop_);
                loop_update(&loop_, told_[i].sums, told_[i].lost, &r);
            }
            t1 = timer_now();
            counts[0] += (t0 - t1) & TIMER_MASK;
            counts[1]++;
            give(&r, &given_[i]);
        }
        host_write(out, given_, m * sizeof given_[0]);
        left -= m;
    }
    host_write(out, counts, sizeof counts);
    host_close(out);
    return 0;
}
