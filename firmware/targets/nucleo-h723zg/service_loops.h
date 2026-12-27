/*
 * The tracking loops in the service program: every slot runs a loop of the core on an
 * excerpt of a recorded track kept in flash (excerpt.h, from tools/gen_excerpt.py), one
 * dump of the excerpt for each dump of the slot, and the loop's step words are compared
 * with the ones the excerpt holds. The words the program commits stay its schedule's: the
 * excerpts' belong to a recording at another sample rate and would set another dump
 * period.
 *
 * At an excerpt's end the slot's loop is set up anew and the excerpt starts over. A lost
 * dump is given to the loop as lost; its words are then no longer the excerpt's, and the
 * slot's comparison rests until the excerpt starts over.
 */
#ifndef SERVICE_LOOPS_H
#define SERVICE_LOOPS_H

#include <stdint.h>
#include "fpga_regs.h"
#include "fpga_service.h"

/* A slot's first update whose words were not the excerpt's. */
struct loops_difference {
    uint32_t count, dump;               /* the slot's dump, and the excerpt's (from 0) */
    uint32_t carr_step, code_step;      /* the loop's words, the code step's low one */
    uint32_t excerpt_carr, excerpt_code;
};

struct loops_report {
    /* since the report before */
    link_ticks ticks, longest;  /* in the loops' updates in all, and in the longest one */
    uint32_t updates;           /* dumps given to the loops */
    uint32_t events;            /* what the loops said they were told: LOOP_EV_GAP, LOOP_EV_LATE */
    uint32_t differing;         /* bit k: slot k's first difference is in first[k] */
    /* since the setup */
    uint32_t checked;           /* updates whose words were compared */
    uint32_t differences;       /* and were not the excerpt's */
    uint32_t restarts;          /* excerpts that ended and started over */
    uint32_t no_power;          /* the largest count of windows without power a loop gave */
    struct loops_difference first[FPGA_N_SLOTS];
};

/* Set every slot's loop up at its excerpt's start: slot k runs excerpt k modulo the number
   of excerpts. */
void loops_setup(void);
/* The dumps of an excerpt: a slot's loop starts over after that many. */
uint32_t loops_excerpt_dumps(void);
/* One dump of the slot, with the dumps lost before it: the slot's loop takes the excerpt's
   next sums. Only the dump's count is read. */
void loops_dump(int slot, const struct link_dump *d, uint32_t lost);
/* The verdict on a commit of the slot: a late one is told to the loop. */
void loops_verdict(int slot, int in_time);
/* Hand over the report and begin the next. */
void loops_second(struct loops_report *r);

#endif
