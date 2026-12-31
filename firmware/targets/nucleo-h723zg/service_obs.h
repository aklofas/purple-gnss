/*
 * The observation chain in the service program: the core's decode, slot rules, epochs, fix
 * and log on an excerpt of a recorded session kept in flash (session.h, from
 * tools/gen_session.py). The excerpt's slots are the program's first ones. Each dump of a
 * slot takes the next dump of the slot's part of the excerpt, which stands in for a loop's
 * result, and a strobe takes the excerpt's next latch set, which stands in for the set read
 * from the core. The records go to the console as frames, between the program's lines.
 *
 * A slot that has had its dump under way at the excerpt's next set waits: its dumps take
 * nothing more until that set has gone into the core. The set goes in at a strobe that
 * finds every slot waiting, and after a strobe that found one that was not, as soon as the
 * last one waits. The dumps and the strobe are the link owner's, and its part is the
 * decode's step and the slot's rules. Everything from the set on, the blocks decoded since
 * the set before, the epoch, its fix and the records, is obsx_work's, which a shell calls
 * from below the link's owner; no slot takes a dump while it is owed.
 *
 * After the excerpt's last set the core is set up anew and the excerpt starts over, with
 * a header record. A dump lost before a slot's dump passes over as many dumps of the
 * excerpt, and the next one is told of the gap; a late commit is told with the slot's next
 * dump.
 *
 * The excerpt holds a Doppler and a C/N0 for each set and slot: those of the result of the
 * dump under way. When that dump is lost the set's observation is formed from the next
 * result, as a receiver forms it, but the excerpt has not that result's two values and the
 * cell carries zero for both. A run with lost dumps is not held to a receiver's log.
 */
#ifndef SERVICE_OBS_H
#define SERVICE_OBS_H

#include <stdint.h>
#include "fpga_service.h"

/* The time in a kind of step, its count and the longest one, in the transport's ticks. */
struct obsx_times {
    link_ticks ticks, longest;
    uint32_t n;
};

/* Everything since the setup. */
struct obsx_report {
    uint32_t dumps;         /* dumps of the excerpt given to the core */
    uint32_t sets;          /* latch sets given to it */
    uint32_t epochs, fixes; /* epochs formed, and those of them with a fix */
    uint32_t records;       /* records queued for the console */
    uint32_t dropped;       /* records the console had no room for */
    uint32_t restarts;      /* excerpts that ended and started over */
    uint32_t lost;          /* lost dumps told to the core */
    uint32_t late;          /* results given to it with a late commit's flag: two commits
                               of a slot that are late before one of its dumps count once */
    /* a dump's decode and its slot rules, by the link's owner; by obsx_work a set through
       its epoch, with the event records queued before it and without the epoch's own,
       timed only for a set that gives an epoch, and a fix; each with whatever
       interrupted it */
    struct obsx_times decode, rules, epoch, fix;
};

/* Set the chain up at the excerpt's start, for a program that serves `slots` slots, and
   queue the log's header record. 0; or, with nothing queued, OBSX_SLOTS when the program
   serves fewer slots than the excerpt has (a slot without dumps would keep every set
   waiting), OBSX_INIT when the core refuses the excerpt's sample rate or interval, and
   OBSX_SLOT + k when it refuses the start of slot k. */
enum { OBSX_SLOTS = 1, OBSX_INIT, OBSX_SLOT };
int obsx_setup(int slots);
/* One dump of the slot, with the dumps lost before it. */
void obsx_dump(int slot, uint32_t lost);
/* A commit of the slot was not shown in time. */
void obsx_late(int slot);
/* A latch set was read. */
void obsx_strobe(void);
/* 1 while a set is owed to obsx_work. */
int obsx_waiting(void);
/* 0, or 1 and the number of the excerpt's set that the core refused: the chain takes
   nothing more, and the run is the program's to end. */
int obsx_refused(void);
/* Do what is owed: 1 when there was something. Between two passes, or from a task below
   the link's owner; not before obsx_setup. */
int obsx_work(void);
/* The report as it stands. */
void obsx_second(struct obsx_report *r);

#endif
