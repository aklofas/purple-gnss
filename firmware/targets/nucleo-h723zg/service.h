/*
 * The service program's parts that are the same on every board and under every shell: the
 * slots it programs, what it does with a dump, the traffic it sends beside the dumps and
 * the lines it prints each second. A shell owns the loop around service_pass
 * (service_bare.c polls; service_rtos.c's link task waits for the dump line).
 */
#ifndef SERVICE_H
#define SERVICE_H

#include <stdint.h>
#include "fpga_service.h"

#define SERVICE_PROGRAM "nucleo-evn-service"

/* The step pair after a slot's dump `count`, around the slot's own carrier step and the
   low word of its code step: a function of the slot and the count alone, the same integers
   as tools/schedule.py, so that a run can be replayed through the model. */
static inline uint32_t service_mix(uint32_t slot, uint32_t count)
{
    uint32_t h = (slot * 0x9E3779B1u) ^ (count * 0x85EBCA6Bu);

    h ^= h >> 15;
    h *= 0x2C1B3C6Du;
    return h ^ (h >> 12);
}

static inline void service_step_pair(uint32_t slot, uint32_t count, uint32_t carr0, uint32_t code0,
                                     uint32_t *carr, uint32_t *code)
{
    const uint32_t h = service_mix(slot, count);

    *carr = carr0 + (((h & 0xFFFu) - 0x800u) << 6);
    *code = code0 + (((h >> 12) & 0xFFu) - 0x80u) * (code0 >> 24);
}

/* Check that the image has room for the program's slots, print the SERVICE line and set
   the pass up for the session; the slots are then programmed one after the other as
   requests, each served from its first dump while the next is written. irq_level and
   irq_capture are the dump line's, as link_service_cfg takes them, or NULL. 0, or -1 after
   a REFUSED line. One that names a word of the image (N_CHANNELS, N_SUMS, N_INPUTS,
   CODE_LEN_MAX) says that word is too small, and nothing was written. REFUSED WRITE has
   the status of one of the setup's three level writes (the input format, the enable, the
   event input) or of the format's read back, and REFUSED INPUT_FMT the format the core
   holds in place of the one written: some of the three may have landed then. In a
   program with the observation chain, REFUSED OBS_SLOTS has the program's count of slots
   when the chain's excerpt has more, REFUSED OBS_INIT says the chain's core refused the
   excerpt's rate or interval, and REFUSED OBS_SLOT names the slot whose start it refused:
   nothing was written and no record queued.

   ticks_per_edge is the period of the edges on the FPGA's event input, in the transport's
   ticks: the program measures the two clocks' ratio before it programs a slot, from two
   measurements that agree, which are three stamps of different edges, and again every
   second of the run. Without them within twenty edges the run ends with a RATIO_FAILED
   line, which names the event read last in this run (0: none). 0 where the shell gives
   the ratio. */
int service_setup(const struct link_session *s, int (*irq_level)(void), int (*irq_capture)(link_ticks *t),
                  uint32_t ticks_per_edge);

/* Timer ticks per sample with 32 fraction bits, from a shell that knows it: after
   service_setup. */
void service_ratio(uint64_t ticks_per_sample_q32);

/* link_service_pass, with its time taken. */
int service_pass(void);

/* 1 when the last pass took no dump and sent no frame of a request: a shell whose dump
   line reads high all the same has nothing to serve on it. */
int service_idle(void);

/* 1 when traffic is waiting for a pass: a shell that sleeps on the dump line does not. */
int service_traffic_waiting(void);

/* The traffic beside the dumps, a measurement set at each strobe and the blocks of a
   playback memory, comes one request at a time: the next when one is due and the one
   before is done, else NULL. Without a source the pass asks for it itself. A shell with
   tasks sets a source, asks here from a task of its own and hands the request to the
   link's owner, whose pass takes it through `take` (the next one handed over, or NULL)
   and calls `done` when it is finished. A request handed over when a run ends is sent in
   the next; one the pass holds then is finished by the shell's link_service_stop. */
struct link_request *service_traffic_next(void);
/* For the task that asks: the milliseconds it may sleep before it asks again after a
   NULL, which are those to the next set's due time, rounded up, and `most` at most; 0
   when a set is due. `most` when the program reads no set or no run is on. */
uint32_t service_traffic_wait_ms(uint32_t most);
void service_traffic_from(struct link_request *(*take)(void), void (*done)(void));

/* Between two passes, by the link's owner: 1 when a second of the run has ended; its
   figures are set aside for service_print. A slot whose programming failed, a ratio
   that could not be measured, or a setup that has not started the last slot five seconds
   after the SERVICE line ends the run here, with a SLOT_FAILED, RATIO_FAILED or
   SETUP_FAILED line and no END. So does, in a program with the observation chain, a set
   of the chain's excerpt that its core refuses, with a SET_FAILED line. */
int service_second(void);

/* 1 from where the run's seconds are counted: the last slot is programmed. A shell that
   measures the shares begins them there. */
int service_running(void);

/* After a service_second that returned 1, from a shell that measures them: the ticks of
   that second the link's owner ran, and the ticks the processor did not idle (every task
   of the program: the link's, the traffic's, the chain's, the report's). Without the
   call both are the time of the passes that had work. */
void service_shares(link_ticks link, link_ticks busy);

/* From a shell whose contexts have stacks of their own, before a service_print: the
   least each stack has had free since the program began, in words, 0 for a context the
   build does not have. The run's last second prints them in an H line before END. */
#define SERVICE_STACKS 4
void service_stacks(const uint32_t free_words[SERVICE_STACKS]);

/* Print the lines of the second set aside, and END after the run's last. */
void service_print(void);

/* 1 from a service_second that returned 1 until service_print has printed that second.
   The text's turn: a shell that prints the seconds in another context than the link's
   owner starts no run and lets the owner print nothing while this is 1, and the program
   prints for the owner (the lines of a setup and of its failure) only while it is 0. */
int service_reporting(void);

/* 1 once the run's last line is out or queued: END after the last second, or the line of
   a halt (SLOT_FAILED, RATIO_FAILED, SETUP_FAILED, SET_FAILED), which has no END. A shell stops its
   passes then. It stays 0 over a run that the session's end cut: that end is the shell's
   to see, in the status of a pass. */
int service_done(void);

#endif
