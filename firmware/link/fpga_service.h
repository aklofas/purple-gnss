/*
 * The dump service: the calls the link's owner makes on one slot at a time while the
 * receiver runs. One owner, as for the register layer; the service's state is its own and
 * is reset for each session.
 */
#ifndef FPGA_SERVICE_H
#define FPGA_SERVICE_H

#include "fpga_link.h"

struct link_dump {
    uint32_t count;     /* DUMP_CNT: 1 for the slot's first dump after a reset */
    int32_t sums[8];    /* IE QE IP QP IL QL, and the data code's IPD QPD (0 from an image
                           with six sums) */
};

/* What a slot's measurement latch held at a strobe. */
struct link_meas {
    uint32_t code_frac, code_chip, carr_phase, dump_cnt;
    uint64_t sample;    /* the sample count at the strobe */
};

/* A set's read under way, a frame at a time. */
struct link_set_job {
    uint32_t mask;
    struct link_meas *out;
    uint32_t seq;       /* with LINK_OK: MEAS_SEQ of the set */
    /* the job's own */
    int state, result;
    uint32_t left, before, rounds;
    struct link_meas staged[FPGA_N_SLOTS];
};

/* Take up a session that link_open began: no slot has a last count. Without this call for
   the session open now, the calls below return LINK_SESSION_OVER and send nothing. */
void link_service_reset(const struct link_session *s);

/* One read of DUMP_PENDING: bit k set while slot k holds a dump not yet acknowledged.
   `mask` is set only with LINK_OK. */
int link_pending(uint32_t *mask);

/* Read slot k's dump in one burst and acknowledge it by its count. A dump replaces the
   holding registers the moment it lands, its count with them, so the burst ends on a tail
   that names the slot and the count's low half: only a burst whose head and tail agree is
   one dump, and only such a one is acknowledged. The acknowledgment clears the pending bit
   only while that dump is still the one in the registers.
     LINK_OK    a new dump in `d`, the one after the last; `lost` is 0
     LINK_GAP   a new dump in `d`; `lost` dumps between the last and this one were never
                taken (the count's step less one, modulo 2^32)
     LINK_SEEN  the dump taken last came again, its acknowledgment having been lost: it is
                acknowledged again and not handed out
     LINK_TORN  head and tail disagree: nothing is acknowledged; read again
     LINK_BAD_ARG  the image has no slot k
   or the failure of the burst's read or of the acknowledgment's write. `d` and `lost` are
   set only with LINK_OK and LINK_GAP. */
int link_take_dump(int k, struct link_dump *d, uint32_t *lost);

/* Write slot k's carrier step and code step as one frame of two words: the write of the
   code step, the frame's last, puts both to use together. A slot that has sent
   uncovered_max pairs since the last check of the link counters gets that check first
   (what it repeats is reported by the next link_check_writes); the pair goes out whatever
   the check finds. */
int link_commit(int k, uint32_t carr_step, uint32_t code_step);

/* A write frame has no answer: whether one was lost shows only in the slave's counters of
   rejected frames, overruns and write frames whose last word did not land. This call reads
   them and compares them with the reading of the last check.
     LINK_OK     nothing moved: every acknowledgment and step pair sent before this call
                 landed
     LINK_MOVED  a frame was lost since the last check, and which one is not known. Every
                 slot that sent a step pair since then has had its newest pair sent again,
                 as the same frame, and every slot that acknowledged a dump its last
                 acknowledgment: both can be repeated without harm, the one by its count,
                 the other as a whole frame. `repeated`: the slots whose newest pair went
                 out again; link_commit_time is then the repeat's. `unknown`: the slots
                 that had sent more than one pair since the last check, or whose repeat did
                 not go out: when their steps took effect cannot be told. Nothing else is
                 sent again: what other frames wrote since the last check is for their
                 writer to make good, by the rule of the register written.
   or the failure of the counters' read: nothing was sent, call again. `repeated` and
   `unknown` are set only with LINK_OK and LINK_MOVED. The repeats are themselves covered
   by the next check. */
int link_check_writes(uint32_t *repeated, uint32_t *unknown);

/* When the frame of slot k's newest step pair finished, a repeat included, by the
   transport's clock. */
link_ticks link_commit_time(int k);

/* Read the measurement latch of every slot named in `mask`, all of one strobe. A strobe
   replaces every slot's latch at once and counts in MEAS_SEQ, so the bursts are read
   between two reads of MEAS_SEQ and hold one strobe's set only when the two are equal.
     LINK_OK     out[k] is filled for each slot k named (`out` is indexed by the slot's
                 number) and `seq` is the strobe's count
     LINK_MOVED  a strobe landed among the bursts on the first reading and on each of
                 set_tries further ones
     LINK_BAD_ARG  no slot is named, or one the image does not have
   or the failure of a read. With anything but LINK_OK, `out` and `seq` are as they were:
   a set is handed out whole or not at all. The strobe is the periodic one, set by
   MEAS_PERIOD; nothing here writes MEAS_TRIG. */
int link_read_set(uint32_t mask, struct link_meas *out, uint32_t *seq);
/* The same a read at a time, for a caller that has other work between frames:
   link_set_step sends the job's next read and returns LINK_BUSY until the job's result is
   in, then the result; the sequence is then in the job. `out` is written by the step that
   returns LINK_OK and by no other. */
void link_set_begin(struct link_set_job *j, uint32_t mask, struct link_meas *out);
int link_set_step(struct link_set_job *j);

#endif
