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
    uint32_t session, left, before, rounds;
    struct link_meas staged[FPGA_N_SLOTS];
};

/* Take up a session that link_open began: no slot has a last count, and the pass is not
   set up (link_service_init does both). Without this call for the session open now, the
   calls below return LINK_SESSION_OVER and send nothing.

   link_take_dump, link_commit and link_check_writes are for a program that serves its
   slots itself. From link_service_init to link_service_stop they are the pass's own, and
   a call from outside it returns LINK_BUSY and sends nothing: a dump taken beside the pass
   is never served, and a check beside it takes the findings that the pass's check judges
   the commits by. */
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
   set only with LINK_OK and LINK_GAP. The first dump taken of a slot since
   link_service_reset or since the slot's programming is new whatever its count, with
   `lost` 0: whether that count is the first the slot gives (1 for a slot just programmed)
   is the caller's to check. */
int link_take_dump(int k, struct link_dump *d, uint32_t *lost);

/* Write slot k's carrier step and code step as one frame of two words: the write of the
   code step, the frame's last, puts both to use together. A slot that has sent
   uncovered_max pairs since the last check of the link counters gets that check first
   (what it repeats is reported by the next link_check_writes); the pair goes out whatever
   the check finds. LINK_OK; LINK_BAD_ARG for a slot the image does not have; or the
   write's failure. A frame that timed out may have gone out in part: its pair counts as
   sent, and a check that finds a counter moved sends it again. */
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
   transport's clock. For a slot that has sent no pair in this session it is whatever the
   session before left, or 0. */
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
   returns LINK_OK and by no other. A job belongs to the session it took its first step
   in: stepped under another it ends with LINK_SESSION_OVER and reads nothing. */
void link_set_begin(struct link_set_job *j, uint32_t mask, struct link_meas *out);
int link_set_step(struct link_set_job *j);

/* ---- the service pass ----

   One call serves every dump that is pending, in the order of need, lets other traffic
   through where there is room for it, and says of every commit whether it was shown to be
   in time. The caller is the link's one owner: a loop in a bare program, the link task
   under a kernel. */

/* What the pass asks of the code that owns the slots. `dump` is handed each new dump of a
   slot, with the dumps lost before it, and returns the step pair to commit and the code
   period that the pair gives, in whole samples (rounded down or to the nearest).
   `verdict` is told later, once per commit, whether the commit was shown to be in time,
   and how long after the evidence its frame finished (0 for a commit of a slot without
   evidence). Both are called from inside
   link_service_pass; `verdict` also from link_service_check, and from a slot's
   programming, which tells the slot's commits that still wait for a check, as not shown.
   A commit that still waits for its check when the service ends (link_service_stop, the
   session's end, a new link_service_init) gets no verdict: a program that counts them
   calls link_service_check before it stops. */
struct link_handler {
    void *ctx;
    void (*dump)(void *ctx, int k, const struct link_dump *d, uint32_t lost,
                 uint32_t *carr_step, uint32_t *code_step, uint32_t *period_samples);
    void (*verdict)(void *ctx, int k, uint32_t count, int in_time, link_ticks latency);
};

/* Other traffic: a request is run a frame at a time between dumps. The requester fills
   `kind` and, for a read or a write, the address, the words, their number and whether the
   address counts up; for a set or a slot's programming it begins the job (link_set_begin,
   link_slot_begin) in the request. The request is the service's from next_request until
   request_done. */
enum { LINK_REQ_SET, LINK_REQ_READ, LINK_REQ_WRITE, LINK_REQ_SLOT };
struct link_request {
    int kind;
    uint16_t addr;
    uint32_t *words;
    uint32_t n;
    int incr;
    struct link_set_job set;
    struct link_slot_job slot;
    /* the service's own; `done` counts the words of the frames sent, also of one that
       failed */
    uint32_t done;
    int wrote, status;
};

struct link_service_cfg {
    uint32_t slots;                 /* the slots served, a bit each */
    struct link_handler handler;
    /* The margin of the in-time rule: samples, timer ticks, and parts per million of the
       time allowed (the error of the clock ratio). What the rule says of a commit shown in
       time holds from a floor on: margin_samples of 7, or 8 when the handler rounds the
       period to the nearest (the line rises three fabric clocks after the core has copied
       the steps, a pair loads up to four fabric clocks after its frame's last edge and
       the copy needs one more; the rule takes one sample itself, and a sample is no
       shorter than a fabric clock); margin_ticks of the capture's delay and one step of
       the timer; margin_ppm of how far the ratio in use can be from the clocks' own
       (clock_ratio.h gives its window). A smaller margin is taken as it is. */
    uint32_t margin_samples, margin_ticks, margin_ppm;
    link_ticks check_period;        /* ticks between two checks of the link counters */
    link_ticks pass_max;            /* ticks after which a pass returns with dumps pending; 0: never */
    uint32_t request_words_max;     /* words in one frame of a request, 256 at most */
    /* The DUMP_IRQ line, or both NULL where it is not read. irq_level: 1 while it is
       high. irq_capture: 1 and the instant of its newest rise, by the transport's clock,
       when one was captured since the call before; 0 when none was. A rise is given
       once, as a timer's capture flag gives it. */
    int (*irq_level)(void);
    int (*irq_capture)(link_ticks *t);
    /* next_request: the next request waiting, or NULL; NULL for a program without
       requests. request_done: the request's result. */
    struct link_request *(*next_request)(void *ctx);
    void (*request_done)(void *ctx, struct link_request *r, int status);
    void *request_ctx;
};

/* Take up a session for the pass: link_service_reset, and `cfg`, which is kept by
   reference. The clock ratio is unknown until link_service_set_ratio. LINK_OK, or
   LINK_BAD_ARG when `cfg->slots` names a slot the image does not have: no pass is set up
   then, and link_service_pass returns LINK_SESSION_OVER. */
int link_service_init(const struct link_service_cfg *cfg, const struct link_session *session);

/* Timer ticks per sample as a number of 32 fraction bits, from a measurement of the two
   clocks against each other. 0: not known, and no commit is shown in time. The pass reads
   the ratio without a guard: the call is the link's owner's, from the handler, from a
   request's end or between two passes. */
void link_service_set_ratio(uint64_t ticks_per_sample_q32);

/* Serve until DUMP_PENDING reads zero for the slots served.

   Evidence. The core does not say when a dump landed. The pass keeps, per slot, the latest
   instant at which it knows the slot's next dump had not landed: the start of the last
   read of DUMP_PENDING that showed the slot's bit clear, or, when that read showed no bit
   of a served slot and the line rose after it began, the captured instant of the rise.
   Captures are taken from the line at every read and used only then, so an old one, of
   a line that is stuck or not wired, is never evidence.

   The rule. A commit is shown in time when its frame finished without error fewer than
   `allowed` ticks after the slot's evidence: allowed is the ticks of the code period less
   one sample and margin_samples, less margin_ticks, less margin_ppm of that. The code
   period is the smaller of those of the two pairs sent to the slot before this one: while
   the commit is under way the steps in effect are the last pair's or, if that one has not
   landed, those of the pair before it. After a check found a counter moved, a pair may
   not have landed at all until the check sent it again, and an older pair was in effect
   meanwhile: the period is from then on the smallest of every pair sent since the newest
   one that a check has shown landed, until a check shows that the pairs after it landed.
   The pair the slot was programmed with stands for both at first, so a slot is programmed
   after link_service_init, which is when the pass learns its period. A commit after a gap, of a slot without evidence, without a clock
   ratio or a known period, or begun after its deadline is marked, as is one that the
   rule does not show. The rule can
   mark a commit that was in time, never show one that was not, under the conditions
   below. A verdict is final, and
   the handler hears it, when a check of the link counters has covered the commit: a pair
   that had to be sent again is judged by the repeat's finish and, while that shows it in
   time, heard of only when a check has covered the repeat; a slot with more than one pair
   under a moved counter is marked.

   The conditions. That no commit is shown in time which was not rests on this: no write
   to the slot is lost without a count (the FPGA README's "Writes" names the ways one can
   be: a frame cut inside its header, a header damaged into another that passes, a clock
   edge gained or lost); the dump line, once high, stays high until its dumps are
   acknowledged, so that a captured rise is the first landing; the ratio in use is within
   margin_ppm of the clocks' own while the commit is under way; the samples come evenly,
   none shorter than a fabric clock, and the margins are at their floor or above; the
   period the handler returns is one code period of the pair it returns; and the passes
   come less than a turn of the clock apart.

   The order. Of the pending slots, one without evidence is served first, then the one
   whose evidence is oldest. A torn dump is read again torn_tries times and then left for
   the next round. Between two slots at most one frame of a request goes out, and only
   when the nearest deadline of the slots still pending is farther off than such a frame
   takes (its timeout until one has been seen, then the longest seen) plus the longest
   service of a slot seen. With nothing pending, requests run a frame at a time between
   reads of DUMP_PENDING. Where the line is read, one that is high after such a read holds
   the request back for one call, which serves the dump that landed; a line that is high
   after the next read found nothing again (stuck, or a slot's that is not served) holds
   nothing back. One write request at a time is in doubt: its result comes with the next
   check, LINK_MOVED when a counter moved (the frames are not sent again), and no other
   request starts before.

   The clock turns over, and evidence has an age: at every read of DUMP_PENDING a slot's
   evidence that is half a turn (2^31 ticks) old or older is dropped, and the slot is
   without evidence until a read shows its bit clear. That holds for a caller whose passes
   are less than half a turn apart; one that stays away for a whole turn has evidence
   that means nothing.

   LINK_OK: nothing was pending at the pass's last read; a dump may have landed since,
   as when the line is high after it and a request was held back for that dump: a caller
   that sleeps on the line looks at it first. LINK_BUSY: dumps land faster than they are
   served, and the pass has lasted pass_max ticks: call again. LINK_SESSION_OVER: the
   session ended, or the service was not set up for it; a request under way has been
   reported with that status. Or the failure of a read of DUMP_PENDING: call again. */
int link_service_pass(void);

/* Check the link counters now, as the pass does when a check is due, and tell the handler
   of every commit the check covered: for a program that is about to read what the
   verdicts gave it, as before a stop. Between two passes, by the link's owner. A pair
   that the check had to send again waits for the next check like any other. LINK_OK, or
   LINK_SESSION_OVER as link_service_pass returns it. */
int link_service_check(void);

/* End the service before its session ends: a request the pass holds is reported with
   LINK_SESSION_OVER, and link_service_pass returns that until link_service_init. Commits
   that wait for a check get no verdict. */
void link_service_stop(void);

struct link_service_counts {
    uint32_t overloads;   /* dumps taken in a service begun after the slot's deadline */
    uint32_t repeats;     /* pairs a check sent again: one a slot and a check */
    uint32_t torn, seen;  /* dump reads that were torn; dumps that came a second time */
    uint32_t frames;      /* frames of requests the passes sent, or tried to */
};
const struct link_service_counts *link_service_counts(void);

#endif
