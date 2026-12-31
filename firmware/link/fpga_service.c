#include "fpga_service.h"
#include "link_private.h"

#define MAX_SUMS 8u

static uint32_t session_;               /* the session this state is for; 0: none */
static uint32_t n_channels_, n_sums_;
/* per slot, the count of the dump taken last. A count is any 32-bit number, 0 included, so
   whether there is one is kept beside it. */
static uint32_t last_[FPGA_N_SLOTS];
static uint8_t have_last_[FPGA_N_SLOTS];

/* What was written since the last check of the link counters and can be sent again: per
   slot the last acknowledgment and the newest step pair. */
static struct link_counters baseline_;
static uint32_t acked_;                   /* the slots that acknowledged */
static uint32_t ack_[FPGA_N_SLOTS];
static uint8_t uncovered_[FPGA_N_SLOTS];  /* pairs sent, the newest in pair_ */
static uint32_t pair_[FPGA_N_SLOTS][2];
static link_ticks commit_time_[FPGA_N_SLOTS];
/* the findings of a check until link_check_writes has reported them */
static uint32_t repeated_, unknown_;
static int moved_;

/* ---- the pass's state ---- */

#define VERDICTS 4u   /* commits of a slot that can wait for the check that covers them */

struct verdict {
    uint32_t count;
    link_ticks evidence, allowed, latency;
    uint8_t in_time, have_evidence;
};

static const struct link_service_cfg *cfg_;
static uint64_t ratio_;
static struct link_service_counts counts_;
static link_ticks evidence_[FPGA_N_SLOTS];
static uint32_t have_evidence_;
/* the code periods of the two pairs sent last to a slot, the newest first; the pair it
   was programmed with is both until two have been sent */
static uint32_t periods_[FPGA_N_SLOTS][2];
static uint8_t n_periods_[FPGA_N_SLOTS];     /* how many of the two are known */
/* the smallest code period of the pairs sent to a slot since the newest one that a check
   of the counters has shown landed, that one among them; and the slots with a pair that
   a moved counter has left in doubt since */
static uint32_t unproven_[FPGA_N_SLOTS];
static uint32_t doubted_;
static struct verdict verdicts_[FPGA_N_SLOTS][VERDICTS];
static uint8_t n_verdicts_[FPGA_N_SLOTS];
static int armed_;                 /* the last read of DUMP_PENDING showed nothing */
static int high_empty_;            /* and the line was high after it, with a request waiting */
static link_ticks last_check_;
static link_ticks longest_service_, longest_request_;
static int request_seen_;
static struct link_request *current_, *in_doubt_;

void link_service_reset(const struct link_session *s)
{
    session_ = s->number;
    n_channels_ = s->n_channels;
    n_sums_ = s->n_sums;
    baseline_ = s->baseline;
    acked_ = repeated_ = unknown_ = 0;
    moved_ = 0;
    doubted_ = 0;
    cfg_ = 0;
    ratio_ = 0;
    counts_ = (struct link_service_counts){0};
    have_evidence_ = 0;
    armed_ = 0;
    high_empty_ = 0;
    last_check_ = link_transport_->now();
    longest_service_ = longest_request_ = 0;
    request_seen_ = 0;
    current_ = in_doubt_ = 0;
    for (uint32_t k = 0; k < FPGA_N_SLOTS; k++) {
        have_last_[k] = 0;
        uncovered_[k] = 0;
        n_periods_[k] = 0;
        n_verdicts_[k] = 0;
    }
}

static void tell(uint32_t k, const struct verdict *v, int in_time);
static int serving(void);

void link_service_forget_(void)
{
    session_ = 0;
    cfg_ = 0;
}

void link_service_slot_begun_(int k)
{
    /* a check between the job's step frame and its enable would send the pair from before
       the programming again, over the steps just written */
    uncovered_[k] = 0;
}

void link_service_slot_programmed_(int k, uint32_t period_samples)
{
    /* what is held here is of another session until link_service_reset takes this one
       up: nothing in it is this slot's, and its handler is not this session's to call */
    if (serving() != LINK_OK) {
        return;
    }
    /* the commits that wait for a check are of the steps before: no check will cover them */
    for (uint32_t i = 0; cfg_ && i < n_verdicts_[k]; i++) {
        tell((uint32_t)k, &verdicts_[k][i], 0);
    }
    have_last_[k] = 0;
    /* a pair sent again after the programming would replace the steps just written */
    uncovered_[k] = 0;
    acked_ &= ~(1u << k);
    doubted_ &= ~(1u << k);
    n_verdicts_[k] = 0;
    /* the programmed steps are the only pair there has been */
    periods_[k][0] = periods_[k][1] = unproven_[k] = period_samples;
    n_periods_[k] = period_samples ? 2 : 0;
}

/* LINK_OK when the service holds the state of the session that is open. */
static int serving(void)
{
    return session_ != 0 && session_ == link_session_.number && !link_session_over()
           ? LINK_OK : LINK_SESSION_OVER;
}

int link_pending(uint32_t *mask)
{
    return link_read(FPGA_DUMP_PENDING, mask, 1, 0);
}

static int take_dump(int k, struct link_dump *d, uint32_t *lost)
{
    uint32_t w[MAX_SUMS + 2u];
    int status = serving();

    if (status != LINK_OK) {
        return status;
    }
    if (k < 0 || (uint32_t)k >= n_channels_) {
        return LINK_BAD_ARG;
    }
    /* the burst's length is the image's: two words short of an image with eight sums it
       would end on a sum */
    status = link_read(FPGA_CH(k, FPGA_DUMP_BURST), w, FPGA_DUMP_BURST_WORDS(n_sums_), 1);
    if (status != LINK_OK) {
        return status;
    }
    if (w[n_sums_ + 1u] != FPGA_DUMP_TAIL_WORD((uint32_t)k, w[0])) {
        return LINK_TORN;
    }
    status = link_write(FPGA_DUMP_ACK_ADDR(k), &w[0], 1, 0);
    if (status != LINK_OK) {
        return status;
    }
    ack_[k] = w[0];
    acked_ |= 1u << k;
    if (have_last_[k] && w[0] == last_[k]) {
        return LINK_SEEN;
    }
    *lost = have_last_[k] ? w[0] - last_[k] - 1u : 0u;
    last_[k] = w[0];
    have_last_[k] = 1;
    d->count = w[0];
    for (uint32_t i = 0; i < MAX_SUMS; i++) {
        d->sums[i] = i < n_sums_ ? (int32_t)w[1u + i] : 0;
    }
    return *lost ? LINK_GAP : LINK_OK;
}

static int send_pair(int k)
{
    int status = link_write(FPGA_CH(k, FPGA_CARR_STEP), pair_[k], 2, 1);

    if (status == LINK_OK) {
        commit_time_[k] = link_transport_->now();
    }
    return status;
}

/* Read the counters; when they moved, send again what can be. LINK_OK, LINK_MOVED or a
   failure after which nothing has changed. */
static int check(void)
{
    struct link_counters now;
    int status = link_counters(&now), all_sent = 1;

    if (status != LINK_OK) {
        return status;
    }
    if (!link_counters_moved(&baseline_, &now)) {
        acked_ = 0;
        for (uint32_t k = 0; k < FPGA_N_SLOTS; k++) {
            uncovered_[k] = 0;
        }
        return LINK_OK;
    }
    moved_ = 1;
    /* the pairs first: they have a deadline, an acknowledgment has none */
    for (uint32_t k = 0; k < n_channels_; k++) {
        if (!uncovered_[k]) {
            continue;
        }
        status = send_pair((int)k);
        if (status != LINK_OK) {
            unknown_ |= 1u << k;
            all_sent = 0;
            continue;
        }
        repeated_ |= 1u << k;
        if (uncovered_[k] > 1u) {
            unknown_ |= 1u << k;
        }
        uncovered_[k] = 1;   /* the repeat, which the next check covers */
    }
    for (uint32_t k = 0; k < n_channels_; k++) {
        if (!(acked_ & (1u << k))) {
            continue;
        }
        if (link_write(FPGA_DUMP_ACK_ADDR(k), &ack_[k], 1, 0) != LINK_OK) {
            all_sent = 0;
        }
    }
    /* a repeat that did not go out is owed: the reading stays, and the next check sends
       everything again */
    if (all_sent) {
        baseline_ = now;
    }
    return LINK_MOVED;
}

static int check_writes(uint32_t *repeated, uint32_t *unknown)
{
    int status = serving();

    if (status != LINK_OK) {
        return status;
    }
    status = check();
    if (status != LINK_OK && status != LINK_MOVED) {
        return status;
    }
    status = moved_ ? LINK_MOVED : LINK_OK;
    *repeated = repeated_;
    *unknown = unknown_;
    repeated_ = unknown_ = 0;
    moved_ = 0;
    return status;
}

static int commit(int k, uint32_t carr_step, uint32_t code_step)
{
    int status = serving();

    if (status != LINK_OK) {
        return status;
    }
    if (k < 0 || (uint32_t)k >= n_channels_) {
        return LINK_BAD_ARG;
    }
    if (uncovered_[k] >= link_config_->uncovered_max) {
        (void)check();   /* a pair is not held back for a check that failed */
    }
    pair_[k][0] = carr_step;
    pair_[k][1] = code_step;
    status = send_pair(k);
    /* a frame that timed out may have gone out in part: it is repeated like any other */
    if ((status == LINK_OK || status == LINK_TIMEOUT) && uncovered_[k] < UINT8_MAX) {
        uncovered_[k]++;
    }
    return status;
}

/* While a pass is set up, a slot's dumps, its pairs and the checks' findings are the
   pass's: a dump taken beside it would never be served, and a check beside it takes the
   findings that the pass's own check judges the commits by. */
static int pass_s(void)
{
    return cfg_ && serving() == LINK_OK;
}

int link_take_dump(int k, struct link_dump *d, uint32_t *lost)
{
    return pass_s() ? LINK_BUSY : take_dump(k, d, lost);
}

int link_check_writes(uint32_t *repeated, uint32_t *unknown)
{
    return pass_s() ? LINK_BUSY : check_writes(repeated, unknown);
}

int link_commit(int k, uint32_t carr_step, uint32_t code_step)
{
    return pass_s() ? LINK_BUSY : commit(k, carr_step, code_step);
}

link_ticks link_commit_time(int k)
{
    return k >= 0 && (uint32_t)k < FPGA_N_SLOTS ? commit_time_[k] : 0u;
}

/* ---- a measurement set ---- */

enum { SET_CHECK, SET_OPEN, SET_BURST, SET_CLOSE, SET_DONE };

void link_set_begin(struct link_set_job *j, uint32_t mask, struct link_meas *out)
{
    j->mask = mask;
    j->out = out;
    j->state = SET_CHECK;
    j->result = LINK_BUSY;
    j->rounds = 0;
}

static int set_refused(const struct link_set_job *j)
{
    int status = serving();

    if (status != LINK_OK) {
        return status;
    }
    return j->mask == 0 || (n_channels_ < 32u && (j->mask >> n_channels_)) ? LINK_BAD_ARG : LINK_OK;
}

/* The job's next read. */
static int set_frame(struct link_set_job *j)
{
    uint32_t w[FPGA_MEAS_BURST_WORDS], after, k;
    int status;

    switch (j->state) {
    case SET_OPEN:
        j->left = j->mask;
        j->state = SET_BURST;
        return link_read(FPGA_MEAS_SEQ, &j->before, 1, 0);
    case SET_BURST:
        for (k = 0; !(j->left & (1u << k)); k++) {
        }
        status = link_read(FPGA_CH(k, FPGA_MEAS_BURST), w, FPGA_MEAS_BURST_WORDS, 1);
        if (status != LINK_OK) {
            return status;
        }
        j->staged[k] = (struct link_meas){
            .code_frac = w[0], .code_chip = w[1], .carr_phase = w[2], .dump_cnt = w[3],
            .sample = ((uint64_t)w[5] << 32) | w[4],
        };
        j->left &= ~(1u << k);
        if (j->left == 0) {
            j->state = SET_CLOSE;
        }
        return status;
    default:
        status = link_read(FPGA_MEAS_SEQ, &after, 1, 0);
        if (status != LINK_OK) {
            return status;
        }
        if (after != j->before) {
            /* a strobe landed among the bursts: they are of two sets. This reading opens
               the next round. */
            if (j->rounds++ == link_config_->set_tries) {
                return LINK_MOVED;
            }
            j->before = after;
            j->left = j->mask;
            j->state = SET_BURST;
            return LINK_OK;
        }
        for (k = 0; k < FPGA_N_SLOTS; k++) {
            if (j->mask & (1u << k)) {
                j->out[k] = j->staged[k];
            }
        }
        j->seq = after;
        j->state = SET_DONE;
        return LINK_OK;
    }
}

int link_set_step(struct link_set_job *j)
{
    int status;

    if (j->result != LINK_BUSY) {
        return j->result;
    }
    if (j->state == SET_CHECK) {
        status = set_refused(j);
        if (status != LINK_OK) {
            j->result = status;
            return status;
        }
        j->state = SET_OPEN;
        j->session = session_;
    } else if (j->session != session_ || serving() != LINK_OK) {
        j->result = LINK_SESSION_OVER;   /* its bursts so far are of another session's core */
        return j->result;
    }
    status = set_frame(j);
    if (status != LINK_OK) {
        j->result = status;
    } else if (j->state == SET_DONE) {
        j->result = LINK_OK;
    }
    return j->result;
}

int link_read_set(uint32_t mask, struct link_meas *out, uint32_t *seq)
{
    static struct link_set_job job;   /* one owner: the staging area need not be on a stack */
    int status;

    link_set_begin(&job, mask, out);
    do {
        status = link_set_step(&job);
    } while (status == LINK_BUSY);
    if (status == LINK_OK) {
        *seq = job.seq;
    }
    return status;
}

/* ---- the pass ---- */

int link_service_init(const struct link_service_cfg *cfg, const struct link_session *session)
{
    link_service_reset(session);
    /* a pending bit of a slot past the image's last would be one the pass can never serve */
    if (session->n_channels < FPGA_N_SLOTS && cfg->slots >> session->n_channels) {
        return LINK_BAD_ARG;
    }
    cfg_ = cfg;
    return LINK_OK;
}

void link_service_set_ratio(uint64_t ticks_per_sample_q32)
{
    ratio_ = ticks_per_sample_q32;
}

const struct link_service_counts *link_service_counts(void)
{
    return &counts_;
}

/* The ticks a commit may finish after the evidence and be shown in time, for a code period
   in samples; 0 when no commit can be. */
static link_ticks allowed_ticks(uint32_t period)
{
    uint64_t samples, ticks, off;

    if (ratio_ == 0 || period <= 1u + cfg_->margin_samples) {
        return 0;
    }
    samples = period - 1u - cfg_->margin_samples;
    ticks = samples * (ratio_ >> 32) + ((samples * (ratio_ & 0xFFFFFFFFu)) >> 32);
    if (ticks > 0x3FFFFFFFu) {
        ticks = 0x3FFFFFFFu;   /* differences of the clock are good to half its range */
    }
    if (ticks <= cfg_->margin_ticks) {
        return 0;
    }
    ticks -= cfg_->margin_ticks;
    off = (ticks * cfg_->margin_ppm + 999999u) / 1000000u;
    return off >= ticks ? 0 : (link_ticks)(ticks - off);
}

/* The code period a commit to the slot has, in samples; 0 when it cannot be told. While
   the commit after a dump is under way, the steps in effect are those of the pair sent
   last, or, if that one has not landed yet, of the pair before it, which has: it went out
   before the dump before this one was taken. The smaller period of the two is the time
   there is; the pair being committed is not among them. A pair whose frame did not go
   out whole may never land, and then the pair before it stays in effect: the two are kept
   as one, by the smaller period, until a later pair has gone out. A pair that a moved
   counter stands for may not have landed until the check sent it again, and the pair in
   effect meanwhile was an older one still: from such a check on, every pair since the
   newest that a check has shown landed counts, until a check shows the pairs after it
   landed. (Before such a check the two are enough: the commits that an older pair would
   make late wait for the same check, which marks them.) */
static uint32_t period_of(uint32_t k)
{
    const uint32_t two = periods_[k][1] < periods_[k][0] ? periods_[k][1] : periods_[k][0];

    if (n_periods_[k] < 2u) {
        return 0;
    }
    return (doubted_ & (1u << k)) && unproven_[k] < two ? unproven_[k] : two;
}

/* Evidence half a turn of the clock old is none: the clock's difference no longer tells
   it from an instant to come, and a whole turn later it would look new. */
#define EVIDENCE_OLD 0x80000000u

static void note_evidence(uint32_t k, link_ticks t)
{
    if (!(have_evidence_ & (1u << k)) || (int32_t)(t - evidence_[k]) > 0) {
        evidence_[k] = t;
        have_evidence_ |= 1u << k;
    }
}

/* 1 and the ticks from `t` to the slot's deadline, by the periods known; 0 when the slot
   has none that can be told */
static int deadline_in(uint32_t k, link_ticks t, int32_t *left)
{
    link_ticks allowed = allowed_ticks(period_of(k));

    if (!(have_evidence_ & (1u << k)) || allowed == 0) {
        return 0;
    }
    *left = (int32_t)(evidence_[k] + allowed - t);
    return 1;
}

static void tell(uint32_t k, const struct verdict *v, int in_time)
{
    cfg_->handler.verdict(cfg_->handler.ctx, (int)k, v->count, in_time, v->latency);
}

static void finish_request(struct link_request *r, int status)
{
    if (cfg_->request_done) {
        cfg_->request_done(cfg_->request_ctx, r, status);
    }
}

/* The session is gone: nobody is left waiting for a request. */
static int over(void)
{
    struct link_request *r = current_, *d = in_doubt_;

    current_ = in_doubt_ = 0;
    if (cfg_ && d) {
        finish_request(d, LINK_SESSION_OVER);
    }
    if (cfg_ && r) {
        finish_request(r, LINK_SESSION_OVER);
    }
    return LINK_SESSION_OVER;
}

static int check_due(void)
{
    if (link_transport_->now() - last_check_ >= cfg_->check_period) {
        return 1;
    }
    for (uint32_t k = 0; k < n_channels_; k++) {
        if (n_verdicts_[k] >= VERDICTS || n_verdicts_[k] >= link_config_->uncovered_max) {
            return 1;
        }
    }
    return 0;
}

/* Check the link counters and tell the handler of every commit the check covered. */
static int run_check(void)
{
    uint32_t repeated = 0, unknown = 0;
    int status = check_writes(&repeated, &unknown);

    if (status != LINK_OK && status != LINK_MOVED) {
        /* nothing is covered yet, and the check stays due */
        return status == LINK_SESSION_OVER ? status : LINK_OK;
    }
    last_check_ = link_transport_->now();
    for (uint32_t k = 0; k < n_channels_; k++) {
        const uint32_t bit = 1u << k;
        uint32_t kept = 0;

        if (status == LINK_OK) {
            unproven_[k] = periods_[k][0];   /* every pair sent has landed */
            doubted_ &= ~bit;
        } else if ((repeated | unknown) & bit) {
            doubted_ |= bit;
        }
        if (repeated & bit) {
            counts_.repeats++;
        }
        for (uint32_t i = 0; i < n_verdicts_[k]; i++) {
            struct verdict *v = &verdicts_[k][i];

            if (unknown & bit) {
                v->in_time = 0;
            } else if (repeated & bit) {
                /* the pair may have landed only with the repeat */
                if (i + 1u == n_verdicts_[k] && v->have_evidence) {
                    v->latency = link_commit_time((int)k) - v->evidence;
                    v->in_time = v->in_time && v->latency < v->allowed;
                } else {
                    v->in_time = 0;
                }
                if (v->in_time) {
                    /* in time if the repeat landed, which the next check says */
                    verdicts_[k][0] = *v;
                    kept = 1;
                    break;
                }
            }
            tell(k, v, v->in_time);
        }
        n_verdicts_[k] = kept;
    }
    if (in_doubt_) {
        struct link_request *r = in_doubt_;

        in_doubt_ = 0;
        finish_request(r, status == LINK_MOVED ? LINK_MOVED : r->status);
    }
    if (current_ && current_->wrote) {
        struct link_request *r = current_;

        if (status == LINK_MOVED) {
            current_ = 0;
            finish_request(r, LINK_MOVED);   /* not carried on over a lost frame */
        } else {
            r->wrote = 0;                    /* its frames so far landed */
        }
    }
    return LINK_OK;
}

/* the request to run, when one can run now */
static struct link_request *request(void)
{
    if (!current_ && !in_doubt_ && cfg_->next_request) {
        current_ = cfg_->next_request(cfg_->request_ctx);
        if (current_) {
            current_->done = 0;
            current_->wrote = 0;
        }
    }
    return current_;
}

/* One frame of the request under way. */
static int request_frame(void)
{
    struct link_request *r = current_;
    const uint32_t words_max =
        cfg_->request_words_max < FPGA_CMD_MAX_WORDS ? cfg_->request_words_max : FPGA_CMD_MAX_WORDS;
    const link_ticks start = link_transport_->now();
    link_ticks took;
    int status;

    switch (r->kind) {
    case LINK_REQ_SET:
        status = link_set_step(&r->set);
        break;
    case LINK_REQ_SLOT:
        status = link_slot_step(&r->slot, words_max);
        break;
    case LINK_REQ_READ:
    case LINK_REQ_WRITE: {
        const uint32_t n = r->n - r->done < words_max ? r->n - r->done : words_max;
        const uint16_t addr = (uint16_t)(r->addr + (r->incr ? r->done : 0u));

        if (r->incr && r->n > 0x10000u - r->addr) {
            status = LINK_BAD_ARG;   /* refused whole, as one burst of it would be */
            break;
        }
        if (r->kind == LINK_REQ_READ) {
            status = link_read(addr, r->words + r->done, n, r->incr);
        } else {
            status = link_write(addr, r->words + r->done, n, r->incr);
            r->wrote = r->wrote || status == LINK_OK || status == LINK_TIMEOUT;
        }
        r->done += n;
        if (status == LINK_OK && r->done < r->n) {
            status = LINK_BUSY;
        }
        break;
    }
    default:
        status = LINK_BAD_ARG;
        break;
    }
    counts_.frames += status != LINK_BAD_ARG;   /* a request refused sends none */
    took = link_transport_->now() - start;
    if (!request_seen_ || took > longest_request_) {
        longest_request_ = took;
    }
    request_seen_ = 1;
    if (status == LINK_BUSY) {
        return LINK_OK;
    }
    if (status == LINK_SESSION_OVER) {
        return status;   /* over() reports the request */
    }
    current_ = 0;
    if (r->kind == LINK_REQ_WRITE && r->wrote) {
        r->status = status;
        in_doubt_ = r;   /* until a check covers its frames */
    } else {
        finish_request(r, status);
    }
    return LINK_OK;
}

/* 1 when a request frame fits before the nearest deadline of the slots in `mask`. */
static int room_for_request(uint32_t mask)
{
    const link_ticks t = link_transport_->now();
    const link_ticks need =
        (request_seen_ ? longest_request_ : link_frame_ticks_(cfg_->request_words_max)) + longest_service_;

    for (uint32_t k = 0; k < n_channels_; k++) {
        int32_t left;

        if (!(mask & (1u << k))) {
            continue;
        }
        if (!deadline_in(k, t, &left) || left <= 0 || (uint32_t)left <= need) {
            return 0;
        }
    }
    return 1;
}

/* Of the slots in `mask`: one without evidence, or the one whose evidence is oldest. */
static uint32_t most_urgent(uint32_t mask)
{
    const link_ticks t = link_transport_->now();
    uint32_t best = FPGA_N_SLOTS, age = 0;

    for (uint32_t k = 0; k < n_channels_; k++) {
        if (!(mask & (1u << k))) {
            continue;
        }
        if (!(have_evidence_ & (1u << k))) {
            return k;
        }
        if (best == FPGA_N_SLOTS || t - evidence_[k] > age) {
            best = k;
            age = t - evidence_[k];
        }
    }
    return best;
}

/* Serve slot k's pending dump: take it, hand it to the handler, commit the pair, judge. */
static int serve(uint32_t k)
{
    const uint32_t bit = 1u << k;
    const link_ticks start = link_transport_->now();
    struct link_dump d;
    struct verdict *v;
    uint32_t lost = 0, carr = 0, code = 0, period = 0, tries = 0;
    link_ticks finished;
    int32_t left;
    int marked = 0, status;

    if (deadline_in(k, start, &left) && left <= 0) {
        marked = 1;            /* too late before it began: served all the same */
    }
    for (;;) {
        status = take_dump((int)k, &d, &lost);
        if (status != LINK_TORN) {
            break;
        }
        counts_.torn++;
        if (tries++ == link_config_->torn_tries) {
            return LINK_OK;    /* the bit stays set: the next round reads again */
        }
    }
    if (status == LINK_SEEN) {
        counts_.seen++;
        return LINK_OK;
    }
    if (status != LINK_OK && status != LINK_GAP) {
        return status == LINK_SESSION_OVER ? status : LINK_OK;
    }
    counts_.overloads += (uint32_t)marked;
    marked = marked || status == LINK_GAP;
    cfg_->handler.dump(cfg_->handler.ctx, (int)k, &d, lost, &carr, &code, &period);
    status = commit((int)k, carr, code);
    if (status == LINK_SESSION_OVER) {
        return status;
    }
    finished = status == LINK_OK ? link_commit_time((int)k) : link_transport_->now();
    if (n_verdicts_[k] == VERDICTS) {
        /* no room: the oldest is told now, as not shown */
        tell(k, &verdicts_[k][0], 0);
        for (uint32_t i = 1; i < VERDICTS; i++) {
            verdicts_[k][i - 1u] = verdicts_[k][i];
        }
        n_verdicts_[k]--;
    }
    v = &verdicts_[k][n_verdicts_[k]++];
    v->count = d.count;
    v->have_evidence = (have_evidence_ & bit) != 0;
    v->evidence = evidence_[k];
    v->allowed = allowed_ticks(period_of(k));
    v->latency = v->have_evidence ? finished - v->evidence : 0u;
    v->in_time = !marked && status == LINK_OK && v->have_evidence && v->latency < v->allowed;
    if (status == LINK_OK) {
        /* the pair just sent is the newest from here on */
        periods_[k][1] = periods_[k][0];
        periods_[k][0] = period;
        if (n_periods_[k] < 2u) {
            n_periods_[k]++;
        }
    } else if (n_periods_[k] && period < periods_[k][0]) {
        periods_[k][0] = period;   /* a repeat may land it yet; the newest known stays too */
    }
    if (period < unproven_[k]) {
        unproven_[k] = period;
    }
    if (link_transport_->now() - start > longest_service_) {
        longest_service_ = link_transport_->now() - start;
    }
    return LINK_OK;
}

int link_service_check(void)
{
    return cfg_ && run_check() == LINK_OK ? LINK_OK : over();
}

void link_service_stop(void)
{
    (void)over();
    cfg_ = 0;
}

int link_service_pass(void)
{
    const link_ticks began = link_transport_->now();

    if (!cfg_ || serving() != LINK_OK) {
        return over();
    }
    for (;;) {
        const link_ticks t0 = link_transport_->now();
        link_ticks rise = 0;
        /* A capture is taken from the line once, here, whether it is used or not: so one
           that is used is of a rise since the capture taken before the last read, and how
           old a capture is never has to be told from the clock, which cannot tell one turn
           from none. (A rise between that capture and the read is of a dump the read
           shows, or is older than the evidence the read itself gives.) */
        const int rose = cfg_->irq_capture && cfg_->irq_capture(&rise);
        uint32_t mask;
        int status = link_pending(&mask);

        if (status != LINK_OK) {
            return status == LINK_SESSION_OVER ? over() : status;
        }
        mask &= cfg_->slots;
        for (uint32_t k = 0; k < n_channels_; k++) {
            const uint32_t bit = 1u << k;

            if ((have_evidence_ & bit) && t0 - evidence_[k] >= EVIDENCE_OLD) {
                have_evidence_ &= ~bit;
            }
            if ((cfg_->slots & ~mask) & bit) {
                note_evidence(k, t0);   /* its dump had not landed when the read began */
            }
        }
        if (mask == 0) {
            armed_ = 1;
            if (check_due() && run_check() != LINK_OK) {
                return over();
            }
            if (request()) {
                /* High after a read that found nothing: a dump landed since, and the pass
                   returns to be called for it. High again after the next read found
                   nothing, the line is not a served slot's (a slot that is not served
                   holds a dump, or the line is stuck) and holds no request back. */
                const int high = cfg_->irq_level && cfg_->irq_level();
                const int go = !high || high_empty_;

                high_empty_ = high;
                if (go) {
                    if (request_frame() != LINK_OK) {
                        return over();
                    }
                    continue;
                }
            }
            return LINK_OK;
        }
        high_empty_ = 0;
        /* The line was low when the last read found nothing: its rise since is the first
           landing, and no dump now pending landed before it. After a read that showed a
           bit the line may have been high all along, and a rise says nothing. */
        if (armed_ && rose) {
            for (uint32_t k = 0; k < n_channels_; k++) {
                if (mask & (1u << k)) {
                    note_evidence(k, rise);
                }
            }
        }
        armed_ = 0;
        while (mask) {
            const uint32_t k = most_urgent(mask);

            if (serve(k) != LINK_OK) {
                return over();
            }
            mask &= ~(1u << k);
            if (mask && request() && room_for_request(mask) && request_frame() != LINK_OK) {
                return over();
            }
        }
        if (check_due() && run_check() != LINK_OK) {
            return over();
        }
        if (cfg_->pass_max && link_transport_->now() - began >= cfg_->pass_max) {
            return LINK_BUSY;   /* the caller's other work gets its turn */
        }
    }
}
