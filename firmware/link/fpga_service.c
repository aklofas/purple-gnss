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

void link_service_reset(const struct link_session *s)
{
    session_ = s->number;
    n_channels_ = s->n_channels;
    n_sums_ = s->n_sums;
    baseline_ = s->baseline;
    acked_ = repeated_ = unknown_ = 0;
    moved_ = 0;
    for (uint32_t k = 0; k < FPGA_N_SLOTS; k++) {
        have_last_[k] = 0;
        uncovered_[k] = 0;
    }
}

void link_service_void_slot_(int k)
{
    have_last_[k] = 0;
    /* a pair sent again after the programming would replace the steps just written */
    uncovered_[k] = 0;
    acked_ &= ~(1u << k);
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

int link_take_dump(int k, struct link_dump *d, uint32_t *lost)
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
        if (status == LINK_SESSION_OVER) {
            return status;
        }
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
        status = link_write(FPGA_DUMP_ACK_ADDR(k), &ack_[k], 1, 0);
        if (status == LINK_SESSION_OVER) {
            return status;
        }
        if (status != LINK_OK) {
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

int link_check_writes(uint32_t *repeated, uint32_t *unknown)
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

int link_commit(int k, uint32_t carr_step, uint32_t code_step)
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

link_ticks link_commit_time(int k)
{
    return k >= 0 && (uint32_t)k < FPGA_N_SLOTS ? commit_time_[k] : 0u;
}

/* ---- a measurement set ---- */

enum { SET_CHECK, SET_OPEN, SET_BURST, SET_CLOSE };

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
        j->state = SET_CHECK;   /* done */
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
    }
    status = set_frame(j);
    if (status != LINK_OK) {
        j->result = status;
    } else if (j->state == SET_CHECK) {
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
