/*
 * The dump service on the pins' constant samples. Every slot of the image the program is
 * built for runs a code of its own; after each dump the program commits a step pair that
 * is a function of the slot and the dump's count alone (service.h), so a run can be
 * replayed through the model dump for dump. The console carries, per slot and second, the
 * count and a CRC-32 over every dump handed out, and what went wrong: dumps lost, commits
 * not shown in time (tools/check_service.py reads it). Built with SERVICE_LOOPS every slot
 * also runs a tracking loop of the core on a recorded excerpt (service_loops.h), and with
 * SERVICE_OBS the core's observation chain runs on a recorded session (service_obs.h).
 *
 * This file calls no kernel and no device function: the shell around it owns the loop.
 */
#include <math.h>
#include <string.h>
#include "board.h"
#include "clock_ratio.h"
#include "fpga_regs.h"
#include "service.h"
#include "service_data.h"
#include "service_loops.h"
#include "service_obs.h"

/* The run: its seconds, with a measurement set read at each strobe, with a playback memory
   written beside the service, with the stand-in for a loop's arithmetic, or with the
   core's loops in the stand-in's place. */
#ifndef SERVICE_SECONDS
#define SERVICE_SECONDS 60
#endif
#ifndef SERVICE_SET_READ
#define SERVICE_SET_READ 0
#endif
#ifndef SERVICE_BULK
#define SERVICE_BULK 0
#endif
#ifndef SERVICE_STANDIN
#define SERVICE_STANDIN 1
#endif
#ifndef SERVICE_LOOPS
#define SERVICE_LOOPS 0
#endif
#if SERVICE_LOOPS
#undef SERVICE_STANDIN
#define SERVICE_STANDIN 0
#endif
#ifndef SERVICE_OBS
#define SERVICE_OBS 0
#endif
/* A second of the run, the time between two checks of the link counters and between two
   set reads, in microseconds, and the strobe's period in samples (5 Hz at 37.5 MHz, read
   at twice that): a simulation runs a shorter second. */
#ifndef SERVICE_SECOND_US
#define SERVICE_SECOND_US 1000000u
#endif
#ifndef SERVICE_CHECK_US
#define SERVICE_CHECK_US 1000u
#endif
#ifndef SERVICE_SET_US
#define SERVICE_SET_US 100000u
#endif
#ifndef SERVICE_MEAS_SAMPLES
#define SERVICE_MEAS_SAMPLES 7500000u
#endif
/* The time the setup may take, from the SERVICE line to the last slot's start, and the
   time after which a pass that still finds dumps pending returns to the shell. */
#ifndef SERVICE_SETUP_US
#define SERVICE_SETUP_US 5000000u
#endif
#ifndef SERVICE_PASS_US
#define SERVICE_PASS_US 100000u
#endif
/* The sample clock's rated frequency: a measured ratio of the clocks far from the rated
   one is not taken. */
#ifndef SERVICE_SAMPLE_HZ
#define SERVICE_SAMPLE_HZ 37500000u
#endif

#define N SERVICE_N_SLOTS
#define PAST 8          /* dumps whose CRC is kept: a verdict comes up to four commits late */
#define SETS 8          /* measurement sets printed in a second; the rest are counted */
#define BINS 256        /* of the latency histogram: a millisecond in all */
#define BULK_WORDS 256u

struct slot {
    uint32_t count, crc, gaps, marks;   /* of the dumps handed out; crc is zlib's */
    uint32_t past_count[PAST], past_crc[PAST], n_past;
    uint32_t verdicts;                  /* the count of the last commit judged */
    /* the first mark: the last dump the model can vouch for, and the CRC through it */
    int marked, mark_out;
    uint32_t mark_count, mark_crc;
    int started, start_out;
    uint32_t start[2];                  /* CH_START_SAMPLE */
};

/* what a second gathers */
struct figures {
    uint32_t lat_min, lat_max, n_lat;
    uint16_t bins[BINS];
    link_ticks pass_max, work, standin;
    uint32_t n_sets, sets_over, set_seq[SETS];
    struct link_meas sets[SETS][N];
#if SERVICE_OBS
    /* the sets as they came in hand: how many, and of each one's lateness in dumps
       (set_lateness) the sum, the least and the most */
    uint32_t n_late;
    int32_t late_sum, late_min, late_max;
#endif
};

/* a second set aside for printing */
struct report {
    uint32_t sec;
    int last;
    struct {
        uint32_t count, crc, gaps, marks, mark_count, mark_crc, start[2];
        int mark, start_new;
    } slot[N];
    struct figures f;
    uint32_t status, status2, read_failures, captures, requests[3];
    link_ticks link, busy;
    struct link_service_counts counts;
    uint64_t ratio;
#if SERVICE_LOOPS
    struct loops_report loops;
#endif
#if SERVICE_OBS
    struct obsx_report obs;
#endif
};

/* where the run is, and what the request under way asked for */
enum { MEASURE, PROGRAM_SLOT, READ_START, WRITE_MEAS_PERIOD, RUN, HALT };
enum { STAMP, STAMP_AGAIN, SLOT, START, MEAS_PERIOD };
enum { SET, BULK };
/* The part of the code period's ticks that the in-time rule leaves for the ratio in use
   being off: no less than the window in which clock_ratio.c takes a measurement for the
   ratio in use, which is how far the two can be apart without the ratio being replaced.
   Between two seconds the measurements differ by up to 400 parts per million on this
   board. */
#define MARGIN_PPM 2000u
_Static_assert(MARGIN_PPM >= LINK_RATIO_WINDOW_PPM, "the margin covers the ratio's window");
/* Seconds after which a ratio in use that no stamp has renewed is given up: the four
   stamps of the run that clock_ratio.c lets pass without one, and a second for the last
   of them to be read. */
#define RATIO_SECONDS 5u
/* edges of the event input without a second stamp before the measurement is given up */
#define MEASURE_EDGES 20u

static struct slot slot_[N];
static struct figures now_;
static struct report shown_;
static uint32_t crc_table_[256];
static struct link_service_cfg cfg_;
static int (*capture_)(link_ticks *t);
static uint32_t captures_, work_, sec_;
static uint64_t ratio_;
static link_ticks second_ticks_, set_ticks_, bin_ticks_, second_due_, set_due_;
static int running_, pending_report_, done_, idle_;
static uint32_t stacks_[SERVICE_STACKS];
static int have_stacks_;
/* the program's own requests, one at a time, and the traffic's, one at a time */
static struct link_request request_, traffic_;
static int phase_, asked_, request_out_, traffic_asked_, traffic_out_, bulk_data_;
static struct link_request *(*traffic_take_)(void);
static void (*traffic_done_)(void);
static uint32_t slot_next_, words_[2], requests_[3], set_seq_;
/* The link's count of failed read frames runs on from run to run: where it stood at the
   last second printed, and at that of the run before, from which this run's are counted
   (the reads of this run's open among them). */
static uint32_t failures_seen_, failures_before_;
static const char *halt_name_;
static uint32_t halt_words_[2], halt_n_;
/* the clocks' ratio from the event input's stamps: the ticks between two edges, or 0 when
   the shell gives the ratio; the four words of a stamp, the first three read */
static struct link_ratio stamp_;
static uint32_t edge_ticks_, stamp_words_[4];
static uint32_t stamp_seq_;     /* the event number read last in this run; 0: none */
static int stamp_half_;
static link_ticks stamp_due_, measure_end_, setup_end_, ratio_at_;
static struct link_meas set_[FPGA_N_SLOTS];
#if SERVICE_OBS
static uint32_t obs_seq_;     /* the last set the chain was told of */
#endif
#if SERVICE_BULK
static uint32_t bulk_[BULK_WORDS];
#endif
#if SERVICE_STANDIN
static double standin_freq_, standin_code_;
static volatile uint64_t standin_sum_;
#endif

static link_ticks ticks(uint32_t us)
{
    return (link_ticks)((uint64_t)us * board_transport.ticks_per_ms / 1000u);
}

static uint32_t crc_word(uint32_t crc, uint32_t word)
{
    for (int shift = 24; shift >= 0; shift -= 8) {
        crc = crc_table_[(crc ^ (word >> shift)) & 0xFFu] ^ (crc >> 8);
    }
    return crc;
}

#if SERVICE_STANDIN
/* The arithmetic of one loop update on the prompt sums, in doubles: a division, an
   arctangent and the filters' products. Its result goes nowhere but a checksum. */
static void standin(const struct link_dump *d)
{
    const double ip = d->sums[2], qp = d->sums[3];
    const double phase = ip != 0.0 ? atan(qp / ip) : 0.0;
    double word;
    uint64_t bits;

    standin_freq_ += 0.0123 * phase;
    word = standin_freq_ + 0.456 * phase;
    standin_code_ = 0.97 * standin_code_ + word * (1.0 / 1540.0);
    word += standin_code_;
    memcpy(&bits, &word, sizeof bits);
    standin_sum_ = ((standin_sum_ << 1) | (standin_sum_ >> 63)) ^ bits;
}
#endif

/* The slot's dumps equal the model's through dump `count` and may not after it. */
static void mark(struct slot *s, uint32_t count, uint32_t crc)
{
    s->marks++;
    if (!s->marked || count < s->mark_count) {
        s->marked = 1;
        s->mark_count = count;
        s->mark_crc = crc;
    }
}

static void on_dump(void *ctx, int k, const struct link_dump *d, uint32_t lost,
                    uint32_t *carr_step, uint32_t *code_step, uint32_t *period_samples)
{
    struct slot *s = &slot_[k];
    const struct link_slot_cfg *c = &service_slots[k];
    uint32_t crc = ~s->crc;

    (void)ctx;
    work_++;
    if (s->count == 0u && d->count != 1u) {
        lost += d->count - 1u;      /* the slot's first dumps were gone before the first read */
    }
    if (lost) {
        /* the pair of a lost dump never went out: the model vouches for the dumps up to
           the last one before the gap */
        s->gaps += lost;
        mark(s, s->count, s->crc);
    }
    crc = crc_word(crc, d->count);
    for (int i = 0; i < 8; i++) {
        crc = crc_word(crc, (uint32_t)d->sums[i]);
    }
    s->count = d->count;
    s->crc = ~crc;
    s->past_count[s->n_past % PAST] = s->count;
    s->past_crc[s->n_past++ % PAST] = s->crc;

    service_step_pair((uint32_t)k, d->count, c->carr_step, c->code_step, carr_step, code_step);
    *period_samples = (uint32_t)(((uint64_t)c->code_len << 34)
                                 / (((uint64_t)c->code_step_hi << 32) | *code_step));
#if SERVICE_STANDIN
    {
        const link_ticks t = board_now();

        standin(d);
        now_.standin += board_now() - t;
    }
#endif
#if SERVICE_LOOPS
    loops_dump(k, d, lost);
#endif
#if SERVICE_OBS
    obsx_dump(k, lost);
#endif
}

static void on_verdict(void *ctx, int k, uint32_t count, int in_time, link_ticks latency)
{
    struct slot *s = &slot_[k];
    const uint32_t bin = latency / bin_ticks_;

    (void)ctx;
    if (now_.bins[bin < BINS ? bin : BINS - 1u] != UINT16_MAX) {
        now_.bins[bin < BINS ? bin : BINS - 1u]++;      /* a full bin stays full */
    }
    now_.n_lat++;
    if (latency < now_.lat_min) {
        now_.lat_min = latency;
    }
    if (latency > now_.lat_max) {
        now_.lat_max = latency;
    }
    s->verdicts = count;
#if SERVICE_LOOPS
    loops_verdict(k, in_time);
#endif
    if (!in_time) {
#if SERVICE_OBS
        obsx_late(k);
#endif
        /* a pair that lands late shows from the second dump after its own */
        uint32_t crc = 0;

        for (uint32_t i = 0; i < PAST; i++) {
            if (s->past_count[i] == count) {
                crc = s->past_crc[i];
            }
        }
        mark(s, count, crc);
    }
}

static int capture(link_ticks *t)
{
    const int got = capture_(t);

    captures_ += (uint32_t)got;
    return got;
}

#if SERVICE_OBS
/* A set is in hand. Its lateness: how many dumps the last one handed out lies past
   the one that was under way at the strobe, in the slot where that is most, among
   the slots that have had a dump; below zero while every slot's is still to come.
   The core forms the set's epoch while it is less than OBS_HISTORY. */
static void set_lateness(void)
{
    int32_t most = 0;
    int any = 0;

    for (int k = 0; k < N; k++) {
        if (slot_[k].count != 0u) {
            const int32_t late = (int32_t)(slot_[k].count - set_[k].dump_cnt - 1u);

            if (!any || late > most) {
                most = late;
            }
            any = 1;
        }
    }
    if (!any) {
        return;
    }
    if (now_.n_late == 0u || most < now_.late_min) {
        now_.late_min = most;
    }
    if (now_.n_late == 0u || most > now_.late_max) {
        now_.late_max = most;
    }
    now_.n_late++;
    now_.late_sum += most;
}
#endif

/* ---- the traffic beside the dumps ---- */

static int due(link_ticks at)
{
    return (int32_t)(board_now() - at) >= 0;
}

static int set_due(void)
{
    return SERVICE_SET_READ && due(set_due_);
}

/* A stamp is read while the ratio is measured for the first time and during the run, not
   while the slots are programmed; its second half follows its first at once. */
static int stamp_due(void)
{
    return edge_ticks_ && (stamp_half_ || ((phase_ == MEASURE || phase_ == RUN) && due(stamp_due_)));
}

static void read_request(struct link_request *r, uint16_t addr, uint32_t *words, uint32_t n)
{
    r->kind = LINK_REQ_READ;
    r->addr = addr;
    r->words = words;
    r->n = n;
    r->incr = 1;
}

static void write_request(struct link_request *r, uint16_t addr, uint32_t *words, uint32_t n)
{
    r->kind = LINK_REQ_WRITE;
    r->addr = addr;
    r->words = words;
    r->n = n;
    r->incr = 0;
}

/* The program's own request, when one is due: a stamp, or the next step of the setup. */
static struct link_request *own_request(void)
{
    struct link_request *r = &request_;

    if (request_out_) {
        return 0;
    }
    if (stamp_due()) {
        /* the event's number and its sample count, then the number again: an edge that
           lands between the two reads shows in it */
        asked_ = stamp_half_ ? STAMP_AGAIN : STAMP;
        read_request(r, FPGA_EVT_SEQ, stamp_half_ ? stamp_words_ + 3 : stamp_words_, stamp_half_ ? 1u : 3u);
    } else if (phase_ == PROGRAM_SLOT) {
        asked_ = SLOT;
        r->kind = LINK_REQ_SLOT;
        link_slot_begin(&r->slot, (int)slot_next_, &service_slots[slot_next_]);
    } else if (phase_ == READ_START) {
        asked_ = START;
        read_request(r, FPGA_CH(slot_next_, FPGA_CH_START_SAMPLE_LO), words_, 2);
    } else if (phase_ == WRITE_MEAS_PERIOD) {
        /* the strobes begin once every slot runs: a latch has a slot's samples to count */
        asked_ = MEAS_PERIOD;
        words_[0] = SERVICE_MEAS_SAMPLES;
        write_request(r, FPGA_MEAS_PERIOD, words_, 1);
    } else {
        return 0;
    }
    request_out_ = 1;
    return r;
}

struct link_request *service_traffic_next(void)
{
    struct link_request *r = &traffic_;

    if (traffic_out_ || phase_ != RUN || done_) {
        return 0;
    }
    if (set_due()) {
        /* the next one a period after this one is asked for, however long its reading
           takes; after a reading longer than the period, at once */
        set_due_ = board_now() + set_ticks_;
        traffic_asked_ = SET;
        r->kind = LINK_REQ_SET;
        link_set_begin(&r->set, cfg_.slots, set_);
    } else if (SERVICE_BULK) {
#if SERVICE_BULK
        /* input 0's playback memory, which nothing plays: its address, then a block */
        static uint32_t zero;

        traffic_asked_ = BULK;
        if (bulk_data_) {
            write_request(r, FPGA_PB_DATA0, bulk_, BULK_WORDS);
        } else {
            write_request(r, FPGA_PB_ADDR0, &zero, 1);
        }
        bulk_data_ = !bulk_data_;
#endif
    } else {
        return 0;
    }
    traffic_out_ = 1;
    return r;
}

uint32_t service_traffic_wait_ms(uint32_t most)
{
    const uint32_t per_ms = board_transport.ticks_per_ms;
    int32_t left;
    uint32_t ms;

    if (!SERVICE_SET_READ || phase_ != RUN || done_) {
        return most;
    }
    left = (int32_t)(set_due_ - board_now());
    if (left <= 0) {
        return 0;
    }
    ms = ((uint32_t)left + per_ms - 1u) / per_ms;
    return ms < most ? ms : most;
}

void service_traffic_from(struct link_request *(*take)(void), void (*done)(void))
{
    traffic_take_ = take;
    traffic_done_ = done;
}

static struct link_request *next_request(void *ctx)
{
    struct link_request *r;

    (void)ctx;
    if (phase_ == HALT) {
        return 0;
    }
    r = own_request();
    if (!r && phase_ == RUN) {
        r = traffic_take_ ? traffic_take_() : service_traffic_next();
    }
    return r;
}

/* The run ends without seconds: service_second prints the line. */
static void halt(const char *name, uint32_t a, uint32_t b, uint32_t n)
{
    phase_ = HALT;
    halt_name_ = name;
    halt_words_[0] = a;
    halt_words_[1] = b;
    halt_n_ = n;
}

static void stamp_done(int status)
{
    /* during the run a stamp a second, which is the ratio to a part in ten million; before
       it one an edge, so that the first ratio comes with the third: two measurements that
       agree */
    stamp_due_ = board_now() + (phase_ == RUN ? second_ticks_ : edge_ticks_);
    if (status == LINK_OK) {
        stamp_seq_ = stamp_words_[0];
        /* the ratio taken, the one in use, or none once that is too old */
        if (link_ratio_words(&stamp_, stamp_words_, edge_ticks_)) {
            ratio_at_ = board_now();
        }
        service_ratio(stamp_.valid ? stamp_.q32 : 0u);
    }
    if (phase_ != MEASURE) {
        return;
    }
    if (stamp_.valid) {
        phase_ = PROGRAM_SLOT;
    } else if (due(measure_end_)) {
        /* no two stamps: the event input has no edges, or the two clocks' ratio is not
           one this program can use. No slot is programmed. */
        halt("RATIO_FAILED", stamp_seq_, 0, 1);
    }
}

static void request_done(void *ctx, struct link_request *r, int status)
{
    (void)ctx;
    requests_[status == LINK_OK ? 0 : status == LINK_MOVED ? 2 : 1]++;
    if (r == &traffic_) {
        /* each strobe's set once; before the first strobe the latches hold nothing. A
           second prints its first SETS sets and counts the others. */
        if (traffic_asked_ == SET) {
            if (status == LINK_OK && r->set.seq != set_seq_ && r->set.seq != 0u) {
                set_seq_ = r->set.seq;
                if (now_.n_sets < SETS) {
                    now_.set_seq[now_.n_sets] = set_seq_;
                    memcpy(now_.sets[now_.n_sets++], set_, sizeof now_.sets[0]);
                } else {
                    now_.sets_over++;
                }
            }
#if SERVICE_OBS
            /* each strobe once for the chain too, which takes its own set at it */
            if (status == LINK_OK && r->set.seq != obs_seq_ && r->set.seq != 0u) {
                obs_seq_ = r->set.seq;
                set_lateness();
                obsx_strobe();
            }
#endif
        }
        traffic_out_ = 0;
        if (traffic_done_) {
            traffic_done_();
        }
        return;
    }
    request_out_ = 0;
    switch (asked_) {
    case STAMP:
        stamp_half_ = status == LINK_OK;
        if (!stamp_half_) {
            stamp_done(status);
        }
        break;
    case STAMP_AGAIN:
        stamp_half_ = 0;
        stamp_done(status);
        break;
    case SLOT:
        /* a slot that did not come up ends the run */
        if (status == LINK_OK) {
            phase_ = READ_START;
        } else {
            halt("SLOT_FAILED", slot_next_, (uint32_t)status, 2);
        }
        break;
    case START:
        if (status != LINK_OK) {
            break;      /* asked again */
        }
        slot_[slot_next_].start[0] = words_[0];
        slot_[slot_next_].start[1] = words_[1];
        slot_[slot_next_].started = 1;
        if (++slot_next_ < (uint32_t)N) {
            phase_ = PROGRAM_SLOT;
            break;
        }
        phase_ = SERVICE_SET_READ ? WRITE_MEAS_PERIOD : RUN;
        running_ = 1;
        now_.work = 0;      /* the setup's passes are no part of the first second's share */
        second_due_ = board_now() + second_ticks_;
        stamp_due_ = second_due_;
        break;
    case MEAS_PERIOD:
        if (status != LINK_OK) {
            break;      /* asked again: without the period no strobe comes */
        }
        phase_ = RUN;
        set_due_ = board_now();
        break;
    default:
        break;
    }
}

int service_traffic_waiting(void)
{
    return request_out_ || traffic_out_ || phase_ < RUN
        || (phase_ == RUN && (stamp_due() || (!traffic_take_ && (SERVICE_BULK || set_due()))));
}

/* ---- the run ---- */

static void refused(const char *name, uint32_t have)
{
    console_puts("REFUSED ");
    console_puts(name);
    console_putc(' ');
    console_hex(have);
    console_puts("\n");
}

/* 1 when the image has room for the program's slots; else the word that is too small is
   printed. */
static int fits(const struct link_session *s)
{
    if (s->n_channels < (uint32_t)N) {
        refused("N_CHANNELS", s->n_channels);
    } else if (s->n_sums != 8u) {
        refused("N_SUMS", s->n_sums);       /* every slot's data sums are compared */
    } else if (s->n_inputs < 2u) {
        refused("N_INPUTS", s->n_inputs);
    } else if (s->code_len_max < SERVICE_CODE_LEN_MAX) {
        refused("CODE_LEN_MAX", s->code_len_max);
    } else {
        return 1;
    }
    return 0;
}

static void field(const char *name, uint32_t v)
{
    console_puts(name);
    console_hex(v);
}

static void line(const char *name, const uint32_t *v, uint32_t n)
{
    console_puts(name);
    for (uint32_t i = 0; i < n; i++) {
        console_putc(' ');
        console_hex(v[i]);
    }
    console_puts("\n");
}

int service_setup(const struct link_session *s, int (*irq_level)(void), int (*irq_capture)(link_ticks *t),
                  uint32_t ticks_per_edge)
{
    /* input 1 is complex; the event input stamps rising edges */
    static const uint32_t input_fmt = 2u, enable = FPGA_CTRL_ENABLE, evt = FPGA_EVT_ENABLE;
    uint32_t back = 0;
    int status;

    if (!fits(s)) {
        return -1;
    }
    memset(slot_, 0, sizeof slot_);
    memset(&now_, 0, sizeof now_);
    now_.lat_min = UINT32_MAX;
    memset(requests_, 0, sizeof requests_);
    captures_ = work_ = sec_ = set_seq_ = slot_next_ = 0;
    running_ = pending_report_ = done_ = idle_ = request_out_ = traffic_out_ = bulk_data_ = stamp_half_ = 0;
    have_stacks_ = 0;
    memset(&stamp_, 0, sizeof stamp_);
    stamp_seq_ = 0;
    failures_before_ = failures_seen_;
    stamp_.rated = (((uint64_t)board_transport.ticks_per_ms * 1000u) << 32) / SERVICE_SAMPLE_HZ;
    edge_ticks_ = ticks_per_edge;
    ratio_ = 0;
    phase_ = edge_ticks_ ? MEASURE : PROGRAM_SLOT;
    for (uint32_t i = 0; i < 256u; i++) {
        uint32_t c = i;

        for (int bit = 0; bit < 8; bit++) {
            c = (c >> 1) ^ ((c & 1u) ? 0xEDB88320u : 0u);
        }
        crc_table_[i] = c;
    }
#if SERVICE_BULK
    for (uint32_t i = 0; i < BULK_WORDS; i++) {
        bulk_[i] = service_mix(i, 0x51CEu);
    }
#endif
#if SERVICE_LOOPS
    loops_setup();
#endif
    second_ticks_ = ticks(SERVICE_SECOND_US);
    set_ticks_ = ticks(SERVICE_SET_US);
    bin_ticks_ = board_transport.ticks_per_ms / BINS;

    field("SERVICE period ", SERVICE_PERIOD_SAMPLES);
    field(" seconds ", SERVICE_SECONDS);
    field(" set ", SERVICE_SET_READ);
    field(" bulk ", SERVICE_BULK);
    field(" standin ", SERVICE_STANDIN);
    field(" loops ", SERVICE_LOOPS);
    field(" slots ", N);
    field(" build ", s->build_id);
    field(" channels ", s->n_channels);
#if SERVICE_LOOPS
    field(" excerpt ", loops_excerpt_dumps());
#else
    field(" excerpt ", 0);
#endif
    console_puts("\n");
#if SERVICE_OBS
    obs_seq_ = 0;
    status = obsx_setup(N);
    if (status != 0) {
        if (status == OBSX_SLOTS) {
            refused("OBS_SLOTS", N);
        } else if (status == OBSX_INIT) {
            refused("OBS_INIT", 0);
        } else {
            refused("OBS_SLOT", (uint32_t)(status - OBSX_SLOT));
        }
        return -1;
    }
#endif

    capture_ = irq_capture;
    cfg_ = (struct link_service_cfg){
        .slots = N == 32 ? 0xFFFFFFFFu : (1u << (N & 31)) - 1u,
        .handler = {.dump = on_dump, .verdict = on_verdict},
        .margin_samples = 12, .margin_ticks = 4, .margin_ppm = MARGIN_PPM,
        .check_period = ticks(SERVICE_CHECK_US),
        .pass_max = ticks(SERVICE_PASS_US),
        .request_words_max = 64,
        .irq_level = irq_level, .irq_capture = irq_capture ? capture : 0,
        .next_request = next_request, .request_done = request_done,
    };
    link_service_init(&cfg_, s);
    link_service_set_ratio(ratio_);
    /* The samples run before the first slot does, so each slot starts where its own
       enable lands and the slots' periods lie apart. */
    status = link_write(FPGA_INPUT_FMT, &input_fmt, 1, 0);
    if (status == LINK_OK) {
        /* Read back: with a format the core did not take, the slots of input 1 would run
           on samples read as real, every frame in order and no slot marked. */
        status = link_read(FPGA_INPUT_FMT, &back, 1, 0);
        if (status == LINK_OK && back != input_fmt) {
            refused("INPUT_FMT", back);
            return -1;
        }
    }
    if (status == LINK_OK) {
        status = link_write(FPGA_CTRL, &enable, 1, 0);
    }
    if (status == LINK_OK && edge_ticks_) {
        status = link_write(FPGA_EVT_CTRL, &evt, 1, 0);
    }
    if (status != LINK_OK) {
        refused("WRITE", (uint32_t)status);
        return -1;
    }
    stamp_due_ = board_now();
    measure_end_ = stamp_due_ + MEASURE_EDGES * edge_ticks_;
    setup_end_ = stamp_due_ + ticks(SERVICE_SETUP_US);
    return 0;
}

void service_ratio(uint64_t ticks_per_sample_q32)
{
    ratio_ = ticks_per_sample_q32;
    link_service_set_ratio(ratio_);
}

/* The ratio in use ages by the clock and not by the stamps answered: a stamp whose read
   fails, or one that finds no room beside the dumps for seconds, renews nothing and is
   no stamp that clock_ratio.c could count. */
static void ratio_age(link_ticks now)
{
    if (stamp_.valid && now - ratio_at_ >= RATIO_SECONDS * second_ticks_) {
        stamp_.valid = 0;
        stamp_.q32 = 0;
        service_ratio(0u);
    }
}

int service_pass(void)
{
    const link_ticks start = board_now();
    const uint32_t work = work_, frames = link_service_counts()->frames;
    int status;
    link_ticks took;

    ratio_age(start);
    status = link_service_pass();
    took = board_now() - start;
    if (took > now_.pass_max) {
        now_.pass_max = took;
    }
    idle_ = work_ == work && link_service_counts()->frames == frames;
    if (!idle_) {
        now_.work += took;      /* a pass that took a dump or sent a request's frame */
    }
    return status;
}

int service_idle(void)
{
    return idle_;
}

int service_running(void)
{
    return running_;
}

int service_second(void)
{
    struct report *r = &shown_;
    struct link_counters c = {0, 0, 0, 0};
    uint32_t behind;

    if (phase_ < RUN && !done_ && due(setup_end_)) {
        /* the dumps of the slots that run leave the next slot's programming no room, or
           the link gives the requests no answer */
        halt("SETUP_FAILED", (uint32_t)phase_, slot_next_, 2);
    }
#if SERVICE_OBS
    if (phase_ != HALT && !done_ && obsx_refused()) {
        halt("SET_FAILED", (uint32_t)obsx_refused() - 1u, 0, 1);
    }
#endif
    if (phase_ == HALT && !done_) {
        if (pending_report_) {
            return 0;       /* the text's turn is the printer's: the line waits for it */
        }
        /* no run: SLOT_FAILED with the slot and what its programming returned,
           RATIO_FAILED with the event number last read, or SETUP_FAILED with where the
           setup was (1: programming a slot) and the slot it had come to. Or a run cut:
           SET_FAILED with the set of the excerpt that the chain's core refused. */
        line(halt_name_, halt_words_, halt_n_);
        done_ = 1;
        return 0;
    }
    if (!running_ || done_ || pending_report_ || (int32_t)(board_now() - second_due_) < 0) {
        return 0;
    }
    /* A report that comes two seconds late or more takes the number of the second it ends
       in: the numbers between are not printed and its figures are of all those seconds.
       So the lag never grows toward half the timer's turn, where a second that is due
       would read as not due. A report less late than that is followed by the next at
       once. */
    behind = (board_now() - second_due_) / second_ticks_;
    if (behind >= 2u) {
        if (behind > (uint32_t)SERVICE_SECONDS - 1u - sec_) {
            behind = (uint32_t)SERVICE_SECONDS - 1u - sec_;
        }
        sec_ += behind;
        second_due_ += behind * second_ticks_;
    }
    second_due_ += second_ticks_;
    r->sec = ++sec_;
    r->last = sec_ == (uint32_t)SERVICE_SECONDS;
    if (r->last) {
        /* the commits since the last check of the link counters have no verdict yet, and
           no pass comes to tell one: a mark among them belongs in this report */
        (void)link_service_check();
    }
    for (int k = 0; k < N; k++) {
        struct slot *s = &slot_[k];

        r->slot[k].count = s->count;
        r->slot[k].crc = s->crc;
        r->slot[k].gaps = s->gaps;
        r->slot[k].marks = s->marks;
        /* A mark is printed once no older commit can still be judged late and move it
           back; the run's end prints what stands. */
        r->slot[k].mark = s->marked && !s->mark_out && (s->mark_count <= s->verdicts || r->last);
        if (r->slot[k].mark) {
            s->mark_out = 1;
            r->slot[k].mark_count = s->mark_count;
            r->slot[k].mark_crc = s->mark_crc;
        }
        r->slot[k].start_new = s->started && !s->start_out;
        s->start_out = s->started;
        r->slot[k].start[0] = s->start[0];
        r->slot[k].start[1] = s->start[1];
    }
    r->f = now_;
#if SERVICE_LOOPS
    loops_second(&r->loops);
#endif
#if SERVICE_OBS
    obsx_second(&r->obs);
#endif
    r->link = r->busy = now_.work;
    memset(&now_, 0, sizeof now_);
    now_.lat_min = UINT32_MAX;
    /* the link's counters as the two words the FPGA keeps them in; all ones for a read
       that failed, which no run can hold with */
    if (link_counters(&c) == LINK_OK) {
        r->status = c.rejected | ((uint32_t)c.overruns << FPGA_LINK_STATUS_OVERRUN_SHIFT)
                  | ((uint32_t)c.underruns << FPGA_LINK_STATUS_UNDERRUN_SHIFT);
        r->status2 = c.write_lost;
    } else {
        r->status = r->status2 = 0xFFFFFFFFu;
    }
    failures_seen_ = link_read_failures();
    r->read_failures = failures_seen_ - failures_before_;
    r->counts = *link_service_counts();
    r->captures = captures_;
    r->ratio = ratio_;
    memcpy(r->requests, requests_, sizeof r->requests);
    pending_report_ = 1;
    return 1;
}

/* The upper edge of the histogram bin that holds the num/den quantile of the second's
   latencies, in ticks, and no more than the longest. The last bin has no upper edge: for
   a quantile in it the longest is given. */
static uint32_t quantile(const struct figures *f, uint32_t num, uint32_t den)
{
    const uint32_t want = (uint32_t)(((uint64_t)f->n_lat * num + den - 1u) / den);
    uint32_t seen = 0;

    for (uint32_t bin = 0; bin + 1u < BINS; bin++) {
        seen += f->bins[bin];
        if (seen >= want && (bin + 1u) * bin_ticks_ < f->lat_max) {
            return (bin + 1u) * bin_ticks_;
        }
    }
    return f->lat_max;
}

void service_print(void)
{
    const struct report *r = &shown_;
    const struct figures *f = &r->f;

    if (!pending_report_) {
        return;
    }
    for (uint32_t k = 0; k < (uint32_t)N; k++) {
        if (r->slot[k].start_new) {
            const uint32_t v[5] = {k, r->slot[k].start[0], r->slot[k].start[1],
                                   service_slots[k].code_len, service_slots[k].input};
            line("C", v, 5);
        }
        if (r->slot[k].mark) {
            const uint32_t v[3] = {k, r->slot[k].mark_count, r->slot[k].mark_crc};
            line("K", v, 3);
        }
    }
    for (uint32_t k = 0; k < (uint32_t)N; k++) {
        const uint32_t v[6] = {r->sec, k, r->slot[k].count, r->slot[k].crc, r->slot[k].gaps, r->slot[k].marks};
        line("S", v, 6);
    }
    for (uint32_t i = 0; i < f->n_sets; i++) {
        for (uint32_t k = 0; k < (uint32_t)N; k++) {
            const struct link_meas *m = &f->sets[i][k];
            const uint32_t v[9] = {r->sec, f->set_seq[i], k, m->code_frac, m->code_chip, m->carr_phase,
                                   m->dump_cnt, (uint32_t)m->sample, (uint32_t)(m->sample >> 32)};
            line("M", v, 9);
        }
    }
    field("T ", r->sec);
    field(" lat ", f->n_lat ? f->lat_min : 0u);
    field(" ", quantile(f, 1, 2));
    field(" ", quantile(f, 99, 100));
    field(" ", f->lat_max);
    field(" pass ", f->pass_max);
    /* thousandths of the second: the link's owner, and everything but idling */
    field(" link ", (uint32_t)((uint64_t)r->link * 1000u / second_ticks_));
    field(" busy ", (uint32_t)((uint64_t)r->busy * 1000u / second_ticks_));
    field(" standin ", f->standin);
    field(" over ", r->counts.overloads);
    field(" tpms ", board_transport.ticks_per_ms);
    field(" unprinted ", f->sets_over);         /* sets read past the SETS printed above */
    console_puts("\n");
    {
        const uint32_t l[10] = {r->sec, r->status, r->status2, r->read_failures, r->counts.repeats,
                                r->counts.torn, r->counts.seen, r->captures,
                                (uint32_t)(r->ratio >> 32), (uint32_t)r->ratio};
        const uint32_t q[4] = {r->sec, r->requests[0], r->requests[1], r->requests[2]};
        line("L", l, 10);
        line("Q", q, 4);
    }
#if SERVICE_LOOPS
    {
        const struct loops_report *x = &r->loops;
        const uint32_t v[9] = {r->sec, x->ticks, x->longest, x->updates, x->checked, x->differences,
                               x->restarts, x->no_power, x->events};

        /* a slot's first update whose words were not its excerpt's: the slot, its dump's
           count, the excerpt's dump, the loop's two words and the excerpt's */
        for (uint32_t k = 0; k < (uint32_t)N; k++) {
            if (x->differing & (1u << k)) {
                const struct loops_difference *d = &x->first[k];
                const uint32_t w[7] = {k, d->count, d->dump, d->carr_step, d->code_step,
                                       d->excerpt_carr, d->excerpt_code};
                line("W", w, 7);
            }
        }
        /* the second's time in the loops' updates and its longest update, in ticks, and
           its updates; since the setup the updates compared, the differences, the
           excerpts started over, the most windows without power; what the loops were told
           in the second */
        line("X", v, 9);
    }
#endif
#if SERVICE_OBS
    {
        const struct obsx_report *o = &r->obs;
        /* since the setup: the excerpt's dumps and sets given to the chain, its epochs
           and those with a fix, the records queued and those the console had no room
           for, the excerpts started over, the lost dumps told and the results given
           with a late commit's flag */
        const uint32_t v[10] = {r->sec, o->dumps, o->sets, o->epochs, o->fixes, o->records,
                                o->dropped, o->restarts, o->lost, o->late};
        /* and of a dump's decode, a dump's slot rules, an epoch and a fix: the ticks in
           all, the count and the longest one's ticks */
        const struct obsx_times *t[4] = {&o->decode, &o->rules, &o->epoch, &o->fix};
        uint32_t w[13] = {r->sec};
        /* the second's real sets: how many, and of their lateness in dumps the sum,
           the least and the most */
        const uint32_t s[5] = {r->sec, f->n_late, (uint32_t)f->late_sum, (uint32_t)f->late_min,
                               (uint32_t)f->late_max};

        for (int i = 0; i < 4; i++) {
            w[1 + 3 * i] = t[i]->ticks;
            w[2 + 3 * i] = t[i]->n;
            w[3 + 3 * i] = t[i]->longest;
        }
        line("O", v, 10);
        line("OT", w, 13);
        line("OS", s, 5);
    }
#endif
    if (r->last) {
        if (have_stacks_) {
            line("H", stacks_, SERVICE_STACKS);
        }
        line("END", &r->sec, 1);
        done_ = 1;
    }
    pending_report_ = 0;
}

void service_shares(link_ticks link, link_ticks busy)
{
    shown_.link = link;
    shown_.busy = busy;
}

void service_stacks(const uint32_t free_words[SERVICE_STACKS])
{
    memcpy(stacks_, free_words, sizeof stacks_);
    have_stacks_ = 1;
}

int service_reporting(void)
{
    return pending_report_;
}

int service_done(void)
{
    return done_;
}
