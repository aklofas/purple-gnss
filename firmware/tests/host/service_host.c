/* The service program on the host without a link: this file stands in for the board (a
   clock the test moves, a console kept as it was written) and for the link's calls the
   program makes, every one of which succeeds. The service's configuration is kept for the
   test, which hands the program its dumps and verdicts itself. */
#include <string.h>

#include "board.h"
#include "clock_ratio.h"
#include "fpga_service.h"
#include "service_obs.h"

#ifndef SERVICE_OBS
#define SERVICE_OBS 0
#endif

const uint32_t service_host_sizeof_link_service_cfg = sizeof(struct link_service_cfg);
const uint32_t service_host_sizeof_link_session = sizeof(struct link_session);

/* the clock: it moves by `step_` each time it is read, and when the test says */
static link_ticks now_, step_;

void service_host_clock(link_ticks step);
void service_host_advance(link_ticks ticks);
const char *service_host_console(void);
const char *service_host_capture(uint32_t *n);
void service_host_frame_room(uint32_t bytes);
void service_host_dumps(uint32_t slots, uint32_t first, uint32_t n, uint32_t strobe_every);
const struct link_service_cfg *service_host_cfg(void);
uint64_t service_host_ratio(void);
void service_host_waits(int k, uint32_t count);
void service_host_level(uint16_t addr, int write_status, int read_status, int taken);
void service_host_read_failures(uint32_t n);
void service_host_pass(int take, uint32_t frames, link_ticks ticks, uint32_t dump);
struct link_request *service_host_taken(void);

void service_host_clock(link_ticks step)
{
    step_ = step;
}

void service_host_advance(link_ticks ticks)
{
    now_ += ticks;
}

link_ticks board_now(void)
{
    now_ += step_;
    return now_;
}

const struct link_transport board_transport = {.now = board_now, .ticks_per_ms = 1000u};

static char text_[1u << 18];
static uint32_t n_text_, frame_room_ = sizeof text_;

void console_putc(char c)
{
    if (n_text_ + 1u < sizeof text_) {
        text_[n_text_++] = c;
    }
}

void console_puts(const char *s)
{
    while (*s) {
        console_putc(*s++);
    }
}

void console_hex(uint32_t v)
{
    console_puts("0x");
    for (int shift = 28; shift >= 0; shift -= 4) {
        console_putc("0123456789ABCDEF"[(v >> shift) & 0xFu]);
    }
}

/* What the program printed since the last call. */
const char *service_host_console(void)
{
    text_[n_text_] = 0;
    n_text_ = 0;
    return text_;
}

/* The same with its length, for a console that holds frames. */
const char *service_host_capture(uint32_t *n)
{
    *n = n_text_;
    return service_host_console();
}

/* The bytes of frames the console still has room for. */
void service_host_frame_room(uint32_t bytes)
{
    frame_room_ = bytes;
}

int console_frame(const uint8_t *frame, size_t n)
{
    if (n > frame_room_ || n_text_ + n >= sizeof text_) {
        return 0;
    }
    frame_room_ -= (uint32_t)n;
    memcpy(text_ + n_text_, frame, n);
    n_text_ += (uint32_t)n;
    return 1;
}

static const struct link_service_cfg *cfg_;
static struct link_service_counts counts_;

int link_service_init(const struct link_service_cfg *cfg, const struct link_session *session)
{
    (void)session;
    cfg_ = cfg;
    return LINK_OK;
}

const struct link_service_cfg *service_host_cfg(void)
{
    return cfg_;
}

/* Hand the program the dumps `first` to `first + n - 1` of every slot of the mask, count
   by count as a pass would, each with sums of its own. With the chain a strobe is told
   after every `strobe_every` counts (0: none), and what the chain then owes is done before
   the next dump. */
void service_host_dumps(uint32_t slots, uint32_t first, uint32_t n, uint32_t strobe_every)
{
    (void)strobe_every;
    for (uint32_t count = first; count != first + n; count++) {
        for (uint32_t k = 0; k < FPGA_N_SLOTS; k++) {
            struct link_dump d = {.count = count};
            uint32_t carr, code, period;

            if (!(slots >> k & 1u)) {
                continue;
            }
            for (int i = 0; i < 8; i++) {
                d.sums[i] = (int32_t)(((k + 1u) << 20) + ((count & 0xFFFFu) << 4) + (uint32_t)i);
            }
            cfg_->handler.dump(cfg_->handler.ctx, (int)k, &d, 0, &carr, &code, &period);
#if SERVICE_OBS
            (void)obsx_work();
#endif
        }
#if SERVICE_OBS
        if (strobe_every && (count - first + 1u) % strobe_every == 0u) {
            obsx_strobe();
            (void)obsx_work();
        }
#endif
    }
}

static uint64_t ratio_;

void link_service_set_ratio(uint64_t ticks_per_sample_q32)
{
    ratio_ = ticks_per_sample_q32;
}

/* The ratio the program gave the service last. */
uint64_t service_host_ratio(void)
{
    return ratio_;
}

/* A commit that waits for its check: the next link_service_check tells it, as not shown. */
static int waits_k_ = -1;
static uint32_t waits_count_;

void service_host_waits(int k, uint32_t count)
{
    waits_k_ = k;
    waits_count_ = count;
}

int link_service_check(void)
{
    if (waits_k_ >= 0) {
        cfg_->handler.verdict(cfg_->handler.ctx, waits_k_, waits_count_, 0, 10);
        waits_k_ = -1;
    }
    return LINK_OK;
}

/* The setup's level writes: one address can be made to answer its write or its read with
   a status, or to take no write (the frame goes out, and the core holds its reset value). */
static uint16_t odd_addr_;
static int odd_write_, odd_read_, odd_taken_ = 1;
static uint32_t input_fmt_;

void service_host_level(uint16_t addr, int write_status, int read_status, int taken)
{
    odd_addr_ = addr;
    odd_write_ = write_status;
    odd_read_ = read_status;
    odd_taken_ = taken;
}

int link_write(uint16_t addr, const uint32_t *words, uint32_t n, int incr)
{
    (void)n;
    (void)incr;
    if (addr == odd_addr_ && odd_write_ != LINK_OK) {
        return odd_write_;
    }
    if (addr == FPGA_INPUT_FMT) {
        input_fmt_ = addr == odd_addr_ && !odd_taken_ ? 0u : words[0];
    }
    return LINK_OK;
}

int link_read(uint16_t addr, uint32_t *words, uint32_t n, int incr)
{
    (void)n;
    (void)incr;
    if (addr == odd_addr_ && odd_read_ != LINK_OK) {
        return odd_read_;
    }
    words[0] = addr == FPGA_INPUT_FMT ? input_fmt_ : 0u;
    return LINK_OK;
}

void link_slot_begin(struct link_slot_job *j, int k, const struct link_slot_cfg *cfg)
{
    (void)j;
    (void)k;
    (void)cfg;
}

void link_set_begin(struct link_set_job *j, uint32_t mask, struct link_meas *out)
{
    /* a test answers the request: it fills the set where the link would */
    j->mask = mask;
    j->out = out;
}

/* What the next pass does, as a pass of the link's can: take a request, which is kept for
   the test to answer; send frames of a request; take slot 0's dump `dump` (0: none). And
   the ticks it takes. */
static int pass_take_;
static uint32_t pass_frames_, pass_dump_;
static link_ticks pass_ticks_;
static struct link_request *taken_;

void service_host_pass(int take, uint32_t frames, link_ticks ticks, uint32_t dump)
{
    pass_take_ = take;
    pass_frames_ = frames;
    pass_ticks_ = ticks;
    pass_dump_ = dump;
}

/* The request the last pass that took one was given. */
struct link_request *service_host_taken(void)
{
    return taken_;
}

int link_service_pass(void)
{
    if (pass_take_) {
        taken_ = cfg_->next_request(cfg_->request_ctx);
    }
    counts_.frames += pass_frames_;
    if (pass_dump_) {
        service_host_dumps(1u, pass_dump_, 1, 0);
    }
    now_ += pass_ticks_;
    pass_take_ = 0;
    pass_frames_ = pass_dump_ = 0;
    pass_ticks_ = 0;
    return LINK_OK;
}

static int counters_status_;

/* how the reads of the link's counters end from now on */
void service_host_counters(int status)
{
    counters_status_ = status;
}

int link_counters(struct link_counters *out)
{
    memset(out, 0, sizeof *out);
    return counters_status_;
}

static uint32_t read_failures_;

/* What the link's count of failed read frames stands at. */
void service_host_read_failures(uint32_t n)
{
    read_failures_ = n;
}

uint32_t link_read_failures(void)
{
    return read_failures_;
}

const struct link_service_counts *link_service_counts(void)
{
    return &counts_;
}
