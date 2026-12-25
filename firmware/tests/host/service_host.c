/* The service program on the host without a link: this file stands in for the board (a
   clock the test moves, a console kept as text) and for the link's calls the program
   makes, every one of which succeeds. The service's configuration is kept for the test,
   which hands the program its dumps and verdicts itself. */
#include <string.h>

#include "board.h"
#include "clock_ratio.h"
#include "fpga_service.h"

const uint32_t service_host_sizeof_link_service_cfg = sizeof(struct link_service_cfg);
const uint32_t service_host_sizeof_link_session = sizeof(struct link_session);

/* the clock: it moves by `step_` each time it is read, and when the test says */
static link_ticks now_, step_;

void service_host_clock(link_ticks step);
void service_host_advance(link_ticks ticks);
const char *service_host_console(void);
const struct link_service_cfg *service_host_cfg(void);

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
static uint32_t n_text_;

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

static const struct link_service_cfg *cfg_;
static struct link_service_counts counts_;

void link_service_init(const struct link_service_cfg *cfg, const struct link_session *session)
{
    (void)session;
    cfg_ = cfg;
}

const struct link_service_cfg *service_host_cfg(void)
{
    return cfg_;
}

void link_service_set_ratio(uint64_t ticks_per_sample_q32)
{
    (void)ticks_per_sample_q32;
}

int link_write(uint16_t addr, const uint32_t *words, uint32_t n, int incr)
{
    (void)addr;
    (void)words;
    (void)n;
    (void)incr;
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
    (void)j;
    (void)mask;
    (void)out;
}

int link_service_pass(void)
{
    return LINK_OK;
}

int link_counters(struct link_counters *out)
{
    memset(out, 0, sizeof *out);
    return LINK_OK;
}

uint32_t link_read_failures(void)
{
    return 0;
}

const struct link_service_counts *link_service_counts(void)
{
    return &counts_;
}
