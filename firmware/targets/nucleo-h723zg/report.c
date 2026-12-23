#include "board.h"
#include "report.h"

static uint32_t failures_;

void report_failure(const char *what, uint32_t addr, int status)
{
    console_puts(what);
    console_putc(' ');
    console_hex(addr);
    console_putc(' ');
    console_hex((uint32_t)status);
    console_puts("\n");
    failures_++;
}

uint32_t report_failures(void)
{
    return failures_;
}

static void value(const char *name, uint32_t v)
{
    console_puts(name);
    console_putc(' ');
    console_hex(v);
    console_puts("\n");
}

int open_session(struct link_session *s)
{
    int status = link_open(s);

    if (status != LINK_OK) {
        value("OPEN_FAILED", (uint32_t)status);
        failures_++;
        return 0;
    }
    value("SESSION", s->number);
    value("N_CHANNELS", s->n_channels);
    value("N_SUMS", s->n_sums);
    value("N_INPUTS", s->n_inputs);
    value("CODE_LEN_MAX", s->code_len_max);
    value("BUILD_ID", s->build_id);
    return 1;
}

uint32_t rd(uint16_t addr)
{
    uint32_t v = 0;
    int status = link_read(addr, &v, 1, 0);

    if (status != LINK_OK) {
        report_failure("READ_FAILED", addr, status);
    }
    return v;
}

void wrn(uint16_t addr, const uint32_t *words, uint32_t n)
{
    int status = link_write(addr, words, n, 0);

    if (status != LINK_OK) {
        report_failure("WRITE_FAILED", addr, status);
    }
}

void wr(uint16_t addr, uint32_t v)
{
    wrn(addr, &v, 1);
}

void counter_words(uint32_t *status, uint32_t *status2)
{
    struct link_counters c = {0, 0, 0, 0};
    int result = link_counters(&c);

    if (result != LINK_OK) {
        report_failure("READ_FAILED", FPGA_LINK_STATUS, result);
    }
    *status = c.rejected | ((uint32_t)c.overruns << FPGA_LINK_STATUS_OVERRUN_SHIFT)
            | ((uint32_t)c.underruns << FPGA_LINK_STATUS_UNDERRUN_SHIFT);
    *status2 = c.write_lost;
}
