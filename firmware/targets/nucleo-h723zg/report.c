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
