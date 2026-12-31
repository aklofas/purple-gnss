/* The link's calls of the board-test programs on the host, without a link: registers that
   keep what was written, slots that give three dumps each, and failures a test asks for
   by the environment, which no simulated core gives:
     BENCH_RAW_READ  the status of every raw read frame (link_diag_raw)
     BENCH_EIGHT     the status of link_diag_read_frame
     BENCH_TAKE      the statuses of the first calls of link_take_dump, with commas
   With board_cosim.c for the board, a program runs one pass and ends. */
#include <stdlib.h>
#include <string.h>

#include "fpga_link_diag.h"
#include "fpga_service.h"

#define DUMPS 3u

const struct link_config LINK_CONFIG_DEFAULT;

static uint32_t regs_[0x10000];
static uint32_t left_[FPGA_N_SLOTS], count_[FPGA_N_SLOTS];

static int asked(const char *name)
{
    const char *value = getenv(name);

    return value ? atoi(value) : LINK_OK;
}

int link_init(const struct link_transport *t, uint8_t *frame, int quad, const struct link_config *c)
{
    (void)t;
    (void)frame;
    (void)quad;
    (void)c;
    return LINK_OK;
}

int link_open(struct link_session *s)
{
    memset(s, 0, sizeof *s);
    s->number = 1;
    s->n_channels = 2;
    s->n_sums = 8;
    s->n_inputs = 2;
    s->code_len_max = 10230;
    return LINK_OK;
}

int link_session_over(void)
{
    return 0;
}

int link_read(uint16_t addr, uint32_t *words, uint32_t n, int incr)
{
    for (uint32_t i = 0; i < n; i++) {
        words[i] = regs_[(uint16_t)(addr + (incr ? i : 0u))];
    }
    if (addr == FPGA_DUMP_PENDING) {
        words[0] = 0;
        for (uint32_t k = 0; k < FPGA_N_SLOTS; k++) {
            words[0] |= (uint32_t)(left_[k] != 0u) << k;
        }
    } else if (addr == FPGA_STATUS) {
        words[0] = FPGA_STATUS_PB_DONE;
    }
    return LINK_OK;
}

int link_write(uint16_t addr, const uint32_t *words, uint32_t n, int incr)
{
    for (uint32_t i = 0; i < n; i++) {
        regs_[(uint16_t)(addr + (incr ? i : 0u))] = words[i];
    }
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

uint16_t link_crc16(uint16_t crc, const uint8_t *bytes, uint32_t n)
{
    (void)bytes;
    (void)n;
    return crc;
}

int link_diag_header(uint8_t head[5], uint8_t cmd, uint16_t addr, uint32_t n)
{
    head[0] = cmd;
    head[1] = (uint8_t)(addr >> 8);
    head[2] = (uint8_t)addr;
    head[3] = (uint8_t)n;
    head[4] = 0;
    return LINK_OK;
}

/* a read that fails writes no byte, as the link's */
int link_diag_raw(const uint8_t head[5], uint8_t *data, uint32_t n_bytes, int write)
{
    const int status = write ? LINK_OK : asked("BENCH_RAW_READ");

    (void)head;
    if (!write && status == LINK_OK) {
        memset(data, 0, n_bytes);
    }
    return status;
}

int link_diag_read_frame(uint16_t addr, uint32_t *words, uint32_t n, int incr)
{
    const int status = asked("BENCH_EIGHT");

    return status == LINK_OK ? link_read(addr, words, n, incr) : status;
}

void link_service_reset(const struct link_session *s)
{
    (void)s;
}

int link_slot_program(int k, const struct link_slot_cfg *cfg)
{
    (void)cfg;
    left_[k] = DUMPS;
    count_[k] = 0;
    return LINK_OK;
}

int link_take_dump(int k, struct link_dump *d, uint32_t *lost)
{
    static const char *script;
    int status = LINK_OK;

    if (!script) {
        script = getenv("BENCH_TAKE") ? getenv("BENCH_TAKE") : "";
    }
    if (*script) {
        char *end;

        status = (int)strtol(script, &end, 10);
        script = *end == ',' ? end + 1 : end;
    }
    if (status != LINK_OK && status != LINK_GAP) {
        return status;
    }
    memset(d, 0, sizeof *d);
    d->count = ++count_[k];
    *lost = status == LINK_GAP ? 1u : 0u;
    left_[k]--;
    return status;
}
