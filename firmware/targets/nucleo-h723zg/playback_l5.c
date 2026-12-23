/*
 * NUCLEO-H723ZG two-band playback program for an image with register map 0x0500, two sample
 * inputs, 10,230 chips of code memory and the data code (every image but one built `ca`),
 * with the data of gen_data_l5.py (build/data_l5.h, or build/data_e5a.h in a build with
 * PILOT=e5a): one playback stream per input, a C/A
 * channel on input 0 (2-bit real samples, code length 1,023) and a pilot channel on input 1
 * (1-bit I/Q samples, code length 10,230, a 34-bit code step), both in one run.
 * check_l5.py compares a pass with the model.
 *
 * Each pass checks ID and VERSION and what the image is, then runs the two channels on the
 * first and the last slot and again with the slots swapped (an image with one channel runs
 * each signal alone on slot 0). A run loads both codes of each channel and both streams,
 * starts playback, services every dump as it lands (one burst of N_SUMS + 2 words and the
 * acknowledgment by count) and prints the dumps, the end counters, LINK_STATUS,
 * LINK_STATUS2 and the read frames that failed their check.
 * A pass names the program and its make options first (OPTIONS), then the signals its data is
 * for (PILOT_SIGNAL, PILOT_PRN, CA_PRN), and ends with the read frames that failed in all of
 * it, the reads before the first run included (PASS_READ_FAILURES).
 * Lanes and clock come from the make command line. Wiring and console as in id.c.
 */
#include "link.h"
#ifndef PILOT_DATA_H
#define PILOT_DATA_H "data_l5.h"
#endif
#include PILOT_DATA_H

#define MAX_DUMPS 16u
#define MAX_POLLS 100000u   /* playback lasts about 2 ms; this is seconds */
#define NONE 0xFFFFFFFFu    /* no channel for this signal in this run */

static uint32_t rd(uint16_t addr)
{
    return link_read1(addr);
}

static void wr(uint16_t addr, uint32_t v)
{
    link_write1(addr, v);
}

static void label(uint32_t k, const char *name)
{
    static const char digits[] = "0123456789";
    puts_("ch ");
    if (k >= 10) {
        putc_(digits[k / 10]);
    }
    putc_(digits[k % 10]);
    putc_(' ');
    puts_(name);
    putc_(' ');
}

static void show(uint32_t k, const char *name, uint32_t v)
{
    label(k, name);
    puthex(v);
    puts_("\n");
}

struct setup {
    uint32_t input, code_len;
    const uint32_t *code, *data;
    uint32_t n_code, n_data;
    uint32_t carr_step, code_step_hi, code_step, code_frac, code_chip;
};

static const struct setup ca_setup = {
    0, CA_CODE_LEN_CHIPS,
    ca_code_words, ca_data_words,
    sizeof ca_code_words / sizeof ca_code_words[0], sizeof ca_data_words / sizeof ca_data_words[0],
    CA_CARR_STEP_WORD, 0, CA_CODE_STEP_WORD, CA_CODE_FRAC_WORD, CA_CODE_CHIP_WORD,
};

static const struct setup pilot_setup = {
    1, PILOT_CODE_LEN_CHIPS,
    pilot_words, data_words,
    sizeof pilot_words / sizeof pilot_words[0], sizeof data_words / sizeof data_words[0],
    CARR_STEP_WORD, CODE_STEP_HI_WORD, CODE_STEP_WORD, CODE_FRAC_WORD, CODE_CHIP_WORD,
};

static void load_channel(uint32_t k, const struct setup *s)
{
    show(k, "INPUT", s->input);
    wr(FPGA_CH(k, FPGA_CH_CODE_LEN), s->code_len);         /* first: a length write zeroes the code phase */
    show(k, "CH_CODE_LEN", rd(FPGA_CH(k, FPGA_CH_CODE_LEN)));
    wr(FPGA_CH(k, FPGA_CODE_WR_ADDR), 0);
    link_write(FPGA_CH(k, FPGA_CODE_WR_DATA), s->code, s->n_code, 0);
    show(k, "CODE_WR_ADDR", rd(FPGA_CH(k, FPGA_CODE_WR_ADDR)));
    wr(FPGA_CH(k, FPGA_CODE_WR_ADDR), FPGA_CODE_WR_DATA_CODE);
    link_write(FPGA_CH(k, FPGA_CODE_WR_DATA), s->data, s->n_data, 0);
    show(k, "CODE_WR_ADDR_DATA", rd(FPGA_CH(k, FPGA_CODE_WR_ADDR)));

    wr(FPGA_CH(k, FPGA_CARR_STEP), s->carr_step);
    wr(FPGA_CH(k, FPGA_CODE_STEP_HI), s->code_step_hi);
    wr(FPGA_CH(k, FPGA_CODE_STEP), s->code_step);       /* commits the three step words */
    wr(FPGA_CH(k, FPGA_CARR_PHASE), 0);
    wr(FPGA_CH(k, FPGA_CODE_PHASE_FRAC), s->code_frac);
    wr(FPGA_CH(k, FPGA_CODE_CHIP), s->code_chip);
    wr(FPGA_CH(k, FPGA_CH_CTRL), FPGA_CH_CTRL_WORD(1, s->input, 0));
}

/* One run: the C/A channel on slot k_ca, the pilot channel on slot k_pilot (NONE: not run). */
static void run(uint32_t k_ca, uint32_t k_pilot, uint32_t n_sums)
{
    static struct dump dumps[2][MAX_DUMPS];
    const uint32_t slot[2] = {k_ca, k_pilot};
    uint32_t n[2] = {0, 0}, dropped[2] = {0, 0}, last[2] = {0, 0};
    uint32_t polls = 0, pending, status = 0, mask = 0;
    uint32_t failures = link_read_failures();

    puts_("run\n");
    wr(FPGA_CTRL, FPGA_CTRL_RESET);                     /* counters and registers; the RAMs keep */

    wr(FPGA_PB_ADDR(0), 0);
    link_write(FPGA_PB_DATA(0), sample_words0, sizeof sample_words0 / sizeof sample_words0[0], 0);
    puts_("PB_ADDR0 ");
    puthex(rd(FPGA_PB_ADDR(0)));
    wr(FPGA_PB_ADDR(1), 0);
    link_write(FPGA_PB_DATA(1), sample_words1, sizeof sample_words1 / sizeof sample_words1[0], 0);
    puts_("\nPB_ADDR1 ");
    puthex(rd(FPGA_PB_ADDR(1)));
    puts_("\n");
    wr(FPGA_INPUT_FMT, 2);                         /* input 0 real, input 1 complex */

    if (k_ca != NONE) {
        load_channel(k_ca, &ca_setup);
        mask |= 1u << k_ca;
    }
    if (k_pilot != NONE) {
        load_channel(k_pilot, &pilot_setup);
        mask |= 1u << k_pilot;
    }
    wr(FPGA_CTRL, FPGA_CTRL_ENABLE | FPGA_CTRL_SOURCE_PLAYBACK);
    wr(FPGA_PLAYBACK_LEN, N_SAMPLES);
    wr(FPGA_PLAYBACK_CTRL, 1);                     /* both streams run from this write */

    /* Nothing is printed until playback is done: a console line outlasts many dumps. */
    for (;;) {
        pending = rd(FPGA_DUMP_PENDING) & mask;
        for (uint32_t i = 0; i < 2; i++) {
            /* a torn read, or a dump that landed after the burst, leaves the bit set: the
               next round reads again */
            struct dump d;
            int result;
            if (slot[i] == NONE || !(pending & (1u << slot[i]))) {
                continue;
            }
            result = link_read_dump((int)slot[i], n_sums, last[i], &d);
            if (result == LINK_DUMP_BAD_SUMS) {
                show(slot[i], "BAD_N_SUMS", n_sums);
                return;
            }
            if (result == LINK_DUMP_OK) {
                last[i] = d.count;
                if (n[i] < MAX_DUMPS) {
                    dumps[i][n[i]++] = d;
                } else {
                    dropped[i]++;
                }
            }
        }
        status = rd(FPGA_STATUS);
        if ((status & FPGA_STATUS_PB_DONE) && !pending && !(rd(FPGA_DUMP_PENDING) & mask)) {
            break;
        }
        if (++polls == MAX_POLLS) {
            puts_("TIMEOUT_PENDING ");
            puthex(pending);
            puts_("\n");
            break;
        }
    }

    for (uint32_t i = 0; i < 2; i++) {
        uint32_t k = slot[i];
        if (k == NONE) {
            continue;
        }
        for (uint32_t j = 0; j < n[i]; j++) {
            const struct dump *d = &dumps[i][j];
            const int32_t sums[8] = {d->ie, d->qe, d->ip, d->qp, d->il, d->ql, d->ipd, d->qpd};
            label(k, "dump");
            puthex(d->count);
            for (uint32_t m = 0; m < n_sums; m++) {
                putc_(' ');
                puthex((uint32_t)sums[m]);
            }
            puts_("\n");
        }
        show(k, "DUMPS_DROPPED", dropped[i]);
        show(k, "DUMP_MISSED", rd(FPGA_CH(k, FPGA_DUMP_MISSED)));
    }
    puts_("SAMPLE_CNT_LO ");
    puthex(rd(FPGA_SAMPLE_CNT_LO));
    puts_("\nSTATUS ");
    puthex(status);
    puts_("\nPOLLS ");
    puthex(polls);
    puts_("\nLINK_STATUS ");
    puthex(link_status());
    puts_("\nLINK_STATUS2 ");
    puthex(link_status2());
    puts_("\nREAD_FAILURES ");
    puthex(link_read_failures() - failures);
    puts_("\nend run\n");
}

int main(void)
{
    uart_init();
    led_init();
    ospi_init();
    link_init(ospi_xfer, LINK_QUAD);
    link_banner("nucleo-evn-playback-l5");

    uint32_t pass = 0;
    for (;;) {
        uint32_t id, version, n_channels, n_sums, code_len_max, n_inputs;
        uint32_t failures = link_read_failures();

        puts_("pass ");
        puthex(pass++);
        puts_("\n");
        link_options("nucleo-evn-playback-l5");
        puts_("PILOT_SIGNAL " PILOT_SIGNAL "\nPILOT_PRN ");
        puthex(PILOT_PRN);
        puts_("\nCA_PRN ");
        puthex(CA_PRN);
        puts_("\n");
        id = rd(FPGA_ID);
        version = rd(FPGA_VERSION);
        puts_("ID ");
        puthex(id);
        puts_("\nVERSION ");
        puthex(version);
        puts_("\n");
        if (id == FPGA_ID_VALUE && version == FPGA_VERSION_ALL) {
            n_channels = rd(FPGA_N_CHANNELS);
            n_sums = rd(FPGA_N_SUMS);
            code_len_max = rd(FPGA_CODE_LEN_MAX);
            n_inputs = rd(FPGA_N_INPUTS);
            puts_("N_CHANNELS ");
            puthex(n_channels);
            puts_("\nCODE_LEN_MAX ");
            puthex(code_len_max);
            puts_("\nN_SUMS ");
            puthex(n_sums);
            puts_("\nN_INPUTS ");
            puthex(n_inputs);
            puts_("\nBUILD_ID ");
            puthex(rd(FPGA_BUILD_ID));
            puts_("\n");
            if (n_channels < 1u || n_channels > 32u) {
                /* 0 is also what a read gives that failed on every try */
                puts_("FAIL: N_CHANNELS is not 1 to 32\n");
            } else if (code_len_max == 10230u && n_sums == 8u && n_inputs == 2u) {
                /* the image this program's data is for */
                if (n_channels == 1) {
                    run(0, NONE, n_sums);
                    run(NONE, 0, n_sums);
                } else {
                    run(0, n_channels - 1, n_sums);
                    run(n_channels - 1, 0, n_sums);
                }
            }
        }
        puts_("PASS_READ_FAILURES ");
        puthex(link_read_failures() - failures);
        puts_("\nend pass\n");

        GPIOB->ODR ^= GPIO_ODR_OD0;
        delay_ms(3000);
    }
}
