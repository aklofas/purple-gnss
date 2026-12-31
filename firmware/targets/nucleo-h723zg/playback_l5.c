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
#include "board.h"
#include "fpga_service.h"
#include "report.h"
#ifndef PILOT_DATA_H
#define PILOT_DATA_H "data_l5.h"
#endif
#include PILOT_DATA_H

#define MAX_DUMPS 16u
#define MAX_POLLS 100000u   /* playback lasts about 2 ms; this is seconds */
#define NONE 0xFFFFFFFFu    /* no channel for this signal in this run */

static void label(uint32_t k, const char *name)
{
    static const char digits[] = "0123456789";
    console_puts("ch ");
    if (k >= 10) {
        console_putc(digits[k / 10]);
    }
    console_putc(digits[k % 10]);
    console_putc(' ');
    console_puts(name);
    console_putc(' ');
}

static void show(uint32_t k, const char *name, uint32_t v)
{
    label(k, name);
    console_hex(v);
    console_puts("\n");
}

static const struct link_slot_cfg ca_setup = {
    .input = 0, .code_len = CA_CODE_LEN_CHIPS, .code = ca_code_words, .data_code = ca_data_words,
    .carr_step = CA_CARR_STEP_WORD, .code_step = CA_CODE_STEP_WORD,
    .code_frac = CA_CODE_FRAC_WORD, .code_chip = CA_CODE_CHIP_WORD, .integ = 1,
};

static const struct link_slot_cfg pilot_setup = {
    .input = 1, .code_len = PILOT_CODE_LEN_CHIPS, .code = pilot_words, .data_code = data_words,
    .code_step_hi = CODE_STEP_HI_WORD, .carr_step = CARR_STEP_WORD, .code_step = CODE_STEP_WORD,
    .code_frac = CODE_FRAC_WORD, .code_chip = CODE_CHIP_WORD, .integ = 1,
};

static void load_channel(uint32_t k, const struct link_slot_cfg *cfg)
{
    show(k, "INPUT", cfg->input);
    show(k, "SLOT", (uint32_t)link_slot_program((int)k, cfg));
    show(k, "CH_CODE_LEN", rd(FPGA_CH(k, FPGA_CH_CODE_LEN)));
    show(k, "CODE_WR_ADDR", rd(FPGA_CH(k, FPGA_CODE_WR_ADDR)));
}

/* One run: the C/A channel on slot k_ca, the pilot channel on slot k_pilot (NONE: not run). */
static void run(uint32_t k_ca, uint32_t k_pilot, uint32_t n_sums)
{
    static struct link_dump dumps[2][MAX_DUMPS];
    const uint32_t slot[2] = {k_ca, k_pilot};
    uint32_t n[2] = {0, 0}, dropped[2] = {0, 0}, lost[2] = {0, 0};
    int failed[2] = {LINK_OK, LINK_OK};     /* a slot's first take of a dump that failed */
    uint32_t polls = 0, pending, status = 0, mask = 0;
    uint32_t failures = link_read_failures(), link_status, link_status2;

    console_puts("run\n");
    wr(FPGA_CTRL, FPGA_CTRL_RESET);                     /* counters and registers; the RAMs keep */

    wr(FPGA_PB_ADDR(0), 0);
    wrn(FPGA_PB_DATA(0), sample_words0, sizeof sample_words0 / sizeof sample_words0[0]);
    console_puts("PB_ADDR0 ");
    console_hex(rd(FPGA_PB_ADDR(0)));
    wr(FPGA_PB_ADDR(1), 0);
    wrn(FPGA_PB_DATA(1), sample_words1, sizeof sample_words1 / sizeof sample_words1[0]);
    console_puts("\nPB_ADDR1 ");
    console_hex(rd(FPGA_PB_ADDR(1)));
    console_puts("\n");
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
            struct link_dump d;
            uint32_t before = 0;
            int result;
            if (slot[i] == NONE || !(pending & (1u << slot[i]))) {
                continue;
            }
            result = link_take_dump((int)slot[i], &d, &before);
            if (result == LINK_OK || result == LINK_GAP) {
                lost[i] += before;
                if (n[i] < MAX_DUMPS) {
                    dumps[i][n[i]++] = d;
                } else {
                    dropped[i]++;
                }
            } else if (result != LINK_TORN && result != LINK_SEEN && failed[i] == LINK_OK) {
                /* the burst's read or the acknowledgment's write: the dump comes again
                   at the next round, and nothing else would say that a call failed */
                failed[i] = result;
            }
        }
        status = rd(FPGA_STATUS);
        if ((status & FPGA_STATUS_PB_DONE) && !pending && !(rd(FPGA_DUMP_PENDING) & mask)) {
            break;
        }
        if (++polls == MAX_POLLS || link_session_over()) {
            console_puts("TIMEOUT_PENDING ");
            console_hex(pending);
            console_puts("\n");
            break;
        }
    }

    for (uint32_t i = 0; i < 2; i++) {
        uint32_t k = slot[i];
        if (k == NONE) {
            continue;
        }
        for (uint32_t j = 0; j < n[i]; j++) {
            const struct link_dump *d = &dumps[i][j];
            label(k, "dump");
            console_hex(d->count);
            for (uint32_t m = 0; m < n_sums; m++) {
                console_putc(' ');
                console_hex((uint32_t)d->sums[m]);
            }
            console_puts("\n");
        }
        if (failed[i] != LINK_OK) {
            report_failure("DUMP_FAILED", k, failed[i]);
        }
        show(k, "DUMPS_DROPPED", dropped[i]);
        show(k, "DUMPS_LOST", lost[i]);
        show(k, "DUMP_MISSED", rd(FPGA_CH(k, FPGA_DUMP_MISSED)));
    }
    console_puts("SAMPLE_CNT_LO ");
    console_hex(rd(FPGA_SAMPLE_CNT_LO));
    console_puts("\nSTATUS ");
    console_hex(status);
    console_puts("\nPOLLS ");
    console_hex(polls);
    console_puts("\n");
    counter_words(&link_status, &link_status2);
    console_puts("LINK_STATUS ");
    console_hex(link_status);
    console_puts("\nLINK_STATUS2 ");
    console_hex(link_status2);
    console_puts("\nREAD_FAILURES ");
    console_hex(link_read_failures() - failures);
    console_puts("\nend run\n");
}

int main(void)
{
    board_init();
    link_init(&board_transport, board_frame(), LINK_QUAD, &LINK_CONFIG_DEFAULT);
    board_banner("nucleo-evn-playback-l5", "");

    uint32_t pass = 0;
    for (;;) {
        struct link_session session;
        uint32_t failures = link_read_failures();

        console_puts("pass ");
        console_hex(pass++);
        console_puts("\n");
        board_options("nucleo-evn-playback-l5", "");
        console_puts("PILOT_SIGNAL " PILOT_SIGNAL "\nPILOT_PRN ");
        console_hex(PILOT_PRN);
        console_puts("\nCA_PRN ");
        console_hex(CA_PRN);
        console_puts("\n");
        if (open_session(&session) && session.code_len_max == 10230u && session.n_sums == 8u
            && session.n_inputs == 2u) {
            link_service_reset(&session);
            /* the image this program's data is for */
            if (session.n_channels == 1) {
                run(0, NONE, session.n_sums);
                run(NONE, 0, session.n_sums);
            } else {
                run(0, session.n_channels - 1, session.n_sums);
                run(session.n_channels - 1, 0, session.n_sums);
            }
        }
        console_puts("PASS_READ_FAILURES ");
        console_hex(link_read_failures() - failures);
        console_puts("\nend pass\n");

        led_toggle();
        board_delay_ms(3000);
    }
}
