/*
 * NUCLEO-H723ZG playback program for the purple-gnss LIFCL-40-EVN board test, steps 2 to 4
 * of the EVN README's "First test on the board".
 *
 * Each pass checks ID and VERSION (register map 0x0500, checked frames), then on channel 0 (and on the last
 * channel when the bitstream has more than one) sets the code length to 1,023 chips, loads
 * the C/A code words, known words into the data code's memory (not for an image built `ca`,
 * which has none) and the playback samples of input 0 (build/data.h, from gen_data.py),
 * starts playback, services every dump as it lands (one burst of N_SUMS + 2 words and the
 * acknowledgment by count) and prints the dumps, the end counters, LINK_STATUS,
 * LINK_STATUS2 and the read frames that failed their check, for check.py to compare with
 * the model. A read that fails its check is sent again by the register layer. Lanes and clock come from the make command line.
 * A pass names the program and its make options first (OPTIONS) and ends with the read frames
 * that failed in all of it, the reads before the first channel included (PASS_READ_FAILURES).
 * Wiring and console as in id.c.
 */
#include "board.h"
#include "fpga_service.h"
#include "report.h"
#include "data.h"

#define MAX_DUMPS 16u
#define MAX_POLLS 100000u   /* playback lasts about 2 ms; this is seconds */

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

static void run_channel(uint32_t k, uint32_t n_sums)
{
    static struct link_dump dumps[MAX_DUMPS];
    uint32_t n = 0, dropped = 0, lost = 0, polls = 0, pending, status = 0;
    int failed = LINK_OK;       /* the first take of a dump that failed */
    uint32_t failures = link_read_failures(), link_status, link_status2;
    const struct link_slot_cfg cfg = {
        .input = 0, .code_len = CODE_LEN_CHIPS, .code = code_words,
        .data_code = n_sums == 8u ? data_words : 0,   /* an image built ca has no data code */
        .carr_step = CARR_STEP_WORD, .code_step = CODE_STEP_WORD,
        .code_frac = CODE_FRAC_WORD, .code_chip = CODE_CHIP_WORD, .integ = 1,
    };

    wr(FPGA_CTRL, FPGA_CTRL_RESET);                     /* counters and registers; the RAMs keep */

    wr(FPGA_PB_ADDR(0), 0);
    wrn(FPGA_PB_DATA(0), sample_words, sizeof sample_words / sizeof sample_words[0]);
    show(k, "PB_ADDR", rd(FPGA_PB_ADDR(0)));
    wr(FPGA_INPUT_FMT, 0);                         /* input 0: real samples, sign and magnitude */

    show(k, "SLOT", (uint32_t)link_slot_program((int)k, &cfg));   /* enabled, on input 0 */
    show(k, "CH_CODE_LEN", rd(FPGA_CH(k, FPGA_CH_CODE_LEN)));
    show(k, "CODE_WR_ADDR", rd(FPGA_CH(k, FPGA_CODE_WR_ADDR)));
    wr(FPGA_CTRL, FPGA_CTRL_ENABLE | FPGA_CTRL_SOURCE_PLAYBACK);
    wr(FPGA_PLAYBACK_LEN, N_SAMPLES);
    wr(FPGA_PLAYBACK_CTRL, 1);                     /* playback runs from this write */

    /* Nothing is printed until playback is done: a console line outlasts many dumps. */
    for (;;) {
        pending = rd(FPGA_DUMP_PENDING);
        if (pending & (1u << k)) {
            /* a torn read, or a dump that landed after the burst, leaves the bit set: the
               next round reads again */
            struct link_dump d;
            uint32_t before = 0;
            int result = link_take_dump((int)k, &d, &before);
            if (result == LINK_OK || result == LINK_GAP) {
                lost += before;
                if (n < MAX_DUMPS) {
                    dumps[n++] = d;
                } else {
                    dropped++;
                }
            } else if (result != LINK_TORN && result != LINK_SEEN && failed == LINK_OK) {
                /* the burst's read or the acknowledgment's write: the dump comes again
                   at the next round, and nothing else would say that a call failed */
                failed = result;
            }
        }
        status = rd(FPGA_STATUS);
        if ((status & FPGA_STATUS_PB_DONE) && !pending && !rd(FPGA_DUMP_PENDING)) {
            break;
        }
        if (++polls == MAX_POLLS || link_session_over()) {
            show(k, "TIMEOUT_PENDING", pending);
            break;
        }
    }

    for (uint32_t i = 0; i < n; i++) {
        label(k, "dump");
        console_hex(dumps[i].count);
        for (uint32_t j = 0; j < n_sums; j++) {
            console_putc(' ');
            console_hex((uint32_t)dumps[i].sums[j]);
        }
        console_puts("\n");
    }
    if (failed != LINK_OK) {
        report_failure("DUMP_FAILED", k, failed);
    }
    show(k, "DUMPS_DROPPED", dropped);
    show(k, "DUMPS_LOST", lost);
    show(k, "DUMP_MISSED", rd(FPGA_CH(k, FPGA_DUMP_MISSED)));
    show(k, "SAMPLE_CNT_LO", rd(FPGA_SAMPLE_CNT_LO));
    show(k, "STATUS", status);
    show(k, "POLLS", polls);
    counter_words(&link_status, &link_status2);
    show(k, "LINK_STATUS", link_status);
    show(k, "LINK_STATUS2", link_status2);
    show(k, "READ_FAILURES", link_read_failures() - failures);
}

int main(void)
{
    board_init();
    link_init(&board_transport, board_frame(), LINK_QUAD, &LINK_CONFIG_DEFAULT);
    board_banner("nucleo-evn-playback", "");

    uint32_t pass = 0;
    for (;;) {
        struct link_session session;
        uint32_t failures = link_read_failures();

        console_puts("pass ");
        console_hex(pass++);
        console_puts("\n");
        board_options("nucleo-evn-playback", "");
        if (open_session(&session)) {
            link_service_reset(&session);
            /* N_SUMS is 8, or 6 from an image built ca */
            run_channel(0, session.n_sums);
            if (session.n_channels > 1u) {
                run_channel(session.n_channels - 1, session.n_sums);
            }
        }
        console_puts("PASS_READ_FAILURES ");
        console_hex(link_read_failures() - failures);
        console_puts("\nend pass\n");

        led_toggle();
        board_delay_ms(3000);
    }
}
