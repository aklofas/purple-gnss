/*
 * NUCLEO-H723ZG playback program for the purple-gnss LIFCL-40-EVN board test, steps 3 and 4
 * of the EVN README's "First test on the board".
 *
 * Each pass checks ID and VERSION (register map 0x0500, checked frames), then on channel 0 (and on the last
 * channel when the bitstream has more than one) sets the code length to 1,023 chips, loads
 * the C/A code words, known words into the data code's memory (an image built `ca` has none
 * and drops them) and the playback samples of input 0 (build/data.h, from gen_data.py),
 * starts playback, services every dump as it lands (one burst of N_SUMS + 2 words and the
 * acknowledgment by count) and prints the dumps, the end counters, LINK_STATUS,
 * LINK_STATUS2 and the read frames that failed their check, for check.py to compare with
 * the model. A read that fails its check is sent again by the register layer. Lanes and clock come from the make command line.
 * A pass names the program and its make options first (OPTIONS) and ends with the read frames
 * that failed in all of it, the reads before the first channel included (PASS_READ_FAILURES).
 * Wiring and console as in id.c.
 */
#include "board.h"
#include "data.h"

#define MAX_DUMPS 16u
#define MAX_POLLS 100000u   /* playback lasts about 2 ms; this is seconds */

/* One register. A read that failed prints its address and status and gives 0: a pass with
   such a line has failed. */
static uint32_t rd(uint16_t addr)
{
    uint32_t v = 0;
    int status = link_read(addr, &v, 1, 0);

    if (status != LINK_OK) {
        console_puts("READ_FAILED ");
        console_hex(addr);
        console_putc(' ');
        console_hex((uint32_t)status);
        console_puts("\n");
    }
    return v;
}

/* A write that did not go out prints its address and status: a pass with such a line has
   failed. */
static void wrn(uint16_t addr, const uint32_t *words, uint32_t n)
{
    int status = link_write(addr, words, n, 0);

    if (status != LINK_OK) {
        console_puts("WRITE_FAILED ");
        console_hex(addr);
        console_putc(' ');
        console_hex((uint32_t)status);
        console_puts("\n");
    }
}

static void wr(uint16_t addr, uint32_t v)
{
    wrn(addr, &v, 1);
}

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
    static struct dump dumps[MAX_DUMPS];
    uint32_t n = 0, dropped = 0, polls = 0, pending, status = 0, last = 0;
    uint32_t failures = link_read_failures();

    wr(FPGA_CTRL, FPGA_CTRL_RESET);                     /* counters and registers; the RAMs keep */

    wr(FPGA_CH(k, FPGA_CH_CODE_LEN), CODE_LEN_CHIPS);      /* first: a length write zeroes the code phase */
    show(k, "CH_CODE_LEN", rd(FPGA_CH(k, FPGA_CH_CODE_LEN)));
    wr(FPGA_CH(k, FPGA_CODE_WR_ADDR), 0);
    wrn(FPGA_CH(k, FPGA_CODE_WR_DATA), code_words, 16);
    show(k, "CODE_WR_ADDR", rd(FPGA_CH(k, FPGA_CODE_WR_ADDR)));
    wrn(FPGA_CH(k, FPGA_CODE_WR_DATA), code_words + 16, 16);
    wr(FPGA_CH(k, FPGA_CODE_WR_ADDR), FPGA_CODE_WR_DATA_CODE);
    wrn(FPGA_CH(k, FPGA_CODE_WR_DATA), data_words, sizeof data_words / sizeof data_words[0]);
    show(k, "CODE_WR_ADDR_DATA", rd(FPGA_CH(k, FPGA_CODE_WR_ADDR)));

    wr(FPGA_PB_ADDR(0), 0);
    wrn(FPGA_PB_DATA(0), sample_words, sizeof sample_words / sizeof sample_words[0]);
    show(k, "PB_ADDR", rd(FPGA_PB_ADDR(0)));
    wr(FPGA_INPUT_FMT, 0);                         /* input 0: real samples, sign and magnitude */

    wr(FPGA_CH(k, FPGA_CARR_STEP), CARR_STEP_WORD);
    wr(FPGA_CH(k, FPGA_CODE_STEP), CODE_STEP_WORD);
    wr(FPGA_CH(k, FPGA_CARR_PHASE), 0);
    wr(FPGA_CH(k, FPGA_CODE_PHASE_FRAC), CODE_FRAC_WORD);
    wr(FPGA_CH(k, FPGA_CODE_CHIP), CODE_CHIP_WORD);
    wr(FPGA_CH(k, FPGA_CH_CTRL), FPGA_CH_CTRL_WORD(1, 0, 0));   /* enabled, on input 0 */
    wr(FPGA_CTRL, FPGA_CTRL_ENABLE | FPGA_CTRL_SOURCE_PLAYBACK);
    wr(FPGA_PLAYBACK_LEN, N_SAMPLES);
    wr(FPGA_PLAYBACK_CTRL, 1);                     /* playback runs from this write */

    /* Nothing is printed until playback is done: a console line outlasts many dumps. */
    for (;;) {
        pending = rd(FPGA_DUMP_PENDING);
        if (pending & (1u << k)) {
            /* a torn read, or a dump that landed after the burst, leaves the bit set: the
               next round reads again */
            struct dump d;
            int result = link_read_dump((int)k, n_sums, last, &d);
            if (result == LINK_DUMP_BAD_SUMS) {
                show(k, "BAD_N_SUMS", n_sums);
                return;
            }
            if (result == LINK_DUMP_OK) {
                last = d.count;
                if (n < MAX_DUMPS) {
                    dumps[n++] = d;
                } else {
                    dropped++;
                }
            }
        }
        status = rd(FPGA_STATUS);
        if ((status & FPGA_STATUS_PB_DONE) && !pending && !rd(FPGA_DUMP_PENDING)) {
            break;
        }
        if (++polls == MAX_POLLS) {
            show(k, "TIMEOUT_PENDING", pending);
            break;
        }
    }

    for (uint32_t i = 0; i < n; i++) {
        label(k, "dump");
        const int32_t sums[8] = {dumps[i].ie, dumps[i].qe, dumps[i].ip, dumps[i].qp, dumps[i].il,
                                 dumps[i].ql, dumps[i].ipd, dumps[i].qpd};
        console_hex(dumps[i].count);
        for (uint32_t j = 0; j < n_sums; j++) {
            console_putc(' ');
            console_hex((uint32_t)sums[j]);
        }
        console_puts("\n");
    }
    show(k, "DUMPS_DROPPED", dropped);
    show(k, "DUMP_MISSED", rd(FPGA_CH(k, FPGA_DUMP_MISSED)));
    show(k, "SAMPLE_CNT_LO", rd(FPGA_SAMPLE_CNT_LO));
    show(k, "STATUS", status);
    show(k, "POLLS", polls);
    show(k, "LINK_STATUS", link_status());
    show(k, "LINK_STATUS2", link_status2());
    show(k, "READ_FAILURES", link_read_failures() - failures);
}

int main(void)
{
    board_init();
    link_init(&board_transport, board_frame(), LINK_QUAD, &LINK_CONFIG_DEFAULT);
    board_banner("nucleo-evn-playback");

    uint32_t pass = 0;
    for (;;) {
        uint32_t id, version, n_channels, n_sums;
        uint32_t failures = link_read_failures();

        console_puts("pass ");
        console_hex(pass++);
        console_puts("\n");
        board_options("nucleo-evn-playback");
        id = rd(FPGA_ID);
        version = rd(FPGA_VERSION);
        console_puts("ID ");
        console_hex(id);
        console_puts("\nVERSION ");
        console_hex(version);
        console_puts("\n");
        if (id == FPGA_ID_VALUE && version == FPGA_VERSION_ALL) {
            n_channels = rd(FPGA_N_CHANNELS);
            console_puts("N_CHANNELS ");
            console_hex(n_channels);
            console_puts("\n");
            n_sums = rd(FPGA_N_SUMS);   /* 8, or 6 from an image built ca */
            console_puts("N_SUMS ");
            console_hex(n_sums);
            console_puts("\nCODE_LEN_MAX ");
            console_hex(rd(FPGA_CODE_LEN_MAX));
            console_puts("\nBUILD_ID ");
            console_hex(rd(FPGA_BUILD_ID));
            console_puts("\n");
            if (n_channels < 1u || n_channels > 32u) {
                /* 0 is also what a read gives that failed on every try */
                console_puts("FAIL: N_CHANNELS is not 1 to 32\n");
            } else {
                run_channel(0, n_sums);
                if (n_channels > 1u) {
                    run_channel(n_channels - 1, n_sums);
                }
            }
        }
        console_puts("PASS_READ_FAILURES ");
        console_hex(link_read_failures() - failures);
        console_puts("\nend pass\n");

        led_toggle();
        board_delay_ms(3000);
    }
}
