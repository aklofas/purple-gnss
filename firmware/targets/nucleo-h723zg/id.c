/*
 * NUCLEO-H723ZG identity program for the purple-gnss LIFCL-40-EVN board test.
 *
 * Reads the FPGA's ID and VERSION registers over OCTOSPI1 in indirect mode (data on one
 * line, or four in a QUAD=1 build), checks that a register write lands (PB_ADDR read-back)
 * and prints LINK_STATUS, the slave's count of rejected frames, overruns and underruns.
 * Every pass names the options it was built with and the image it met, and counts the
 * read frames that failed their check from before the session's open.
 * Results go to the ST-LINK virtual COM port (USART3, 8N1, 115200 baud unless the build
 * names another rate). LD1 (green)
 * toggles once per pass. The clock is the build's: the 64 MHz HSI the MCU boots with, or
 * the PLLs with CLOCK=pll.
 *
 * Wiring (EVN JP5, Raspberry Pi header, to Nucleo CN10): SCK PB2 (CN10-15), MOSI PD11 (CN10-23),
 * MISO PD12 (CN10-21), CS PG6 (CN10-13), GND CN10-17 and CN10-22 (two ground wires); a quad
 * build adds IO2 PE2 (CN10-25) to JP5-26 and IO3 PD13 (CN10-19) to JP5-18.
 */
#include "board.h"
#include "report.h"

static void report(const char *name, uint32_t got, uint32_t expected)
{
    console_puts(name);
    console_puts(" = ");
    console_hex(got);
    console_puts(got == expected ? "  ok\n" : "  MISMATCH, expected ");
    if (got != expected) {
        console_hex(expected);
        console_puts("\n");
    }
}

int main(void)
{
    board_init();
    link_init(&board_transport, board_frame(), LINK_QUAD, &LINK_CONFIG_DEFAULT);
    board_banner("nucleo-evn-id", "");

    uint32_t pass = 0;
    for (;;) {
        struct link_session session;
        uint32_t idver[2] = {0, 0};
        uint32_t scratch, back = 0, failures, link_status, link_status2;
        int status;

        console_puts("pass ");
        console_hex(pass++);
        console_puts("\n");
        board_options("nucleo-evn-id", "");
        failures = link_read_failures();    /* the open's reads are the pass's too */
        /* Without a session the open says so, and so does every call below that fails,
           in a line of its own; a report whose value is 0 when all is well still reads
           ok then. */
        (void)open_session(&session);

        status = link_read(FPGA_ID, idver, 2, 1);  /* one burst: ID then VERSION */
        if (status != LINK_OK) {
            report_failure("READ_FAILED", FPGA_ID, status);
        }
        report("ID      ", idver[0], FPGA_ID_VALUE);
        report("VERSION ", idver[1], FPGA_VERSION_ALL);

        report("ID again", rd(FPGA_ID), FPGA_ID_VALUE);   /* single word, fixed address */

        scratch = 0x00001234u ^ (pass << 8);
        wr(FPGA_PB_ADDR(0), scratch);
        back = rd(FPGA_PB_ADDR(0));
        report("PB_ADDR ", back, scratch);
        counter_words(&link_status, &link_status2);
        report("LINK_STATUS", link_status, 0);
        report("LINK_STATUS2", link_status2, 0);
        report("READ_FAILURES", link_read_failures() - failures, 0);

        led_toggle();
        board_delay_ms(1000);
    }
}
