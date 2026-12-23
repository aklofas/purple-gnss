/*
 * NUCLEO-H723ZG identity program for the purple-gnss LIFCL-40-EVN board test.
 *
 * Reads the FPGA's ID and VERSION registers over OCTOSPI1 in indirect mode (data on one
 * line, or four in a QUAD=1 build), checks that a register write lands (PB_ADDR read-back)
 * and prints LINK_STATUS, the slave's count of rejected frames, overruns and underruns.
 * Results go to the ST-LINK virtual COM port (USART3, 115200 8N1). LD1 (green)
 * toggles once per pass. The MCU stays on the 64 MHz HSI it boots with.
 *
 * Wiring (EVN JP5, Raspberry Pi header, to Nucleo CN10): SCK PB2 (CN10-15), MOSI PD11 (CN10-23),
 * MISO PD12 (CN10-21), CS PG6 (CN10-13), GND CN10-17 and CN10-22 (two ground wires); a quad
 * build adds IO2 PE2 (CN10-25) to JP5-26 and IO3 PD13 (CN10-19) to JP5-18.
 */
#include "board.h"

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

int main(void)
{
    board_init();
    link_init(&board_transport, board_frame(), LINK_QUAD, &LINK_CONFIG_DEFAULT);
    board_banner("nucleo-evn-id");

    uint32_t pass = 0;
    for (;;) {
        uint32_t idver[2] = {0, 0};
        uint32_t scratch, back = 0, failures;
        int status;

        console_puts("pass ");
        console_hex(pass++);
        console_puts("\n");

        failures = link_read_failures();
        status = link_read(FPGA_ID, idver, 2, 1);  /* one burst: ID then VERSION */
        if (status != LINK_OK) {
            console_puts("READ_FAILED ");
            console_hex(FPGA_ID);
            console_putc(' ');
            console_hex((uint32_t)status);
            console_puts("\n");
        }
        report("ID      ", idver[0], FPGA_ID_VALUE);
        report("VERSION ", idver[1], FPGA_VERSION_ALL);

        report("ID again", rd(FPGA_ID), FPGA_ID_VALUE);   /* single word, fixed address */

        scratch = 0x00001234u ^ (pass << 8);
        wr(FPGA_PB_ADDR(0), scratch);
        back = rd(FPGA_PB_ADDR(0));
        report("PB_ADDR ", back, scratch);
        report("LINK_STATUS", link_status(), 0);
        report("LINK_STATUS2", link_status2(), 0);
        report("READ_FAILURES", link_read_failures() - failures, 0);

        led_toggle();
        board_delay_ms(1000);
    }
}
