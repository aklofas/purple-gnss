/*
 * NUCLEO-H723ZG program that sends the FPGA a selection of the frames a healthy master never
 * sends and prints the link's two counter words before and after each with what a
 * pass must show (register map 0x0500, VERSION 0x001F0500). Lanes and clock come from the
 * make command line; wiring and console as in id.c. Every frame goes through the transfer
 * function itself, under the register layer.
 * At a clock the link cannot carry, ID and VERSION do not read and the program stops there.
 */
#include "board.h"
#include "fpga_link_diag.h"

#define TARGET FPGA_PLAYBACK_LEN   /* a read-write register nothing else in the program uses */

static uint32_t fails;
static uint32_t failures;   /* the layer's count of failed read frames before the pass */

static void line(const char *name, uint32_t got, uint32_t want)
{
    console_puts(name);
    console_putc(' ');
    console_hex(got);
    if (got == want) {
        console_puts(" ok\n");
    } else {
        console_puts(" FAIL, expected ");
        console_hex(want);
        console_puts("\n");
        fails++;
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
        fails++;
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
        fails++;
    }
}

static void wr(uint16_t addr, uint32_t v)
{
    wrn(addr, &v, 1);
}

/* the two counter words against the values before the frame plus what the frame must add */
static void counters(const char *what, uint32_t s1, uint32_t s2, uint32_t add1, uint32_t add2)
{
    console_puts(what);
    console_puts("\n");
    line("  LINK_STATUS ", link_status(), s1 + add1);
    line("  LINK_STATUS2", link_status2(), (s2 + add2) & 0xFFFFu);
}

/* one frame as its bytes: the register layer's own calls send no damaged frame */
static void raw(const uint8_t head[5], uint8_t *data, uint32_t n_bytes, int write)
{
    int status = link_diag_raw(head, data, n_bytes, write);

    if (status != LINK_OK) {
        console_puts("RAW_FAILED ");
        console_hex((uint32_t)status);
        console_puts("\n");
        fails++;
    }
}

static uint8_t lanes(void)
{
    return LINK_QUAD ? FPGA_CMD_QUAD : 0;
}

/* a one-word write of `value` to TARGET as the bytes of its frame */
static void write_frame(uint8_t head[5], uint8_t data[6], uint32_t value)
{
    uint16_t crc;

    (void)link_diag_header(head, (uint8_t)(FPGA_CMD_SIGNATURE | FPGA_CMD_WRITE_FLAG | lanes()), TARGET, 1);
    data[0] = (uint8_t)(value >> 24); data[1] = (uint8_t)(value >> 16);
    data[2] = (uint8_t)(value >> 8); data[3] = (uint8_t)value;
    crc = link_crc16(link_crc16(0xFFFFu, head, 5), data, 4);
    data[4] = (uint8_t)(crc >> 8); data[5] = (uint8_t)crc;
}

static void run(void)
{
    uint8_t head[5], data[8];
    uint32_t s1, s2, eight_failed;

    wr(FPGA_CTRL, FPGA_CTRL_RESET);
    wr(TARGET, 0x600D0001u);
    line("TARGET written", rd(TARGET), 0x600D0001u);
    counters("after a soft reset and a good write: both words zero", 0, 0, 0, 0);

    /* 1. a write whose check byte is wrong: rejected by its header, counted in LINK_STATUS
          bits 15:0 and nowhere else, nothing written */
    s1 = link_status(); s2 = link_status2();
    write_frame(head, data, 0xBAD00001u);
    head[4] ^= 0x01u;
    raw(head, data, 6, 1);
    line("TARGET after a write with a wrong check byte", rd(TARGET), 0x600D0001u);
    counters("a write with a wrong check byte: +1 rejected frame", s1, s2, 1, 0);

    /* 2. a read whose check byte is wrong: the slave stays off the lanes, the master's
          check fails on the closing byte, one more rejected frame */
    s1 = link_status(); s2 = link_status2();
    (void)link_diag_header(head, (uint8_t)(FPGA_CMD_SIGNATURE | lanes()), FPGA_ID, 1);
    head[4] ^= 0x80u;
    raw(head, data, 7, 0);
    line("closing byte of a read nobody answered is not a complement",
         (uint32_t)(data[6] != (uint8_t)~data[5]), 1);
    counters("a read with a wrong check byte: +1 rejected frame", s1, s2, 1, 0);

    /* 3. a write whose CRC-16 is wrong in one bit: its one word does not land, counted in
          LINK_STATUS2 and nowhere else */
    s1 = link_status(); s2 = link_status2();
    write_frame(head, data, 0xBAD00002u);
    data[5] ^= 0x01u;
    raw(head, data, 6, 1);
    line("TARGET after a write with a wrong CRC-16", rd(TARGET), 0x600D0001u);
    counters("a write with a wrong CRC-16: +1 in LINK_STATUS2", s1, s2, 0, 1);

    /* 4. a write cut short inside its CRC-16: the same */
    s1 = link_status(); s2 = link_status2();
    write_frame(head, data, 0xBAD00003u);
    raw(head, data, 5, 1);
    line("TARGET after a write cut short", rd(TARGET), 0x600D0001u);
    counters("a write cut short in its CRC-16: +1 in LINK_STATUS2", s1, s2, 0, 1);

    /* 5. a write in the frame format before this one (command 0x96, the address, one word,
          seven bytes in all): rejected at the command byte */
    s1 = link_status(); s2 = link_status2();
    head[0] = (uint8_t)(0x96u | lanes());
    head[1] = (uint8_t)(TARGET >> 8); head[2] = (uint8_t)TARGET;
    head[3] = 0xBAu; head[4] = 0xD0u;
    data[0] = 0x00u; data[1] = 0x04u;
    raw(head, data, 2, 1);
    line("TARGET after a write in the old format", rd(TARGET), 0x600D0001u);
    counters("a write in the old frame format: +1 rejected frame", s1, s2, 1, 0);

    /* 6. the link still works, and a good write is counted nowhere */
    s1 = link_status(); s2 = link_status2();
    wr(TARGET, 0x600D0002u);
    line("TARGET after a good write", rd(TARGET), 0x600D0002u);
    line("ID", rd(FPGA_ID), FPGA_ID_VALUE);
    counters("a good write and two good reads: nothing", s1, s2, 0, 0);

    /* 7. a read of eight words, sent once. At a clock the slave's first word cannot meet, the slave sends zeros
          and the complement of its CRC-16: the master's check fails on the CRC, not on the
          closing byte, and LINK_STATUS bits 31:24 count it. That outcome is only printed
          above the rated clock; at a rated clock the read must pass, begin with ID and
          count nothing. */
    s1 = link_status();
    {
        static uint32_t burst[8];
        int result = link_diag_read_frame(FPGA_ID, burst, 8, 1);
        uint32_t after = link_status();
        eight_failed = result != LINK_OK;   /* the one read that may fail, and is counted */
        console_puts("a read of eight words: ");
        console_puts(result == LINK_OK ? "passed" : result == LINK_BAD_CRC ? "failed on the CRC-16"
                                                                    : "failed on the closing byte");
        console_puts("\n  LINK_STATUS before ");
        console_hex(s1);
        console_puts(" after ");
        console_hex(after);
        console_puts("\n");
        if (board_link_rated()) {
            line("  the read passed at a rated clock", (uint32_t)(result == LINK_OK), 1);
            line("  its first word, ID", result == LINK_OK ? burst[0] : 0, FPGA_ID_VALUE);
            line("  LINK_STATUS after it", after, s1);
        }
    }
    line("read frames that did not pass their check", link_read_failures() - failures, eight_failed);
    console_puts(fails ? "corrupt: FAIL\n" : "corrupt: PASS\n");
}

int main(void)
{
    board_init();
    link_init(&board_transport, board_frame(), LINK_QUAD, &LINK_CONFIG_DEFAULT);
    board_banner("nucleo-evn-corrupt");

    uint32_t pass = 0;
    for (;;) {
        uint32_t id, version;

        console_puts("pass ");
        console_hex(pass++);
        console_puts("\n");
        fails = 0;
        failures = link_read_failures();
        id = rd(FPGA_ID);
        version = rd(FPGA_VERSION);
        console_puts("ID ");
        console_hex(id);
        console_puts("\nVERSION ");
        console_hex(version);
        console_puts("\n");
        if (id == FPGA_ID_VALUE && version == FPGA_VERSION_ALL) {
            run();
        } else {
            console_puts("corrupt: FAIL (ID or VERSION)\n");
        }
        console_puts("end pass\n");

        led_toggle();
        board_delay_ms(3000);
    }
}
