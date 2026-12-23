/*
 * The host as a board: a program built with this file in the place of board.c runs one pass
 * and ends. Its console goes to the file named by COSIM_CONSOLE, and every frame goes out
 * on stdout as a line of hexadecimal bytes ("W header data", or "R header n" for n bytes to
 * sample after the dummy clocks), a read's bytes coming back on stdin: cocotb_cosim.py
 * clocks each frame through the simulated SPI slave.
 */
#include <stdio.h>
#include <stdlib.h>
#include "board.h"

static FILE *console;
static uint8_t frame_[LINK_FRAME_BYTES];
/* the read begun last */
static uint8_t *data_;
static uint32_t n_read_;

static void start(const uint8_t head[5], uint8_t *data, uint32_t n_bytes, int write)
{
    printf("%c ", write ? 'W' : 'R');
    for (int i = 0; i < 5; i++) {
        printf("%02X", (unsigned)head[i]);
    }
    if (write) {
        putchar(' ');
        for (uint32_t i = 0; i < n_bytes; i++) {
            printf("%02X", (unsigned)data[i]);
        }
    } else {
        printf(" %u", (unsigned)n_bytes);
    }
    putchar('\n');
    fflush(stdout);
    data_ = data;
    n_read_ = write ? 0 : n_bytes;
}

/* The simulation answers every frame: no frame hangs here. */
static int finish(link_ticks timeout)
{
    (void)timeout;
    for (uint32_t i = 0; i < n_read_; i++) {
        unsigned v;
        if (scanf("%2x", &v) != 1) {
            exit(3);
        }
        data_[i] = (uint8_t)v;
    }
    return LINK_OK;
}

/* No frame takes time here; a caller that waits by asking for the time gets a tick, a
   microsecond, per question. */
link_ticks board_now(void)
{
    static link_ticks now;

    return now++;
}

const struct link_transport board_transport = {
    .start = start, .finish = finish, .now = board_now, .ticks_per_ms = 1000u,
};

uint8_t *board_frame(void)
{
    return frame_;
}

/* short frames run at the pace of the slowest link, the loads at the rated clock */
int board_link_rated(void)
{
    return 1;
}

void board_init(void)
{
    console = fopen(getenv("COSIM_CONSOLE"), "w");
    if (!console) {
        exit(2);
    }
}

void console_putc(char c)
{
    fputc(c, console);
}

void console_puts(const char *s)
{
    fputs(s, console);
}

void console_hex(uint32_t v)
{
    fprintf(console, "0x%08X", (unsigned)v);
}

void led_toggle(void)
{
}

void board_banner(const char *program)
{
    console_puts(program);
    console_puts(": host simulation\n");
}

void board_options(const char *program)
{
    console_puts("OPTIONS ");
    console_puts(program);
    console_puts(" host simulation\n");
}

/* The programs wait between passes: on the host one pass is the run. */
void board_delay_ms(uint32_t ms)
{
    (void)ms;
    fclose(console);
    exit(0);
}
