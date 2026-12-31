/*
 * The host as a board: a program built with this file in the place of board.c runs one pass
 * and ends. Its console goes to the file named by COSIM_CONSOLE, and every frame goes out
 * on stdout as a line of hexadecimal bytes ("W header data", or "R header n" for n bytes to
 * sample after the dummy clocks): cocotb_cosim.py clocks each frame through the simulated
 * SPI slave and answers with a read's bytes and the simulation's time at the frame's end,
 * in nanoseconds. That time is the board's clock: the program's own work takes none.
 * "I timeout" asks for the dump line: the simulation runs until the line is high or the
 * time is up and answers with its level, the instant of its newest rise not yet told (or
 * -1) and the time.
 */
#include <stdio.h>
#include <stdlib.h>
#include "board.h"

static FILE *console;
static uint8_t frame_[LINK_FRAME_BYTES];
/* the read begun last */
static uint8_t *data_;
static uint32_t n_read_;
static link_ticks now_;
static uint32_t asked_;         /* questions for the time since the simulation last ran */
static int level_, have_rise_;
static link_ticks rise_;

static void time_back(void)
{
    unsigned long long t;

    if (scanf("%llu", &t) != 1) {
        exit(3);
    }
    now_ = (link_ticks)t;
    asked_ = 0;
}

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
    time_back();
    return LINK_OK;
}

/* Time passes with a frame and with a wait on the dump line, and not otherwise: a program
   that waited by the clock alone would wait for ever, and is ended. */
link_ticks board_now(void)
{
    if (++asked_ > 10000000u) {
        fputs("COSIM the program waits on a clock that only a frame moves\n", console);
        fclose(console);
        exit(4);
    }
    return now_;
}

const struct link_transport board_transport = {
    .start = start, .finish = finish, .now = board_now, .ticks_per_ms = 1000000u,
};

void board_irq_wait(link_ticks timeout)
{
    long long rise;

    printf("I %u\n", (unsigned)timeout);
    fflush(stdout);
    if (scanf("%d %lld", &level_, &rise) != 2) {
        exit(3);
    }
    if (rise >= 0) {
        have_rise_ = 1;
        rise_ = (link_ticks)rise;
    }
    time_back();
}

int board_irq_level(void)
{
    board_irq_wait(0);
    return level_;
}

int board_irq_capture(link_ticks *t)
{
    const int got = (board_irq_wait(0), have_rise_);

    *t = rise_;
    have_rise_ = 0;
    return got;
}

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

void console_defer(int on)
{
    (void)on;
}

int console_frame(const uint8_t *frame, size_t n)
{
    return fwrite(frame, 1, n, console) == n;
}

int console_drain(void)
{
    return 0;
}

/* A file takes everything at once. COSIM_CONSOLE_WAITS=1 builds a board that says it
   waits, for the program's answer to that. */
#ifndef COSIM_CONSOLE_WAITS
#define COSIM_CONSOLE_WAITS 0
#endif
int console_waits(void)
{
    return COSIM_CONSOLE_WAITS;
}

void board_banner(const char *program, const char *more)
{
    (void)more;
    console_puts(program);
    console_puts(": host simulation\n");
}

void board_options(const char *program, const char *more)
{
    console_puts("OPTIONS ");
    console_puts(program);
    console_puts(" host simulation");
    console_puts(more);
    console_puts("\n");
}

/* The simulation drives the event input with an edge every COSIM_EDGE nanoseconds. */
uint32_t board_event_edges(void)
{
    const char *edge = getenv("COSIM_EDGE");

    return edge ? (uint32_t)strtoul(edge, 0, 10) : 0u;
}

/* The programs wait between passes: on the host one pass is the run. */
void board_delay_ms(uint32_t ms)
{
    (void)ms;
    fclose(console);
    exit(0);
}
