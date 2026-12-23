/*
 * Host stand-in for link.h: a playback program built with this file runs one pass on the
 * host. Its console goes to the file named by COSIM_CONSOLE, and every frame goes out on
 * stdout as a line of hexadecimal bytes ("W header data", or "R header n" for n bytes to
 * sample after the dummy clocks), a read's bytes coming back on stdin: cocotb_cosim.py
 * clocks each frame through the simulated SPI slave. LINK_QUAD is 0 or 1 from the compiler's
 * command line.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "fpga_link.h"

#ifndef LINK_QUAD
#define LINK_QUAD 0
#endif
#define OSPI_PRESCALER 14u   /* short frames run at the pace of the slowest link */
#define GPIO_ODR_OD0 1u
static struct { uint32_t ODR; } gpiob_;
#define GPIOB (&gpiob_)
static FILE *console;

static void uart_init(void)
{
    console = fopen(getenv("COSIM_CONSOLE"), "w");
    if (!console) {
        exit(2);
    }
}

static void putc_(char c)
{
    fputc(c, console);
}

static void puts_(const char *s)
{
    fputs(s, console);
}

static void puthex(uint32_t v)
{
    fprintf(console, "0x%08X", (unsigned)v);
}

static void led_init(void)
{
}

static void ospi_init(void)
{
}

static void ospi_xfer(const uint8_t head[5], uint8_t *data, uint32_t n_bytes, int write)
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
    for (uint32_t i = 0; !write && i < n_bytes; i++) {
        unsigned v;
        if (scanf("%2x", &v) != 1) {
            exit(3);
        }
        data[i] = (uint8_t)v;
    }
}

static void link_banner(const char *program)
{
    puts_(program);
    puts_(": host simulation\n");
}

static void link_options(const char *program)
{
    puts_("OPTIONS ");
    puts_(program);
    puts_(" host simulation\n");
}

/* The programs wait between passes: on the host one pass is the run. */
static void delay_ms(uint32_t ms)
{
    (void)ms;
    fclose(console);
    exit(0);
}
