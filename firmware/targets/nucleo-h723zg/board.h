/*
 * What a program asks of the board it runs on: a console, a light, time, and the transport
 * of the link to the FPGA. board.c is the NUCLEO-H723ZG; a host build links another file
 * behind the same header.
 */
#ifndef BOARD_H
#define BOARD_H

#include <stdint.h>
#include "fpga_link.h"

/* Data lanes of the link: 0 one, 1 four. From the make command line. */
#ifndef LINK_QUAD
#define LINK_QUAD 0
#endif

void board_init(void);

void console_putc(char c);
void console_puts(const char *s);   /* a line feed goes out as the console's line end */
void console_hex(uint32_t v);       /* 0x and eight digits */

void board_delay_ms(uint32_t ms);
void led_toggle(void);

/* The lines every program prints first: the link's lanes and clock, then every build
   option, so a console log says what ran. */
void board_banner(const char *program);
/* The program and its build options in one line: a program that runs in passes prints it
   in each, for a checker that joins the console after the banner has gone by. */
void board_options(const char *program);

/* The link: its three calls and clock, the buffer of LINK_FRAME_BYTES its frames go
   through, and whether its clock is one the slave is rated for (25 MHz at most). */
extern const struct link_transport board_transport;
uint8_t *board_frame(void);
int board_link_rated(void);
link_ticks board_now(void);

#endif
