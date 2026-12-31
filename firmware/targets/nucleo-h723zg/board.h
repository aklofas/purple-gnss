/*
 * What a program asks of the board it runs on: a console, a light, time, and the transport
 * of the link to the FPGA. board.c is the NUCLEO-H723ZG; a host build links another file
 * behind the same header.
 */
#ifndef BOARD_H
#define BOARD_H

#include <stddef.h>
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
/* For a program that must not wait for the console: after console_defer(1) text is set
   aside, and each console_drain sends as much of it as the port takes at once; 1 while
   text is left. Any context of the program may send, and may hand in a frame. Text has
   one writer at a time: a line is put together in one place, and a program with several
   contexts that print gives the turn from one to the other itself. Text that finds no
   room waits for the port, in the writer. */
void console_defer(int on);
int console_drain(void);
/* 1 on a board whose console waits so, 0 on one that takes everything at once: a program
   that may not wait where it prints asks. */
int console_waits(void);
/* A frame of n bytes that are no text, for a console that carries both: it goes out whole
   between two lines of the text, and after console_defer(1) it never waits. 1, or 0 when
   there is no room for all of it: nothing of it is sent then. Without console_defer(1)
   the frame waits for the port as text does, and is always 1. */
int console_frame(const uint8_t *frame, size_t n);

/* A wait in a loop, for a program without a kernel or one whose kernel has stopped: a
   board may take the kernel's tick timer for it, and leave it stopped. */
void board_delay_ms(uint32_t ms);
void led_toggle(void);

/* The lines every program prints first: the link's lanes and clock, then every build
   option, so a console log says what ran. */
void board_banner(const char *program, const char *more);
/* The program and its build options in one line, the console's rate the last of them: a
   program that runs in passes prints it in each, for a checker that joins the console
   after the banner has gone by. `more` is the line's end: options of the program's own,
   each as " NAME 0x" and eight digits, or "". */
void board_options(const char *program, const char *more);

/* The link: its three calls and clock, the buffer of LINK_FRAME_BYTES its frames go
   through, and whether its clock is one the slave is rated for (25 MHz at most). */
extern const struct link_transport board_transport;
uint8_t *board_frame(void);
int board_link_rated(void);
link_ticks board_now(void);
/* For a program with a kernel, on a board whose link waits for an interrupt at a frame's
   end: the link then sleeps in `wait` (until `wake_from_isr` was called or `timeout` ticks
   have passed) instead of polling. `wake_from_isr` is called from a handler at an urgency
   from which a kernel may be called. */
void board_link_wait(void (*wait)(link_ticks timeout), void (*wake_from_isr)(void));

/* The DUMP_IRQ line, on a board that reads it: its level; 1 and the instant of a rise
   captured since the call before, by the transport's clock; and a wait until the line is
   high or `timeout` ticks have passed. */
int board_irq_level(void);
int board_irq_capture(link_ticks *t);
void board_irq_wait(link_ticks timeout);
/* For a program that sleeps until the line rises: from the call on each rise is an
   interrupt that keeps the instant for board_irq_capture and then calls the function, at
   an urgency from which a kernel may be called. Called once, with a function. */
void board_irq_notify(void (*rise_from_isr)(void));

/* Start the edges on the FPGA's event input, one every so many ticks of the transport's
   clock: that number, or 0 on a board without them. */
uint32_t board_event_edges(void);

#endif
