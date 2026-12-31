/*
 * The board's time: TIM2, 32 bits, free-running at the timer clock, with its first capture
 * channel on the FPGA's DUMP_IRQ line (PA0, CN10-29), and TIM1 as the source of the edges
 * the FPGA stamps with its sample count (PE10, CN10-24). Both timers count the same clock.
 */
#ifndef TIMEBASE_H
#define TIMEBASE_H

#include <stdint.h>
#include "link_transport.h"

#ifndef BOARD_CLOCK_PLL
#define BOARD_CLOCK_PLL 0
#endif
/* The timer clock: the 64 MHz the board boots with, or twice the 130 MHz of the peripheral
   buses under the PLL. TIM2 wraps every 67 s or 16.5 s. */
#define TIMEBASE_HZ (BOARD_CLOCK_PLL ? 260000000u : 64000000u)
/* Ticks between two rising edges on the event output: 100 ms. */
#define TIMEBASE_EDGE_TICKS (TIMEBASE_HZ / 10u)
/* Urgency of the capture interrupt: at the kernel's limit for a handler that calls it. */
#define TIMEBASE_CAPTURE_PRIORITY 5u

void timebase_init(void);
link_ticks timebase_now(void);

/* 1 and the instant of the dump line's newest rising edge when one was captured since the
   call before; 0 when none was. No filter: the count is latched to the timer's one tick,
   after a delay from the pin that the part's documents do not give and that is the same
   for every edge. */
int timebase_capture(link_ticks *t);
/* 1 while the dump line is high. */
int timebase_irq_level(void);
/* From here on a capture raises TIM2's interrupt, whose handler keeps the instant for
   timebase_capture and then calls the function. A rise captured before the call is
   forgotten. Called once: there is no way back to a polled capture. */
void timebase_capture_irq(void (*rise_from_isr)(void));

/* Start the event output: a rising edge every TIMEBASE_EDGE_TICKS. */
void timebase_event_edges(void);

#endif
