/*
 * OCTOSPI1 of the NUCLEO-H723ZG as the link's mover: indirect mode, the header on one lane,
 * the data on one lane or four. Its build options come from the make command line.
 */
#ifndef OSPI_H
#define OSPI_H

#include <stdint.h>
#include "link_transport.h"

/* The OCTOSPI's kernel clock and CLK = kernel clock / (PRESCALER + 1). On the HSI the
   kernel clock is rcc_hclk3, 64 MHz: 14 gives 4.27 MHz, 3 gives 16 MHz, 2 gives 21.3 MHz,
   1 gives 32 MHz. Under the PLL it is PLL2's R output, 200 MHz: 49 gives 4 MHz, 15 gives
   12.5 MHz, 9 gives 20 MHz, 7 gives 25 MHz, each with a clock of even halves. Nothing
   here knows the FPGA's fabric clock: the rate chosen must stay under the bound that
   fpga/README.md gives for it under "SCK rate" (25 MHz asks for a fabric clock of
   21.1 MHz or more). */
#ifndef BOARD_CLOCK_PLL
#define BOARD_CLOCK_PLL 0
#endif
#if BOARD_CLOCK_PLL
#define OSPI_KERNEL_MHZ 200u
#define OSPI_KERNEL_TEXT "200"
#else
#define OSPI_KERNEL_MHZ 64u
#define OSPI_KERNEL_TEXT "64"
#endif
/* How a frame's bytes are moved: 0 by the processor's loop; 1 by a channel of the MDMA,
   the one DMA controller that reaches the processor's own data memory, where the frame
   buffer lies, while the processor waits for the interrupt at the frame's end. */
#ifndef OSPI_MOVER_DMA
#define OSPI_MOVER_DMA 0
#endif
/* Urgency of the DMA mover's two interrupts: at the kernel's limit for a handler that
   calls it. */
#define OSPI_IRQ_PRIORITY 5u
#ifndef OSPI_PRESCALER
#define OSPI_PRESCALER 14u
#endif
/* Sample read data half a CLK cycle later. */
#ifndef OSPI_SSHIFT
#define OSPI_SSHIFT 0
#endif
/* How the header's count and check byte go out. 0: as the low half of a 32-bit address
   phase, whose bytes are sent high byte first. 1: as two alternate bytes behind a 16-bit
   address; ABR's high byte goes out first (the reference manual does not say; the run
   on the board showed it), so the bytes on the wire are the same either way. */
#ifndef OSPI_HEADER_ALT
#define OSPI_HEADER_ALT 0
#endif
/* Drive strength of the data lanes, the GPIO speed setting 0 (slowest edges) to 3
   (fastest). Setting 0 is for a bench of jumper wires, where faster edges couple into
   the wires beside them: the data sheet rates it for 12 MHz into 30 or 50 pF and 16 MHz
   into 10 pF, with edges of up to 13.3 ns into 30 pF (Table 54, 2.7 V and above). A lane
   at 25 Mbit/s carries 12.5 MHz, so a 25 MHz link at setting 0 is at the table's edge
   and has no margin of the document's; setting 1 is rated for 60 MHz and more. */
#ifndef LINK_IO_SPEED
#define LINK_IO_SPEED 1
#endif

/* The ticks from `now` to `deadline`, and 0 at the deadline and past it. One reading of
   the clock gives a wait both its end and its length: the difference of two later
   readings can be nearly a turn of the counter. */
static inline link_ticks ospi_ticks_left(link_ticks deadline, link_ticks now)
{
    const int32_t left = (int32_t)(deadline - now);

    return left > 0 ? (link_ticks)left : 0u;
}

/* 1 when the peripheral takes a frame of `n_bytes` data bytes whose address phase is
   `addr`: the two together may not pass its device size, which is set to 2^32. */
static inline int ospi_frame_fits(uint32_t addr, uint32_t n_bytes)
{
    return (uint64_t)addr + n_bytes <= ((uint64_t)1 << 32);
}

void ospi_init(int quad);
/* the transport's start and finish. With the DMA mover `data` must lie in the DTCM, which
   is the one memory its channel is set to reach. The finish is LINK_BAD_ARG, with no frame
   sent, for
   a frame the peripheral would refuse (ospi_frame_fits), and LINK_TIMEOUT for one that
   ended with the peripheral's error flag up: it is given up as one that timed out is. */
void ospi_start(const uint8_t head[5], uint8_t *data, uint32_t n_bytes, int write);
int ospi_finish(link_ticks timeout);
/* How the DMA mover waits for a frame's end. Without a hook it polls a flag against the
   clock. With one it calls `wait`, which returns when `wake_from_isr` was called (by the
   mover's handlers) or after `timeout` ticks, whichever comes first; a return too early
   only makes the mover wait again. The mover that polls has no use for either. */
void ospi_wait_hook(void (*wait)(link_ticks timeout), void (*wake_from_isr)(void));

#endif
