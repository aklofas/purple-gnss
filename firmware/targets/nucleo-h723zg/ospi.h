/*
 * OCTOSPI1 of the NUCLEO-H723ZG as the link's mover: indirect mode, the header on one lane,
 * the data on one lane or four. Its build options come from the make command line.
 */
#ifndef OSPI_H
#define OSPI_H

#include <stdint.h>
#include "link_transport.h"

/* The OCTOSPI's kernel clock is rcc_hclk3, 64 MHz; CLK = 64 MHz / (PRESCALER + 1): 14 gives
   4.27 MHz, 3 gives 16 MHz, 2 gives 21.3 MHz, 1 gives 32 MHz. */
#define OSPI_KERNEL_MHZ 64u
#ifndef OSPI_PRESCALER
#define OSPI_PRESCALER 14u
#endif
/* Sample read data half a CLK cycle later. */
#ifndef OSPI_SSHIFT
#define OSPI_SSHIFT 0
#endif
/* How the header's count and check byte go out. 0: as the low half of a 32-bit address
   phase, whose bytes are sent high byte first. 1: as two alternate bytes behind a 16-bit
   address; the reference manual does not say which of ABR's bytes goes first, and this
   build takes it to be the high one (as for the address). The bytes on the wire are meant
   to be the same either way. */
#ifndef OSPI_HEADER_ALT
#define OSPI_HEADER_ALT 0
#endif
/* Drive strength of the data lanes, the GPIO speed setting 0 (slowest edges) to 3 (fastest). */
#ifndef LINK_IO_SPEED
#define LINK_IO_SPEED 1
#endif

void ospi_init(int quad);
/* the transport's start and finish */
void ospi_start(const uint8_t head[5], uint8_t *data, uint32_t n_bytes, int write);
int ospi_finish(link_ticks timeout);

#endif
