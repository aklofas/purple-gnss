/*
 * Checked register access for the board-test programs. A call that failed prints a line
 * (READ_FAILED or WRITE_FAILED, the address, the status) and is counted: a pass with such a
 * line has failed, whatever its values look like.
 */
#ifndef REPORT_H
#define REPORT_H

#include <stdint.h>

uint32_t rd(uint16_t addr);            /* one register; 0 after a failure */
void wr(uint16_t addr, uint32_t v);
void wrn(uint16_t addr, const uint32_t *words, uint32_t n);   /* a burst to one address */
/* The link's counters as the two words the FPGA keeps them in, LINK_STATUS and
   LINK_STATUS2; both 0 after a failure. */
void counter_words(uint32_t *status, uint32_t *status2);
/* Print and count a failure of another call on `addr`. */
void report_failure(const char *what, uint32_t addr, int status);
uint32_t report_failures(void);        /* failures since the program started */

#endif
