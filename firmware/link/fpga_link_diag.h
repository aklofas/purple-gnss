/*
 * Frames built by hand, for a program that tests the link itself: a header with any command
 * byte, one read frame sent once, a frame as its raw bytes. Nothing that uses the receiver
 * needs them; each checks its size and nothing else: a frame goes out whether a session is
 * open or over. A read frame sent here is counted like any other, in link_read_failures
 * and among the unanswered frames that end a session; a raw frame is counted nowhere.
 */
#ifndef FPGA_LINK_DIAG_H
#define FPGA_LINK_DIAG_H

#include "fpga_link.h"

/* The five header bytes of a frame of `n` words: LINK_BAD_ARG unless n is 1 to 256. */
int link_diag_header(uint8_t head[5], uint8_t cmd, uint16_t addr, uint32_t n);
/* One read frame of 1 to 256 words, sent once: LINK_OK and the words, what failed, or
   LINK_BAD_ARG for another count. */
int link_diag_read_frame(uint16_t addr, uint32_t *words, uint32_t n, int incr);
/* One frame as its bytes: `head` as given, then `n_bytes` sent from `data` or, after the
   dummy clocks, sampled into it. LINK_OK, LINK_TIMEOUT, or LINK_BAD_ARG for no bytes or
   more than LINK_FRAME_BYTES. */
int link_diag_raw(const uint8_t head[5], uint8_t *data, uint32_t n_bytes, int write);

#endif
