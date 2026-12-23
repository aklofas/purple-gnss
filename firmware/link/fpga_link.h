/*
 * Register access to the FPGA receiver core (register map 0x0500, checked frames) through a
 * transfer function, so the same code runs on OCTOSPI1 and, with a fake transfer, on a host.
 * A frame is a five-byte header (command, 16-bit word address, word count, CRC-8 of those
 * four), the words, and a CRC-16 of header and words from the side that sent the words; a
 * read ends in a closing byte, the complement of the CRC's low byte.
 */
#ifndef FPGA_LINK_H
#define FPGA_LINK_H

#include <stdint.h>

#include "fpga_regs.h"

#define LINK_READ_TRIES    4u     /* a read frame that fails its check is sent again three times */
#define LINK_MAX_SUMS      8u     /* sums per dump in a build with the data code */

/* One frame: the five header bytes on lane 0, then `n_bytes` of data on the lanes the
   command's quad bit names: sent from `data` (a write: the words and the CRC-16), or, after
   eight dummy clocks, sampled into `data` (a read: the words, the CRC-16, the closing
   byte). */
typedef void (*link_xfer_fn)(const uint8_t head[5], uint8_t *data, uint32_t n_bytes, int write);

enum {
    LINK_OK = 0,
    LINK_BAD_CLOSE = 1,   /* the closing byte is not the complement of the byte before it:
                             nobody answered (a rejected header, an FPGA in reset) */
    LINK_BAD_CRC = 2      /* the CRC-16 is not that of the header and the words: a damaged
                             frame, or the slave's mark of an underrun */
};

struct dump {
    uint32_t count;     /* DUMP_CNT: 1 for the first dump after a reset */
    int32_t ie, qe, ip, qp, il, ql;
    int32_t ipd, qpd;   /* the data code's prompt sums; 0 from a build with six sums */
};

struct measurement {
    uint32_t code_frac, code_chip, carr_phase, dump_cnt;
    uint64_t sample;
};

enum {
    LINK_DUMP_OK = 0,      /* *d holds a new dump, acknowledged by its count */
    LINK_DUMP_TORN = 1,    /* head and tail disagree: nothing in *d, nothing acknowledged, read again */
    LINK_DUMP_SEEN = 2,    /* the count taken last came again: acknowledged again, nothing in *d */
    LINK_DUMP_BAD_SUMS = 3, /* n_sums is neither 6 nor 8: nothing was read */
    LINK_DUMP_LINK = 4      /* the burst failed its frame check on every try: nothing in *d,
                               nothing acknowledged */
};

uint8_t link_crc8(const uint8_t *p, uint32_t n);                 /* polynomial 0x07 from 0xFF */
uint16_t link_crc16(uint16_t crc, const uint8_t *p, uint32_t n); /* polynomial 0x1021; start 0xFFFF */
void link_header(uint8_t head[5], uint8_t cmd, uint16_t addr, uint32_t n);   /* n: 1 to 256 */

void link_init(link_xfer_fn xfer, int quad);
/* one read frame of 1 to 256 words, sent once: LINK_OK and the words, or what failed */
int link_read_frame(uint16_t addr, uint32_t *words, uint32_t n, int incr);
/* any number of words as frames of at most 256, each sent up to LINK_READ_TRIES times:
   LINK_OK, or the failure of the frame that never passed (the words from it on are not set) */
int link_read(uint16_t addr, uint32_t *words, uint32_t n, int incr);
/* any number of words as frames of at most 256 words, each with its CRC-16; with a fixed
   address every frame goes to the same one */
void link_write(uint16_t addr, const uint32_t *words, uint32_t n, int incr);
uint32_t link_read1(uint16_t addr);   /* 0 when the read failed on every try */
void link_write1(uint16_t addr, uint32_t value);
uint32_t link_read_failures(void);    /* read frames that failed their check since link_init */
/* n_sums: the build's N_SUMS; last: the count of the dump taken last from this slot, 0 for
   none since the reset */
int link_read_dump(int k, uint32_t n_sums, uint32_t last, struct dump *d);
void link_read_measurement(int k, struct measurement *m);
uint32_t link_status(void);   /* 15:0 rejected frames, 23:16 request overruns, 31:24 read underruns */
uint32_t link_status2(void);  /* 15:0 write frames whose last word did not land */

#endif
