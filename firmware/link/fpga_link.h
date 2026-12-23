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

#define LINK_ID_EXPECTED      0x50474E53u
#define LINK_VERSION_EXPECTED 0x001F0500u

/* Command byte: bit 7 write, bit 6 auto-increment the word address, bit 5 data on four
   lanes, bits 4:0 a signature that a frame shifted by up to three clocks does not carry,
   and neither does a command of the frame format before this one (0x16). */
#define LINK_CMD_SIGNATURE 0x01u
#define LINK_CMD_WRITE     0x80u
#define LINK_CMD_INCR      0x40u
#define LINK_CMD_QUAD      0x20u
#define LINK_MAX_WORDS     256u   /* words per frame; the count byte is the number modulo 256 */
#define LINK_READ_TRIES    4u     /* a read frame that fails its check is sent again three times */

/* global block */
#define R_ID            0x0000u
#define R_VERSION       0x0001u
#define R_CTRL          0x0002u
#define R_STATUS        0x0003u
#define R_SAMPLE_CNT_LO 0x0004u
#define R_DUMP_PENDING  0x0006u
#define R_MEAS_TRIG     0x0008u
#define R_N_CHANNELS    0x000Au
#define R_PLAYBACK_CTRL 0x000Bu
#define R_PLAYBACK_LEN  0x000Cu
#define R_MEAS_SEQ      0x000Eu
#define R_LINK_STATUS   0x000Fu
#define R_CODE_LEN_MAX  0x0010u   /* chips of code memory per code: 10230, or 1023 in a ca build */
#define R_N_SUMS        0x0011u   /* correlator sums per dump: 8 with the data code, 6 in a ca build */
#define R_CODE_EPOCHS   0x0012u   /* epochs per code period */
#define R_BUILD_ID      0x0013u   /* 31:4 the commit's first seven digits, bit 0 uncommitted changes */
#define R_N_INPUTS      0x0014u
#define R_INPUT_FMT     0x0015u   /* bit i: input i's samples are complex, one bit per part */
#define R_LINK_STATUS2  0x0016u   /* 15:0 write frames whose last word did not land */
#define R_DUMP_ACK(k)   ((uint16_t)(0x0040u + (uint32_t)(k)))   /* written with the dump's count */
#define R_PB_ADDR(i)    ((uint16_t)(0x0100u + (uint32_t)(i) * 0x10u))   /* input i's playback memory */
#define R_PB_DATA(i)    ((uint16_t)(0x0101u + (uint32_t)(i) * 0x10u))
#define R_EVT_CTRL      0x0200u
#define R_EVT_SEQ       0x0201u
#define R_EVT_SAMPLE_LO 0x0202u
#define R_EVT_SAMPLE_HI 0x0203u
#define R_EVT_MISSED    0x0204u
#define CTRL_ENABLE          1u
#define CTRL_RESET           2u
#define CTRL_SOURCE_PLAYBACK 4u
#define STATUS_PB_DONE       4u

/* channel block: slot k from 0x1000 + k * 0x100, 32 slots */
#define CH(k, off)        ((uint16_t)(0x1000u + (uint32_t)(k) * 0x100u + (off)))
#define C_CTRL            0x00u
/* CH_CTRL: bit 0 enable, bit 1 restart the integration (reads 0), bits 3:2 the sample input */
#define CH_CTRL_WORD(enable, input, restart) \
    ((uint32_t)((enable) ? 1u : 0u) | ((restart) ? 2u : 0u) | ((uint32_t)(input) << 2))
#define C_CARR_STEP       0x03u
#define C_CODE_STEP       0x04u
#define C_CARR_PHASE      0x05u
#define C_CODE_PHASE_FRAC 0x06u
#define C_CODE_CHIP       0x07u
#define C_CODE_WR_ADDR    0x09u
#define CODE_WR_DATA_CODE 0x200u  /* the CODE_WR_ADDR bit that selects the data code's memory */
#define C_CODE_WR_DATA    0x0Au
#define C_DUMP_CNT        0x0Bu
#define C_DUMP_MISSED     0x0Cu
#define C_INTEG           0x0Du
#define C_CODE_STEP_HI    0x0Eu
#define C_DUMP_BURST      0x0Fu   /* the count, IE QE IP QP IL QL (and IPD QPD with N_SUMS = 8), the tail */
#define C_MEAS_BURST      0x30u   /* code fraction, quarter-chip index, carrier phase, dump count, sample lo, hi */
#define C_CODE_LEN        0x36u   /* chips per code period of this channel, written while disabled */
#define LINK_MAX_SUMS     8u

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
