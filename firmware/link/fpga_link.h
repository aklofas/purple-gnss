/*
 * Register access to the FPGA receiver core (register map 0x0500, checked frames) through a
 * transport of three calls, so the same code runs on OCTOSPI1 and, with a scripted one, on a
 * host. The layer has one owner: its calls are made from one thread of control.
 * A frame is a five-byte header (command, 16-bit word address, word count, CRC-8 of those
 * four), the words, and a CRC-16 of header and words from the side that sent the words; a
 * read ends in a closing byte, the complement of the CRC's low byte.
 */
#ifndef FPGA_LINK_H
#define FPGA_LINK_H

#include <stdint.h>

#include "fpga_regs.h"
#include "link_transport.h"

#define LINK_MAX_SUMS      8u     /* sums per dump in a build with the data code */
/* the bytes of the longest frame after its header: 256 words, the CRC-16, the closing byte */
#define LINK_FRAME_BYTES   (4u * FPGA_CMD_MAX_WORDS + 3u)

/* The link's limits. A frame may take frame_base_us + frame_word_us for each of its words. */
struct link_config {
    uint32_t read_tries;         /* times a read frame is sent before its failure is returned */
    uint32_t frame_base_us, frame_word_us;
    uint32_t unanswered_limit;   /* consecutive unanswered read frames that end a session */
    uint32_t open_timeout_ms;    /* how long opening a session waits for the identity */
    uint32_t torn_tries;         /* re-reads of a torn dump in one service pass */
    uint32_t set_tries;          /* re-reads of a measurement set whose sequence moved */
};
extern const struct link_config LINK_CONFIG_DEFAULT;

struct link_counters {
    uint16_t rejected;     /* frames rejected by their header */
    uint8_t overruns;      /* requests that came before the last one was served */
    uint8_t underruns;     /* reads whose word was not ready in time */
    uint16_t write_lost;   /* write frames whose last word did not land */
};

/* What link_open found: the image's shape and the counters after the reset. */
struct link_session {
    uint32_t number;         /* 1 for the first session since link_init */
    uint32_t n_channels;     /* 1 to 32 */
    uint32_t n_sums;         /* 6, or 8 in a build with the data code */
    uint32_t n_inputs;       /* 1 or 2 */
    uint32_t code_len_max;
    uint32_t build_id;
    uint32_t input_fmt;      /* INPUT_FMT as the reset left it */
    struct link_counters baseline;
};

/* What a slot is programmed with. `code` and `data_code` hold 32 chips a word, bit i of
   word w chip 32 w + i, set for a chip of -1: (code_len + 31) / 32 words each. */
struct link_slot_cfg {
    uint8_t input;               /* the sample input, under the image's N_INPUTS */
    uint32_t code_len;           /* chips per code period, 4 to the image's CODE_LEN_MAX */
    const uint32_t *code;
    const uint32_t *data_code;   /* NULL: none; only in an image with eight sums */
    uint32_t code_step_hi, carr_step, code_step;
    uint32_t carr_phase, code_frac, code_chip;
    uint32_t integ;              /* code periods per dump, 1 to 20 */
};

/* A slot's programming under way, a frame at a time. */
struct link_slot_job {
    int k;
    const struct link_slot_cfg *cfg;   /* stays the caller's until the job ends */
    /* the job's own */
    int state, result;
    uint32_t index, word;
    int data;
    struct link_counters before;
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

/* `frame` is the caller's buffer of LINK_FRAME_BYTES, where a mover that needs it reaches
   it; `transport` and `config` are kept by reference. */
void link_init(const struct link_transport *transport, uint8_t *frame, int quad,
               const struct link_config *config);
/* Any number of words as frames of at most 256, each sent up to read_tries times and for
   no longer than that many frames may take. LINK_OK and the words; LINK_BAD_CLOSE,
   LINK_BAD_CRC or LINK_TIMEOUT, the last failure of the frame that never passed (`words` is
   untouched from that frame on); LINK_BAD_ARG, before any frame, for no words or for a
   burst with auto-increment that would pass address 0xFFFF. A value is data only with
   LINK_OK: zero is a value like any other. */
int link_read(uint16_t addr, uint32_t *words, uint32_t n, int incr);
/* Any number of words as frames of at most 256, each with its CRC-16; with a fixed address
   every frame goes to the same one. LINK_OK when every frame went out; LINK_TIMEOUT from
   the frame that did not (the frames after it are not sent); LINK_BAD_ARG, before any
   frame, for no words or for a burst with auto-increment that would pass address 0xFFFF.
   A write has no reply: whether it landed is in the link's counters. */
int link_write(uint16_t addr, const uint32_t *words, uint32_t n, int incr);
/* read frames that failed their check or ran out of time since link_init */
uint32_t link_read_failures(void);
/* n_sums: the build's N_SUMS; last: the count of the dump taken last from this slot, 0 for
   none since the reset */
int link_read_dump(int k, uint32_t n_sums, uint32_t last, struct dump *d);
void link_read_measurement(int k, struct measurement *m);
/* Begin a session: wait for the FPGA's identity (ID and VERSION right, looked at every
   10 ms for open_timeout_ms at most), write a soft reset and make sure that it landed, read
   the image's shape and the counters. Every setting is to be written again after it.
   LINK_OK and `s`; LINK_NOT_READY when the identity never came; LINK_STATE when the reset
   did not show; LINK_BAD_ARG for a shape this code does not serve; or a read's failure.
   `s` is set only with LINK_OK. This call waits. */
int link_open(struct link_session *s);
/* 1 once unanswered_limit read frames in a row had no answer (a closing byte that is not
   one, or no end in time): the FPGA was reset, reloaded or unplugged, and what it held is
   gone. Every read and write then returns LINK_SESSION_OVER until link_open succeeds. */
int link_session_over(void);

/* Program slot k and enable it, in the order the core asks for: the slot read as disabled,
   the code length, the code and the data code (the write address read back before each
   block), the steps, the phases, the integration length, and then the enable on its input,
   read back. The slot must not have run since the session's reset. LINK_OK: enabled.
   LINK_STATE: the slot was enabled already, or a word did not read back as written (an
   enable that does not show is not written again). LINK_MOVED: a link counter moved while
   the words went out, and nothing was enabled. LINK_BAD_ARG, before any frame: a slot, an
   input, a code length or an integration length the image does not have, or a data code
   for an image without one. LINK_SESSION_OVER: no session. Or a read's failure. */
int link_slot_program(int k, const struct link_slot_cfg *cfg);
/* The same a frame at a time, for a caller that has other work between frames:
   link_slot_step sends the job's next frame, with at most words_max code words (1 to 256
   are sent), and returns LINK_BUSY until the job's result is in, then the result. */
void link_slot_begin(struct link_slot_job *j, int k, const struct link_slot_cfg *cfg);
int link_slot_step(struct link_slot_job *j, uint32_t words_max);

/* The slave's counters of what went wrong on the link, from LINK_STATUS and LINK_STATUS2.
   A read's status; `out` is set only with LINK_OK, so a failed read is never a reading in
   which nothing moved. */
int link_counters(struct link_counters *out);
/* 1 when a count that can mean a lost write differs between two readings: rejected frames,
   request overruns, write frames whose last word did not land. */
int link_counters_moved(const struct link_counters *before, const struct link_counters *after);

#endif
