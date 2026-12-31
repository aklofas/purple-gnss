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

/* the bytes of the longest frame after its header: 256 words, the CRC-16, the closing byte */
#define LINK_FRAME_BYTES   (4u * FPGA_CMD_MAX_WORDS + 3u)

/* The link's limits. A frame may take frame_base_us + frame_word_us for each of its words.
   Of the three counts of tries, read_tries is every time a frame is sent; torn_tries and
   set_tries count the repeats after a first attempt. */
struct link_config {
    uint32_t read_tries;         /* times a read frame is sent before its failure is returned */
    uint32_t frame_base_us, frame_word_us;
    uint32_t unanswered_limit;   /* consecutive unanswered read frames that end a session */
    uint32_t open_timeout_ms;    /* how long opening a session waits for the identity */
    uint32_t torn_tries;         /* re-reads of a torn dump in one service of its slot */
    uint32_t set_tries;          /* re-reads of a measurement set whose sequence moved */
    uint32_t uncovered_max;      /* step pairs a slot may have sent since the last check of
                                    the link counters before a further one checks first */
};
extern const struct link_config LINK_CONFIG_DEFAULT;

struct link_counters {
    uint16_t rejected;     /* frames rejected by their header */
    uint8_t overruns;      /* frames in which a request found no room on its way to the
                              fabric clock */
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
    uint32_t code_step_hi, carr_step, code_step;   /* code_step_hi: bits 33:32 of the code step */
    uint32_t carr_phase, code_frac, code_chip;     /* code_chip: quarter chips, under 4 code_len */
    uint32_t integ;              /* code periods per dump, 1 to 20 */
};

/* A slot's programming under way, a frame at a time. */
struct link_slot_job {
    int k;
    const struct link_slot_cfg *cfg;   /* stays the caller's until the job ends */
    /* the job's own */
    int state, result;
    uint32_t session, index, word;
    int data;
    struct link_counters before;
};

uint8_t link_crc8(const uint8_t *p, uint32_t n);                 /* polynomial 0x07 from 0xFF */
uint16_t link_crc16(uint16_t crc, const uint8_t *p, uint32_t n); /* polynomial 0x1021; start 0xFFFF */

/* `frame` is the caller's buffer of LINK_FRAME_BYTES, where a mover that needs it reaches
   it; `transport` and `config` are kept by reference. LINK_OK, or LINK_BAD_ARG for a
   configuration the link cannot keep: read_tries of 0, a clock of no ticks, or a bound
   that is half the counter's range or more in ticks (the time of a frame of 256 words,
   read_tries of those, the open timeout). After LINK_BAD_ARG link_open returns it too,
   and every read and write LINK_SESSION_OVER, without a frame.

   After LINK_OK frames go out: a read or a write before the first link_open is sent as
   it is. A program opens a session first, because a core that is coming out of its
   configuration takes a frame from wherever it stands; only the calls that act on a
   session (a slot's programming, the service) refuse without one. */
int link_init(const struct link_transport *transport, uint8_t *frame, int quad,
              const struct link_config *config);
/* Any number of words as frames of at most 256, each sent up to read_tries times. No
   further try begins once the tries so far have taken as long as read_tries frames may
   take: the time is looked at between two tries, and a try under way is not cut short.
   LINK_OK and the words; LINK_BAD_CLOSE, LINK_BAD_CRC or LINK_TIMEOUT, the last failure
   of the frame that never passed (`words` is untouched from that frame on); LINK_BAD_ARG,
   before any frame and before the session is looked at, for no words or for a burst with
   auto-increment that would pass address 0xFFFF; LINK_SESSION_OVER without a frame when
   the session is over, and in place of its own failure for the frame that ended it. A
   value is data only with LINK_OK: zero is a value like any other. */
int link_read(uint16_t addr, uint32_t *words, uint32_t n, int incr);
/* Any number of words as frames of at most 256, each with its CRC-16; with a fixed address
   every frame goes to the same one. LINK_OK when every frame went out; LINK_TIMEOUT from
   the frame that did not (the frames after it are not sent); LINK_BAD_ARG, before any
   frame and before the session is looked at, for no words or for a burst with
   auto-increment that would pass address 0xFFFF; LINK_SESSION_OVER without a frame when
   the session is over. A write has no reply: whether it landed is in the link's counters. */
int link_write(uint16_t addr, const uint32_t *words, uint32_t n, int incr);
/* Read frames that failed their check or ran out of time since link_init: every frame of
   link_read and of the calls built on it, and the read frame that the diagnostics' header
   sends once. A frame sent as raw bytes is counted nowhere: its caller has its status. */
uint32_t link_read_failures(void);
/* Begin a session: wait for the FPGA's identity (ID and VERSION right, looked at every
   10 ms; the wait ends at the first look that fails open_timeout_ms or more after it
   began), write a soft reset and make sure that it landed, read the image's shape and the
   counters. Every setting is to be written again after it. The call ends the session that
   was open, whatever it returns: after a failure every read and write returns
   LINK_SESSION_OVER until a link_open succeeds.
   LINK_OK and `s`; LINK_NOT_READY when the identity never came; LINK_STATE when the reset
   did not show; LINK_BAD_ARG for a shape this code does not serve (channels, sums, inputs
   or a code length outside the map's, or more than one epoch a code period); or a read's
   failure.
   `s` is set only with LINK_OK. This call waits. */
int link_open(struct link_session *s);
/* 1 once unanswered_limit read frames in a row had no answer (a closing byte that is not
   one, or no end in time): the FPGA was reset, reloaded or unplugged, and what it held is
   gone. Every read and write then returns LINK_SESSION_OVER until link_open succeeds. */
int link_session_over(void);

/* Program slot k and enable it, in the order the core asks for: the slot read as disabled,
   the code length, read back, the code and the data code (the write address read back
   before a code's first block and after every block, where it has counted the words that
   landed), the steps, the phases, the integration length, read back, and then the enable
   on its input, read back. The slot must not have run since the session's reset. LINK_OK:
   enabled. LINK_STATE: the slot was enabled already, or a word did not read back as
   written (an enable that does not show is not written again; a frame damaged on the way
   ends the job here when it carried a word that reads back, before the counters are
   looked at). LINK_MOVED: a link counter moved while the words went out, and nothing was
   enabled. LINK_BAD_ARG, before any frame: a slot, an input, a code length or an
   integration length the image does not have, a data code for an image without one, a code
   phase past the code's end, or a code step past its 34 bits. LINK_SESSION_OVER: no
   session. Or a read's failure.

   Two things are programmed as given. A slot without a data code in an image with eight
   sums keeps whatever the data code's memory held, which a reset does not clear: its two
   data sums are then of chips nobody chose. And a code step of zero is written as it is,
   a code that does not advance, with its period unknown to the service. */
int link_slot_program(int k, const struct link_slot_cfg *cfg);
/* The same a frame at a time, for a caller that has other work between frames:
   link_slot_step sends the job's next frame, with at most words_max code words (1 to 256
   are sent), and returns LINK_BUSY until the job's result is in, then the result. A job
   belongs to the session it took its first step in: stepped after another link_open it
   ends with LINK_SESSION_OVER and sends nothing. */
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
