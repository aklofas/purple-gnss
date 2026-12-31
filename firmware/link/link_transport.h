/*
 * What the link asks of a board: three calls and a clock rate. The register layer runs every
 * frame as start, then finish with a bound, so the same code serves a mover that polls, one
 * that hands the bytes to a DMA channel and waits for its interrupt, and a host test.
 */
#ifndef LINK_TRANSPORT_H
#define LINK_TRANSPORT_H

#include <stdint.h>

/* Time is a free-running counter of the board's timer. It wraps: two instants are compared
   by the sign of their difference, so no bound may be half the counter's range or more. */
typedef uint32_t link_ticks;

/* What every call of the link returns. */
enum {
    LINK_OK = 0,
    LINK_BAD_CLOSE = 1,     /* a read's closing byte is not the complement of the byte before
                               it: nobody answered (a rejected header, an FPGA in reset) */
    LINK_BAD_CRC = 2,       /* a read's CRC-16 is not that of the header and the words: a
                               damaged frame, or the slave's mark of an underrun */
    LINK_TIMEOUT = 3,       /* a wait for the frame outlasted its bound: it was aborted */
    LINK_BAD_ARG = 4,       /* refused before any frame went out */
    LINK_TORN = 5,          /* a dump's head and tail disagree: nothing was acknowledged */
    LINK_SEEN = 6,          /* the dump taken last came again: acknowledged again */
    LINK_GAP = 7,           /* a dump was handed out and one or more before it were lost */
    LINK_MOVED = 8,         /* a link counter or a measurement sequence moved */
    LINK_SESSION_OVER = 9,  /* the FPGA stopped answering: open a session again */
    LINK_NOT_READY = 10,    /* the FPGA's identity never came */
    LINK_STATE = 11,        /* a register did not read back as written */
    LINK_BUSY = 12          /* a stepped request has frames to go */
};

struct link_transport {
    /* Begin one frame: the five header bytes on lane 0, then `n_bytes` of data on the lanes
       the command's quad bit names: sent from `data` (a write: the words and the CRC-16),
       or, after eight dummy clocks, sampled into `data` (a read: the words, the CRC-16, the
       closing byte). `head` and `data` stay valid until finish returns; a board's
       transport may ask more of where `data` lies, and its header says so. */
    void (*start)(const uint8_t head[5], uint8_t *data, uint32_t n_bytes, int write);
    /* Wait for the frame begun last: LINK_OK, or LINK_TIMEOUT after the frame was aborted
       and the transport made ready for the next one, or LINK_BAD_ARG for a frame the
       board's device cannot carry, of which nothing went out. `timeout`, in ticks, bounds
       each wait of the transport for its device, not the frame: a transport that moves
       the bytes itself and is kept from the processor in mid-frame returns LINK_OK for a
       frame as long as its absence, when it finds the bytes there on its return. */
    int (*finish)(link_ticks timeout);
    link_ticks (*now)(void);
    uint32_t ticks_per_ms;
};

#endif
