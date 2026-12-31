/* The receiver's log: framed binary records that share a console with text lines.

   A frame is the byte OLOG_SYNC, a type byte, the payload's length in 16 bits, the
   payload and a CRC-32 over type, length and payload; everything little endian, nothing
   padded. No text line begins with OLOG_SYNC, and a record or a line is sent whole, so a
   reader takes a capture apart by first bytes and CRCs.

   Each function writes one frame to `out`, which has `room` bytes, and returns the
   frame's length; 0, with nothing written, when the frame does not fit or an epoch says
   it has more cells than OBS_SLOTS. OLOG_MAX bytes hold any frame.

   A double goes out as the eight bytes of its binary64, lowest first; the writer takes
   a double's bytes to be in the order of an integer's, which it asserts where the
   compiler says. */
#ifndef OLOG_H
#define OLOG_H

#include <stddef.h>
#include <stdint.h>

#include "fix.h"
#include "nav.h"
#include "obs.h"

/* the largest payload is an epoch's with every slot's cell, or a fix's where the slots
   are few */
#define OLOG_EPOCH_MAX (OLOG_EPOCH_BYTES + OBS_SLOTS * OLOG_CELL_BYTES)
#define OLOG_MAX       (OLOG_OVERHEAD + (OLOG_EPOCH_MAX > OLOG_FIX_BYTES ? OLOG_EPOCH_MAX : OLOG_FIX_BYTES))

/* A log's first record: the identity word of the image, the sample rate in Hz as a ratio,
   the interval of the epochs in ms, the count of slots. */
struct olog_header {
    uint32_t identity, fs_num, fs_den;
    uint16_t interval_ms;
    uint8_t slots;
};

size_t olog_header(uint8_t *out, size_t room, const struct olog_header *h);

/* An epoch with its observations, a cell's fields as they are. */
size_t olog_epoch(uint8_t *out, size_t room, const struct obs_epoch *e);

/* A block of navigation data and the slot it decoded in: its first dump, the two bits
   before it (bit 1 the earlier) and its ten words. */
size_t olog_block(uint8_t *out, size_t room, unsigned slot, const struct nav_block *b);

size_t olog_fix(uint8_t *out, size_t room, const struct fix *f);

/* An event: its EVT_ code and its slot, OBS_NO_SLOT when it is no slot's. */
size_t olog_event(uint8_t *out, size_t room, unsigned code, unsigned slot);

/* The CRC-32 of n bytes (the polynomial 0x04C11DB7 reflected, as zlib's crc32). */
uint32_t olog_crc(const uint8_t *data, size_t n);

#endif
