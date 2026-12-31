/* The receiver's log, byte for byte the model's (fpgamodel.obslog). */
#include "olog.h"

#include <float.h>
#include <string.h>

#include "obs_consts.h"

_Static_assert(OLOG_FIX_BYTES == 7u + 4u * FIX_SYSTEMS + 8u * (7u + FIX_SYSTEMS),
               "a fix's record holds a word of satellites and a clock for each system");
_Static_assert(OLOG_BLOCK_BYTES == 11u + 4u * NAV_WORDS, "a block's record holds its words");
_Static_assert(OBS_SLOTS <= 0xFFu, "an epoch's count of cells is a byte");
_Static_assert(sizeof(double) == 8 && DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024,
               "a double is a binary64");
#ifdef __FLOAT_WORD_ORDER__
_Static_assert(__FLOAT_WORD_ORDER__ == __BYTE_ORDER__,
               "a double's bytes are in the order of an integer's");
#endif
_Static_assert(OLOG_FIX_BYTES >= OLOG_BLOCK_BYTES && OLOG_FIX_BYTES >= OLOG_HEADER_BYTES
               && OLOG_FIX_BYTES >= OLOG_EVENT_BYTES, "OLOG_MAX holds every kind of frame");

uint32_t olog_crc(const uint8_t *data, size_t n)
{
    uint32_t crc = 0xFFFFFFFFu;

    for (size_t i = 0; i < n; i++) {
        crc ^= data[i];
        for (int k = 0; k < 8; k++)
            crc = crc >> 1 ^ (0xEDB88320u & (0u - (crc & 1u)));
    }
    return ~crc;
}

static uint8_t *put8(uint8_t *p, unsigned v)
{
    p[0] = (uint8_t)v;
    return p + 1;
}

static uint8_t *put16(uint8_t *p, unsigned v)
{
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
    return p + 2;
}

static uint8_t *put32(uint8_t *p, uint32_t v)
{
    return put16(put16(p, v & 0xFFFFu), v >> 16);
}

static uint8_t *put64(uint8_t *p, uint64_t v)
{
    return put32(put32(p, (uint32_t)v), (uint32_t)(v >> 32));
}

static uint8_t *put_double(uint8_t *p, double v)
{
    uint64_t bits;

    memcpy(&bits, &v, sizeof bits);
    return put64(p, bits);
}

/* Begin a frame of type `kind` around n bytes of payload: where the payload goes, NULL
   when the frame does not fit. */
static uint8_t *begin(uint8_t *out, size_t room, unsigned kind, size_t n)
{
    if (room < n + OLOG_OVERHEAD)
        return NULL;
    return put16(put8(put8(out, OLOG_SYNC), kind), (unsigned)n);
}

/* Close the frame at `out` after its payload's last byte: its length. */
static size_t end(uint8_t *out, const uint8_t *p)
{
    const size_t n = (size_t)(p - out);

    put32(out + n, olog_crc(out + 1, n - 1));
    return n + 4u;
}

size_t olog_header(uint8_t *out, size_t room, const struct olog_header *h)
{
    uint8_t *p = begin(out, room, OLOG_REC_HEADER, OLOG_HEADER_BYTES);

    if (p == NULL)
        return 0;
    p = put16(p, OLOG_FORMAT);
    p = put32(p, h->identity);
    p = put32(p, h->fs_num);
    p = put32(p, h->fs_den);
    p = put16(p, h->interval_ms);
    p = put8(p, h->slots);
    return end(out, p);
}

size_t olog_epoch(uint8_t *out, size_t room, const struct obs_epoch *e)
{
    uint8_t *p;

    if (e->count > OBS_SLOTS) /* more cells than an epoch holds */
        return 0;
    p = begin(out, room, OLOG_REC_EPOCH, OLOG_EPOCH_BYTES + e->count * OLOG_CELL_BYTES);
    if (p == NULL)
        return 0;
    p = put64(p, e->seq);
    p = put64(p, e->sample);
    p = put32(p, e->ms);
    p = put16(p, e->week);
    p = put8(p, e->count);
    for (unsigned i = 0; i < e->count; i++) {
        const struct obs_cell *c = &e->cell[i];

        p = put8(p, c->system);
        p = put8(p, c->prn);
        p = put8(p, c->signal);
        p = put8(p, c->flags);
        p = put16(p, c->causes);
        p = put_double(p, c->pseudorange);
        p = put_double(p, c->phase);
        p = put_double(p, c->doppler);
        p = put_double(p, c->cn0);
    }
    return end(out, p);
}

size_t olog_block(uint8_t *out, size_t room, unsigned slot, const struct nav_block *b)
{
    uint8_t *p = begin(out, room, OLOG_REC_BLOCK, OLOG_BLOCK_BYTES);

    if (p == NULL)
        return 0;
    p = put8(p, slot);
    p = put8(p, b->prn);
    p = put64(p, b->first_dump);
    p = put8(p, (unsigned)b->d29 << 1 | b->d30);
    for (unsigned i = 0; i < NAV_WORDS; i++)
        p = put32(p, b->words[i]);
    return end(out, p);
}

size_t olog_fix(uint8_t *out, size_t room, const struct fix *f)
{
    uint8_t *p = begin(out, room, OLOG_REC_FIX, OLOG_FIX_BYTES);
    unsigned i;

    if (p == NULL)
        return 0;
    p = put32(p, f->ms);
    p = put16(p, f->week);
    p = put8(p, f->status);
    for (i = 0; i < FIX_SYSTEMS; i++)
        p = put32(p, f->used[i]);
    for (i = 0; i < 3; i++)
        p = put_double(p, f->position[i]);
    for (i = 0; i < FIX_SYSTEMS; i++)
        p = put_double(p, f->clock[i]);
    for (i = 0; i < 3; i++)
        p = put_double(p, f->velocity[i]);
    p = put_double(p, f->drift);
    return end(out, p);
}

size_t olog_event(uint8_t *out, size_t room, unsigned code, unsigned slot)
{
    uint8_t *p = begin(out, room, OLOG_REC_EVENT, OLOG_EVENT_BYTES);

    if (p == NULL)
        return 0;
    p = put8(p, code);
    p = put8(p, slot);
    return end(out, p);
}
