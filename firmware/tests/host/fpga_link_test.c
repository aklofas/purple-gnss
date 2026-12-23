/* Host test of the register layer against a scripted transfer function and against frames
   written from the reference code (frame_vectors.h, from gen_vectors.py). */
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "fpga_link.h"
#include "frame_vectors.h"

#define MAX_DATA (4u * FPGA_CMD_MAX_WORDS + 3u)
struct call { uint8_t head[5]; uint32_t n_bytes; int write; uint8_t data[MAX_DATA]; };
static struct call calls[32];
static int n_calls;
static uint32_t served[1024];   /* words handed out by reads, in order */
static int n_served, next_served;
/* what the slave does with read number i of a script */
enum { GOOD, ZEROS, EIGHTS, FLIPPED, UNDERRUN };
static int reply_kind[32];
static int n_reads;

static uint32_t call_n(int i)
{
    return calls[i].head[3] ? calls[i].head[3] : 256u;
}

/* The slave of the fake link: a read is answered with the scripted words under the frame's
   CRC-16 and closing byte, or with one of the failures. */
static void fake_xfer(const uint8_t head[5], uint8_t *data, uint32_t n_bytes, int write)
{
    struct call *c;

    assert(n_calls < 32 && n_bytes <= MAX_DATA);
    c = &calls[n_calls++];
    memcpy(c->head, head, 5);
    c->n_bytes = n_bytes;
    c->write = write;
    if (write) {
        memcpy(c->data, data, n_bytes);
        return;
    }
    uint32_t n = (n_bytes - 3u) / 4u;
    int kind = reply_kind[n_reads++];
    uint16_t crc;

    assert(n_bytes == 4u * n + 3u && n == (head[3] ? head[3] : 256u));
    if (kind == ZEROS || kind == EIGHTS) {
        memset(data, kind == ZEROS ? 0x00 : 0x88, n_bytes);
        return;
    }
    for (uint32_t i = 0; i < n; i++) {
        uint32_t w = 0;
        if (kind != UNDERRUN) {
            assert(next_served < n_served);
            w = served[next_served++];
        }
        data[4u * i] = (uint8_t)(w >> 24); data[4u * i + 1u] = (uint8_t)(w >> 16);
        data[4u * i + 2u] = (uint8_t)(w >> 8); data[4u * i + 3u] = (uint8_t)w;
    }
    crc = link_crc16(link_crc16(0xFFFFu, head, 5), data, 4u * n);
    if (kind == UNDERRUN) {
        crc = (uint16_t)~crc;
    }
    data[4u * n] = (uint8_t)(crc >> 8);
    data[4u * n + 1u] = (uint8_t)crc;
    data[4u * n + 2u] = (uint8_t)~crc;
    if (kind == FLIPPED) {
        data[1] ^= 0x10u;
        next_served -= (int)n;   /* the words are served again on the next try */
    }
}

static void script(const uint32_t *words, int n)
{
    if (n) {
        memcpy(served, words, (size_t)n * sizeof words[0]);
    }
    n_served = n; next_served = 0; n_calls = 0; n_reads = 0;
    memset(reply_kind, 0, sizeof reply_kind);
}

/* call i: its command, address, count and direction, under a right check byte */
static void expect_call(int i, uint8_t cmd, uint16_t addr, uint32_t n, int write)
{
    assert(i < n_calls);
    assert(calls[i].head[0] == cmd && calls[i].head[1] == (addr >> 8) && calls[i].head[2] == (addr & 0xFFu));
    assert(call_n(i) == n && calls[i].write == write);
    assert(calls[i].head[4] == link_crc8(calls[i].head, 4));
    assert(calls[i].n_bytes == 4u * n + (write ? 2u : 3u));
}

/* the first word of write call i, and that the call ends in the CRC-16 of its header and words */
static uint32_t first_word(int i)
{
    const uint8_t *d = calls[i].data;
    uint32_t n = call_n(i);
    uint16_t crc = link_crc16(link_crc16(0xFFFFu, calls[i].head, 5), d, 4u * n);

    assert(calls[i].write && d[4u * n] == (uint8_t)(crc >> 8) && d[4u * n + 1u] == (uint8_t)crc);
    return ((uint32_t)d[0] << 24) | ((uint32_t)d[1] << 16) | ((uint32_t)d[2] << 8) | d[3];
}

/* a transfer function that plays one read vector back */
static const struct vec *playing;
static void vector_xfer(const uint8_t head[5], uint8_t *data, uint32_t n_bytes, int write)
{
    assert(!write && memcmp(head, playing->bytes, 5) == 0 && n_bytes == playing->n_bytes - 5u);
    memcpy(data, playing->bytes + 5, n_bytes);
}

int main(void)
{
    static uint32_t big[600], back[600];
    uint32_t w[10] = {0};
    uint8_t head[5];
    struct dump d;
    struct measurement m;

    /* the two CRCs and the header against the reference code */
    assert(link_crc8((const uint8_t *)"123456789", 9) == VEC_CRC8_CHECK);
    assert(link_crc16(0xFFFFu, (const uint8_t *)"123456789", 9) == VEC_CRC16_CHECK);
    assert(FPGA_VERSION_ALL == VEC_VERSION);
    link_header(head, 0x81, 0x0101, 256);
    assert(memcmp(head, long_head, 5) == 0 && head[3] == 0);

    /* every write vector: the bytes link_write sends are the reference frame */
    for (unsigned v = 0; v < sizeof write_vectors / sizeof write_vectors[0]; v++) {
        const struct vec *x = &write_vectors[v];
        link_init(fake_xfer, x->cmd & FPGA_CMD_QUAD);
        script(NULL, 0);
        link_write(x->addr, x->words, x->n, x->cmd & FPGA_CMD_INCR);
        assert(n_calls == 1 && calls[0].write && calls[0].n_bytes == x->n_bytes - 5u);
        assert(memcmp(calls[0].head, x->bytes, 5) == 0);
        assert(memcmp(calls[0].data, x->bytes + 5, x->n_bytes - 5u) == 0);
    }

    /* every read vector: the reference reply is taken, and the slave's underrun mark is a
       CRC failure with a closing byte that passes */
    for (unsigned v = 0; v < sizeof read_vectors / sizeof read_vectors[0]; v++) {
        const struct vec *x = &read_vectors[v];
        uint32_t got[8] = {0};
        int result;

        playing = x;
        link_init(vector_xfer, x->cmd & FPGA_CMD_QUAD);
        result = link_read_frame(x->addr, got, x->n, x->cmd & FPGA_CMD_INCR);
        if (v == VEC_UNDERRUN) {
            assert(result == LINK_BAD_CRC);
        } else {
            assert(result == LINK_OK && memcmp(got, x->words, x->n * sizeof got[0]) == 0);
        }
    }

    /* a frame of 256 words: count byte 0, and the reference CRC */
    for (uint32_t i = 0; i < 600; i++) {
        big[i] = i * VEC_LONG_MUL + VEC_LONG_ADD;
    }
    link_init(fake_xfer, 0);
    script(NULL, 0);
    link_write(0x0101, big, 256, 0);
    assert(n_calls == 1 && memcmp(calls[0].head, long_head, 5) == 0);
    assert(calls[0].n_bytes == 1026 && memcmp(calls[0].data + 1024, long_crc, 2) == 0);

    /* longer bursts go as frames of at most 256 words: to the same address when it is
       fixed, 256 further on with auto-increment */
    script(NULL, 0);
    link_write(0x0101, big, 600, 0);
    assert(n_calls == 3);
    expect_call(0, 0x81, 0x0101, 256, 1);
    expect_call(1, 0x81, 0x0101, 256, 1);
    expect_call(2, 0x81, 0x0101, 88, 1);
    assert(first_word(0) == big[0] && first_word(1) == big[256] && first_word(2) == big[512]);
    script(NULL, 0);
    link_write(0x0040, big, 257, 1);
    assert(n_calls == 2);
    expect_call(0, 0xC1, 0x0040, 256, 1);
    expect_call(1, 0xC1, 0x0140, 1, 1);
    assert(first_word(1) == big[256]);
    script(big, 600);
    assert(link_read(0x2000, back, 600, 1) == LINK_OK);
    assert(n_calls == 3 && memcmp(back, big, sizeof big) == 0);
    expect_call(0, 0x41, 0x2000, 256, 0);
    expect_call(1, 0x41, 0x2100, 256, 0);
    expect_call(2, 0x41, 0x2200, 88, 0);
    assert(link_read_failures() == 0);

    /* a read nobody answers: lanes at rest fail on the closing byte, on every try */
    link_init(fake_xfer, 0);
    script(NULL, 0);
    reply_kind[0] = reply_kind[1] = reply_kind[2] = reply_kind[3] = ZEROS;
    w[0] = 77;
    assert(link_read(0x0000, w, 1, 0) == LINK_BAD_CLOSE);
    assert(n_calls == (int)LINK_READ_TRIES && link_read_failures() == LINK_READ_TRIES && w[0] == 77);
    script(NULL, 0);
    reply_kind[0] = reply_kind[1] = reply_kind[2] = reply_kind[3] = EIGHTS;
    assert(link_read1(0x0000) == 0 && n_calls == (int)LINK_READ_TRIES);
    assert(link_read_failures() == 2 * LINK_READ_TRIES);
    /* a damaged word and an underrun fail on the CRC; the frame is sent again and passes */
    link_init(fake_xfer, 1);
    script((const uint32_t[]){0x50474E53u, 0x001F0500u}, 2);
    reply_kind[0] = FLIPPED; reply_kind[1] = UNDERRUN;
    assert(link_read(0x0000, w, 2, 1) == LINK_OK);
    assert(n_calls == 3 && link_read_failures() == 2);
    assert(w[0] == 0x50474E53u && w[1] == FPGA_VERSION_ALL);
    script((const uint32_t[]){1}, 1);
    reply_kind[0] = FLIPPED;
    assert(link_read_frame(0x0000, w, 1, 0) == LINK_BAD_CRC && link_read_failures() == 2);

    /* command bytes: signature 0x01, bit 7 write, bit 6 auto-increment, bit 5 four lanes */
    link_init(fake_xfer, 0);
    script((const uint32_t[]){0x50474E53u, 0x001F0500u}, 2);
    assert(link_read(0x0000, w, 2, 1) == LINK_OK);
    expect_call(0, 0x41, 0x0000, 2, 0);
    assert(w[0] == 0x50474E53u && w[1] == FPGA_VERSION_ALL);
    script((const uint32_t[]){7}, 1);
    assert(link_read(0x0100, w, 1, 0) == LINK_OK);
    expect_call(0, 0x01, 0x0100, 1, 0);
    script(NULL, 0);
    link_write(0x0100, (const uint32_t[]){0xABCD}, 1, 0);
    expect_call(0, 0x81, 0x0100, 1, 1);
    assert(first_word(0) == 0xABCD);
    script(NULL, 0);
    link_write(0x0101, (const uint32_t[]){1, 2, 3}, 3, 1);
    expect_call(0, 0xC1, 0x0101, 3, 1);

    link_init(fake_xfer, 1);
    script((const uint32_t[]){1, 2}, 2);
    assert(link_read(0x0000, w, 2, 1) == LINK_OK);
    expect_call(0, 0x61, 0x0000, 2, 0);
    script(NULL, 0);
    link_write(0x0100, (const uint32_t[]){5}, 1, 0);
    expect_call(0, 0xA1, 0x0100, 1, 1);

    /* a quiet dump read on channel 2 of a build with six sums: one burst of eight from
       0x120F (the count, the sums, the tail: slot 2 and the count's low half), then the
       acknowledgment by count at 0x0042 */
    script((const uint32_t[]){5, 0xFFFFFFFFu, 2, 3, 0xFFFFFFFCu, 5, 6, 0x02000005u}, 8);
    assert(link_read_dump(2, 6, 4, &d) == LINK_DUMP_OK);
    assert(n_calls == 2);
    expect_call(0, 0x61, 0x120F, 8, 0);
    expect_call(1, 0xA1, 0x0042, 1, 1);
    assert(first_word(1) == 5);
    assert(d.count == 5 && d.ie == -1 && d.qe == 2 && d.ip == 3 && d.qp == -4 && d.il == 5 && d.ql == 6);
    assert(d.ipd == 0 && d.qpd == 0);

    /* the burst fails its frame check once: read again, then taken and acknowledged */
    script((const uint32_t[]){5, 0xFFFFFFFFu, 2, 3, 0xFFFFFFFCu, 5, 6, 0x02000005u}, 8);
    reply_kind[0] = FLIPPED;
    assert(link_read_dump(2, 6, 4, &d) == LINK_DUMP_OK);
    assert(n_calls == 3 && d.count == 5 && d.ie == -1);
    expect_call(2, 0xA1, 0x0042, 1, 1);
    /* it fails on every try: no dump, and nothing is acknowledged */
    script(NULL, 0);
    reply_kind[0] = reply_kind[1] = reply_kind[2] = reply_kind[3] = ZEROS;
    d.count = 77;
    assert(link_read_dump(2, 6, 4, &d) == LINK_DUMP_LINK);
    assert(n_calls == (int)LINK_READ_TRIES && d.count == 77);

    /* a dump landed during the burst: the tail holds the next count, nothing is
       acknowledged, the caller reads again */
    script((const uint32_t[]){5, 1, 2, 3, 4, 5, 6, 0x02000006u}, 8);
    assert(link_read_dump(2, 6, 4, &d) == LINK_DUMP_TORN);
    assert(n_calls == 1);

    /* a tail of another slot, or with bits 23:16 set, is no whole dump of this slot either */
    script((const uint32_t[]){5, 1, 2, 3, 4, 5, 6, 0x03000005u}, 8);
    assert(link_read_dump(2, 6, 4, &d) == LINK_DUMP_TORN);
    script((const uint32_t[]){5, 1, 2, 3, 4, 5, 6, 0x02010005u}, 8);
    assert(link_read_dump(2, 6, 4, &d) == LINK_DUMP_TORN);
    assert(n_calls == 1);

    /* the tail carries the count's low half only; the acknowledgment carries all of it */
    script((const uint32_t[]){0x00012345u, 1, 2, 3, 4, 5, 6, 0x00002345u}, 8);
    assert(link_read_dump(0, 6, 0x00012344u, &d) == LINK_DUMP_OK);
    expect_call(0, 0x61, 0x100F, 8, 0);
    expect_call(1, 0xA1, 0x0040, 1, 1);
    assert(first_word(1) == 0x00012345u && d.count == 0x00012345u);

    /* the count taken last comes again (its acknowledgment did not arrive): acknowledged
       again, and not a new dump */
    d.count = 77;
    script((const uint32_t[]){5, 1, 2, 3, 4, 5, 6, 0x02000005u}, 8);
    assert(link_read_dump(2, 6, 5, &d) == LINK_DUMP_SEEN);
    assert(n_calls == 2 && first_word(1) == 5 && d.count == 77);

    /* a build with eight sums: one burst of ten, the data code's prompt sums after QL */
    script((const uint32_t[]){9, 1, 2, 3, 4, 5, 6, 7, 0xFFFFFFF8u, 0x01000009u}, 10);
    assert(link_read_dump(1, 8, 8, &d) == LINK_DUMP_OK);
    assert(n_calls == 2);
    expect_call(0, 0x61, 0x110F, 10, 0);
    expect_call(1, 0xA1, 0x0041, 1, 1);
    assert(d.count == 9 && d.ie == 1 && d.ql == 6 && d.ipd == 7 && d.qpd == -8);

    /* its torn read: the tenth word is the tail, whatever the sums hold (here QPD is what
       the tail of count 9 would be, which a check on the ninth word would take for it) */
    script((const uint32_t[]){9, 1, 2, 3, 4, 5, 6, 7, 0x01000009u, 0x0100000Au}, 10);
    assert(link_read_dump(1, 8, 8, &d) == LINK_DUMP_TORN);
    assert(n_calls == 1);

    /* slot 17, in the map's second half: registers from 0x2100, acknowledgment at 0x0051 */
    script((const uint32_t[]){3, 1, 2, 3, 4, 5, 6, 7, 8, 0x11000003u}, 10);
    assert(link_read_dump(17, 8, 2, &d) == LINK_DUMP_OK);
    expect_call(0, 0x61, 0x210F, 10, 0);
    expect_call(1, 0xA1, 0x0051, 1, 1);

    /* a sum count no build has (an unconfigured FPGA reads anything): nothing is read */
    script(NULL, 0);
    assert(link_read_dump(1, 0, 0, &d) == LINK_DUMP_BAD_SUMS);
    assert(link_read_dump(1, 0xFFFFFFFFu, 0, &d) == LINK_DUMP_BAD_SUMS);
    assert(n_calls == 0);

    /* the CH_CTRL word: enable, the integration restart, the sample input in bits 3:2 */
    assert(FPGA_CH_CTRL_WORD(1, 0, 0) == 1u && FPGA_CH_CTRL_WORD(1, 1, 0) == 5u && FPGA_CH_CTRL_WORD(0, 1, 1) == 6u);
    assert(FPGA_PB_ADDR(0) == 0x0100u && FPGA_PB_DATA(0) == 0x0101u);
    assert(FPGA_PB_ADDR(1) == 0x0110u && FPGA_PB_DATA(1) == 0x0111u);

    /* the measurement latch of channel 1, bracketed by MEAS_SEQ; read again when a strobe lands */
    script((const uint32_t[]){9, /* torn */ 1, 2, 3, 4, 5, 6, 10,
                              10, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 10}, 16);
    link_read_measurement(1, &m);
    assert(n_calls == 6);
    expect_call(0, 0x21, 0x000E, 1, 0);
    expect_call(1, 0x61, 0x1130, 6, 0);
    expect_call(2, 0x21, 0x000E, 1, 0);
    assert(m.code_frac == 0x11 && m.code_chip == 0x22 && m.carr_phase == 0x33 && m.dump_cnt == 0x44);
    assert(m.sample == (((uint64_t)0x66 << 32) | 0x55));

    script((const uint32_t[]){0x02010003u}, 1);
    assert(link_status() == 0x02010003u);
    expect_call(0, 0x21, 0x000F, 1, 0);
    script((const uint32_t[]){0x00000007u}, 1);
    assert(link_status2() == 7u);
    expect_call(0, 0x21, 0x0016, 1, 0);

    puts("fpga_link_test: all passed");
    return 0;
}
