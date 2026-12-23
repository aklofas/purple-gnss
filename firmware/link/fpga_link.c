#include "fpga_link.h"

static link_xfer_fn xfer_;
static uint8_t lanes_;   /* FPGA_CMD_QUAD or 0 */
static uint32_t read_failures_;
static uint8_t frame_[4u * FPGA_CMD_MAX_WORDS + 3u];   /* a frame's data: words, CRC-16, closing byte */

/* Both CRCs take the bytes in wire order and each byte's high bit first, without
   reflection or a final inversion. */
uint8_t link_crc8(const uint8_t *p, uint32_t n)
{
    uint8_t crc = 0xFFu;
    while (n--) {
        crc ^= *p++;
        for (int i = 0; i < 8; i++) {
            crc = (uint8_t)(((uint32_t)crc << 1) ^ ((crc & 0x80u) ? 0x07u : 0u));
        }
    }
    return crc;
}

uint16_t link_crc16(uint16_t crc, const uint8_t *p, uint32_t n)
{
    while (n--) {
        crc ^= (uint16_t)((uint16_t)*p++ << 8);
        for (int i = 0; i < 8; i++) {
            crc = (uint16_t)(((uint32_t)crc << 1) ^ ((crc & 0x8000u) ? 0x1021u : 0u));
        }
    }
    return crc;
}

void link_header(uint8_t head[5], uint8_t cmd, uint16_t addr, uint32_t n)
{
    head[0] = cmd;
    head[1] = (uint8_t)(addr >> 8);
    head[2] = (uint8_t)addr;
    head[3] = (uint8_t)n;   /* 256 goes as 0 */
    head[4] = link_crc8(head, 4);
}

void link_init(link_xfer_fn xfer, int quad)
{
    xfer_ = xfer;
    lanes_ = quad ? FPGA_CMD_QUAD : 0;
    read_failures_ = 0;
}

/* The closing byte is checked first: lanes at rest give a CRC that can pass by chance, and
   never a byte that is the complement of the one before it. */
int link_read_frame(uint16_t addr, uint32_t *words, uint32_t n, int incr)
{
    uint8_t head[5];
    uint16_t crc;

    link_header(head, (uint8_t)(FPGA_CMD_SIGNATURE | lanes_ | (incr ? FPGA_CMD_INCR : 0)), addr, n);
    xfer_(head, frame_, 4u * n + 3u, 0);
    if (frame_[4u * n + 2u] != (uint8_t)~frame_[4u * n + 1u]) {
        return LINK_BAD_CLOSE;
    }
    crc = link_crc16(link_crc16(0xFFFFu, head, 5), frame_, 4u * n);
    if (frame_[4u * n] != (uint8_t)(crc >> 8) || frame_[4u * n + 1u] != (uint8_t)crc) {
        return LINK_BAD_CRC;
    }
    for (uint32_t i = 0; i < n; i++) {
        words[i] = ((uint32_t)frame_[4u * i] << 24) | ((uint32_t)frame_[4u * i + 1u] << 16)
                 | ((uint32_t)frame_[4u * i + 2u] << 8) | frame_[4u * i + 3u];
    }
    return LINK_OK;
}

/* No register reacts to a read, so a frame that failed is simply sent again. */
int link_read(uint16_t addr, uint32_t *words, uint32_t n, int incr)
{
    while (n) {
        uint32_t chunk = n > FPGA_CMD_MAX_WORDS ? FPGA_CMD_MAX_WORDS : n;
        int result = LINK_OK;

        for (uint32_t t = 0; t < LINK_READ_TRIES; t++) {
            result = link_read_frame(addr, words, chunk, incr);
            if (result == LINK_OK) {
                break;
            }
            read_failures_++;
        }
        if (result != LINK_OK) {
            return result;
        }
        words += chunk;
        n -= chunk;
        if (incr) {
            addr = (uint16_t)(addr + chunk);
        }
    }
    return LINK_OK;
}

/* A write has no reply: LINK_STATUS2 and the low 24 bits of LINK_STATUS, read before and
   after, say whether every frame landed. */
void link_write(uint16_t addr, const uint32_t *words, uint32_t n, int incr)
{
    while (n) {
        uint32_t chunk = n > FPGA_CMD_MAX_WORDS ? FPGA_CMD_MAX_WORDS : n;
        uint8_t head[5];
        uint16_t crc;

        link_header(head, (uint8_t)(FPGA_CMD_SIGNATURE | FPGA_CMD_WRITE_FLAG | lanes_
                                    | (incr ? FPGA_CMD_INCR : 0)), addr, chunk);
        for (uint32_t i = 0; i < chunk; i++) {
            frame_[4u * i] = (uint8_t)(words[i] >> 24);
            frame_[4u * i + 1u] = (uint8_t)(words[i] >> 16);
            frame_[4u * i + 2u] = (uint8_t)(words[i] >> 8);
            frame_[4u * i + 3u] = (uint8_t)words[i];
        }
        crc = link_crc16(link_crc16(0xFFFFu, head, 5), frame_, 4u * chunk);
        frame_[4u * chunk] = (uint8_t)(crc >> 8);
        frame_[4u * chunk + 1u] = (uint8_t)crc;
        xfer_(head, frame_, 4u * chunk + 2u, 1);
        words += chunk;
        n -= chunk;
        if (incr) {
            addr = (uint16_t)(addr + chunk);
        }
    }
}

uint32_t link_read1(uint16_t addr)
{
    uint32_t v = 0;
    if (link_read(addr, &v, 1, 0) != LINK_OK) {
        return 0;
    }
    return v;
}

uint32_t link_read_failures(void)
{
    return read_failures_;
}

void link_write1(uint16_t addr, uint32_t value)
{
    link_write(addr, &value, 1, 0);
}

/* A dump replaces the holding registers the moment it lands, its count with them. The burst
   is the count, the build's sums and the tail (the slot's number in bits 31:24, zero in
   bits 23:16, the count's low half): a tail that is not this slot's for this count means the
   read mixed two dumps or was no dump of this slot. A whole dump is acknowledged with its
   count, which clears the pending bit only if that dump is still the one in the registers: a
   newer one stays pending and is read by the next call. A write has no reply, so a count
   that comes again was acknowledged in vain: it is acknowledged again and not handed out a
   second time. A burst that fails its frame check was read again by link_read; one that
   never passes is no dump, and nothing is acknowledged. The burst's length comes from the build's N_SUMS, since a burst two words
   short of a build with eight sums would end on a sum. */
int link_read_dump(int k, uint32_t n_sums, uint32_t last, struct dump *d)
{
    uint32_t w[LINK_MAX_SUMS + 2];

    if (n_sums != 6 && n_sums != 8) {
        return LINK_DUMP_BAD_SUMS;
    }
    if (link_read(FPGA_CH(k, FPGA_DUMP_BURST), w, n_sums + 2, 1) != LINK_OK) {
        return LINK_DUMP_LINK;
    }
    if (w[n_sums + 1] != (((uint32_t)k << 24) | (w[0] & 0xFFFFu))) {
        return LINK_DUMP_TORN;
    }
    link_write1(FPGA_DUMP_ACK_ADDR(k), w[0]);
    if (w[0] == last) {
        return LINK_DUMP_SEEN;
    }
    d->count = w[0];
    d->ie = (int32_t)w[1]; d->qe = (int32_t)w[2];
    d->ip = (int32_t)w[3]; d->qp = (int32_t)w[4];
    d->il = (int32_t)w[5]; d->ql = (int32_t)w[6];
    d->ipd = n_sums == 8 ? (int32_t)w[7] : 0;
    d->qpd = n_sums == 8 ? (int32_t)w[8] : 0;
    return LINK_DUMP_OK;
}

void link_read_measurement(int k, struct measurement *m)
{
    uint32_t w[6] = {0}, seq;

    /* a burst that failed its check on every try leaves w as it was: a caller that needs to
       know reads link_read_failures() before and after */
    do {
        seq = link_read1(FPGA_MEAS_SEQ);
        (void)link_read(FPGA_CH(k, FPGA_MEAS_BURST), w, 6, 1);
    } while (link_read1(FPGA_MEAS_SEQ) != seq);
    m->code_frac = w[0];
    m->code_chip = w[1];
    m->carr_phase = w[2];
    m->dump_cnt = w[3];
    m->sample = ((uint64_t)w[5] << 32) | w[4];
}

uint32_t link_status(void)
{
    return link_read1(FPGA_LINK_STATUS);
}

uint32_t link_status2(void)
{
    return link_read1(FPGA_LINK_STATUS2);
}
