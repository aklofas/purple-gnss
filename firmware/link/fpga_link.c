#include "fpga_link.h"
#include "fpga_link_diag.h"
#include "link_private.h"

const struct link_config LINK_CONFIG_DEFAULT = {
    .read_tries = 4,
    .frame_base_us = 1000,
    .frame_word_us = 20,
    .unanswered_limit = 8,
    .open_timeout_ms = 2000,
    .torn_tries = 3,
    .set_tries = 3,
};

const struct link_transport *link_transport_;
const struct link_config *link_config_;
struct link_session link_session_;
static uint8_t *frame_;   /* a frame's data: words, CRC-16, closing byte; the caller's */
static uint8_t lanes_;    /* FPGA_CMD_QUAD or 0 */
static uint32_t read_failures_;
/* the session: over until the next link_open once this many read frames in a row had no
   answer */
static uint32_t unanswered_;
static int over_;
static uint32_t session_number_;

/* Both CRCs take the bytes in wire order and each byte's high bit first, without
   reflection or a final inversion. One table lookup per byte: entry b is the CRC register
   after the byte b has gone through an empty one. */
static const uint8_t crc8_table_[256] = {
    0x00, 0x07, 0x0E, 0x09, 0x1C, 0x1B, 0x12, 0x15, 0x38, 0x3F, 0x36, 0x31,
    0x24, 0x23, 0x2A, 0x2D, 0x70, 0x77, 0x7E, 0x79, 0x6C, 0x6B, 0x62, 0x65,
    0x48, 0x4F, 0x46, 0x41, 0x54, 0x53, 0x5A, 0x5D, 0xE0, 0xE7, 0xEE, 0xE9,
    0xFC, 0xFB, 0xF2, 0xF5, 0xD8, 0xDF, 0xD6, 0xD1, 0xC4, 0xC3, 0xCA, 0xCD,
    0x90, 0x97, 0x9E, 0x99, 0x8C, 0x8B, 0x82, 0x85, 0xA8, 0xAF, 0xA6, 0xA1,
    0xB4, 0xB3, 0xBA, 0xBD, 0xC7, 0xC0, 0xC9, 0xCE, 0xDB, 0xDC, 0xD5, 0xD2,
    0xFF, 0xF8, 0xF1, 0xF6, 0xE3, 0xE4, 0xED, 0xEA, 0xB7, 0xB0, 0xB9, 0xBE,
    0xAB, 0xAC, 0xA5, 0xA2, 0x8F, 0x88, 0x81, 0x86, 0x93, 0x94, 0x9D, 0x9A,
    0x27, 0x20, 0x29, 0x2E, 0x3B, 0x3C, 0x35, 0x32, 0x1F, 0x18, 0x11, 0x16,
    0x03, 0x04, 0x0D, 0x0A, 0x57, 0x50, 0x59, 0x5E, 0x4B, 0x4C, 0x45, 0x42,
    0x6F, 0x68, 0x61, 0x66, 0x73, 0x74, 0x7D, 0x7A, 0x89, 0x8E, 0x87, 0x80,
    0x95, 0x92, 0x9B, 0x9C, 0xB1, 0xB6, 0xBF, 0xB8, 0xAD, 0xAA, 0xA3, 0xA4,
    0xF9, 0xFE, 0xF7, 0xF0, 0xE5, 0xE2, 0xEB, 0xEC, 0xC1, 0xC6, 0xCF, 0xC8,
    0xDD, 0xDA, 0xD3, 0xD4, 0x69, 0x6E, 0x67, 0x60, 0x75, 0x72, 0x7B, 0x7C,
    0x51, 0x56, 0x5F, 0x58, 0x4D, 0x4A, 0x43, 0x44, 0x19, 0x1E, 0x17, 0x10,
    0x05, 0x02, 0x0B, 0x0C, 0x21, 0x26, 0x2F, 0x28, 0x3D, 0x3A, 0x33, 0x34,
    0x4E, 0x49, 0x40, 0x47, 0x52, 0x55, 0x5C, 0x5B, 0x76, 0x71, 0x78, 0x7F,
    0x6A, 0x6D, 0x64, 0x63, 0x3E, 0x39, 0x30, 0x37, 0x22, 0x25, 0x2C, 0x2B,
    0x06, 0x01, 0x08, 0x0F, 0x1A, 0x1D, 0x14, 0x13, 0xAE, 0xA9, 0xA0, 0xA7,
    0xB2, 0xB5, 0xBC, 0xBB, 0x96, 0x91, 0x98, 0x9F, 0x8A, 0x8D, 0x84, 0x83,
    0xDE, 0xD9, 0xD0, 0xD7, 0xC2, 0xC5, 0xCC, 0xCB, 0xE6, 0xE1, 0xE8, 0xEF,
    0xFA, 0xFD, 0xF4, 0xF3
};

static const uint16_t crc16_table_[256] = {
    0x0000, 0x1021, 0x2042, 0x3063, 0x4084, 0x50A5, 0x60C6, 0x70E7,
    0x8108, 0x9129, 0xA14A, 0xB16B, 0xC18C, 0xD1AD, 0xE1CE, 0xF1EF,
    0x1231, 0x0210, 0x3273, 0x2252, 0x52B5, 0x4294, 0x72F7, 0x62D6,
    0x9339, 0x8318, 0xB37B, 0xA35A, 0xD3BD, 0xC39C, 0xF3FF, 0xE3DE,
    0x2462, 0x3443, 0x0420, 0x1401, 0x64E6, 0x74C7, 0x44A4, 0x5485,
    0xA56A, 0xB54B, 0x8528, 0x9509, 0xE5EE, 0xF5CF, 0xC5AC, 0xD58D,
    0x3653, 0x2672, 0x1611, 0x0630, 0x76D7, 0x66F6, 0x5695, 0x46B4,
    0xB75B, 0xA77A, 0x9719, 0x8738, 0xF7DF, 0xE7FE, 0xD79D, 0xC7BC,
    0x48C4, 0x58E5, 0x6886, 0x78A7, 0x0840, 0x1861, 0x2802, 0x3823,
    0xC9CC, 0xD9ED, 0xE98E, 0xF9AF, 0x8948, 0x9969, 0xA90A, 0xB92B,
    0x5AF5, 0x4AD4, 0x7AB7, 0x6A96, 0x1A71, 0x0A50, 0x3A33, 0x2A12,
    0xDBFD, 0xCBDC, 0xFBBF, 0xEB9E, 0x9B79, 0x8B58, 0xBB3B, 0xAB1A,
    0x6CA6, 0x7C87, 0x4CE4, 0x5CC5, 0x2C22, 0x3C03, 0x0C60, 0x1C41,
    0xEDAE, 0xFD8F, 0xCDEC, 0xDDCD, 0xAD2A, 0xBD0B, 0x8D68, 0x9D49,
    0x7E97, 0x6EB6, 0x5ED5, 0x4EF4, 0x3E13, 0x2E32, 0x1E51, 0x0E70,
    0xFF9F, 0xEFBE, 0xDFDD, 0xCFFC, 0xBF1B, 0xAF3A, 0x9F59, 0x8F78,
    0x9188, 0x81A9, 0xB1CA, 0xA1EB, 0xD10C, 0xC12D, 0xF14E, 0xE16F,
    0x1080, 0x00A1, 0x30C2, 0x20E3, 0x5004, 0x4025, 0x7046, 0x6067,
    0x83B9, 0x9398, 0xA3FB, 0xB3DA, 0xC33D, 0xD31C, 0xE37F, 0xF35E,
    0x02B1, 0x1290, 0x22F3, 0x32D2, 0x4235, 0x5214, 0x6277, 0x7256,
    0xB5EA, 0xA5CB, 0x95A8, 0x8589, 0xF56E, 0xE54F, 0xD52C, 0xC50D,
    0x34E2, 0x24C3, 0x14A0, 0x0481, 0x7466, 0x6447, 0x5424, 0x4405,
    0xA7DB, 0xB7FA, 0x8799, 0x97B8, 0xE75F, 0xF77E, 0xC71D, 0xD73C,
    0x26D3, 0x36F2, 0x0691, 0x16B0, 0x6657, 0x7676, 0x4615, 0x5634,
    0xD94C, 0xC96D, 0xF90E, 0xE92F, 0x99C8, 0x89E9, 0xB98A, 0xA9AB,
    0x5844, 0x4865, 0x7806, 0x6827, 0x18C0, 0x08E1, 0x3882, 0x28A3,
    0xCB7D, 0xDB5C, 0xEB3F, 0xFB1E, 0x8BF9, 0x9BD8, 0xABBB, 0xBB9A,
    0x4A75, 0x5A54, 0x6A37, 0x7A16, 0x0AF1, 0x1AD0, 0x2AB3, 0x3A92,
    0xFD2E, 0xED0F, 0xDD6C, 0xCD4D, 0xBDAA, 0xAD8B, 0x9DE8, 0x8DC9,
    0x7C26, 0x6C07, 0x5C64, 0x4C45, 0x3CA2, 0x2C83, 0x1CE0, 0x0CC1,
    0xEF1F, 0xFF3E, 0xCF5D, 0xDF7C, 0xAF9B, 0xBFBA, 0x8FD9, 0x9FF8,
    0x6E17, 0x7E36, 0x4E55, 0x5E74, 0x2E93, 0x3EB2, 0x0ED1, 0x1EF0
};

/* polynomial 0x07, start 0xFF */
uint8_t link_crc8(const uint8_t *p, uint32_t n)
{
    uint8_t crc = 0xFFu;
    while (n--) {
        crc = crc8_table_[crc ^ *p++];
    }
    return crc;
}

/* polynomial 0x1021; a frame starts from 0xFFFF */
uint16_t link_crc16(uint16_t crc, const uint8_t *p, uint32_t n)
{
    while (n--) {
        crc = (uint16_t)((uint16_t)(crc << 8) ^ crc16_table_[(crc >> 8) ^ *p++]);
    }
    return crc;
}

/* n: 1 to 256 */
static void header(uint8_t head[5], uint8_t cmd, uint16_t addr, uint32_t n)
{
    head[0] = cmd;
    head[1] = (uint8_t)(addr >> 8);
    head[2] = (uint8_t)addr;
    head[3] = (uint8_t)n;   /* 256 goes as 0 */
    head[4] = link_crc8(head, 4);
}

void link_init(const struct link_transport *transport, uint8_t *frame, int quad,
               const struct link_config *config)
{
    link_transport_ = transport;
    frame_ = frame;
    link_config_ = config;
    lanes_ = quad ? FPGA_CMD_QUAD : 0;
    read_failures_ = 0;
    unanswered_ = 0;
    over_ = 0;
    session_number_ = 0;
    link_session_ = (struct link_session){0};
}

void link_session_resume_(void)
{
    unanswered_ = 0;
    over_ = 0;
}

void link_session_end_(void)
{
    over_ = 1;
}

uint32_t link_session_take_number_(void)
{
    return ++session_number_;
}

int link_session_over(void)
{
    return over_;
}

#ifdef LINK_DEBUG
/* The link has one owner: no frame begins while another runs. A debug build checks it. */
void link_debug_stop(const char *why);   /* the program's: on a board it does not return */
static int busy_;
#endif

/* The time a frame of `n_words` words may take: a fixed part and a part per word, so that
   the longest frame gets its time and a short one that hangs is given up early. */
static link_ticks frame_ticks(uint32_t n_words)
{
    uint64_t us = (uint64_t)link_config_->frame_base_us + (uint64_t)link_config_->frame_word_us * n_words;

    return (link_ticks)(us * link_transport_->ticks_per_ms / 1000u);
}

/* One frame through the transport, bounded in time. */
static int frame_run(const uint8_t head[5], uint32_t n_bytes, int write, uint32_t n_words)
{
    int status;

#ifdef LINK_DEBUG
    if (busy_) {
        link_debug_stop("the link has one owner: a frame was begun inside another");
        return LINK_BUSY;
    }
    busy_ = 1;
#endif
    link_transport_->start(head, frame_, n_bytes, write);
    status = link_transport_->finish(frame_ticks(n_words));
#ifdef LINK_DEBUG
    busy_ = 0;
#endif
    return status;
}

/* The closing byte is checked first: lanes at rest give a CRC that can pass by chance, and
   never a byte that is the complement of the one before it. */
static int read_once(uint8_t lanes, uint16_t addr, uint32_t *words, uint32_t n, int incr)
{
    uint8_t head[5];
    uint16_t crc;
    int status;

    header(head, (uint8_t)(FPGA_CMD_SIGNATURE | lanes | (incr ? FPGA_CMD_INCR : 0)), addr, n);
    status = frame_run(head, 4u * n + 3u, 0, n);
    if (status == LINK_OK && frame_[4u * n + 2u] != (uint8_t)~frame_[4u * n + 1u]) {
        status = LINK_BAD_CLOSE;
    }
    if (status == LINK_OK) {
        crc = link_crc16(link_crc16(0xFFFFu, head, 5), frame_, 4u * n);
        if (frame_[4u * n] != (uint8_t)(crc >> 8) || frame_[4u * n + 1u] != (uint8_t)crc) {
            status = LINK_BAD_CRC;
        }
    }
    if (status != LINK_OK) {
        return status;
    }
    for (uint32_t i = 0; i < n; i++) {
        words[i] = ((uint32_t)frame_[4u * i] << 24) | ((uint32_t)frame_[4u * i + 1u] << 16)
                 | ((uint32_t)frame_[4u * i + 2u] << 8) | frame_[4u * i + 3u];
    }
    return LINK_OK;
}

/* One read frame on the session's lanes, counted. A frame that fails its CRC was answered:
   somebody is there. One whose closing byte is wrong, or that ran out of time, was not, and
   enough of those in a row end the session. */
static int read_frame(uint16_t addr, uint32_t *words, uint32_t n, int incr)
{
    int status = read_once(lanes_, addr, words, n, incr);

    if (status != LINK_OK) {
        read_failures_++;
    }
    if (status == LINK_BAD_CLOSE || status == LINK_TIMEOUT) {
        if (++unanswered_ >= link_config_->unanswered_limit) {
            over_ = 1;
        }
    } else {
        unanswered_ = 0;
    }
    return status;
}

int link_probe_(uint16_t addr, uint32_t *word)
{
    return read_once(0, addr, word, 1, 0);
}

/* No register reacts to a read, so a frame that failed is simply sent again: up to the try
   count, and no longer than that many frames may take (a mover that returns late has used
   the time of the tries it leaves out). */
int link_read(uint16_t addr, uint32_t *words, uint32_t n, int incr)
{
    if (n == 0 || (incr && (uint32_t)addr + n > 0x10000u)) {
        return LINK_BAD_ARG;
    }
    if (over_) {
        return LINK_SESSION_OVER;
    }
    while (n) {
        uint32_t chunk = n > FPGA_CMD_MAX_WORDS ? FPGA_CMD_MAX_WORDS : n;
        link_ticks budget = link_config_->read_tries * frame_ticks(chunk);
        link_ticks began = link_transport_->now();
        int result = LINK_OK;

        for (uint32_t t = 0; t < link_config_->read_tries; t++) {
            result = read_frame(addr, words, chunk, incr);
            if (over_) {
                return LINK_SESSION_OVER;
            }
            if (result == LINK_OK || (link_ticks)(link_transport_->now() - began) >= budget) {
                break;
            }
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

/* A write has no reply: LINK_OK says that every frame went out in its time, and the link
   counters, read before and after, say whether every frame landed. */
int link_write(uint16_t addr, const uint32_t *words, uint32_t n, int incr)
{
    if (n == 0 || (incr && (uint32_t)addr + n > 0x10000u)) {
        return LINK_BAD_ARG;
    }
    if (over_) {
        return LINK_SESSION_OVER;
    }
    while (n) {
        uint32_t chunk = n > FPGA_CMD_MAX_WORDS ? FPGA_CMD_MAX_WORDS : n;
        uint8_t head[5];
        uint16_t crc;
        int status;

        header(head, (uint8_t)(FPGA_CMD_SIGNATURE | FPGA_CMD_WRITE_FLAG | lanes_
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
        status = frame_run(head, 4u * chunk + 2u, 1, chunk);
        if (status != LINK_OK) {
            return status;
        }
        words += chunk;
        n -= chunk;
        if (incr) {
            addr = (uint16_t)(addr + chunk);
        }
    }
    return LINK_OK;
}

int link_diag_header(uint8_t head[5], uint8_t cmd, uint16_t addr, uint32_t n)
{
    if (n < 1u || n > FPGA_CMD_MAX_WORDS) {
        return LINK_BAD_ARG;
    }
    header(head, cmd, addr, n);
    return LINK_OK;
}

int link_diag_read_frame(uint16_t addr, uint32_t *words, uint32_t n, int incr)
{
    if (n < 1u || n > FPGA_CMD_MAX_WORDS) {
        return LINK_BAD_ARG;
    }
    return read_frame(addr, words, n, incr);
}

int link_diag_raw(const uint8_t head[5], uint8_t *data, uint32_t n_bytes, int write)
{
    int status;

    if (n_bytes < 1u || n_bytes > LINK_FRAME_BYTES) {
        return LINK_BAD_ARG;
    }
    for (uint32_t i = 0; write && i < n_bytes; i++) {
        frame_[i] = data[i];
    }
    status = frame_run(head, n_bytes, write, (n_bytes + 3u) / 4u);
    for (uint32_t i = 0; !write && status == LINK_OK && i < n_bytes; i++) {
        data[i] = frame_[i];
    }
    return status;
}

/* 0 for a failed read: what is left of the calls that return a bare value */
static uint32_t read1(uint16_t addr)
{
    uint32_t v = 0;
    (void)link_read(addr, &v, 1, 0);
    return v;
}

uint32_t link_read_failures(void)
{
    return read_failures_;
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
    (void)link_write(FPGA_DUMP_ACK_ADDR(k), &w[0], 1, 0);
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
        seq = read1(FPGA_MEAS_SEQ);
        (void)link_read(FPGA_CH(k, FPGA_MEAS_BURST), w, 6, 1);
    } while (read1(FPGA_MEAS_SEQ) != seq);
    m->code_frac = w[0];
    m->code_chip = w[1];
    m->carr_phase = w[2];
    m->dump_cnt = w[3];
    m->sample = ((uint64_t)w[5] << 32) | w[4];
}

int link_counters(struct link_counters *out)
{
    uint32_t status, status2;
    int result = link_read(FPGA_LINK_STATUS, &status, 1, 0);

    if (result == LINK_OK) {
        result = link_read(FPGA_LINK_STATUS2, &status2, 1, 0);
    }
    if (result != LINK_OK) {
        return result;
    }
    link_counters_set_(out, status, status2);
    return LINK_OK;
}

void link_counters_set_(struct link_counters *out, uint32_t status, uint32_t status2)
{
    out->rejected = (uint16_t)(status & FPGA_LINK_STATUS_REJECTED_MASK);
    out->overruns = (uint8_t)(status >> FPGA_LINK_STATUS_OVERRUN_SHIFT);
    out->underruns = (uint8_t)(status >> FPGA_LINK_STATUS_UNDERRUN_SHIFT);
    out->write_lost = (uint16_t)(status2 & FPGA_LINK_STATUS2_LOST_MASK);
}

/* Each field wraps at its width, so a reading is compared for equality, never for size.
   A read that underran failed its own check and was sent again: it says nothing about a
   write. */
int link_counters_moved(const struct link_counters *before, const struct link_counters *after)
{
    return before->rejected != after->rejected || before->overruns != after->overruns
        || before->write_lost != after->write_lost;
}
