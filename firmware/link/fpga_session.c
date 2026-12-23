/* A session with the FPGA: from a soft reset that is known to have landed until the FPGA
   stops answering. */
#include "link_private.h"

#define POLL_MS 10u               /* between two looks at the identity */
#define PROBE 0xA5C3F00Du         /* what PLAYBACK_LEN holds before the reset zeroes it */

static void wait_ms(uint32_t ms)
{
    const struct link_transport *t = link_transport_;
    link_ticks began = t->now();

    while ((link_ticks)(t->now() - began) < ms * t->ticks_per_ms) {
    }
}

static int reg(uint16_t addr, uint32_t *value)
{
    return link_read(addr, value, 1, 0);
}

/* The slave gives no sign of being ready, and a frame it gets while it comes out of reset
   is parsed from wherever it stands. Only the two identity reads on one lane are safe to
   send then; the first write follows once both are right. */
static int identity(void)
{
    const struct link_transport *t = link_transport_;
    link_ticks began = t->now();

    for (;;) {
        uint32_t id = 0, version = 0;

        if (link_probe_(FPGA_ID, &id) == LINK_OK && link_probe_(FPGA_VERSION, &version) == LINK_OK
            && id == FPGA_ID_VALUE && version == FPGA_VERSION_ALL) {
            return LINK_OK;
        }
        if ((link_ticks)(t->now() - began) >= link_config_->open_timeout_ms * t->ticks_per_ms) {
            return LINK_NOT_READY;
        }
        wait_ms(POLL_MS);
    }
}

/* No count reports a reset frame cut inside its header, so the reset is made sure of: a
   register it zeroes holds something else before it and zero after it. */
static int reset(void)
{
    uint32_t value = PROBE;
    int status = link_write(FPGA_PLAYBACK_LEN, &value, 1, 0);

    if (status == LINK_OK) {
        status = reg(FPGA_PLAYBACK_LEN, &value);
    }
    if (status == LINK_OK && value != PROBE) {
        status = LINK_STATE;
    }
    if (status == LINK_OK) {
        value = FPGA_CTRL_RESET;
        status = link_write(FPGA_CTRL, &value, 1, 0);
    }
    if (status == LINK_OK) {
        status = reg(FPGA_PLAYBACK_LEN, &value);
    }
    if (status == LINK_OK && value != 0) {
        status = LINK_STATE;
    }
    if (status == LINK_OK) {
        status = reg(FPGA_CTRL, &value);
    }
    if (status == LINK_OK && value != 0) {
        status = LINK_STATE;
    }
    return status;
}

static int dimensions(struct link_session *s)
{
    static const uint16_t addr[6] = {FPGA_N_CHANNELS, FPGA_N_SUMS, FPGA_N_INPUTS,
                                     FPGA_CODE_LEN_MAX, FPGA_BUILD_ID, FPGA_INPUT_FMT};
    uint32_t *const value[6] = {&s->n_channels, &s->n_sums, &s->n_inputs,
                                &s->code_len_max, &s->build_id, &s->input_fmt};

    for (int i = 0; i < 6; i++) {
        int status = reg(addr[i], value[i]);

        if (status != LINK_OK) {
            return status;
        }
    }
    if (s->n_channels < 1u || s->n_channels > FPGA_N_SLOTS || (s->n_sums != 6u && s->n_sums != 8u)
        || s->n_inputs < 1u || s->n_inputs > 2u || s->code_len_max < FPGA_CH_CODE_LEN_MIN) {
        return LINK_BAD_ARG;
    }
    return LINK_OK;
}

int link_open(struct link_session *s)
{
    struct link_session opened = {0};
    int status;

    link_session_end_();
    status = identity();
    if (status != LINK_OK) {
        return status;
    }
    link_session_resume_();
    status = reset();
    if (status == LINK_OK) {
        status = dimensions(&opened);
    }
    if (status == LINK_OK) {
        status = link_counters(&opened.baseline);
    }
    if (status != LINK_OK) {
        link_session_end_();
        return status;
    }
    opened.number = link_session_take_number_();
    *s = opened;
    return LINK_OK;
}
