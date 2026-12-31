/* A session with the FPGA: from a soft reset that is known to have landed until the FPGA
   stops answering. */
#include "link_private.h"

#define POLL_MS 10u               /* between two looks at the identity */
#define CODE_LEN_LIMIT 16352u     /* the longest code a core can be built for: 511 words */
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
    static const uint16_t addr[7] = {FPGA_N_CHANNELS, FPGA_N_SUMS, FPGA_N_INPUTS, FPGA_CODE_LEN_MAX,
                                     FPGA_CODE_EPOCHS, FPGA_BUILD_ID, FPGA_INPUT_FMT};
    uint32_t code_epochs;
    uint32_t *const value[7] = {&s->n_channels, &s->n_sums, &s->n_inputs, &s->code_len_max,
                                &code_epochs, &s->build_id, &s->input_fmt};

    for (int i = 0; i < 7; i++) {
        int status = reg(addr[i], value[i]);

        if (status != LINK_OK) {
            return status;
        }
    }
    if (s->n_channels < 1u || s->n_channels > FPGA_N_SLOTS || (s->n_sums != 6u && s->n_sums != 8u)
        || s->n_inputs < 1u || s->n_inputs > 2u || s->code_len_max < FPGA_CH_CODE_LEN_MIN
        || s->code_len_max > CODE_LEN_LIMIT) {
        return LINK_BAD_ARG;
    }
    /* a dump is counted in epochs, and everything here takes an epoch for a code period */
    return code_epochs == 1u ? LINK_OK : LINK_BAD_ARG;
}

int link_open(struct link_session *s)
{
    struct link_session opened = {0};
    int status;

    link_session_end_();
    link_session_ = opened;
    if (link_refused_()) {
        return LINK_BAD_ARG;
    }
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
    link_session_ = opened;
    *s = opened;
    return LINK_OK;
}

/* ---- programming a slot ---- */

_Static_assert(FPGA_CODE_STEP == FPGA_CARR_STEP + 1u, "the step pair is one frame");
_Static_assert(FPGA_CODE_PHASE_FRAC == FPGA_CARR_PHASE + 1u && FPGA_CODE_CHIP == FPGA_CARR_PHASE + 2u,
               "the three phase words are one frame");

/* the frames of a slot's programming, in their order */
enum {
    SLOT_CHECK, SLOT_BEFORE, SLOT_BEFORE2, SLOT_DISABLED, SLOT_CODE_LEN, SLOT_CODE_LEN_BACK,
    SLOT_ADDR, SLOT_ADDR_BACK, SLOT_WORDS, SLOT_INDEX_BACK, SLOT_STEP_HI, SLOT_STEPS, SLOT_PHASES,
    SLOT_INTEG, SLOT_INTEG_BACK, SLOT_AFTER, SLOT_AFTER2, SLOT_ENABLE, SLOT_ENABLED, SLOT_DONE
};

void link_slot_begin(struct link_slot_job *j, int k, const struct link_slot_cfg *cfg)
{
    j->k = k;
    j->cfg = cfg;
    j->state = SLOT_CHECK;
    j->result = LINK_BUSY;
    j->index = 0;
    j->data = 0;
}

static int slot_refused(const struct link_slot_job *j)
{
    const struct link_session *s = &link_session_;
    const struct link_slot_cfg *c = j->cfg;

    if (s->number == 0 || link_session_over()) {
        return LINK_SESSION_OVER;
    }
    if (j->k < 0 || (uint32_t)j->k >= s->n_channels || c->input >= s->n_inputs
        || c->code_len < FPGA_CH_CODE_LEN_MIN || c->code_len > s->code_len_max
        || c->integ < 1u || c->integ > 20u || (c->data_code && s->n_sums != 8u)) {
        return LINK_BAD_ARG;
    }
    /* words the core would drop, or take a part of, without a count: a code phase past the
       code's end (in quarter chips), a step's bits above its 34 */
    if ((c->code_chip >> 2) >= c->code_len || c->code_step_hi > 3u) {
        return LINK_BAD_ARG;
    }
    return LINK_OK;
}

/* The slot's write address as it reads after `index` words of a code: the data code's
   memory is its highest bit. */
static uint32_t write_address(const struct link_slot_job *j)
{
    return (j->data ? FPGA_CODE_WR_DATA_CODE : 0u) + j->index;
}

static int put(uint16_t addr, uint32_t value)
{
    return link_write(addr, &value, 1, 0);
}

/* The whole samples of a code period at the configuration's code step, which is in chips
   per sample times 2^34; 0 for a step of zero. */
static uint32_t code_period(const struct link_slot_cfg *c)
{
    const uint64_t step = ((uint64_t)(c->code_step_hi & 3u) << 32) | c->code_step;
    const uint64_t period = step ? ((uint64_t)c->code_len << 34) / step : 0u;

    return period > UINT32_MAX ? 0u : (uint32_t)period;
}

/* The next frame of the job. Several of a slot's words cannot be read back, so the link's
   counters are read before the first write and after the last: a slot is enabled only when
   no frame in between can have been lost. The words that can be read back are: the code's
   length, the write address before a code's first block and after every block (it counts
   the words that landed), the integration length and the enable. */
static int slot_frame(struct link_slot_job *j, uint32_t words_max)
{
    const struct link_slot_cfg *c = j->cfg;
    const uint16_t base = FPGA_CH(j->k, 0);
    const uint32_t n_words = (c->code_len + 31u) / 32u;
    const uint32_t enable = FPGA_CH_CTRL_WORD(1u, (uint32_t)c->input, 0u);
    uint32_t value = 0, n;
    int status = LINK_OK;

    switch (j->state++) {
    case SLOT_BEFORE:
    case SLOT_AFTER:
        return reg(FPGA_LINK_STATUS, &j->word);
    case SLOT_BEFORE2:
        status = reg(FPGA_LINK_STATUS2, &value);
        link_counters_set_(&j->before, j->word, value);
        return status;
    case SLOT_DISABLED:
        status = reg(base + FPGA_CH_CTRL, &value);
        if (status == LINK_OK && (value & FPGA_CH_CTRL_ENABLE)) {
            return LINK_STATE;
        }
        if (status == LINK_OK) {
            link_service_slot_begun_(j->k);
        }
        return status;
    case SLOT_CODE_LEN:   /* first: a length write zeroes the code phase */
        return put(base + FPGA_CH_CODE_LEN, c->code_len);
    case SLOT_CODE_LEN_BACK:
        status = reg(base + FPGA_CH_CODE_LEN, &value);
        return status == LINK_OK && value != c->code_len ? LINK_STATE : status;
    case SLOT_ADDR:
        return put(base + FPGA_CODE_WR_ADDR, write_address(j));
    case SLOT_ADDR_BACK:
        status = reg(base + FPGA_CODE_WR_ADDR, &value);
        return status == LINK_OK && value != write_address(j) ? LINK_STATE : status;
    case SLOT_WORDS:
        n = n_words - j->index < words_max ? n_words - j->index : words_max;
        status = link_write(base + FPGA_CODE_WR_DATA, (j->data ? c->data_code : c->code) + j->index, n, 0);
        j->index += n;
        return status;
    case SLOT_INDEX_BACK:  /* the address has gone on by a block only if every word landed */
        status = reg(base + FPGA_CODE_WR_ADDR, &value);
        if (status == LINK_OK && value != write_address(j)) {
            return LINK_STATE;
        }
        if (j->index < n_words) {
            j->state = SLOT_WORDS;         /* the next block of this code, where the address is */
        } else if (!j->data && c->data_code) {
            j->data = 1;
            j->index = 0;
            j->state = SLOT_ADDR;          /* then the data code, in its own memory */
        }
        return status;
    case SLOT_STEP_HI:    /* staged until the CODE_STEP write */
        return put(base + FPGA_CODE_STEP_HI, c->code_step_hi);
    case SLOT_STEPS: {
        const uint32_t steps[2] = {c->carr_step, c->code_step};
        return link_write(base + FPGA_CARR_STEP, steps, 2, 1);
    }
    case SLOT_PHASES: {
        const uint32_t phases[3] = {c->carr_phase, c->code_frac, c->code_chip};
        return link_write(base + FPGA_CARR_PHASE, phases, 3, 1);
    }
    case SLOT_INTEG:
        return put(base + FPGA_CH_INTEG, c->integ);
    case SLOT_INTEG_BACK:
        status = reg(base + FPGA_CH_INTEG, &value);
        return status == LINK_OK && value != c->integ ? LINK_STATE : status;
    case SLOT_AFTER2: {
        struct link_counters after;

        status = reg(FPGA_LINK_STATUS2, &value);
        link_counters_set_(&after, j->word, value);
        return status == LINK_OK && link_counters_moved(&j->before, &after) ? LINK_MOVED : status;
    }
    case SLOT_ENABLE:
        link_service_slot_programmed_(j->k, code_period(c));
        return put(base + FPGA_CH_CTRL, enable);
    case SLOT_ENABLED:    /* a write is never repeated blindly: an enable that does not show
                             is reported */
        status = reg(base + FPGA_CH_CTRL, &value);
        return status == LINK_OK && value != enable ? LINK_STATE : status;
    default:
        return LINK_OK;
    }
}

int link_slot_step(struct link_slot_job *j, uint32_t words_max)
{
    int status;

    if (j->result != LINK_BUSY) {
        return j->result;
    }
    if (words_max == 0) {
        return LINK_BAD_ARG;
    }
    if (j->state == SLOT_CHECK) {
        j->result = slot_refused(j);
        if (j->result != LINK_OK) {
            return j->result;
        }
        j->result = LINK_BUSY;
        j->state = SLOT_BEFORE;
        j->session = link_session_.number;
    } else if (j->session != link_session_.number) {
        /* the core the job was writing to was reset by another open: nothing of the job is
           in it, and its next frames would enable a slot of words that are gone */
        j->result = LINK_SESSION_OVER;
        return j->result;
    }
    status = slot_frame(j, words_max > FPGA_CMD_MAX_WORDS ? FPGA_CMD_MAX_WORDS : words_max);
    if (status != LINK_OK) {
        j->result = status;
    } else if (j->state == SLOT_DONE) {
        j->result = LINK_OK;
    }
    return j->result;
}

int link_slot_program(int k, const struct link_slot_cfg *cfg)
{
    struct link_slot_job job;
    int status;

    link_slot_begin(&job, k, cfg);
    do {
        status = link_slot_step(&job, FPGA_CMD_MAX_WORDS);
    } while (status == LINK_BUSY);
    return status;
}
