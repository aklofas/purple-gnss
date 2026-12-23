#include "fpga_service.h"
#include "link_private.h"

#define MAX_SUMS 8u

static uint32_t session_;               /* the session this state is for; 0: none */
static uint32_t n_channels_, n_sums_;
/* per slot, the count of the dump taken last. A count is any 32-bit number, 0 included, so
   whether there is one is kept beside it. */
static uint32_t last_[FPGA_N_SLOTS];
static uint8_t have_last_[FPGA_N_SLOTS];

void link_service_reset(const struct link_session *s)
{
    session_ = s->number;
    n_channels_ = s->n_channels;
    n_sums_ = s->n_sums;
    for (uint32_t k = 0; k < FPGA_N_SLOTS; k++) {
        have_last_[k] = 0;
    }
}

void link_service_void_slot_(int k)
{
    have_last_[k] = 0;
}

/* LINK_OK when the service holds the state of the session that is open. */
static int serving(void)
{
    return session_ != 0 && session_ == link_session_.number && !link_session_over()
           ? LINK_OK : LINK_SESSION_OVER;
}

int link_pending(uint32_t *mask)
{
    return link_read(FPGA_DUMP_PENDING, mask, 1, 0);
}

int link_take_dump(int k, struct link_dump *d, uint32_t *lost)
{
    uint32_t w[MAX_SUMS + 2u];
    int status = serving();

    if (status != LINK_OK) {
        return status;
    }
    if (k < 0 || (uint32_t)k >= n_channels_) {
        return LINK_BAD_ARG;
    }
    /* the burst's length is the image's: two words short of an image with eight sums it
       would end on a sum */
    status = link_read(FPGA_CH(k, FPGA_DUMP_BURST), w, FPGA_DUMP_BURST_WORDS(n_sums_), 1);
    if (status != LINK_OK) {
        return status;
    }
    if (w[n_sums_ + 1u] != FPGA_DUMP_TAIL_WORD((uint32_t)k, w[0])) {
        return LINK_TORN;
    }
    status = link_write(FPGA_DUMP_ACK_ADDR(k), &w[0], 1, 0);
    if (status != LINK_OK) {
        return status;
    }
    if (have_last_[k] && w[0] == last_[k]) {
        return LINK_SEEN;
    }
    *lost = have_last_[k] ? w[0] - last_[k] - 1u : 0u;
    last_[k] = w[0];
    have_last_[k] = 1;
    d->count = w[0];
    for (uint32_t i = 0; i < MAX_SUMS; i++) {
        d->sums[i] = i < n_sums_ ? (int32_t)w[1u + i] : 0;
    }
    return *lost ? LINK_GAP : LINK_OK;
}

int link_commit(int k, uint32_t carr_step, uint32_t code_step)
{
    const uint32_t steps[2] = {carr_step, code_step};
    int status = serving();

    if (status != LINK_OK) {
        return status;
    }
    if (k < 0 || (uint32_t)k >= n_channels_) {
        return LINK_BAD_ARG;
    }
    return link_write(FPGA_CH(k, FPGA_CARR_STEP), steps, 2, 1);
}
