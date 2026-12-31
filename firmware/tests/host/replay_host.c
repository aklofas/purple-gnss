/* What the host tests need of the tracking loops' core beside its own three functions: a
   loop run over a whole stream in one call, the sizes of the structures the tests mirror,
   and the signals' constants and codes as the core is built with them. */
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "loop.h"
#include "loop_codes.h"

const uint32_t core_host_sizeof_loop = sizeof(struct loop);
const uint32_t core_host_sizeof_config = sizeof(struct loop_config);
const uint32_t core_host_sizeof_result = sizeof(struct loop_result);

/* A loop from `c` over n dumps: sums holds eight a dump, lost and late one each, and a
   late flag is told before its dump's update. -1 for a start the loop refuses. */
int core_host_replay(const struct loop_config *c, const int32_t *sums, const uint32_t *lost,
                     const uint8_t *late, size_t n, struct loop_result *results)
{
    struct loop l;

    if (loop_init(&l, c) != 0)
        return -1;
    for (size_t k = 0; k < n; k++) {
        if (late[k])
            loop_late_commit(&l);
        loop_update(&l, sums + 8 * k, lost[k], results + k);
    }
    return 0;
}

struct core_host_codes {
    double carrier, chip_rate, dll_slope, data_axis_re, data_axis_im;
    uint32_t epoch_chips, prns, n_sec, n_data_sec, symbol_epochs, sec_codes;
};

void core_host_codes(int signal, struct core_host_codes *out)
{
    const struct loop_codes *c = &LOOP_CODES[signal];

    out->carrier = c->carrier;
    out->chip_rate = c->chip_rate;
    out->dll_slope = c->dll_slope;
    out->data_axis_re = c->data_axis_re;
    out->data_axis_im = c->data_axis_im;
    out->epoch_chips = c->epoch_chips;
    out->prns = c->prns;
    out->n_sec = c->n_sec;
    out->n_data_sec = c->n_data_sec;
    out->symbol_epochs = c->symbol_epochs;
    out->sec_codes = c->sec_codes;
}

/* the bytes of each signal's table of its tracked component's codes */
const uint32_t core_host_sec_bytes[LOOP_SIGNALS] = {
    [LOOP_L5] = sizeof loop_sec_l5, [LOOP_E5A] = sizeof loop_sec_e5a,
};

/* The chips of a code the core would use, copied to `chips`: their number. Where the core
   gives none: 0 for a signal without the code, -1 for a PRN the signal does not have. -2
   for a code the core gives for such a PRN, of which nothing is copied: the refusal is the
   core's to make, and is seen here to be made. */
static int copy(const struct loop_codes *c, uint32_t prn, const int8_t *code, uint32_t n,
                int8_t *chips)
{
    const int has = prn >= 1 && prn <= c->prns;

    if (code == NULL)
        return has && n == 0 ? 0 : -1;
    if (!has)
        return -2;
    memcpy(chips, code, n);
    return (int)n;
}

int core_host_secondary(int signal, uint32_t prn, int8_t *chips)
{
    const struct loop_codes *c = &LOOP_CODES[signal];

    return copy(c, prn, loop_secondary(c, prn), c->n_sec, chips);
}

int core_host_data_secondary(int signal, uint32_t prn, int8_t *chips)
{
    const struct loop_codes *c = &LOOP_CODES[signal];

    return copy(c, prn, loop_data_secondary(c, prn), c->n_data_sec, chips);
}
