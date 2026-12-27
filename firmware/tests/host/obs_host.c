/* What the host tests need of the receiver's rules in the core beside its own functions:
   the sizes of the structures the tests keep or mirror, a satellite's current data set
   whether or not it may be used, and what a receiver holds of its clock and its sets. */
#include <stddef.h>
#include <stdint.h>

#include "eph.h"
#include "fix.h"
#include "nav.h"
#include "obs.h"

const uint32_t obs_host_sizeof_nav = sizeof(struct nav);
const uint32_t obs_host_sizeof_nav_block = sizeof(struct nav_block);
const uint32_t obs_host_sizeof_nav_step = sizeof(struct nav_step);
const uint32_t obs_host_sizeof_eph_store = sizeof(struct eph_store);
const uint32_t obs_host_sizeof_eph_set = sizeof(struct eph_set);
const uint32_t obs_host_sizeof_eph_iono = sizeof(struct eph_iono);
const uint32_t obs_host_sizeof_obs_rx = sizeof(struct obs_rx);
const uint32_t obs_host_sizeof_obs_turns = sizeof(struct obs_turns);
const uint32_t obs_host_sizeof_obs_counter = sizeof(struct obs_counter);
const uint32_t obs_host_sizeof_obs_clock = sizeof(struct obs_clock);
const uint32_t obs_host_sizeof_obs_config = sizeof(struct obs_config);
const uint32_t obs_host_sizeof_obs_slot_config = sizeof(struct obs_slot_config);
const uint32_t obs_host_sizeof_obs_latch_set = sizeof(struct obs_latch_set);
const uint32_t obs_host_sizeof_obs_sampled = sizeof(struct obs_sampled);
const uint32_t obs_host_sizeof_obs_cell = sizeof(struct obs_cell);
const uint32_t obs_host_sizeof_obs_epoch = sizeof(struct obs_epoch);
const uint32_t obs_host_sizeof_fix_state = sizeof(struct fix_state);
const uint32_t obs_host_sizeof_fix = sizeof(struct fix);
const uint32_t obs_host_slots = OBS_SLOTS;
const uint32_t obs_host_queue = OBS_QUEUE;

/* The store keeps the GPS PRNs first, then Galileo's. */
const struct eph_set *obs_host_current(const struct eph_store *s, uint8_t system, uint8_t prn)
{
    const unsigned prns = system == EPH_GPS ? EPH_GPS_PRNS : system == EPH_GALILEO ? EPH_GALILEO_PRNS : 0;
    const struct eph_sat *sat;

    if (prn < 1 || prn > prns)
        return NULL;
    sat = &s->sat[(system == EPH_GPS ? 0u : EPH_GPS_PRNS) + prn - 1u];
    return sat->has_current ? &sat->current : NULL;
}

/* A receiver's clock, the slot that set it and the count of sets that never came: 1 with
   the clock, 0 while it has none. */
int obs_host_clock(const struct obs_rx *rx, struct obs_clock *clock, int32_t *slot, uint64_t *skipped)
{
    *clock = rx->clock;
    *slot = rx->clock_slot;
    *skipped = rx->skipped;
    return rx->has_clock;
}

/* What a fix left the next: the passes of the last call, and 1 with the last fix's
   position when there is one. */
int obs_host_fix_state(const struct fix_state *state, double *position, uint32_t *passes)
{
    position[0] = state->position[0];
    position[1] = state->position[1];
    position[2] = state->position[2];
    *passes = state->passes;
    return state->has_position;
}
