/* What the host tests need of the receiver's rules in the core beside its own functions:
   the sizes of the structures the tests keep or mirror, and a satellite's current data
   set whether or not it may be used. */
#include <stddef.h>
#include <stdint.h>

#include "eph.h"
#include "nav.h"

const uint32_t obs_host_sizeof_nav = sizeof(struct nav);
const uint32_t obs_host_sizeof_nav_block = sizeof(struct nav_block);
const uint32_t obs_host_sizeof_nav_step = sizeof(struct nav_step);
const uint32_t obs_host_sizeof_eph_store = sizeof(struct eph_store);
const uint32_t obs_host_sizeof_eph_set = sizeof(struct eph_set);
const uint32_t obs_host_sizeof_eph_iono = sizeof(struct eph_iono);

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
