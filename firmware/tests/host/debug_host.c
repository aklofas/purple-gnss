#include "fpga_service.h"

/* the sizes of the structures the tests mirror */
#define SIZE_OF(name) const uint32_t link_host_sizeof_##name = sizeof(struct name)
SIZE_OF(link_set_job);
SIZE_OF(link_slot_job);
SIZE_OF(link_session);
SIZE_OF(link_slot_cfg);
SIZE_OF(link_config);
SIZE_OF(link_request);
SIZE_OF(link_service_cfg);

/* The debug build's stop, for the host tests: it tells the test and returns, where a
   program on the board would halt. */
void link_host_set_stop(void (*hook)(const char *why));
void link_debug_stop(const char *why);

static void (*hook_)(const char *why);

void link_host_set_stop(void (*hook)(const char *why))
{
    hook_ = hook;
}

void link_debug_stop(const char *why)
{
    if (hook_) {
        hook_(why);
    }
}
