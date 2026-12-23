/*
 * The dump service: the calls the link's owner makes on one slot at a time while the
 * receiver runs. One owner, as for the register layer; the service's state is its own and
 * is reset for each session.
 */
#ifndef FPGA_SERVICE_H
#define FPGA_SERVICE_H

#include "fpga_link.h"

struct link_dump {
    uint32_t count;     /* DUMP_CNT: 1 for the slot's first dump after a reset */
    int32_t sums[8];    /* IE QE IP QP IL QL, and the data code's IPD QPD (0 from an image
                           with six sums) */
};

/* Take up a session that link_open began: no slot has a last count. Without this call for
   the session open now, the calls below return LINK_SESSION_OVER and send nothing. */
void link_service_reset(const struct link_session *s);

/* One read of DUMP_PENDING: bit k set while slot k holds a dump not yet acknowledged.
   `mask` is set only with LINK_OK. */
int link_pending(uint32_t *mask);

/* Read slot k's dump in one burst and acknowledge it by its count. A dump replaces the
   holding registers the moment it lands, its count with them, so the burst ends on a tail
   that names the slot and the count's low half: only a burst whose head and tail agree is
   one dump, and only such a one is acknowledged. The acknowledgment clears the pending bit
   only while that dump is still the one in the registers.
     LINK_OK    a new dump in `d`, the one after the last; `lost` is 0
     LINK_GAP   a new dump in `d`; `lost` dumps between the last and this one were never
                taken (the count's step less one, modulo 2^32)
     LINK_SEEN  the dump taken last came again, its acknowledgment having been lost: it is
                acknowledged again and not handed out
     LINK_TORN  head and tail disagree: nothing is acknowledged; read again
     LINK_BAD_ARG  the image has no slot k
   or the failure of the burst's read or of the acknowledgment's write. `d` and `lost` are
   set only with LINK_OK and LINK_GAP. */
int link_take_dump(int k, struct link_dump *d, uint32_t *lost);

/* Write slot k's carrier step and code step as one frame of two words: the write of the
   code step, the frame's last, puts both to use together. */
int link_commit(int k, uint32_t carr_step, uint32_t code_step);

#endif
