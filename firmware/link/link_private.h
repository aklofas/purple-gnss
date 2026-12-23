/* What the link's own source files share. No program includes this. */
#ifndef LINK_PRIVATE_H
#define LINK_PRIVATE_H

#include "fpga_link.h"

extern const struct link_transport *link_transport_;
extern const struct link_config *link_config_;

/* the session open now; its number is 0 before the first */
extern struct link_session link_session_;

/* the four counts from the two words they are kept in */
void link_counters_set_(struct link_counters *out, uint32_t status, uint32_t status2);

/* One word as a one-lane frame, sent once, whatever the session's state: it neither counts
   as a failed read nor toward the session's end. */
int link_probe_(uint16_t addr, uint32_t *word);
void link_session_resume_(void);          /* frames go out again, nothing unanswered yet */
void link_session_end_(void);             /* every call returns LINK_SESSION_OVER */
uint32_t link_session_take_number_(void); /* one higher than the last since link_init */

/* slot k was programmed: its dump counts begin again */
void link_service_void_slot_(int k);

#endif
