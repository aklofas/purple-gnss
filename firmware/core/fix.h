/* A standalone fix of one epoch: position, the receiver clock against each system's
   time, velocity and clock drift, by least squares on the epoch's pseudoranges and
   Dopplers with the store's data sets.

   The sequence and the arithmetic are the model's (fpgamodel.fix), operation for
   operation: binary64 throughout, every expression in the model's order, each sum in the
   order of the satellites. The library gives sqrt and fmod, which are exact to the
   rounding, and sin, cos, atan2, exp and pow, which two libraries may round differently
   in the last place: a fix on the model's library is the model's doubles, and a fix on
   another has values inside tolerances. Its status and its satellites were the model's
   in every run compared on the Cortex-M7's library; that is what those runs showed and
   no property of the arithmetic, since a test that falls within a last place of its
   limit (an elevation at the mask) may fall the other way on another library. A
   compiler may call sincos for a sine and a cosine of one angle, as the host's does
   with -O2: the model's doubles then rest on sincos giving what sin and cos give, which
   the host's tests compare on the library they run with.

   Free of the kernel and of allocation. Every loop is bounded and a step that is not a
   number never passes a test of convergence, so no value of a fix is ever not a number. */
#ifndef FIX_H
#define FIX_H

#include <stdbool.h>
#include <stdint.h>

#include "eph.h"
#include "obs.h"
#include "obs_consts.h"

#define FIX_SYSTEMS 2u                  /* GPS and Galileo, the order of their clocks */
#define FIX_UNKNOWNS (3u + FIX_SYSTEMS) /* the position and a clock a system, at most */

/* A satellite of the epoch at its time of transmission. */
struct fix_sat {
    double pos[3], vel[3]; /* ECEF, m and m/s */
    double clock, drift;   /* its clock's error, s and s/s */
    double pseudorange, doppler, cn0, tgd;
    int32_t ura;
    uint8_t system; /* 0 GPS, 1 Galileo */
    uint8_t prn;
};

/* A satellite's row of a pass. */
struct fix_row {
    double los[3]; /* the line of sight from the estimate */
    double res, var;
    uint8_t sat;
};

/* What one fix leaves the next: the last fix's position, and the passes the last call
   made (those of the solution from the Earth's center and of the solution proper). The
   rest is a call's satellites and rows, kept here and not on the stack; the matrices of
   FIX_UNKNOWNS by FIX_UNKNOWNS are locals. */
struct fix_state {
    double position[3];
    uint32_t passes;
    bool has_position;
    uint8_t n_sats, n_rows;
    struct fix_sat sat[OBS_SLOTS];
    struct fix_row row[OBS_SLOTS];
};

/* An epoch's fix, the log's fields: receiver time in ms of the week, the week, the
   status, and when it is FIX_OK the satellites used (a word a system, bit PRN - 1), the
   position (ECEF, m), the receiver clock's error against each system's time (m; 0 for a
   system without a satellite in the fix), the velocity (m/s) and the clock's drift
   (m/s). Any other status holds no satellites and zeros: FIX_FEW for fewer satellites
   than unknowns, among those the epoch gives (none without a week) or among those a
   pass's mask leaves; FIX_GDOP and FIX_RESIDUAL for the two checks; FIX_DIVERGED when
   the position's passes ran out, a pass's equations had no solution or its estimate lay
   on a satellite, and when the velocity's iteration did not settle or its equations had
   no solution. A velocity that is not had costs the position too: a fix is whole or it
   is none. */
struct fix {
    uint32_t ms;
    uint16_t week;
    uint8_t status;
    uint32_t used[FIX_SYSTEMS];
    double position[3];
    double clock[FIX_SYSTEMS];
    double velocity[3];
    double drift;
};

void fix_init(struct fix_state *state);

/* The fix of an epoch with the store's data sets, started from the state's last fix,
   which a new fix replaces; an epoch without one leaves it. Of each system the cells of
   its signal on 1575.42 MHz are taken, a satellite's first cell alone and a satellite
   only when its PRN has a bit in the word of those used. Returns the status. */
int fix_solve(struct fix_state *state, const struct obs_epoch *epoch, const struct eph_store *store,
              struct fix *out);

#endif
