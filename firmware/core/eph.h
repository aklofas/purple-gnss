/*
 * The navigation data a running receiver keeps: for each satellite one data set in use,
 * the ionosphere parameters, and the week the satellites name.
 *
 * This is the model's store (fpga/model, fpgamodel.store) in C, and it gives the model's
 * answers, a set's doubles bit for bit: each is the broadcast integer times its scale,
 * exact, and for an angle times pi, the one product that rounds, in that order. The
 * rules, which this header and the model's module state (the receiver's rules page has
 * no section on the data sets):
 *
 * - The last subframes 1, 2 and 3 of a GPS satellite make a set whenever their issue
 *   numbers agree.
 * - The newest set of a satellite replaces the one before, which is gone. A set from
 *   outside is the current one until the satellite's own replaces it.
 * - A set is used when it says healthy with an accuracy index of EPH_MAX_URA or less,
 *   its orbit can be evaluated, and the time asked for is inside its fit interval. A set
 *   that may not be used is kept all the same, so the satellite is left out. Healthy is a
 *   health code of zero: any other refuses the satellite, also one that concerns only
 *   signals the receiver does not use. The alert flag of a handover word is not read, and
 *   an alerted satellite's data is used.
 * - The week is the one the subframes 1 name, the 10-bit number counted on from the first
 *   one's era. Satellites that name different weeks are settled by a majority of
 *   EPH_AGREE_MIN.
 *
 * The store has a place for the GPS PRNs 1 to 32 and the Galileo PRNs 1 to 36; Galileo
 * sets come from outside only. Nothing here allocates, waits or calls a kernel.
 */
#ifndef EPH_H
#define EPH_H

#include <stdbool.h>
#include <stdint.h>

#include "nav.h"
#include "obs_consts.h"

#define EPH_GPS 'G'
#define EPH_GALILEO 'E'
#define EPH_SATS (EPH_GPS_PRNS + EPH_GALILEO_PRNS)

/* A satellite's data set: the clock and orbit parameters of subframes 1 to 3 under the
   names and in the units of pyrx's Ephemeris (s, m, rad and their rates; toc and toe in s
   of the week, wn the 10-bit week number, the integers as broadcast), with the time of
   the week at which the subframe 1 it was last made from began and the week of that time
   (until the satellite's next subframe 1, those of a set from outside loaded since).
   For a Galileo set tgd and tgd2 are the two group delays. The time a set was received at
   is not kept: nothing here reads it. */
struct eph_set {
    double tgd, toc, af2, af1, af0;
    double crs, delta_n, m0, cuc, e, cus, sqrt_a, toe, aodo;
    double cic, omega0, cis, i0, crc, omega, omega_dot, idot;
    double tgd2;
    int32_t wn, code_l2, ura, health, iodc, l2p, iode, fit;
    int32_t week, tow1;
    uint8_t system, prn;
};

/* The Klobuchar coefficients of subframe 4 page 18. */
struct eph_iono {
    double alpha[4], beta[4];
};

struct eph_sat {
    struct eph_set current;
    int32_t week, tow1; /* of the satellite's last subframe 1, or of its set from outside */
    bool has_current, named;
};

/* The store's state, all of it. */
struct eph_store {
    struct eph_sat sat[EPH_SATS];
    /* a GPS satellite's last subframes 1 to 3, each word's 24 data bits, and which of
       the three have come */
    uint32_t sub[EPH_GPS_PRNS][3][NAV_WORDS];
    uint8_t held[EPH_GPS_PRNS];
    struct eph_iono iono;
    int32_t last_week; /* the week named last, which dates the next */
    bool has_iono, has_week;
};

void eph_init(struct eph_store *s);

/* Take the block of a decoder's step, if it has one: EVT_DATA_SET when it completes a set
   that differs from the satellite's current one, else 0; a repeat takes the current one's
   place without an event. The block is a decoder's: neither
   its parity nor the data ID of a page of subframe 4 is checked again. A block of a
   satellite without a place, or one that names no subframe of 1 to 3, changes no set. */
int eph_block(struct eph_store *s, const struct nav_step *step);

/* Take a set from outside as its satellite's current one. 0, or -1 for a satellite the
   store has no place for. */
int eph_load(struct eph_store *s, const struct eph_set *set);

/* The satellite's set for the time `tow` of the week `week`; NULL when it has none or
   its set may not be used then. */
const struct eph_set *eph_usable(const struct eph_store *s, uint8_t system, uint8_t prn,
                                 int32_t week, double tow);

/* The week of the time `tow` of the week as the satellite names it, `tow` less than half
   a week from its last subframe 1: 1 with *week, 0 for a satellite that has named none. */
int eph_named(const struct eph_store *s, uint8_t system, uint8_t prn, double tow, int32_t *week);

/* The week of the time `tow` of the week: 1 with *week, 0 while no satellite has named
   one or while the satellites contradict each other on it. */
int eph_week(const struct eph_store *s, double tow, int32_t *week);

/* The ionosphere parameters; NULL until a page 18 has come. */
const struct eph_iono *eph_iono(const struct eph_store *s);

#endif
