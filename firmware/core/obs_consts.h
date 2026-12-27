/* The constants a running receiver's rules are built with. Written by
   tools/gen_obs_consts.py from the model (fpgamodel.nav, fpgamodel.store, fpgamodel.obs)
   and from pyrx where the model takes them from there. Do not edit: change the model and
   generate again. */
#ifndef OBS_CONSTS_H
#define OBS_CONSTS_H

#include <stdint.h>

/* The navigation data decode of GPS L1 C/A. */
#define NAV_BIT_START         1500u /* the dump at which the count of sign changes begins */
#define NAV_SYNC_WINDOW       2000u /* dumps of a window of that count */
#define NAV_EPOCHS_PER_BIT    20u /* dumps of a data bit */
#define NAV_MIN_EDGES         5u /* sign changes on a phase that stands out, at least */
#define NAV_MIN_EDGE_CONTRAST 3.0 /* and this many times the other phases' mean */
#define NAV_BIT_DROP_WINDOWS  3u /* clear windows in a row naming another phase that drop the phase */
#define NAV_WORD_BITS         30u
#define NAV_SUBFRAME_BITS     300u
#define NAV_HISTORY_BITS      362u /* the last bits a decoder keeps */
#define NAV_PREAMBLE          0x8Bu /* a subframe's first eight bits */
#define NAV_SUBFRAME_S        6u /* s of a subframe */
#define NAV_TOW_COUNTS        100800u /* subframes of a week: the HOW's count wraps there */
#define NAV_WEEK_S            604800u /* s of a week */

/* What happened at one dump of a decoder. */
#define NAV_EV_PHASE       1u
#define NAV_EV_TAG         2u
#define NAV_EV_BLOCK       4u
#define NAV_EV_TAG_DROPPED 8u
#define NAV_EV_RESTART     16u

/* A word's parity bits D25 to D30 (IS-GPS-200, table 20-XIV): each is the parity of
   the data bits its mask names (d1 the highest of 24) and of one of the two last bits
   of the word before, D29* where the flag is set and D30* where it is not. */
static const uint32_t NAV_PARITY_TAPS[6] = {
    0xEC7CD2u, 0x763E69u, 0xBB1F34u, 0x5D8F9Au, 0xAEC7CDu, 0x2DEA27u,
};
static const uint8_t NAV_PARITY_D29[6] = {1, 0, 1, 0, 0, 1};

/* The data sets. */
#define EPH_GPS_PRNS      32u
#define EPH_GALILEO_PRNS  36u
#define EPH_MAX_URA       9 /* the accuracy index up to which a set is used */
#define EPH_IONO_PAGE     56u /* the page of subframe 4 with the ionosphere parameters */
#define EPH_WEEKS_10_BIT  1024 /* weeks the broadcast week number counts */
#define EPH_WEEK_ROLLOVER 2048 /* the week a first week number of 0 names */
#define EPH_AGREE_MIN     3u /* satellites in agreement that outvote those that contradict them */

/* The receiver's events. */
#define EVT_TRACK_END   1
#define EVT_TAG_DROPPED 2
#define EVT_CLOCK_SET   3
#define EVT_CLOCK_RESET 4
#define EVT_SET_SKIPPED 5
#define EVT_SET_LATE    6
#define EVT_SEQ_REPEAT  7
#define EVT_DATA_SET    8

/* The observations. */
#define OBS_TRAVEL_MS       68 /* the travel time that sets the clock */
#define OBS_AGREE_MS        25 /* transmit times this close agree */
#define OBS_AGREE_MIN       3u /* and this many in agreement outvote the others */
#define OBS_HISTORY         16u /* results back for which a slot keeps its state */
#define OBS_GRID_NS         1000 /* an L5 pilot's distance from its L1 slot's periods, at most */
#define OBS_SYNC_STANDS     10u /* coherent sums after which a pilot's sync has stood */
#define OBS_E5A_TRAVEL_MS   22 /* the least travel time an E5a pilot's time is chosen with */
#define OBS_E5A_SPAN_MS     100 /* and the ms of travel times above it */
#define OBS_TURN_LIMIT      0.25 /* cycles of residual past which a count of turns is not believed */
#define OBS_START_DUMPS     2000 /* dumps of a track whose phases carry the lost-lock bit */
#define OBS_FADE_DUMPS      50u /* held dumps that are a fade */
#define OBS_FADE_SPAN_DUMPS 500 /* within this many dumps */
#define OBS_COAST_RETURN    20 /* dumps after a coasted sum that carry it */
#define OBS_NEAR_WRAP       0x1.6666666666666p-2 /* 0.35, cycles: a sum's phase error this large is near the wrap */
#define OBS_PLI_LOCKED      0.25 /* a lock window is locked from this value on */
#define OBS_WEEK_MS         INT64_C(604800000)
#define OBS_M_PER_MS        0x1.24c41d4fdf3b6p+18 /* 299792.458, the speed of light in m/ms */
#define OBS_LLI_SLIP        1
#define OBS_LLI_HALF_CYCLE  2
#define OBS_FLAG_PHASE      4 /* a cell's flags beside the two above: a phase is given */
#define OBS_FLAG_LOST       8 /* the dump under way was lost */
#define OBS_NO_WEEK         0xFFFFu /* an epoch's week while none is known */
#define OBS_NO_SLOT         0xFFu /* an event's slot when it is no slot's */

/* Why a phase carries the lost-lock bit. */
#define OBS_CAUSE_FIRST    1u
#define OBS_CAUSE_START    2u
#define OBS_CAUSE_WINDOW   4u
#define OBS_CAUSE_FADE     8u
#define OBS_CAUSE_COAST    16u
#define OBS_CAUSE_WRAP     32u
#define OBS_CAUSE_POLARITY 64u
#define OBS_CAUSE_GAP      128u
#define OBS_CAUSE_LATE     256u
#define OBS_CAUSE_TURNS    512u
#define OBS_CAUSE_NAMED    1024u

/* The signals, in the order of the loops' and of the log's codes. */
#define OBS_CHIPS_L1CA       1023u /* chips of a code period */
#define OBS_PHASE_ALIGN_L1CA 0.0 /* cycles added to a phase */
#define OBS_CHIPS_L5         10230u /* chips of a code period */
#define OBS_PHASE_ALIGN_L5   -0.25 /* cycles added to a phase */
#define OBS_CHIPS_E5A        10230u /* chips of a code period */
#define OBS_PHASE_ALIGN_E5A  -0.25 /* cycles added to a phase */

#endif
