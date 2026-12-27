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

#endif
