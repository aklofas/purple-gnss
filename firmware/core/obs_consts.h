/* The constants a running receiver's rules are built with. Written by
   tools/gen_obs_consts.py from the model (fpgamodel.nav, fpgamodel.store, fpgamodel.obs,
   fpgamodel.fix, fpgamodel.obslog) and from pyrx where the model takes them from there.
   Do not edit: change the model and generate again. */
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
#define OBS_PHASE_ALIGN_L5   (-0.25) /* cycles added to a phase */
#define OBS_CHIPS_E5A        10230u /* chips of a code period */
#define OBS_PHASE_ALIGN_E5A  (-0.25) /* cycles added to a phase */

/* A fix's status. */
#define FIX_OK       0
#define FIX_FEW      1
#define FIX_GDOP     2
#define FIX_RESIDUAL 3
#define FIX_DIVERGED 4

/* The fix. */
#define FIX_SIGNAL_GPS     0u /* a system's signal on 1575.42 MHz, by the log's code */
#define FIX_SIGNAL_GALILEO 3u
#define FIX_MAX_PRN        32u /* a system's satellites used are a word of 32 bits */
#define FIX_MAX_ITER       10u /* steps of an iteration, at most */
#define FIX_MAX_GDOP       30.0 /* the GDOP over which a geometry gives no fix */
#define FIX_MASK           0x1.0c152382d7365p-2 /* 0.2617993877991494, rad, 15 degrees: no satellite under this elevation */
#define FIX_CONVERGED_POS  0x1.a36e2eb1c432dp-14 /* 0.0001, m: a step under it ends the position's iteration */
#define FIX_CONVERGED_VEL  0x1.0c6f7a0b5ed8dp-20 /* 1e-06, m/s: and the velocity's */
#define FIX_ON_EARTH       6000000.0 /* m from the center, past which an estimate has a sky */
#define FIX_KEPLER_ITER    10u /* steps of Kepler's equation */
#define FIX_KEPLER_LIMIT   0x1.19799812dea11p-40 /* 1e-12, rad: a last step that is not under it means no position */
#define FIX_GEODETIC_ITER  8u /* rounds of the latitude's iteration */
#define FIX_DT             0x1.0624dd2f1a9fcp-11 /* 0.0005, s to each side of the central differences */
#define FIX_C_LIGHT        299792458.0 /* m/s */
#define FIX_OMEGA_E        0x1.31da7d7cb8d5bp-14 /* 7.2921151467e-05, rad/s, the Earth's rotation */
#define FIX_MU_GPS         398600500000000.0 /* m^3/s^2 */
#define FIX_MU_GAL         398600441800000.0 /* m^3/s^2 */
#define FIX_F_REL          (-0x1.e87deae177a99p-32) /* -4.442807633e-10, s/sqrt(m), the relativistic term of a GPS clock */
#define FIX_F_REL_GAL      (-0x1.e87de88bcafd0p-32) /* -4.442807309e-10, and of a Galileo clock */
#define FIX_LAMBDA_L1      0x1.85b8b06a70079p-3 /* 0.19029367279836487, m, the wavelength on 1575.42 MHz */
#define FIX_WGS84_A        6378137.0 /* m */
#define FIX_WGS84_E2       0x1.b6b90f1fe94f0p-8 /* 0.0066943799901413165, the ellipsoid's eccentricity squared */
#define FIX_HUMIDITY       0x1.6666666666666p-1 /* 0.7, of the standard atmosphere */
#define FIX_ERR_CODE       0x1.3333333333333p-2 /* 0.3, m: the terms of a pseudorange's variance */
#define FIX_ERR_CBIAS      0x1.3333333333333p-2 /* 0.3, m */
#define FIX_ERR_BRDCI      0.5 /* of the ionosphere's delay */
#define FIX_ERR_SAAS       0x1.3333333333333p-2 /* 0.3, m */
#define FIX_MIN_EL_WEIGHT  0x1.657184ae74487p-4 /* 0.08726646259971647, rad: the elevation's term is that of this one below it */
#define FIX_CN0_SIGMA      1.5 /* m at the reference C/N0 */
#define FIX_CN0_REF        45.0 /* dB-Hz */

/* The accuracy a data set's index names, m. */
static const double FIX_URA_BOUNDS[15] = {
    2.4, 3.4, 4.85, 6.85, 9.65, 13.65, 24.0, 48.0,
    96.0, 192.0, 384.0, 768.0, 1536.0, 3072.0, 6144.0,
};

/* The limit of the residuals' weighted squares, by the satellites over the unknowns less one. */
static const double FIX_CHI2[32] = {
    10.8, 13.8, 16.3, 18.5, 20.5, 22.5, 24.3, 26.1,
    27.9, 29.6, 31.3, 32.9, 34.5, 36.1, 37.7, 39.3,
    40.8, 42.3, 43.8, 45.3, 46.8, 48.3, 49.7, 51.2,
    52.6, 54.1, 55.5, 56.9, 58.3, 59.7, 61.1, 62.5,
};

/* The ionosphere parameters while the store has none: four of the amplitude, four of the period. */
static const double FIX_IONO_DEFAULT[8] = {
    1.118e-08, -7.451e-09, -5.961e-08, 1.192e-07,
    116700.0, -229400.0, -131100.0, 1049000.0,
};

/* The log: a frame, the records' types and their payloads. */
#define OLOG_SYNC         0xA5u /* a frame's first byte */
#define OLOG_FORMAT       1u /* the format's version, in a log's header */
#define OLOG_OVERHEAD     8u /* the bytes of a frame around its payload */
#define OLOG_REC_HEADER   1u
#define OLOG_REC_EPOCH    2u
#define OLOG_REC_BLOCK    3u
#define OLOG_REC_FIX      4u
#define OLOG_REC_EVENT    5u
#define OLOG_HEADER_BYTES 17u /* the bytes of a record's payload */
#define OLOG_EPOCH_BYTES  23u /* before its cells */
#define OLOG_CELL_BYTES   38u
#define OLOG_BLOCK_BYTES  51u
#define OLOG_FIX_BYTES    87u
#define OLOG_EVENT_BYTES  2u

#endif
