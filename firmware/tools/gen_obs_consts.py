"""gen_obs_consts.py [FILE]: write the header of the constants a running receiver's rules
are built with.

The navigation data decode's and the data set store's, from the model (fpgamodel.nav,
fpgamodel.store, fpgamodel.obs) and from pyrx where the model takes them from there. The
header is committed (default FILE: firmware/core/obs_consts.h); a test regenerates it and
compares.
"""

import sys
from pathlib import Path

from pyrx import bitsync, gpstime, lnav, orbits
from pyrx._obstime import AGREE_MIN
from pyrx.signalspec import SIGNALS

from fpgamodel import nav, obs, store

HEADER = Path(__file__).resolve().parents[1] / "core" / "obs_consts.h"
DATA_BITS = 24  # of a word's 30, before its six parity bits

TOP = """\
/* The constants a running receiver's rules are built with. Written by
   tools/gen_obs_consts.py from the model (fpgamodel.nav, fpgamodel.store, fpgamodel.obs)
   and from pyrx where the model takes them from there. Do not edit: change the model and
   generate again. */
#ifndef OBS_CONSTS_H
#define OBS_CONSTS_H

#include <stdint.h>
"""

BOTTOM = """
#endif
"""


def defines(title: str, rows) -> str:
    """A block of defines under a comment; a row is (name, value text, comment)."""
    width = max(len(name) for name, _, _ in rows)
    lines = [f"\n/* {title} */"]
    lines += [
        f"#define {name:<{width}} {value}" + (f" /* {note} */" if note else "")
        for name, value, note in rows
    ]
    return "\n".join(lines) + "\n"


def parity() -> str:
    """The parity equations of IS-GPS-200's table 20-XIV as masks over a word's data bits."""
    masks, from_d29 = [], []
    for start, taps in lnav._PARITY:
        masks.append(sum(1 << (DATA_BITS - tap) for tap in taps))
        from_d29.append(int(start == 29))
    return (
        "\n/* A word's parity bits D25 to D30 (IS-GPS-200, table 20-XIV): each is the parity of\n"
        "   the data bits its mask names (d1 the highest of 24) and of one of the two last bits\n"
        "   of the word before, D29* where the flag is set and D30* where it is not. */\n"
        f"static const uint32_t NAV_PARITY_TAPS[{len(masks)}] = {{\n    "
        + ", ".join(f"0x{m:06X}u" for m in masks)
        + ",\n};\n"
        f"static const uint8_t NAV_PARITY_D29[{len(masks)}] = {{"
        + ", ".join(map(str, from_d29))
        + "};\n"
    )


def header() -> str:
    preamble = int("".join(str(int(b)) for b in lnav.PREAMBLE), 2)
    text = TOP
    text += defines(
        "The navigation data decode of GPS L1 C/A.",
        [
            ("NAV_BIT_START", f"{nav.BIT_START}u", "the dump at which the count of sign changes begins"),
            ("NAV_SYNC_WINDOW", f"{bitsync.SYNC_WINDOW}u", "dumps of a window of that count"),
            ("NAV_EPOCHS_PER_BIT", f"{bitsync.EPOCHS_PER_BIT}u", "dumps of a data bit"),
            ("NAV_MIN_EDGES", f"{bitsync.MIN_EDGES}u", "sign changes on a phase that stands out, at least"),
            ("NAV_MIN_EDGE_CONTRAST", repr(float(bitsync.MIN_EDGE_CONTRAST)),
             "and this many times the other phases' mean"),
            ("NAV_BIT_DROP_WINDOWS", f"{nav.BIT_DROP_WINDOWS}u",
             "clear windows in a row naming another phase that drop the phase"),
            ("NAV_WORD_BITS", f"{lnav.WORD_BITS}u", ""),
            ("NAV_SUBFRAME_BITS", f"{lnav.SUBFRAME_BITS}u", ""),
            ("NAV_HISTORY_BITS", f"{nav.HISTORY_BITS}u", "the last bits a decoder keeps"),
            ("NAV_PREAMBLE", f"0x{preamble:02X}u", "a subframe's first eight bits"),
            ("NAV_SUBFRAME_S", f"{lnav.SUBFRAME_S}u", "s of a subframe"),
            ("NAV_TOW_COUNTS", f"{bitsync.TOW_COUNTS}u", "subframes of a week: the HOW's count wraps there"),
            ("NAV_WEEK_S", f"{gpstime.WEEK_S}u", "s of a week"),
        ],
    )  # fmt: skip
    names = ("PHASE", "TAG", "BLOCK", "TAG_DROPPED", "RESTART")
    text += defines(
        "What happened at one dump of a decoder.",
        [(f"NAV_EV_{name}", f"{getattr(nav, f'NAV_EV_{name}')}u", "") for name in names],
    )
    text += parity()
    text += defines(
        "The data sets.",
        [
            ("EPH_GPS_PRNS", f"{len(SIGNALS['L1CA'].prns)}u", ""),
            ("EPH_GALILEO_PRNS", f"{len(SIGNALS['E1'].prns)}u", ""),
            ("EPH_MAX_URA", str(orbits.MAX_URA), "the accuracy index up to which a set is used"),
            ("EPH_IONO_PAGE", f"{lnav.IONO_PAGE_SV_ID}u",
             "the page of subframe 4 with the ionosphere parameters"),
            ("EPH_WEEKS_10_BIT", str(store.WEEKS_10_BIT), "weeks the broadcast week number counts"),
            ("EPH_WEEK_ROLLOVER", str(gpstime.GPS_WEEK_ROLLOVER),
             "the week a first week number of 0 names"),
            ("EPH_AGREE_MIN", f"{AGREE_MIN}u",
             "satellites in agreement that outvote those that contradict them"),
        ],
    )  # fmt: skip
    events = ("TRACK_END", "TAG_DROPPED", "CLOCK_SET", "CLOCK_RESET", "SET_SKIPPED", "SET_LATE",
              "SEQ_REPEAT")  # fmt: skip
    text += defines(
        "The receiver's events.",
        [(f"EVT_{name}", str(getattr(obs, f"EVT_{name}")), "") for name in events]
        + [("EVT_DATA_SET", str(store.EVT_DATA_SET), "")],
    )
    return text + BOTTOM


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HEADER
    out.write_text(header())
