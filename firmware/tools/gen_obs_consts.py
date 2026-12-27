"""gen_obs_consts.py [FILE]: write the header of the constants a running receiver's rules
are built with.

The navigation data decode's, the data set store's, the observations', the fix's and the
log's, from the model (fpgamodel.nav, fpgamodel.store, fpgamodel.obs, fpgamodel.fix,
fpgamodel.obslog)
and from pyrx where the model takes them from there. The header is committed (default
FILE: firmware/core/obs_consts.h); a test regenerates it and compares.
"""

import sys
from pathlib import Path

from pyrx import bitsync, gpstime, lnav, orbits
from pyrx._obstime import AGREE_MIN
from pyrx.signalspec import SIGNALS

from fpgamodel import fix, nav, obs, obslog, store

HEADER = Path(__file__).resolve().parents[1] / "core" / "obs_consts.h"
DATA_BITS = 24  # of a word's 30, before its six parity bits
CHI2_ROWS = 32  # of the table of limits: for as many satellites over the unknowns

TOP = """\
/* The constants a running receiver's rules are built with. Written by
   tools/gen_obs_consts.py from the model (fpgamodel.nav, fpgamodel.store, fpgamodel.obs,
   fpgamodel.fix, fpgamodel.obslog) and from pyrx where the model takes them from there.
   Do not edit: change the model and generate again. */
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


def real(value: float) -> tuple[str, str]:
    """A binary64 constant as C text and a note: one that a short decimal does not name
    exactly is written in hexadecimal, bit for bit, with its decimal beside it."""
    value = float(value)
    short = value == round(value * 1024) / 1024
    text = repr(value) if short else value.hex()
    return (f"({text})" if value < 0 else text), ("" if short else f"{value!r}, ")


def observations() -> str:
    def number(name: str, note: str, unsigned: bool = True):
        return (f"OBS_{name}", f"{getattr(obs, name)}{'u' if unsigned else ''}", note)

    def measure(name: str, value: float, note: str):
        text, decimal = real(value)
        return (f"OBS_{name}", text, decimal + note)

    lo, hi = obs.E5A_WINDOW_MS
    rows = [
        number("TRAVEL_MS", "the travel time that sets the clock", False),
        number("AGREE_MS", "transmit times this close agree", False),
        ("OBS_AGREE_MIN", f"{AGREE_MIN}u", "and this many in agreement outvote the others"),
        number("HISTORY", "results back for which a slot keeps its state"),
        number("GRID_NS", "an L5 pilot's distance from its L1 slot's periods, at most", False),
        number("SYNC_STANDS", "coherent sums after which a pilot's sync has stood"),
        ("OBS_E5A_TRAVEL_MS", str(lo), "the least travel time an E5a pilot's time is chosen with"),
        ("OBS_E5A_SPAN_MS", str(hi - lo), "and the ms of travel times above it"),
        measure("TURN_LIMIT", obs.TURN_LIMIT, "cycles of residual past which a count of turns is not believed"),
        number("START_DUMPS", "dumps of a track whose phases carry the lost-lock bit", False),
        number("FADE_DUMPS", "held dumps that are a fade"),
        number("FADE_SPAN_DUMPS", "within this many dumps", False),
        ("OBS_COAST_RETURN", str(obs.COAST_RETURN), "dumps after a coasted sum that carry it"),
        measure("NEAR_WRAP", obs.NEAR_WRAP, "cycles: a sum's phase error this large is near the wrap"),
        measure("PLI_LOCKED", obs.PLI_LOCKED, "a lock window is locked from this value on"),
        ("OBS_WEEK_MS", f"INT64_C({obs.WEEK_MS})", ""),
        measure("M_PER_MS", obs.M_PER_MS, "the speed of light in m/ms"),
        ("OBS_LLI_SLIP", str(obs.LLI_SLIP), ""),
        ("OBS_LLI_HALF_CYCLE", str(obs.LLI_HALF_CYCLE), ""),
        ("OBS_FLAG_PHASE", str(obslog.FLAG_PHASE), "a cell's flags beside the two above: a phase is given"),
        ("OBS_FLAG_LOST", str(obslog.FLAG_LOST), "the dump under way was lost"),
        ("OBS_NO_WEEK", f"0x{obslog.NO_WEEK:04X}u", "an epoch's week while none is known"),
        ("OBS_NO_SLOT", f"0x{obslog.NO_SLOT:02X}u", "an event's slot when it is no slot's"),
    ]  # fmt: skip
    text = defines("The observations.", rows)
    causes = ("FIRST", "START", "WINDOW", "FADE", "COAST", "WRAP", "POLARITY", "GAP", "LATE",
              "TURNS", "NAMED")  # fmt: skip
    text += defines(
        "Why a phase carries the lost-lock bit.",
        [(f"OBS_CAUSE_{name}", f"{getattr(obs, f'CAUSE_{name}')}u", "") for name in causes],
    )
    rows = []
    for name in obs.SYSTEMS:
        spec = SIGNALS[name]
        rows.append((f"OBS_CHIPS_{name}", f"{spec.code_length}u", "chips of a code period"))
        rows.append(measure(f"PHASE_ALIGN_{name}", spec.phase_align, "cycles added to a phase"))
    return text + defines("The signals, in the order of the loops' and of the log's codes.", rows)


def table(name: str, values, per_line: int, note: str) -> str:
    """A table of binary64 constants under a comment."""
    texts = [repr(float(v)) for v in values]  # a decimal names its nearest binary64
    lines = [", ".join(texts[i : i + per_line]) for i in range(0, len(texts), per_line)]
    return (
        f"\n/* {note} */\n"
        f"static const double {name}[{len(texts)}] = {{\n    " + ",\n    ".join(lines) + ",\n};\n"
    )


def fixes() -> str:
    def measure(name: str, value: float, note: str):
        text, decimal = real(value)
        return (f"FIX_{name}", text, decimal + note)

    statuses = ("OK", "FEW", "GDOP", "RESIDUAL", "DIVERGED")
    text = defines(
        "A fix's status.",
        [(f"FIX_{name}", str(getattr(fix, f"FIX_{name}")), "") for name in statuses],
    )
    g, e = (obslog.SIGNAL_CODES[fix.FIX_SIGNAL[system]] for system in ("G", "E"))
    rows = [
        ("FIX_SIGNAL_GPS", f"{g}u", "a system's signal on 1575.42 MHz, by the log's code"),
        ("FIX_SIGNAL_GALILEO", f"{e}u", ""),
        ("FIX_MAX_PRN", f"{fix.MAX_PRN}u", "a system's satellites used are a word of 32 bits"),
        ("FIX_MAX_ITER", f"{fix.FIX_MAX_ITER}u", "steps of an iteration, at most"),
        measure("MAX_GDOP", fix.FIX_MAX_GDOP, "the GDOP over which a geometry gives no fix"),
        measure("MASK", fix.MASK, f"rad, {fix.FIX_MASK_DEG:g} degrees: no satellite under this elevation"),
        measure("CONVERGED_POS", fix._CONVERGED_POS, "m: a step under it ends the position's iteration"),
        measure("CONVERGED_VEL", fix._CONVERGED_VEL, "m/s: and the velocity's"),
        measure("ON_EARTH", fix._ON_EARTH, "m from the center, past which an estimate has a sky"),
        ("FIX_KEPLER_ITER", f"{fix.KEPLER_ITER}u", "steps of Kepler's equation"),
        measure("KEPLER_LIMIT", fix.KEPLER_LIMIT, "rad: a last step that is not under it means no position"),
        ("FIX_GEODETIC_ITER", f"{fix.GEODETIC_ITER}u", "rounds of the latitude's iteration"),
        measure("DT", fix._DT, "s to each side of the central differences"),
        measure("C_LIGHT", fix.C_LIGHT, "m/s"),
        measure("OMEGA_E", fix.OMEGA_E, "rad/s, the Earth's rotation"),
        measure("MU_GPS", fix.MU_GPS, "m^3/s^2"),
        measure("MU_GAL", fix.MU_GAL, "m^3/s^2"),
        measure("F_REL", fix.F_REL, "s/sqrt(m), the relativistic term of a GPS clock"),
        measure("F_REL_GAL", fix.F_REL_GAL, "and of a Galileo clock"),
        measure("LAMBDA_L1", fix.LAMBDA_L1, "m, the wavelength on 1575.42 MHz"),
        measure("WGS84_A", fix.WGS84_A, "m"),
        measure("WGS84_E2", fix.WGS84_E2, "the ellipsoid's eccentricity squared"),
        measure("HUMIDITY", fix.HUMIDITY, "of the standard atmosphere"),
        measure("ERR_CODE", fix._ERR_CODE, "m: the terms of a pseudorange's variance"),
        measure("ERR_CBIAS", fix._ERR_CBIAS, "m"),
        measure("ERR_BRDCI", fix._ERR_BRDCI, "of the ionosphere's delay"),
        measure("ERR_SAAS", fix._ERR_SAAS, "m"),
        measure("MIN_EL_WEIGHT", fix._MIN_EL_WEIGHT, "rad: the elevation's term is that of this one below it"),
        measure("CN0_SIGMA", fix.CN0_SIGMA, "m at the reference C/N0"),
        measure("CN0_REF", fix.CN0_REF, "dB-Hz"),
    ]  # fmt: skip
    text += defines("The fix.", rows)
    text += table("FIX_URA_BOUNDS", fix.URA_BOUNDS, 8, "The accuracy a data set's index names, m.")
    text += table(
        "FIX_CHI2", fix._CHI2[:CHI2_ROWS], 8,
        "The limit of the residuals' weighted squares, by the satellites over the unknowns less one.",
    )  # fmt: skip
    return text + table(
        "FIX_IONO_DEFAULT", (*fix.IONO_DEFAULT.alpha, *fix.IONO_DEFAULT.beta), 4,
        "The ionosphere parameters while the store has none: four of the amplitude, four of the period.",
    )  # fmt: skip


def logs() -> str:
    kinds = ("HEADER", "EPOCH", "BLOCK", "FIX", "EVENT")
    payloads = (
        ("HEADER", obslog.HEADER, "the bytes of a record's payload"),
        ("EPOCH", obslog.EPOCH, "before its cells"),
        ("CELL", obslog.OBSERVATION, ""),
        ("BLOCK", obslog.BLOCK, ""),
        ("FIX", obslog.FIX, ""),
        ("EVENT", obslog.EVENT, ""),
    )
    rows = [
        ("OLOG_SYNC", f"0x{obslog.SYNC:02X}u", "a frame's first byte"),
        ("OLOG_FORMAT", f"{obslog.FORMAT}u", "the format's version, in a log's header"),
        ("OLOG_OVERHEAD", f"{obslog.OVERHEAD}u", "the bytes of a frame around its payload"),
    ]
    rows += [(f"OLOG_REC_{kind}", f"{getattr(obslog, f'REC_{kind}')}u", "") for kind in kinds]
    rows += [(f"OLOG_{name}_BYTES", f"{dtype.itemsize}u", note) for name, dtype, note in payloads]
    return defines("The log: a frame, the records' types and their payloads.", rows)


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
    return text + observations() + fixes() + logs() + BOTTOM


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HEADER
    out.write_text(header())
