"""gen_loop_codes.py [FILE]: write the header of the signals the tracking loops run on.

For GPS L1 C/A, GPS L5 and Galileo E5a, from pyrx's signal specifications: the carrier, the
chip rate, the chips of a 1 ms epoch, the code discriminator's slope, the data component's
axis, and the secondary codes of the tracked component and of the data component. The
header is committed (default FILE: firmware/core/loop_codes.h); a test regenerates it and
compares.
"""

import sys
from pathlib import Path

from pyrx.signalspec import SIGNALS, SignalSpec

HEADER = Path(__file__).resolve().parents[1] / "core" / "loop_codes.h"
NAMES = ("L1CA", "L5", "E5A")  # in the order of enum loop_signal

TOP = """\
/* The signals the tracking loops run on: their constants and their secondary codes.
   Written by tools/gen_loop_codes.py from pyrx's signal specifications (pyrx.signalspec).
   Do not edit: change the specifications and generate again (make secondary).

   A secondary code is one chip per code period, +1 for a chip value 0 and -1 for a 1.
   The Neuman-Hofman codes of GPS L5 are those of IS-GPS-705 (3.3.3.1.2 for I5, 3.3.2.3
   for Q5). CS20 of Galileo E5a-I and CS100 of each E5a-Q code number are those of
   Tables 22 and 23 of the European GNSS (Galileo) Open Service Signal-In-Space Interface
   Control Document, Issue 2.2, (c) European Union 2025; the document's terms of use and
   its Annex H are kept in pyrx/src/pyrx/data (NOTICE.txt there says whose the codes
   are). */
#ifndef LOOP_CODES_H
#define LOOP_CODES_H

#include <stddef.h>
#include <stdint.h>

#include "loop.h"

struct loop_codes {
    double carrier;       /* Hz */
    double chip_rate;     /* chips/s */
    double dll_slope;     /* the code discriminator's slope over a plain code's */
    /* where a data symbol 0 lies on the data component's prompt when the pilot's prompt,
       its secondary chip removed, is real and positive */
    double data_axis_re, data_axis_im;
    uint16_t epoch_chips;   /* chips of a 1 ms epoch */
    uint16_t prns;          /* the signal's PRNs are 1 to this */
    uint16_t n_sec;         /* chips of the tracked component's secondary code; 0: none */
    uint16_t n_data_sec;    /* chips of the data component's */
    uint16_t symbol_epochs; /* epochs a data symbol */
    uint16_t sec_codes;     /* codes in `sec`: one for every PRN, or one per PRN */
    const int8_t *sec;      /* sec_codes codes of n_sec chips, one after the other */
    const int8_t *data_sec; /* n_data_sec chips, the same for every PRN */
};
"""

BOTTOM = """\

/* The secondary code of a signal's tracked component for a PRN, n_sec chips; NULL for a PRN
   the signal does not have or a signal without one. */
static inline const int8_t *loop_secondary(const struct loop_codes *c, uint32_t prn)
{
    if (prn < 1 || prn > c->prns || c->n_sec == 0)
        return NULL;
    return c->sec + (size_t)(c->sec_codes == 1 ? 0 : prn - 1) * c->n_sec;
}

/* The secondary code of a signal's data component for a PRN, n_data_sec chips; NULL as
   above. */
static inline const int8_t *loop_data_secondary(const struct loop_codes *c, uint32_t prn)
{
    if (prn < 1 || prn > c->prns || c->n_data_sec == 0)
        return NULL;
    return c->data_sec;
}

#endif
"""


def rows(codes: list[list[int]]) -> str:
    """The initializer of a table of codes: one braced code a block, 25 chips a line."""
    blocks = []
    for code in codes:
        lines = [", ".join(f"{chip:2d}" for chip in code[i : i + 25]) for i in range(0, len(code), 25)]
        blocks.append("    {" + ",\n     ".join(lines) + "}")
    return ",\n".join(blocks)


def flat(codes: list[list[int]]) -> str:
    """The initializer of one array that holds the codes one after the other, 25 chips a
    line; where there are several, each under its PRN. One array, not a table of rows: a
    pointer to a chip may then be stepped to any other."""
    blocks = []
    for prn, code in enumerate(codes, 1):
        lines = [", ".join(f"{chip:2d}" for chip in code[i : i + 25]) for i in range(0, len(code), 25)]
        label = f"    /* PRN {prn} */\n" if len(codes) > 1 else ""
        blocks.append(label + "     " + ",\n     ".join(lines))
    return ",\n".join(blocks)


def tables(name: str, spec: SignalSpec) -> tuple[str, dict]:
    """The code tables of a pilot signal as C, and the names its entry refers to."""
    low = name.lower()
    codes = [spec.secondary(prn).tolist() for prn in spec.prns]
    if all(code == codes[0] for code in codes):
        codes = codes[:1]
    data = [spec.data_secondary(prn).tolist() for prn in spec.prns]
    if any(code != data[0] for code in data):
        raise SystemExit(f"{name}: the data component's secondary code differs between PRNs")
    if any(chip not in (1, -1) for code in (*codes, data[0]) for chip in code):
        raise SystemExit(f"{name}: a secondary chip that is not +1 or -1")
    n_sec, n_data = len(codes[0]), len(data[0])
    text = (
        f"\nstatic const int8_t loop_sec_{low}[{len(codes)} * {n_sec}] = {{\n{flat(codes)}\n}};\n"
        f"static const int8_t loop_data_sec_{low}[{n_data}] =\n{rows([data[0]])[3:]};\n"
    )
    return text, {
        "n_sec": n_sec, "n_data_sec": n_data, "sec_codes": len(codes),
        "sec": f"loop_sec_{low}", "data_sec": f"loop_data_sec_{low}",
    }  # fmt: skip


def header() -> str:
    text, entries = TOP, []
    for name in NAMES:
        spec = SIGNALS[name]
        if spec.epochs != 1 or spec.prns != range(1, len(spec.prns) + 1):
            raise SystemExit(f"{name}: not a signal of 1 ms code periods with PRNs from 1")
        codes = {"n_sec": 0, "n_data_sec": 0, "sec_codes": 0, "sec": "NULL", "data_sec": "NULL"}
        if spec.pilot:
            more, codes = tables(name, spec)
            text += more
        entries.append(
            f"    [LOOP_{name}] = {{\n"
            f"        .carrier = {spec.carrier!r}, .chip_rate = {spec.chip_rate!r},"
            f" .dll_slope = {spec.dll_slope!r},\n"
            f"        .data_axis_re = {spec.data_axis.real!r}, .data_axis_im = {spec.data_axis.imag!r},\n"
            f"        .epoch_chips = {spec.code_length}, .prns = {len(spec.prns)},"
            f" .n_sec = {codes['n_sec']}, .n_data_sec = {codes['n_data_sec']},\n"
            f"        .symbol_epochs = {spec.symbol_epochs}, .sec_codes = {codes['sec_codes']},\n"
            f"        .sec = {codes['sec']}, .data_sec = {codes['data_sec']},\n"
            f"    }},\n"
        )
    longest = max(len(SIGNALS[name].secondary(1)) for name in NAMES if SIGNALS[name].pilot)
    text += f"\n#define LOOP_SIGNALS {len(NAMES)}\n"
    text += f"#define LOOP_SEC_MAX {longest} /* chips of the longest secondary code */\n"
    text += "static const struct loop_codes LOOP_CODES[LOOP_SIGNALS] = {\n" + "".join(entries) + "};\n"
    return text + BOTTOM


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HEADER
    out.write_text(header())
