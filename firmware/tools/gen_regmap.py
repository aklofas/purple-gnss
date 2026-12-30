"""gen_regmap.py [FILE]: write the firmware's register header from the model's map.

Every upper-case integer of fpgamodel.regmap becomes FPGA_<NAME> with its value, a word of
32 bits, and the map's functions become macros: of the same names in upper case, but for
FPGA_DUMP_ACK_ADDR (the map's dump_ack; FPGA_DUMP_ACK is the address of slot 0's word) and
FPGA_CH_CTRL_WORD (ch_ctrl; FPGA_CH_CTRL is the register's offset). The header is committed
(default FILE: firmware/link/fpga_regs.h); a test regenerates it and compares.
"""

import sys
from pathlib import Path

from fpgamodel import regmap as R

HEADER = Path(__file__).resolve().parents[1] / "link" / "fpga_regs.h"

# the map's functions, as macros: name and parameters, the expression, what it is
MACROS = [
    ("CH(k, off)", "((uint16_t)(FPGA_CH_BASE + (uint32_t)(k) * FPGA_CH_STRIDE + (off)))",
     "address of register `off` of channel k"),
    ("DUMP_ACK_ADDR(k)", "((uint16_t)(FPGA_DUMP_ACK + (uint32_t)(k)))",
     "address of slot k's acknowledgment word, written with the dump's count"),
    ("PB_ADDR(i)", "((uint16_t)(FPGA_PB_ADDR0 + (uint32_t)(i) * (FPGA_PB_ADDR1 - FPGA_PB_ADDR0)))",
     "address of the word index of input i's playback memory"),
    ("PB_DATA(i)", "((uint16_t)(FPGA_PB_DATA0 + (uint32_t)(i) * (FPGA_PB_DATA1 - FPGA_PB_DATA0)))",
     "address of the data word of input i's playback memory"),
    ("CH_CTRL_WORD(enable, input, restart)",
     ("((uint32_t)((enable) ? FPGA_CH_CTRL_ENABLE : 0u) | ((restart) ? FPGA_CH_CTRL_INTEG_RESTART : 0u) \\\n"
      "     | ((uint32_t)(input) << FPGA_CH_CTRL_INPUT_SHIFT))"),
     "the CH_CTRL word for an enable bit, a sample input and the integration restart"),
    ("DUMP_BURST_WORDS(n_sums)", "((uint32_t)(n_sums) + 2u)",
     "words of a dump burst from DUMP_BURST: DUMP_HEAD, the build's sums, DUMP_TAIL"),
    ("DUMP_TAIL_WORD(k, count)",
     "(((uint32_t)(k) << FPGA_DUMP_TAIL_SLOT_SHIFT) | ((uint32_t)(count) & 0xFFFFu))",
     "the DUMP_TAIL word of slot k at a dump count"),
]


def constants(regmap=R) -> dict[str, int]:
    """The map's upper-case integers, in the order the map defines them. ValueError for one
    that is no word of 32 bits: the header writes each as eight digits and a `u`."""
    found = {
        name: value
        for name, value in vars(regmap).items()
        if name.isupper() and isinstance(value, int) and not isinstance(value, bool)
    }
    for name, value in found.items():
        if not 0 <= value < 2**32:
            raise ValueError(f"{name} = {value}: not a word of 32 bits")
    return found


def header() -> str:
    names = constants()
    width = max(len(name) for name in names) + len("FPGA_")
    lines = [
        "/* Register map of the FPGA receiver core: addresses, offsets, masks and values.",
        "   Written by tools/gen_regmap.py from the model's map (fpgamodel.regmap), which the",
        "   FPGA's own tests hold to the RTL. Do not edit: change the map and generate again. */",
        "#ifndef FPGA_REGS_H",
        "#define FPGA_REGS_H",
        "",
        "#include <stdint.h>",
        "",
    ]
    lines += [f"#define {'FPGA_' + name:<{width}} 0x{value:08X}u" for name, value in names.items()]
    lines.append("")
    for signature, expression, what in MACROS:
        lines += [f"/* {what} */", f"#define FPGA_{signature} \\\n    {expression}"]
    lines += ["", "#endif", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HEADER
    out.write_text(header())
    print(f"{out}: {len(constants())} constants, {len(MACROS)} macros")
