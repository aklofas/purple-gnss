"""The firmware's register header is the model's map, written by a generator and committed."""

import re
import subprocess
import sys
import types

import pytest
from conftest import FIRMWARE

from fpgamodel import frame
from fpgamodel import regmap as R

GENERATOR = FIRMWARE / "tools" / "gen_regmap.py"
HEADER = FIRMWARE / "link" / "fpga_regs.h"


def test_the_header_is_what_the_generator_writes(tmp_path):
    out = tmp_path / "fpga_regs.h"
    subprocess.run([sys.executable, str(GENERATOR), str(out)], check=True, capture_output=True)
    assert out.read_bytes() == HEADER.read_bytes()


def test_every_regmap_constant_is_in_the_header():
    defined = {
        name: int(value, 16)
        for name, value in re.findall(r"^#define FPGA_(\w+) +0x([0-9A-F]{8})u$", HEADER.read_text(), re.MULTILINE)
    }
    constants = {
        name: value for name, value in vars(R).items() if name.isupper() and isinstance(value, int)
    }
    assert len(constants) > 100 and defined == constants


def test_a_constant_that_is_no_word_of_32_bits_is_refused():
    sys.path.insert(0, str(GENERATOR.parent))
    import gen_regmap

    assert gen_regmap.constants() == {name: v for name, v in vars(R).items() if name.isupper() and isinstance(v, int)}
    assert gen_regmap.constants(types.SimpleNamespace(TOP=2**32 - 1, lower=-1, FLAG=True)) == {"TOP": 2**32 - 1}
    for value in (-1, 2**32):
        with pytest.raises(ValueError, match=f"OFF = {value}: not a word of 32 bits"):
            gen_regmap.constants(types.SimpleNamespace(OFF=value))
    # the two macros that do not have the name of the map's function
    for function, macro in (("dump_ack", "DUMP_ACK_ADDR"), ("ch_ctrl", "CH_CTRL_WORD"), ("ch", "CH"), ("pb_addr", "PB_ADDR")):
        assert callable(getattr(R, function)) and f"#define FPGA_{macro}(" in HEADER.read_text()
    assert "FPGA_DUMP_ACK_ADDR (the map's dump_ack" in gen_regmap.__doc__ and "FPGA_CH_CTRL_WORD (ch_ctrl" in gen_regmap.__doc__


def test_the_generator_imports_regmap_alone():
    # the header is the map's and nothing else's: no other module of the model is loaded
    guard = (
        "import runpy, sys\n"
        f"sys.argv = ['gen_regmap.py', sys.argv[1]]\n"
        f"runpy.run_path({str(GENERATOR)!r}, run_name='__main__')\n"
        "loaded = sorted(m for m in sys.modules if m.startswith('fpgamodel.'))\n"
        "assert loaded == ['fpgamodel.regmap'], loaded\n"
    )
    subprocess.run([sys.executable, "-c", guard, "/dev/null"], check=True, capture_output=True)


def test_write_flag_and_write_opcode_differ():
    # the flag is bit 7 alone; the opcode is a write's whole command byte, signature included
    assert (R.CMD_WRITE_FLAG, R.CMD_WRITE) == (0x80, 0x81)
    assert R.CMD_WRITE == R.CMD_WRITE_FLAG | R.CMD_SIGNATURE
    text = HEADER.read_text()
    assert "#define FPGA_CMD_WRITE_FLAG" in text and "#define FPGA_CMD_WRITE " in text


def test_the_frame_constants_are_the_reference_codes():
    assert R.CMD_MAX_WORDS == frame.MAX_WORDS == 256
    assert R.CMD_DUMMY_CLOCKS == 8


def test_the_link_counter_fields_cover_their_words():
    assert R.LINK_STATUS_REJECTED_MASK == 0xFFFF
    assert (R.LINK_STATUS_OVERRUN_SHIFT, R.LINK_STATUS_UNDERRUN_SHIFT) == (16, 24)
    assert R.LINK_STATUS2_LOST_MASK == 0xFFFF
    assert R.dump_tail_word(5, 0x12345678) == (5 << R.DUMP_TAIL_SLOT_SHIFT) | 0x5678
    assert (R.MEAS_BURST, R.MEAS_BURST_WORDS) == (R.MEAS_CODE_PHASE_FRAC, 6)
    assert R.MEAS_BURST + R.MEAS_BURST_WORDS - 1 == R.MEAS_SAMPLE_HI
