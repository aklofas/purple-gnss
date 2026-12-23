"""Reading the measurement latch between two reads of the strobe count."""

import ctypes
from ctypes import POINTER, Structure, c_int, c_uint32, c_uint64

from linklib import Link, Script


class Measurement(Structure):
    _fields_ = [(name, c_uint32) for name in ("code_frac", "code_chip", "carr_phase", "dump_cnt")]
    _fields_ += [("sample", c_uint64)]


def test_the_latch_is_read_again_when_a_strobe_lands():
    script = Script()
    script.reply([9]).reply([1, 2, 3, 4, 5, 6]).reply([10])  # torn: the count moved
    script.reply([10]).reply([0x11, 0x22, 0x33, 0x44, 0x55, 0x66]).reply([10])
    link = Link(script, quad=True)
    link.lib.link_read_measurement.argtypes = [c_int, POINTER(Measurement)]
    m = Measurement()
    link.lib.link_read_measurement(1, ctypes.byref(m))
    script.done()
    assert [(f.cmd, f.addr, f.n) for f in link.frames[:3]] == [
        (0x21, 0x000E, 1), (0x61, 0x1130, 6), (0x21, 0x000E, 1),
    ]  # fmt: skip
    assert (m.code_frac, m.code_chip, m.carr_phase, m.dump_cnt) == (0x11, 0x22, 0x33, 0x44)
    assert m.sample == (0x66 << 32) | 0x55
