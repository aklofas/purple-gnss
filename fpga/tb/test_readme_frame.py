"""The SPI frames, command bytes and CRC check values that fpga/README.md prints, against
fpgamodel.frame and fpgamodel.regmap."""

import re

from fpgamodel import frame
from fpgamodel import regmap as R
from tb.conftest import FPGA

SECTION = (FPGA / "README.md").read_text().split("\n## SPI transaction\n")[1].split("\n## ")[0]


def _example(label: str) -> bytes:
    """The bytes of the example line that starts with `label`."""
    (line,) = [text for text in SECTION.splitlines() if text.startswith(label)]
    return bytes.fromhex(line[len(label):])


def test_example_frames():
    assert _example("write CODE_STEP_HI = 1, channel 0  ") == frame.write_frame(
        R.CMD_WRITE, R.ch(0, R.CODE_STEP_HI), [1])
    assert _example("write CARR_STEP, CODE_STEP, channel 0  ") == frame.write_frame(
        R.CMD_WRITE | R.CMD_INCR, R.ch(0, R.CARR_STEP), [0x40000000, 0x2BA5E354])
    head = _example("read ID  ")
    assert head == frame.header(R.CMD_READ, R.ID, 1)
    reply = _example("the slave's reply  ")
    assert reply == R.ID_VALUE.to_bytes(4, "big") + frame.read_tail(head, [R.ID_VALUE])
    assert frame.check_read(head, reply) == [R.ID_VALUE]


def test_command_bytes():
    (sentence,) = re.findall(r"So the commands are (.*?)\(`fpgamodel\.regmap\.CMD_\*`\)", SECTION,
                             flags=re.DOTALL)
    listed = [int(value, 16) for value in re.findall(r"0x[0-9A-F]{2}", sentence)]
    assert listed == [R.CMD_READ, R.CMD_READ | R.CMD_INCR,
                      R.CMD_READ | R.CMD_QUAD, R.CMD_READ | R.CMD_INCR | R.CMD_QUAD,
                      R.CMD_WRITE, R.CMD_WRITE | R.CMD_INCR,
                      R.CMD_WRITE | R.CMD_QUAD, R.CMD_WRITE | R.CMD_INCR | R.CMD_QUAD]
    assert f"| 4:0 | the signature `{R.CMD_SIGNATURE:05b}` |" in SECTION


def test_crc_check_values():
    (values,) = re.findall(r"`123456789` they give (0x[0-9A-F]+) and (0x[0-9A-F]+)", SECTION)
    assert [int(value, 16) for value in values] == [frame.crc8(b"123456789"),
                                                   frame.crc16(b"123456789")]
