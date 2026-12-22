"""The SPI frames, command bytes and CRC check values that fpga/README.md prints, against
fpgamodel.frame and fpgamodel.regmap."""

import re

from fpgamodel import frame
from fpgamodel import regmap as R
from fpgamodel.channel import code_step, nco_step
from tb.conftest import FPGA

SECTION = (FPGA / "README.md").read_text().split("\n## SPI transaction\n")[1].split("\n## ")[0]
EVN_GUIDE = (FPGA / "targets" / "evn" / "README.md").read_text()


def _example(label: str) -> bytes:
    """The bytes of the example line that starts with `label`."""
    (line,) = [text for text in SECTION.splitlines() if text.startswith(label)]
    return bytes.fromhex(line[len(label):])


def _written(frame_bytes: bytes) -> list[int]:
    """The words of a write frame: what stands between its five header bytes and its
    CRC-16."""
    words = frame_bytes[5:-2]
    return [int.from_bytes(words[i:i + 4], "big") for i in range(0, len(words), 4)]


def test_example_writes_set_the_rates_the_text_names():
    # the two write frames in the order printed: the high bits of the code step, then the
    # carrier step and the code step's low word, which commits all three
    assert "(sent in this order the two writes set 6 MHz and 1.023 Mchip/s at 24 MHz:" in SECTION
    fs = 24e6
    high_label, pair_label = "write CODE_STEP_HI = 0, channel 0  ", "write CARR_STEP, CODE_STEP, channel 0  "
    assert SECTION.index(high_label) < SECTION.index(pair_label)
    high, pair = _example(high_label), _example(pair_label)
    carrier, code = nco_step(6e6, fs), code_step(1.023e6, fs)
    assert high == frame.write_frame(R.CMD_WRITE, R.ch(0, R.CODE_STEP_HI), [code >> 32])
    assert pair == frame.write_frame(
        R.CMD_WRITE | R.CMD_INCR, R.ch(0, R.CARR_STEP), [carrier, code & 0xFFFF_FFFF])
    (code_high,), (carr_word, code_low) = _written(high), _written(pair)
    assert carr_word / 2**32 * fs == 6e6
    assert abs((code_high << 32 | code_low) / 2**34 * fs - 1.023e6) < fs / 2**34


def test_example_read():
    head = _example("read ID  ")
    assert head == frame.header(R.CMD_READ, R.ID, 1)
    reply = _example("the slave's reply  ")
    assert reply == R.ID_VALUE.to_bytes(4, "big") + frame.read_tail(head, [R.ID_VALUE])
    assert frame.check_read(head, reply) == [R.ID_VALUE]


def _sck_periods(n: int, write: bool, lanes: int) -> int:
    """SCK periods of a frame of `n` words: the header on lane 0, a read's eight dummy
    clocks, then the words and what follows them on `lanes` lanes."""
    head = frame.header(R.CMD_WRITE if write else R.CMD_READ, 0, n)
    if write:
        rest = len(frame.write_frame(R.CMD_WRITE, 0, [0] * n)) - len(head)
    else:
        rest = 4 * n + len(frame.read_tail(head, [0] * n))
    return len(head) * 8 + (0 if write else 8) + rest * 8 // lanes


def test_the_service_round_s_lengths_are_the_frame_layout_s():
    text = " ".join((FPGA / "README.md").read_text().split())
    for lanes, each, round_, latch in ((1, "104 + 10 × (392 + 88 + 120)", "6,208", "2,848"),
                                      (4, "62 + 10 × (134 + 52 + 60)", "2,584", "1,144")):  # fmt: skip
        one, ten, six = (_sck_periods(n, False, lanes) for n in (1, 10, 6))
        ack, steps = _sck_periods(1, True, lanes), _sck_periods(2, True, lanes)
        assert each == f"{one} + 10 × ({ten} + {ack} + {steps})"
        assert round_ == f"{2 * one + 10 * (ten + ack + steps):,}"
        assert latch == f"{2 * one + 10 * six:,}"
        assert f"2 × {each} = {round_}" in text and latch in text
    # the closed-loop bench's own round scaled to ten channels: three reads of DUMP_PENDING
    # a dump, one of MEAS_SEQ, and the latch as one-word reads inside two more
    one = _sck_periods(1, False, 1)
    bench = 2 * one + 10 * (2 * one + 392 + 88 + 120) + 62 * one
    assert f"{bench:,}" == "14,736" and "14,736 periods" in text
    assert round(bench * 82.6e-6, 1) == 1.2 and round(1e3 / 82.6, 1) == 12.1  # ms, MHz


def test_the_octospi_address_word_packs_the_header_at_every_count():
    # the master profile sends the header's last four bytes as one 32-bit address, high byte
    # first: the word address, the count byte and the check byte. 256 words go as a count
    # byte of 0; packed as the number 256 they would add one to the word address
    for text in (SECTION, EVN_GUIDE):
        assert "AR = address << 16 | count byte << 8 | check byte" in " ".join(text.split())
        assert "0 for 256 words" in " ".join(text.split())
    addr = R.ch(0, R.CODE_WR_DATA)
    for n in (1, 255, 256):
        head = frame.header(R.CMD_WRITE, addr, n)
        ar = addr << 16 | head[3] << 8 | head[4]
        assert head[3] == n % 256
        assert bytes([head[0]]) + ar.to_bytes(4, "big") == head
    assert (addr << 16 | 256 << 8) >> 16 == addr + 1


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
