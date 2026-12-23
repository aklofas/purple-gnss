"""gen_vectors.py FILE: write frames from the reference code fpgamodel.frame as a C header,
for fpga_link_test.c to hold the C register layer to."""

import sys
from pathlib import Path

from fpgamodel import frame
from fpgamodel import regmap as R


def c_bytes(data: bytes) -> str:
    return "{" + ", ".join(f"0x{b:02X}" for b in data) + "}"


def long_words(n: int) -> list[int]:
    return [(i * 2654435761 + 0x12345678) & 0xFFFFFFFF for i in range(n)]


writes = [
    (R.CMD_WRITE, R.ch(0, R.CODE_STEP_HI), [1]),
    (R.CMD_WRITE | R.CMD_INCR, R.ch(0, R.CARR_STEP), [0x40000000, 0x2BA5E354]),
    (R.CMD_WRITE | R.CMD_QUAD, 0x0100, [0xABCD]),
    (R.CMD_WRITE | R.CMD_INCR | R.CMD_QUAD, 0x0101, [1, 2, 3]),
    (R.CMD_WRITE, R.dump_ack(17), [0xFFFFFFFF]),
]
reads = [
    (R.CMD_READ, R.ID, [R.ID_VALUE], False),
    (R.CMD_READ | R.CMD_INCR, R.ID, [R.ID_VALUE, R.VERSION_ALL], False),
    (R.CMD_READ | R.CMD_INCR | R.CMD_QUAD, 0x120F, [5, 0xFFFFFFFF, 2, 3, 0xFFFFFFFC, 5, 6, 0x02000005], False),
    (R.CMD_READ, R.ID, [0], True),  # an underrun at the first word: zeros and the complemented CRC
]
out = ["/* Written by gen_vectors.py from fpgamodel.frame. */",
       f"#define VEC_CRC8_CHECK 0x{frame.crc8(b'123456789'):02X}u",
       f"#define VEC_CRC16_CHECK 0x{frame.crc16(b'123456789'):04X}u",
       f"#define VEC_VERSION 0x{R.VERSION_ALL:08X}u",
       "struct vec { uint8_t cmd; uint16_t addr; uint32_t n; uint32_t words[8]; uint8_t bytes[48]; uint32_t n_bytes; };",
       "static const struct vec write_vectors[] = {"]
for cmd, addr, words in writes:
    data = frame.write_frame(cmd, addr, words)
    out.append(f"    {{0x{cmd:02X}, 0x{addr:04X}, {len(words)}, {{{', '.join(hex(w) + 'u' for w in words)}}}, "
               f"{c_bytes(data)}, {len(data)}}},")
out += ["};", "/* a read: bytes is the header, then what the slave sends after the dummy clocks */",
        "static const struct vec read_vectors[] = {"]
for cmd, addr, words, underrun in reads:
    head = frame.header(cmd, addr, len(words))
    reply = b"".join(w.to_bytes(4, "big") for w in words) + frame.read_tail(head, words, underrun)
    out.append(f"    {{0x{cmd:02X}, 0x{addr:04X}, {len(words)}, {{{', '.join(hex(w) + 'u' for w in words)}}}, "
               f"{c_bytes(head + reply)}, {len(head + reply)}}},")
out.append("};")
n_underrun = len(reads) - 1
out.append(f"#define VEC_UNDERRUN {n_underrun}   /* the read vector the slave marked as an underrun */")
# a frame of 256 words (count byte 0): the words by formula, header and CRC here
words = long_words(256)
data = frame.write_frame(R.CMD_WRITE, 0x0101, words)
out += ["#define VEC_LONG_MUL 2654435761u", "#define VEC_LONG_ADD 0x12345678u",
        f"static const uint8_t long_head[5] = {c_bytes(data[:5])};",
        f"static const uint8_t long_crc[2] = {c_bytes(data[-2:])};"]
Path(sys.argv[1]).write_text("\n".join(out) + "\n")
print(f"{sys.argv[1]}:", len(writes), "writes,", len(reads), "reads, one 256-word frame")
