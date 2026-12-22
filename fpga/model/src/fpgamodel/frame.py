"""The SPI frame of the core, byte for byte: the reference a master's driver is tested against.

A frame is a five-byte header on lane 0 (the command byte of `regmap.CMD_*`, the word address
high byte first, the word count, a CRC-8 over those four), eight dummy clocks in a read, the
count's 32-bit words high byte first, and a CRC-16 over the header and the words, high byte
first, sent by whoever sent the words. A read closes with one more byte from the slave, the
complement of the CRC-16's low byte. The count byte holds 1 to 255, and 0 for 256 words.

Both CRCs take the bits in the order a single lane carries them, without reflection and
without a final inversion; the dummy clocks are not covered.
"""

from collections.abc import Iterable

from fpgamodel import regmap

MAX_WORDS = 256


class FrameError(ValueError):
    """A read whose length, closing byte or CRC-16 does not match."""


def _crc(data: bytes, crc: int, width: int, poly: int) -> int:
    top, mask = 1 << (width - 1), (1 << width) - 1
    for byte in data:
        crc ^= byte << (width - 8)
        for _ in range(8):
            crc = ((crc << 1) ^ poly if crc & top else crc << 1) & mask
    return crc


def crc8(data: bytes, crc: int = 0xFF) -> int:
    """The header's check byte: polynomial 0x07 from 0xFF, or continued from `crc`."""
    return _crc(data, crc, 8, 0x07)


def crc16(data: bytes, crc: int = 0xFFFF) -> int:
    """A frame's CRC-16: polynomial 0x1021 from 0xFFFF, or continued from `crc`."""
    return _crc(data, crc, 16, 0x1021)


def header(command: int, addr: int, n: int) -> bytes:
    """The five header bytes of a frame of `n` words (1 to 256) at word address `addr`."""
    if not 1 <= n <= MAX_WORDS:
        raise ValueError(f"a frame carries 1 to {MAX_WORDS} words, not {n}")
    if not 0 <= addr <= 0xFFFF:
        raise ValueError(f"address {addr:#x} is not 16 bits")
    head = bytes([command, addr >> 8, addr & 0xFF, n & 0xFF])
    return head + bytes([crc8(head)])


def _body(words: Iterable[int]) -> bytes:
    return b"".join(word.to_bytes(4, "big") for word in words)


def write_frame(command: int, addr: int, words: Iterable[int]) -> bytes:
    """Every byte a master sends in a write frame: header, words, CRC-16."""
    words = list(words)
    data = header(command, addr, len(words)) + _body(words)
    return data + crc16(data).to_bytes(2, "big")


def read_tail(head: bytes, words: Iterable[int], underrun: bool = False) -> bytes:
    """The three bytes a slave sends after the `words` of a read with header `head`: the
    CRC-16 and the complement of its low byte. After an underrun (`words` then being what was
    sent, zeros from the late word on) the CRC-16 goes out complemented, and the closing byte
    is still the complement of the byte before it."""
    crc = crc16(head + _body(words))
    if underrun:
        crc ^= 0xFFFF
    return bytes([crc >> 8, crc & 0xFF, ~crc & 0xFF])


def check_read(head: bytes, data: bytes) -> list[int]:
    """The words of a read, from the header sent and the bytes sampled after the dummy clocks
    (the words, the CRC-16, the closing byte). Raises `FrameError` when the bytes are not as
    many as the header's count asks, when the closing byte is not
    the complement of the byte before it (nobody answered: lanes at rest hold one level) or
    when the CRC-16 does not match (a bit error, or the slave's mark of an underrun).

    `head` is trusted: it is the caller's own header, the five bytes it sent, and the reply
    is judged against it. Anything else than a read header with its check byte is the
    caller's error, a `ValueError` that is no `FrameError`: repeating the read cures nothing."""
    if (len(head) != 5 or head[0] & regmap.CMD_SIGNATURE_MASK != regmap.CMD_SIGNATURE
            or head[0] & regmap.CMD_WRITE & ~regmap.CMD_SIGNATURE_MASK
            or head[4] != crc8(head[:4])):  # fmt: skip
        raise ValueError(f"{bytes(head).hex()} is not a read header")
    n = head[3] or MAX_WORDS
    if len(data) != 4 * n + 3:
        raise FrameError(f"length: {len(data)} bytes for a read of {n} words")
    if data[-1] != ~data[-2] & 0xFF:
        raise FrameError(f"closing byte {data[-1]:#04x} after {data[-2]:#04x}")
    crc = crc16(head + data[:-3])
    if crc != int.from_bytes(data[-3:-1], "big"):
        raise FrameError(f"CRC-16 {data[-3:-1].hex()} where the frame's is {crc:04x}")
    return [int.from_bytes(data[i:i + 4], "big") for i in range(0, 4 * n, 4)]


def chunks(addr: int, n: int, increment: bool) -> list[tuple[int, int]]:
    """The (address, word count) of each frame of a burst of `n` words from `addr`: frames of
    `MAX_WORDS`, then the rest. A burst whose addresses do not all fit 16 bits is refused
    whole, before its first frame goes out (the slave's address would wrap to 0)."""
    last = addr + n - 1 if increment and n else addr
    if not 0 <= addr <= last <= 0xFFFF:
        raise ValueError(f"a burst from {addr:#x} to {last:#x} does not fit 16 bits of address")
    return [(addr + done if increment else addr, min(MAX_WORDS, n - done))
            for done in range(0, n, MAX_WORDS)]
