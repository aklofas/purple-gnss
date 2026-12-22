import random

import numpy as np
import pytest

from fpgamodel import frame
from fpgamodel import regmap as R

OLD_SIGNATURE = 0b10110  # of the frame before the header had a count and a check byte
READ_COMMANDS = [R.CMD_READ | incr | quad for incr in (0, R.CMD_INCR) for quad in (0, R.CMD_QUAD)]


def serial_crc(data: bytes, width: int, poly: int, crc: int) -> int:
    """The CRC as a shift register taking one bit per clock, high bit of each byte first."""
    top, mask = 1 << (width - 1), (1 << width) - 1
    for byte in data:
        for bit in range(7, -1, -1):
            carry = bool(crc & top) != bool(byte >> bit & 1)
            crc = (crc << 1) & mask
            if carry:
                crc ^= poly
    return crc


def test_crc_check_values():
    assert frame.crc8(b"123456789") == 0xFB
    assert frame.crc16(b"123456789") == 0x29B1
    rng = random.Random(1)
    for length in (0, 1, 5, 37):
        data = rng.randbytes(length)
        assert frame.crc8(data) == serial_crc(data, 8, 0x07, 0xFF)
        assert frame.crc16(data) == serial_crc(data, 16, 0x1021, 0xFFFF)
    # a CRC continues from the value it is given
    assert frame.crc16(b"6789", frame.crc16(b"12345")) == 0x29B1
    assert frame.crc8(b"6789", frame.crc8(b"12345")) == 0xFB


def test_header():
    head = frame.header(0x81, 0x1004, 1)
    assert head[:4] == bytes([0x81, 0x10, 0x04, 0x01])
    assert head[4] == frame.crc8(head[:4]) and len(head) == 5
    assert frame.header(0x01, 0x0000, 255)[3] == 255
    assert frame.header(0x01, 0x0000, 256)[3] == 0
    assert frame.MAX_WORDS == 256
    for addr, n in ((0x1004, 0), (0x1004, 257), (0x10000, 1), (-1, 1)):
        with pytest.raises(ValueError):
            frame.header(0x81, addr, n)
    assert frame.header(0x81, 0xFFFF, 256)[1:4] == b"\xff\xff\x00"


def flipped(data: bytes, bit: int) -> bytes:
    out = bytearray(data)
    out[bit // 8] ^= 0x80 >> (bit % 8)
    return bytes(out)


def test_write_frame_and_read_tail():
    rng = random.Random(2)
    for n in (1, 3, 256):
        words = [rng.getrandbits(32) for _ in range(n)]
        body = b"".join(w.to_bytes(4, "big") for w in words)
        head = frame.header(0xC1, 0x0123, n)
        crc = frame.crc16(head + body)

        assert frame.write_frame(0xC1, 0x0123, words) == head + body + crc.to_bytes(2, "big")

        rhead = frame.header(0x41, 0x0123, n)
        rcrc = frame.crc16(rhead + body)
        tail = frame.read_tail(rhead, words)
        assert tail == bytes([rcrc >> 8, rcrc & 0xFF, ~rcrc & 0xFF])
        assert frame.check_read(rhead, body + tail) == words

        # after an underrun: the complement of the CRC, and the complement of its low byte as sent
        bad = frame.read_tail(rhead, words, underrun=True)
        assert bad == bytes([~rcrc >> 8 & 0xFF, ~rcrc & 0xFF, rcrc & 0xFF])
        with pytest.raises(frame.FrameError, match="CRC-16"):
            frame.check_read(rhead, body + bad)

        for data in (body + tail[:2], body + tail + b"\x00", body[4:] + tail, b""):
            with pytest.raises(frame.FrameError, match="length"):
                frame.check_read(rhead, data)

        if n == 256:
            continue
        for bit in range(8 * (4 * n + 3)):
            # a flip in the CRC's low byte or in the closing byte breaks their pairing, any
            # other the CRC
            what = "closing byte" if bit >= 8 * (4 * n + 1) else "CRC-16"
            with pytest.raises(frame.FrameError, match=what):
                frame.check_read(rhead, flipped(body + tail, bit))

    for words in ([], [0] * 257):
        with pytest.raises(ValueError):
            frame.write_frame(0x81, 0x0000, words)
    assert not issubclass(ValueError, frame.FrameError) and issubclass(frame.FrameError, ValueError)


def byte_table(width: int, poly: int) -> np.ndarray:
    """What a CRC register holding each byte value in its top bits becomes after eight clocks
    of zero data."""
    top = width - 8
    return np.array([serial_crc(b"\x00", width, poly, value << top) for value in range(256)],
                    dtype=np.uint16)


def test_constant_lanes_never_pass():
    """A read nobody answers samples the lanes' rest levels: zeros on one lane, 0x88 on four.
    For some headers the CRC-16 of the header and such "data" is itself that constant; the
    closing byte, which must be the complement of the byte before it, is what rejects those."""
    t8, t16 = byte_table(8, 0x07), byte_table(16, 0x1021)
    addrs = np.arange(1 << 16, dtype=np.uint16)
    states = np.arange(1 << 16, dtype=np.uint16)

    def step16(crc: np.ndarray, byte) -> np.ndarray:
        return (crc << 8) ^ t16[(crc >> 8) ^ byte]

    total = {}
    rng = random.Random(3)
    for command in READ_COMMANDS:
        for const in (0x00, 0x88):
            # word[s]: the CRC-16 after one more word of the constant, from every value s
            word = states
            for _ in range(4):
                word = step16(word, const)
            after = states  # after[s]: the same after the words so far
            hits = []
            for n in range(1, frame.MAX_WORDS + 1):
                after = word[after]
                count = n & 0xFF
                check = np.full(addrs.shape, 0xFF, dtype=np.uint16)
                crc = np.full(addrs.shape, 0xFFFF, dtype=np.uint16)
                for byte in (command, addrs >> 8, addrs & 0xFF, count):
                    check = t8[check ^ byte]
                    crc = step16(crc, byte)
                crc = after[step16(crc, check)]
                found = [(int(a), n) for a in addrs[crc == const * 0x0101]]
                assert len(found) == 2  # for every command and count, two addresses in 65,536
                hits += found
                if n <= 4 or n % 37 == 0 or n >= frame.MAX_WORDS - 1:
                    # the table code against the reference code, at an address that is no hit
                    addr = next(a for a in rng.sample(range(1 << 16), 3) if (a, n) not in found)
                    head = frame.header(command, addr, n)
                    assert int(crc[addr]) == frame.crc16(head + bytes([const]) * 4 * n)
                    assert int(crc[addr]) != const * 0x0101
            for addr, n in hits:
                head = frame.header(command, addr, n)
                data = bytes([const]) * (4 * n + 3)
                assert frame.crc16(head + data[:-3]) == const * 0x0101
                with pytest.raises(frame.FrameError, match="closing byte"):
                    frame.check_read(head, data)
            total[command, const] = len(hits)

    # a header that is no hit fails on its closing byte as well, before any CRC is compared
    with pytest.raises(frame.FrameError, match="closing byte"):
        frame.check_read(frame.header(R.CMD_READ, R.ID, 1), bytes(7))

    # of the 16,777,216 read headers of each command, those a CRC-16 without the closing byte
    # would have passed on lanes at rest
    assert set(total.values()) == {512} and len(total) == 8


def shows(command: int, signature: int, slips) -> bool:
    """Whether the five low bits of the byte a slave assembles show `signature` when `command`
    arrives with k stray clocks ahead of it or with its first k clocks lost, for a k in
    `slips` and for any value of the bits that then come from the next byte."""
    for k in slips:
        if (command >> k) & 0x1F == signature:
            return True
        if any(((command << k) | nxt) & 0x1F == signature for nxt in range(1 << k)):
            return True
    return False


def test_signature_rule():
    """The signature is the 5-bit value, other than the one it replaces, that none of its
    eight commands shows when slipped by one, two or three clocks, that none of the eight
    commands of the old signature shows as sent or slipped by one or two, and that differs
    from the old one in the most bits (the smaller value on a tie)."""
    def passes(s: int) -> bool:
        own = [flags << 5 | s for flags in range(8)]
        old = [flags << 5 | OLD_SIGNATURE for flags in range(8)]
        return (s != OLD_SIGNATURE
                and not any(shows(c, s, (1, 2, 3)) for c in own)
                and not any(shows(c, s, (1, 2)) for c in old))

    candidates = [s for s in range(32) if passes(s)]
    assert len(candidates) == 15
    best = min(candidates, key=lambda s: (-(s ^ OLD_SIGNATURE).bit_count(), s))
    assert best == R.CMD_SIGNATURE == 0b00001
    assert (best ^ OLD_SIGNATURE).bit_count() == 4


def test_chunks():
    assert frame.chunks(0x101, 600, False) == [(0x101, 256), (0x101, 256), (0x101, 88)]
    assert frame.chunks(0x101, 600, True) == [(0x101, 256), (0x201, 256), (0x301, 88)]
    assert frame.chunks(0x40, 256, True) == [(0x40, 256)]
    assert frame.chunks(0x40, 257, True) == [(0x40, 256), (0x140, 1)]
    assert frame.chunks(0x40, 1, False) == [(0x40, 1)]
    assert frame.chunks(0x40, 0, True) == []


def test_a_burst_past_the_last_address_is_refused_whole():
    """The slave's address wraps to 0 after 0xFFFF: a burst that would run on into the
    global registers is refused before its first frame, not at its second header."""
    assert frame.chunks(0xFF00, 256, True) == [(0xFF00, 256)]
    assert frame.chunks(0xFFFF, 1, True) == [(0xFFFF, 1)]
    assert frame.chunks(0xFFFF, 600, False)[-1] == (0xFFFF, 88)
    for addr, n, increment in ((0xFF00, 257, True), (0xFFFF, 2, True), (0x1_0000, 1, True),
                               (0x1_0000, 1, False), (-1, 1, False)):  # fmt: skip
        with pytest.raises(ValueError, match="16 bits"):
            frame.chunks(addr, n, increment)


def test_check_read_takes_only_a_read_header():
    """The header is the caller's own, the one it sent: a reply is never judged against a
    write header, a header with another check byte or a piece of one."""
    good = frame.header(R.CMD_READ | R.CMD_INCR | R.CMD_QUAD, R.ID, 1)
    reply = R.ID_VALUE.to_bytes(4, "big")
    reply += frame.read_tail(good, [R.ID_VALUE])
    assert frame.check_read(good, reply) == [R.ID_VALUE]
    write = frame.header(R.CMD_WRITE, R.ID, 1)
    wrong_check = good[:4] + bytes([good[4] ^ 1])
    no_signature = frame.header(0x00, R.ID, 1)
    for head in (write, wrong_check, no_signature, good[:4], good + b"\0", b""):
        data = reply[:4] + frame.read_tail(head, [R.ID_VALUE])  # the tail such a head gives
        with pytest.raises(ValueError, match="read header") as refused:
            frame.check_read(head, data)
        assert not isinstance(refused.value, frame.FrameError)  # nothing a repeat cures
