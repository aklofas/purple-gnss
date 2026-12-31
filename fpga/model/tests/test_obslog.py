"""The receiver's log: its frames, its records and a reader that goes around damage."""

import zlib
from dataclasses import replace

import numpy as np
import pytest
from pyrx.lnav import encode_subframe
from pyrx.synth import SF3

from fpgamodel import obslog
from fpgamodel.fix import FIX_GDOP, FIX_OK, Fix
from fpgamodel.nav import Block
from fpgamodel.obs import CAUSE_FADE, EVT_CLOCK_SET, EVT_TRACK_END, Cell, EpochRecord
from fpgamodel.obslog import (
    REC_BLOCK,
    REC_EPOCH,
    REC_EVENT,
    REC_FIX,
    REC_HEADER,
    LogHeader,
    frame,
    split,
)

HEADER = LogHeader(0x001F0500, 24_000_000, 1, 100, 19)
EPOCH = EpochRecord(
    2**32 + 7,
    2**48 + 123,
    604_799_900,
    2443,
    (
        Cell("G", 11, "L1CA", 20518074.25, -1234567.875, -1502.5, 45.25, 2, 0, False),
        Cell("G", 11, "L5", 20518080.5, None, -1122.25, 41.0, 1, CAUSE_FADE, True),
        Cell("E", 36, "E5A", 23999999.0, 0.0, 0.0, 38.5, 3, 0xFFFF, False),
    ),
)
NO_WEEK = EpochRecord(3, 4, 5, None, ())


def made_block(prn: int = 11, count: int = 7) -> Block:
    """A subframe 3 whose first word chains from the bits 1 and 0."""
    bits = encode_subframe(3, count, SF3, 1, 0)
    return Block(prn, 2**33 + 600, 3, count, 1, 0, np.asarray(bits, dtype=np.uint8))


FIXES = (
    Fix(30_289_000, 2190, FIX_OK, {"G": 0x4202_8008}, (-1.5e6, 2.5e6, 3.75e6), {"G": 4321.5},
        (0.25, -0.5, 0.125), 36.875),
    Fix(5, None, FIX_GDOP, {}, (0.0, 0.0, 0.0), {}, (0.0, 0.0, 0.0), 0.0),
    Fix(6, 2190, FIX_OK, {"G": 0b1111, "E": 1 << 30}, (1.0, 2.0, 3.0), {"G": 4.0, "E": 5.0},
        (6.0, 7.0, 8.0), 9.0),
)  # fmt: skip
RECORDS = [
    (REC_HEADER, HEADER),
    (REC_EVENT, (EVT_CLOCK_SET, -1)),
    (REC_EPOCH, NO_WEEK),
    (REC_FIX, FIXES[1]),
    (REC_BLOCK, (4, made_block())),
    (REC_EVENT, (EVT_TRACK_END, 18)),
    (REC_EPOCH, EPOCH),
    (REC_FIX, FIXES[0]),
    (REC_FIX, FIXES[2]),
]


def same_block(a: Block, b: Block) -> bool:
    return (a.prn, a.first_dump, a.sf_id, a.tow_count, a.d29, a.d30, a.bits.tolist()) == (
        b.prn, b.first_dump, b.sf_id, b.tow_count, b.d29, b.d30, b.bits.tolist(),
    )  # fmt: skip


def test_the_sizes_of_the_records():
    assert obslog.HEADER.itemsize == 17
    assert obslog.EPOCH.itemsize == 23
    assert obslog.OBSERVATION.itemsize == 38
    assert obslog.BLOCK.itemsize == 51
    assert obslog.FIX.itemsize == 87
    assert obslog.EVENT.itemsize == 2
    assert (REC_HEADER, REC_EPOCH, REC_BLOCK, REC_FIX, REC_EVENT) == (1, 2, 3, 4, 5)
    assert (obslog.SYNC, obslog.FORMAT, obslog.OVERHEAD) == (0xA5, 1, 8)
    assert obslog.SIGNAL_CODES == {"L1CA": 0, "L5": 1, "E5A": 2, "E1": 3}


def test_a_frame():
    payload = bytes(range(7))
    f = frame(4, payload)
    assert f[:4] == bytes([0xA5, 4, 7, 0]) and f[4:11] == payload and len(f) == 15
    assert int.from_bytes(f[11:], "little") == zlib.crc32(bytes([4, 7, 0]) + payload)
    # the CRC is zlib's: the check value of the standard on a frame's worth of bytes
    assert zlib.crc32(b"123456789") == 0xCBF43926
    assert split(frame(5, b"")) == ([(0, 5, b"")], b"", [])
    with pytest.raises(ValueError, match="payload"):
        frame(2, bytes(65536))
    with pytest.raises(ValueError, match="type"):
        frame(256, b"")
    with pytest.raises(ValueError, match="type"):
        frame(-1, b"")
    # every byte is a type, and the longest payload is the largest count of 16 bits
    assert frame(0, b"")[:4] == bytes([0xA5, 0, 0, 0]) and frame(255, b"")[1] == 255
    longest = bytes(65535)
    assert frame(3, longest)[2:4] == b"\xff\xff"
    assert split(frame(3, longest)) == ([(0, 3, longest)], b"", [])


def test_every_record_goes_through_unchanged(tmp_path):
    data = obslog.pack(RECORDS)
    frames, text, dropped = split(data)
    assert [kind for _, kind, _ in frames] == [kind for kind, _ in RECORDS]
    assert (text, dropped) == (b"", [])
    path = tmp_path / "made.log"
    obslog.write(path, RECORDS)
    assert path.read_bytes() == data
    records = obslog.read(path)
    assert [kind for kind, _ in records] == [kind for kind, _ in RECORDS]
    assert obslog.header(records) == HEADER
    assert obslog.epochs(records) == [NO_WEEK, EPOCH]
    assert obslog.fixes(records) == [FIXES[1], FIXES[0], FIXES[2]]
    assert obslog.events(records) == [(EVT_CLOCK_SET, -1), (EVT_TRACK_END, 18)]
    ((slot, block),) = obslog.blocks(records)
    assert slot == 4 and same_block(block, made_block())
    # the fields as a reader in another language sees them
    head = records[6][1]
    assert (int(head["seq"]), int(head["sample"]), int(head["week"])) == (
        2**32 + 7,
        2**48 + 123,
        2443,
    )
    assert head["obs"]["flags"].tolist() == [0b0110, 0b1001, 0b0111]
    assert head["obs"]["phase"].tolist() == [-1234567.875, 0.0, 0.0]
    assert head["obs"]["signal"].tolist() == [0, 1, 2]
    assert int(records[2][1]["week"]) == 0xFFFF and int(records[1][1]["slot"]) == 0xFF
    assert records[4][1]["before"] == 2 and records[4][1]["words"][0] >> 22 == 0x8B
    assert records[8][1]["used"].tolist() == [0b1111, 1 << 30]
    assert records[3][1]["clock"].tolist() == [0.0, 0.0]


def test_a_log_s_bytes_do_not_depend_on_when_it_is_written(tmp_path):
    a, b = tmp_path / "a.log", tmp_path / "b.log"
    obslog.write(a, RECORDS)
    obslog.write(b, list(RECORDS))
    assert a.read_bytes() == b.read_bytes() == obslog.pack(RECORDS)


def test_what_a_record_cannot_hold_is_refused():
    cell = EPOCH.cells[0]
    for bad in (
        EpochRecord(0, 0, 0, 0xFFFF, ()),
        EpochRecord(0, 0, 0, -1, ()),
        EpochRecord(0, 0, 2**32, 1, ()),
        EpochRecord(0, 0, -1, 1, ()),
        EpochRecord(0, 0, 0, 1, (cell,) * 256),
        EpochRecord(0, 0, 0, 1, (Cell("G", 1, "L2C", 1.0, None, 0.0, 0.0, 0, 0, False),)),
        EpochRecord(0, 0, 0, 1, (Cell("G", 1, "L1CA", float("nan"), None, 0.0, 0.0, 0, 0, False),)),
    ):
        with pytest.raises(ValueError):
            obslog.pack([(REC_EPOCH, bad)])
    for slot in (255, -2):
        with pytest.raises(ValueError):
            obslog.pack([(REC_EVENT, (1, slot))])
    for bad in (
        LogHeader(2**32, 1, 1, 100, 19),
        LogHeader(1, 1, 1, 2**16, 19),
        LogHeader(1, 1, 1, 100, 256),
        LogHeader(1, 1, 1, 100, -1),
    ):
        with pytest.raises(ValueError):
            obslog.pack([(REC_HEADER, bad)])
    with pytest.raises(ValueError):
        obslog.pack([(REC_BLOCK, (256, made_block()))])
    with pytest.raises(ValueError):
        obslog.pack([(9, None)])
    # every other field too, by one error and for numpy's integers as for Python's
    good = Cell("G", 1, "L1CA", 1.0, None, 0.0, 0.0, 0, 0, False)
    fix, block = FIXES[0], made_block()
    for kind, bad in (
        (REC_EPOCH, EpochRecord(2**64, 0, 0, 1, ())),
        (REC_EPOCH, EpochRecord(0, -1, 0, 1, ())),
        (REC_EPOCH, EpochRecord(0, 0, 0, 1, (replace(good, prn=300),))),
        (REC_EPOCH, EpochRecord(0, 0, 0, 1, (replace(good, prn=np.int64(300)),))),
        (REC_EPOCH, EpochRecord(0, 0, 0, 1, (replace(good, system="GE"),))),
        (REC_EPOCH, EpochRecord(0, 0, 0, 1, (replace(good, causes=2**16),))),
        (REC_EPOCH, EpochRecord(0, 0, 0, 1, (replace(good, lli=4),))),
        (REC_FIX, replace(fix, week=0xFFFF)),
        (REC_FIX, replace(fix, week=70_000)),
        (REC_FIX, replace(fix, week=np.int64(70_000))),
        (REC_FIX, replace(fix, status=256)),
        (REC_FIX, replace(fix, used={"G": 2**32})),
        (REC_FIX, replace(fix, position=(1.0, float("nan"), 0.0))),
        (REC_FIX, replace(fix, position=(1.0, None, 0.0))),
        (REC_FIX, replace(fix, velocity=(1.0, 0.0))),
        (REC_FIX, replace(fix, velocity=(1.0,))),
        (REC_FIX, replace(fix, position=(1.0,))),
        (REC_FIX, replace(fix, drift=float("inf"))),
        (REC_FIX, replace(fix, clock={"G": float("nan")})),
        (REC_BLOCK, (4, replace(block, prn=300))),
        (REC_BLOCK, (4, replace(block, first_dump=-1))),
        (REC_BLOCK, (4, replace(block, d29=2))),
        (REC_EVENT, (256, 0)),
        (REC_EVENT, (-1, 0)),
    ):
        with pytest.raises(ValueError):
            obslog.pack([(kind, bad)])


def test_a_record_holds_the_ends_of_its_fields_ranges():
    cell = EPOCH.cells[0]
    least = LogHeader(0, 0, 0, 0, 0)
    most = LogHeader(2**32 - 1, 2**32 - 1, 2**32 - 1, 2**16 - 1, 255)
    first = EpochRecord(0, 0, 0, 0, ())
    last = EpochRecord(2**64 - 1, 2**64 - 1, 2**32 - 1, 0xFFFE, (cell,) * 255)
    for head in (least, most):
        assert obslog.header(obslog.parse(obslog.pack([(REC_HEADER, head)]))[0]) == head
    made = [
        (REC_EPOCH, first),
        (REC_EPOCH, last),
        (REC_EVENT, (1, 0)),
        (REC_EVENT, (1, 254)),
        (REC_BLOCK, (0, made_block())),
    ]
    records, text, dropped = obslog.parse(obslog.pack(made))
    assert (len(records), text, dropped) == (len(made), b"", [])
    assert obslog.epochs(records) == [first, last]
    assert int(records[1][1]["count"]) == 255 and int(records[1][1]["week"]) == 0xFFFE
    assert obslog.events(records) == [(1, 0), (1, 254)]
    assert [slot for slot, _ in obslog.blocks(records)] == [0]


@pytest.mark.parametrize(("d29", "d30"), [(0, 0), (0, 1), (1, 0), (1, 1)])
def test_a_block_keeps_the_two_bits_before_it(d29, d30):
    bits = np.asarray(encode_subframe(3, 7, SF3, d29, d30), dtype=np.uint8)
    block = Block(11, 600, 3, 7, d29, d30, bits)
    records = obslog.parse(obslog.pack([(REC_BLOCK, (4, block))]))[0]
    assert int(records[0][1]["before"]) == 2 * d29 + d30
    ((slot, back),) = obslog.blocks(records)
    assert slot == 4 and same_block(back, block)


def test_text_lines_and_frames_come_apart():
    frames = [frame(kind, obslog.encode(kind, content)) for kind, content in RECORDS[:4]]
    lines = [b"PURPLE service 1\n", b"row \xa5 with the byte inside\n", b"\n", b"END 0\n"]
    data = lines[0] + frames[0] + frames[1] + lines[1] + lines[2] + frames[2] + lines[3] + frames[3]
    got, text, dropped = split(data)
    assert [(kind, payload) for _, kind, payload in got] == [
        (kind, obslog.encode(kind, content)) for kind, content in RECORDS[:4]
    ]
    assert [offset for offset, _, _ in got] == [data.index(f) for f in frames]
    assert text == b"".join(lines) and dropped == []
    # a line without its end before a frame: the frame is found all the same
    got, text, dropped = split(b"no end" + frames[0] + b"tail")
    assert len(got) == 1 and text == b"no endtail" and dropped == []


def test_a_damaged_log_is_read_around():
    frames = [frame(kind, obslog.encode(kind, content)) for kind, content in RECORDS]
    whole = b"".join(frames)
    starts = [sum(len(f) for f in frames[:k]) for k in range(len(frames))]
    kinds = [kind for kind, _ in RECORDS]

    def kept(data):
        got, text, dropped = split(data)
        for _, kind, payload in got:
            assert frame(kind, payload) in whole  # never a frame whose CRC fails
        return [kind for _, kind, _ in got], text, dropped

    # a frame cut at the end
    for cut in (1, 3, 5, len(frames[-1]) - 1):
        got, text, dropped = kept(whole[: starts[-1] + cut])
        assert got == kinds[:-1] and text == b"" and dropped == [(starts[-1], "cut short", cut)]
    # a byte flipped in a payload, in a length, in a type, in a CRC, in the first byte
    k = 6
    for at in (10, 2, 1, len(frames[k]) - 1):
        data = bytearray(whole)
        data[starts[k] + at] ^= 0x10
        got, text, dropped = kept(bytes(data))
        assert got == kinds[:k] + kinds[k + 1 :] and text == b""
        assert dropped == [(starts[k], "damaged", len(frames[k]))]
    data = bytearray(whole)
    data[starts[k]] ^= 0x10  # no longer a frame's first byte: its bytes are not frames
    got, text, dropped = kept(bytes(data))
    assert got == kinds[:k] + kinds[k + 1 :] and dropped == [] and len(text) == len(frames[k])
    # a length past the capture, in the last frame and in one before
    data = bytearray(whole)
    data[starts[-1] + 3] = 0x7F
    got, text, dropped = kept(bytes(data))
    assert got == kinds[:-1] and dropped == [(starts[-1], "cut short", len(frames[-1]))]
    data = bytearray(whole)
    data[starts[2] + 3] = 0x7F
    got, text, dropped = kept(bytes(data))
    assert got == kinds[:2] + kinds[3:] and dropped == [(starts[2], "damaged", len(frames[2]))]
    # an unknown type in a sound frame: dropped by name, the frames around it kept
    odd = frame(9, b"abc")
    got, text, dropped = kept(whole[: starts[3]] + odd + whole[starts[3] :])
    assert got == kinds and text == b"" and dropped == [(starts[3], "unknown type 9", len(odd))]
    # a record of the wrong size for its type
    short = frame(REC_FIX, b"abc")
    records, text, dropped = obslog.parse(whole[: starts[3]] + short + whole[starts[3] :])
    assert [kind for kind, _ in records] == kinds
    assert dropped == [(starts[3], "a record of type 4 with 3 bytes", len(short))]
    short = frame(REC_EPOCH, obslog.encode(REC_EPOCH, EPOCH)[:-1])
    records, text, dropped = obslog.parse(short + whole)
    assert [kind for kind, _ in records] == kinds and dropped[0][0] == 0
    # damage and text together
    data = b"BOOT\n" + whole[: starts[4] + 9] + b"\nlate line\n" + whole[starts[5] :]
    got, text, dropped = kept(data)
    assert got == kinds[:4] + kinds[5:]
    assert dropped == [(5 + starts[4], "damaged", 9 + len(b"\nlate line\n"))]
    assert text == b"BOOT\n"
    # a damaged frame with no whole one behind it is dropped to the end its length names:
    # the lines after it are kept, however many, and it is not called cut short
    closing = b"S 1 2 3\r\nEND 5\r\n" * 400
    for at in (10, 1, len(frames[-1]) - 1):
        data = bytearray(whole + closing)
        data[starts[-1] + at] ^= 0x10
        got, text, dropped = kept(bytes(data))
        assert got == kinds[:-1] and text == closing
        assert dropped == [(starts[-1], "damaged", len(frames[-1]))]
    # the capture's last frame damaged, its end the capture's: not cut short
    data = bytearray(whole)
    data[starts[-1] + 10] ^= 0x10
    got, text, dropped = kept(bytes(data))
    assert got == kinds[:-1] and text == b""
    assert dropped == [(starts[-1], "damaged", len(frames[-1]))]
    # one byte more than its length says is missing: cut short
    got, text, dropped = kept(bytes(data[:-1]))
    assert dropped == [(starts[-1], "cut short", len(frames[-1]) - 1)]
    # two such frames, each to its own end
    twice = bytearray(whole + b"line\n" + frames[1] + closing)
    twice[starts[-1] + 5] ^= 1
    twice[len(whole) + 5 + 6] ^= 1
    got, text, dropped = kept(bytes(twice))
    assert got == kinds[:-1] and text == b"line\n" + closing
    assert dropped == [
        (starts[-1], "damaged", len(frames[-1])),
        (len(whole) + 5, "damaged", len(frames[1])),
    ]
    # a length that ends past the capture with text behind it: cut short, to the end
    data = bytearray(whole + b"boot\n")
    data[starts[-1] + 3] = 0x7F
    got, text, dropped = kept(bytes(data))
    assert got == kinds[:-1] and text == b""
    assert dropped == [(starts[-1], "cut short", len(frames[-1]) + 5)]
    # nothing at all, and text alone
    assert split(b"") == ([], b"", [])
    assert split(b"only text\n") == ([], b"only text\n", [])


def test_a_byte_of_a_frame_begins_no_other_frame():
    # a frame whose last byte is a frame's first byte, and after it the rest of a sound
    # frame that would begin on that byte: the byte is the first frame's alone, so what
    # follows is a damaged frame up to the next whole one
    payloads = (n.to_bytes(2, "little") for n in range(1 << 16))
    first = next(f for f in (frame(REC_EVENT, p) for p in payloads) if f[-1] == obslog.SYNC)
    over = frame(obslog.SYNC, b"xyz")
    last = frame(REC_EVENT, b"\x01\x02")
    assert obslog.SYNC not in over[2:]
    data = first + over[1:] + last
    assert split(data[len(first) - 1 :])[2] == [(0, "unknown type 165", len(over))]  # sound there
    frames, text, dropped = split(data)
    assert frames == [(0, REC_EVENT, first[4:6]), (len(data) - len(last), REC_EVENT, b"\x01\x02")]
    assert text == b"" and dropped == [(len(first), "damaged", len(over) - 1)]


def changed(index: int, edit) -> list:
    """The records of RECORDS read back, the payload of the one at `index` edited: every
    frame whole and its CRC right."""
    payloads = [bytearray(payload) for _, _, payload in split(obslog.pack(RECORDS))[0]]
    edit(payloads[index])
    kinds = [kind for kind, _ in RECORDS]
    records, _, dropped = obslog.parse(b"".join(map(frame, kinds, map(bytes, payloads))))
    assert dropped == [] and len(records) == len(RECORDS)
    return records


def test_content_that_is_none_the_format_writes_is_refused():
    at = RECORDS.index((REC_EPOCH, EPOCH))

    def cell(field, value):
        def edit(payload):
            np.frombuffer(payload, obslog.epoch_dtype(len(EPOCH.cells)))["obs"][0][0][field] = value

        return edit

    assert obslog.epochs(changed(at, lambda _: None)) == [NO_WEEK, EPOCH]
    system = EPOCH.cells[0].system
    for field, value, said in (
        ("signal", len(obslog.SIGNAL_CODES), f"system b'{system}' and signal code 4"),
        ("signal", 255, f"system b'{system}' and signal code 255"),
        ("system", b"Q", "system b'Q' and signal code"),
        ("system", b"g", "system b'g' and signal code"),
        ("system", b"\x00", "system b'' and signal code"),
        ("system", b"\xff", r"system b'\\xff' and signal code"),
    ):
        with pytest.raises(ValueError, match=f"epoch {EPOCH.seq}: a cell of {said}.* is none this format has"):
            obslog.epochs(changed(at, cell(field, value)))

    # a block with a bit of its first word turned: the word fails its parity
    def block(payload):
        np.frombuffer(payload, obslog.BLOCK)["words"][0][0] ^= 0x0001_0000

    at = [kind for kind, _ in RECORDS].index(REC_BLOCK)
    with pytest.raises(ValueError, match="block 0, of slot 4 and PRN 11: its words do not decode"):
        obslog.blocks(changed(at, block))
    assert len(obslog.blocks(changed(at, lambda _: None))) == 1


def test_another_format_version_is_refused(tmp_path):
    other = LogHeader(HEADER.identity, HEADER.fs_num, HEADER.fs_den, 100, 19)
    payload = bytearray(obslog.encode(REC_HEADER, other))
    payload[0] = 2
    data = frame(REC_HEADER, bytes(payload)) + obslog.pack(RECORDS[1:])
    with pytest.raises(ValueError, match="format 2, this reader takes 1"):
        obslog.parse(data)
    path = tmp_path / "other.log"
    path.write_bytes(data)
    with pytest.raises(ValueError, match="format 2"):
        obslog.read(path)
    # a log without a header has no header, and says so when asked
    assert obslog.header(obslog.parse(obslog.pack(RECORDS[1:]))[0]) is None
