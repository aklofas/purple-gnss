"""The receiver's log: framed binary records that share a console with text lines.

A frame is the byte 0xA5, a type byte, the payload's length in 16 bits, the payload and a
CRC-32 (zlib's) over type, length and payload; everything little-endian, nothing padded.
No text line begins with 0xA5, and a record or a line is sent whole while the program runs
(a restart can cut either), so a reader takes a capture apart by first bytes and CRCs
(`split`): a whole frame anywhere is a frame; at the start of a line a 0xA5 that begins no
whole frame is a damaged one, dropped with what follows it up to the next whole frame,
and where none follows, up to the end its length names (the text behind it is kept) or,
when that lies past the capture, to the capture's end; every other byte is text.

The records (`pack` and `encode` make them from the model's values, `parse` and `read`
give them back as numpy records, `epochs`, `blocks`, `fixes` and `events` as the model's
values again; `epochs` and `blocks` raise ValueError for a record whose content is none
this format writes: a cell of no system or signal of the format, a block whose words do
not decode):

- `HEADER`, the first of a log: the format's version, the identity word of the image, the
  sample rate as a fraction, the interval of the epochs in ms, the count of slots.
- `EPOCH` and after it one `OBSERVATION` a cell: the latch set's sequence and sample
  count, receiver time in ms of the week, the week (0xFFFF while unknown); a cell's system
  letter, PRN, signal (`SIGNAL_CODES`), flags (bits 0 and 1 the lost-lock and half-cycle
  bits, bit 2 a phase is given, bit 3 the dump under way was lost), causes, and
  pseudorange, phase (0 when none is given), Doppler and C/N0 as binary64.
- `BLOCK`: the slot, the PRN, the block's first dump, the two bits before it (bit 1 the
  earlier) and its ten words of 30 bits, first bit highest, with the data polarity applied.
- `FIX`: receiver time, week, status, the satellites used as a mask for each system of
  `fix.FIX_SIGNAL` in its order, position, a clock for each of those systems, velocity
  and drift as binary64 (zeros where the fix has none).
- `EVENT`: the code and the slot (0xFF when it is no slot's).
"""

import zlib
from dataclasses import dataclass
from math import isfinite

import numpy as np
from pyrx.gpstime import WEEK_S
from pyrx.lnav import SUBFRAME_BITS, WORD_BITS, decode_subframe

from fpgamodel.fix import FIX_SIGNAL, Fix
from fpgamodel.nav import Block
from fpgamodel.obs import Cell, EpochRecord

SYNC = 0xA5
FORMAT = 1
OVERHEAD = 8  # the bytes of a frame around its payload
REC_HEADER, REC_EPOCH, REC_BLOCK, REC_FIX, REC_EVENT = 1, 2, 3, 4, 5
SIGNAL_CODES = {"L1CA": 0, "L5": 1, "E5A": 2, "E1": 3}
NO_WEEK = 0xFFFF
NO_SLOT = 0xFF
FLAG_PHASE = 1 << 2
FLAG_LOST = 1 << 3
SUBFRAME_S = 6
_SYSTEMS = tuple(FIX_SIGNAL)
_SYSTEM_BYTES = tuple(s.encode() for s in _SYSTEMS)
_SIGNALS = {code: name for name, code in SIGNAL_CODES.items()}

HEADER = np.dtype(
    [
        ("format", "<u2"),
        ("identity", "<u4"),
        ("fs_num", "<u4"),
        ("fs_den", "<u4"),
        ("interval_ms", "<u2"),
        ("slots", "u1"),
    ]
)
EPOCH = np.dtype(
    [("seq", "<u8"), ("sample", "<u8"), ("ms", "<u4"), ("week", "<u2"), ("count", "u1")]
)
OBSERVATION = np.dtype(
    [
        ("system", "S1"),
        ("prn", "u1"),
        ("signal", "u1"),
        ("flags", "u1"),
        ("causes", "<u2"),
        ("pseudorange", "<f8"),
        ("phase", "<f8"),
        ("doppler", "<f8"),
        ("cn0", "<f8"),
    ]
)
BLOCK = np.dtype(
    [
        ("slot", "u1"),
        ("prn", "u1"),
        ("first_dump", "<u8"),
        ("before", "u1"),
        ("words", "<u4", (SUBFRAME_BITS // WORD_BITS,)),
    ]
)
FIX = np.dtype(
    [
        ("ms", "<u4"),
        ("week", "<u2"),
        ("status", "u1"),
        ("used", "<u4", (len(_SYSTEMS),)),
        ("position", "<f8", (3,)),
        ("clock", "<f8", (len(_SYSTEMS),)),
        ("velocity", "<f8", (3,)),
        ("drift", "<f8"),
    ]
)
EVENT = np.dtype([("code", "u1"), ("slot", "u1")])


@dataclass(frozen=True)
class LogHeader:
    identity: int
    fs_num: int
    fs_den: int
    interval_ms: int
    slots: int


def epoch_dtype(count: int) -> np.dtype:
    """An epoch's record with `count` observations."""
    return np.dtype([*EPOCH.descr, ("obs", OBSERVATION, (count,))])


def frame(kind: int, payload: bytes) -> bytes:
    """A frame of type `kind` around `payload`."""
    if not 0 <= kind <= 0xFF:
        raise ValueError(f"a frame's type is a byte, not {kind}")
    if len(payload) > 0xFFFF:
        raise ValueError(f"a payload of {len(payload)} bytes does not fit a frame")
    body = bytes([kind]) + len(payload).to_bytes(2, "little") + payload
    return bytes([SYNC]) + body + zlib.crc32(body).to_bytes(4, "little")


def _whole(data: bytes, at: int) -> int:
    """The end of the whole frame that begins at `at`, 0 when none does."""
    if at + OVERHEAD > len(data) or data[at] != SYNC:
        return 0
    end = at + OVERHEAD + int.from_bytes(data[at + 2 : at + 4], "little")
    if end > len(data):
        return 0
    crc = int.from_bytes(data[end - 4 : end], "little")
    return end if zlib.crc32(data[at + 1 : end - 4]) == crc else 0


def split(
    data: bytes,
) -> tuple[list[tuple[int, int, bytes]], bytes, list[tuple[int, str, int]]]:
    """Take a capture apart: its frames as (offset, type, payload), the bytes that belong
    to no frame in order, and the frames dropped as (offset, reason, the bytes dropped).
    A damaged frame is "cut short" when the capture ends before the end its length names
    and no whole frame follows it, else "damaged"."""
    frames, text, dropped = [], bytearray(), []
    i, line_start = 0, True
    last = None  # from here on no whole frame begins
    while i < len(data):
        if data[i] != SYNC:
            text.append(data[i])
            line_start = data[i] == 0x0A
            i += 1
            continue
        end = _whole(data, i)
        if end:
            if REC_HEADER <= data[i + 1] <= REC_EVENT:
                frames.append((i, data[i + 1], data[i + 4 : end - 4]))
            else:
                dropped.append((i, f"unknown type {data[i + 1]}", end - i))
            i, line_start = end, True
            continue
        if not line_start:
            text.append(data[i])
            i += 1
            continue
        # a damaged frame: on to the next whole one
        j = len(data) if last is not None else i + 1
        while j < len(data) and not _whole(data, j):
            j += 1
        reason = "damaged"
        if j == len(data):
            last = i
            named = len(data) + 1  # the end the frame's length names
            if i + 4 <= len(data):
                named = i + OVERHEAD + int.from_bytes(data[i + 2 : i + 4], "little")
            if named <= len(data):
                j = named
            else:
                reason = "cut short"
        dropped.append((i, reason, j - i))
        i, line_start = j, True
    return frames, bytes(text), dropped


def _words(bits) -> list[int]:
    return [
        int("".join(str(int(b)) for b in bits[k : k + WORD_BITS]), 2)
        for k in range(0, SUBFRAME_BITS, WORD_BITS)
    ]


def encode(kind: int, content) -> bytes:
    """A record's payload from the model's value: a `LogHeader`, an `EpochRecord`, (slot,
    `Block`), a `Fix` or (event code, slot or -1)."""
    if kind == REC_HEADER:
        r = np.zeros((), HEADER)
        r["format"] = FORMAT
        for name in ("identity", "fs_num", "fs_den", "interval_ms", "slots"):
            r[name] = _fits(getattr(content, name), HEADER[name], name)
        return r.tobytes()
    if kind == REC_EPOCH:
        if len(content.cells) > 0xFF:
            raise ValueError(f"{len(content.cells)} cells do not fit an epoch's record")
        r = np.zeros((), epoch_dtype(len(content.cells)))
        r["seq"] = _fits(content.seq, EPOCH["seq"], "seq")
        r["sample"] = _fits(content.sample, EPOCH["sample"], "sample")
        r["ms"] = _fits(content.ms, EPOCH["ms"], "ms")
        r["week"] = _week(content.week)
        r["count"] = len(content.cells)
        for o, c in zip(r["obs"], content.cells, strict=True):
            _cell(o, c)
        return r.tobytes()
    if kind == REC_BLOCK:
        slot, b = content
        r = np.zeros((), BLOCK)
        r["slot"], r["prn"] = _fits(slot, BLOCK["slot"], "slot"), _fits(b.prn, BLOCK["prn"], "prn")
        r["first_dump"] = _fits(b.first_dump, BLOCK["first_dump"], "first_dump")
        if b.d29 not in (0, 1) or b.d30 not in (0, 1):
            raise ValueError(f"the bits {b.d29} and {b.d30} before a block are no bits")
        r["before"], r["words"] = b.d29 << 1 | b.d30, _words(b.bits)
        return r.tobytes()
    if kind == REC_FIX:
        r = np.zeros((), FIX)
        r["ms"] = _fits(content.ms, FIX["ms"], "ms")
        r["week"] = _week(content.week)
        r["status"] = _fits(content.status, FIX["status"], "status")
        r["used"] = [_fits(content.used.get(s, 0), FIX["used"].base, "used") for s in _SYSTEMS]
        clock = [content.clock.get(s, 0.0) for s in _SYSTEMS]
        values = (*content.position, *clock, *content.velocity, content.drift)
        if len(content.position) != 3 or len(content.velocity) != 3:
            raise ValueError("a fix's position and velocity are three values each")
        if not all(isinstance(v, (int, float)) and isfinite(v) for v in values):
            raise ValueError("a fix with a value that is not a number")
        r["clock"] = clock
        r["position"], r["velocity"], r["drift"] = content.position, content.velocity, content.drift
        return r.tobytes()
    if kind == REC_EVENT:
        code, slot = content
        if not -1 <= slot < NO_SLOT:
            raise ValueError(f"the slot {slot} does not fit an event's record")
        return np.array((_fits(code, EVENT["code"], "code"), NO_SLOT if slot < 0 else slot), EVENT).tobytes()  # fmt: skip
    raise ValueError(f"no record of type {kind}")


def _week(week: int | None) -> int:
    if week is None:
        return NO_WEEK
    if not 0 <= week < NO_WEEK:
        raise ValueError(f"the week {week} does not fit a record")
    return week


def _fits(value: int, kind: np.dtype, name: str) -> int:
    if not 0 <= value <= np.iinfo(kind).max:
        raise ValueError(f"{name} = {value} does not fit its field")
    return value


def _cell(o, c: Cell) -> None:
    if c.signal not in SIGNAL_CODES:
        raise ValueError(f"no code for the signal {c.signal}")
    values = (c.pseudorange, 0.0 if c.phase is None else c.phase, c.doppler, c.cn0)
    if not all(isfinite(v) for v in values):
        raise ValueError(f"{c.system}{c.prn:02d} {c.signal}: a value that is not a number")
    if len(c.system.encode()) != 1:
        raise ValueError(f"a system is one letter, not {c.system!r}")
    o["system"], o["signal"] = c.system.encode(), SIGNAL_CODES[c.signal]
    o["prn"] = _fits(c.prn, OBSERVATION["prn"], "prn")
    if not 0 <= c.lli < FLAG_PHASE:
        raise ValueError(f"the indicator {c.lli} is more than its two bits")
    o["flags"] = c.lli | (c.phase is not None) * FLAG_PHASE | bool(c.lost) * FLAG_LOST
    o["causes"] = _fits(c.causes, OBSERVATION["causes"], "causes")
    o["pseudorange"], o["phase"], o["doppler"], o["cn0"] = values


def pack(records) -> bytes:
    """The frames of the records (type, the model's value), in order."""
    return b"".join(frame(kind, encode(kind, content)) for kind, content in records)


def write(path, records) -> None:
    with open(path, "wb") as f:
        f.write(pack(records))


def _record(kind: int, payload: bytes):
    """A payload as a numpy record, None when it is not of its type's size."""
    if kind == REC_EPOCH:
        if len(payload) < EPOCH.itemsize:
            return None
        count = np.frombuffer(payload, EPOCH, 1)[0]["count"]
        kind_dtype = epoch_dtype(int(count))
    else:
        kind_dtype = {REC_HEADER: HEADER, REC_BLOCK: BLOCK, REC_FIX: FIX, REC_EVENT: EVENT}[kind]
    if len(payload) != kind_dtype.itemsize:
        return None
    return np.frombuffer(payload, kind_dtype, 1)[0]


def parse(data: bytes):
    """A capture's records as (type, numpy record) in order, its text, and what was
    dropped as (offset, reason, the bytes dropped). A header of another format than this
    reader's is refused."""
    frames, text, dropped = split(data)
    records = []
    for offset, kind, payload in frames:
        r = _record(kind, payload)
        if r is None:
            reason = f"a record of type {kind} with {len(payload)} bytes"
            dropped.append((offset, reason, OVERHEAD + len(payload)))
            continue
        if kind == REC_HEADER and int(r["format"]) != FORMAT:
            raise ValueError(f"a log of format {int(r['format'])}, this reader takes {FORMAT}")
        records.append((kind, r))
    return records, text, sorted(dropped)


def read(path) -> list:
    """The records of a log file as (type, numpy record)."""
    with open(path, "rb") as f:
        return parse(f.read())[0]


def header(records) -> LogHeader | None:
    """The log's header, None when it has none."""
    for kind, r in records:
        if kind == REC_HEADER:
            return LogHeader(*(int(r[n]) for n in HEADER.names[1:]))
    return None


def epochs(records) -> list[EpochRecord]:
    out = []
    for kind, r in records:
        if kind != REC_EPOCH:
            continue
        for o in r["obs"]:
            if o["system"] not in _SYSTEM_BYTES or int(o["signal"]) not in _SIGNALS:
                raise ValueError(
                    f"epoch {int(r['seq'])}: a cell of system {bytes(o['system'])!r} and "
                    f"signal code {int(o['signal'])} is none this format has"
                )
        cells = tuple(
            Cell(
                o["system"].decode(),
                int(o["prn"]),
                _SIGNALS[int(o["signal"])],
                float(o["pseudorange"]),
                float(o["phase"]) if o["flags"] & FLAG_PHASE else None,
                float(o["doppler"]),
                float(o["cn0"]),
                int(o["flags"]) & 3,
                int(o["causes"]),
                bool(o["flags"] & FLAG_LOST),
            )
            for o in r["obs"]
        )
        week = None if r["week"] == NO_WEEK else int(r["week"])
        out.append(EpochRecord(int(r["seq"]), int(r["sample"]), int(r["ms"]), week, cells))
    return out


def blocks(records) -> list[tuple[int, Block]]:
    """The decoded blocks as (slot, block)."""
    out = []
    for kind, r in records:
        if kind != REC_BLOCK:
            continue
        bits = np.array(
            [w >> (WORD_BITS - 1 - i) & 1 for w in r["words"].tolist() for i in range(WORD_BITS)],
            dtype=np.uint8,
        )
        d29, d30, prn = int(r["before"]) >> 1, int(r["before"]) & 1, int(r["prn"])
        sf = decode_subframe(bits, d29, d30, prn)
        if sf is None:  # the receiver logs a block that passed its checks
            raise ValueError(
                f"block {len(out)}, of slot {int(r['slot'])} and PRN {prn}: its words do not decode"
            )
        count = (sf.tow_s // SUBFRAME_S + 1) % (WEEK_S // SUBFRAME_S)
        out.append(
            (int(r["slot"]), Block(prn, int(r["first_dump"]), sf.sf_id, count, d29, d30, bits))
        )
    return out


def fixes(records) -> list[Fix]:
    out = []
    for kind, r in records:
        if kind != REC_FIX:
            continue
        used = {s: int(m) for s, m in zip(_SYSTEMS, r["used"], strict=True) if m}
        clock = {s: float(c) for s, c in zip(_SYSTEMS, r["clock"], strict=True) if s in used}
        out.append(
            Fix(
                int(r["ms"]),
                None if r["week"] == NO_WEEK else int(r["week"]),
                int(r["status"]),
                used,
                tuple(r["position"].tolist()),
                clock,
                tuple(r["velocity"].tolist()),
                float(r["drift"]),
            )
        )
    return out


def events(records) -> list[tuple[int, int]]:
    """The events as (code, slot or -1)."""
    return [
        (int(r["code"]), -1 if r["slot"] == NO_SLOT else int(r["slot"]))
        for kind, r in records
        if kind == REC_EVENT
    ]
