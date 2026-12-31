"""A loop's dump stream as a file: what the channel gave at every dump and what the loop made
of it, little-endian throughout.

    header   magic "PGLS", version u32, signal 8 bytes, prn u32, fs f64, f_if f64,
             doppler0 f64, cn0_0 f64, skip_first u8, 7 pad, sources 2 x 32 bytes,
             tools 64 bytes, records u64
    records  fixed width, `RECORD_V1` for version 1, `RECORD_V2` for version 2
    trailer  CRC-32 (zlib) of everything before it, u32

`doppler0` and `cn0_0` are the values the loop started from and `skip_first` whether it was
told to drop a partial first dump (the stream then holds that dump as its first record).
`sources` are the digests of the two source trees the stream was made by, `tools` the versions
of the interpreter, numpy and the C library.

A version 1 record is one dump: from the channel its dump count, the count of samples of the
recording up to and including the dump's last one, the code phase right after the dump's wrap
(quarter-chip index and 32-bit fraction) and the eight sums (ie qe ip qp il ql ipd qpd); from
the loop, after its update on that dump, the carrier step word, the 34-bit code step word as
its low 32 bits and its high part, three flags and four doubles. `phase_lock` is nan until a
window has closed; a file is compared as bytes.

A version 2 record holds the same from the channel, then what the loop was told with the
dump (`lost`, the dumps lost before it, and `late`, that the words of the dump before reached
the channel late), then the loop's `StepResult`, field for field, the code word again as its
two parts. No double of a result is ever nan, so two files of results are compared as bytes
too.
"""

import zlib
from dataclasses import dataclass
from operator import attrgetter
from pathlib import Path

import numpy as np

from fpgamodel.channel import Dump
from fpgamodel.loop import StepResult

MAGIC = b"PGLS"

HEADER = np.dtype(
    [
        ("magic", "S4"),
        ("version", "<u4"),
        ("signal", "S8"),
        ("prn", "<u4"),
        ("fs", "<f8"),
        ("f_if", "<f8"),
        ("doppler0", "<f8"),
        ("cn0_0", "<f8"),
        ("skip_first", "u1"),
        ("pad", "V7"),
        ("sources", "V32", (2,)),
        ("tools", "S64"),
        ("records", "<u8"),
    ]
)

RECORD_V1 = np.dtype(
    [
        ("count", "<u8"),
        ("sample", "<u8"),
        ("chip_q", "<u4"),
        ("code_frac", "<u4"),
        ("sums", "<i4", (8,)),
        ("carr_step", "<u4"),
        ("code_lo", "<u4"),
        ("code_hi", "u1"),
        ("locked", "u1"),
        ("fading", "u1"),
        ("coasting", "u1"),
        ("doppler", "<f8"),
        ("cn0", "<f8"),
        ("rate_offset", "<f8"),
        ("phase_lock", "<f8"),
    ]
)

RECORD_V2 = np.dtype(
    [
        ("count", "<u8"),
        ("sample", "<u8"),
        ("chip_q", "<u4"),
        ("code_frac", "<u4"),
        ("sums", "<i4", (8,)),
        ("lost", "<u4"),
        ("late", "u1"),
        ("epoch", "<u4"),
        ("carr_step", "<u4"),
        ("code_lo", "<u4"),
        ("code_hi", "u1"),
        ("ended", "u1"),
        ("events", "<u2"),
        ("sync_origin", "<i4"),
        ("sync_polarity", "i1"),
        ("phase_valid", "u1"),
        ("fading", "u1"),
        ("coasting", "u1"),
        ("lock_valid", "u1"),
        ("pad", "V3"),
        ("gap", "<u4"),
        ("no_power", "<u4"),
        ("doppler", "<f8"),
        ("rate_offset", "<f8"),
        ("phase_error", "<f8"),
        ("cn0", "<f8"),
        ("phase_lock", "<f8"),
        ("symbol", "<f8"),
    ]
)

RECORDS = {1: RECORD_V1, 2: RECORD_V2}
# a result's fields that a version 2 record holds under their own names
_PLAIN = (
    "epoch", "carr_step", "ended", "events", "sync_origin", "sync_polarity", "phase_valid",
    "fading", "coasting", "lock_valid", "gap", "no_power", "doppler", "rate_offset",
    "phase_error", "cn0", "phase_lock", "symbol",
)  # fmt: skip
_FLAGS = ("phase_valid", "fading", "coasting", "lock_valid")
_REALS = ("doppler", "rate_offset", "phase_error", "cn0", "phase_lock", "symbol")
_TOLD = ("count", "sample", "chip_q", "code_frac", "sums", "lost", "late", "pad")
# the fields of a version 2 record that are the loop's, in the record's order
_LOOP = tuple(name for name in RECORD_V2.names if name not in _TOLD)


@dataclass(frozen=True)
class Header:
    version: int
    signal: str
    prn: int
    fs: float
    f_if: float
    doppler0: float
    cn0_0: float
    skip_first: bool
    sources: tuple[str, str]  # SHA-256 digests in hexadecimal
    tools: str


def crc(data: bytes) -> bytes:
    """The four bytes that close a file whose content before them is `data`."""
    return zlib.crc32(data).to_bytes(4, "little")


def split_code(word):
    """A 34-bit code step word as (low 32 bits, high part)."""
    if np.any(np.asarray(word) >> 34):
        raise ValueError(f"code step {word} does not fit 34 bits")
    return word & 0xFFFFFFFF, word >> 32


def join_code(lo, hi):
    """The code step word of a record's two fields; arrays give an array of uint64."""
    if isinstance(lo, np.ndarray):
        return lo.astype(np.uint64) | (hi.astype(np.uint64) << np.uint64(32))
    return int(lo) | (int(hi) << 32)


def result_record(result: StepResult) -> np.void:
    """A version 2 record with the loop's fields of `result`; the channel's fields and what
    the loop was told are zero, for the caller to fill."""
    record = np.zeros((), dtype=RECORD_V2)
    for name in _PLAIN:
        record[name] = getattr(result, name)
    record["code_lo"], record["code_hi"] = split_code(result.code_step)
    return record[()]


def result_of(record) -> StepResult:
    """The step result a version 2 record holds."""
    fields = {name: int(record[name]) for name in _PLAIN}
    fields.update({name: bool(record[name]) for name in _FLAGS})
    fields.update({name: float(record[name]) for name in _REALS})
    return StepResult(code_step=join_code(record["code_lo"], record["code_hi"]), **fields)


def replay(tracker, records: np.ndarray) -> np.ndarray:
    """Feed a loop the sums of a version 2 stream's records, telling it of the dumps lost
    before each and of the late commits as the records do: the records with the loop's
    fields from each update's result."""
    if records.dtype != RECORD_V2:
        raise ValueError("only version 2 records hold what a loop was told and gave")
    got = records.copy()
    fields = attrgetter(*_PLAIN, "code_step")
    rows = []
    told = zip(*(records[name].tolist() for name in ("count", "sample", "sums", "lost", "late")))
    for count, sample, sums, lost, late in told:
        if late:
            tracker.late_commit()
        ie, qe, ip, qp, il, ql, ipd, qpd = sums
        rows.append(fields(tracker.update(Dump(count, ie, qe, ip, qp, il, ql, sample, ipd, qpd), lost)))
    if rows:
        *plain, code = zip(*rows)
        for name, column in zip(_PLAIN, plain):
            got[name] = column
        got["code_lo"], got["code_hi"] = split_code(np.array(code, dtype=np.uint64))
    return got


def first_difference(got: np.ndarray, want: np.ndarray) -> tuple[int, str] | None:
    """(The index of the first record of `got` that differs from `want`'s in a field of the
    loop's, that field's name: the first in the record's order); None when none differs.
    Every field is compared as bits, a double too: no result holds a nan, and a zero of
    the other sign is another value."""
    if len(got) != len(want):
        raise ValueError(f"{len(got)} records against {len(want)}: as many are compared")
    first = None
    for name in _LOOP:
        a, b = np.ascontiguousarray(got[name]), np.ascontiguousarray(want[name])
        unsigned = f"<u{a.dtype.itemsize}"
        differs = np.flatnonzero(a.view(unsigned) != b.view(unsigned))
        if len(differs) and (first is None or differs[0] < first[0]):
            first = (int(differs[0]), name)
    return first


def write(path, header: Header, records: np.ndarray) -> None:
    """Write `records` (an array of the header's version's record type) to `path`."""
    if header.version not in RECORDS:
        raise ValueError(f"no stream of version {header.version}")
    if records.dtype != RECORDS[header.version]:
        raise ValueError(f"the records are not those of version {header.version}")
    if records.ndim != 1:
        raise ValueError(
            f"the records are a list, one after the other, not an array of shape {records.shape}"
        )
    signal, tools = header.signal.encode(), header.tools.encode()
    # a field is padded with zero bytes: text that ends in one would read back shorter
    if not 0 < len(signal) <= 8 or len(tools) > 64 or signal.endswith(b"\0") or tools.endswith(b"\0"):
        raise ValueError("the signal's name or the tools' text does not fit the header")
    sources = [bytes.fromhex(s) for s in header.sources]
    if len(sources) != 2 or any(len(s) != 32 for s in sources):
        raise ValueError("the header takes two SHA-256 digests")
    h = np.zeros((), dtype=HEADER)
    h["magic"], h["version"], h["signal"], h["prn"] = MAGIC, header.version, signal, header.prn
    h["fs"], h["f_if"] = header.fs, header.f_if
    h["doppler0"], h["cn0_0"] = header.doppler0, header.cn0_0
    h["skip_first"], h["tools"], h["records"] = header.skip_first, tools, len(records)
    h["sources"] = np.array(sources, dtype="V32")
    data = h.tobytes() + np.ascontiguousarray(records).tobytes()
    Path(path).write_bytes(data + crc(data))


def read(path) -> tuple[Header, np.ndarray]:
    """The header and the records of the stream at `path`; ValueError, with the file's name
    and the reason, for a file that is not a whole stream of a version this reader takes."""
    data = Path(path).read_bytes()
    if data[:4] != MAGIC:
        raise ValueError(f"{path}: not a stream file")
    if len(data) < HEADER.itemsize + 4:
        raise ValueError(f"{path}: length {len(data)} bytes, shorter than a header: cut short")
    h = np.frombuffer(data, dtype=HEADER, count=1)[0]
    version = int(h["version"])
    if version not in RECORDS:
        raise ValueError(f"{path}: version {version}, this reader takes {sorted(RECORDS)}")
    dtype = RECORDS[version]
    whole = HEADER.itemsize + int(h["records"]) * dtype.itemsize + 4
    if len(data) != whole:
        raise ValueError(
            f"{path}: length {len(data)} bytes where the header's {int(h['records'])} records "
            f"make {whole}: cut short or not whole"
        )
    if crc(data[:-4]) != data[-4:]:
        raise ValueError(f"{path}: the CRC does not fit the content: damaged")
    text = {}
    for field, what in (("signal", "signal's name"), ("tools", "tools' text")):
        try:
            text[field] = h[field].decode()
        except UnicodeDecodeError as e:
            raise ValueError(f"{path}: the {what} is not UTF-8") from e
    header = Header(
        version=version,
        signal=text["signal"],
        prn=int(h["prn"]),
        fs=float(h["fs"]),
        f_if=float(h["f_if"]),
        doppler0=float(h["doppler0"]),
        cn0_0=float(h["cn0_0"]),
        skip_first=bool(h["skip_first"]),
        sources=tuple(bytes(s).hex() for s in h["sources"]),
        tools=text["tools"],
    )
    records = np.frombuffer(data, dtype=dtype, count=int(h["records"]), offset=HEADER.itemsize)
    return header, records.copy()
