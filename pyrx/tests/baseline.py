"""A reference result kept as a file: named fields, each with its type, its shape and its raw
bytes, so that a comparison is by field name, type, shape and bytes.

The file is the line `PGTB 1`, one line of JSON with sorted keys, the fields' bytes in the
order the JSON lists them, and a CRC-32 of everything before it:

    fields   for each field its `name`, `dtype` (numpy's string, little-endian), `shape` and
             `present`; a scalar is an array of shape (), None is `present: false` with no bytes
    sources  the digests (`tree_digest`) of the source trees the result was made by
    tools    the versions of the interpreter, numpy and the C library

Nothing in it depends on when it is written. There is no pickle in it and no archive.
"""

import dataclasses
import functools
import hashlib
import json
import platform
import zlib
from pathlib import Path

import numpy as np

from pyrx.tracking import TrackResult

MAGIC = b"PGTB"
VERSION = 1


def crc(data: bytes) -> bytes:
    """The four bytes that close a file whose content before them is `data`."""
    return zlib.crc32(data).to_bytes(4, "little")


def tools() -> dict:
    """The versions a result's last bits can depend on."""
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "libc": " ".join(platform.libc_ver()),
    }


def tree_digest(path) -> str:
    """SHA-256 over the `.py` files under `path`: their relative names, sorted, and contents."""
    root = Path(path)
    h = hashlib.sha256()
    for name in sorted(p.relative_to(root).as_posix() for p in root.rglob("*.py")):
        content = (root / name).read_bytes()
        h.update(f"{name}\0{len(content)}\0".encode())
        h.update(content)
    return h.hexdigest()


def _array(value) -> np.ndarray:
    """A field's value as a little-endian array; text as its bytes."""
    a = np.asarray(value.encode() if isinstance(value, str) else value)
    if a.dtype.hasobject:
        raise TypeError(f"a field of type {type(value).__name__} has no bytes of its own")
    return np.asarray(a, dtype=a.dtype.newbyteorder("<"), order="C")  # a scalar keeps shape ()


def write(path, fields: dict, sources: dict, tools: dict) -> None:
    """Write `fields` (name to array, scalar, text or None) to `path`."""
    listed, blobs = [], []
    for name, value in fields.items():
        if value is None:
            listed.append({"name": name, "dtype": "", "shape": [], "present": False})
            continue
        a = _array(value)
        listed.append({"name": name, "dtype": a.dtype.str, "shape": list(a.shape), "present": True})
        blobs.append(a.tobytes())
    head = json.dumps({"fields": listed, "sources": sources, "tools": tools}, sort_keys=True)
    data = b"%s %d\n%s\n" % (MAGIC, VERSION, head.encode()) + b"".join(blobs)
    Path(path).write_bytes(data + crc(data))


def _parse(path) -> tuple[dict, bytes, int]:
    """The header of the file at `path`, its whole content and where the fields' bytes begin;
    ValueError, with the file's name and the reason, for a file that is not a whole baseline."""
    data = Path(path).read_bytes()
    first = data.find(b"\n")
    words = data[: max(first, 0)].split()
    if len(words) != 2 or words[0] != MAGIC or not words[1].isdigit():
        raise ValueError(f"{path}: not a baseline file")
    if int(words[1]) != VERSION:
        raise ValueError(f"{path}: version {int(words[1])}, this reader takes version {VERSION}")
    second = data.find(b"\n", first + 1)
    try:
        if second < 0:
            raise ValueError("no header line")
        header = json.loads(data[first + 1 : second])
        size = sum(
            np.dtype(f["dtype"]).itemsize * int(np.prod(f["shape"], dtype=np.int64))
            for f in header["fields"]
            if f["present"]
        )
    except (ValueError, KeyError, TypeError) as e:
        raise ValueError(f"{path}: the header cannot be read ({e}): cut short or damaged") from e
    if len(data) != second + 1 + size + 4:
        raise ValueError(
            f"{path}: length {len(data)} bytes where the header says {second + 1 + size + 4}: "
            "cut short or not whole"
        )
    if crc(data[:-4]) != data[-4:]:
        raise ValueError(f"{path}: the CRC does not fit the content: damaged")
    return header, data, second + 1


def listed(listing) -> dict[str, str]:
    """The files of a digest listing (lines of a SHA-256 and a name): name to digest."""
    return dict(reversed(line.split()) for line in Path(listing).read_text().splitlines())


FROZEN = listed(Path(__file__).parent / "golden" / "track_baselines.sha256")


@functools.cache
def kept(path, digest: str) -> Path:
    """`path`, once its bytes are found to have the listed digest; ValueError with the
    file's name otherwise. A kept file is read through this, so that nothing stands on
    other bytes than the listed ones."""
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
        raise ValueError(f"{path} is not the listed file: its SHA-256 is not {digest[:12]}...")
    return Path(path)


def frozen(captures, name: str) -> Path:
    """A frozen acquisition or track file of the captures directory by its listed name
    (`tracks/parked-L1CA-29.track`), its bytes the listed ones."""
    return kept(Path(captures) / "loops" / "frozen" / name, FROZEN[name])


def read_header(path) -> dict:
    """The sources and tools a file was written with, and its fields' descriptions."""
    return _parse(path)[0]


def read(path) -> dict:
    """The fields of the file at `path`: arrays, numpy scalars (shape ()) and None."""
    header, data, pos = _parse(path)
    fields = {}
    for f in header["fields"]:
        if not f["present"]:
            fields[f["name"]] = None
            continue
        dtype = np.dtype(f["dtype"])
        count = int(np.prod(f["shape"], dtype=np.int64))
        a = np.frombuffer(data, dtype=dtype, count=count, offset=pos).reshape(tuple(f["shape"]))
        pos += count * dtype.itemsize
        fields[f["name"]] = a[()] if a.ndim == 0 else a.copy()
    return fields


def first_difference(a: dict, b: dict) -> str | None:
    """The first field, in `a`'s order and then `b`'s, in which the two differ, as text that
    begins with the field's name: a field one of them lacks, one present on one side only, a
    type, a shape, or the first element whose bytes differ. None when every field is equal.
    Bytes are compared, so nan equals nan and 0.0 differs from -0.0."""
    for name in [*a, *(n for n in b if n not in a)]:
        if name not in a or name not in b:
            return f"{name}: missing in the {'first' if name not in a else 'second'}"
        x, y = a[name], b[name]
        if x is None or y is None:
            if x is not y:
                return f"{name}: absent in the {'first' if x is None else 'second'} only"
            continue
        x, y = _array(x), _array(y)
        if x.dtype != y.dtype:
            return f"{name}: type {x.dtype.str} against {y.dtype.str}"
        if x.shape != y.shape:
            return f"{name}: shape {x.shape} against {y.shape}"
        if x.tobytes() == y.tobytes():
            continue
        size = max(x.dtype.itemsize, 1)
        xb = np.frombuffer(x.tobytes(), dtype=np.uint8).reshape(-1, size)
        yb = np.frombuffer(y.tobytes(), dtype=np.uint8).reshape(-1, size)
        flat = int(np.flatnonzero((xb != yb).any(axis=1))[0])
        index = [int(i) for i in np.unravel_index(flat, x.shape)] if x.ndim else []
        where = f"{name}{index}" if x.ndim else name
        return f"{where}: {x.reshape(-1)[flat]!r} against {y.reshape(-1)[flat]!r}"
    return None


def from_track(r: TrackResult) -> dict:
    """Every field of a track by its name, in the order the class declares them."""
    return {f.name: getattr(r, f.name) for f in dataclasses.fields(TrackResult)}


def _python(value):
    """A field read from a file as `track` returns it: arrays as arrays, a scalar as the
    Python value it was."""
    if value is None or isinstance(value, np.ndarray):
        return value
    if isinstance(value, bytes):
        return value.decode()
    return value.item()


def to_track(fields: dict) -> TrackResult:
    """The track whose fields a file holds."""
    return TrackResult(**{name: _python(value) for name, value in fields.items()})
