"""The tracking loops' core as a shared library, driven from Python.

`Core` loads a host build of `firmware/core` and runs a loop over a dump stream: what the
loop is told with each dump goes in as arrays, the loop runs in C over all of them
(`replay_host.c`), and the results come back as version 2 stream records, so that a build
is compared with a stream of the model's field for field. `Loop` is one loop's state in a
buffer of this side, updated a dump at a time, for the tests that look at the state.
"""

import ctypes
import subprocess
from ctypes import (
    POINTER,
    Structure,
    byref,
    c_bool,
    c_double,
    c_int,
    c_int8,
    c_int32,
    c_size_t,
    c_uint8,
    c_uint16,
    c_uint32,
    c_uint64,
)
from pathlib import Path

import numpy as np

from fpgamodel import stream

FIRMWARE = Path(__file__).resolve().parents[2]

SIGNALS = {"L1CA": 0, "L5": 1, "E5A": 2}  # enum loop_signal
# the fields of a version 2 record that are a loop's result, in the record's order
FIELDS = tuple(
    name
    for name in stream.RECORD_V2.names
    if name not in ("count", "sample", "chip_q", "code_frac", "sums", "lost", "late", "pad")
)


class Config(Structure):
    _fields_ = [
        ("signal", c_int), ("prn", c_uint32), ("fs", c_double), ("f_if", c_double),
        ("doppler", c_double), ("cn0", c_double), ("skip_first", c_bool),
    ]  # fmt: skip


class Result(Structure):
    _fields_ = [
        ("epoch", c_uint64), ("code_step", c_uint64), ("sync_origin", c_uint64),
        ("doppler", c_double), ("rate_offset", c_double), ("phase_error", c_double),
        ("cn0", c_double), ("phase_lock", c_double), ("symbol", c_double),
        ("carr_step", c_uint32), ("gap", c_uint32), ("no_power", c_uint32),
        ("events", c_uint16), ("ended", c_uint8), ("sync_polarity", c_int8),
        ("phase_valid", c_bool), ("fading", c_bool), ("coasting", c_bool), ("lock_valid", c_bool),
    ]  # fmt: skip


class Codes(Structure):
    """A signal's constants as `core_host_codes` gives them."""

    _fields_ = [
        ("carrier", c_double), ("chip_rate", c_double), ("dll_slope", c_double),
        ("data_axis_re", c_double), ("data_axis_im", c_double),
        ("epoch_chips", c_uint32), ("prns", c_uint32), ("n_sec", c_uint32),
        ("n_data_sec", c_uint32), ("symbol_epochs", c_uint32), ("sec_codes", c_uint32),
    ]  # fmt: skip


MIRRORS = {"config": Config, "result": Result}
_PLAIN = tuple(name for name in FIELDS if name not in ("code_lo", "code_hi"))


def config(signal: str, prn: int, fs: float, f_if: float, doppler: float, cn0: float = 45.0,
           skip_first: bool = False) -> Config:  # fmt: skip
    return Config(SIGNALS[signal], prn, fs, f_if, doppler, cn0, skip_first)


def config_of(header: stream.Header) -> Config:
    """The start a stream's header names."""
    return config(header.signal, header.prn, header.fs, header.f_if, header.doppler0,
                  header.cn0_0, header.skip_first)  # fmt: skip


def library(build: str, target: str = "core-lib") -> Path:
    """The path of a host build of the core, made by make: `libcore.so` with the link
    library's host flags, `libcore_o2.so` with -O2 added, and by the target
    `core-lib-sanitize` `libcore_san.so` under the address and undefined-behavior
    sanitizers."""
    subprocess.run(["make", "-C", str(FIRMWARE), "-s", target], check=True, capture_output=True)
    return FIRMWARE / "build" / build


class Core:
    """A host build of the core: one of `library`'s by its name, or a library already built
    by its path."""

    def __init__(self, build: str | Path = "libcore.so"):
        self.lib = lib = ctypes.CDLL(str(build if isinstance(build, Path) else library(build)))
        lib.loop_init.argtypes, lib.loop_init.restype = [ctypes.c_void_p, POINTER(Config)], c_int
        lib.loop_update.argtypes = [ctypes.c_void_p, POINTER(c_int32), c_uint32, POINTER(Result)]
        lib.loop_update.restype = None
        lib.loop_late_commit.argtypes, lib.loop_late_commit.restype = [ctypes.c_void_p], None
        lib.core_host_replay.argtypes = [
            POINTER(Config), ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, c_size_t, ctypes.c_void_p
        ]  # fmt: skip
        lib.core_host_replay.restype = c_int
        lib.core_host_codes.argtypes, lib.core_host_codes.restype = [c_int, POINTER(Codes)], None
        for name in ("core_host_secondary", "core_host_data_secondary"):
            getattr(lib, name).argtypes = [c_int, c_uint32, POINTER(c_int8)]
            getattr(lib, name).restype = c_int
        self.size = c_uint32.in_dll(lib, "core_host_sizeof_loop").value

    def sizes(self) -> dict[str, int]:
        """The library's size of each structure this side mirrors."""
        return {name: c_uint32.in_dll(self.lib, f"core_host_sizeof_{name}").value for name in MIRRORS}

    def refuses(self, start: Config) -> bool:
        """Whether `loop_init` refuses the start."""
        state = ctypes.create_string_buffer(self.size)
        return self.lib.loop_init(state, byref(start)) != 0

    def run(self, start: Config, sums, lost, late) -> np.ndarray:
        """The results of a loop from `start` over dumps of `sums` (n by 8), each with its
        count of dumps lost before it and whether the commit before it was late; an array of
        the library's result structure. ValueError for a start the loop refuses."""
        sums = np.ascontiguousarray(sums, dtype=np.int32).reshape(-1, 8)
        lost = np.ascontiguousarray(lost, dtype=np.uint32)
        late = np.ascontiguousarray(late, dtype=np.uint8)
        if not len(sums) == len(lost) == len(late):
            raise ValueError("as many lost counts and late flags as dumps")
        results = np.zeros(len(sums), dtype=np.dtype(Result))
        status = self.lib.core_host_replay(
            byref(start), sums.ctypes.data, lost.ctypes.data, late.ctypes.data, len(sums),
            results.ctypes.data,
        )  # fmt: skip
        if status != 0:
            raise ValueError("the loop refuses this start")
        return results

    def replay(self, header: stream.Header, records: np.ndarray) -> np.ndarray:
        """The version 2 `records` with the loop's fields as this build gives them: a loop
        from the header's start, told what the records tell."""
        if records.dtype != stream.RECORD_V2:
            raise ValueError("only version 2 records hold what a loop was told and gave")
        results = self.run(config_of(header), records["sums"], records["lost"], records["late"])
        return as_records(results, records)

    def codes(self, signal: str) -> Codes:
        out = Codes()
        self.lib.core_host_codes(SIGNALS[signal], byref(out))
        return out

    def secondary(self, signal: str, prn: int, data: bool = False) -> list[int] | None:
        """The secondary code of a signal's tracked component for a PRN, or of its data
        component; None where the core has none for the PRN, a PRN the signal does not have
        or one whose code is missing. ValueError for a code the core gives for a PRN the
        signal does not have."""
        chips = (c_int8 * 128)()
        function = self.lib.core_host_data_secondary if data else self.lib.core_host_secondary
        n = function(SIGNALS[signal], prn, chips)
        if n == -2:
            raise ValueError(f"the core has a code of {signal} for PRN {prn}")
        return None if n < 0 else list(chips[:n])

    def sec_bytes(self, signal: str) -> int:
        """The bytes of the table of a signal's tracked component's codes."""
        return (c_uint32 * len(SIGNALS)).in_dll(self.lib, "core_host_sec_bytes")[SIGNALS[signal]]


def as_records(results: np.ndarray, records: np.ndarray) -> np.ndarray:
    """`records` with the loop's fields from an array of result structures. A count that
    does not fit its field of a record is an error, not a wrap."""
    got = records.copy()
    for name in _PLAIN:
        if np.issubdtype(got[name].dtype, np.integer) and len(results):
            low, high = np.iinfo(got[name].dtype).min, np.iinfo(got[name].dtype).max
            if results[name].min() < low or results[name].max() > high:
                raise ValueError(f"a result's {name} does not fit a record")
        got[name] = results[name]
    got["code_lo"], got["code_hi"] = stream.split_code(results["code_step"])
    return got


def first_difference(got: np.ndarray, want: np.ndarray, fields=FIELDS) -> tuple[int, str] | None:
    """(The index of the first record of `got` that differs from `want`'s in one of
    `fields`, that field's name: the first in the order given); None when none differs.
    Every field is compared as bits, a double too."""
    if len(got) != len(want):
        raise ValueError(f"{len(got)} records against {len(want)}: as many are compared")
    first = None
    for name in fields:
        a, b = np.ascontiguousarray(got[name]), np.ascontiguousarray(want[name])
        unsigned = f"<u{a.dtype.itemsize}"
        differs = np.flatnonzero(a.view(unsigned) != b.view(unsigned))
        if len(differs) and (first is None or differs[0] < first[0]):
            first = (int(differs[0]), name)
    return first


class Loop:
    """One loop's state, kept here and updated a dump at a time."""

    def __init__(self, core: Core, start: Config):
        self.core = core
        self.state = ctypes.create_string_buffer(core.size)
        if core.lib.loop_init(self.state, byref(start)) != 0:
            raise ValueError("the loop refuses this start")

    def update(self, sums, lost: int = 0) -> Result:
        result = Result()
        self.core.lib.loop_update(self.state, (c_int32 * 8)(*sums), lost, byref(result))
        return result

    def late_commit(self) -> None:
        self.core.lib.loop_late_commit(self.state)


def fields_of(result: Result) -> dict:
    """A result structure as a dictionary, to compare two."""
    return {name: getattr(result, name) for name, _ in Result._fields_}
