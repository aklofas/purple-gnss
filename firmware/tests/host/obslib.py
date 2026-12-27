"""A running receiver's rules in the core as a shared library, driven from Python.

`Obs` loads a host build of `firmware/core`. `Nav` is one channel's navigation data decode
and `Store` the data sets, each with its state in a buffer of this side and the methods of
the model's class (`fpgamodel.nav.Decoder`, `fpgamodel.store.Store`), giving the model's
Python values, so that a build is compared with the model call for call.
"""

import ctypes
from ctypes import (
    POINTER,
    Structure,
    byref,
    c_double,
    c_int,
    c_int32,
    c_int64,
    c_uint8,
    c_uint32,
    c_uint64,
    c_void_p,
)
from dataclasses import fields
from pathlib import Path

import numpy as np
from pyrx.ephemeris import Ephemeris, Ionosphere
from pyrx.lnav import SUBFRAME_BITS, WORD_BITS

import corelib
from fpgamodel.nav import Block, NavStep
from fpgamodel.store import DataSet

WORDS = SUBFRAME_BITS // WORD_BITS
# the satellites the store has a place for, by system letter
PRNS = {"G": 32, "E": 36}
# an `Ephemeris` field by field as `struct eph_set` holds it: the doubles, then the integers
DOUBLES = (
    "tgd", "toc", "af2", "af1", "af0",
    "crs", "delta_n", "m0", "cuc", "e", "cus", "sqrt_a", "toe", "aodo",
    "cic", "omega0", "cis", "i0", "crc", "omega", "omega_dot", "idot",
    "tgd2",
)  # fmt: skip
INTS = ("wn", "code_l2", "ura", "health", "iodc", "l2p", "iode", "fit")


class BlockC(Structure):
    _fields_ = [
        ("prn", c_uint32), ("first_dump", c_uint64), ("sf_id", c_uint8), ("d29", c_uint8),
        ("d30", c_uint8), ("tow_count", c_uint32), ("words", c_uint32 * WORDS),
    ]  # fmt: skip


class Step(Structure):
    _fields_ = [
        ("events", c_uint32), ("phase", c_int32), ("tagged", c_uint8), ("inverted", c_uint8),
        ("has_block", c_uint8), ("tag_dump", c_uint64), ("tag_ms", c_uint32),
        ("chain_end", c_int64), ("block", BlockC),
    ]  # fmt: skip


class Set(Structure):
    _fields_ = [
        *((name, c_double) for name in DOUBLES),
        *((name, c_int32) for name in INTS),
        ("week", c_int32), ("tow1", c_int32), ("system", c_uint8), ("prn", c_uint8),
    ]  # fmt: skip


class Iono(Structure):
    _fields_ = [("alpha", c_double * 4), ("beta", c_double * 4)]


MIRRORS = {"nav_block": BlockC, "nav_step": Step, "eph_set": Set, "eph_iono": Iono}


def bits_of(eph: Ephemeris) -> tuple:
    """A record's fields as values that are equal only when the fields are bit for bit: a
    field the core holds as a double by its bits, whichever number type the record has it
    in."""
    return tuple(
        float(getattr(eph, f.name)).hex() if f.name in DOUBLES else getattr(eph, f.name)
        for f in fields(Ephemeris)
    )


def words_of(bits) -> list[int]:
    """A block's 300 bits as ten words of 30, first bit highest."""
    return [
        int("".join(str(int(b)) for b in bits[k : k + WORD_BITS]), 2)
        for k in range(0, SUBFRAME_BITS, WORD_BITS)
    ]


def block_c(b: Block) -> BlockC:
    if len(b.bits) != SUBFRAME_BITS:
        raise ValueError(f"a block of {len(b.bits)} bits")
    return BlockC(
        b.prn,
        b.first_dump,
        b.sf_id,
        b.d29,
        b.d30,
        b.tow_count,
        (c_uint32 * WORDS)(*words_of(b.bits)),
    )


def block_of(c: BlockC) -> Block:
    bits = np.array(
        [w >> (WORD_BITS - 1 - i) & 1 for w in c.words for i in range(WORD_BITS)], dtype=np.uint8
    )
    return Block(c.prn, c.first_dump, c.sf_id, c.tow_count, c.d29, c.d30, bits)


def step_of(c: Step) -> NavStep:
    """The model's step of the core's."""
    return NavStep(
        c.events,
        None if c.phase < 0 else c.phase,
        bool(c.tagged),
        bool(c.inverted),
        c.tag_dump,
        c.tag_ms,
        block_of(c.block) if c.has_block else None,
        c.chain_end,
    )


def data_set_of(c: Set) -> DataSet:
    values = {name: getattr(c, name) for name in (*DOUBLES, *INTS)}
    return DataSet(Ephemeris(prn=c.prn, system=chr(c.system), **values), c.tow1, c.week)


def set_c(ds: DataSet) -> Set:
    """The core's structure of a data set; ValueError for one it does not hold as it is
    (a value outside a field, a time of reception: the core keeps none)."""
    eph = ds.eph
    if len(eph.system) != 1 or not 0 <= eph.prn < 256:
        raise ValueError(f"a data set of {eph.system}{eph.prn}")
    c = Set(system=ord(eph.system), prn=eph.prn, week=ds.week, tow1=ds.tow1)
    for name in (*DOUBLES, *INTS):
        setattr(c, name, getattr(eph, name))
    back = data_set_of(c)
    if bits_of(back.eph) != bits_of(eph) or (back.tow1, back.week) != (ds.tow1, ds.week):
        raise ValueError("a data set the core's structure does not hold as it is")
    return c


class Obs:
    """A host build of the core: one of `corelib.library`'s by its name, or a library
    already built by its path."""

    def __init__(self, build: str | Path = "libcore.so"):
        self.lib = lib = ctypes.CDLL(
            str(build if isinstance(build, Path) else corelib.library(build))
        )
        lib.nav_init.argtypes, lib.nav_init.restype = [c_void_p, c_uint32], None
        lib.nav_dump.argtypes = [c_void_p, c_uint64, c_int32, POINTER(Step)]
        lib.nav_dump.restype = None
        lib.eph_init.argtypes, lib.eph_init.restype = [c_void_p], None
        lib.eph_block.argtypes, lib.eph_block.restype = [c_void_p, POINTER(Step)], c_int
        lib.eph_load.argtypes, lib.eph_load.restype = [c_void_p, POINTER(Set)], c_int
        lib.eph_usable.argtypes = [c_void_p, c_uint8, c_uint8, c_int32, c_double]
        lib.eph_usable.restype = POINTER(Set)
        lib.eph_named.argtypes = [c_void_p, c_uint8, c_uint8, c_double, POINTER(c_int32)]
        lib.eph_named.restype = c_int
        lib.eph_week.argtypes, lib.eph_week.restype = [c_void_p, c_double, POINTER(c_int32)], c_int
        lib.eph_iono.argtypes, lib.eph_iono.restype = [c_void_p], POINTER(Iono)
        lib.obs_host_current.argtypes = [c_void_p, c_uint8, c_uint8]
        lib.obs_host_current.restype = POINTER(Set)

    def sizes(self) -> dict[str, int]:
        """The library's size of each structure: the states', and those this side mirrors."""
        names = ("nav", "eph_store", *MIRRORS)
        return {name: c_uint32.in_dll(self.lib, f"obs_host_sizeof_{name}").value for name in names}


class Nav:
    """The navigation data decode of one GPS L1 C/A channel, as `fpgamodel.nav.Decoder`."""

    def __init__(self, obs: Obs, prn: int):
        self.lib, self.last = obs.lib, None
        self.state = ctypes.create_string_buffer(obs.sizes()["nav"])
        self.lib.nav_init(self.state, prn)

    def step(self, n: int, prompt_i: int) -> Step:
        """One dump as the core takes it, its step as the core fills it."""
        if not -(2**31) <= prompt_i < 2**31:
            raise OverflowError(f"a prompt of {prompt_i}")
        out = Step()
        self.lib.nav_dump(self.state, n, prompt_i, byref(out))
        return out

    def dump(self, n: int, prompt_i: int) -> NavStep:
        if self.last is not None and n <= self.last:
            raise ValueError(f"dump {n} after dump {self.last}: dumps are taken in order")
        self.last = n
        return step_of(self.step(n, prompt_i))


class Store:
    """The data sets of the satellites, as `fpgamodel.store.Store`."""

    def __init__(self, obs: Obs):
        self.lib = obs.lib
        self.state = ctypes.create_string_buffer(obs.sizes()["eph_store"])
        self.lib.eph_init(self.state)

    def block(self, b: Block) -> int:
        step = Step(has_block=1, block=block_c(b))
        return self.lib.eph_block(self.state, byref(step))

    def load(self, ds: DataSet) -> None:
        if self.lib.eph_load(self.state, byref(set_c(ds))) != 0:
            raise ValueError(f"no place for a data set of {ds.eph.system}{ds.eph.prn}")

    def usable(self, system: str, prn: int, week: int, tow: float) -> Ephemeris | None:
        found = self.lib.eph_usable(self.state, ord(system), prn, week, tow)
        return data_set_of(found.contents).eph if found else None

    def weeks(self, tow: float) -> dict[tuple[str, int], int]:
        named, week = {}, c_int32()
        for system, prns in PRNS.items():
            for prn in range(1, prns + 1):
                if self.lib.eph_named(self.state, ord(system), prn, tow, byref(week)):
                    named[system, prn] = week.value
        return named

    def week(self, tow: float) -> int | None:
        week = c_int32()
        return week.value if self.lib.eph_week(self.state, tow, byref(week)) else None

    def iono(self) -> Ionosphere | None:
        found = self.lib.eph_iono(self.state)
        return (
            Ionosphere(tuple(found.contents.alpha), tuple(found.contents.beta)) if found else None
        )

    @property
    def current(self) -> dict[tuple[str, int], DataSet]:
        """Each satellite's current set."""
        sets = {}
        for system, prns in PRNS.items():
            for prn in range(1, prns + 1):
                found = self.lib.obs_host_current(self.state, ord(system), prn)
                if found:
                    sets[system, prn] = data_set_of(found.contents)
        return sets
