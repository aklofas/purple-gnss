"""A running receiver's rules in the core as a shared library, driven from Python.

`Obs` loads a host build of `firmware/core`. `Nav` is one channel's navigation data decode,
`Store` the data sets and `Receiver` the observations, each with its state in a buffer of
this side and the methods of the model's class (`fpgamodel.nav.Decoder`,
`fpgamodel.store.Store`, `fpgamodel.obs.Receiver`), giving the model's Python values, so
that a build is compared with the model call for call. `Counter`, `Clock` and `Turns` are
the pieces of the observations the model has by those names; `FixState` and `solve` are
the fix (`fpgamodel.fix`). `frame` is a record of the log as the core writes it, and
`run_session` a whole session's log (`fpgamodel.obslog`, `fpgamodel.session`).
"""

import ctypes
from ctypes import (
    POINTER,
    Structure,
    byref,
    c_bool,
    c_double,
    c_int,
    c_int32,
    c_int64,
    c_size_t,
    c_uint,
    c_uint8,
    c_uint16,
    c_uint32,
    c_uint64,
    c_void_p,
)
from dataclasses import fields
from fractions import Fraction
from pathlib import Path

import numpy as np
from pyrx.ephemeris import Ephemeris, Ionosphere
from pyrx.lnav import SUBFRAME_BITS, WORD_BITS

import corelib
from fpgamodel import obs as model
from fpgamodel import obslog, regmap, session, stream
from fpgamodel.channel import Measurement, nco_step
from fpgamodel.fix import FIX_SIGNAL, Fix
from fpgamodel.loop import StepResult
from fpgamodel.nav import Block, NavStep
from fpgamodel.obs import Cell, EpochRecord, Sampled
from fpgamodel.obslog import FLAG_LOST, FLAG_PHASE, NO_SLOT, NO_WEEK, SIGNAL_CODES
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


class ClockC(Structure):
    _fields_ = [("ms", c_int64), ("sample", c_int64), ("p", c_uint32), ("q", c_uint32)]


class CounterC(Structure):
    _fields_ = [("last", c_int64), ("any", c_bool)]


class Config(Structure):
    _fields_ = [
        ("fs_num", c_uint32), ("fs_den", c_uint32), ("interval_ms", c_uint32),
        ("store", c_void_p),
    ]  # fmt: skip


class SlotConfig(Structure):
    _fields_ = [
        ("signal", c_int), ("prn", c_uint32), ("partner", c_int), ("carr_step0", c_uint32),
        ("if_num", c_uint32), ("if_den", c_uint32), ("skip_first", c_bool),
    ]  # fmt: skip


class SampledC(Structure):
    _fields_ = [("n", c_int64), ("code", c_uint64), ("adr", c_double), ("residual", c_double)]


class CellC(Structure):
    _fields_ = [
        ("pseudorange", c_double), ("phase", c_double), ("doppler", c_double), ("cn0", c_double),
        ("causes", c_uint16), ("system", c_uint8), ("prn", c_uint8), ("signal", c_uint8),
        ("flags", c_uint8),
    ]  # fmt: skip


class LatchC(Structure):
    _fields_ = [
        ("code_frac", c_uint32), ("code_chip", c_uint32), ("carr_phase", c_uint32),
        ("dump_cnt", c_uint32),
    ]  # fmt: skip


def _per_slot(slots: int) -> tuple[type, type]:
    """The two structures that hold an entry for each slot, for a build's count of slots."""

    class EpochC(Structure):
        _fields_ = [
            ("seq", c_uint64), ("sample", c_uint64), ("ms", c_uint32), ("week", c_uint16),
            ("count", c_uint8), ("cell", CellC * slots),
        ]  # fmt: skip

    class LatchSetC(Structure):
        _fields_ = [
            ("seq_raw", c_uint64), ("sample_raw", c_uint64), ("mask", c_uint32),
            ("slot", LatchC * slots),
        ]  # fmt: skip

    return EpochC, LatchSetC


class FixC(Structure):
    _fields_ = [
        ("ms", c_uint32), ("week", c_uint16), ("status", c_uint8),
        ("used", c_uint32 * len(FIX_SIGNAL)), ("position", c_double * 3),
        ("clock", c_double * len(FIX_SIGNAL)), ("velocity", c_double * 3), ("drift", c_double),
    ]  # fmt: skip


class LogHeaderC(Structure):
    _fields_ = [
        ("identity", c_uint32), ("fs_num", c_uint32), ("fs_den", c_uint32),
        ("interval_ms", c_uint16), ("slots", c_uint8),
    ]  # fmt: skip


class TrackC(Structure):
    """A session's track: its loop's and its slot's start and what its loop is told."""

    _fields_ = [
        ("loop", corelib.Config), ("slot", SlotConfig), ("sums", c_void_p), ("lost", c_void_p),
        ("late", c_void_p), ("n", c_size_t),
    ]  # fmt: skip


MIRRORS = {
    "nav_block": BlockC, "nav_step": Step, "eph_set": Set, "eph_iono": Iono,
    "obs_clock": ClockC, "obs_counter": CounterC, "obs_config": Config,
    "obs_slot_config": SlotConfig, "obs_sampled": SampledC, "obs_cell": CellC, "fix": FixC,
    "olog_header": LogHeaderC, "session_track": TrackC,
}  # fmt: skip
STATES = ("nav", "eph_store", "obs_rx", "obs_turns", "obs_epoch", "obs_latch_set", "fix_state")
SIGNAL_NAMES = {code: name for name, code in SIGNAL_CODES.items()}
OBS_NONE, OBS_EVENT, OBS_EPOCH = 0, 1, 2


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


def step_c(nav: NavStep) -> Step:
    """The core's step of the model's, without its block: the observations read none."""
    return Step(
        events=nav.events,
        phase=-1 if nav.phase is None else nav.phase,
        tagged=nav.tagged,
        inverted=nav.inverted,
        tag_dump=nav.tag_dump,
        tag_ms=nav.tag_ms,
        chain_end=nav.chain_end,
    )


def result_c(r: StepResult) -> corelib.Result:
    """The core's result of the model's."""
    return corelib.Result(**{name: getattr(r, name) for name, _ in corelib.Result._fields_})


def epoch_of(c) -> EpochRecord:
    """The model's epoch of the core's."""
    cells = tuple(
        Cell(
            chr(o.system),
            o.prn,
            SIGNAL_NAMES[o.signal],
            o.pseudorange,
            o.phase if o.flags & FLAG_PHASE else None,
            o.doppler,
            o.cn0,
            o.flags & (model.LLI_SLIP | model.LLI_HALF_CYCLE),
            o.causes,
            bool(o.flags & FLAG_LOST),
        )
        for o in c.cell[: c.count]
    )
    return EpochRecord(c.seq, c.sample, c.ms, None if c.week == NO_WEEK else c.week, cells)


def epoch_c(obs: "Obs", e: EpochRecord):
    """The core's epoch of the model's."""
    c = obs.Epoch(e.seq, e.sample, e.ms, NO_WEEK if e.week is None else e.week, len(e.cells))
    for o, cell in zip(c.cell, e.cells, strict=False):
        o.system, o.prn, o.signal = ord(cell.system), cell.prn, SIGNAL_CODES[cell.signal]
        o.pseudorange, o.doppler, o.cn0 = cell.pseudorange, cell.doppler, cell.cn0
        o.phase = 0.0 if cell.phase is None else cell.phase
        o.flags = cell.lli | (0 if cell.phase is None else FLAG_PHASE) | (FLAG_LOST * cell.lost)
        o.causes = cell.causes
    return c


def fix_of(c: FixC) -> Fix:
    """The model's fix of the core's, as the log's reader gives one."""
    used = {s: m for s, m in zip(FIX_SIGNAL, c.used, strict=True) if m}
    clock = {s: v for s, v in zip(FIX_SIGNAL, c.clock, strict=True) if s in used}
    week = None if c.week == NO_WEEK else c.week
    return Fix(c.ms, week, c.status, used, tuple(c.position), clock, tuple(c.velocity), c.drift)


def fix_c(f: Fix) -> FixC:
    """The core's fix of the model's."""
    c = FixC(f.ms, NO_WEEK if f.week is None else f.week, f.status)
    c.used[:] = [f.used.get(s, 0) for s in FIX_SIGNAL]
    c.clock[:] = [f.clock.get(s, 0.0) for s in FIX_SIGNAL]
    c.position[:], c.velocity[:], c.drift = f.position, f.velocity, f.drift
    return c


def event_of(word: int) -> tuple[int, int]:
    """An event as the model gives it: (EVT_ code, slot or -1)."""
    slot = word >> 8 & 0xFF
    return word & 0xFF, -1 if slot == NO_SLOT else slot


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
        self.slots = c_uint32.in_dll(lib, "obs_host_slots").value
        self.queue = c_uint32.in_dll(lib, "obs_host_queue").value
        self.Epoch, self.LatchSet = _per_slot(self.slots)
        lib.obs_extend.argtypes, lib.obs_extend.restype = [c_void_p, c_uint32, c_uint64], c_int64
        lib.obs_code_units.argtypes, lib.obs_code_units.restype = [c_int], c_uint64
        lib.obs_clock_rate.argtypes = [POINTER(ClockC), c_uint32, c_uint32]
        lib.obs_clock_rate.restype = c_int
        lib.obs_clock_at.argtypes = [
            POINTER(ClockC), c_int64, POINTER(c_int64), POINTER(c_uint32),
        ]  # fmt: skip
        lib.obs_clock_at.restype = None
        lib.obs_pseudorange.argtypes = [c_int64, c_uint32, c_uint32, c_uint64, c_uint64]
        lib.obs_pseudorange.restype = c_double
        lib.obs_turns_init.argtypes = [c_void_p, c_uint32, c_uint32, c_uint32]
        lib.obs_turns_init.restype = c_int
        lib.obs_turns_word.argtypes, lib.obs_turns_word.restype = (
            [c_void_p, c_int64, c_uint32],
            c_int,
        )
        lib.obs_turns_at.argtypes = [
            c_void_p, c_int64, c_double, c_uint32, c_int64, POINTER(c_double), POINTER(c_double),
        ]  # fmt: skip
        lib.obs_turns_at.restype = c_int
        lib.obs_init.argtypes, lib.obs_init.restype = [c_void_p, POINTER(Config)], c_int
        lib.obs_slot.argtypes, lib.obs_slot.restype = [c_void_p, c_int, POINTER(SlotConfig)], c_int
        lib.obs_dump.argtypes = [c_void_p, c_int, POINTER(corelib.Result), POINTER(Step)]
        lib.obs_dump.restype = None
        lib.obs_strobe.argtypes = [
            c_void_p, c_uint32, c_uint64, c_uint32, POINTER(SampledC), POINTER(self.Epoch),
        ]  # fmt: skip
        lib.obs_strobe.restype = c_int
        lib.obs_event.argtypes, lib.obs_event.restype = [c_void_p, POINTER(c_uint32)], c_int
        lib.obs_set.argtypes, lib.obs_set.restype = [c_void_p, POINTER(self.LatchSet)], c_int
        lib.obs_epoch_ready.argtypes = [c_void_p, POINTER(self.Epoch), POINTER(c_uint32)]
        lib.obs_epoch_ready.restype = c_int
        lib.obs_host_clock.argtypes = [
            c_void_p, POINTER(ClockC), POINTER(c_int32), POINTER(c_uint64),
        ]  # fmt: skip
        lib.obs_host_clock.restype = c_int
        lib.fix_init.argtypes, lib.fix_init.restype = [c_void_p], None
        lib.fix_solve.argtypes = [c_void_p, POINTER(self.Epoch), c_void_p, POINTER(FixC)]
        lib.fix_solve.restype = c_int
        lib.obs_host_fix_state.argtypes = [c_void_p, POINTER(c_double * 3), POINTER(c_uint32)]
        lib.obs_host_fix_state.restype = c_int
        for name in ("olog_header", "olog_epoch", "olog_fix"):
            getattr(lib, name).argtypes = [c_void_p, c_size_t, c_void_p]
        lib.olog_block.argtypes = [c_void_p, c_size_t, c_uint, POINTER(BlockC)]
        lib.olog_event.argtypes = [c_void_p, c_size_t, c_uint, c_uint]
        for name in ("olog_header", "olog_epoch", "olog_block", "olog_fix", "olog_event"):
            getattr(lib, name).restype = c_size_t
        lib.olog_crc.argtypes, lib.olog_crc.restype = [ctypes.c_char_p, c_size_t], c_uint32
        lib.session_host_run.argtypes = [
            POINTER(LogHeaderC), c_void_p, c_void_p, c_size_t, c_void_p, c_size_t, c_void_p,
            c_size_t,
        ]  # fmt: skip
        lib.session_host_run.restype = c_int64
        self.log_max = c_uint32.in_dll(lib, "obs_host_log_max").value  # the longest frame

    def sizes(self) -> dict[str, int]:
        """The library's size of each structure: the states', and those this side mirrors."""
        names = (*STATES, *MIRRORS)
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


class Counter:
    """A counter of the core's extended by its differences, as `fpgamodel.obs.Extender`."""

    def __init__(self, obs: Obs, bits: int):
        self.lib, self.bits, self.state = obs.lib, bits, CounterC()

    def take(self, word: int) -> int:
        return self.lib.obs_extend(byref(self.state), self.bits, word)


class Clock:
    """The receiver clock, as `fpgamodel.obs.Clock`. ValueError for a rate the core has no
    clock for."""

    def __init__(self, obs: Obs, ms: int, sample: int, fs_num: int, fs_den: int):
        self.lib, self.state = obs.lib, ClockC(ms=ms, sample=sample)
        if self.lib.obs_clock_rate(byref(self.state), fs_num, fs_den) != 0:
            raise ValueError(f"no clock at {fs_num}/{fs_den} Hz")

    @property
    def p(self) -> int:
        return self.state.p

    def at(self, sample: int) -> tuple[int, int]:
        ms, part = c_int64(), c_uint32()
        self.lib.obs_clock_at(byref(self.state), sample, byref(ms), byref(part))
        return ms.value, part.value


class Turns:
    """The accumulated carrier phase of one slot, as `fpgamodel.obs.Turns`, with the
    model's exceptions for what the core refuses."""

    def __init__(self, obs: Obs, carr_step0: int, f_if_num: int, f_if_den: int):
        self.lib = obs.lib
        self.state = ctypes.create_string_buffer(obs.sizes()["obs_turns"])
        in_words = all(0 <= x < 2**32 for x in (carr_step0, f_if_num, f_if_den))
        if not in_words or self.lib.obs_turns_init(self.state, carr_step0, f_if_num, f_if_den):
            raise ValueError(f"an IF of {f_if_num}/{f_if_den} of the sample rate is no ratio")

    def word(self, n: int, carr_step: int) -> None:
        if self.lib.obs_turns_word(self.state, n, carr_step) != 0:
            raise ValueError(f"the word of dump {n} is not after the last one: in order")

    def at(self, n: int, f: float, carr_phase: int, sample: int) -> tuple[float, float]:
        adr, residual = c_double(), c_double()
        found = self.lib.obs_turns_at(
            self.state, n, f, carr_phase, sample, byref(adr), byref(residual)
        )
        if found == -2:
            raise KeyError(n)
        if found == -3:
            raise ZeroDivisionError(f"the strobes at dump {n} are no time apart")
        if found != 0:
            raise ValueError(f"the word of period {n} has not come")
        return adr.value, residual.value


class Receiver:
    """The clock and the observations of a set of slots, as `fpgamodel.obs.Receiver`:
    `store` is an `obslib.Store`. `starts` gives a slot what its latches need and the
    model's receiver does not hold: (the carrier word the channel is started with, the
    IF's numerator and denominator, whether the loop skips a first dump)."""

    def __init__(
        self,
        obs: Obs,
        fs_num: int,
        fs_den: int,
        interval_ms: int,
        slots: dict[int, tuple[str, int]],
        partners: dict[int, int],
        store: "Store | None" = None,
        starts: dict[int, tuple[int, int, int, bool]] | None = None,
    ):
        self.obs, self.lib, self.store = obs, obs.lib, store  # the store's state must live on
        self.fs = (fs_num, fs_den)
        self.state = ctypes.create_string_buffer(obs.sizes()["obs_rx"])
        self.signals: dict[int, str] = {}
        self.starts = starts or {}
        at = ctypes.addressof(store.state) if store is not None else None
        if self.lib.obs_init(self.state, byref(Config(fs_num, fs_den, interval_ms, at))) != 0:
            raise ValueError(f"no receiver at {fs_num}/{fs_den} Hz on a grid of {interval_ms} ms")
        for slot in partners:
            if slot not in slots:
                raise ValueError(f"slot {slot} has a partner and no signal")
        for slot in sorted(slots, key=lambda s: slots[s][0] != "L1CA"):  # L1 slots first
            self.slot(slot, *slots[slot], partners.get(slot))

    def slot(self, slot: int, signal: str, prn: int, partner: int | None = None) -> None:
        carr_step0, if_num, if_den, skip_first = self.starts.get(slot, (0, 0, 1, False))
        start = SlotConfig(
            corelib.SIGNALS.get(signal, len(corelib.SIGNALS)),
            prn,
            -1 if partner is None else partner,
            carr_step0,
            if_num,
            if_den,
            skip_first,
        )
        if self.lib.obs_slot(self.state, slot, byref(start)) != 0:
            raise ValueError(f"slot {slot}: no slot of {signal} PRN {prn} with partner {partner}")
        self.signals[slot] = signal

    def dump(self, slot: int, r: StepResult, nav: NavStep | None = None) -> None:
        self.signals[slot]  # KeyError for a slot that was not started, as the model's
        step = byref(step_c(nav)) if nav is not None else None
        self.lib.obs_dump(self.state, slot, byref(result_c(r)), step)

    def _events(self) -> list[tuple[int, int]]:
        events, word = [], c_uint32()
        while self.lib.obs_event(self.state, byref(word)):
            events.append(event_of(word.value))
        return events

    def strobe(
        self, seq: int, sample: int, sampled: dict[int, Sampled]
    ) -> tuple[EpochRecord | None, list[tuple[int, int]]]:
        """A set already sampled. ValueError for one the core refuses."""
        entries, mask = (SampledC * self.obs.slots)(), 0
        for slot, sm in sampled.items():
            self.signals[slot]
            entries[slot] = SampledC(sm.n, sm.code, sm.adr, sm.residual)
            mask |= 1 << slot
        out = self.obs.Epoch()
        found = self.lib.obs_strobe(self.state, seq, sample, mask, entries, byref(out))
        if found < 0:
            raise ValueError("a set the receiver refuses: a dump that has not been served")
        return (epoch_of(out) if found else None), self._events()

    def set(self, seq: int, sample: int, latches: dict[int, Measurement]) -> None:
        """Queue a latch set as the core gives it. ValueError for one that is not taken."""
        c = self.obs.LatchSet(seq_raw=seq, sample_raw=sample)
        for slot, m in latches.items():
            c.slot[slot] = LatchC(m.code_frac, m.chip_q, m.carr_phase, m.epoch)
            c.mask |= 1 << slot
        if self.lib.obs_set(self.state, byref(c)) != 0:
            raise ValueError("a latch set that is not taken")

    def ready(self) -> list[tuple[int, object]]:
        """What the queued sets give so far, in order: (OBS_EVENT, (code, slot)) and
        (OBS_EPOCH, the epoch)."""
        out, word, found = self.obs.Epoch(), c_uint32(), []
        while kind := self.lib.obs_epoch_ready(self.state, byref(out), byref(word)):
            found.append((kind, event_of(word.value) if kind == OBS_EVENT else epoch_of(out)))
        return found

    def _clock(self) -> tuple[ClockC | None, int, int]:
        clock, slot, skipped = ClockC(), c_int32(), c_uint64()
        has = self.lib.obs_host_clock(self.state, byref(clock), byref(slot), byref(skipped))
        return (clock if has else None), slot.value, skipped.value

    @property
    def clock(self) -> model.Clock | None:
        clock = self._clock()[0]
        return None if clock is None else model.Clock(clock.ms, clock.sample, *self.fs)

    @property
    def clock_slot(self) -> int | None:
        slot = self._clock()[1]
        return None if slot < 0 else slot

    @property
    def skipped(self) -> int:
        return self._clock()[2]


class FixState:
    """What one fix leaves the next, as `fpgamodel.fix.FixState`."""

    def __init__(self, obs: Obs):
        self.obs = obs
        self.state = ctypes.create_string_buffer(obs.sizes()["fix_state"])
        obs.lib.fix_init(self.state)

    def _left(self) -> tuple[tuple[float, float, float] | None, int]:
        position, passes = (c_double * 3)(), c_uint32()
        has = self.obs.lib.obs_host_fix_state(self.state, byref(position), byref(passes))
        return (tuple(position) if has else None), passes.value

    @property
    def position(self) -> tuple[float, float, float] | None:
        return self._left()[0]

    @property
    def passes(self) -> int:
        return self._left()[1]


def solve(state: FixState, epoch: EpochRecord, store: Store) -> Fix:
    """The fix of an epoch with the store's data sets, as `fpgamodel.fix.solve`."""
    if len(epoch.cells) > state.obs.slots:
        raise ValueError(f"an epoch of {len(epoch.cells)} cells does not fit the build")
    out = FixC()
    status = state.obs.lib.fix_solve(
        state.state, byref(epoch_c(state.obs, epoch)), store.state, byref(out)
    )
    if status != out.status:
        raise AssertionError(f"the status returned is {status}, the fix's {out.status}")
    return fix_of(out)


GUARD = 0x5A  # what a buffer holds where the core has not written


def frame(obs: Obs, kind: int, content, room: int | None = None) -> bytes:
    """The frame the core writes of a record, given as the model's value (what
    `fpgamodel.obslog.encode` takes), into a buffer of `room` bytes (the longest frame's
    when not given); b"" for a frame that does not fit. ValueError when the core wrote a
    byte past the length it returned."""
    room = obs.log_max if room is None else room
    out, lib = (ctypes.c_uint8 * (room + 8))(*([GUARD] * (room + 8))), obs.lib
    if kind == obslog.REC_HEADER:
        c = LogHeaderC(
            content.identity, content.fs_num, content.fs_den, content.interval_ms, content.slots
        )
        n = lib.olog_header(out, room, byref(c))
    elif kind == obslog.REC_EPOCH:
        n = lib.olog_epoch(out, room, byref(epoch_c(obs, content)))
    elif kind == obslog.REC_BLOCK:
        n = lib.olog_block(out, room, content[0], byref(block_c(content[1])))
    elif kind == obslog.REC_FIX:
        n = lib.olog_fix(out, room, byref(fix_c(content)))
    elif kind == obslog.REC_EVENT:
        code, slot = content
        n = lib.olog_event(out, room, code, NO_SLOT if slot < 0 else slot)
    else:
        raise ValueError(f"no record of type {kind}")
    if n > room or any(b != GUARD for b in out[n:]):
        raise ValueError(f"a frame of {n} bytes in a buffer of {room}: written past its end")
    return bytes(out[:n])


def run_session(
    obs: Obs, header: session.Header, sets, streams, warm=(), identity=regmap.VERSION_ALL, room=None
) -> bytes:
    """The log the core writes of a session: what `fpgamodel.session.log` gives of the
    model's `run` on the same header, latch sets, streams and data sets to start with.
    Each track's loop runs in C on what its stream's records told a loop. `room` is the
    buffer's size, when it is not to be the room every record of the session could take.
    ValueError for a session the core does not take or a log longer than its buffer."""
    by_slot, partners = session.slots(header)
    tracks, told = (TrackC * len(header.tracks))(), []
    for slot, (name, _) in enumerate(header.tracks):
        h, records = streams[name]
        if records.dtype != stream.RECORD_V2 or (h.signal, h.prn) != by_slot[slot]:
            raise ValueError(f"{name}: no stream of this track that tells what a loop was told")
        ratio = Fraction(h.f_if) / Fraction(h.fs)
        start = SlotConfig(
            corelib.SIGNALS[h.signal], h.prn, partners.get(slot, -1),
            nco_step(h.f_if + h.doppler0, h.fs), ratio.numerator, ratio.denominator,
            bool(h.skip_first),
        )  # fmt: skip
        kept = [
            np.ascontiguousarray(records[field], dtype=kind)
            for field, kind in (("sums", np.int32), ("lost", np.uint32), ("late", np.uint8))
        ]
        told.append(kept)  # the arrays must live through the call
        tracks[slot] = TrackC(
            corelib.config_of(h), start, *(a.ctypes.data for a in kept), len(records)
        )
    latched = (obs.LatchSet * len(sets))()
    for c, latch_set in zip(latched, sets, strict=True):
        c.seq_raw, c.sample_raw = latch_set.seq, latch_set.sample
        for slot, m in latch_set.slots.items():
            c.slot[slot] = LatchC(m.code_frac, m.chip_q, m.carr_phase, m.epoch % 2**32)
            c.mask |= 1 << slot
    loaded = (Set * len(warm))(*(set_c(ds) for ds in warm))
    head = LogHeaderC(identity, header.fs_num, header.fs_den, header.grid_ms, len(header.tracks))
    # room for every set's epoch, fix and events and for a block a subframe of every track
    a_set = obs.log_max + 2 * obslog.OVERHEAD + obslog.FIX.itemsize + 10 * (2 * obs.slots + 3)
    blocks = sum(len(records) // 6000 + 1 for _, records in streams.values())
    if room is None:
        room = 64 + len(sets) * a_set + blocks * (2 * obslog.OVERHEAD + obslog.BLOCK.itemsize + 2)
    out = ctypes.create_string_buffer(room)
    n = obs.lib.session_host_run(
        byref(head), tracks, latched, len(sets), loaded, len(warm), out, room
    )
    if n < 0:
        reasons = {-1: "a start the core refuses", -2: "a log longer than its buffer",
                   -3: "a latch set the receiver does not take"}  # fmt: skip
        raise ValueError(f"{header.set_name}: {reasons[n]}")
    return out.raw[:n]
