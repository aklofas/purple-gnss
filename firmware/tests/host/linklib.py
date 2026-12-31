"""The portable link code as a shared library, driven from Python through a scripted transport.

`Script` is the far end of the link: every frame the library begins arrives here, is held to the
model's reference frame code, and is answered by the next step of a script (or, in a
subclass, by whatever `answer` decides). Time is a counter the wire advances, so a test says
how long a frame took and when a transfer hangs.

A ctypes callback cannot raise into the caller: what the wire finds wrong is collected in
`errors`, and `Script.done()` asserts that there is none and that the script was used up.
A test that does not call `done()` is still held to the list: `SCRIPTS` has every script
there is, and the tests' own fixture reads it at each test's end.
"""

import ctypes
import os
import subprocess
import weakref
from ctypes import (
    CFUNCTYPE,
    POINTER,
    Structure,
    byref,
    c_char_p,
    c_int,
    c_int32,
    c_uint8,
    c_uint16,
    c_uint32,
    c_uint64,
)
from dataclasses import dataclass, field
from pathlib import Path

from fpgamodel import frame
from fpgamodel import regmap as R

FIRMWARE = Path(__file__).resolve().parents[2]

(OK, BAD_CLOSE, BAD_CRC, TIMEOUT, BAD_ARG, TORN, SEEN, GAP, MOVED, SESSION_OVER, NOT_READY,
 STATE, BUSY) = range(13)  # fmt: skip
FRAME_BYTES = 4 * R.CMD_MAX_WORDS + 3

START = CFUNCTYPE(None, POINTER(c_uint8), POINTER(c_uint8), c_uint32, c_int)
FINISH = CFUNCTYPE(c_int, c_uint32)
NOW = CFUNCTYPE(c_uint32)
STOP = CFUNCTYPE(None, c_char_p)


class Transport(Structure):
    _fields_ = [("start", START), ("finish", FINISH), ("now", NOW), ("ticks_per_ms", c_uint32)]


class Config(Structure):
    _fields_ = [
        (name, c_uint32)
        for name in ("read_tries", "frame_base_us", "frame_word_us", "unanswered_limit",
                     "open_timeout_ms", "torn_tries", "set_tries", "uncovered_max")
    ]  # fmt: skip


class Counters(Structure):
    _fields_ = [("rejected", c_uint16), ("overruns", c_uint8), ("underruns", c_uint8),
                ("write_lost", c_uint16)]  # fmt: skip


class Session(Structure):
    _fields_ = [
        *((name, c_uint32) for name in ("number", "n_channels", "n_sums", "n_inputs",
                                        "code_len_max", "build_id", "input_fmt")),
        ("baseline", Counters),
    ]  # fmt: skip


class Dump(Structure):
    _fields_ = [("count", c_uint32), ("sums", c_int32 * 8)]  # ie qe ip qp il ql ipd qpd


class Meas(Structure):
    _fields_ = [(name, c_uint32) for name in ("code_frac", "code_chip", "carr_phase", "dump_cnt")]
    _fields_ += [("sample", c_uint64)]


class SetJob(Structure):
    _fields_ = [
        ("mask", c_uint32), ("out", POINTER(Meas)), ("seq", c_uint32),
        ("state", c_int), ("result", c_int), ("session", c_uint32), ("left", c_uint32),
        ("before", c_uint32), ("rounds", c_uint32), ("staged", Meas * 32),
    ]  # fmt: skip


class SlotCfg(Structure):
    _fields_ = [
        ("input", c_uint8), ("code_len", c_uint32),
        ("code", POINTER(c_uint32)), ("data_code", POINTER(c_uint32)),
        *((name, c_uint32) for name in ("code_step_hi", "carr_step", "code_step", "carr_phase",
                                        "code_frac", "code_chip", "integ")),
    ]  # fmt: skip


class SlotJob(Structure):
    _fields_ = [
        ("k", c_int), ("cfg", POINTER(SlotCfg)),
        ("state", c_int), ("result", c_int), ("session", c_uint32), ("index", c_uint32),
        ("word", c_uint32), ("data", c_int), ("before", Counters),
    ]  # fmt: skip


def check_sizes(lib: ctypes.CDLL, mirrors: dict[str, type]) -> None:
    """The structures here are written by the library: one of another size than the
    library's would be written past its end, or read at the wrong place."""
    for name, mirror in mirrors.items():
        size = c_uint32.in_dll(lib, f"link_host_sizeof_{name}").value
        if size != ctypes.sizeof(mirror):
            raise AssertionError(f"struct {name} is {size} bytes in the library, {ctypes.sizeof(mirror)} here")


def slot_cfg(code, data_code=None, **fields) -> SlotCfg:
    """A slot's configuration; the word arrays are kept alive on the object."""
    cfg = SlotCfg(**fields)
    cfg._code = (c_uint32 * len(code))(*code)
    cfg.code = cfg._code
    if data_code is not None:
        cfg._data = (c_uint32 * len(data_code))(*data_code)
        cfg.data_code = cfg._data
    return cfg


LIBRARIES = {"host-lib": "liblink.so", "host-lib-sanitize": "liblink_san.so", "host-lib-release": "liblink_o2.so"}


def build(target: str = "host-lib") -> Path:
    """The library's path, built by make's `target`. LINK_LIB names a library already built
    (a run of the tests on another build sets it, so that nothing is compiled under a
    sanitizer's preload)."""
    if os.environ.get("LINK_LIB"):
        return Path(os.environ["LINK_LIB"])
    subprocess.run(["make", "-C", str(FIRMWARE), "-s", target], check=True, capture_output=True)
    return FIRMWARE / "build" / LIBRARIES[target]


def load() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(build()))
    words = POINTER(c_uint32)
    lib.link_crc8.argtypes, lib.link_crc8.restype = [c_char_p, c_uint32], c_uint8
    lib.link_crc16.argtypes, lib.link_crc16.restype = [c_uint16, c_char_p, c_uint32], c_uint16
    lib.link_diag_header.argtypes = [POINTER(c_uint8), c_uint8, c_uint16, c_uint32]
    lib.link_diag_header.restype = c_int
    lib.link_diag_raw.argtypes = [c_char_p, POINTER(c_uint8), c_uint32, c_int]
    lib.link_diag_raw.restype = c_int
    lib.link_init.argtypes = [POINTER(Transport), POINTER(c_uint8), c_int, POINTER(Config)]
    lib.link_init.restype = c_int
    for name in ("link_read", "link_diag_read_frame", "link_write"):
        getattr(lib, name).argtypes = [c_uint16, words, c_uint32, c_int]
        getattr(lib, name).restype = c_int
    lib.link_read_failures.restype = c_uint32
    lib.link_counters.argtypes, lib.link_counters.restype = [POINTER(Counters)], c_int
    lib.link_counters_moved.argtypes = [POINTER(Counters), POINTER(Counters)]
    lib.link_counters_moved.restype = c_int
    lib.link_host_set_stop.argtypes, lib.link_host_set_stop.restype = [STOP], None
    lib.link_open.argtypes, lib.link_open.restype = [POINTER(Session)], c_int
    lib.link_session_over.restype = c_int
    lib.link_service_reset.argtypes, lib.link_service_reset.restype = [POINTER(Session)], None
    lib.link_pending.argtypes, lib.link_pending.restype = [POINTER(c_uint32)], c_int
    lib.link_take_dump.argtypes = [c_int, POINTER(Dump), POINTER(c_uint32)]
    lib.link_take_dump.restype = c_int
    lib.link_commit.argtypes, lib.link_commit.restype = [c_int, c_uint32, c_uint32], c_int
    lib.link_check_writes.argtypes = [POINTER(c_uint32), POINTER(c_uint32)]
    lib.link_check_writes.restype = c_int
    lib.link_commit_time.argtypes, lib.link_commit_time.restype = [c_int], c_uint32
    lib.link_set_begin.argtypes, lib.link_set_begin.restype = [POINTER(SetJob), c_uint32, POINTER(Meas)], None
    lib.link_set_step.argtypes, lib.link_set_step.restype = [POINTER(SetJob)], c_int
    lib.link_read_set.argtypes = [c_uint32, POINTER(Meas), POINTER(c_uint32)]
    lib.link_read_set.restype = c_int
    lib.link_slot_begin.argtypes = [POINTER(SlotJob), c_int, POINTER(SlotCfg)]
    lib.link_slot_begin.restype = None
    lib.link_slot_step.argtypes, lib.link_slot_step.restype = [POINTER(SlotJob), c_uint32], c_int
    lib.link_slot_program.argtypes, lib.link_slot_program.restype = [c_int, POINTER(SlotCfg)], c_int
    check_sizes(lib, {"link_set_job": SetJob, "link_slot_job": SlotJob, "link_session": Session,
                      "link_slot_cfg": SlotCfg, "link_config": Config})  # fmt: skip
    return lib


@dataclass
class Frame:
    """One frame as it went out: the header's fields, a write's words, when it ran."""

    write: bool
    head: bytes
    n_bytes: int
    data: bytes = b""  # a write's bytes after the header
    start: int = 0
    end: int = 0
    timeout: int = 0

    @property
    def cmd(self) -> int:
        return self.head[0]

    @property
    def addr(self) -> int:
        return (self.head[1] << 8) | self.head[2]

    @property
    def n(self) -> int:
        return self.head[3] or R.CMD_MAX_WORDS

    @property
    def incr(self) -> bool:
        return bool(self.cmd & R.CMD_INCR)

    @property
    def quad(self) -> bool:
        return bool(self.cmd & R.CMD_QUAD)

    @property
    def words(self) -> list[int]:
        return [int.from_bytes(self.data[i : i + 4], "big") for i in range(0, 4 * self.n, 4)]


@dataclass
class Step:
    """What the far end does with the next frame."""

    kind: str  # reply, no_answer, bad_crc, hang, write, raw
    words: list[int] = field(default_factory=list)
    level: int = 0x00  # the byte lanes at rest give
    damage: tuple[int, int] | None = None  # (byte, bit) of the reply to flip
    duration: int | None = None
    addr: int | None = None  # asserted against the frame when given


SCRIPTS: "weakref.WeakSet[Script]" = weakref.WeakSet()


class Script:
    """The scripted far end. `frame_ticks` is how long a frame takes unless its step says."""

    def __init__(self, frame_ticks: int = 100, clock: int = 0):
        SCRIPTS.add(self)
        self.steps: list[Step] = []
        self.frames: list[Frame] = []
        self.errors: list[str] = []
        self.clock = clock
        self.frame_ticks = frame_ticks
        self.on_start = None  # called with the frame begun, inside the library's call
        self.spin_ticks = 250  # what a call of now() costs a caller that waits by asking
        self._pending: tuple[Frame, Step, object] | None = None
        self._asked = 0  # calls of now() since the last frame

    # ---- the script ----

    def reply(self, words, **kw) -> "Script":
        self.steps.append(Step("reply", list(words), **kw))
        return self

    def no_answer(self, level: int = 0x00, **kw) -> "Script":
        self.steps.append(Step("no_answer", level=level, **kw))
        return self

    def bad_crc(self, words, **kw) -> "Script":
        """The slave's mark of an underrun: the CRC complemented, the closing byte consistent."""
        self.steps.append(Step("bad_crc", list(words), **kw))
        return self

    def hang(self, **kw) -> "Script":
        self.steps.append(Step("hang", **kw))
        return self

    def write(self, **kw) -> "Script":
        self.steps.append(Step("write", **kw))
        return self

    def raw(self, level: int = 0x00, **kw) -> "Script":
        """Any frame, held to nothing (the diagnostics frames are damaged on purpose); a
        read gets the lanes' level back."""
        self.steps.append(Step("raw", level=level, **kw))
        return self

    def done(self) -> None:
        assert not self.errors, "\n".join(self.errors)
        assert not self.steps, f"{len(self.steps)} scripted steps were never reached"

    # ---- what a subclass can replace ----

    def answer(self, f: Frame) -> Step:
        """The step for frame `f`: the script's next."""
        if not self.steps:
            self.errors.append(f"frame {len(self.frames)} beyond the script: {f.head.hex()}")
            return Step("write" if f.write else "no_answer")
        return self.steps.pop(0)

    # ---- the transport's three calls ----

    def _start(self, head, data, n_bytes, write):
        self._asked = 0
        f = Frame(bool(write), bytes(head[:5]), n_bytes, start=self.clock)
        if f.write:
            f.data = bytes(data[:n_bytes])
        self.frames.append(f)
        step = self.answer(f)
        if step.kind != "raw":
            self._check(f)
        if step.addr is not None and step.addr != f.addr:
            self.errors.append(f"frame {len(self.frames) - 1} at {f.addr:#06x}, script says {step.addr:#06x}")
        if (step.kind == "write") != f.write and step.kind not in ("hang", "raw"):
            self.errors.append(f"frame {len(self.frames) - 1} is a {'write' if f.write else 'read'}, "
                               f"the script's step is {step.kind}")  # fmt: skip
        self._pending = (f, step, data)
        if self.on_start:
            self.on_start(f)

    def _check(self, f: Frame) -> None:
        """Hold a frame to the reference code: its header, and a write's every byte."""
        try:
            want = frame.header(f.cmd, f.addr, f.n)
        except ValueError as e:
            self.errors.append(f"header {f.head.hex()}: {e}")
            return
        if f.head != want or f.cmd & R.CMD_SIGNATURE_MASK != R.CMD_SIGNATURE:
            self.errors.append(f"header {f.head.hex()} is not the reference's {want.hex()}")
        elif f.write and f.head + f.data != frame.write_frame(f.cmd, f.addr, f.words):
            self.errors.append(f"write frame at {f.addr:#06x} is not the reference's bytes")
        elif not f.write and f.n_bytes != 4 * f.n + 3:
            self.errors.append(f"read of {f.n} words asks for {f.n_bytes} bytes")

    def _finish(self, timeout):
        f, step, data = self._pending
        f.timeout = timeout
        if step.kind == "hang":
            self.clock += timeout
            f.end = self.clock
            return TIMEOUT
        self.clock += self.frame_ticks if step.duration is None else step.duration
        f.end = self.clock
        if not f.write:
            if step.kind in ("no_answer", "raw"):
                reply = bytes([step.level]) * f.n_bytes
            else:
                if len(step.words) != f.n:
                    self.errors.append(f"read of {f.n} words, the script has {len(step.words)}")
                    step.words = (step.words + [0] * f.n)[: f.n]
                body = b"".join(w.to_bytes(4, "big") for w in step.words)
                reply = body + frame.read_tail(f.head, step.words, step.kind == "bad_crc")
            if step.damage:
                byte, bit = step.damage
                reply = reply[:byte] + bytes([reply[byte] ^ (1 << bit)]) + reply[byte + 1 :]
            ctypes.memmove(data, reply, f.n_bytes)
        return OK

    def _now(self):
        # a caller that asks again and again is waiting: from the third call on, time passes
        self._asked += 1
        if self._asked > 2:
            self.clock += self.spin_ticks
        return self.clock & 0xFFFFFFFF


# an image of ten slots with the data code, as a configuration leaves its registers
IMAGE = {
    R.ID: R.ID_VALUE, R.VERSION: R.VERSION_ALL, R.N_CHANNELS: 10, R.N_SUMS: 8, R.N_INPUTS: 2,
    R.CODE_LEN_MAX: 10230, R.CODE_EPOCHS: 1, R.BUILD_ID: 0x1B859A70,
}  # fmt: skip
# what a soft reset zeroes, of the registers the tests look at
RESET_TO_ZERO = (R.CTRL, R.PLAYBACK_LEN, R.INPUT_FMT, R.LINK_STATUS, R.LINK_STATUS2, R.DUMP_PENDING)


class Registers(Script):
    """A far end with registers: reads answer from `regs`, writes land in it, a soft reset
    zeroes what the core's does. `silent` stops every answer, as an FPGA being configured
    does; `faults` maps a frame's number to the step to play in the place of the answer.

    A slot's code words go where the core puts them: into the memory its write address
    names (`codes`, by slot and address), the address going on by one a word, ten bits
    wide; a word to a register the core does not read back is kept apart (`written`) and
    reads as 0, and one to a register that is only read is dropped. `lose(addr, nth)` loses the nth write frame to an address from now on, whole and
    without a count, as a frame cut in its header is lost; `lost_words` cuts a frame's
    words short by that many, by the frame's number."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.regs: dict[int, int] = dict(IMAGE)
        self.reset_to_zero = RESET_TO_ZERO
        self.silent = False
        self.resets = 0
        self.faults: dict[int, Step] = {}
        self.stuck: set[int] = set()  # registers a write does not change
        self.codes: dict[tuple[int, int], int] = {}
        self.written: dict[int, int] = {}  # the last word to each write-only register
        self._lose: dict[int, int] = {}
        self.lost_words: dict[int, int] = {}

    def lose(self, addr: int, nth: int = 1) -> None:
        self._lose[addr] = nth

    def answer(self, f: Frame) -> Step:
        fault = self.faults.pop(len(self.frames) - 1, None)
        if fault:
            return fault
        if self.steps:  # what a test scripted comes before the registers' own answer
            return self.steps.pop(0)
        if self.silent:
            return Step("raw", level=0x00)
        return self.registers(f)

    def registers(self, f: Frame) -> Step:
        addrs = [f.addr + i if f.incr else f.addr for i in range(f.n)]
        if not f.write:
            return Step("reply", [self.regs.get(a, 0) for a in addrs])
        if f.addr in self._lose:
            self._lose[f.addr] -= 1
            if self._lose[f.addr] == 0:
                del self._lose[f.addr]
                return Step("write")
        landed = len(f.words) - self.lost_words.pop(len(self.frames) - 1, 0)
        for a, w in list(zip(addrs, f.words, strict=True))[:landed]:
            slot, offset = divmod(a - R.ch(0, 0), R.CH_STRIDE)
            if 0 <= slot < R.N_SLOTS and offset == R.CODE_WR_DATA:
                at = self.regs.get(R.ch(slot, R.CODE_WR_ADDR), 0)
                self.codes[slot, at] = w
                self.regs[R.ch(slot, R.CODE_WR_ADDR)] = (at + 1) & 0x3FF
                continue
            if 0 <= slot < R.N_SLOTS and offset in R.CH_WRITE_ONLY:
                self.written[a] = w  # the core does not read these back: nor does this
                continue
            if 0 <= slot < R.N_SLOTS and offset in R.CH_READ_ONLY:
                continue
            if a == R.CTRL and w & R.CTRL_RESET:
                self.resets += 1
                for name in self.reset_to_zero:
                    if name not in self.stuck:
                        self.regs[name] = 0
                for k in range(R.N_SLOTS):  # every channel is disabled
                    if R.ch(k, R.CH_CTRL) not in self.stuck:
                        self.regs.pop(R.ch(k, R.CH_CTRL), None)
            elif a not in self.stuck:
                self.regs[a] = w
        return Step("write")


def status_words(rejected: int = 0, overruns: int = 0, underruns: int = 0, lost: int = 0) -> tuple[int, int]:
    """LINK_STATUS and LINK_STATUS2 for the four counters, each at its true width: a fake
    that could count past a field would test a driver against a core that does not exist."""
    for name, value, width in (("rejected", rejected, 16), ("overruns", overruns, 8),
                               ("underruns", underruns, 8), ("lost", lost, 16)):  # fmt: skip
        if not 0 <= value < 1 << width:
            raise ValueError(f"{name} is a {width}-bit counter, not {value}")
    return (
        rejected | (overruns << R.LINK_STATUS_OVERRUN_SHIFT) | (underruns << R.LINK_STATUS_UNDERRUN_SHIFT),
        lost,
    )


class Link:
    """The library with one script: `link_init` is called here, so each test starts fresh."""

    def __init__(self, script: Script | None = None, quad: bool = False, ticks_per_ms: int = 1000, **config):
        self.lib = load()
        self.script = script or Script()
        self.stops: list[str] = []
        # the callbacks must outlive the calls: kept on the object
        self._stop = STOP(lambda why: self.stops.append(why.decode()))
        self.lib.link_host_set_stop(self._stop)
        self.transport = Transport(
            START(self.script._start), FINISH(self.script._finish), NOW(self.script._now), ticks_per_ms
        )
        self.frame = (c_uint8 * FRAME_BYTES)()
        # the library's own defaults, with what the test changes
        self.config = Config.from_buffer_copy(Config.in_dll(self.lib, "LINK_CONFIG_DEFAULT"))
        for name, value in config.items():
            assert hasattr(self.config, name), name
            setattr(self.config, name, value)
        self.init_status = self.init(quad)

    def init(self, quad: bool = False) -> int:
        """link_init with the object's transport and configuration, as they are now."""
        return self.lib.link_init(byref(self.transport), self.frame, int(quad), byref(self.config))

    @property
    def frames(self) -> list[Frame]:
        return self.script.frames

    def read(self, addr: int, n: int, incr: bool = False, fill: int = 0xA5A5A5A5):
        """(status, words): the caller's buffer starts as `fill`, so an untouched word shows."""
        buf = (c_uint32 * n)(*([fill] * n))
        status = self.lib.link_read(addr, buf, n, int(incr))
        return status, list(buf)

    def write(self, addr: int, words, incr: bool = False) -> int:
        words = list(words)
        return self.lib.link_write(addr, (c_uint32 * len(words))(*words), len(words), int(incr))

    def open(self) -> tuple[int, Session]:
        s = Session()
        return self.lib.link_open(byref(s)), s

    def serve(self) -> Session:
        """Open a session and reset the service for it."""
        status, s = self.open()
        assert status == OK
        self.lib.link_service_reset(byref(s))
        return s

    def pending(self, fill: int = 0xA5A5A5A5) -> tuple[int, int]:
        mask = c_uint32(fill)
        return self.lib.link_pending(byref(mask)), mask.value

    def take_dump(self, k: int, fill: int = 0x77) -> tuple[int, Dump, int]:
        """(status, the dump, the dumps lost before it): untouched fields keep `fill`."""
        d, lost = Dump(fill, (c_int32 * 8)(*([fill] * 8))), c_uint32(fill)
        return self.lib.link_take_dump(k, byref(d), byref(lost)), d, lost.value

    def check_writes(self, fill: int = 0xA5A5A5A5) -> tuple[int, int, int]:
        """(status, the slots whose pair was repeated, the slots that cannot be shown)."""
        repeated, unknown = c_uint32(fill), c_uint32(fill)
        return self.lib.link_check_writes(byref(repeated), byref(unknown)), repeated.value, unknown.value

    UNTOUCHED = (0x5A5A5A5A,) * 4 + (0x5A5A5A5A5A5A5A5A,)
    UNTOUCHED_SEQ = 0x5A5A5A5A

    @staticmethod
    def meas_tuple(m: Meas) -> tuple:
        return (m.code_frac, m.code_chip, m.carr_phase, m.dump_cnt, m.sample)

    def meas_array(self):
        """Room for every slot's measurement, each field a pattern."""
        return (Meas * 32)(*(Meas(*self.UNTOUCHED) for _ in range(32)))

    def read_set(self, mask: int) -> tuple[int, list[tuple], int]:
        """(status, the 32 slots' measurements as tuples, the sequence): what the call left
        alone keeps the pattern."""
        out, seq = self.meas_array(), c_uint32(self.UNTOUCHED_SEQ)
        status = self.lib.link_read_set(mask, out, byref(seq))
        return status, [self.meas_tuple(m) for m in out], seq.value

    def counters(self, fill: int = 0) -> tuple[int, Counters]:
        c = Counters(fill, fill, fill, fill)
        return self.lib.link_counters(byref(c)), c

    # ---- the diagnostics header ----

    def diag_read_frame(self, addr: int, n: int, incr: bool = False, fill: int = 0xA5A5A5A5):
        """One read frame, sent once: (status, words)."""
        buf = (c_uint32 * max(n, 1))(*([fill] * max(n, 1)))
        status = self.lib.link_diag_read_frame(addr, buf, n, int(incr))
        return status, list(buf)[:n]

    def diag_header(self, cmd: int, addr: int, n: int) -> tuple[int, bytes]:
        head = (c_uint8 * 5)()
        return self.lib.link_diag_header(head, cmd, addr, n), bytes(head)

    def diag_raw(self, head: bytes, data: bytes | int, write: bool) -> tuple[int, bytes]:
        """A frame as its bytes: `data` is a write's bytes, or the number a read samples.
        (status, the bytes a read sampled)."""
        n = len(data) if write else data
        buf = (c_uint8 * max(n, 1))(*(data if write else b""))
        status = self.lib.link_diag_raw(head, buf, n, int(write))
        return status, b"" if write else bytes(buf)[:n]

    def read_failures(self) -> int:
        return self.lib.link_read_failures()
