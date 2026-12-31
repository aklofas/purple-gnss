"""The service pass under test: the library's structures, a far end whose slots hold dumps,
and what a program gives the pass (a handler, the line's hooks, a queue of requests). And
the service program itself on the host without a link, for the tests of what it does with
a dump: `Program`."""

import ctypes
import os
import sys
from ctypes import (
    CFUNCTYPE,
    POINTER,
    Structure,
    addressof,
    byref,
    c_char_p,
    c_int,
    c_uint16,
    c_uint32,
    c_uint64,
    c_void_p,
)  # fmt: skip
from pathlib import Path
from typing import ClassVar

from fpgamodel import regmap as R
from hostcc import host_cc
from linklib import (
    FIRMWARE,
    OK,
    Dump,
    Frame,
    Link,
    Meas,
    Registers,
    Session,
    SetJob,
    SlotJob,
    Step,
    check_sizes,
    slot_cfg,
)

DUMP_FN = CFUNCTYPE(
    None, c_void_p, c_int, POINTER(Dump), c_uint32, POINTER(c_uint32), POINTER(c_uint32), POINTER(c_uint32)
)
VERDICT_FN = CFUNCTYPE(None, c_void_p, c_int, c_uint32, c_int, c_uint32)
LEVEL_FN = CFUNCTYPE(c_int)
CAPTURE_FN = CFUNCTYPE(c_int, POINTER(c_uint32))
NEXT_FN = CFUNCTYPE(c_void_p, c_void_p)
DONE_FN = CFUNCTYPE(None, c_void_p, c_void_p, c_int)

REQ_SET, REQ_READ, REQ_WRITE, REQ_SLOT = range(4)


class Handler(Structure):
    _fields_ = [("ctx", c_void_p), ("dump", DUMP_FN), ("verdict", VERDICT_FN)]


class Request(Structure):
    _fields_ = [
        ("kind", c_int), ("addr", c_uint16), ("words", POINTER(c_uint32)), ("n", c_uint32),
        ("incr", c_int), ("set", SetJob), ("slot", SlotJob),
        ("done", c_uint32), ("wrote", c_int), ("status", c_int),
    ]  # fmt: skip


class ServiceCfg(Structure):
    _fields_ = [
        ("slots", c_uint32), ("handler", Handler),
        ("margin_samples", c_uint32), ("margin_ticks", c_uint32), ("margin_ppm", c_uint32),
        ("check_period", c_uint32), ("pass_max", c_uint32), ("request_words_max", c_uint32),
        ("irq_level", LEVEL_FN), ("irq_capture", CAPTURE_FN),
        ("next_request", NEXT_FN), ("request_done", DONE_FN), ("request_ctx", c_void_p),
    ]  # fmt: skip


class Counts(Structure):
    _fields_ = [(name, c_uint32) for name in ("overloads", "repeats", "torn", "seen", "frames")]


BURST = {R.ch(k, R.DUMP_BURST): k for k in range(R.N_SLOTS)}
ACK = {R.dump_ack(k): k for k in range(R.N_SLOTS)}
PAIR = {R.ch(k, R.CARR_STEP): k for k in range(R.N_SLOTS)}


class Core(Registers):
    """A far end whose slots hold dumps as the core's do: a dump lands when the test says
    or on a slot's period of the fake clock, replaces the one held and sets the slot's
    pending bit; an acknowledgment clears the bit when it names the count held; the line is
    the OR of the bits, and `rise` is when it last rose, to be read once as a timer's capture
    is."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.count: dict[int, int] = {}
        self.pending: set[int] = set()
        self.every: dict[int, list[int]] = {}  # slot -> [period, next landing]
        self.rise: int | None = None
        self.rise_unread = False  # a capture is given once
        self.line_stuck = False  # the line does not reach the capture pin
        self.torn: dict[int, int] = {}  # slot -> bursts still to answer with a wrong tail
        self.acks: list[tuple[int, int]] = []
        self.commits: list[tuple[int, list[int]]] = []

    def land(self, k: int, at: int | None = None, n: int = 1) -> None:
        if not self.pending and not self.line_stuck:
            self.rise = self.clock if at is None else at
            self.rise_unread = True
        self.count[k] = (self.count.get(k, 0) + n) & 0xFFFFFFFF
        self.pending.add(k)

    def run(self) -> None:
        """The landings due by now, in their order."""
        while True:
            due = [(nxt, k) for k, (_, nxt) in self.every.items() if nxt <= self.clock]
            if not due:
                return
            nxt, k = min(due)
            self.land(k, nxt)
            self.every[k][1] += self.every[k][0]

    @staticmethod
    def sums(k: int, count: int) -> list[int]:
        return [((k + 1) << 20) + ((count & 0xFFFF) << 4) + i for i in range(8)]

    def registers(self, f: Frame) -> Step:
        self.run()
        if not f.write and f.addr == R.DUMP_PENDING:
            return Step("reply", [sum(1 << k for k in self.pending)])
        if not f.write and f.incr and f.addr in BURST:
            k = BURST[f.addr]
            count = self.count.get(k, 0)
            tail = R.dump_tail_word(k, count)
            if self.torn.get(k):
                self.torn[k] -= 1
                tail ^= 1
            return Step("reply", [count, *self.sums(k, count)[: self.regs[R.N_SUMS]], tail])
        if f.write and f.addr in ACK:
            k = ACK[f.addr]
            self.acks.append((k, f.words[0]))
            if f.words[0] == self.count.get(k):
                self.pending.discard(k)
            return Step("write")
        if f.write and f.incr and f.addr in PAIR and f.n == 2:
            self.commits.append((PAIR[f.addr], f.words))
        return super().registers(f)

    def tags(self, start: int = 0) -> list[str]:
        """The frames from `start` on by what they are: P a pending read, B2 slot 2's burst,
        A2 its acknowledgment, C2 its step pair, S the two counter reads, and R or W with the
        address and the word count for the rest."""
        out = []
        for f in self.frames[start:]:
            if not f.write and f.addr == R.DUMP_PENDING:
                out.append("P")
            elif not f.write and f.addr in BURST:
                out.append(f"B{BURST[f.addr]}")
            elif f.write and f.addr in ACK:
                out.append(f"A{ACK[f.addr]}")
            elif f.write and f.addr in PAIR and f.n == 2:
                out.append(f"C{PAIR[f.addr]}")
            elif not f.write and f.addr == R.LINK_STATUS:
                out.append("S")
            elif not f.write and f.addr == R.LINK_STATUS2:
                continue
            else:
                out.append(f"{'W' if f.write else 'R'}{f.addr:04X}x{f.n}")
        return out


class Service:
    """The pass with a program's side in Python: `dumps` are what the handler was handed,
    `verdicts` what it was told, `finished` the requests reported done with their status;
    `init_status` is what link_service_init returned."""

    def __init__(self, link: Link, slots: int, *, ratio: float | None = 2.0, irq: bool = False,
                 steps=None, margin=(12, 4, 50), check_period: int = 1000, request_words_max: int = 64,
                 period0: int | None = 1000, pass_max: int = 0):  # fmt: skip
        self.link, self.core, self.lib = link, link.script, link.lib
        self.dumps: list[tuple] = []  # (slot, count, sums, lost)
        self.verdicts: list[tuple] = []  # (slot, count, in time, latency)
        self.finished: list[tuple] = []  # (request, status)
        self.queue: list[Request] = []
        self._taken: dict[int, Request] = {}
        self.steps = steps or (lambda k, count: (0x1000 + k, 0x2000 + count, 1000))
        self.calls = {"level": 0, "capture": 0}
        lib = self.lib
        lib.link_service_init.argtypes, lib.link_service_init.restype = [POINTER(ServiceCfg), c_void_p], c_int
        lib.link_service_set_ratio.argtypes, lib.link_service_set_ratio.restype = [c_uint64], None
        lib.link_service_pass.restype = c_int
        lib.link_service_counts.restype = POINTER(Counts)
        check_sizes(lib, {"link_request": Request, "link_service_cfg": ServiceCfg})
        self.session = link.serve()
        self.cfg = ServiceCfg(
            slots, Handler(None, DUMP_FN(self._dump), VERDICT_FN(self._verdict)), *margin,
            check_period, pass_max, request_words_max,
            LEVEL_FN(self._level) if irq else LEVEL_FN(), CAPTURE_FN(self._capture) if irq else CAPTURE_FN(),
            NEXT_FN(self._next), DONE_FN(self._done), None,
        )  # fmt: skip
        self.init_status = lib.link_service_init(byref(self.cfg), byref(self.session))
        if ratio:
            lib.link_service_set_ratio(int(ratio * 2**32))
        # the slots are programmed as a program does it, with steps of `period0` samples a
        # code period; None leaves them as they are, which no program does
        for k in range(R.N_SLOTS) if period0 else ():
            if slots >> k & 1:
                cfg = slot_cfg([0, 0], code_len=CODE_LEN, integ=1, **steps_of_period(period0))
                assert lib.link_slot_program(k, byref(cfg)) == OK
        self.core.commits.clear()

    def run(self) -> int:
        return self.lib.link_service_pass()

    @property
    def counts(self) -> dict[str, int]:
        c = self.lib.link_service_counts().contents
        return {name: getattr(c, name) for name, _ in Counts._fields_}

    def _dump(self, _ctx, k, d, lost, carr, code, period):
        self.dumps.append((k, d.contents.count, list(d.contents.sums), lost))
        carr[0], code[0], period[0] = self.steps(k, d.contents.count)

    def _verdict(self, _ctx, k, count, in_time, latency):
        self.verdicts.append((k, count, in_time, latency))

    def _level(self):
        self.calls["level"] += 1
        self.core.run()
        return int(bool(self.core.pending))

    def _capture(self, t):
        self.calls["capture"] += 1
        self.core.run()
        if not self.core.rise_unread:
            return 0
        self.core.rise_unread = False
        t[0] = self.core.rise & 0xFFFFFFFF
        return 1

    def _next(self, _ctx):
        if not self.queue:
            return None
        r = self.queue.pop(0)
        self._taken[addressof(r)] = r
        return addressof(r)

    def _done(self, _ctx, r, status):
        self.finished.append((self._taken[r], status))  # kept: a second report must show

    # ---- requests, as a requester fills them ----

    def read(self, addr: int, n: int, incr: bool = False) -> Request:
        r = Request(kind=REQ_READ, addr=addr, n=n, incr=int(incr))
        r.buffer = (c_uint32 * n)(*([0xA5A5A5A5] * n))
        r.words = r.buffer
        self.queue.append(r)
        return r

    def write(self, addr: int, words: list[int], incr: bool = False) -> Request:
        r = Request(kind=REQ_WRITE, addr=addr, n=len(words), incr=int(incr))
        r.buffer = (c_uint32 * len(words))(*words)
        r.words = r.buffer
        self.queue.append(r)
        return r

    def set(self, mask: int) -> Request:
        r = Request(kind=REQ_SET)
        r.out = (Meas * 32)()
        self.lib.link_set_begin(byref(r.set), mask, r.out)
        self.queue.append(r)
        return r

    def slot(self, k: int, cfg) -> Request:
        r = Request(kind=REQ_SLOT)
        r.cfg = cfg
        self.lib.link_slot_begin(byref(r.slot), k, byref(cfg))
        self.queue.append(r)
        return r


CODE_LEN = 64


def steps_of_period(period: int) -> dict[str, int]:
    """The code step words of a slot of CODE_LEN chips whose code period is `period`
    samples and a fraction: the step is in chips per sample times 2^34."""
    step = -(-(CODE_LEN << 34) // (period + 1)) + 1
    assert (CODE_LEN << 34) // step == period and step < 1 << 34, period
    return {"code_step": step & 0xFFFFFFFF, "code_step_hi": step >> 32}


def allowed(period: int, ratio: float = 2.0, margin=(12, 4, 50)) -> int:
    """The ticks a commit may finish after the evidence and be shown in time: the ticks of
    the period less a sample and the margin's samples, less the margin's ticks, less its
    parts per million of that."""
    ticks = ((period - 1 - margin[0]) * int(ratio * 2**32)) >> 32
    ticks -= margin[1]
    return ticks - -(-ticks * margin[2] // 10**6)



TARGET = FIRMWARE / "targets" / "nucleo-h723zg"
SECOND = 1_000_000  # ticks of the host's clock in a second of the program
SECONDS = 6  # of a run of the program on the host
# the sanitizers' run builds the program under them as well: an index past the slots or
# past an excerpt's array stops that run
SANITIZE = bool(os.environ.get("HOST_SANITIZE"))


def excerpts() -> list:
    """The streams of the loops' excerpts as the generator reads them: (header, records)
    of each, in the excerpts' order."""
    import gen_excerpt
    from fpgamodel import stream

    record = Path(os.environ["PYRX_CAPTURES"]) / "loops" / "record"
    return [stream.read(record / f"{name}.stream") for name in gen_excerpt.STREAMS]


def excerpt_session(hz: int, dumps: int | None = None, tracks=None) -> tuple:
    """What the generator makes the observation chain's excerpt from: the session's
    header, its latch sets and the tracks' streams by name."""
    import gen_session
    from fpgamodel import session, stream

    record = Path(os.environ["PYRX_CAPTURES"]) / "loops" / "record"
    header, sets = session.read(record / "sessions" / "parked-100ms.session")
    header, sets = gen_session.excerpt(header, sets, hz, dumps, tracks or gen_session.TRACKS)
    return header, sets, {name: stream.read(record / f"{name}.stream") for name, _ in header.tracks}


class Program:
    """The service program on the host without a link (`service_host.c` stands in for the
    board and for the link): its slots and, with the loops, its excerpts are generated into
    `directory` and the program is built there as a library. The setup's requests are
    answered at once; the test then hands the program dumps and verdicts as the pass
    would, lets a second end and reads what the program printed.

    The slots are two with a short code and one with a long code, so that with the loops
    slot 0 runs the L1 C/A excerpt, slot 1 the L5 one and slot 2 the E5a one. `damage`
    is given the excerpts' streams (`excerpts`) and returns the ones the program is built
    with instead. The clock moves `step` ticks each time the program reads it.

    With `obs`, observations a second, the program has ten slots and runs the observation
    chain on the session excerpt of `obs_tracks`, cut at `obs_dumps` (the generator's own
    when None); `obs_damage` is given the excerpt's session (the three of
    `excerpt_session`) and returns the one the program is built with instead.
    With `set_read` the program asks for the latch sets as well. With `edge`, the ticks
    between two edges of the event input, the program measures the clocks' ratio from the
    core's stamps, which `stamps` answers: an edge a stamp read and `sample_hz` samples a
    second of the host's clock.

    `slots` are other arguments for the slots' generator, `defines` more of the
    compiler's, and `setup` is the status the program's setup is to return: a program
    whose setup was refused has printed its lines (`first`) and is given nothing more.

    A directory is one build: the program is built the first time the directory is named,
    and naming it again with other options is refused (a function that damages is the
    same option only when it is the same function)."""

    SLOTS = ("--short", "2", "--long", "1", "--short-len", "64", "--long-len", "128")
    TEN = ("--short", "5", "--long", "5", "--short-len", "64", "--long-len", "128")
    BUILT: ClassVar[dict[Path, tuple]] = {}  # the options each directory's program was built with

    def __init__(self, directory: Path, *, loops: int = 1, excerpt_dumps: int = 40, seconds: int = SECONDS,
                 period: int = 2000, damage=None, step: int = 3, obs: int = 0, obs_dumps: int | None = None,
                 obs_tracks=None, obs_damage=None, set_read: int = 0, edge: int = 0,
                 sample_hz: int = 0, slots=None, defines=(), setup: int = 0):  # fmt: skip
        sys.path.insert(0, str(FIRMWARE / "tools"))
        import gen_excerpt
        import gen_service
        import gen_session

        self.directory, self.obs = directory, obs
        library = directory / "libservice.so"
        options = (loops, excerpt_dumps, seconds, period, damage, obs, obs_dumps, obs_tracks, obs_damage, set_read,
                   edge, sample_hz, slots, defines)  # fmt: skip
        if self.BUILT.setdefault(directory, options) != options:
            raise ValueError(f"{directory.name} is a program built with other options")
        if not library.exists():
            directory.mkdir(parents=True, exist_ok=True)
            gen_service.BUILD = directory
            gen_service.main([str(period), *(slots or (self.TEN if obs else self.SLOTS))])
            sources = [TARGET / "service.c", FIRMWARE / "tests" / "host" / "service_host.c",
                       FIRMWARE / "link" / "clock_ratio.c"]  # fmt: skip
            if loops:
                gen_excerpt.BUILD = directory
                gen_excerpt.main([str(excerpt_dumps)])
                if damage:
                    (directory / "excerpt.h").write_text(gen_excerpt.header(excerpt_dumps, damage(excerpts())))
                sources += [TARGET / "service_loops.c", FIRMWARE / "core" / "loop.c"]
            if obs:
                record = Path(os.environ["PYRX_CAPTURES"]) / "loops" / "record" / "sessions"
                gen_session.BUILD = directory
                gen_session.generate(record / "parked-100ms.session", obs, obs_dumps, obs_tracks or gen_session.TRACKS)
                if obs_damage:
                    text, _ = gen_session.header_text(*obs_damage(*excerpt_session(obs, obs_dumps, obs_tracks)))
                    (directory / "session.h").write_text(text)
                core = sorted((FIRMWARE / "core").glob("*.c"))
                sources += [TARGET / "service_obs.c", *(c for c in core if c not in sources)]
            host_cc(
                "-fPIC", "-shared",
                f"-DSERVICE_LOOPS={loops}", f"-DSERVICE_SECONDS={seconds}", f"-DSERVICE_OBS={int(bool(obs))}",
                f"-DSERVICE_SET_READ={set_read}", *([f"-DSERVICE_SAMPLE_HZ={sample_hz}"] if sample_hz else []),
                *defines,
                f"-I{TARGET}", f"-I{FIRMWARE / 'link'}", f"-I{FIRMWARE / 'core'}", f"-I{directory}",
                "-o", library, *sources, "-lm",
                sanitize=SANITIZE,
            )  # fmt: skip
        self.lib = lib = ctypes.CDLL(str(library))
        for name, mirror in (("link_service_cfg", ServiceCfg), ("link_session", Session)):
            assert c_uint32.in_dll(lib, f"service_host_sizeof_{name}").value == ctypes.sizeof(mirror), name
        lib.service_setup.argtypes, lib.service_setup.restype = [c_void_p, c_void_p, c_void_p, c_uint32], c_int
        lib.service_host_cfg.restype = POINTER(ServiceCfg)
        lib.service_host_console.restype = c_char_p
        lib.service_host_capture.argtypes, lib.service_host_capture.restype = [POINTER(c_uint32)], c_void_p
        lib.service_host_dumps.argtypes = [c_uint32] * 4
        lib.service_host_frame_room.argtypes = [c_uint32]
        lib.service_host_clock.argtypes = lib.service_host_advance.argtypes = [c_uint32]
        lib.service_second.restype = lib.service_traffic_waiting.restype = c_int
        lib.service_host_ratio.restype = c_uint64
        lib.service_host_waits.argtypes = [c_int, c_uint32]
        lib.service_host_clock(step)
        lib.service_host_console()
        lib.service_host_frame_room(1 << 18)
        # an image with room for the slots; the setup of a library loaded before starts afresh
        session = Session(number=1, n_channels=10, n_sums=8, n_inputs=2, code_len_max=10230, build_id=0x1234)
        self.stamp, self.stamp_status = [0, 0, edge * sample_hz // SECOND], OK
        assert lib.service_setup(byref(session), None, None, edge) == setup
        if setup:
            self.first = self.console()
            return
        self.cfg = lib.service_host_cfg().contents
        # the ratio's stamps come an edge apart: the clock is moved to the next one
        while self.stamps() or (edge and lib.service_traffic_waiting()):
            lib.service_host_advance(edge)
        self.first = self.console()

    def stamps(self) -> int:
        """Answer the requests the program has now, the setup's and the stamps of the event
        input: how many. A stamp is of the edge after the one read before, and its reads
        end with `stamp_status`."""
        cfg, n = self.cfg, 0
        while request := cfg.next_request(cfg.request_ctx):
            r, n = ctypes.cast(request, POINTER(Request)).contents, n + 1
            if r.kind != REQ_READ or r.addr != R.EVT_SEQ:
                if r.kind == REQ_SET:
                    r.set.seq = 0  # no strobe yet, whatever a test before left in the job
                cfg.request_done(cfg.request_ctx, request, OK)
                continue
            if r.n == 3:  # the event's number and its sample count; then the number again
                self.stamp[0] += 1
                self.stamp[1] += self.stamp[2]
                r.words[0], r.words[1], r.words[2] = self.stamp[0], self.stamp[1] & 0xFFFFFFFF, self.stamp[1] >> 32
            else:
                r.words[0] = self.stamp[0]
            cfg.request_done(cfg.request_ctx, request, self.stamp_status)
        return n

    def console(self) -> list[str]:
        """The lines the program printed since the last call; with the chain, its records
        since then are `records`."""
        if not self.obs:
            return self.lib.service_host_console().decode().splitlines()
        from fpgamodel import obslog

        frames, text, dropped = obslog.split(self.capture())
        assert not dropped, dropped
        self.records = [obslog.frame(kind, payload) for _, kind, payload in frames]
        return text.decode().splitlines()

    def capture(self) -> bytes:
        """The console's bytes since the last call."""
        n = c_uint32()
        at = self.lib.service_host_capture(byref(n))
        return ctypes.string_at(at, n.value)

    def dumps(self, first: int, n: int, strobe_every: int = 0, slots: int = 0x3FF) -> None:
        """Hand the program n dumps of every slot of the mask, from count `first` on; with
        the chain a strobe after every `strobe_every` counts, and its work done at once."""
        self.lib.service_host_dumps(slots, first, n, strobe_every)

    def dump(self, k: int, count: int, lost: int = 0, sums=None) -> tuple[int, int, int]:
        """Hand the program slot k's dump `count` as the pass does, with the dumps lost
        before it: the step pair and the period in samples it gives back."""
        carr, code, period = c_uint32(), c_uint32(), c_uint32()
        d = Dump(count, (ctypes.c_int32 * 8)(*(sums or Core.sums(k, count))))
        self.cfg.handler.dump(self.cfg.handler.ctx, k, byref(d), lost, byref(carr), byref(code), byref(period))
        return carr.value, code.value, period.value

    def verdict(self, k: int, count: int, in_time: bool, latency: int = 10) -> None:
        self.cfg.handler.verdict(self.cfg.handler.ctx, k, count, int(in_time), latency)

    def second(self) -> list[str]:
        """Let a second of the program end: the lines it prints for it."""
        self.lib.service_host_advance(SECOND)
        assert self.lib.service_second() == 1
        self.lib.service_print()
        return self.console()
