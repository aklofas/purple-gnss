"""Sessions: the tracks of one recording run together under one receiver clock.

A session's file holds what the measurement strobes latched of every track's channel, set
by set, and names the streams the tracks' dumps are in. With the streams, and with the
data sets of a store that does not start empty (the header says only that there are
some: they are `run`'s own argument), it is everything a receiver's processor is given:
`run` takes them the way firmware does, each track's
records in dump order through the decode (`fpgamodel.nav`), the store, the count of the
carrier's turns and the slot rules, and each latch set through the receiver
(`fpgamodel.obs`), and returns what the receiver logs.

The strobes of a session run free until the clock is set: one every `free_step` samples
from `free_first`. The strobe at which the clock is set is the last of those; from it on a
strobe falls on every sample at which the clock reads a multiple of the grid. A session's
header holds that clock, so that a second run of the tracks latches on the same samples.

`from_tracks` is the second driver of the same rules: it reads the marks of every dump off
a track of `pyrx` (the hold of the integrator, the lock value at each window's close, the
phase error and the coast of each coherent sum, the prompts) and samples the track at a
strobe as `pyrx` samples it, so that what the rules give on `pyrx`'s tracks can be laid
beside what `pyrx`'s own observation builder gives of them.

A session file: a header, one entry a track (its name and the SHA-256 digest of its
stream), the latch sets, and four bytes of CRC-32 over all of it. A latch set: the
strobe's sequence (32 bits) and sample count (48 bits) as the core counts them and, per
track, a present flag and the four latched words (carrier phase, code fraction, quarter
chip, dump count).
"""

import zlib
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
from pyrx.observables import _Segment, code_starts
from pyrx.signalspec import SIGNALS

from fpgamodel import obslog, regmap, stream
from fpgamodel.channel import Measurement, nco_step
from fpgamodel.fix import FixState, solve
from fpgamodel.loop import (
    ENDED_NO,
    EV_COAST,
    EV_SUM,
    EV_SYNC,
    EV_WINDOW,
    N_CN0,
    N_COH,
    StepResult,
)
from fpgamodel.nav import Decoder
from fpgamodel.obs import (
    Clock,
    EpochRecord,
    Extender,
    Receiver,
    Sampled,
    Turns,
    code_time,
    code_units,
)
from fpgamodel.obslog import REC_BLOCK, REC_EPOCH, REC_EVENT, REC_FIX
from fpgamodel.store import DataSet, Store

MAGIC = b"PGSN"
VERSION = 1
WINDOW_DUMPS = N_CN0  # a lock window of `pyrx`'s loops, counted from a track's first dump
SUM_DUMPS = N_COH  # a pilot's coherent sum


HEADER = np.dtype(
    [
        ("magic", "S4"),
        ("version", "<u4"),
        ("set", "S16"),
        ("grid_ms", "<u4"),
        ("warm", "u1"),
        ("pad", "V3"),
        ("fs_num", "<u8"),
        ("fs_den", "<u8"),
        ("clock_ms", "<u4"),
        ("tracks", "<u4"),
        ("clock_sample", "<u8"),
        ("free_first", "<u8"),
        ("free_step", "<u8"),
        ("sets", "<u8"),
    ]
)
TRACK = np.dtype([("name", "S24"), ("digest", "V32")])
# the header's values, as its fields and as `Header`'s
_VALUES = (
    "grid_ms", "warm", "fs_num", "fs_den", "clock_ms", "clock_sample", "free_first", "free_step"
)  # fmt: skip


def set_dtype(tracks: int) -> np.dtype:
    """A latch set of a session with that many tracks."""
    return np.dtype(
        [
            ("seq", "<u4"),
            ("pad", "V4"),
            ("sample", "<u8"),
            ("present", "u1", (tracks,)),
            ("words", "<u4", (tracks, 4)),
        ]
    )


@dataclass(frozen=True)
class Header:
    """A session: the set and the grid in ms, whether its store starts loaded, the sample
    rate as a ratio, the clock (`clock_ms` of the week at the sample count `clock_sample`),
    the free strobes, and the tracks as (name, digest of its stream in hexadecimal). A
    track's slot is its place in `tracks`."""

    set_name: str
    grid_ms: int
    warm: bool
    fs_num: int
    fs_den: int
    clock_ms: int
    clock_sample: int
    free_first: int
    free_step: int
    tracks: tuple[tuple[str, str], ...]

    @property
    def clock(self) -> Clock:
        return Clock(self.clock_ms, self.clock_sample, self.fs_num, self.fs_den)


@dataclass(frozen=True)
class LatchSet:
    """What one strobe latched: its sequence and sample count as the core counts them,
    and the channel state of every slot the set holds (a `Measurement`'s `sample` is not
    kept in a file and reads 0)."""

    seq: int
    sample: int
    slots: dict[int, Measurement]


def parse(name: str) -> tuple[str, int]:
    """(Signal, PRN) of a track's name, `<set>-<signal>-<PRN>`."""
    _, signal, prn = name.rsplit("-", 2)
    return signal, int(prn)


def slots(header: Header) -> tuple[dict[int, tuple[str, int]], dict[int, int]]:
    """The slots of a session and, of each GPS L5 slot, the L1 C/A slot of its satellite."""
    by_slot = {slot: parse(name) for slot, (name, _) in enumerate(header.tracks)}
    l1 = {prn: slot for slot, (signal, prn) in by_slot.items() if signal == "L1CA"}
    partners = {
        slot: l1[prn]
        for slot, (signal, prn) in by_slot.items()
        if SIGNALS[signal].time_source == "l1" and prn in l1
    }
    return by_slot, partners


def strobes(header: Header, end: int) -> list[int]:
    """The sample counts of a session's strobes before `end`: the free ones to the clock's
    sample, then those on the clock's grid."""
    if (header.clock_sample - header.free_first) % header.free_step:
        raise ValueError("the clock's sample is none of the free strobes")
    out = list(range(header.free_first, min(header.clock_sample, end - 1) + 1, header.free_step))
    clock = header.clock
    whole, part = divmod(header.grid_ms * header.fs_num, 1000 * header.fs_den)
    if part:
        raise ValueError(f"a grid of {header.grid_ms} ms is no whole number of samples")
    ms = (header.clock_ms // header.grid_ms + 1) * header.grid_ms
    first = header.clock_sample + (ms - header.clock_ms) * whole // header.grid_ms
    if clock.at(first) != (ms, 0):
        raise ValueError(
            f"the clock reads no multiple of {header.grid_ms} ms on a sample: "
            f"{header.fs_num}/{header.fs_den} Hz has no whole number of samples in a millisecond"
        )
    return out + list(range(first, end, whole))


# The file


def write(path, header: Header, sets: list[LatchSet]) -> None:
    """Write a session to `path`."""
    name = header.set_name.encode()
    if not 0 < len(name) <= 16 or any(not 0 < len(n.encode()) <= 24 for n, _ in header.tracks):
        raise ValueError("a name does not fit the header")
    digests = [bytes.fromhex(d) for _, d in header.tracks]
    if any(len(d) != 32 for d in digests):
        raise ValueError("a track's digest is no SHA-256 digest")
    h = np.zeros((), dtype=HEADER)
    h["magic"], h["version"], h["set"] = MAGIC, VERSION, name
    for field in _VALUES:
        value = int(getattr(header, field))
        if not 0 <= value <= np.iinfo(HEADER[field]).max:
            raise ValueError(f"{field} {value} does not fit the header")
        h[field] = value
    h["tracks"], h["sets"] = len(header.tracks), len(sets)
    tracks = np.zeros(len(header.tracks), dtype=TRACK)
    tracks["name"] = [n.encode() for n, _ in header.tracks]
    tracks["digest"] = np.array(digests, dtype="V32")
    rows = np.zeros(len(sets), dtype=set_dtype(len(header.tracks)))
    for row, s in zip(rows, sets, strict=True):
        if not (0 <= s.seq < 2**32 and 0 <= s.sample < 2**48):
            raise ValueError(f"set {s.seq} at sample {s.sample}: not as the core counts them")
        row["seq"], row["sample"] = s.seq, s.sample
        for slot, m in s.slots.items():
            words = (m.carr_phase, m.code_frac, m.chip_q, m.epoch % 2**32)
            if not 0 <= slot < len(header.tracks) or any(not 0 <= w < 2**32 for w in words):
                raise ValueError(f"set {s.seq}: slot {slot} does not fit the session")
            row["present"][slot] = 1
            row["words"][slot] = words
    data = h.tobytes() + tracks.tobytes() + rows.tobytes()
    Path(path).write_bytes(data + zlib.crc32(data).to_bytes(4, "little"))


def read(path) -> tuple[Header, list[LatchSet]]:
    """The header and the latch sets of the session at `path`; ValueError, with the file's
    name and the reason, for a file that is not a whole session of this version."""
    data = Path(path).read_bytes()
    if data[:4] != MAGIC:
        raise ValueError(f"{path}: not a session file")
    if len(data) < HEADER.itemsize + 4:
        raise ValueError(f"{path}: length {len(data)} bytes, shorter than a header: cut short")
    h = np.frombuffer(data, dtype=HEADER, count=1)[0]
    if int(h["version"]) != VERSION:
        raise ValueError(f"{path}: version {int(h['version'])}, this reader takes {VERSION}")
    n_tracks, n_sets = int(h["tracks"]), int(h["sets"])
    at = HEADER.itemsize + n_tracks * TRACK.itemsize
    # a set's size by its fields: no layout is made of a count that may be damaged
    whole = at + n_sets * (16 + 17 * n_tracks) + 4
    if len(data) != whole:
        raise ValueError(
            f"{path}: length {len(data)} bytes where the header's {n_tracks} tracks and "
            f"{n_sets} sets make {whole}: cut short or not whole"
        )
    if zlib.crc32(data[:-4]).to_bytes(4, "little") != data[-4:]:
        raise ValueError(f"{path}: the CRC does not fit the content: damaged")
    dtype = set_dtype(n_tracks)
    tracks = np.frombuffer(data, dtype=TRACK, count=n_tracks, offset=HEADER.itemsize)
    for field in ("grid_ms", "fs_num", "fs_den", "free_step"):
        if int(h[field]) == 0:
            raise ValueError(f"{path}: a {field} of 0")
    try:
        names = [t["name"].decode() for t in tracks]
        header = Header(
            set_name=h["set"].decode(),
            grid_ms=int(h["grid_ms"]),
            warm=bool(h["warm"]),
            fs_num=int(h["fs_num"]),
            fs_den=int(h["fs_den"]),
            clock_ms=int(h["clock_ms"]),
            clock_sample=int(h["clock_sample"]),
            free_first=int(h["free_first"]),
            free_step=int(h["free_step"]),
            tracks=tuple((n, bytes(t["digest"]).hex()) for n, t in zip(names, tracks, strict=True)),
        )
    except UnicodeDecodeError as e:
        raise ValueError(f"{path}: a name is not UTF-8") from e
    for name in names:
        try:
            known = parse(name)[0] in SIGNALS
        except ValueError:
            known = False
        if not known:
            raise ValueError(f"{path}: {name!r} names no track (<set>-<signal>-<PRN>)")
    sets = []
    for row in np.frombuffer(data, dtype=dtype, count=n_sets, offset=at):
        words = row["words"].tolist()
        held = {
            slot: Measurement(*words[slot], 0) for slot in np.flatnonzero(row["present"]).tolist()
        }
        sets.append(LatchSet(int(row["seq"]), int(row["sample"]), held))
    return header, sets


# The firmware's route


class _Track:
    """One slot's records, fed in dump order."""

    def __init__(self, slot: int, header: stream.Header, records: np.ndarray):
        self.slot, self.signal, self.prn = slot, header.signal, header.prn
        self.records, self.at = records, 0
        self.last = -1  # the dump of the last record fed
        self.skip = int(header.skip_first)  # a first record that is no whole dump
        self.decoder = None if SIGNALS[header.signal].pilot else Decoder(header.prn)
        ratio = Fraction(header.f_if) / Fraction(header.fs)
        carr0 = nco_step(header.f_if + header.doppler0, header.fs)
        self.turns = Turns(carr0, ratio.numerator, ratio.denominator)
        self.count = Extender(32)
        self.units = code_units(header.signal)


def run(
    header: Header,
    sets: list[LatchSet],
    streams: dict[str, tuple[stream.Header, np.ndarray]],
    warm: tuple[DataSet, ...] = (),
) -> list[tuple[int, object]]:
    """A session as a receiver's processor goes through it. Before each latch set every
    slot the set holds, slots ascending, is given its records up to the dump under way at
    the strobe; where that dump was lost, up to the next record, whose result serves it.
    The records of the log, in order, as (kind, content): `REC_BLOCK` with (slot, the
    block) as the decode gives each, `REC_EVENT` with (code, slot or -1), `REC_EPOCH`
    with the epoch, and after each epoch `REC_FIX` with its fix.

    A slot is given records only at the sets that hold it. What its stream holds after
    its last set is no part of the log: a block decoded there is not logged, and a
    track's end is told only when a set holds the slot at or after its last dump.

    ValueError for data sets to start with where the header says there are none, or none
    where it says there are; and for a set that holds a slot whose stream has no record
    at or after the dump under way and no end."""
    if bool(warm) != header.warm:
        raise ValueError(
            f"{header.set_name}: {len(warm)} data sets to start with, and the header says "
            f"the store starts {'loaded' if header.warm else 'empty'}"
        )
    return _run(header, sets, streams, warm)[1]


def log(header: Header, records, identity: int = regmap.VERSION_ALL) -> bytes:
    """The receiver's log of a session's records (`run`'s): the log's header with the
    identity word of the image, then each record's frame."""
    head = obslog.LogHeader(
        identity, header.fs_num, header.fs_den, header.grid_ms, len(header.tracks)
    )
    return obslog.pack([(obslog.REC_HEADER, head), *records])


def clock_of(header: Header, sets: list[LatchSet], streams: dict) -> Clock | None:
    """The clock the receiver holds after the latch sets `sets`, whatever the header's."""
    return _run(header, sets, streams, ())[0].clock


def _run(header, sets, streams, warm) -> tuple[Receiver, list[tuple[int, object]]]:
    store = Store()
    for data_set in warm:
        store.load(data_set)
    rx = Receiver(header.fs_num, header.fs_den, header.grid_ms, *slots(header), store)
    tracks = [_Track(slot, *streams[name]) for slot, (name, _) in enumerate(header.tracks)]
    samples = Extender(48)
    fix_state = FixState()
    out: list[tuple[int, object]] = []
    for latch_set in sets:
        sample = samples.take(latch_set.sample)
        sampled, late = {}, False
        for slot in sorted(latch_set.slots):
            t, m = tracks[slot], latch_set.slots[slot]
            n = t.count.take(m.epoch) - t.skip  # the dump whose period is under way
            if n < 0:
                continue
            _feed(t, n, rx, store, out)
            _, code = code_time(t.signal, m)
            ended = rx.slots[slot].rules.ended
            if ended is not None and n > ended:
                sampled[slot] = Sampled(n, code, 0.0, 0.0)  # its turns are counted no further
                continue
            try:
                adr, residual = t.turns.at(n, code / t.units, m.carr_phase, sample)
            except ZeroDivisionError:
                continue  # no count of turns over this strobe: no observation at it
            except KeyError:
                late, adr, residual = True, 0.0, 0.0  # its words are no longer kept
            sampled[slot] = Sampled(n, code, adr, residual)
        epoch, events = rx.strobe(latch_set.seq, latch_set.sample, sampled, late)
        out += [(REC_EVENT, event) for event in events]
        if epoch is not None:
            out.append((REC_EPOCH, epoch))
            out.append((REC_FIX, solve(fix_state, epoch, store)))
    return rx, out


def _feed(t: _Track, through: int, rx: Receiver, store: Store, out: list) -> None:
    """Give a slot its records up to the result of the dump `through`, or, where that dump
    was lost, up to the next result, which serves it."""
    while t.at < len(t.records):
        record = t.records[t.at]
        n = int(record["epoch"]) - 1
        if n > through and t.last >= through:
            break
        t.at += 1
        result = stream.result_of(record)
        if n < 0 or (result.ended and n == t.last):
            # no dump of its own: a first one that is no whole one, or the end of a loop
            # by lost dumps or by a sum past the limit. The rules take the end, if any
            rx.dump(t.slot, result)
            continue
        t.last = n
        step = None
        if t.decoder is not None:
            step = t.decoder.dump(n, int(record["sums"][2]))
            if step.block is not None:
                out.append((REC_BLOCK, (t.slot, step.block)))
                event = store.block(step.block)
                if event:
                    out.append((REC_EVENT, (event, t.slot)))
        rx.dump(t.slot, result, step)
        t.turns.word(n, result.carr_step)


# The rules on tracks of `pyrx`


def from_tracks(header: Header, tracks: dict) -> list[EpochRecord]:
    """The epochs the rules give of `pyrx`'s tracks (by name, those of the header's that
    there are) on the session's strobes. A strobe on the clock's grid is sampled at the
    time `pyrx`'s builder computes for that epoch from the clock at sample 0."""
    store = Store()
    rx = Receiver(header.fs_num, header.fs_den, header.grid_ms, *slots(header), store)
    fs = header.fs_num / header.fs_den
    clock = header.clock
    ms0 = clock.ms_at(0)
    if ms0.denominator != 1:
        raise ValueError("the clock reads no whole millisecond at sample 0")
    rx0, interval = int(ms0) / 1000, header.grid_ms / 1000
    feeds = [
        _TrackFeed(slot, tracks[name])
        for slot, (name, _) in enumerate(header.tracks)
        if name in tracks
    ]
    end = max((int(f.starts[-1] * fs) for f in feeds), default=0)  # no track: no strobe
    epochs = []
    for seq, sample in enumerate(strobes(header, end)):
        ms, part = clock.at(sample)
        on_grid = part == 0 and ms % header.grid_ms == 0
        t = (ms // header.grid_ms) * interval - rx0 if on_grid else sample / fs
        sampled = {}
        for f in feeds:
            at = f.segment.at(t)
            if at is None:
                continue
            f.feed(at.k, rx, store)
            code = min(round(at.f * f.units), f.units - 1)
            sampled[f.slot] = Sampled(at.k, code, float(at.adr))
        epoch, _ = rx.strobe(seq % 2**32, sample % 2**48, sampled)
        if epoch is not None:
            epochs.append(epoch)
    return epochs


class _TrackFeed:
    """A track of `pyrx` as the results of a loop, fed in dump order."""

    def __init__(self, slot: int, tr):
        self.slot, self.tr = slot, tr
        self.starts = code_starts(tr)
        self.segment = _Segment(tr, self.starts, 1)
        self.units = code_units(tr.signal)
        self.pilot = SIGNALS[tr.signal].pilot
        self.decoder = None if self.pilot else Decoder(tr.prn)
        self.at = 0
        held = None if tr.held is None else np.nan_to_num(tr.held).astype(bool)
        self.held = np.zeros(len(tr.t), dtype=bool) if held is None else held
        self.error = np.nan_to_num(tr.carrier_error, nan=np.nan)

    def feed(self, through: int, rx: Receiver, store: Store) -> None:
        # No strobe samples a track in its last period, so its last dump is never
        # fed and the rules are not told of a track's end.
        tr = self.tr
        for k in range(self.at, through + 1):
            events, error, valid, fading = 0, 0.0, not self.pilot, False
            lock, lock_valid = 0.0, False
            if k % WINDOW_DUMPS == WINDOW_DUMPS - 1:
                events |= EV_WINDOW
                lock_valid = not np.isnan(tr.phase_lock[k])
                lock = float(tr.phase_lock[k]) if lock_valid else 0.0
            if self.pilot:
                sync = tr.sec_sync
                if sync is not None and k == sync:
                    events |= EV_SYNC
                elif sync is not None and k > sync and (k - sync) % SUM_DUMPS == 0:
                    coast = bool(self.held[k])
                    events |= EV_SUM | (EV_COAST if coast else 0)
                    valid = not coast and not np.isnan(self.error[k])
                    error = float(self.error[k]) if valid else 0.0
            else:
                fading = bool(self.held[k])
            synced = self.pilot and tr.sec_sync is not None and k >= tr.sec_sync
            result = StepResult(
                epoch=k + 1,
                carr_step=0,
                code_step=0,
                doppler=float(tr.doppler[k]),
                ended=ENDED_NO,
                events=events,
                sync_origin=int(tr.sec_origin) if synced else 0,
                sync_polarity=int(tr.sec_polarity) if synced else 0,
                phase_error=error,
                phase_valid=valid,
                fading=fading,
                cn0=float(tr.cn0[k]),
                phase_lock=lock,
                lock_valid=lock_valid,
            )
            step = None
            if self.decoder is not None:
                step = self.decoder.dump(k, float(tr.corr[k, 0].real))
                if step.block is not None:
                    store.block(step.block)
            rx.dump(self.slot, result, step)
        self.at = max(self.at, through + 1)
