"""The tracking loops' core, built for the host, against the model's loops.

The core is the model's loops in C, line for line, and on the host both run on one C
library: a host build must give every stream of record and every edge vector back in every
field of every result, the doubles bit for bit. A record that differs is a line of the core
that differs from the model's. Two builds are held to it: the one with the link library's
host flags, which do not optimize, and one with -O2 added, where the compiler is free to
do what the arithmetic must not let it.
"""

import ctypes
import re
from math import cos, inf, nan, pi, sin

import limit_cases
import numpy as np
import pytest
from conftest import (
    FIRMWARE,
    RECORD_STREAMS,
    VECTOR_NAMES,
    VECTORS,
    record_stream,
    the_streams_and_the_vectors_are_there,
)
from pyrx.signalspec import SIGNALS

import corelib
from fpgamodel import stream
from fpgamodel.loop import (
    ENDED_CODE_HIGH,
    ENDED_GAP,
    ENDED_LOCK,
    ENDED_SUM,
    EV_COAST,
    EV_GAP,
    EV_LATE,
    EV_SUM,
    EV_SYMBOL,
    EV_SYNC,
    EV_SYNC_DROPPED,
    EV_WINDOW,
    GAP_LIMIT,
    PilotTracker,
    Tracker,
)

FS, F_IF = 24e6, 6.0e6
CA_CHIP_RATE = 1.023e6
L1_CARRIER = 1575.42e6
BUILDS = ("libcore.so", "libcore_o2.so")
STATE_BYTES = 1152  # sizeof(struct loop)
_cores: dict[str, corelib.Core] = {}


def _core(build: str) -> corelib.Core:
    if build not in _cores:
        _cores[build] = corelib.Core(build)
    return _cores[build]


@pytest.fixture
def core():
    return _core(BUILDS[0])


@pytest.fixture(params=BUILDS)
def build(request):
    return _core(request.param)


def _told(sums, lost=None, late=None) -> np.ndarray:
    """Version 2 records that tell a loop of dumps of `sums` (n by 8: ie qe ip qp il ql ipd
    qpd), each with its count of dumps lost before it and its late flag."""
    sums = np.asarray(sums, dtype=np.int32).reshape(-1, 8)
    records = np.zeros(len(sums), dtype=stream.RECORD_V2)
    records["sums"] = sums
    records["lost"] = 0 if lost is None else lost
    records["late"] = 0 if late is None else late
    records["count"] = np.cumsum(records["lost"].astype(np.uint64) + 1)
    return records


def _header(fs=FS, f_if=F_IF, doppler=0.0, cn0=45.0, skip_first=False, signal="L1CA", prn=1):
    return stream.Header(2, signal, prn, fs, f_if, doppler, cn0, skip_first, ("00" * 32, "00" * 32), "")


def _model(header: stream.Header) -> Tracker | PilotTracker:
    start = (header.fs, header.f_if, header.doppler0, header.cn0_0, header.skip_first)
    spec = SIGNALS[header.signal]
    return PilotTracker(spec, header.prn, *start) if spec.pilot else Tracker(*start)


def _differs(got, want) -> str | None:
    """None when the two arrays of records are equal in every field of a result; else the
    first record and field that differ, with both values."""
    first = corelib.first_difference(got, want)
    if first is None:
        return None
    k, name = first
    return f"record {k}, field {name}: {got[name][k]!r} here, {want[name][k]!r} in the stream"


WORDS = ("carr_step", "code_lo", "code_hi")


def _prompts(n, ip=1000, qp=0, ie=0, il=0):
    return np.tile(np.array([ie, 0, ip, qp, il, 0, 0, 0], dtype=np.int32), (n, 1))


def test_the_struct_sizes_are_the_binding_s(core):
    # a structure of another size than the library's would be written past its end
    assert core.sizes() == {name: ctypes.sizeof(mirror) for name, mirror in corelib.MIRRORS.items()}
    assert np.dtype(corelib.Result).itemsize == ctypes.sizeof(corelib.Result)


def test_the_state_has_a_fixed_size(core):
    # one structure for every signal, nothing allocated: what a slot's loop costs in memory
    print(f"sizeof(struct loop) = {core.size} bytes")
    assert core.size == STATE_BYTES


def test_the_core_includes_only_what_it_may():
    # float.h is the compiler's own, limits alone, for the assertions on a double's format
    allowed = {"stdint.h", "stddef.h", "stdbool.h", "string.h", "math.h", "float.h"}
    sources = sorted((FIRMWARE / "core").glob("*.[ch]"))
    headers = {"loop.h", "loop_codes.h", "nav.h", "eph.h", "obs.h", "fix.h", "olog.h", "obs_consts.h"}
    assert {p.name for p in sources} == headers | {"loop.c", "nav.c", "eph.c", "obs.c", "fix.c", "olog.c"}
    for path in sources:
        text = path.read_text()
        assert set(re.findall(r"#\s*include\s*<([^>]+)>", text)) <= allowed, path.name
        assert set(re.findall(r'#\s*include\s*"([^"]+)"', text)) <= headers, path.name
        assert len(re.findall(r"#\s*include", text)) == len(re.findall(r'#\s*include\s*[<"]', text))


@pytest.mark.parametrize("name", RECORD_STREAMS)
def test_the_host_build_equals_every_stream(build, name):
    header, records = stream.read(record_stream(name))
    assert _differs(build.replay(header, records), records) is None


@pytest.mark.parametrize("name", VECTOR_NAMES)
def test_the_host_build_equals_every_vector(build, name):
    header, records = stream.read(VECTORS / f"{name}.stream")
    assert _differs(build.replay(header, records), records) is None


def test_there_are_the_streams_and_the_vectors():
    the_streams_and_the_vectors_are_there()


def test_one_changed_field_is_found(core):
    header, records = stream.read(VECTORS / "l1-early-late.stream")
    got = core.replay(header, records)
    for name, k in (("rate_offset", 20), ("carr_step", 0), ("events", 39), ("fading", 7)):
        other = got.copy()
        other[name][k] = other[name][k] + 1 if name != "fading" else 1 - other[name][k]
        assert corelib.first_difference(other, records) == (k, name)
    # a zero of the other sign is another double
    k = int(np.flatnonzero(got["phase_error"] == 0.0)[0])
    other = got.copy()
    other["phase_error"][k] = -0.0
    assert corelib.first_difference(other, records) == (k, "phase_error")


@pytest.mark.parametrize("seed", range(4))
def test_the_host_build_equals_the_model_on_random_dumps(seed, build):
    # a prompt in noise, small or near the channel's limit, some sums zero and a stretch
    # of dead input, with dumps lost and commits late at random, from a start in
    # mid-period or not
    rng = np.random.default_rng(seed)
    n = 6000
    size = (1 << 21) if seed % 2 else 1000
    sums = rng.integers(-size, size + 1, (n, 8))
    sums[:, 2] += 6 * size * rng.choice([-1, 1], n)  # the prompt, with data bits
    sums[:, 0] += 3 * size
    sums[:, 4] += 2 * size
    sums[rng.random((n, 8)) < 0.05] = 0
    sums[2000:2200] = 0
    lost = np.where(rng.random(n) < 0.01, rng.integers(1, GAP_LIMIT + 1, n), 0)
    late = rng.random(n) < 0.02
    header = _header(doppler=-1234.5 * (seed - 1.5), cn0=38.0 + seed, skip_first=seed >= 2)
    records = _told(sums, lost, late)
    want = stream.replay(_model(header), records)
    # the track lives to the end: every schedule is passed, and windows close on both
    # sides of the dead stretch
    assert not want["ended"].any() and want["epoch"][-1] > n
    assert np.count_nonzero(want["events"] & EV_WINDOW) >= 6 and want["fading"].any()
    assert len(np.unique(want["rate_offset"])) > 100 and want["phase_valid"].any()
    assert _differs(build.replay(header, records), want) is None


@pytest.mark.parametrize(
    "signal, prn, seed", [("L5", 18, 0), ("L5", 3, 1), ("E5A", 11, 2), ("E5A", 36, 3), ("E5A", 1, 4)]
)
def test_the_host_build_equals_the_model_on_random_pilot_dumps(signal, prn, seed, build):
    # a pilot's prompt under its secondary code in noise, the data component's symbols on
    # its axis, a stretch without the code (the sums coast), a stretch of dead input, some
    # sums zero, dumps lost and commits late at random
    rng = np.random.default_rng(seed)
    spec = SIGNALS[signal]
    sec = spec.secondary(prn).astype(np.int64)
    data_sec = spec.data_secondary(prn).astype(np.int64)
    n = 9000
    size = (1 << 20) if seed % 2 else 1000
    lost = np.where(rng.random(n) < 0.004, rng.integers(1, GAP_LIMIT + 1, n), 0)
    lost[1350:1700] = 0  # the code is found before the stretch without it
    late = rng.random(n) < 0.02
    at = np.cumsum(lost + 1) - int(rng.integers(0, len(sec)))  # the signal's time, not the record's
    sums = rng.integers(-size, size + 1, (n, 8))
    coded = np.ones(n, dtype=bool)
    coded[4000:4600] = False
    sums[:, 2] += np.where(coded, 6 * size * sec[at % len(sec)], 0)
    bits = rng.choice([-1, 1], n // spec.symbol_epochs + 2 + int(at[-1]) // spec.symbol_epochs)
    symbol = bits[at // spec.symbol_epochs] * data_sec[at % len(data_sec)]
    sums[:, 6] += (4 * size * symbol * spec.data_axis.real).astype(np.int64)
    sums[:, 7] += (4 * size * symbol * spec.data_axis.imag).astype(np.int64)
    sums[:, 0] += 3 * size
    sums[:, 4] += 2 * size
    # a prompt without an in-phase part is no evidence of its chip: none before the sync
    sums[2500:][rng.random((n - 2500, 8)) < 0.03] = 0
    sums[6000:6200] = 0
    header = _header(f_if=0.0, doppler=777.25 * (seed - 2), cn0=40.0, skip_first=seed >= 2,
                     signal=signal, prn=prn)  # fmt: skip
    records = _told(sums, lost, late)
    want = stream.replay(_model(header), records)
    events = want["events"]
    for bit in (EV_WINDOW, EV_SUM, EV_COAST, EV_GAP, EV_LATE, EV_SYMBOL):
        assert np.count_nonzero(events & bit) >= 3, bit
    synced = np.flatnonzero(events & EV_SYNC)
    assert len(synced) >= 1 and synced[0] < 1700
    assert np.count_nonzero(want["symbol"]) > 100 and want["coasting"].any() and want["fading"].any()
    assert want["sync_polarity"].any() and want["sync_origin"].max() > 1000
    assert _differs(build.replay(header, records), want) is None


def _early_fade():
    # the prompt drops to 36 % of its power 100 ms after the pull-in: the hold's mean is
    # the first window's sum by then, not a mean still growing from nothing
    sums = _prompts(1500)
    sums[1100:1150, 2] = 600

    def shows(want):
        assert not want["fading"][:1109].any() and want["fading"][1109:1150].all()

    return _header(), sums, None, shows


def _gap_to_a_boundary():
    # five dumps of a 10 ms window, the other five lost, then a window at a quarter of the
    # power: the gap ends on the boundary, so the window is whole and it fades; the five
    # dumps before the gap are no part of it
    sums = _prompts(1500)
    sums[1205:1215, 2] = 500
    lost = np.zeros(1500, dtype=np.uint32)
    lost[1205] = 5

    def shows(want):
        assert want["epoch"][1205] == 1211 and want["events"][1205] & EV_GAP
        assert not want["fading"][1205:1214].any() and want["fading"][1214]

    return _header(), sums, lost, shows


def _bad_good_bad():
    # the second and the fourth lock window have the prompt on the other axis and are bad
    # on phase; the windows between are good: the track goes on
    sums = _prompts(5000)
    for first in (1000, 3000):
        sums[first : first + 1000, 2:4] = (100, 1000)

    def shows(want):
        closes = np.flatnonzero(want["events"] & EV_WINDOW)
        assert closes.tolist() == [999, 1999, 2999, 3999, 4999] and not want["ended"].any()
        assert [v < 0.25 for v in want["phase_lock"][closes]] == [False, True, False, True, False]

    return _header(), sums, None, shows


L5_HEADER = {"f_if": 0.0, "doppler": 100.0, "signal": "L5", "prn": 18}


def _coded(n, size=1000):
    """Prompts of an L5 pilot under its secondary code, a period of it from record 0."""
    sums = _prompts(n, ie=100, il=100)
    sums[:, 2] = size * SIGNALS["L5"].secondary(18).astype(np.int32)[np.arange(n) % 20]
    return sums


def _code_before_the_phase_lock():
    # the code is in the in-phase prompts from the start, but as much power on the other
    # axis up to record 1612: the code is taken at the end of a period at which 67 of the
    # last 100 prompts are free of it (67 against half of 67 + 2 x 33), which record 1679 is
    # to the prompt; not at the first search, and not when the code's own 20 prompts are
    sums = _coded(2000)
    sums[:1613, 3] = 1000

    def shows(want):
        assert np.flatnonzero(want["events"] & EV_SYNC).tolist() == [1679]

    return _header(**L5_HEADER), sums, None, shows


def _a_damaged_code():
    # three chips of every twenty are wrong until record 1700: the code's correlation is
    # 0.7 of the prompts' mean size, under the 0.8 a sync needs; two wrong would do
    sums = _coded(2000)
    for chip in (3, 7, 12):
        sums[chip:1700:20, 2] *= -1
    sums[1700:1720, 2][[3, 7]] *= -1

    def shows(want):
        assert np.flatnonzero(want["events"] & EV_SYNC).tolist() == [1719]

    return _header(**L5_HEADER), sums, None, shows


def _a_sync_dropped_again_and_again():
    # one prompt of every code period carries the power, the others a thousandth of its
    # size: the code fits at any alignment and every 20 ms sum is below the coherence a
    # loop takes. Each sync is dropped with its tenth sum, 200 dumps on, and the search,
    # which starts again at the dump after, finds the code at once
    sums = _coded(2600, size=1)
    sums[::20, 2] *= 1000

    def shows(want):
        events = want["events"]
        assert np.flatnonzero(events & EV_SYNC).tolist() == [1499, 1700, 1901, 2102, 2303, 2504]
        assert np.flatnonzero(events & EV_SYNC_DROPPED).tolist() == [1699, 1900, 2101, 2302, 2503]
        assert np.count_nonzero(events & EV_SUM) == np.count_nonzero(events & EV_COAST) == 54

    return _header(cn0=70.0, **L5_HEADER), sums, None, shows


@pytest.mark.parametrize(
    "case",
    [_early_fade, _gap_to_a_boundary, _bad_good_bad, _code_before_the_phase_lock, _a_damaged_code,
     _a_sync_dropped_again_and_again],
)  # fmt: skip
def test_the_host_build_equals_the_model_on_a_scripted_case(case, build):
    header, sums, lost, shows = case()
    records = _told(sums, lost)
    want = stream.replay(_model(header), records)
    shows(want)
    assert _differs(build.replay(header, records), want) is None


@pytest.mark.parametrize("name", sorted(limit_cases.CASES))
def test_the_host_build_equals_the_model_on_a_limit(name, build):
    header, sums, lost, shows = limit_cases.CASES[name]()
    records = limit_cases.told(sums, lost)
    want = stream.replay(_model(header), records)
    shows(want)
    assert _differs(build.replay(header, records), want) is None


def test_a_late_commit_is_told_with_the_gap_that_ends_the_track(build):
    header = _header()
    sums = np.tile([0, 0, 1000, 0, 0, 0, 0, 0], (4, 1))
    records = _told(sums, lost=[0, 0, GAP_LIMIT + 1, 0], late=[0, 0, 1, 0])
    want = stream.replay(_model(header), records)
    assert want["events"][2:].tolist() == [EV_LATE | EV_GAP, 0] and want["ended"][2:].tolist() == [ENDED_GAP] * 2
    assert _differs(build.replay(header, records), want) is None


def test_a_start_at_minus_zero_is_the_model_s(core):
    # the first update adds a zero to the Doppler: minus zero becomes zero, and the skipped
    # dump before it shows the start's
    for skip_first in (False, True):
        header = _header(f_if=0.0, doppler=-0.0, skip_first=skip_first)
        records = _told(_prompts(30))
        want = stream.replay(_model(header), records)
        assert np.signbit(want["doppler"][0]) == skip_first and not np.signbit(want["doppler"][1])
        assert _differs(core.replay(header, records), want) is None


def _as_model(result: corelib.Result) -> dict:
    fields = corelib.fields_of(result)
    return {name: float(v).hex() if isinstance(v, float) else int(v) for name, v in fields.items()}


def _of_model(result) -> dict:
    fields = {name: getattr(result, name) for name, _ in corelib.Result._fields_}
    return {name: float(v).hex() if isinstance(v, float) else int(v) for name, v in fields.items()}


def test_an_ended_pilot_loop_stays_ended(core):
    # a synced pilot loop in the middle of a sum and of a symbol, ended by a gap: the
    # result keeps the sync, and nothing moves any more
    spec = SIGNALS["L5"]
    sec = spec.secondary(18)
    model = PilotTracker(spec, 18, FS, 0.0, 100.0)
    loop = corelib.Loop(core, corelib.config("L5", 18, FS, 0.0, 100.0))
    for k in range(1, 2500):
        sums = [100, 0, 1000 * int(sec[(k - 1) % len(sec)]), 0, 100, 0, 0, 300]
        lost = GAP_LIMIT + 1 if k == 2327 else 0
        r = loop.update(sums, lost)
        want = model.update(_dump(k if k < 2327 else k + lost, sums), lost)
        assert _as_model(r) == _of_model(want), k
        if r.ended:
            break
    assert (r.ended, r.epoch, r.sync_origin, r.sync_polarity) == (ENDED_GAP, 2326, 1480, 1)
    last = _as_model(r) | {"events": 0}
    before = bytes(loop.state)
    for n in range(1, 2500):
        again = loop.update([777, 777, 50, 20, 0, 0, 5, 5], 3 if n % 100 == 0 else 0)
        assert _as_model(again) == last
    assert bytes(loop.state) == before


@pytest.mark.parametrize("reason", [ENDED_LOCK, ENDED_CODE_HIGH, ENDED_GAP, ENDED_SUM])
def test_an_ended_loop_stays_ended(reason, core):
    past_at = 700 if reason == ENDED_SUM else None
    if reason == ENDED_LOCK:
        # noiseless dumps leave the C/N0 of the start: two bad windows
        start, turn, lost_at = (FS, F_IF, 0.0, 4.0), 0.0, None
    elif reason == ENDED_SUM:
        start, turn, lost_at = (FS, F_IF, 0.0, 45.0), 0.0, None
    elif reason == ENDED_CODE_HIGH:
        start, turn, lost_at = (4 * CA_CHIP_RATE, 1.0e6, 20.0, 45.0), -0.6, None
    else:
        start, turn, lost_at = (FS, F_IF, 0.0, 45.0), 0.0, 700
    model = Tracker(*start)
    loop = corelib.Loop(core, corelib.config("L1CA", 1, *start))
    for k in range(1, 5000):
        sums = [0, 0, round(1000 * cos(k * turn)), round(1000 * sin(k * turn)), 0, 0, 0, 0]
        if k == past_at:
            sums[7] = -(2**24) - 1  # a sum past the channel's limit
        lost = GAP_LIMIT + 1 if k == lost_at else 0
        r = loop.update(sums, lost)
        want = model.update(_dump(k if lost_at is None or k < lost_at else k + lost, sums), lost)
        assert _as_model(r) == _of_model(want), k
        if r.ended:
            break
    assert r.ended == reason
    assert (r.events & EV_WINDOW != 0) == (reason == ENDED_LOCK)
    assert (r.events & EV_GAP != 0) == (reason == ENDED_GAP) and r.gap == (GAP_LIMIT + 1 if lost_at else 0)
    last = _as_model(r) | {"events": 0}
    before = bytes(loop.state)
    for n in range(1, 2500):  # past another window's close
        again = loop.update([777, 777, 50, 20, 0, 0, 5, 5], 3 if n % 100 == 0 else 0)
        assert _as_model(again) == last
    assert bytes(loop.state) == before  # no state changed


def _dump(k, sums):
    from fpgamodel.channel import Dump

    ie, qe, ip, qp, il, ql, ipd, qpd = sums
    return Dump(k, ie, qe, ip, qp, il, ql, 0, ipd, qpd)


def test_a_start_the_loop_cannot_take_is_refused(core):
    refused = [
        # a Doppler or a C/N0 that is not finite
        (FS, F_IF, nan, 45.0), (FS, F_IF, inf, 45.0), (FS, F_IF, 100.0, nan), (FS, F_IF, 100.0, -inf),
        # a carrier at or past half the sample rate, either way
        (FS, 12e6, 0.0, 45.0), (FS, 11.9e6, 0.2e6, 45.0), (FS, -11.9e6, -0.1e6, 45.0),
        # an IF or a sample rate that is no number, or no rate
        (FS, nan, 0.0, 45.0), (nan, F_IF, 0.0, 45.0), (0.0, 0.0, 0.0, 45.0), (-FS, F_IF, 0.0, 45.0),
        # a sample rate without end, under which every carrier would be inside the half
        (inf, F_IF, 0.0, 45.0), (inf, 0.0, 0.0, 45.0), (-inf, F_IF, 0.0, 45.0),
        # a chip rate the sample rate cannot step
        (CA_CHIP_RATE, 0.0, 0.0, 45.0), (0.9e6, 0.0, 0.0, 45.0),
        # one whose word rounds to the whole turn (the sample rate is 2^-36 of it above)
        (CA_CHIP_RATE * (1 + 2.0**-36), 0.0, 0.0, 45.0),
        # a chip rate of -0.5 chip/s (the Doppler is past minus the carrier)
        (FS, L1_CARRIER, -L1_CARRIER - 770.0, 45.0),
    ]  # fmt: skip
    for start in refused:
        with pytest.raises(ValueError):
            Tracker(*start)
        assert core.refuses(corelib.config("L1CA", 1, *start)), start
    taken = [(FS, 11.9e6, 0.0, 45.0), (FS, -11.9e6, 0.0, 45.0), (FS, F_IF, -5000.0, 20.0),
             (1.0231e6, 0.0, 0.0, 45.0),
             # the largest code word, 2^34 - 1; a chip rate of 0 and one of 0.5 chip/s
             (CA_CHIP_RATE * (1 + 2.0**-34), 0.0, 0.0, 45.0),
             (FS, L1_CARRIER, -L1_CARRIER, 45.0), (FS, L1_CARRIER, -L1_CARRIER + 770.0, 45.0)]  # fmt: skip
    for start in taken:
        Tracker(*start)
        assert not core.refuses(corelib.config("L1CA", 1, *start)), start
    assert Tracker(*taken[4]).steps()[1] == 2**34 - 1 and Tracker(*taken[5]).steps() == (0, 0)
    # a signal the core has no loop for
    assert core.refuses(corelib.Config(3, 1, FS, F_IF, 0.0, 45.0, False))
    assert core.refuses(corelib.Config(-1, 1, FS, F_IF, 0.0, 45.0, False))


def test_a_pilot_s_start_the_loop_cannot_take_is_refused(core):
    for signal in ("L5", "E5A"):
        spec = SIGNALS[signal]
        for start in ((FS, 0.0, nan, 45.0), (FS, 0.0, 100.0, inf), (FS, 12e6, 0.0, 45.0),
                      (FS, -11.9e6, -0.1e6, 45.0), (10.23e6, 0.0, 0.0, 45.0), (nan, 0.0, 0.0, 45.0)):  # fmt: skip
            with pytest.raises(ValueError):
                PilotTracker(spec, 1, *start)
            assert core.refuses(corelib.config(signal, 1, *start)), (signal, start)
        for prn in spec.prns:
            assert not core.refuses(corelib.config(signal, prn, FS, 0.0, 100.0)), (signal, prn)
        # a PRN whose secondary code the core does not have
        for prn in (0, len(spec.prns) + 1, 0xFFFFFFFF):
            assert core.refuses(corelib.config(signal, prn, FS, 0.0, 100.0)), (signal, prn)
    with pytest.raises(ValueError):
        PilotTracker(SIGNALS["E5A"], 37, FS, 0.0, 100.0)
    # the L1 loop has no code of its PRN to look up, and does not look at it
    assert not core.refuses(corelib.config("L1CA", 0, FS, F_IF, 0.0))
    assert not core.refuses(corelib.config("L1CA", 193, FS, F_IF, 0.0))


def test_a_refused_start_is_minus_one(core):
    # one start of each kind the loop refuses: the signal, a pilot's PRN, a number that is
    # none, the carrier, the chip rate
    state = ctypes.create_string_buffer(core.size)
    for start in (
        corelib.Config(len(corelib.SIGNALS), 1, FS, F_IF, 0.0, 45.0, False),
        corelib.config("L5", 0, FS, 0.0, 0.0),
        corelib.config("L1CA", 1, FS, F_IF, nan),
        corelib.config("L1CA", 1, FS, 12e6, 0.0),
        corelib.config("L1CA", 1, CA_CHIP_RATE, 0.0, 0.0),
    ):
        assert core.lib.loop_init(state, ctypes.byref(start)) == -1
    assert core.lib.loop_init(state, ctypes.byref(corelib.config("L1CA", 1, FS, F_IF, 0.0))) == 0


def test_a_started_loop_holds_the_words_of_its_start(core):
    # before any dump: the words to start the channel with, and the start's Doppler and C/N0
    loop = corelib.Loop(core, corelib.config("L1CA", 1, FS, F_IF, 2345.5, 41.0))
    result = corelib.Result.from_buffer_copy(loop.state)
    assert (result.carr_step, result.code_step) == Tracker(FS, F_IF, 2345.5, 41.0).steps()
    assert (result.doppler, result.cn0, result.epoch, result.ended) == (2345.5, 41.0, 0, 0)


def test_the_first_words_are_the_start_s(core):
    # a loop told to skip its first dump answers it with the words of the start
    for f_if, doppler in ((F_IF, 2345.5), (-11.9e6, 0.0), (11.9e6, 0.0)):
        header = _header(f_if=f_if, doppler=doppler, skip_first=True)
        want = _model(header).steps()
        got = core.replay(header, _told(_prompts(1)))
        assert (int(got["carr_step"][0]), stream.join_code(got["code_lo"][0], got["code_hi"][0])) == want


def test_where_the_model_refuses_a_code_word_the_core_ends_the_track(core):
    # a sample rate a hair above the chip rate: the DLL's first step takes the chip rate
    # past it. The model refuses the word there; the core ends the track on the words it
    # last gave, for the same reason as a code word off its high part
    fs = 1.0230003e6
    header = _header(fs=fs, f_if=0.0)
    records = _told(_prompts(40, ie=1000))
    model = _model(header)
    want = stream.replay(model, records[:9])
    with pytest.raises(ValueError, match="cannot be stepped"):
        model.update(_dump(10, records["sums"][9].tolist()))
    assert 0.5 <= model.rate_offset < 0.51 and CA_CHIP_RATE + model.rate_offset >= fs
    got = core.replay(header, records)
    assert _differs(got[:9], want) is None
    end = got[9]
    assert (end["epoch"], end["ended"], end["rate_offset"]) == (10, ENDED_CODE_HIGH, model.rate_offset)
    assert (end["carr_step"], end["code_lo"], end["code_hi"]) == tuple(
        want[name][8] for name in ("carr_step", "code_lo", "code_hi")
    )
    for name in corelib.FIELDS:  # and stays ended, without its events
        assert (got[name][10:] == (0 if name == "events" else end[name])).all(), name


@pytest.mark.parametrize("fs, words", [(1023000.3, "last"), (4092001.0, "new")])
def test_the_lock_lost_on_a_dump_whose_code_word_cannot_go_out_ends_the_track_for_the_lock(core, fs, words):
    # two lock windows of prompts of one count at a C/N0 of 4 dB-Hz: the second ends the
    # track for its lock, and on that dump the DLL adds half a chip a second. At the first
    # sample rate the chip rate is then past it and no word says it: the track ends for the
    # lock all the same, in the model too, and keeps its last words. At the second, where a
    # quarter of the rate is 0.25 chip/s above the chip rate, the word has another high
    # part: the lock still is the reason, and the result has the new word.
    header = _header(fs=fs, f_if=0.0, cn0=4.0)
    sums = _prompts(2002, ip=1)
    sums[1999, 0] = 1
    if words == "last":
        sums[1999, 3] = 3  # the PLL moves the Doppler too: the carrier's word would be another
    records = _told(sums)
    model = _model(header)
    want = stream.replay(model, records)
    got = core.replay(header, records)
    assert _differs(got, want) is None
    before, end = got[1998], got[1999]
    assert (end["epoch"], end["ended"], before["ended"]) == (2000, ENDED_LOCK, 0)
    assert 0.5 <= end["rate_offset"] < 0.51 and before["rate_offset"] == 0.0
    if words == "last":
        assert CA_CHIP_RATE + end["rate_offset"] >= fs and end["doppler"] != before["doppler"]
        assert [end[name] for name in WORDS] == [before[name] for name in WORDS]
    else:
        assert (before["code_hi"], end["code_hi"]) == (0, 1)
        assert int(end["code_lo"]) + 2**32 == round((CA_CHIP_RATE + float(end["rate_offset"])) / fs * 2**34)
    for name in corelib.FIELDS:  # and stays ended, without its events
        assert (got[name][2000:] == (0 if name == "events" else end[name])).all(), name


def test_where_the_model_refuses_a_carrier_the_core_ends_the_track(core):
    # a prompt that stands a tenth of a cycle off for minutes, as no channel under its loop
    # gives it: the loop's integrator runs the carrier from under half the sample rate to
    # the sample rate itself, where the model refuses the word
    fs = 1.03e6
    header = _header(fs=fs, f_if=0.49 * fs)
    angle = 2 * pi * 0.1
    n = 210_000
    records = _told(_prompts(n, ip=round(1000 * cos(angle)), qp=round(1000 * sin(angle))))
    model = _model(header)
    k = 0
    with pytest.raises(ValueError, match="cannot be stepped"):
        for k in range(n):
            model.update(_dump(k + 1, records["sums"][k].tolist()))
    assert 150_000 < k < n - 10 and model.locked and header.f_if + model.doppler >= fs
    want = stream.replay(_model(header), records[:k])
    got = core.replay(header, records)
    assert _differs(got[:k], want) is None
    end = got[k]
    assert (end["epoch"], end["ended"], end["doppler"]) == (k + 1, ENDED_CODE_HIGH, model.doppler)
    assert (end["carr_step"], end["code_lo"]) == (want["carr_step"][-1], want["code_lo"][-1])
    assert (got["ended"][k:] == ENDED_CODE_HIGH).all() and (got["carr_step"][k:] == end["carr_step"]).all()
