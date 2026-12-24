"""The tracking loops' core, built for the host, against the model's loops.

The core is the model's loop in C, line for line, and on the host both run on one C
library: a host build must give every stream of record and every edge vector back in every
field of every result, the doubles bit for bit. A record that differs is a line of the core
that differs from the model's.
"""

import ctypes
import re
from math import cos, inf, nan, pi, sin

import numpy as np
import pytest
from conftest import FIRMWARE, RECORD_STREAMS, VECTORS, record_stream

import corelib
from fpgamodel import stream
from fpgamodel.loop import (
    ENDED_CODE_HIGH,
    ENDED_GAP,
    ENDED_LOCK,
    EV_GAP,
    EV_WINDOW,
    GAP_LIMIT,
    Tracker,
)

FS, F_IF = 24e6, 6.0e6
CA_CHIP_RATE = 1.023e6
L1_STREAMS = [name for name in RECORD_STREAMS if "-L1CA-" in name]
L1_VECTORS = sorted(p.stem for p in VECTORS.glob("l1-*.stream"))
STATE_BYTES = 280  # sizeof(struct loop)


@pytest.fixture(scope="module")
def core():
    return corelib.Core()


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


def _header(fs=FS, f_if=F_IF, doppler=0.0, cn0=45.0, skip_first=False) -> stream.Header:
    return stream.Header(2, "L1CA", 1, fs, f_if, doppler, cn0, skip_first, ("00" * 32, "00" * 32), "")


def _model(header: stream.Header) -> Tracker:
    return Tracker(header.fs, header.f_if, header.doppler0, header.cn0_0, header.skip_first)


def _differs(got, want) -> str | None:
    """None when the two arrays of records are equal in every field of a result; else the
    first record and field that differ, with both values."""
    first = corelib.first_difference(got, want)
    if first is None:
        return None
    k, name = first
    return f"record {k}, field {name}: {got[name][k]!r} here, {want[name][k]!r} in the stream"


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
    allowed = {"stdint.h", "stddef.h", "stdbool.h", "string.h", "math.h"}
    sources = sorted((FIRMWARE / "core").glob("*.[ch]"))
    assert {p.name for p in sources} == {"loop.c", "loop.h", "loop_codes.h"}
    for path in sources:
        text = path.read_text()
        assert set(re.findall(r"#\s*include\s*<([^>]+)>", text)) <= allowed, path.name
        assert set(re.findall(r'#\s*include\s*"([^"]+)"', text)) <= {"loop.h", "loop_codes.h"}, path.name
        assert len(re.findall(r"#\s*include", text)) == len(re.findall(r'#\s*include\s*[<"]', text))


@pytest.mark.parametrize("name", L1_STREAMS)
def test_the_host_build_equals_every_l1_stream(name, core):
    header, records = stream.read(record_stream(name))
    assert _differs(core.replay(header, records), records) is None


@pytest.mark.parametrize("name", L1_VECTORS)
def test_the_host_build_equals_every_l1_vector(name, core):
    header, records = stream.read(VECTORS / f"{name}.stream")
    assert _differs(core.replay(header, records), records) is None


def test_there_are_the_streams_and_the_vectors():
    assert len(L1_STREAMS) == 14 and len(L1_VECTORS) == 18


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
def test_the_host_build_equals_the_model_on_random_dumps(seed, core):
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
    assert _differs(core.replay(header, records), want) is None


def _early_fade():
    # the prompt drops to 36 % of its power 100 ms after the pull-in: the hold's mean is
    # the first window's sum by then, not a mean still growing from nothing
    sums = _prompts(1500)
    sums[1100:1150, 2] = 600

    def shows(want):
        assert not want["fading"][:1109].any() and want["fading"][1109:1150].all()

    return sums, None, shows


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

    return sums, lost, shows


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

    return sums, None, shows


@pytest.mark.parametrize("case", [_early_fade, _gap_to_a_boundary, _bad_good_bad])
def test_the_host_build_equals_the_model_on_a_scripted_case(case, core):
    sums, lost, shows = case()
    header, records = _header(), _told(sums, lost)
    want = stream.replay(_model(header), records)
    shows(want)
    assert _differs(core.replay(header, records), want) is None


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


@pytest.mark.parametrize("reason", [ENDED_LOCK, ENDED_CODE_HIGH, ENDED_GAP])
def test_an_ended_loop_stays_ended(reason, core):
    if reason == ENDED_LOCK:
        # noiseless dumps leave the C/N0 of the start: two bad windows
        start, turn, lost_at = (FS, F_IF, 0.0, 4.0), 0.0, None
    elif reason == ENDED_CODE_HIGH:
        start, turn, lost_at = (4 * CA_CHIP_RATE, 1.0e6, 20.0, 45.0), -0.6, None
    else:
        start, turn, lost_at = (FS, F_IF, 0.0, 45.0), 0.0, 700
    model = Tracker(*start)
    loop = corelib.Loop(core, corelib.config("L1CA", 1, *start))
    for k in range(1, 5000):
        sums = [0, 0, round(1000 * cos(k * turn)), round(1000 * sin(k * turn)), 0, 0, 0, 0]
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
        # a chip rate the sample rate cannot step
        (CA_CHIP_RATE, 0.0, 0.0, 45.0), (0.9e6, 0.0, 0.0, 45.0),
    ]  # fmt: skip
    for start in refused:
        with pytest.raises(ValueError):
            Tracker(*start)
        assert core.refuses(corelib.config("L1CA", 1, *start)), start
    taken = [(FS, 11.9e6, 0.0, 45.0), (FS, -11.9e6, 0.0, 45.0), (FS, F_IF, -5000.0, 20.0),
             (1.0231e6, 0.0, 0.0, 45.0)]  # fmt: skip
    for start in taken:
        Tracker(*start)
        assert not core.refuses(corelib.config("L1CA", 1, *start)), start
    # a signal the core has no loop for
    assert core.refuses(corelib.Config(7, 1, FS, F_IF, 0.0, 45.0, False))
    assert core.refuses(corelib.Config(-1, 1, FS, F_IF, 0.0, 45.0, False))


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
