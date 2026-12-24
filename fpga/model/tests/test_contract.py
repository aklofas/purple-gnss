"""The loops' arithmetic as `fpgamodel.loop` states it: the step words, the forms of the
powers, the calls the updates may make, the state they keep and the schedules' boundaries.
A loop in another language that keeps to the same statement gives the same words."""

import ast
import builtins
import inspect
import math
import textwrap
from math import atan, cos, pi, sin

import numpy as np
import pytest
from pyrx.signalspec import L5
from pyrx.tracking import MODEL_L1_PULL_IN, CarrierLoop, PullIn

from fpgamodel import channel, loop
from fpgamodel.channel import Dump, code_step, nco_step
from fpgamodel.loop import PilotSeed, PilotTracker, Tracker

FS, F_IF = 24e6, 6.0e6
FS_BOARD = 38.4e6
BIG = 2**24  # the largest size of a 25-bit sum


def test_the_pinned_words():
    # two carrier frequencies 0.1 Hz apart that binary32 cannot tell apart: eleven words
    f = -6_180_000.0
    assert np.float32(f) == np.float32(f + 0.1)
    assert nco_step(f, FS_BOARD) == 3_603_745_997
    assert nco_step(f + 0.1, FS_BOARD) == 3_603_746_008
    # a pilot's code word with 1 Hz of Doppler and an eighth of a chip a second from the
    # DLL: in binary32 the factor is 1 and the offset is lost in the rate
    tracker = PilotTracker(L5, 1, FS_BOARD, 0.0, seed=_seed(doppler=1.0, rate_offset=0.125))
    assert tracker.steps()[1] == 4_576_824_585
    assert np.float32(1.0) + np.float32(1.0 / L5.carrier) == np.float32(1.0)
    assert np.float32(L5.chip_rate) + np.float32(0.125) == np.float32(L5.chip_rate)
    assert code_step(L5.chip_rate, FS_BOARD) == 4_576_824_525


def _as_c(freq: float, fs: float) -> int:
    """The carrier word as C forms it: `rint` of the scaled quotient into a signed 64-bit
    integer, converted to an unsigned 32-bit one."""
    x = freq / fs * 4294967296.0
    signed = int(np.rint(x))  # to nearest, ties to even: the default rounding of `rint`
    assert -(2**63) <= signed < 2**63
    return signed & 0xFFFFFFFF


@pytest.mark.parametrize("freq", [1000.0, 6.0e6 + 1234.5, 11_999_999.9, 0.004, 3.0, 5.0])
def test_a_negative_frequency_wraps_as_in_c(freq):
    for fs in (FS, 2.0**33):
        positive = nco_step(freq, fs)
        assert positive == _as_c(freq, fs)
        assert nco_step(-freq, fs) == _as_c(-freq, fs) == (2**32 - positive) % 2**32


def test_a_tie_goes_to_the_even_word_and_a_whole_turn_to_zero():
    # at 2^33 samples a second a word is half a hertz: 3 Hz and 5 Hz lie on ties
    ties = [nco_step(f, 2.0**33) for f in (3.0, 5.0, -3.0, -5.0)]
    assert ties == [2, 2, 2**32 - 2, 2**32 - 2]
    # the largest frequency below the sample rate rounds to a whole turn a sample: word 0
    below = math.nextafter(FS, 0.0)
    assert nco_step(below, FS) == nco_step(-below, FS) == 0
    with pytest.raises(ValueError):
        nco_step(FS, FS)
    # the code word has 34 bits and no wrap: a rate that rounds to 2^34 is refused
    assert code_step(math.nextafter(FS / 2, 0.0), FS) == 2**33
    with pytest.raises(ValueError):
        code_step(math.nextafter(FS, 0.0), FS)
    with pytest.raises(ValueError):
        code_step(-1.0, FS)


def _seed(doppler=0.0, rate_offset=0.0, epoch=4000, cn0=45.0):
    return PilotSeed(
        epoch=epoch, doppler=doppler, cn0=cn0, sec_origin=0, sec_polarity=1,
        carrier=CarrierLoop(), coh_acc=0j, coh_pow=0.0, coh_n=0,
        sum_e=0.0, sum_l=0.0, rate_offset=rate_offset,
    )  # fmt: skip


def _finite(tracker) -> bool:
    return all(math.isfinite(x) for x in (tracker.doppler, tracker.cn0, tracker.rate_offset))


def test_powers_are_exact_at_the_largest_sum():
    # every tap at the largest size, signs turning, for two seconds: a dump's power is 2^49
    # exactly, and so is the power the hold keeps of ten of them
    tracker = Tracker(FS, F_IF, 0.0)
    for k in range(1, 2001):
        s = BIG if k % 3 else -BIG
        tracker.update(Dump(k, s, s, s, s, s, s, 0, s, s))
    assert _finite(tracker) and math.isfinite(tracker.phase_lock)
    assert tracker._pll.fade_ref == float(10 * 2**49)
    # a magnitude is the root of the exact power: correctly rounded
    assert tracker._sum_e == 0.0 and tracker.rate_offset == 0.0  # the window just closed
    # a 20 ms sum of such prompts: its power is exact in 64 bits and is converted once
    part = 20 * BIG
    assert 2 * part * part < 2**63
    assert loop.sum_power(part, part) == 2 * part * part  # this one is a double as it stands
    # one that is not: the nearest double, where products of doubles are a unit off
    i, q = -191_271_811, 275_633_682
    assert abs(i) < part and abs(q) < part
    assert loop.sum_power(i, q) == float(i * i + q * q) == 1.1255883233609685e17
    assert float(i) * float(i) + float(q) * float(q) == 1.1255883233609683e17
    # and through the pilot loop: fifty sums of prompts at the largest size
    pilot = PilotTracker(L5, 1, FS, 0.0, seed=_seed())
    sec = L5.secondary(1)
    for k in range(4000, 5000):
        s = BIG * int(sec[k % 20])
        pilot.update(Dump(k + 1, s, s, s, s, s, s, 0, s, s))
    assert _finite(pilot) and pilot.phase_lock == 0.0  # as much power on either axis
    assert pilot.locked and not pilot.coasting


# What the two updates may call. A loop in C has these and no others: the conversions, the
# exact `rint`, `fabs` and `fmax`, and four functions of the library.
MATH = {"sqrt", "atan", "atan2", "log10"}
MATH |= {"isnan"}  # a test of a value, exact
BUILTINS = {"round", "abs", "max", "float", "int", "ValueError"}
# the model's updates take real sums as well as the channel's integers, and tell them apart
BUILTINS |= {"isinstance"}
# a result is a record: one is filled, or copied with a field changed
BUILTINS |= {"StepResult", "replace"}
# the search for a secondary code walks the ring of the last prompts
BUILTINS |= {"range"}
CLASSES = (Tracker, PilotTracker, PullIn, CarrierLoop)


def _calls(function):
    """The calls in a function's source: (the name called, the object a plain name resolves
    to or None for a method), and the offenses its syntax shows by itself."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    calls, offenses = [], []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Name):
                known = function.__globals__.get(f.id, getattr(builtins, f.id, None))
                calls.append((f.id, known))
            elif isinstance(f, ast.Attribute):
                root = f.value
                while isinstance(root, ast.Attribute):
                    root = root.value
                owner = function.__globals__.get(getattr(root, "id", None))
                if inspect.ismodule(owner):
                    offenses.append(f"a call into {owner.__name__}: {f.attr}")
                else:
                    calls.append((f.attr, None))
            else:
                offenses.append("a call of an expression")
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            sides = (node.left, node.right)
            if not all(isinstance(s, ast.Constant) and isinstance(s.value, int) for s in sides):
                offenses.append("a power that is not a constant of integers")
        elif isinstance(node, ast.Constant) and isinstance(node.value, complex):
            offenses.append("a complex constant")
    return calls, offenses


def _update_path(start, allowed=frozenset()):
    """Every function `start` can reach, by name, and what is wrong along the way."""
    path, wrong, todo = {}, [], [start]
    while todo:
        function = todo.pop()
        if function.__qualname__ in path:
            continue
        path[function.__qualname__] = function
        calls, offenses = _calls(function)
        wrong += [f"{function.__qualname__}: {text}" for text in offenses]
        for name, target in calls:
            if target is None:  # a method: every class of the loops that has one of the name
                methods = [vars(c)[name] for c in CLASSES if inspect.isfunction(vars(c).get(name))]
                if methods:
                    todo += methods
                elif name not in allowed:
                    wrong.append(f"{function.__qualname__}: the method {name}")
            elif name in BUILTINS | allowed:
                pass
            elif inspect.isfunction(target):
                todo.append(target)
            elif getattr(target, "__module__", None) == "math":
                if name not in MATH:
                    wrong.append(f"{function.__qualname__}: math.{name}")
            else:
                wrong.append(f"{function.__qualname__}: {name}")
    return path, wrong


def test_no_library_call_but_the_contract_s():
    path, wrong = _update_path(Tracker.update)
    assert wrong == []
    # the path is the whole of the update: the shared arithmetic and the words
    assert {
        "Tracker.steps", "Tracker.chip_rate", "nco_step", "code_step", "PullIn.step",
        "fll_update", "costas_update", "fade_window", "dll_update", "lock_value", "window_bad",
    } <= set(path)  # fmt: skip
    path, wrong = _update_path(PilotTracker.update)
    assert wrong == []
    assert {
        "PullIn.step", "costas_update", "coherent_update", "fade_window", "dll_update",
        "sum_power", "nco_step", "PilotTracker._search", "secondary_sync", "symbol_term",
    } <= set(path)  # fmt: skip
    # none of them is the offline tracker's wrapper of a complex sum
    assert not any(name.startswith("CarrierLoop.") for name in path)


def test_the_check_of_the_calls_finds_each_kind():
    def reduces(x):
        return np.sum(x)

    def raises(x):
        return x**2

    def hypotenuse(z):
        return abs(z) + 0j

    def library(x):
        return math.exp(x) + cos(x)

    def found(function):
        return [text.split(": ", 1)[1] for text in _update_path(function)[1]]

    assert found(reduces) == ["a call into numpy: sum"]
    assert found(raises) == ["a power that is not a constant of integers"]
    assert found(hypotenuse) == ["a complex constant"]
    assert found(library) == ["a call into math: exp", "math.cos"]
    assert "CarrierLoop.update" in _update_path(CarrierLoop.update)[0]
    assert _update_path(CarrierLoop.update)[1] != []


def _size(thing, seen=None) -> int:
    """The count of values a loop holds, through its objects and containers."""
    seen = set() if seen is None else seen
    if isinstance(thing, np.ndarray):
        return thing.size
    if isinstance(thing, dict):
        return sum(_size(v, seen) for v in thing.values())
    if isinstance(thing, (list, tuple, set)):
        return sum(_size(v, seen) for v in thing)
    if hasattr(thing, "__dict__") and id(thing) not in seen:
        seen.add(id(thing))
        return _size(vars(thing), seen)
    return 1


def test_the_state_does_not_grow():
    rng = np.random.default_rng(3)
    tracker = Tracker(FS, F_IF, 0.0)
    sizes = {}
    for k in range(1, 5001):
        sums = (int(x) for x in rng.integers(-3000, 3000, 6))
        tracker.update(Dump(k, *sums, 0))
        if k in (1500, 5000):
            sizes[k] = _size(tracker)
    assert sizes[1500] == sizes[5000]
    held = [v for v in vars(tracker).values() if isinstance(v, (list, dict, set, np.ndarray))]
    assert held == []  # a second's powers are two running sums
    # a pilot loop from its first dump, through the sync, with the data component's sums
    code = L5.secondary(1)
    pilot = PilotTracker(L5, 1, FS, 0.0, 0.0)
    for k in range(5000):
        chip = int(code[k % 20])
        noise = (int(x) for x in rng.integers(-30, 30, 8))
        ie, qe, ip, qp, il, ql, ipd, qpd = noise
        pilot.update(Dump(k + 1, ie, qe, 3000 * chip + ip, qp, il, ql, 0, ipd, 500 * chip + qpd))
        if k + 1 in (1, 5000):
            sizes[-k] = _size(pilot)
    assert pilot.result.sync_polarity == 1 and not pilot.result.ended
    assert sizes[0] == sizes[-4999]
    held = {n: len(v) for n, v in vars(pilot).items() if isinstance(v, (list, dict, set))}
    assert held == {"_ring_i": 100, "_ring_q": 100}  # the last prompts, no history


def _turning(k: int, turn: float, size: float = 1000.0):
    """A dump whose prompt has turned `turn` radians a dump, as real sums."""
    return Dump(k, 0, 0, size * cos(k * turn), size * sin(k * turn), 0, 0, 0)


def test_the_schedule_boundaries():
    # prompts that turn 0.1 rad a dump raise the Doppler by a pull-in update's bandwidth
    # over 0.25 times the turn in cycles: by which bandwidth tells the stage
    turn = 0.1
    assert MODEL_L1_PULL_IN == ((499, 5.0, 1, False), (1000, 2.0, 1, False))
    tracker = Tracker(FS, F_IF, 0.0)
    moved = {}
    for k in range(1, 1003):
        before = tracker.doppler
        tracker.update(_turning(k, turn))
        moved[k] = tracker.doppler - before
    at_5, at_2 = (b / 0.25 * turn / (2.0 * pi) for b in (5.0, 2.0))
    assert moved[1] == 0.0  # no dump before it
    assert moved[2] == pytest.approx(at_5, rel=1e-9)
    assert moved[499] == pytest.approx(at_5, rel=1e-9)
    # the first update at 2 Hz is epoch 500's, against the prompt of 499
    assert moved[500] == pytest.approx(at_2, rel=1e-9)
    assert moved[1000] == pytest.approx(at_2, rel=1e-9)
    # epoch 1001 is the first of the Costas loop: its phase error, not the turn since 1000
    w = 5.0 / 0.7845
    phase = atan(sin(1001 * turn) / cos(1001 * turn)) / (2.0 * pi)
    first = 2.4 * w * phase + 1.1 * w * w * phase * 0.001 + (w * w * w * phase * 0.001) * 0.001
    assert moved[1001] == pytest.approx(first, rel=1e-9)
    assert abs(moved[1001]) > 3 * at_2


def test_a_dot_product_of_zero_moves_nothing():
    # a prompt at a right angle to the one before it leaves the pull-in's angle undefined
    tracker = Tracker(FS, F_IF, 100.0)
    tracker.update(Dump(1, 0, 0, 1000, 0, 0, 0, 0))
    tracker.update(Dump(2, 0, 0, 0, 1000, 0, 0, 0))
    assert tracker.doppler == 100.0
    tracker.update(Dump(3, 0, 0, -10, 1000, 0, 0, 0))  # against the prompt of 2, a small turn
    moved = -(5.0 / 0.25 * atan(-0.01) / (2.0 * pi))
    assert tracker.doppler == pytest.approx(100.0 + moved, rel=1e-12)


def test_a_first_partial_dump_is_skipped():
    whole = Tracker(FS, F_IF, 250.0)
    skipping = Tracker(FS, F_IF, 250.0, skip_first=True)
    # the partial dump changes nothing and returns the words of the start
    before = dict(vars(skipping), _skip=False, _last_epoch=1)
    carrier = dict(vars(skipping._pll))
    assert skipping.update(Dump(1, 5, 5, 99, 99, 5, 5, 0)).steps == whole.steps()
    apart = ("_pll", "_pull", "result")
    assert {k: v for k, v in vars(skipping).items() if k not in apart} == {
        k: v for k, v in before.items() if k not in apart
    }
    assert vars(skipping._pll) == carrier and skipping.epoch == 0
    # from the next dump on it is the loop that never saw one: its first dump has none before
    for k in range(1, 1201):
        d = _turning(k, 0.05)
        a = whole.update(d)
        b = skipping.update(Dump(k + 1, d.ie, d.qe, d.ip, d.qp, d.il, d.ql, 0))
        assert a == b and a.epoch == k
    for name in ("doppler", "cn0", "epoch", "rate_offset"):
        assert getattr(whole, name) == getattr(skipping, name)


def test_the_module_states_the_contract():
    text = inspect.getdoc(loop)
    for words in ("3,603,745,997", "3,603,746,008", "4,576,824,585", "binary64", "rint"):
        assert words in text
    assert inspect.getdoc(channel.nco_step) and inspect.getdoc(channel.code_step)
