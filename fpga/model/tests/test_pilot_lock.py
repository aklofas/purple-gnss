"""The pilot loop's loss rule and coast flag on directed dumps, without a recording: a seed
made by hand at the start of a 1 s window and prompts of a chosen pattern."""

import cmath
import math

import pytest
from pyrx.signalspec import L5
from pyrx.tracking import CN0_LOST, CarrierLoop

from fpgamodel.channel import Dump
from fpgamodel.loop import PilotSeed, PilotTracker

FS = 24e6
PRN = 18
SEC = L5.secondary(PRN)
K0 = 4000  # the seed's epoch: a 1 s window and, with the origin at 0, a 20 ms sum start here
WINDOW = 1000  # dumps per C/N0 window


def chip(k: int) -> int:
    return int(SEC[k % len(SEC)])


# the prompt of epoch k, before the secondary code is wiped
PROMPTS = {
    # in phase at one magnitude: phase lock 1, and with no noise the C/N0 estimate stays
    "clean": lambda k: complex(1000 * chip(k), 0),
    # in phase at magnitudes 1 % apart: phase lock 1 and a C/N0 estimate far above the limit
    "steady": lambda k: complex((1010 if k % 2 else 990) * chip(k), 0),
    # all the power in quadrature: phase lock -1 at an unchanged C/N0
    "quadrature": lambda k: complex(0, 1000 * chip(k)),
    # every other prompt missing: phase lock 1, and the moments read no signal at all
    "alternating": lambda k: complex(1000 * chip(k) * (k % 2), 0),
    "silent": lambda k: 0j,
    # in phase, but each 20 ms sum cancels: power in the prompts and none in the sums
    "canceling": lambda k: complex(1000 * chip(k) * (1 if k % 20 < 10 else -1), 0),
}


def tracker(cn0: float = 40.0) -> PilotTracker:
    seed = PilotSeed(
        epoch=K0, doppler=100.0, cn0=cn0, sec_origin=0, sec_polarity=1,
        carrier=CarrierLoop(fade_ref=1e6), coh_acc=0j, coh_pow=0.0, coh_n=0,
        sum_e=0.0, sum_l=0.0, rate_offset=0.0,
    )  # fmt: skip
    return PilotTracker(L5, PRN, FS, 0.0, seed=seed)


def feed(tr: PilotTracker, pattern: str, n: int = WINDOW) -> None:
    for _ in range(n):
        k = tr.epoch
        p = PROMPTS[pattern](k)
        tr.update(Dump(k + 1, 100, 0, int(p.real), int(p.imag), 100, 0, 0))


def test_an_update_returns_the_steps_of_the_doppler_it_just_set():
    # prompts 0.3 rad off the carrier: each 20 ms sum moves the Doppler at its last dump,
    # and the words that dump's update returns hold the move
    tr = tracker()
    returned = [tr.steps()]
    for _ in range(40):
        k = tr.epoch
        p = 1000 * chip(k) * cmath.exp(0.3j)
        returned.append(tr.update(Dump(k + 1, 100, 0, p.real, p.imag, 100, 0, 0)).steps)
        assert returned[-1] == tr.steps()
    assert [n for n in range(1, 41) if returned[n] != returned[n - 1]] == [20, 40]


def test_two_windows_out_of_phase_lock_end_the_track_at_the_second():
    tr = tracker()
    feed(tr, "quadrature")
    assert tr.locked and tr.phase_lock == -1.0 and tr.cn0 == 40.0  # one bad window
    feed(tr, "quadrature", WINDOW - 1)
    assert tr.locked
    feed(tr, "quadrature", 1)
    assert not tr.locked and tr.epoch == K0 + 2 * WINDOW


def test_a_good_window_clears_the_bad_window_before_it():
    tr = tracker()
    for pattern in ("quadrature", "clean", "quadrature"):
        feed(tr, pattern)
        assert tr.locked, pattern
    assert tr.phase_lock == -1.0
    feed(tr, "quadrature")
    assert not tr.locked


def test_two_windows_of_low_cn0_end_the_track_in_phase_lock():
    tr = tracker(cn0=38.0)
    feed(tr, "alternating")
    # the estimate moves halfway to a window's own, and a window without signal reads 10 dB-Hz
    assert tr.locked and tr.cn0 == 24.0 < CN0_LOST and tr.phase_lock == 1.0
    feed(tr, "alternating")
    assert not tr.locked and tr.cn0 == 17.0 and tr.phase_lock == 1.0


def test_a_window_of_good_cn0_clears_the_low_one_before_it():
    tr = tracker(cn0=38.0)
    feed(tr, "alternating")  # 24 dB-Hz: bad
    feed(tr, "steady")
    assert tr.cn0 > 45.0
    feed(tr, "alternating")
    assert tr.cn0 > CN0_LOST  # halfway down again: not bad yet
    feed(tr, "alternating")
    assert tr.locked and tr.cn0 < CN0_LOST  # the first bad window of a new run
    feed(tr, "alternating")
    assert not tr.locked


@pytest.mark.parametrize("pattern, fading", [("silent", True), ("canceling", False)])
def test_windows_without_power_in_their_sums_keep_lock(pattern, fading):
    # pyrx's convention, kept here so that the two agree: a window whose coherent sums hold no
    # power has no phase-lock indicator (0 / 0), and a comparison with it is false; without
    # noise in the prompts the C/N0 estimate stays where it was. Neither test fails, so such
    # windows are not bad, however many follow, while the estimate they leave, 40 dB-Hz
    # here, is above the loss limit. The two patterns are sums handed to the tracker: all
    # zero, and prompts that cancel within each window.
    tr = tracker()
    for _ in range(3):
        feed(tr, pattern)
        assert tr.locked and tr.cn0 == 40.0 and math.isnan(tr.phase_lock)
        assert tr.coasting and tr.fading is fading and tr.doppler == 100.0


def test_the_coast_flag_follows_the_sums_at_their_last_dump():
    # one 20 ms sum without signal in a clean track: the hold sees the fade at the end of
    # the 10 ms window inside it, the loop coasts when that sum completes and takes the next
    tr = tracker()
    changes = []
    state = (tr.coasting, tr.fading)
    for _ in range(400):
        feed(tr, "silent" if K0 + 100 <= tr.epoch < K0 + 120 else "clean", 1)
        if (tr.coasting, tr.fading) != state:
            state = (tr.coasting, tr.fading)
            changes.append((tr.epoch - K0, *state))
    assert changes == [
        (110, False, True),
        (120, True, True),
        (130, True, False),
        (140, False, False),
    ]
    assert tr.locked and tr.doppler == 100.0
