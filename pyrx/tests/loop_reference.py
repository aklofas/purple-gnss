"""The carrier loop's arithmetic written out on complex prompts, without a call into
`pyrx.tracking`'s functions of real inputs: those functions, and the class that wraps
them, are held to this bit for bit."""

import struct
from dataclasses import dataclass, fields
from math import atan, atan2, pi

import numpy as np

from pyrx.codes import CA_PERIOD
from pyrx.tracking import B_PLL, COAST_COHERENCE, FADE_HOLD, FADE_REF_GAIN


@dataclass
class ComplexLoop:
    err_phase_prev: float = 0.0
    phase_acc: float = 0.0
    fade_sum: float = 0.0
    fade_ref: float = 0.0
    fading: bool = False
    coasting: bool = False

    def fade_window(self, prompt: complex, closes_window: bool) -> None:
        self.fade_sum += abs(prompt) ** 2
        if closes_window:
            self.fading = self.fade_ref > 0.0 and self.fade_sum < FADE_HOLD * self.fade_ref
            self.fade_ref = (
                self.fade_sum
                if self.fade_ref == 0.0
                else self.fade_ref + FADE_REF_GAIN * (self.fade_sum - self.fade_ref)
            )
            self.fade_sum = 0.0

    def update(self, prompt: complex, closes_window: bool) -> tuple[float, float]:
        t = CA_PERIOD
        self.fade_window(prompt, closes_window)
        if prompt.real == 0.0:
            return 0.0, np.nan
        err_phase = atan(prompt.imag / prompt.real) / (2.0 * pi)
        w = B_PLL / 0.7845
        if not self.fading:
            self.phase_acc += w * w * w * err_phase * t
        increment = (
            2.4 * w * (err_phase - self.err_phase_prev)
            + 1.1 * w * w * err_phase * t
            + self.phase_acc * t
        )
        self.err_phase_prev = err_phase
        return increment, err_phase

    def update_coherent(self, total: complex, power: float, dt: float) -> tuple[float, float]:
        w = B_PLL / 0.7845
        n = round(dt / CA_PERIOD)
        if not (power > 0.0 and abs(total) ** 2 >= COAST_COHERENCE * n * power):
            increment = -2.4 * w * self.err_phase_prev + self.phase_acc * dt
            self.err_phase_prev = 0.0
            self.coasting = True
            return increment, np.nan
        err_phase = atan2(total.imag, total.real) / (2.0 * pi)
        if self.coasting:
            increment = 2.4 * w * (err_phase - self.err_phase_prev) + self.phase_acc * dt
        else:
            if not self.fading:
                self.phase_acc += w * w * w * err_phase * dt
            increment = (
                2.4 * w * (err_phase - self.err_phase_prev)
                + 1.1 * w * w * err_phase * dt
                + self.phase_acc * dt
            )
        self.err_phase_prev = err_phase
        self.coasting = False
        return increment, err_phase


def bits(*values) -> bytes:
    """The values' bytes as doubles: equal bytes are equal bits, a nan's included."""
    return struct.pack(f"<{len(values)}d", *values)


def state(loop) -> bytes:
    """Every field of a loop as bytes; the two classes have the same fields."""
    return bits(*(float(getattr(loop, f.name)) for f in fields(ComplexLoop)))
