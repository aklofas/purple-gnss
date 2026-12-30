"""The service program's slots and the step pair it commits after every dump.

The pair is a function of the slot and the dump's count alone, in 32-bit arithmetic, the
same here and in the program (targets/nucleo-h723zg/service.h): the checker replays a run
through the model from it, and a lost dump does not shift the schedule. The carrier step
travels from 2^17 under the slot's own to 2^17 - 64 over it, a turn of the carrier in a
code period of 32,768 samples, so a pair that lands a period late shows in every later
dump; the code step travels from 7.63 parts per million under the slot's own to 7.57 over
it and never leaves its low word.
"""

from dataclasses import dataclass
from functools import cache

import numpy as np
from pyrx.codes import gps_ca
from pyrx.signalspec import L5

from fpgamodel.quantize import code_bits

M32 = 0xFFFFFFFF
SLOTS_MAX = 32
SHORT_LEN, LONG_LEN = 1023, 10230  # chips: GPS L1 C/A, GPS L5
PPM_APART = 40  # a slot's code period is this much longer than the slot's before it
# The shortest code period, in samples for LONG_LEN chips: under a chip per sample, with room.
FLOOR_SAMPLES = 11_000
# The longest: the code step travels 2^-17 of itself either way, which moves a period of
# this many samples by 61, and the checker's replay has 64 samples to spare.
PERIOD_MAX = 8_000_000


def mix(slot: int, count: int) -> int:
    h = ((slot * 0x9E3779B1) ^ (count * 0x85EBCA6B)) & M32
    h ^= h >> 15
    h = (h * 0x2C1B3C6D) & M32
    return h ^ (h >> 12)


def step_pair(slot: int, count: int, carr0: int, code0: int) -> tuple[int, int]:
    """The words for CARR_STEP and CODE_STEP after the slot's dump `count`, around the slot's
    own carrier step and the low word of its code step."""
    h = mix(slot, count)
    carr = (carr0 + (((h & 0xFFF) - 0x800) << 6)) & M32
    code = (code0 + (((h >> 12) & 0xFF) - 0x80) * (code0 >> 24)) & M32
    return carr, code


def period_samples(code_len: int, code_step34: int) -> int:
    """The whole samples of a code period at a code step, which is in chips per sample times
    2^34; the period is that or one sample more."""
    return (code_len << 34) // code_step34


@dataclass(frozen=True)
class Slot:
    k: int
    code_len: int  # chips
    input: int  # 0: real samples, 1: complex
    code: tuple[int, ...]  # 32 chips a word
    data: tuple[int, ...]  # the data code's memory
    carr0: int
    code0: int  # the code step's 34 bits
    carr_phase: int
    code_frac: int
    code_chip: int  # in quarter chips

    def pair(self, count: int) -> tuple[int, int]:
        """The carrier step and the 34-bit code step in effect once the pair sent after dump
        `count` has landed."""
        carr, code = step_pair(self.k, count, self.carr0, self.code0 & M32)
        return carr, (self.code0 & ~M32) | code


@cache
def _codes(long: bool, prn: int, code_len: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """The first code_len chips of a slot's code, and what its data code's memory gets: the
    L5 data code beside the L5 pilot, known words beside a C/A code, which has none."""
    if long:
        code, data = code_bits(L5.code(prn)[:code_len]), code_bits(L5.data_code(prn)[:code_len])
    else:
        code = code_bits(gps_ca(prn)[:code_len])
        data = np.random.default_rng(1023 + prn).integers(0, 2**32, size=len(code), dtype=np.uint64)
    return tuple(map(int, code)), tuple(map(int, data))


def slots(period: int, n_short: int, n_long: int, short_len: int = SHORT_LEN, long_len: int = LONG_LEN) -> list[Slot]:
    """The service's slots: n_short with a C/A code on input 0, then n_long with an L5 pilot
    and its data code on input 1, slot k's code period `period` samples and 40 k parts per
    million more. ValueError for a period the codes or the schedule cannot have."""
    if min(n_short, n_long) < 0 or not 1 <= n_short + n_long <= SLOTS_MAX:
        raise ValueError(f"{n_short} + {n_long} slots: 1 to {SLOTS_MAX} can be served, and no count is negative")
    if period > PERIOD_MAX:
        raise ValueError(f"a code period of {period} samples: the schedule holds one of at most {PERIOD_MAX}")
    if not (4 <= short_len <= SHORT_LEN and 4 <= long_len <= LONG_LEN):
        raise ValueError(f"codes of {short_len} and {long_len} chips: 4 to {SHORT_LEN} and to {LONG_LEN}")
    out = []
    for k in range(n_short + n_long):
        long = k >= n_short
        code_len = long_len if long else short_len
        floor = -(-code_len * FLOOR_SAMPLES // LONG_LEN)
        if period < floor:
            raise ValueError(f"a code period of {period} samples: {code_len} chips need {floor}")
        den = period * (1_000_000 + PPM_APART * k)
        code0 = (2 * (code_len << 34) * 1_000_000 + den) // (2 * den)
        low = code0 & M32
        if low + 127 * (low >> 24) > M32:
            raise ValueError(f"a code period of {period} samples: slot {k}'s code step would leave its low word")
        code, data = _codes(long, k - n_short + 1 if long else k + 1, code_len)
        # the carrier steps of a C/A channel at an intermediate frequency and of a pilot
        # near zero, a different one for every slot
        carr0 = round((0.0031 if long else 0.157) * 2**32) + (k << 20)
        out.append(Slot(k, code_len, int(long), code, data, carr0, code0, mix(k, 0x10000001),
                        mix(k, 0x10000002), mix(k, 0x10000003) % (4 * code_len)))  # fmt: skip
    return out
