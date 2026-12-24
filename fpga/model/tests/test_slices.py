"""A recording played to a channel in slices, with nothing between them, is one stream: a
board that holds a part of a recording at a time plays it so, the sample valid low while
the next part is loaded."""

from itertools import pairwise

import numpy as np
import pytest
from pyrx.codes import CA_CHIP_RATE, gps_ca
from pyrx.signalspec import L5

from fpgamodel.channel import Channel, code_step, nco_step
from fpgamodel.quantize import code_bits

FS = 24e6
PERIOD = 24_000  # samples of a code period
N = 5 * PERIOD + 10_000


def _l1() -> Channel:
    ch = Channel(code_bits(gps_ca(7)))
    ch.set_steps(nco_step(6.0e6 + 1234.5, FS), code_step(CA_CHIP_RATE, FS))
    ch.set_phase(0x1234_5678, 0x9ABC_DEF0, 2000)
    ch.enabled = True
    return ch


def _l5() -> Channel:
    ch = Channel(
        code_bits(L5.code(18)), code_len=L5.code_length, data_bits=code_bits(L5.data_code(18))
    )
    ch.sample_iq = True
    ch.set_steps(nco_step(-250.0, FS), code_step(L5.chip_rate, FS))
    ch.set_phase(0x0F0F_0F0F, 0x1357_9BDF, 26_000)
    ch.enabled = True
    return ch


def _state(ch: Channel):
    return ch.carr_acc, ch.code_acc, ch.chip_q, ch.sample_count, ch.epoch, ch.measurement()


@pytest.mark.parametrize("make", [_l1, _l5], ids=["l1", "l5"])
def test_a_channel_fed_in_slices_equals_one_stream(make):
    codes = np.random.default_rng(11).integers(0, 4, size=N, dtype=np.uint8)
    one = make()
    whole = one.run(codes)
    assert len(whole) >= 5 and whole[0].sample < PERIOD  # the first period starts in its middle
    d1, d2 = whole[0].sample, whole[1].sample  # the samples taken at the first two dumps
    plans = {
        "ends on a dump": [d1],
        "ends a sample before a dump": [d1 - 1],
        "ends a sample after a dump": [d1 + 1],
        "slices of one sample around a dump": [d1 - 1, d1, d1 + 1, d2 - 1, d2, d2 + 1],
        "ends in the middle of a period": [d1 // 2, d1 + PERIOD // 3, d2 + PERIOD // 2],
        "several lengths": [1, 8, 1000, 30_000, 30_001, 77_777, N - 1],
        "started again with nothing between": [0, 0, d1, d1, d1, 50_000, 50_000],
    }
    for name, bounds in plans.items():
        ch = make()
        dumps = []
        for a, b in pairwise([0, *bounds, N]):
            dumps += ch.run(codes[a:b])
        # every sum, the dump counts and the sample counts, and the state it is left in
        assert dumps == whole, name
        assert _state(ch) == _state(one), name
