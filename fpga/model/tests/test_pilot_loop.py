"""The pilot loop on the model channel: the sample convention it needs, the code start a
dump gives, and its step words."""

from copy import deepcopy

import baseline
import freeze_set
import numpy as np
import pytest
import record_streams
from conftest import capture_file
from pyrx.samples import SampleFile
from pyrx.signalspec import E5A

from fpgamodel.channel import Channel, code_step
from fpgamodel.loop import (
    EV_COAST,
    EV_SUM,
    EV_SYNC,
    Epoch,
    PilotTracker,
    StepResult,
    code_start_time,
    track_model,
)
from fpgamodel.quantize import to_iq_sign

FS = 24e6
FROZEN = "loops/frozen"
RECORDING = freeze_set.source("parked", "L5")  # zero IF
# the secondary codes are found 1.5 to 1.6 s in; the two runs part 2 s after that, where
# the loop's rate estimate has settled, and last 1 s
TO_PARTING = 3.6  # s
SETTLED = 2000  # epochs after the sync
BLOCK = 6_000_000  # samples


def _codes(samples, first: int, n: int, conjugate: bool = False) -> np.ndarray:
    """1-bit I/Q codes of `n` of pyrx's samples from `first` on, or of their conjugates."""
    parts = []
    for start in range(first, first + n, BLOCK):
        x = samples.read(start, min(BLOCK, first + n - start))
        parts.append(to_iq_sign(np.conj(x) if conjugate else x))
    return np.concatenate(parts)


class _Watched:
    """A tracker that notes each dump's prompt power, the epoch at which the secondary code
    was found, and of each coherent sum completed whether the loop coasted on it."""

    def __init__(self, tracker):
        self.tracker = tracker
        self.power, self.coasted, self.sync = [], [], None

    def update(self, dump):
        result = self.tracker.update(dump)
        self.power.append(float(dump.ip) ** 2 + float(dump.qp) ** 2)
        if result.events & EV_SYNC:
            self.sync = result.epoch
        if result.events & EV_SUM:
            self.coasted.append(bool(result.events & EV_COAST))
        return result


@pytest.mark.parametrize("name, coasted_of_50", [("parked-L5-18", 50), ("parked-E5A-08", 49)])
@pytest.mark.needs_captures(FROZEN, RECORDING.name)
def test_the_conjugate_sample_convention_makes_the_pilot_loop_coast(captures, name, coasted_of_50):
    # the I/Q bits are the signs of pyrx's complex sample; taken from the conjugate (the
    # recording's Q byte as it stands) the signal turns the other way, at minus its Doppler:
    # the 1 ms prompts lose most of their power (measured 9.2 and 10.6 dB) and nearly every
    # 20 ms sum carries no signal, so the loop coasts. One loop from the acquisition to two seconds past its
    # sync on pyrx's samples, then a second of either kind on a copy of it
    acq = baseline.read(capture_file(captures, f"{FROZEN}/acq/parked.acq"))
    samples = SampleFile(capture_file(captures, RECORDING.name), FS, RECORDING.iq)
    first, n = freeze_set.first_sample("parked"), round(TO_PARTING * FS)
    ch, tracker = record_streams.started(name, acq)
    start = _Watched(tracker)
    track_model(ch, start, _codes(samples, first, n))
    assert start.sync is not None and tracker.epoch >= start.sync + SETTLED
    assert tracker.locked and not any(start.coasted[-50:])
    runs = []
    for conjugate in (False, True):
        watched = _Watched(deepcopy(tracker))
        track_model(deepcopy(ch), watched, _codes(samples, first + n, round(FS), conjugate))
        runs.append(watched)
    right, conjugate = runs
    ratio_db = 10 * np.log10(np.mean(conjugate.power) / np.mean(right.power))
    print(
        f"{name}: {sum(conjugate.coasted)} of {len(conjugate.coasted)} sums of the conjugate "
        f"run coasted, its prompt power {ratio_db:+.2f} dB"
    )
    assert len(right.coasted) == len(conjugate.coasted) == 50
    assert sum(right.coasted) == 0
    # measured 50 and 49 of 50
    assert abs(sum(conjugate.coasted) - coasted_of_50) <= 3 and ratio_db < -6.0


class _FixedSteps:
    """A stand-in tracker that leaves the NCOs alone."""

    doppler, locked = 0.0, True

    def __init__(self, steps):
        self._steps = steps

    def update(self, dump):
        return StepResult(0, *self._steps)


@pytest.mark.parametrize("step", [round(10.23 / 24 * 2**34), round(10.23 / 38.4 * 2**34), 2**34 - 1])
def test_code_start_includes_the_quarter_chip_index_after_the_wrap(step):
    # above a quarter chip per sample the code NCO stands up to a chip past the code's start
    # at a dump: the start is the dump's sample less the whole phase, quarter chips included
    words = np.random.default_rng(3).integers(0, 2**32, size=320, dtype=np.uint64)
    ch = Channel(words, code_len=10230)
    phase0 = (4 * 9000 + 2) << 32 | 0x1357_9BDF
    ch.set_steps(0, step)
    ch.set_phase(0, phase0 & (2**32 - 1), phase0 >> 32)
    ch.enabled = True
    history = track_model(ch, _FixedSteps((0, step)), np.zeros(130_000, dtype=np.uint8))
    assert len(history) >= 3
    chip_rate = step / 2**34 * FS
    period = 10230 << 34
    assert max(e.code_frac_q for e in history) > 1.0  # the index after the wrap is not 0
    for m, e in enumerate(history, start=1):
        crossed = (m * period - phase0) / step / FS  # s, the closed form's crossing
        assert abs(code_start_time(e, FS, chip_rate) - crossed) < 1e-12
        assert isinstance(e, Epoch) and 0.0 <= e.code_frac_q < 4.0


def test_pilot_tracker_steps_follow_the_signal():
    doppler, offset = -1234.5, 0.75
    tracker = PilotTracker(E5A, 8, FS, 0.0, doppler)
    tracker.rate_offset = offset  # chips per second, as the DLL leaves it
    carr, code = tracker.steps()
    assert carr == round(doppler / FS * 2**32) % 2**32
    rate = E5A.chip_rate * (1.0 + doppler / E5A.carrier) + offset
    assert code == code_step(rate, FS) and code >> 32 == 1
    assert code != PilotTracker(E5A, 8, FS, 0.0, doppler).steps()[1]
