"""What the pilot benches rest on beside the simulator. Where they take the model's loop
over: after the secondary sync that stands, never after one that was dropped, and with a
plain failure when the recording ends first. And how they count a loop's coasted sums. No
simulator and no recording: the model's loop on prompts made by hand."""

from types import SimpleNamespace

import numpy as np
import pytest
from pyrx.samples import read_samples
from pyrx.signalspec import L5

from fpgamodel.channel import Channel, Dump
from fpgamodel.loop import EV_COAST, EV_SYNC, EV_SYNC_DROPPED, PilotTracker
from fpgamodel.quantize import to_iq_sign
from tb.support import FS, SyncWait, count_coasts, run_to_handover, sample_blocks

AFTER = 2000
SEC = L5.secondary(18)


def _waited(prompt, n=6000):
    """The model's pilot loop on `n` dumps whose in-phase prompt is `prompt(epoch)`, with
    the benches' wait beside it: (the epochs of the syncs, of the drops, of the hand-over)."""
    tracker, wait = PilotTracker(L5, 18, FS, 0.0, 0.0, 45.0), SyncWait(AFTER)
    synced, dropped, over = [], [], []
    for e in range(1, n + 1):
        r = tracker.update(Dump(e, 0, 0, prompt(e), 0, 0, 0, 0, 0, 0))
        assert not r.ended
        synced += [e] if r.events & EV_SYNC else []
        dropped += [e] if r.events & EV_SYNC_DROPPED else []
        if wait.over(r):
            over.append(e)
            assert (r.sync_polarity, r.sync_origin) == (1, synced[-1] - len(SEC))
    return synced, dropped, over


def _code(e) -> int:
    return 1000 * int(SEC[(e - 1) % len(SEC)])


def test_a_sync_that_stands_is_handed_over_after_the_wait():
    assert _waited(_code) == ([1500], [], [1500 + AFTER])


def test_a_dropped_sync_is_not_handed_over():
    # prompts of nothing from the sync on: its first ten sums all coast and it is dropped.
    # The loop stays locked by its last windows, and the wait from the first sync would
    # have handed over an unsynced loop at 3500
    synced, dropped, over = _waited(lambda e: _code(e) if e <= 1500 else 0)
    assert (synced, dropped, over) == ([1500], [1700], [])


def test_a_sync_after_a_dropped_one_starts_the_wait_anew():
    # the signal back from epoch 2001 on, its code on another alignment
    def prompt(e):
        return _code(e) if e <= 1500 else 0 if e <= 2000 else _code(e + 7)

    synced, dropped, over = _waited(prompt)
    assert synced[0] == 1500 and dropped == [1700] and len(synced) == 2
    assert 2020 < synced[1] < 3500 - AFTER + 1000 and over == [synced[1] + AFTER]


def test_a_coasted_sum_is_counted_once_and_the_last_of_a_dropped_sync_too():
    # one sum of nothing at 3 s: one coast, whose level stays up for the 20 dumps to the
    # next sum. And prompts of nothing from the sync on: ten coasted sums, the tenth on the
    # dump that drops the sync and has the level down again
    for prompt, coasts, level in (
        (lambda e: 0 if 3000 < e <= 3020 else _code(e), 1, 20),
        (lambda e: _code(e) if e <= 1500 else 0, 10, 180),
    ):
        tracker = PilotTracker(L5, 18, FS, 0.0, 0.0, 45.0)
        coasted, results = 0, []
        for e in range(1, 3200):
            results.append(tracker.update(Dump(e, 0, 0, prompt(e), 0, 0, 0, 0, 0, 0)))
            coasted = count_coasts(coasted, results[-1])
        assert coasted == coasts == sum(bool(r.events & EV_COAST) for r in results)
        assert sum(r.coasting for r in results) == level


def test_the_blocks_are_the_recording_s_whole_samples(tmp_path):
    # 1,250 samples and a byte without its partner, 400 at a time: three blocks and the rest
    path = tmp_path / "iq.bin"
    rng = np.random.default_rng(3)
    path.write_bytes(rng.integers(-3, 4, 2 * 1250 + 1, dtype=np.int8).tobytes())
    blocks = list(sample_blocks(path, 400))
    assert [len(b) for b in blocks] == [400, 400, 400, 50]
    assert np.array_equal(np.concatenate(blocks), to_iq_sign(read_samples(path, FS, True)))
    assert [len(b) for b in sample_blocks(path, 1250)] == [1250]


class _SyncedAt:
    """A loop that keeps the channel's words and says its code is found at one dump."""

    def __init__(self, at: int, steps: tuple[int, int]):
        self.at, self.words = at, steps

    def update(self, d: Dump):
        events = EV_SYNC if d.epoch == self.at else 0
        polarity = int(d.epoch >= self.at)
        return SimpleNamespace(epoch=d.epoch, events=events, ended=0, steps=self.words, sync_polarity=polarity)


@pytest.mark.parametrize("short", [0, 1])
def test_a_recording_that_ends_before_the_hand_over_says_so(short):
    # a channel of a 16-chip code at a quarter chip a sample: a dump every 64 samples. The
    # sync at dump 5 and a wait of 10: the hand-over is the dump that sample 960 completes,
    # the last of a recording of 960 samples, in its last block of 160
    ch = Channel(np.zeros(1, dtype=np.uint32), code_len=16)
    steps = (0, 2**32)
    ch.set_steps(*steps)
    ch.set_phase(0, 0, 0)
    ch.enabled = True
    codes = np.zeros(960 - short, dtype=np.uint8)
    blocks = [codes[i : i + 400] for i in range(0, len(codes), 400)]
    if short:
        with pytest.raises(AssertionError, match="the recording ended before the hand-over"):
            run_to_handover(_SyncedAt(5, steps), ch, blocks, 10)
        return
    handover = run_to_handover(_SyncedAt(5, steps), ch, blocks, 10)
    assert (handover.count, handover.first) == (15, 960)
