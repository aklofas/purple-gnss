"""Dump sequences made by hand, for tests of the loops that need no recording: every sum is
an integer, as a channel's is, and every sequence says what its loop should make of it."""

from math import cos, sin

from fpgamodel.channel import Dump
from fpgamodel.loop import EV_SYNC, PilotTracker


def tone(n, size=1000, turn=0.0, phase=0.0, first=1, early=0, late=0):
    """`n` dumps counted from `first` whose prompt has the magnitude `size` and the phase
    `phase` radians at the dump counted 0, turning `turn` radians a dump; `early` and `late`
    are in-phase sums of those sizes."""
    dumps = []
    for count in range(first, first + n):
        angle = phase + turn * count
        dumps.append(Dump(count, early, 0, round(size * cos(angle)), round(size * sin(angle)), late, 0, 0))
    return dumps


def with_secondary(dumps, code, origin, polarity=1):
    """The dumps with a secondary code on their prompts: each is turned by the chip of its
    epoch (a dump's count less one, as the loops index epochs), of the code that starts at
    the epoch `origin`, times `polarity`."""
    out = []
    for d in dumps:
        chip = int(code[(d.epoch - 1 - origin) % len(code)]) * polarity
        out.append(Dump(d.epoch, d.ie, d.qe, chip * d.ip, chip * d.qp, d.il, d.ql, d.sample, d.ipd, d.qpd))
    return out


def with_data(dumps, code, origin, polarity, symbols, epochs, axis, size=500):
    """The dumps with a data component: symbol n (0 or 1) lasts `epochs` epochs from the
    epoch `origin + n * epochs`, a symbol 0 standing at `axis` (+1j or -1j) times `size`;
    each epoch carries the chip of `code` from `origin`, times `polarity`. Epochs before
    `origin` or past the symbols have no data sum."""
    out = []
    for d in dumps:
        n = (d.epoch - 1 - origin) // epochs
        if not 0 <= n < len(symbols):
            out.append(d)
            continue
        chip = int(code[(d.epoch - 1 - origin) % len(code)]) * polarity
        value = size * chip * (1 - 2 * symbols[n])
        qpd = value * round(axis.imag)
        out.append(Dump(d.epoch, d.ie, d.qe, d.ip, d.qp, d.il, d.ql, d.sample, 0, qpd))
    return out


def gap(dumps, at, lost):
    """The dumps without the `lost` ones from index `at` on, as (dump, dumps lost before it)
    pairs: what a loop is given when the service missed them."""
    kept = dumps[:at] + dumps[at + lost :]
    return [(d, lost if n == at else 0) for n, d in enumerate(kept)]


def wrong_alignment(k, code, true_origin, wrong_origin, unequal, size=1000):
    """The in-phase prompt of the dump of index `k` (its epoch less one) of a signal whose
    secondary code runs from `true_origin`: at a tenth of `size` during the spans of
    `unequal` (pairs of indexes, the second excluded) where its chip differs from that of
    the code from `wrong_origin`. A search that tests the wrong alignment on such prompts
    takes it; once the prompts are of one size its sums cancel."""
    chip = int(code[(k - true_origin) % len(code)])
    weak = chip != int(code[(k - wrong_origin) % len(code)]) and any(a <= k < b for a, b in unequal)
    return chip * (size // 10 if weak else size)


def noise(n, size, seed, first=1):
    """`n` dumps counted from `first` whose six sums are uniform in -size..size, from a
    linear congruential sequence written out here: the same on every machine."""
    state = seed

    def draw():
        nonlocal state
        state = (state * 1103515245 + 12345) % 2**31
        return (state >> 8) % (2 * size + 1) - size

    return [Dump(count, draw(), draw(), draw(), draw(), draw(), draw(), 0) for count in range(first, first + n)]


def synced_pilot(spec, prn, fs, doppler, cn0=45.0, size=1000, taps=100, epochs=4000):
    """A pilot loop from an acquisition's `doppler` and `cn0` that has taken `epochs` clean
    dumps: in-phase prompts of the magnitude `size` under the secondary code that starts at
    epoch 0, early and late sums of `taps` each. It found the code at epoch 1,500; with the
    4,000 epochs of the default a 20 ms sum and a 1 s lock window have just ended. Without a
    phase error, a code error or noise in the prompts, the Doppler and the C/N0 are still
    the start's and the rate offset is zero."""
    loop = PilotTracker(spec, prn, fs, 0.0, doppler, cn0)
    dumps = tone(epochs, size, early=taps, late=taps)
    results = [loop.update(d) for d in with_secondary(dumps, spec.secondary(prn), 0)]
    assert [r.epoch for r in results if r.events & EV_SYNC] == [1500]
    assert (loop.doppler, loop.cn0, loop.rate_offset) == (doppler, cn0, 0.0)
    return loop
