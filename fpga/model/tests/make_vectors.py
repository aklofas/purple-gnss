"""Make the edge vectors: small dump streams whose inputs are made by hand, one for each
edge of the loops' arithmetic and sequence that a recording does not reach or does not
reach on purpose.

    python fpga/model/tests/make_vectors.py [OUT]

writes `OUT/<name>.stream` (default: the `vectors` directory beside this file), version 2
records. A vector's inputs are what the loop is given: the sums of each dump, the count of
dumps lost before it and whether the commit before it was late. They are written here from
`scripted`; the loop's fields of each record are filled by the model. What each vector is
for, and the events it must show, is in `test_vectors.py`, which is not derived from the
vectors.

A vector's file names no sources and no tools: it is committed with the loop that filled
it, and the same script gives the same bytes on the C library that filled them, glibc
2.39. A loop's doubles pass through that library's `atan`, `atan2` and `log10`, which
another library may round otherwise in a last place (`fpgamodel.loop` has the contract):
there the words, the flags and the events of a vector are still the loop's, and its
doubles and so its bytes need not be.
"""

import sys
from dataclasses import dataclass, replace
from math import cos, pi, sin
from pathlib import Path

import numpy as np
import record_streams
import scripted
from pyrx.signalspec import SIGNALS

from fpgamodel import stream
from fpgamodel.channel import Dump

VECTORS = Path(__file__).parent / "vectors"
FS = 24e6
FS_BOARD = 38.4e6
BIG = 2**24  # the largest size of a channel's sum
ORIGIN = 7  # where the scripted secondary codes start
SYNC = 1507  # the epoch that then completes the first alignment the search tests
L5, E5A = SIGNALS["L5"], SIGNALS["E5A"]
TRUE_ORIGIN, WRONG_ORIGIN = 1472, 1480  # of the dropped sync's prompts


@dataclass(frozen=True)
class Vector:
    """A loop's start and what it is told: (dump, dumps lost before it, late commit)."""

    signal: str
    prn: int
    told: list
    fs: float = FS
    f_if: float = 0.0
    doppler: float = 250.0
    cn0: float = 45.0
    skip_first: bool = False


MAKERS = {}


def vector(name):
    def register(function):
        MAKERS[name] = function
        return function

    return register


def _plain(dumps) -> list:
    return [(d, 0, False) for d in dumps]


def _gap(dumps, at, lost) -> list:
    return [(d, n, False) for d, n in scripted.gap(dumps, at, lost)]


def _l1(told, **start) -> Vector:
    return Vector("L1CA", 1, told, **{"f_if": 6.0e6, **start})


def _coded(spec, prn, n, polarity=1, **tone) -> list[Dump]:
    """A steady prompt under the signal's secondary code from ORIGIN."""
    dumps = scripted.tone(n, early=300, late=300, **tone)
    return scripted.with_secondary(dumps, spec.secondary(prn), ORIGIN, polarity)


def _with_prompt(d: Dump, ip: int, qp: int) -> Dump:
    return replace(d, ip=ip, qp=qp)


# the pull-in: a ramp of either sign through both stages and into the Costas loop, with the
# prompts 1, j, j in each stage (a quarter turn leaves the angle undefined: nothing moves;
# then no turn at all)
def _ramp(turn: float) -> list:
    dumps = scripted.tone(1010, turn=turn, early=300, late=200)
    for first in (200, 700):
        for count, (ip, qp) in zip(range(first, first + 3), ((1000, 0), (0, 1000), (0, 1000))):
            dumps[count - 1] = _with_prompt(dumps[count - 1], ip, qp)
    return _plain(dumps)


@vector("l1-ramp-up")
def _():
    return _l1(_ramp(0.05))


@vector("l1-ramp-down")
def _():
    return _l1(_ramp(-0.05))


@vector("l5-ramp-up")
def _():
    return Vector("L5", 18, _ramp(0.05))


@vector("l5-ramp-down")
def _():
    return Vector("L5", 18, _ramp(-0.05))


# the DLL: one window of ten dumps with more early than late power, between equal ones; the
# rate offset it makes is in the code word of the next ten results and gone after them
def _impulse() -> list:
    dumps = scripted.tone(40, early=500, late=500)
    for count in range(11, 21):
        dumps[count - 1] = replace(dumps[count - 1], ie=800)
    return _plain(dumps)


@vector("l1-early-late")
def _():
    return _l1(_impulse())


@vector("l5-early-late")
def _():
    return Vector("L5", 18, _impulse())


# a first partial dump with the largest sums on every tap: it is skipped, and the loop is
# the one that never saw it
def _partial() -> list:
    first = Dump(1, BIG, -BIG, BIG, BIG, -BIG, BIG, 0, BIG, -BIG)
    return _plain([first, *scripted.tone(30, turn=0.02, first=2, early=300, late=200)])


@vector("l1-first-partial")
def _():
    return _l1(_partial(), skip_first=True)


@vector("l5-first-partial")
def _():
    return Vector("L5", 18, _partial(), skip_first=True)


# lost dumps. The early sum grows through each 10 ms window, so a part of a window is
# not a window in small
def _turning(n: int) -> list[Dump]:
    dumps = scripted.tone(n, turn=0.03, early=300, late=200)
    return [replace(d, ie=300 + 30 * (d.epoch % 10)) for d in dumps]


@vector("l1-gap-1")
def _():
    return _l1(_gap(_turning(220), 100, 1))


@vector("l1-gap-100")
def _():
    return _l1(_gap(_turning(350), 100, 100))


@vector("l1-gap-101")
def _():  # one more than the loop rides through: the track ends, and stays ended
    return _l1(_gap(_turning(205), 100, 101))


@vector("l1-gap-stage")
def _():  # across the pull-in's stage change, epochs 495 to 504
    return _l1(_gap(_turning(620), 494, 10))


@vector("l1-gap-window")
def _():  # across a lock window's close, epochs 995 to 1005 (a turning prompt has a C/N0)
    return _l1(_gap(_turning(1100), 994, 11))


@vector("l1-gap-hold")
def _():  # six dumps of a 10 ms window lost after the pull-in, epochs 1031 to 1036
    return _l1(_gap(_turning(1060), 1030, 6))


@vector("l1-gap-first")
def _():  # five dumps lost before the partial first one
    dumps = [Dump(6, 5, 5, 99, 99, 5, 5, 0), *scripted.tone(20, turn=0.03, first=7)]
    return _l1([(dumps[0], 5, False), *_plain(dumps[1:])], skip_first=True)


@vector("l1-gap-all-ones")
def _():  # a lost count of 2^32 - 1
    lost = 0xFFFFFFFF
    after = scripted.tone(3, turn=0.03, first=11 + lost)
    return _l1([*_plain(_turning(10)), (after[0], lost, False), *_plain(after[1:])])


@vector("l5-gap-search")
def _():  # three dumps lost in the search, before its sync: the search starts again
    return Vector("L5", 18, _gap(_coded(L5, 18, 1700), 1502, 3))


@vector("l5-gap-sum")
def _():  # four dumps lost across the end of a 20 ms sum, epochs 1546 to 1549
    return Vector("L5", 18, _gap(_coded(L5, 18, 1640), 1545, 4))


# the sync and the data symbols: the sync's epoch is not a multiple of 20, the sums count
# from the epoch after it, and a symbol 0 stands at +j of the pilot for L5 and at -j for E5a
def _symbols(spec, prn, polarity, n, bits) -> Vector:
    dumps = _coded(spec, prn, n, polarity)
    code, epochs = spec.data_secondary(prn), spec.symbol_epochs
    dumps = scripted.with_data(dumps, code, SYNC, polarity, bits, epochs, spec.data_axis)
    return Vector(spec.name, prn, _plain(dumps))


@vector("l5-symbols-plus")
def _():
    return _symbols(L5, 18, 1, 1580, [0, 1, 1, 0, 1, 0, 0])


@vector("l5-symbols-minus")
def _():
    return _symbols(L5, 18, -1, 1580, [0, 1, 1, 0, 1, 0, 0])


@vector("e5a-symbols-plus")
def _():
    return _symbols(E5A, 8, 1, 1590, [0, 1, 1, 0])


@vector("e5a-symbols-minus")
def _():
    return _symbols(E5A, 8, -1, 1590, [0, 1, 1, 0])


# a sync on a wrong alignment: dropped with its tenth coasted sum; and what the rule
# leaves, a wrong alignment one of whose first ten sums is taken
def _wrong(n: int, unequal) -> Vector:
    code = L5.secondary(1)
    prompts = (scripted.wrong_alignment(k, code, TRUE_ORIGIN, WRONG_ORIGIN, unequal) for k in range(n))
    dumps = [Dump(k + 1, 500, 0, ip, 0, 500, 0, 0) for k, ip in enumerate(prompts)]
    return Vector("L5", 1, _plain(dumps), doppler=0.0)


@vector("l5-dropped-sync")
def _():
    return _wrong(1760, ((1400, 1500),))


@vector("l5-wrong-sync-stands")
def _():
    return _wrong(1820, ((1400, 1500), (1690, 1790)))


# the 20 ms sums after the sync, sum j made of the epochs SYNC + 1 + 20 j and the 19 after:
# coherence at, just below and just above the limit of a fifth, and phase errors on both
# sides of 0.35 cycle of either sign; the sums between are whole
@vector("l5-sums")
def _():
    dumps = _coded(L5, 18, SYNC + 16 * 20)
    code = L5.secondary(18)

    def chip(count: int) -> int:
        return int(code[(count - 1 - ORIGIN) % len(code)])

    def remake(j: int, prompt) -> None:
        for n in range(20):
            count = SYNC + 1 + 20 * j + n
            ip, qp = prompt(n)
            dumps[count - 1] = _with_prompt(dumps[count - 1], chip(count) * ip, chip(count) * qp)

    # four prompts of twenty: the sum's power is exactly a fifth of twenty times theirs
    remake(2, lambda n: (1000, 0) if n < 4 else (0, 0))
    # the same with a unit on the other axis in the sixteen, which cancels in the sum
    remake(4, lambda n: (1000, 0) if n < 4 else (0, 1 if n % 2 else -1))
    # and with a unit more in the sum
    remake(6, lambda n: (1000, 0) if n < 4 else (1 if n == 4 else 0, 0))
    for j, cycles in ((8, 0.34), (10, 0.36), (12, -0.34), (14, -0.36)):
        angle = 2.0 * pi * cycles
        remake(j, lambda n, a=angle: (round(1000 * cos(a)), round(1000 * sin(a))))
    return Vector("L5", 18, _plain(dumps))


# windows without power, and a dead input from the first dump
@vector("l1-no-power")
def _():
    dumps = scripted.tone(3000, early=300, late=200)
    dumps = [Dump(d.epoch, 0, 0, 0, 0, 0, 0, 0) if 1000 < d.epoch <= 2000 else d for d in dumps]
    return _l1(_plain(dumps))


@vector("l1-zeros")
def _():
    return _l1(_plain([Dump(count, 0, 0, 0, 0, 0, 0, 0) for count in range(1, 3001)]))


@vector("l5-zeros")
def _():
    return Vector("L5", 18, _plain([Dump(count, 0, 0, 0, 0, 0, 0, 0) for count in range(1, 3001)]))


# sums at the channel's limit on every tap, and a pilot's 20 ms sums of them (its prompt in
# phase, as the search asks)
@vector("l1-limits")
def _():
    dumps = []
    for count in range(1, 21):
        a, b = (BIG, -BIG) if count % 2 else (-BIG, BIG)
        dumps.append(Dump(count, a, b, b if count % 3 else a, a, b, a, 0))
    return _l1(_plain(dumps))


@vector("l5-limits")
def _():
    dumps = scripted.tone(1550, size=BIG)
    dumps = scripted.with_secondary(dumps, L5.secondary(18), ORIGIN)
    dumps = [replace(d, ie=BIG, qe=-BIG, il=-BIG, ql=BIG, ipd=-BIG, qpd=BIG) for d in dumps]
    return Vector("L5", 18, _plain(dumps))


# a sum at the channel's limit is taken (the dump counted 10); one count past it ends
# the track (the dump counted 20)
@vector("l1-past-limit")
def _():
    dumps = scripted.tone(30, size=100_000, turn=0.05)
    dumps[9] = replace(dumps[9], ie=BIG, qp=-BIG)
    dumps[19] = replace(dumps[19], ql=-BIG - 1)
    return _l1(_plain(dumps))


# a 20 ms sum whose parts are too large for their squares to be doubles (I = -191,271,811
# and Q = 275,633,683: the sum of the two squares and their difference, formed of doubles,
# are both off in the last place). It is the last sum before the second lock window closes,
# so that both are in that window's lock value
@vector("l5-sum-power")
def _():
    dumps = _coded(L5, 18, 2000)
    code = L5.secondary(18)
    for n in range(20):
        count = SYNC + 1 + 20 * 23 + n
        chip = int(code[(count - 1 - ORIGIN) % len(code)])
        ip, qp = (-9_563_601, 13_781_687) if n == 0 else (-9_563_590, 13_781_684)
        dumps[count - 1] = _with_prompt(dumps[count - 1], chip * ip, chip * qp)
    return Vector("L5", 18, _plain(dumps))


# noise alone: the window of the pull-in is not judged on phase, the two after it are bad,
# and the track ends with the third; two dumps more find it ended
@vector("l1-noise")
def _():
    return _l1(_plain(scripted.noise(3002, 300, seed=1)))


# the board's sample rate, where a word computed in single precision would differ
@vector("l1-38m4")
def _():
    return _l1(_plain(scripted.tone(12, turn=0.02, early=320, late=300)), fs=FS_BOARD, f_if=-6.18e6, doppler=0.1)


def _board(f_if: float, doppler: float) -> Vector:
    told = _plain(scripted.tone(12, turn=0.02, early=320, late=300))
    return Vector("L5", 1, told, fs=FS_BOARD, f_if=f_if, doppler=doppler)


@vector("l5-38m4-iq")
def _():
    return _board(0.0, 0.0)


@vector("l5-38m4-real")
def _():
    return _board(5.25e6, 1517.8)


@vector("l5-38m4-inverted")
def _():
    return _board(-6.75e6, 1517.8)


# two commits that reached the channel late
@vector("l1-late-commit")
def _():
    told = _plain(_turning(30))
    for index in (5, 20):
        told[index] = (told[index][0], 0, True)
    return _l1(told)


def make(name: str) -> tuple[stream.Header, np.ndarray]:
    """The header and the records of the vector `name`: its inputs as written here, the
    loop's fields from the model."""
    v = MAKERS[name]()
    header = stream.Header(
        version=2,
        signal=v.signal,
        prn=v.prn,
        fs=v.fs,
        f_if=v.f_if,
        doppler0=v.doppler,
        cn0_0=v.cn0,
        skip_first=v.skip_first,
        sources=("00" * 32, "00" * 32),
        tools="",
    )
    records = np.zeros(len(v.told), dtype=stream.RECORD_V2)
    for record, (d, lost, late) in zip(records, v.told):
        record["count"], record["lost"], record["late"] = d.epoch, lost, late
        record["sums"] = (d.ie, d.qe, d.ip, d.qp, d.il, d.ql, d.ipd, d.qpd)
    return header, stream.replay(record_streams.loop_of(header), records)


def main(argv=None) -> None:
    out = Path(argv[0]) if argv else VECTORS
    out.mkdir(exist_ok=True)
    for name in MAKERS:
        header, records = make(name)
        stream.write(out / f"{name}.stream", header, records)
        print(f"{name}: {len(records)} records")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
