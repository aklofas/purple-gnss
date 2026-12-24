"""The recordings, slices and signals the reference tracks and the loops' dump streams are
made on. One table, read by the generators and by every test of them.

`parked`: the two band recordings of 2021-12-26, whole. Nothing fades in them: no dump is
held, no coherent sum coasts and no track is lost. `drive`: a minute of the car-roof drive
from 210 s on, which passes an obstruction at 222 s: there the loops hold, coast and lose
(from 200 s on every satellite is lost within seconds, which shows nothing else).

The satellites of a set are those the acquisition finds on the slice's first milliseconds;
a track's name is `<set>-<signal>-<prn>`.
"""

from dataclasses import dataclass

FS = 24e6  # samples per second, every recording of the sets


@dataclass(frozen=True)
class Recording:
    name: str  # under the captures directory
    iq: bool
    f_if: float  # Hz


@dataclass(frozen=True)
class Set:
    recordings: dict[str, Recording]  # by band
    t_start: float  # s into the recordings
    duration: float | None  # s; None to the end
    signals: tuple[str, ...]  # tracked by pyrx
    loop_signals: tuple[str, ...]  # of those, the ones the channel's loops track
    expected: dict[str, int]  # satellites the acquisition found when the set was chosen


BAND = {"L1CA": "L1", "E1": "L1", "L5": "L5", "E5A": "L5"}
ACQ_WINDOW = {"L1CA": 0.010, "E1": 0.020, "L5": 0.020, "E5A": 0.020}  # s of samples searched

SETS = {
    "parked": Set(
        recordings={
            "L1": Recording("L1_20211226_082401_24MHz_I.bin", False, 6.0e6),
            "L5": Recording("L5_20211226_082401_24MHz_IQ.bin", True, 0.0),
        },
        t_start=0.0,
        duration=None,
        signals=("L1CA", "L5", "E5A", "E1"),
        loop_signals=("L1CA", "L5", "E5A"),
        expected={"L1CA": 7, "L5": 5, "E5A": 7},
    ),
    "drive": Set(
        recordings={
            "L1": Recording("sky/20261103_031515_carroof-driving/ch1.bin", False, 6.0e6),
            "L5": Recording("sky/20261103_031515_carroof-driving/ch2.bin", True, 0.0),
        },
        t_start=210.0,
        duration=60.0,
        signals=("L1CA", "L5", "E5A"),
        loop_signals=("L1CA", "L5", "E5A"),
        expected={"L1CA": 7, "L5": 4, "E5A": 7},
    ),
}


def source(set_name: str, band: str) -> Recording:
    """The recording of a set's band (`L1` or `L5`)."""
    return SETS[set_name].recordings[band]


def first_sample(set_name: str) -> int:
    """The index, in its recordings, of a set's first sample."""
    return round(SETS[set_name].t_start * FS)


def track_name(set_name: str, signal: str, prn: int) -> str:
    return f"{set_name}-{signal}-{prn:02d}"


def parse(name: str) -> tuple[str, str, int]:
    """(set, signal, PRN) of a track's name."""
    set_name, signal, prn = name.split("-")
    if set_name not in SETS or signal not in SETS[set_name].signals or not prn.isdigit():
        raise ValueError(f"{name} is no track of the sets")
    return set_name, signal, int(prn)


def satellites(acq: dict) -> list[tuple[str, int]]:
    """(signal, PRN) of every satellite in a set's acquisition results (the fields of its
    `.acq` file), in the file's order."""
    return [(s.decode(), int(p)) for s, p in zip(acq["signal"], acq["prn"])]


def tracks(set_name: str, acq: dict, loops_only: bool = False) -> list[str]:
    """The names of a set's tracks: one per satellite of its acquisition results; with
    `loops_only`, those of the signals the channel's loops track."""
    signals = SETS[set_name].loop_signals if loops_only else SETS[set_name].signals
    return [track_name(set_name, s, p) for s, p in satellites(acq) if s in signals]


def seed(acq: dict, signal: str, prn: int) -> tuple[float, float, float]:
    """(code offset in s, Doppler in Hz, C/N0 in dB-Hz) the acquisition found for a satellite."""
    i = satellites(acq).index((signal, prn))
    return float(acq["code_offset"][i]), float(acq["doppler"][i]), float(acq["cn0"][i])
