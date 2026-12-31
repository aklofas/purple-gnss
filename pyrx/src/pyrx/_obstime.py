"""Time mapping of the observations: the code starts of a track, the transmit times its
subframes or another channel give them, the receiver clock, and a pilot's time from its
satellite's L1 C/A channel or from its own secondary code. `pyrx.observables` holds the
account of the rules and re-exports every name here."""

from math import floor

import numpy as np

from pyrx.codes import CA_PERIOD
from pyrx.gpstime import WEEK_S, full_week
from pyrx.lnav import PREAMBLE
from pyrx.navdecode import LnavResult
from pyrx.tracking import TrackResult

TRAVEL_TIME_NOMINAL = 0.068  # s, light time to the nearest satellite, sets the receiver clock
# s a pilot's code start may lie from the L1 channel's code period grid: the two bands'
# paths through a front end differed by 0.1 microsecond on the two front ends measured, and
# a pilot locked on something else lands anywhere in the millisecond
ANCHOR_TOLERANCE = 1e-6
# s: a pilot that takes its time from its secondary code (`SignalSpec.time_source`) needs one
# at least this long. The travel times of the satellites in view span some 30 ms, and the
# receiver clock is right within 20
SECONDARY_TIME = 0.100
# s of the receiver clock: the lower end of the code length in which such a pilot's travel
# time is taken. The clock is the latest GPS transmit time at sample 0 plus
# TRAVEL_TIME_NOMINAL: a GPS satellite is 67 to 86 ms away, so the clock is up to 18 ms
# behind true time and 1 ms ahead at most. A Galileo satellite is 77 to 97 ms away, the two
# in eccentric orbits 57 to 106 ms: 39 to 107 ms by that clock. The window of 22 to 122 ms
# leaves some 15 ms either side. That holds at sample 0, where the clock is set: later
# receiver times are counted in samples at the nominal rate, so the margin shrinks by the
# sample clock's rate error times the time since (0.06 to 0.16 ppm on the recordings here:
# 26 to 69 h for the 15 ms). A receiver that runs on has to take this clock from its
# current GPS solution
# s: channels whose transmit times at one sample lie no further apart agree on the time.
# GPS satellites are 67 to 86 ms away, so honest channels stand up to 19 ms apart; a time
# tag that is wrong is off by the 6 s of a subframe or more
AGREE_TIME = 0.025
AGREE_MIN = 3  # channels in agreement that outvote those that contradict them
TRAVEL_TIME_MIN = 0.022


def code_starts(track: TrackResult) -> np.ndarray:
    """Receiver time (s from the source start) at which every epoch's 1 ms of code starts: a
    code period, or a quarter of Galileo E1's."""
    off = (track.code_offset - track.t + CA_PERIOD / 2) % CA_PERIOD - CA_PERIOD / 2
    return track.t + off


def transmit_times(track: TrackResult, lnav: LnavResult) -> np.ndarray:
    """GPS seconds of week at which every epoch's code start was transmitted.

    Counted in the week of the channel's first subframe: subframes decoded after a
    week rollover continue past 604800 rather than restarting at zero.
    """
    if not lnav.subframes:
        raise ValueError("no subframe decoded")
    t0 = np.array([sf.tow_s - sf.epoch * CA_PERIOD for sf in lnav.subframes])
    t0 += WEEK_S * np.round((t0[0] - t0) / WEEK_S)
    if t0.max() - t0.min() > 1e-9:
        raise ValueError("inconsistent subframe time tags")
    return t0[0] + np.arange(len(track.t)) * CA_PERIOD


def _polarities(lnav: LnavResult) -> tuple[np.ndarray, np.ndarray]:
    """First-bit epoch of every decoded subframe and whether it came with the data
    polarity opposite to the one frame sync settled on."""
    starts = np.array([sf.epoch for sf in lnav.subframes], dtype=int)
    flipped = np.array([not np.array_equal(sf.bits[:8], PREAMBLE) for sf in lnav.subframes])
    return starts, flipped


def _tagged(tracks, lnavs) -> list[tuple[TrackResult, LnavResult, np.ndarray, np.ndarray]]:
    """Channels with consistent time tags, each with its code starts and transmit times."""
    out = []
    for tr, ln in zip(tracks, lnavs):
        try:
            tt = transmit_times(tr, ln)
        except ValueError:
            continue
        out.append((tr, ln, code_starts(tr), tt))
    return out


def _one_week(out):
    """The channels of `_tagged` with every one's transmit times put in one week, the one
    in which the signals at sample 0 were transmitted."""
    if out:
        at0 = [tt[0] - tc[0] for _, _, tc, tt in out]  # transmit time seen at sample 0
        shifts = WEEK_S * np.round((at0[0] - np.array(at0)) / WEEK_S)
        shifts -= WEEK_S * floor(min(at0 + shifts) / WEEK_S)
        out = [(tr, ln, tc, tt + d) for (tr, ln, tc, tt), d in zip(out, shifts)]
    return out


def _usable(tracks, lnavs) -> list[tuple[TrackResult, LnavResult, np.ndarray, np.ndarray]]:
    """Channels with consistent time tags, each with its code starts and transmit times.

    Every channel's transmit times are put in one week, the one in which the
    signals at sample 0 were transmitted, so a recording that crosses the week
    boundary counts on past 604800 for all channels, whichever side each decoded
    its first subframe on.
    """
    return _one_week(_tagged(tracks, lnavs))


def agreement(values, tolerance: float) -> np.ndarray | None:
    """Which of the values that channels name for one thing agree: a mask of the largest
    set whose members lie within `tolerance` of each other.

    Among three or more values that set needs `AGREE_MIN` members and must be the only one
    of its size; otherwise None, as nothing says which channels are right. One or two
    values stand as they are, unless the two lie further apart, when neither does (a mask
    of False).
    """
    v = np.asarray(values, dtype=float)
    if len(v) < AGREE_MIN:
        return np.full(len(v), bool(np.ptp(v) <= tolerance) if len(v) else True)
    order = np.argsort(v, kind="stable")
    s = v[order]
    # the size of the set that begins at each value, in ascending order
    sizes = np.array([np.count_nonzero(s[i:] - s[i] <= tolerance) for i in range(len(s))])
    size = int(sizes.max())
    if size < AGREE_MIN or np.count_nonzero(sizes == size) > 1:
        return None
    first = int(sizes.argmax())
    mask = np.zeros(len(v), dtype=bool)
    mask[order[first : first + size]] = True
    return mask


def _majority(chans, values, tolerance: float, what: str, form: str) -> np.ndarray:
    """`agreement` of what the channels name; ValueError where it leaves none of them."""
    keep = agreement(values, tolerance)
    if keep is None or (len(keep) and not keep.any()):
        pairs = zip(chans, values, strict=True)
        named = ", ".join(f"PRN {c[0].prn} {form.format(v)}" for c, v in pairs)
        text = f"the channels contradict each other on {what}, with no majority of three"
        raise ValueError(f"{text}: {named}")
    return keep


def _origin_week(ln: LnavResult, tt: np.ndarray) -> int | None:
    """The week of a channel's time origin by its first subframe 1, None without one: a
    subframe 1 decoded past the rollover carries the next week's number."""
    for sf in ln.subframes:
        if sf.sf_id == 1:
            return full_week(sf.fields["wn"]) - int(tt[sf.epoch] // WEEK_S)
    return None


def _around_the_week(at0: np.ndarray) -> np.ndarray:
    """Times that channels count each in a week of its own, moved by whole weeks into the
    week that begins at the one which follows the widest gap between them around the week:
    times that agree are then never on both sides of the place where the count starts
    over, whichever channel comes first. Times in one week already stay as they are."""
    m = at0 % WEEK_S
    order = np.argsort(m, kind="stable")
    first = order[np.argmax((m[order] - np.roll(m[order], 1)) % WEEK_S)]
    after = (m - m[first]) % WEEK_S  # how far each lies after it, around the week
    return at0 + WEEK_S * np.round((at0[first] + after - at0) / WEEK_S)


def _agreeing(tracks, lnavs) -> list[tuple[TrackResult, LnavResult, np.ndarray, np.ndarray]]:
    """`_usable` without the channels that contradict an agreeing majority (`agreement`)
    on the transmit time at sample 0, within `AGREE_TIME`, or on the week of the time
    origin, among the channels with a subframe 1: a subframe can pass parity with changed
    bits, and one such channel would set the clock or the date for all. Raises ValueError
    where the channels contradict each other and nothing says which are right."""
    chans = _tagged(tracks, lnavs)
    if not chans:
        return chans
    at0 = _around_the_week(np.array([tt[0] - tc[0] for _, _, tc, tt in chans]))
    keep = _majority(chans, at0, AGREE_TIME, "the time at sample 0", "at {:.3f} s")
    timed = [c for c, k in zip(chans, keep, strict=True) if k]
    chans = _one_week(timed)
    weeks = [_origin_week(ln, tt) for _, ln, _, tt in chans]
    voters = [i for i, week in enumerate(weeks) if week is not None]
    named = [chans[i] for i in voters], [weeks[i] for i in voters]
    keep = _majority(*named, 0, "the week", "week {}")
    out = {i for i, k in zip(voters, keep, strict=True) if not k}
    if not out:
        return chans
    # the week in which the count starts is that of the channels kept: one left out here
    # has no say in it
    return _one_week([c for i, c in enumerate(timed) if i not in out])


def receiver_time0(tracks: list[TrackResult], lnavs: list[LnavResult]) -> float:
    """GPS seconds of week assigned to sample 0 of the recording.

    In the week in which the signals at sample 0 were transmitted;
    `make_observables` moves the origin on by a week when every observation epoch
    falls past the boundary. Channels that contradict an agreeing majority of the others
    have no say (`agreement`).
    """
    chans = _agreeing(tracks, lnavs)
    if not chans:
        raise ValueError("no channel with a decoded subframe")
    return _time0(chans)


def _time0(chans) -> float:
    t_tx0 = [tt[0] - tc[0] for _, _, tc, tt in chans]
    return round(max(t_tx0) + TRAVEL_TIME_NOMINAL, 3)


def _weeks_on(first: int, interval: float) -> int:
    """Whole weeks between the time origin's week and the first epoch (index `first` on the
    grid): 1 when every epoch lies past the week boundary, so that `tow` restarts."""
    return floor(first * interval / WEEK_S)


def _pilot_time0(starts: np.ndarray, l1: list[tuple[np.ndarray, np.ndarray]]) -> float | None:
    """Transmit time of a pilot segment's epoch 0 from its code starts and the (code starts,
    transmit times) of the L1 segments of its satellite; None without a consistent anchor.

    At every pilot code start inside an L1 segment the L1 transmit time, rounded to the code
    period, is that code start's transmit time. All of them must name the same time for
    epoch 0, each within ANCHOR_TOLERANCE of the grid.
    """
    origins = []
    for tc, tt in l1:
        k = np.nonzero((starts >= tc[0]) & (starts < tc[-1]))[0]
        if not len(k):
            continue
        j = np.searchsorted(tc, starts[k], side="right") - 1
        t_tx = tt[j] + (starts[k] - tc[j]) / (tc[j + 1] - tc[j]) * CA_PERIOD
        periods = np.rint(t_tx / CA_PERIOD)
        if np.max(np.abs(t_tx - periods * CA_PERIOD)) > ANCHOR_TOLERANCE:
            return None
        origins.append(periods - k)
    if not origins:
        return None
    origins = np.concatenate(origins)
    if np.any(origins != origins[0]):
        return None
    return float(origins[0]) * CA_PERIOD


def _secondary_time0(tr: TrackResult, starts: np.ndarray, rx0: float, period: float) -> float:
    """Transmit time of a pilot segment's epoch 0 from its own secondary code of `period` s.

    The code start that carries secondary chip 0 was transmitted at a multiple of the
    period, so epoch 0's code start left `sec_origin` epochs of 1 ms before one (an epoch
    is a code period of E5a and a quarter of E1's). Which multiple
    follows from the receiver time `rx0 + starts[0]` at which it arrived: the one that puts
    the travel time in [TRAVEL_TIME_MIN, TRAVEL_TIME_MIN + period).
    """
    travel = rx0 + starts[0] + tr.sec_origin * CA_PERIOD  # plus a whole number of periods
    multiple = floor((travel - TRAVEL_TIME_MIN) / period)
    return (multiple * round(period / CA_PERIOD) - tr.sec_origin) * CA_PERIOD


def pilot_transmit_times(
    track: TrackResult, l1: list[tuple[TrackResult, LnavResult]]
) -> np.ndarray | None:
    """Seconds of week at which every code start of a pilot segment was transmitted, from
    the L1 segments (with their decodes) of the same satellite on the same sample clock, in
    the week those segments alone put the signals at sample 0 in; None when no L1 segment
    with a time tag overlaps it or the overlap is not consistent."""
    chans = _usable([tr for tr, _ in l1], [ln for _, ln in l1])
    time0 = _pilot_time0(code_starts(track), [(tc, tt) for _, _, tc, tt in chans])
    return None if time0 is None else time0 + np.arange(len(track.t)) * CA_PERIOD
