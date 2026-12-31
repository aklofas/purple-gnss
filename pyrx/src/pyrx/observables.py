"""Pseudorange, carrier-phase, Doppler and C/N0 observables at receiver epochs.

Transmit time of GPS L1 C/A: every tracking epoch of such a channel integrates exactly
one code period, so once a subframe has tagged one epoch with its GPS time, the code
start of epoch k was transmitted at `tow_s + (k - sf.epoch) * CA_PERIOD` for every k.
All subframes of a channel must agree on that mapping. The pilots take their time
otherwise (below).

Receiver time: one clock for the whole recording. Sample 0 is assigned the GPS
time `rx0`, the latest transmit time seen at sample 0 plus a nominal travel
time, so pseudoranges come out near their true values and the remaining clock
bias is left to the position solution. Receiver epochs are the instants at which
`rx0 + T` is a multiple of the interval; each channel is sampled there by
interpolating between the two code starts that bracket the epoch. A channel whose
time at sample 0 or whose week contradicts an agreeing majority of three or more
is left out of the run, and a run whose channels contradict each other without
such a majority is refused (`agreement`).

Conventions (RINEX): pseudorange `C_LIGHT * (t_rx - t_tx)`; carrier phase is the
negated accumulated Doppler phase (phase grows with range), less half a cycle
while the Costas loop is locked on inverted data; Doppler is positive for an
approaching satellite, as tracking reports it.

Carrier validity: an epoch whose 1 s window is not phase-locked (the channel's
`phase_lock` below `PLI_LOCKED`, or unknown) has no carrier phase (nan, a blank in
RINEX), as receivers that report a phase-lock flag withhold the phase; its
pseudorange, Doppler and C/N0 stay. RINEX loss-of-lock indicator (value 1, bit 0,
after Pocket SDR's rules): on a channel's first observation and on those within its
first 2 s (a channel's carrier phase starts at its own ambiguity, so a satellite
re-acquired after a gap begins with a slip), on the first observation with a phase
after any epoch without phase lock since the previous one with a phase (an unlocked
window can lie wholly between sparse observations), on an observation when some
`FADE_SPAN` that ends at or after the epoch of the channel's previous observation with a
phase, and before its own epoch, contains `FADE_SLIP` or more of the carrier loop's
integrator hold (a fade: the signal's phase jumps in one and the Costas loop settles on
the nearest half cycle, with every window still reading phase-locked; the flag outlasts
the fade by up to the span, while the loop settles, and says a slip was possible: most
phases that carry it are continuous; a held epoch counts for the phases after its own,
which is the loop's state before that epoch's update), and on the first observation
after the data polarity changed,
that is after a half-cycle slip of the Costas loop; value 2 (bit 1) where the polarity is not
established by a decoded subframe: before the first subframe, from the end of
the last subframe before a polarity change to the start of the first subframe
after it, and where fades leave it open (`_half_cycle_open`): from the first to the last
fade between two subframes of one polarity, and from a fade after the last subframe on,
a run of windows without phase lock counting as a fade does. The bits are kept on an
observation without a phase too, so the slip is reported on the next observation that
has one.

A pilot channel of a second band on the same sample clock (GPS L5 next to L1) decodes
no time of its own. Every one of its epochs is one code period too, so it needs the
transmit time of one code start, and it takes that from the same satellite's L1
channel: both signals leave the satellite together and arrive within a fraction of a
microsecond of each other, so the L1 transmit time at a pilot code start, rounded to
the 1 ms code period, is the pilot's (`pilot_transmit_times`). Its observations begin
once the secondary code is found. Its carrier phase has no half-cycle ambiguity; where
the tracker settled on the inverted pilot the reported phase gets the half cycle back,
and the quarter cycle that aligns L5Q with the band's reference signal L5I (RINEX 3.05
Table A23) is applied here, as a receiver does. The pilot's loop coasts through an outage
on an extrapolation and can return whole cycles away with its window indicator still
high. It returns with the first sum it takes after the coasted ones, and that update
is in the phases after the epoch that completes the sum, so every phase from a coasted
sum to the first one that holds the return is flagged as a slip. A pilot can also slip a
whole cycle with its sums coherent enough to be taken. In a fade null the received phase
can turn a whole cycle within a few sums, the loop following a third of a cycle or more
behind; or it runs past half a cycle from the loop, where the four-quadrant phase of a sum
wraps, and the loop pulls the other way. Either way a sum stands far from the loop's own
phase, so a phase after a sum the loop took at `NEAR_WRAP` or more is flagged as a slip
too. A slip the loop follows with a small phase error (a reflection that outweighs the
direct path for a moment) shows in neither rule.

A pilot whose secondary code lasts 100 ms (Galileo E5a, and Galileo E1, whose 4 ms code
the tracker follows in 1 ms epochs) needs no other channel for its time: the code start
that carries secondary chip 0 left the satellite at a multiple of 100 ms, and the receiver
clock says which (`_secondary_time0`). Its phase is aligned as its signal description
says. Two such pilots of one satellite, tracked independently, must name the same
transmit time; where they stand more than `PILOT_AGREEMENT` apart neither is reported.
"""

from dataclasses import dataclass
from math import ceil, floor, isfinite

import numpy as np

# the helpers live in two private modules; every name of theirs stays importable from here
from pyrx._obsquality import (  # noqa: F401
    COAST_RETURN,
    FADE_SLIP,
    FADE_SPAN,
    LLI_HALF_CYCLE,
    LLI_SLIP,
    NEAR_WRAP,
    SUBFRAME_EPOCHS,
    _carrier_state,
    _coasting,
    _faded,
    _fades,
    _half_cycle_open,
    _near_wrap,
    _unlocked,
)
from pyrx._obstime import (  # noqa: F401
    AGREE_MIN,
    AGREE_TIME,
    ANCHOR_TOLERANCE,
    SECONDARY_TIME,
    TRAVEL_TIME_MIN,
    TRAVEL_TIME_NOMINAL,
    _agreeing,
    _around_the_week,
    _majority,
    _one_week,
    _origin_week,
    _pilot_time0,
    _polarities,
    _secondary_time0,
    _tagged,
    _time0,
    _usable,
    _weeks_on,
    agreement,
    code_starts,
    pilot_transmit_times,
    receiver_time0,
    transmit_times,
)
from pyrx.codes import CA_PERIOD
from pyrx.gpstime import C_LIGHT, WEEK_S
from pyrx.navdecode import LnavResult
from pyrx.observations import Epoch, Observation, Observations
from pyrx.signalspec import SIGNALS, SignalSpec
from pyrx.tracking import PLI_LOCKED, TrackResult

T_LOCK = 2.0  # s into a channel over which its observations carry the slip flag
# s two pilots of one satellite that each took their time from their own secondary code
# may stand apart in transmit time at one instant: the bands' paths through a front end
# make a tenth of a microsecond, and the ionosphere delays E5a against E1 by 0.43 ns per
# TEC unit along the path, another tenth to a quarter under a heavy ionosphere (300 to
# 560 units); a secondary code found wrongly makes a millisecond or more
PILOT_AGREEMENT = 1e-6


@dataclass(frozen=True)
class Run:
    """What the observations of one recording share, made once by `prepare`: the L1 C/A
    channels with a time tag, each as (track, decode, code starts, transmit times) with the
    transmit times in one week; the receiver clock; and the epoch grid."""

    chans: list[tuple[TrackResult, LnavResult, np.ndarray, np.ndarray]]
    rx0: float  # GPS seconds of week assigned to sample 0 (`receiver_time0`)
    interval: float  # s; epoch i of the grid is the receiver time i * interval
    first: int  # the grid's first and last index inside the channels' span
    last: int
    weeks_on: int  # whole weeks from the week of `rx0` to the first epoch
    origin_week: int | None  # the week of `rx0` from a decoded subframe 1, None without one

    def week(self, week: int | None) -> int | None:
        """The week of the first epoch: the one given, else the decoded one, else None."""
        if week is None and self.origin_week is not None:
            return self.origin_week + self.weeks_on
        return week


def prepare(
    tracks: list[TrackResult],
    lnavs: list[LnavResult],
    interval: float = 1.0,
    rx0: float | None = None,
) -> Run | None:
    """The receiver clock and the epoch grid of a recording from its L1 C/A channels; None
    when no channel has a consistent time tag. `rx0` gives the clock at sample 0 (GPS
    seconds of the week in which the signals there were transmitted) in place of the one
    computed from the channels. A channel that contradicts an agreeing majority on the time
    at sample 0 or on the week is left out (`agreement`). Raises ValueError for a track of
    another signal than L1 C/A, for a clock that is not finite, and where the channels
    contradict each other without such a majority."""
    if rx0 is not None and not isfinite(rx0):
        raise ValueError(f"the receiver clock given for sample 0 is not finite: {rx0}")
    for tr in tracks:
        if tr.signal != "L1CA":
            raise ValueError(f"PRN {tr.prn}: {tr.signal} is not an L1 C/A track")
    chans = _agreeing(tracks, lnavs)
    if not chans:
        return None
    # the week of the run's time origin, by the first channel with a subframe 1
    wn = [week for week in (_origin_week(ln, tt) for _, ln, _, tt in chans) if week is not None]
    if rx0 is None:
        rx0 = _time0(chans)
    t_begin = min(tc[int(ln.stream.epoch[0])] for _, ln, tc, _ in chans)
    t_end = max(tc[-1] for _, _, tc, _ in chans)
    first = ceil((rx0 + t_begin) / interval)
    last = floor((rx0 + t_end) / interval)
    return Run(chans, rx0, interval, first, last, _weeks_on(first, interval), wn[0] if wn else None)


def make_observables(
    tracks: list[TrackResult],
    lnavs: list[LnavResult],
    interval: float = 1.0,
    week: int | None = None,
) -> list[Epoch]:
    """Observations of every channel with a decoded subframe at a common epoch grid.

    A channel is used from its first bit-synced epoch on; channels without a
    subframe, or with subframes that disagree on the time tag, are skipped.
    `week` is the week of the first observation epoch; it defaults to the one
    implied by any decoded subframe 1 and stays None when there is none. Raises ValueError
    for a track of another signal than L1 C/A, and where the channels contradict each other
    on the time or the week without an agreeing majority (`prepare`).
    """
    run = prepare(tracks, lnavs, interval)
    return [] if run is None else l1_observables(run, week)


@dataclass
class _Sampled:
    """A segment read at one receiver time."""

    k: int  # the epoch whose code start is the last before it
    f: float  # how far it lies from that code start to the next, 0 to 1
    adr: float  # cycles, the accumulated Doppler phase there
    locked: bool  # epoch k's window is phase-locked
    slip: bool  # a first observation, one in the segment's first T_LOCK, or a window without
    # phase lock since the segment's previous phase


class _Segment:
    """A track segment sampled at receiver times in order: the bracketing of a time by two
    code starts, the interpolation between them, and the ledger of the previous observation
    and the previous one with a phase, which the loss-of-lock rules of both signals read."""

    def __init__(self, tr: TrackResult, starts: np.ndarray, k_min: int):
        self.tr, self.starts, self.k_min = tr, starts, k_min
        self.last_k = -1  # epoch of the previous observation
        self.last_phase_k = -1  # epoch of the previous observation with a phase

    def at(self, t: float) -> _Sampled | None:
        """The segment at `t` (s from the source start); None before epoch `k_min` or
        outside the segment. Reading changes nothing: a row that is then written is told to
        the segment with `observed`, one that is refused is not."""
        tr, tc = self.tr, self.starts
        k = int(np.searchsorted(tc, t, side="right")) - 1
        if k < self.k_min or k + 1 >= len(tc):
            return None
        f = (t - tc[k]) / (tc[k + 1] - tc[k])
        # carrier_phase[k-1] is the accumulated Doppler phase at tc[k], the end of epoch k-1
        adr = tr.carrier_phase[k - 1] + f * (tr.carrier_phase[k] - tr.carrier_phase[k - 1])
        # unlocked (or unknown, nan) at this epoch or at any epoch since the previous
        # observation with a phase: an unlocked window can lie between sparse observations
        # (the slice is empty when several observations fall in one tracking epoch)
        since_phase = tr.phase_lock[self.last_phase_k + 1 : k + 1] >= PLI_LOCKED
        locked = bool(tr.phase_lock[k] >= PLI_LOCKED)
        slip = tr.t[k] - tr.t[0] <= T_LOCK or self.last_k < 0 or not since_phase.all()
        return _Sampled(k, f, adr, locked, bool(slip))

    def since_phase(self, marks: np.ndarray | None, k: int) -> bool:
        """Whether a per-epoch mark (a fade, a coasted sum, a sum near the wrap) is set
        between the previous observation with a phase and epoch k: an event at an epoch is
        the business of the phases after it, the phase of epoch k being the loop's state
        before its update."""
        return marks is not None and bool(marks[max(self.last_phase_k, 0) : k].any())

    def observed(self, s: _Sampled) -> None:
        """Take the row read as `s` for written: the next rows' slip rules count from it."""
        self.last_k = s.k
        if s.locked:
            self.last_phase_k = s.k


def l1_observables(run: Run, week: int | None = None) -> list[Epoch]:
    """`make_observables` on a prepared run."""
    rx0, interval, weeks_on = run.rx0, run.interval, run.weeks_on
    first, last = run.first, run.last
    week = run.week(week)
    per = [(tr, ln, tc, tt, int(ln.stream.epoch[0])) for tr, ln, tc, tt in run.chans]
    polarity = [_polarities(ln) for _, ln, _, _, _ in per]
    faded = [_faded(tr) for tr, _, _, _, _ in per]
    half_open = [
        _half_cycle_open(tr, pol, f) for (tr, *_), pol, f in zip(per, polarity, faded, strict=True)
    ]
    segments = [_Segment(tr, tc, max(k0, 1)) for tr, _, tc, _, k0 in per]
    epochs = []
    for i in range(first, last + 1):
        t = i * interval - rx0
        t_rx = i * interval  # in the week of the time origin, as the transmit times are
        tow = t_rx - weeks_on * WEEK_S
        obs = []
        for c, (tr, ln, _, tt, _) in enumerate(per):
            seg = segments[c]
            at = seg.at(t)
            if at is None:
                continue
            k = at.k
            t_tx = tt[k] + at.f * CA_PERIOD
            inverted, lli = _carrier_state(ln, polarity[c], k, seg.last_k)
            if at.slip or seg.since_phase(faded[c], k):
                lli |= LLI_SLIP
            if half_open[c][k]:
                lli |= LLI_HALF_CYCLE
            phase = -(at.adr + (0.5 if inverted else 0.0)) if at.locked else np.nan
            obs.append(
                Observation(
                    tr.prn,
                    C_LIGHT * (t_rx - t_tx),
                    float(phase),
                    float(tr.doppler[k]),
                    float(tr.cn0[k]),
                    lli,
                )
            )
            seg.observed(at)
        if obs:
            epochs.append(Epoch(week, float(tow), sorted(obs, key=lambda o: o.prn)))
    return epochs


def make_joint_observables(
    tracks: list[TrackResult],
    lnavs: list[LnavResult],
    pilots: list[TrackResult],
    interval: float = 1.0,
    week: int | None = None,
    pilot_signals: tuple[str, ...] = ("L5",),
) -> list[Observations]:
    """The L1 C/A observations of `make_observables` with the pilot segments `pilots` of the
    same recording time beside them: signals `G1C` and those the pilots of `pilot_signals`
    are reported as (`G5Q` for L5, `E1C` for E1, `E5Q` for E5A), in that order.

    The epochs, the receiver clock and every L1 value are `make_observables`'. A pilot
    segment contributes from the epoch after its secondary code was found. An L5 pilot is on
    the time of its satellite's L1 channel, and one without a consistent anchor contributes
    nothing; a pilot with a secondary code of 100 ms takes its time from that code and the
    receiver clock, and where two such pilots of one satellite stand more than
    PILOT_AGREEMENT apart in transmit time, neither is reported. Raises ValueError when the week is unknown (no subframe 1 decoded and
    none given), for a track that is not a pilot of one of `pilot_signals`, for a pilot
    whose signal declares a time source no rule serves, and where the L1 channels
    contradict each other on the time or the week without an agreeing majority
    (`prepare`): a week that is given dates the epochs and replaces neither vote.
    """
    _check_pilots(pilots, pilot_signals)
    run = prepare(tracks, lnavs, interval)
    if run is None:
        return []
    return joint_observables(run, l1_observables(run, week), pilots, pilot_signals)


def _check_pilots(pilots: list[TrackResult], pilot_signals: tuple[str, ...]) -> None:
    for tr in pilots:
        if tr.signal not in pilot_signals or not SIGNALS[tr.signal].pilot:
            wanted = " or ".join(pilot_signals)
            raise ValueError(f"PRN {tr.prn}: {tr.signal} is not an {wanted} pilot track")
        source = SIGNALS[tr.signal].time_source
        if source not in ("l1", "secondary"):
            raise ValueError(f"{tr.signal}: no rule gives a pilot its time from {source!r}")


@dataclass
class _Pilot:
    """A pilot segment prepared for the joint builder."""

    track: TrackResult
    starts: np.ndarray  # its code starts
    time0: float  # the transmit time of its epoch 0
    spec: SignalSpec
    own_time: bool  # that time is from its own secondary code, not from an L1 C/A channel
    coasting: np.ndarray | None  # the per-epoch marks its slip flag reads
    near_wrap: np.ndarray
    segment: _Segment


def _prepared(tr: TrackResult, run: Run) -> _Pilot | None:
    """A pilot segment with its time, by the source its signal declares; None for a segment
    without a secondary sync or without a time."""
    if tr.sec_sync is None:
        return None
    spec = SIGNALS[tr.signal]
    starts = code_starts(tr)
    own_time = spec.time_source == "secondary"
    if own_time:
        period = len(spec.secondary(tr.prn)) * CA_PERIOD
        if period < SECONDARY_TIME:
            raise ValueError(
                f"{tr.signal}: a secondary code of {1e3 * period:.0f} ms is too short "
                f"to give a pilot its time ({1e3 * SECONDARY_TIME:.0f} ms at least)"
            )
        time0 = _secondary_time0(tr, starts, run.rx0, period)
    else:
        l1 = [(tc, tt) for l1_tr, _, tc, tt in run.chans if l1_tr.prn == tr.prn]
        time0 = _pilot_time0(starts, l1)
    if time0 is None:
        return None
    segment = _Segment(tr, starts, tr.sec_sync + 1)
    return _Pilot(tr, starts, time0, spec, own_time, _coasting(tr), _near_wrap(tr), segment)


def joint_observables(
    run: Run,
    epochs: list[Epoch],
    pilots: list[TrackResult],
    pilot_signals: tuple[str, ...] = ("L5",),
) -> list[Observations]:
    """`make_joint_observables` on a prepared run and the L1 epochs `l1_observables` made of
    it, so that a caller holding both forms neither again."""
    _check_pilots(pilots, pilot_signals)
    if not epochs:
        return []
    if epochs[0].week is None:
        raise ValueError("week unknown: no ephemeris decoded and none given")
    rx0, weeks_on = run.rx0, run.weeks_on
    timed = [p for p in (_prepared(tr, run) for tr in pilots) if p is not None]
    signals = ("G1C", *(SIGNALS[name].rinex for name in pilot_signals))
    column = {name: 1 + j for j, name in enumerate(pilot_signals)}
    out = []
    for e in epochs:
        t_rx = e.tow + weeks_on * WEEK_S
        t = t_rx - rx0
        rows = {f"G{o.prn:02d}": [o] + [None] * len(pilot_signals) for o in e.obs}
        sampled = [(p, p.segment.at(t)) for p in timed]
        sampled = [(p, at, p.time0 + (at.k + at.f) * CA_PERIOD) for p, at in sampled if at]
        # the transmit times that the self-timed pilots of each satellite name at this instant
        own: dict[str, list[float]] = {}
        for p, _, t_tx in sampled:
            if p.own_time:
                own.setdefault(f"{p.spec.rinex[0]}{p.track.prn:02d}", []).append(t_tx)
        for p, at, t_tx in sampled:
            tr, spec, seg = p.track, p.spec, p.segment
            sat = f"{spec.rinex[0]}{tr.prn:02d}"
            if p.own_time and max(own[sat]) - min(own[sat]) > PILOT_AGREEMENT:
                continue  # nothing says which of them is wrong
            k = at.k
            slip = at.slip or seg.since_phase(p.coasting, k) or seg.since_phase(p.near_wrap, k)
            lli = LLI_SLIP if slip else 0
            half = 0.5 if tr.sec_polarity < 0 else 0.0
            phase = -(at.adr + half) + spec.phase_align if at.locked else np.nan
            pilot_obs = Observation(
                tr.prn, C_LIGHT * (t_rx - t_tx), float(phase), float(tr.doppler[k]),
                float(tr.cn0[k]), lli,
            )  # fmt: skip
            rows.setdefault(sat, [None] * len(signals))[column[tr.signal]] = pilot_obs
            seg.observed(at)
        sats = tuple(sorted(rows))
        values = np.full((5, len(sats), len(signals)), np.nan)
        values[4] = 0.0
        for i, sat in enumerate(sats):
            for j, o in enumerate(rows[sat]):
                if o is not None:
                    values[:, i, j] = (o.pseudorange, o.carrier_phase, o.doppler, o.cn0, o.lli)
        pr, phase, doppler, cn0, lli = values
        lli = lli.astype(int)
        out.append(Observations(e.week, e.tow, sats, signals, pr, phase, doppler, cn0, lli))
    return out
