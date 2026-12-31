"""Tracking loops closed around the channel's dumps, the way the MCU will close them.

`Tracker` reproduces pyrx.tracking's discriminators and loop constants (FLL pull-in then a
third-order Costas PLL for the carrier, its integrator held while the prompt power is down,
a non-coherent early-minus-late DLL every 10 ms for the code) and
turns them into the NCO step words a channel takes. The pull-in's discriminator, the Costas
loop, its hold and the DLL discriminator are pyrx's own functions, and the loss rule is
pyrx's: two consecutive 1 s windows bad by C/N0 (below CN0_LOST) or, after the pull-in
window, by the phase-lock indicator (cos 2φ of the prompt below PLI_LOCKED, the same sums as
pyrx's). This rule on the C/N0 of difference 3 is the firmware's. Four deliberate
differences from pyrx:

1. pyrx moves its correlation window in time at each DLL update, while a channel can only
   change its code NCO rate, so the DLL output becomes a chip-rate offset applied over the
   following 10 ms, with carrier aiding folded into the code step.
2. Step words written after dump k take effect at dump k + 1, one epoch later than pyrx
   applies its update.
3. pyrx estimates C/N0 from a noise correlator tap the channel does not have; the tracker
   uses the second and fourth moments of the prompt magnitude instead, which data bits and
   the residual carrier of pull-in leave alone.
4. The FLL pull-in is the 1 ms two-stage one (5 Hz, then 2 Hz; `MODEL_L1_PULL_IN`); pyrx
   pulls in on 2 ms then 5 ms coherent sums, so the two Dopplers agree only from the
   handover on.

`PilotTracker` is the loop of a pilot signal (GPS L5, Galileo E5a) from the acquisition on:
the channel dumps every 1 ms code period; the tracker pulls the carrier in on pyrx's pilot
schedule, finds the secondary code in the prompts as pyrx does, and from the sync on removes
the secondary chip from each prompt and runs pyrx's carrier loop on coherent sums of 20 ms.
pyrx's DLL runs every 10 ms throughout, with differences 1 to 3 as above.

The arithmetic
--------------

The step words are the loops' output, and a loop written in another language must give the
same words and the same decisions dump for dump. It does when it keeps to this:

- Every real is binary64, and every operation is rounded once, in the order the source
  writes it: nothing is fused, nothing reassociated, nothing kept in binary32. At
  38.4 MHz binary32 cannot tell -6,180,000 Hz from 0.1 Hz more, whose carrier words are
  3,603,745,997 and 3,603,746,008; and it loses a pilot's 1 Hz of Doppler and 0.125 chip/s
  of DLL offset in the chip rate, whose code word is 4,576,824,585 with them and
  4,576,824,525 without.
- A correlator sum is a signed integer of 25 bits, -B to B - 1 with B = 2^24; the loops
  take +B as well, so a sum is at most B in size.
  What is formed from the sums, with its bound:

      I*I + Q*Q and I*I - Q*Q of a dump; the dot and the      2^49   exact, in binary64 and
        cross product of two dumps                                    in 64-bit integers alike
      a part of a 20 ms sum of prompts                        20 B   an integer
      I*I + Q*Q and I*I - Q*Q of a 20 ms sum                  2^58   formed in 64-bit integers
                                                                      and converted once
      the powers of 10 or 20 dumps, summed                    2^54   a running sum
      a second's powers; their squares; its I*I - Q*Q         2^59, 2^108, 2^58
                                                                      running sums
      I*I + Q*Q and I*I - Q*Q of a second's 20 ms sums        2^64   running sums

  A magnitude is `sqrt` of the exact power, a square of a real is the product `x * x`, and
  a sum over a window is a running sum in binary64 in the order of the dumps. No `hypot`, no
  `pow`, no sum in pairs: each rounds differently.
- The library gives `sqrt`, which IEEE 754 has every library round correctly, and `atan`,
  `atan2` and `log10`, which two libraries may round differently in the last place: a loop
  on another library is held to the words and the decisions, not to the doubles. The rest
  is exact: the conversions, `rint` (to nearest, ties to even; Python's `round`), `fabs`
  and `fmax`.
- The words. The carrier's is `rint((f_if + doppler) / fs * 2^32)` reduced modulo 2^32: a
  negative frequency wraps, and so does the whole turn a frequency just below the sample
  rate rounds to (in C, the signed 64-bit integer of the `rint` converted to an unsigned
  32-bit one). The code's is `rint(chip_rate / fs * 2^34)` with
  `chip_rate = nominal * (1.0 + doppler / carrier) + rate_offset`: 34 bits, and a rate
  that is negative or reaches the sample rate is refused (`channel.nco_step`,
  `channel.code_step`).
- The schedules are tests of the epoch count, an integer from one: the pull-in's stages
  (`MODEL_L1_PULL_IN`: 5 Hz to epoch 499, 2 Hz to epoch 1,000, the Costas loop from 1,001;
  a pilot's is pyrx's, `PILOT_PULL_IN`: 5 Hz to epoch 500, 2 Hz from 502 to 1,000, no
  difference taken at 501), the 10 ms windows (`N_DLL`), the 1 s windows (`N_CN0`) and the
  first epoch a secondary code is searched at (`SEC_SEARCH_FROM`). A pilot's 20 ms sums
  (`N_COH`) and its data symbols count from the epoch after the sync.
- The search for a secondary code reads four sums over the last prompts, all exact
  integers: the code times the in-phase parts, their absolute values, and I*I - Q*Q and
  I*I + Q*Q of the last 100 prompts (under 2^56).
- The state is bounded: a second's powers are two running sums, the last prompts a ring of
  max(secondary code length, 100), a data symbol one running sum.

The updates accept real sums as well (tests feed them pyrx's): those are taken as binary64
and the same expressions are evaluated on them.

Dumps that never came
---------------------

An update is told how many dumps were lost before the one it is given. Up to `GAP_LIMIT`
the loop rides through: its epoch count moves on by that number, so that every schedule and
the secondary chip stay on the signal's time, and the step words stay. What was in progress
and cannot be completed is dropped and starts again on its own grid: the pull-in's previous
prompt (the next difference is skipped), the 10 ms window of the hold and of the DLL (the
window the gap ends in is void: it is not judged and moves nothing at its close, so the
rate offset and the hold's level stay until a whole window closes), a pilot's
20 ms sum and its data symbol (the next begins at the next boundary of the sync's grid),
and the ring the secondary code is searched in, which then needs its full length of prompts
in a row again. A lock window closes at the first dump at or after its scheduled close, that
dump in it, over the dumps it saw. More lost dumps than `GAP_LIMIT` end the track. A step
word that reached the channel late (`late_commit`) changes nothing in a loop: the next
result says so, once.

A sync on trial
---------------

A pilot's secondary sync whose first `SYNC_CONFIRM_SUMS` completed sums all coast is dropped
with the last of them, as in pyrx: such a sync was taken on a wrong alignment, where the
sums cancel. The loop is then the one before a sync again: single prompts from the next
dump, no coast state, the search running again from the next dump on the ring as it stands.
The lock window under way goes on. The data symbols given since that sync are void, and the
result's EV_SYNC_DROPPED tells a reader so. A sum lost to a gap is not one of the count.

What an update returns
----------------------

A `StepResult`: the step words with the Doppler and the rate offset they were made from,
whether the track goes on, the events of this dump alone, the levels, and the values of the
last lock window. A reader of the results needs no state of the loop beside them, and none
of their reals is ever nan: a value that is not valid is +0.0 and its flag says so, so two
loops can be compared result for result, byte for byte.
"""

from dataclasses import dataclass, replace
from math import isfinite, isnan, log10, nan, sqrt
from numbers import Integral
from typing import Protocol

import numpy as np
from pyrx import tracking
from pyrx.codes import CA_CHIP_RATE, CA_PERIOD
from pyrx.signals import L1_FREQ
from pyrx.signalspec import L1CA, SignalSpec
from pyrx.tracking import (
    LOST_WINDOWS,
    PILOT_PULL_IN,
    SEC_SEARCH_FROM,
    SEC_SYNC_LOCK_EPOCHS,
    SYNC_CONFIRM_SUMS,
    T_CN0,
    T_DLL,
    T_PILOT_COH,
    CarrierLoop,
    PullIn,
    coherent_update,
    costas_update,
    dll_update,
    fade_window,
    lock_value,
    secondary_sync,
    symbol_term,
    window_bad,
)

from fpgamodel.channel import Channel, Dump, Measurement, code_step, nco_step

MODEL_L1_PULL_IN = tracking.MODEL_L1_PULL_IN  # the L1 loop's pull-in, in epochs
N_DLL = round(T_DLL / CA_PERIOD)  # dumps a DLL window, a coherent sum, a C/N0 window
N_COH = round(T_PILOT_COH / CA_PERIOD)
N_CN0 = round(T_CN0 / CA_PERIOD)


GAP_LIMIT = 100  # lost dumps in a row a loop rides through
SUM_LIMIT = 1 << 24  # the largest size of a channel's sum

# Why a track has ended
ENDED_NO, ENDED_LOCK, ENDED_GAP, ENDED_CODE_HIGH, ENDED_SUM = 0, 1, 2, 3, 4
# What happened at one dump: a lock window closed; a coherent sum was completed, and the loop
# coasted on it; the secondary code was found, or its sync dropped; dumps were lost before
# this one; the step words of the dump before reached the channel late; a data symbol ended
EV_WINDOW, EV_SUM, EV_COAST, EV_SYNC = 1, 2, 4, 8
EV_SYNC_DROPPED, EV_GAP, EV_LATE, EV_SYMBOL = 16, 32, 64, 128


@dataclass(frozen=True)
class StepResult:
    """What one update of a loop gives.

    `epoch` is the loop's count of the dump, the dumps lost before it counted. A partial
    first dump the loop skipped adds none: its result has 0, or the count of the dumps lost
    before it. `carr_step` (32 bits) and `code_step` (34 bits) are the words for the
    channel, made from `doppler` (Hz) and `rate_offset` (chips per second).

    `ended` is ENDED_NO while the track goes on; otherwise the reason: the lock was lost
    (ENDED_LOCK), too many dumps were lost (ENDED_GAP), the code word's high part is no
    longer the one the channel was started with (ENDED_CODE_HIGH), or a dump held a sum
    larger than a channel's can be (ENDED_SUM: nothing is taken from that dump). The high
    part ends a track because of how the words reach a running channel: a service writes
    two with a dump, the carrier's and the code word's low part, and the high part is a
    write of its own that is not sent then; a tracked rate cannot cross a quarter of the
    sample rate. That result has the new word. An update looks first at whether the loop
    has ended, then at the count of lost dumps, then at the sums, and only then at the
    dump's order, which raises; of two reasons on one dump the first stands. A rate no
    word says raises too, but on a dump that has ended the track for another reason,
    whose result keeps the last words. An update of a loop that has ended changes nothing
    and gives the last result again without its events.

    `events` are the EV_ bits of this dump alone. `sync_origin` and `sync_polarity` are the
    secondary code's, set with EV_SYNC and kept until EV_SYNC_DROPPED, whose result has
    both 0 again; the origin is the index, from 0, of the epoch of the code's first chip:
    the sync's `epoch` less the code's length. `gap` is the count of lost dumps, with
    EV_GAP; `symbol` the data symbol's sum, with EV_SYMBOL.

    `phase_error`, in cycles, is the error this dump's update took, and `phase_valid` says
    that it took one: it does not during the pull-in, on a single prompt without an
    in-phase part (a 20 ms sum without one is taken), between the coherent sums of a pilot,
    or on a sum the loop coasted on. `fading` (the
    integrator is held) and `coasting` (the last coherent sum was not taken) are levels; a
    dropped sync clears `coasting`, on the result that has EV_COAST for its last sum.

    `cn0`, `phase_lock` and `lock_valid` are those of the last lock window closed: before
    the first, the C/N0 the loop was started with and no lock value. A window whose lock
    sums had no power has no lock value either: no prompt had any or, after a pilot's sync,
    no 20 ms sum did. `no_power` counts the consecutive windows without one. The C/N0 is of
    the single prompts and moves in a window of the second kind.
    """

    epoch: int
    carr_step: int
    code_step: int
    doppler: float = 0.0
    rate_offset: float = 0.0
    ended: int = ENDED_NO
    events: int = 0
    sync_origin: int = 0
    sync_polarity: int = 0
    gap: int = 0
    phase_error: float = 0.0
    phase_valid: bool = False
    fading: bool = False
    coasting: bool = False
    cn0: float = 0.0
    phase_lock: float = 0.0
    lock_valid: bool = False
    no_power: int = 0
    symbol: float = 0.0

    @property
    def steps(self) -> tuple[int, int]:
        """(carrier step, code step), as a loop's `steps()` gives them."""
        return self.carr_step, self.code_step


class LoopTracker(Protocol):
    """What `track_model`, the benches and a service need of a loop: the words to start a
    channel with, an update per dump with the count of dumps lost before it, the notice of
    a late commit, and the Doppler and whether the track goes on."""

    doppler: float
    locked: bool

    def steps(self) -> tuple[int, int]: ...

    def update(self, dump: Dump, lost: int = 0) -> StepResult: ...

    def late_commit(self) -> None: ...


def _check_start(fs: float, f_if: float, doppler: float, cn0: float) -> None:
    """Refuse a start no loop can take."""
    if not (isfinite(doppler) and isfinite(cn0)):
        raise ValueError(f"a loop needs a finite Doppler and C/N0, not {doppler} Hz and {cn0} dB-Hz")
    if not isfinite(fs):
        raise ValueError(f"a loop needs a finite sample rate, not {fs} Hz")
    if not abs(f_if + doppler) < 0.5 * fs:
        raise ValueError(
            f"a carrier at {f_if + doppler} Hz is not inside half the sample rate of {fs} Hz"
        )


def _past_limit(dump: Dump) -> bool:
    """A sum of the dump is larger than a channel's can be, or is no number: the bounds of
    the loops' arithmetic rest on that size. The two comparisons, and no size taken: an
    integer type's most negative value has no size in the type, and nothing is true of a
    NaN."""
    for s in (dump.ie, dump.qe, dump.ip, dump.qp, dump.il, dump.ql, dump.ipd, dump.qpd):
        if not -SUM_LIMIT <= s <= SUM_LIMIT:
            return True
    return False


def _sum(x):
    """A correlator sum as the loops take it: the channel's integer as a Python integer,
    whatever integer type it comes in, so that its products are exact; a real sum as
    binary64."""
    if isinstance(x, int):
        return x
    return int(x) if isinstance(x, Integral) else float(x)


def _lost(lost) -> int:
    """The count of lost dumps an update is told, as a Python integer. ValueError for what
    is no count: a negative number, a real one (a whole one too), a count past the 32 bits
    a channel's counter has."""
    if not isinstance(lost, Integral) or not 0 <= lost <= 0xFFFFFFFF:
        raise ValueError(f"the count of lost dumps is a whole number of 32 bits, not {lost!r}")
    return int(lost)


def _words(loop) -> tuple[int, int]:
    """The step words for the result of the update under way. Where no word says the rate,
    `steps` raises, and so does this; but for a track that has ended on this very dump,
    which keeps its last words as the core's does."""
    try:
        return loop.steps()
    except ValueError:
        if not loop.ended or loop.result is None:
            raise
        return loop.result.carr_step, loop.result.code_step


def sum_power(i, q) -> float:
    """I*I + Q*Q of a sum's two parts. Of integers it is exact, below 2^63 for the parts of
    a 20 ms sum, and converted to binary64 once; of reals it is the same expression."""
    return float(i * i + q * q)


@dataclass(frozen=True)
class Epoch:
    """Loop state after one dump: the dump's sample count (up to and including its last
    sample), the Doppler the loop then set, and the code phase (quarter chips: the index
    after the wrap and its fraction) the code NCO held at that sample. The sample count and
    the code phase are the model's own: a dump read from the registers has neither. The
    Doppler is the one the channel takes at its next dump, a period after that sample."""

    sample: int
    doppler: float
    code_frac_q: float


class Tracker:
    """The loops of pyrx's L1 C/A tracker on a channel's dumps. Every dump is one code period
    (the channel's integration length 1): the loop filters, the pull-in and the C/N0 windows
    all step 1 ms per dump, so sums of several periods would run them at the wrong rate.

    `skip_first` drops the first dump: a channel started mid-period by `set_phase` (as
    `compare.start_phase` places it) dumps a partial period first, which the loops must not
    see. The bench and the firmware set it whenever they start a channel that way."""

    def __init__(
        self, fs: float, f_if: float, doppler: float, cn0: float = 45.0, skip_first: bool = False
    ):
        self.fs = fs
        self.f_if = f_if
        self.doppler = float(doppler)
        self.cn0 = float(cn0)
        self.epoch = 0
        self.locked = True  # False once the track has ended, `ended` says why
        self.ended = ENDED_NO
        self.result: StepResult | None = None  # the last update's
        self.phase_lock = nan  # cos 2φ of the prompt over the last completed C/N0 window
        self.rate_offset = 0.0  # chips per second added to the Doppler-scaled chip rate
        self._skip = skip_first
        self._last_epoch: int | None = None
        self._late = False  # a late commit not yet reported
        self._pull = PullIn(MODEL_L1_PULL_IN)
        self._pll = CarrierLoop()  # pyrx's Costas loop and integrator hold
        self._void = False  # the 10 ms window under way was not seen whole
        self._sum_e = self._sum_l = 0.0
        # over the C/N0 window: the prompt's power, its square and its I^2 - Q^2, the dumps
        # counted, and the epoch of its scheduled close
        self._m2 = self._m4 = self._sum_d = 0.0
        self._n_window = 0
        self._close = N_CN0
        self._bad_windows = 0
        self._lock = (0.0, False)  # the last window's lock value and whether it has one
        self._no_power = 0  # the lock windows in a row that had none
        _check_start(fs, f_if, self.doppler, self.cn0)
        self._code_hi = self.steps()[1] >> 32  # the part of the code word a channel keeps

    @property
    def fading(self) -> bool:
        """Whether the PLL's integrator is held over the current 10 ms window."""
        return self._pll.fading

    def chip_rate(self) -> float:
        return CA_CHIP_RATE * (1.0 + self.doppler / L1_FREQ) + self.rate_offset

    def steps(self) -> tuple[int, int]:
        return nco_step(self.f_if + self.doppler, self.fs), code_step(self.chip_rate(), self.fs)

    def late_commit(self) -> None:
        """The step words of the last result reached the channel after its next period had
        begun: the next result says so. Nothing else changes."""
        self._late = True

    def _lose(self, lost: int) -> None:
        """Move on by `lost` dumps that never came and drop what they leave incomplete."""
        self.epoch += lost
        self._pull.restart()
        self._void = self.epoch % N_DLL != 0  # the next dump does not start a 10 ms window
        self._pll.fade_sum = 0.0
        self._sum_e = self._sum_l = 0.0

    def _result(self, epoch: int, events: int, error: float, gap: int = 0) -> StepResult:
        """The result of the update under way: the words of the Doppler and the rate offset
        as they now stand. A code word off the channel's high part ends the track. The
        notice of a late commit goes out with it, in `events`. A track that has ended on
        this dump keeps its reason, and where no word says its rate its last words: the
        lock lost on such a dump ends it for the lock, as it does where a word says it."""
        self._late = False
        carr, code = _words(self)
        if not self.ended and code >> 32 != self._code_hi:
            self.ended = ENDED_CODE_HIGH
        self.locked = not self.ended
        valid = not isnan(error)
        self.result = StepResult(
            epoch=epoch,
            carr_step=carr,
            code_step=code,
            doppler=self.doppler,
            rate_offset=self.rate_offset,
            ended=self.ended,
            events=events,
            gap=gap,
            phase_error=error if valid else 0.0,
            phase_valid=valid,
            fading=self._pll.fading,
            cn0=self.cn0,
            phase_lock=self._lock[0],
            lock_valid=self._lock[1],
            no_power=self._no_power,
        )
        return self.result

    def update(self, dump: Dump, lost: int = 0) -> StepResult:
        """Take one dump, update the loops, return the step result with the next words.
        `lost` is the count of dumps that never came between the last one and this one.

        The schedules count epochs and the FLL differences consecutive prompts, so the
        caller must say what it lost: a dump whose epoch is not the previous one plus one
        plus `lost` raises ValueError, and so does a `lost` that is no count (negative, not
        an integer of some integer type, or past 32 bits). A call that raises has changed
        nothing: a late commit told before it is told with the next result.

        A sum is the channel's integer, in any integer type, or a real number as pyrx's
        prompts are; one that is no number ends the track as one past the limit does.
        """
        if self.ended:
            return replace(self.result, events=0)
        lost = _lost(lost)
        events = EV_LATE if self._late else 0  # told with the result, when one is given
        if lost > GAP_LIMIT:
            self.ended = ENDED_GAP  # nothing is taken from the dump, no count moves
            return self._result(self.epoch, events | EV_GAP, nan, lost)
        if _past_limit(dump):
            self.ended = ENDED_SUM  # nothing is taken from the dump, no count moves
            return self._result(self.epoch, events | (EV_GAP if lost else 0), nan, lost)
        if self._last_epoch is not None and dump.epoch != self._last_epoch + 1 + lost:
            raise ValueError(
                f"dump epoch {dump.epoch} after {self._last_epoch} with {lost} lost: "
                f"the loops need every dump in order, or the count of those lost"
            )
        self._last_epoch = dump.epoch
        if lost:
            self._lose(lost)
            events |= EV_GAP
        if self._skip:
            self._skip = False  # the partial first period: no update, no epoch
            return self._result(self.epoch, events, nan, lost)
        self.epoch = epoch = self.epoch + 1
        ip, qp = _sum(dump.ip), _sum(dump.qp)
        re, im = float(ip), float(qp)
        power = sum_power(ip, qp)
        closes = epoch % N_DLL == 0
        whole = closes and not self._void  # this dump ends a 10 ms window seen whole
        error = nan
        if epoch <= self._pull.last:
            self.doppler += self._pull.step(epoch, re, im)[0]  # a turn, not a phase error
        else:
            # pyrx's own update, so the increments match bit for bit; integer dumps with
            # ip == 0 are routine and skip the discriminator only
            increment, error = costas_update(self._pll, re, im, power, whole)
            self.doppler += increment

        self._sum_e += sqrt(sum_power(_sum(dump.ie), _sum(dump.qe)))
        self._sum_l += sqrt(sum_power(_sum(dump.il), _sum(dump.ql)))
        if whole:
            # pyrx moves t_code by the advance; a window without early or late power moves nothing
            self.rate_offset = dll_update(self._sum_e, self._sum_l)[1] * CA_CHIP_RATE / T_DLL
        if closes:
            self._sum_e = self._sum_l = 0.0
            if self._void:  # a window with dumps lost: nothing of it is used
                self._pll.fade_sum = 0.0
                self._void = False

        # C/N0 every T_CN0 from the moments of the prompt magnitude: for a signal of power S
        # in complex noise of power N, E|z|^2 = S + N and E|z|^4 = S^2 + 4SN + 2N^2, so
        # S = sqrt(2 M2^2 - M4); independent of data bits and of the carrier phase. Noisier
        # than a noise tap near the loss threshold (about 1.6 dB per window at 28 dB-Hz, 0.3 dB
        # at 35), so a satellite near 28 dB-Hz reads below CN0_LOST a few percent of the time;
        # the half-gain smoothing and the two-window rule keep such a reading from ending a track.
        self._m2 += power
        self._m4 += power * power
        self._sum_d += float(ip * ip - qp * qp)
        self._n_window += 1
        if epoch >= self._close:  # the first dump at or after the scheduled close
            n = self._n_window
            self.cn0 = _cn0_from_moments(self.cn0, self._m2 / n, self._m4 / n)
            # the phase-lock indicator as pyrx sums it, in the same order, and its loss rule
            value, valid = self._lock = lock_value(self._sum_d, self._m2)
            self._no_power = 0 if valid else self._no_power + 1
            self.phase_lock = value if valid else nan
            events |= EV_WINDOW
            # the carrier spins by design in the window that holds the pull-in: the first
            # one, as pyrx counts it
            bad = window_bad(self.cn0, self._close > N_CN0, value, valid)
            self._bad_windows = self._bad_windows + 1 if bad else 0
            if self._bad_windows >= LOST_WINDOWS:
                self.ended = ENDED_LOCK
            self._m2 = self._m4 = self._sum_d = 0.0
            self._n_window = 0
            self._close = (epoch // N_CN0 + 1) * N_CN0
        return self._result(epoch, events, error, lost)


def _cn0_from_moments(cn0: float, m2: float, m4: float) -> float:
    """The C/N0 estimate moved halfway to that of one window of 1 ms prompts, given the means
    of their powers and of the powers' squares; unchanged for a window without noise."""
    s = sqrt(max(2.0 * m2 * m2 - m4, 0.0))
    n = m2 - s
    if n > 0.0:
        s = max(s, 0.01 * n)
        cn0 += 0.5 * (10.0 * log10(s / n / CA_PERIOD) - cn0)
    return cn0


class PilotTracker:
    """The loops of a pilot signal on a channel's 1 ms dumps, from the acquisition on. Per
    dump, in pyrx's order:

    - the carrier: the FLL pull-in on single epochs, on pyrx's pilot schedule; then the
      Costas loop with its hold on single prompts until the secondary code is found; from
      the epoch after the sync the prompt goes into the hold's power window and, its
      secondary chip removed, into a coherent sum of 20 ms, and the epoch that completes a
      sum updates the carrier loop (`coasting` says the loop did not take the last sum). A
      sync whose first `SYNC_CONFIRM_SUMS` sums all coast is dropped;
    - the search for the secondary code, while there is none, at every epoch from
      `SEC_SEARCH_FROM` on: pyrx's test of the code against the last in-phase prompts, with
      the phase lock of the last `SEC_SYNC_LOCK_EPOCHS`. The loop keeps those prompts in a
      ring;
    - the code: early and late magnitudes move the rate offset every 10 ms;
    - C/N0 from the moments of the prompt magnitude as in `Tracker`, the phase-lock
      indicator from single prompts before the sync and from the coherent sums after it,
      as pyrx forms it for a pilot, and `Tracker`'s loss rule on pyrx's windows;
    - the data component's symbols, from the first that starts after the sync: each is the
      running sum of `symbol_term` over its epochs, given with EV_SYMBOL at its last.

    The loop starts from an acquisition's `doppler` and `cn0` (`skip_first` drops a partial
    first dump as in `Tracker`). Every dump is one code period, so the signal's code period
    must be 1 ms.

    `epoch` is the count of dumps taken and of those lost before them, pyrx's count of
    epochs before the next dump.
    """

    def __init__(
        self,
        spec: SignalSpec,
        prn: int,
        fs: float,
        f_if: float,
        doppler: float,
        cn0: float = 45.0,
        skip_first: bool = False,
    ):
        if spec.epochs != 1:
            raise ValueError(f"{spec.name}: the loop runs on dumps of one code period of 1 ms")
        self.spec = spec
        self.fs = fs
        self.f_if = f_if
        self.doppler = float(doppler)
        self.cn0 = float(cn0)
        self.epoch = 0
        self.locked = True  # False once the track has ended, `ended` says why
        self.ended = ENDED_NO
        self.result: StepResult | None = None  # the last update's
        self.phase_lock = nan  # cos 2φ of the last whole C/N0 window
        self.rate_offset = 0.0
        self.coasting = False
        self._skip = skip_first
        self._last_epoch: int | None = None
        self._late = False  # a late commit not yet reported
        self._pull = PullIn(PILOT_PULL_IN)
        self._pll = CarrierLoop()
        self._void = False  # the 10 ms window under way was not seen whole
        self._sec = spec.secondary(prn)
        self._n_sec = len(self._sec)
        self._data_sec = spec.data_secondary(prn)
        self._n_data_sec = len(self._data_sec)
        # the last prompts' two parts, in a ring: where the next goes, how many it holds
        self._n_ring = max(self._n_sec, SEC_SYNC_LOCK_EPOCHS)
        self._ring_i = [0] * self._n_ring
        self._ring_q = [0] * self._n_ring
        self._ring_at = self._ring_n = 0
        self._synced = False
        self._sec_origin = self._sec_polarity = 0
        # the coherent sum in progress: its two parts and its prompts' power; the sums are
        # counted from the epoch `_coh_from`, the one after the sync
        self._coh_i = self._coh_q = 0
        self._coh_pow = 0.0
        self._coh_from, self._in_sum = 0, False
        # the sums completed since the sync, to SYNC_CONFIRM_SUMS, and those of them coasted
        self._sync_sums = self._sync_coasts = 0
        self._symbol, self._in_symbol = 0.0, False  # the data symbol in progress
        self._sum_e = self._sum_l = 0.0
        # over the C/N0 window: the prompt's power and its square, the dumps counted, I^2 - Q^2
        # and I^2 + Q^2 of what the lock value is formed from, and the epoch of its scheduled
        # close
        self._m2 = self._m4 = 0.0
        self._n_window = 0
        self._sum_d = self._sum_ps = 0.0
        self._close = N_CN0
        self._bad_windows = 0
        self._no_power = 0  # the lock windows in a row that had no lock value
        self._epoch_chips = spec.code_length // spec.epochs
        self._lock = (0.0, False)  # the last window's lock value and whether it has one
        _check_start(fs, f_if, self.doppler, self.cn0)
        self._code_hi = self.steps()[1] >> 32  # the part of the code word a channel keeps

    @property
    def fading(self) -> bool:
        """Whether the carrier loop's integrator is held over the current 10 ms window."""
        return self._pll.fading

    def chip_rate(self) -> float:
        return self.spec.chip_rate * (1.0 + self.doppler / self.spec.carrier) + self.rate_offset

    def steps(self) -> tuple[int, int]:
        return nco_step(self.f_if + self.doppler, self.fs), code_step(self.chip_rate(), self.fs)

    def late_commit(self) -> None:
        """As `Tracker.late_commit`."""
        self._late = True

    def _lose(self, lost: int) -> None:
        """Move on by `lost` dumps that never came and drop what they leave incomplete."""
        self.epoch += lost
        self._pull.restart()
        self._void = self.epoch % N_DLL != 0  # the next dump does not start a 10 ms window
        self._pll.fade_sum = 0.0
        self._sum_e = self._sum_l = 0.0
        self._in_sum = self._in_symbol = False
        self._ring_n = 0

    def _result(
        self, epoch: int, events: int, error: float, gap: int = 0, symbol: float = 0.0
    ) -> StepResult:
        """The result of the update under way, as `Tracker._result` forms it."""
        self._late = False
        carr, code = _words(self)
        if not self.ended and code >> 32 != self._code_hi:
            self.ended = ENDED_CODE_HIGH
        self.locked = not self.ended
        valid = not isnan(error)
        self.result = StepResult(
            epoch=epoch,
            carr_step=carr,
            code_step=code,
            doppler=self.doppler,
            rate_offset=self.rate_offset,
            ended=self.ended,
            events=events,
            sync_origin=self._sec_origin,
            sync_polarity=self._sec_polarity,
            gap=gap,
            phase_error=error if valid else 0.0,
            phase_valid=valid,
            fading=self._pll.fading,
            coasting=self.coasting,
            cn0=self.cn0,
            phase_lock=self._lock[0],
            lock_valid=self._lock[1],
            no_power=self._no_power,
            symbol=symbol,
        )
        return self.result

    def _search(self) -> int:
        """pyrx's test of the secondary code on the ring: the polarity, or 0 for no sync. The
        code against the last in-phase prompts, one a chip, and the phase lock of the last
        SEC_SYNC_LOCK_EPOCHS prompts; the sums are exact."""
        n, at = self._n_ring, self._ring_at
        match = size = 0
        whole = True
        for j in range(self._n_sec):
            i = self._ring_i[(at - self._n_sec + j) % n]
            match += int(self._sec[j]) * i
            size += abs(i)
            whole = whole and i != 0
        coherent = power = 0
        for j in range(SEC_SYNC_LOCK_EPOCHS):  # in the order of the dumps, as every sum
            i = self._ring_i[(at - SEC_SYNC_LOCK_EPOCHS + j) % n]
            q = self._ring_q[(at - SEC_SYNC_LOCK_EPOCHS + j) % n]
            coherent += i * i - q * q
            power += i * i + q * q
        return secondary_sync(
            float(match) / self._n_sec, float(size) / self._n_sec, float(coherent), float(power), whole
        )

    def update(self, dump: Dump, lost: int = 0) -> StepResult:
        """Take one dump, update the loops, return the step result with the next words.
        `lost` is the count of dumps that never came between the last one and this one, as
        for `Tracker.update`."""
        if self.ended:
            return replace(self.result, events=0)
        lost = _lost(lost)
        events = EV_LATE if self._late else 0  # told with the result, when one is given
        if lost > GAP_LIMIT:
            self.ended = ENDED_GAP  # nothing is taken from the dump, no count moves
            return self._result(self.epoch, events | EV_GAP, nan, lost)
        if _past_limit(dump):
            self.ended = ENDED_SUM  # nothing is taken from the dump, no count moves
            return self._result(self.epoch, events | (EV_GAP if lost else 0), nan, lost)
        if self._last_epoch is not None and dump.epoch != self._last_epoch + 1 + lost:
            raise ValueError(
                f"dump epoch {dump.epoch} after {self._last_epoch} with {lost} lost: "
                f"the loops need every dump in order, or the count of those lost"
            )
        self._last_epoch = dump.epoch
        if lost:
            self._lose(lost)
            events |= EV_GAP
        if self._skip:
            self._skip = False  # the partial first period: no update, no epoch
            return self._result(self.epoch, events, nan, lost)
        k = self.epoch
        self.epoch = epoch = k + 1
        ip, qp = _sum(dump.ip), _sum(dump.qp)
        re, im = float(ip), float(qp)
        power = sum_power(ip, qp)
        closes = epoch % N_DLL == 0
        whole = closes and not self._void  # this dump ends a 10 ms window seen whole
        error, symbol = nan, 0.0
        single = not self._synced  # the carrier loop works on this prompt alone

        # carrier: pyrx's own functions on the same expressions, so the increments match
        if epoch <= self._pull.last:
            self.doppler += self._pull.step(epoch, re, im)[0]  # a turn, not a phase error
        elif single:
            increment, error = costas_update(self._pll, re, im, power, whole)
            self.doppler += increment
        else:
            fade_window(self._pll, power, whole)
            # the data symbol this epoch is part of, on the grid of the secondary code
            at = (k - self._sec_origin) % self.spec.symbol_epochs
            if at == 0:
                self._symbol, self._in_symbol = 0.0, True
            if self._in_symbol:
                chip = int(self._data_sec[(k - self._sec_origin) % self._n_data_sec])
                self._symbol += symbol_term(
                    self.spec, float(_sum(dump.ipd)), float(_sum(dump.qpd)), chip * self._sec_polarity
                )
                if at == self.spec.symbol_epochs - 1:
                    events |= EV_SYMBOL
                    symbol, self._in_symbol = self._symbol, False
            # the 20 ms sum this epoch is part of, on the grid counted from the sync
            at = (k - self._coh_from) % N_COH
            if at == 0:
                self._coh_i = self._coh_q = 0
                self._coh_pow, self._in_sum = 0.0, True
            if self._in_sum:
                chip = int(self._sec[(k - self._sec_origin) % self._n_sec]) * self._sec_polarity
                self._coh_i += chip * ip
                self._coh_q += chip * qp
                self._coh_pow += power
            if self._in_sum and at == N_COH - 1:
                total = sum_power(self._coh_i, self._coh_q)
                increment, error = coherent_update(
                    self._pll, float(self._coh_i), float(self._coh_q), total, self._coh_pow, T_PILOT_COH
                )
                self.doppler += increment
                self.coasting = self._pll.coasting
                events |= EV_SUM | (EV_COAST if self.coasting else 0)
                self._sum_d += float(self._coh_i * self._coh_i - self._coh_q * self._coh_q)
                self._sum_ps += total
                self._in_sum = False
                if self._sync_sums < SYNC_CONFIRM_SUMS:
                    self._sync_sums += 1
                    self._sync_coasts += 1 if self.coasting else 0
                    if self._sync_sums == self._sync_coasts == SYNC_CONFIRM_SUMS:
                        # every sum since the sync coasted: it is dropped. The loop is the
                        # one before a sync again, on single prompts from the next dump,
                        # and has not coasted. No symbol is under way: a sum of the sync's
                        # grid ends where a symbol ends
                        self._synced = False
                        self._sec_origin = self._sec_polarity = 0
                        self._pll.coasting = self.coasting = False
                        events |= EV_SYNC_DROPPED
        if single:  # before the sync the lock value is formed from the prompts
            self._sum_d += float(ip * ip - qp * qp)
            self._sum_ps += power

        # the secondary code against the prompts up to this one; the chip is removed from
        # the next epoch on. Not on the dump that drops a sync: `single` is of its start
        self._ring_i[self._ring_at] = ip
        self._ring_q[self._ring_at] = qp
        self._ring_at = (self._ring_at + 1) % self._n_ring
        if self._ring_n < self._n_ring:
            self._ring_n += 1
        if single and epoch >= SEC_SEARCH_FROM and self._ring_n == self._n_ring:
            polarity = self._search()
            if polarity:
                self._synced = True
                self._sec_origin = k - (self._n_sec - 1)
                self._sec_polarity = polarity
                self._coh_from = k + 1
                self._sync_sums = self._sync_coasts = 0
                events |= EV_SYNC

        self._sum_e += sqrt(sum_power(_sum(dump.ie), _sum(dump.qe)))
        self._sum_l += sqrt(sum_power(_sum(dump.il), _sum(dump.ql)))
        if whole:
            advance = dll_update(self._sum_e, self._sum_l, self._epoch_chips, self.spec.dll_slope)[1]
            self.rate_offset = advance * self.spec.chip_rate / T_DLL
        if closes:
            self._sum_e = self._sum_l = 0.0
            if self._void:  # a window with dumps lost: nothing of it is used
                self._pll.fade_sum = 0.0
                self._void = False

        self._m2 += power
        self._m4 += power * power
        self._n_window += 1
        if epoch >= self._close:  # the first dump at or after the scheduled close
            n = self._n_window
            self.cn0 = _cn0_from_moments(self.cn0, self._m2 / n, self._m4 / n)
            value, valid = self._lock = lock_value(self._sum_d, self._sum_ps)
            self._no_power = 0 if valid else self._no_power + 1
            self.phase_lock = value if valid else nan
            events |= EV_WINDOW
            # the carrier spins by design in the window that holds the pull-in
            bad = window_bad(self.cn0, self._close > N_CN0, value, valid)
            self._bad_windows = self._bad_windows + 1 if bad else 0
            if self._bad_windows >= LOST_WINDOWS:
                self.ended = ENDED_LOCK
            self._m2 = self._m4 = 0.0
            self._n_window = 0
            self._sum_d = self._sum_ps = 0.0
            self._close = (epoch // N_CN0 + 1) * N_CN0
        return self._result(epoch, events, error, lost, symbol)


def track_model(
    ch: Channel,
    tracker: LoopTracker,
    codes: np.ndarray,
    block: int = 12_000,
    strobes: tuple[int, ...] = (),
    latched: list[Measurement] | None = None,
) -> list[Epoch]:
    """Close `tracker` around the model channel over `codes`; returns one Epoch per dump.

    Each run stops at the first dump so its feedback is applied before any later sample,
    whatever the block size. Both trackers step one code period per dump, so a channel that
    integrates over more than one, now or from its next dump on, is refused.

    `strobes` are indexes into `codes` in ascending order: the channel's state before each
    of those samples, as a measurement strobe on it latches it, is appended to `latched`.
    The run ends at the dump whose result says the track has ended, or with the codes:
    `latched` holds an entry for each strobe the run came to, which is fewer than
    `strobes` when it ended before the others."""
    if not ch.enabled:
        raise ValueError("the channel is disabled: it would consume no samples")
    if block <= 0:
        raise ValueError(f"block size {block} would consume no samples")
    if strobes and latched is None:
        raise ValueError("strobes with no list to take the latched states")
    if list(strobes) != sorted(strobes) or (strobes and strobes[0] < 0):
        raise ValueError("the strobes are not sample indexes in ascending order")
    if ch._periods:
        raise ValueError(
            f"the channel carries {ch._periods} code periods of an earlier integration: "
            "its first dump would sum more than one, restart() it first"
        )
    history: list[Epoch] = []
    waiting = list(strobes)
    pos = 0
    while pos < len(codes):
        if ch.integ != 1:
            raise ValueError(
                f"the channel dumps every {ch.integ} code periods: the loops need one per dump"
            )
        while waiting and waiting[0] == pos:
            latched.append(ch.measurement())
            waiting.pop(0)
        end = min(pos + block, waiting[0]) if waiting else pos + block
        before = ch.sample_count
        dumps = ch.run(codes[pos:end], max_dumps=1)
        pos += ch.sample_count - before
        for dump in dumps:
            result = tracker.update(dump)
            ch.set_steps(*result.steps)
            code_q = ch.dump_chip_q + ch.dump_code_frac / 2**32
            history.append(Epoch(dump.sample, result.doppler, code_q))
            if result.ended:
                return history
    return history


def code_start_time(epoch: Epoch, fs: float, chip_rate: float) -> float:
    """Seconds from the data start to the code-period start the channel saw at this dump: the
    quarter chips left in the NCO place it before the next sample."""
    return epoch.sample / fs - epoch.code_frac_q / (4.0 * chip_rate)


def compare_with_pyrx(
    history: list[Epoch] | np.ndarray, ref, fs: float, t_from: float, spec: SignalSpec = L1CA
) -> tuple[float, float]:
    """(Doppler RMS difference in Hz, largest code-start difference in chips) against a pyrx
    TrackResult of the signal `spec`, over the epochs at or after `t_from` seconds. `history`
    is a run's epochs or the records of a dump stream, whose sample counts are the
    recording's. Every one of those epochs is compared, each with a pyrx window of its own:
    a reference that ends before the run does, or starts after `t_from`, is an error, and so
    is a history whose compared epochs do not follow each other window by window (a dump
    missing or out of its place), and a compared epoch whose time, Doppler or code start
    is no number on either side."""
    if isinstance(history, np.ndarray):
        columns = (history[name].tolist() for name in ("sample", "doppler", "chip_q", "code_frac"))
        history = [Epoch(s, d, q + frac / 2**32) for s, d, q, frac in zip(*columns)]
    ref_start = ref.t + ((ref.code_offset - ref.t + 0.5 * CA_PERIOD) % CA_PERIOD) - 0.5 * CA_PERIOD
    dopp, code = [], []
    paired: set[int] = set()
    previous = None
    for e in history:
        t_dump = e.sample / fs
        if t_dump < t_from:
            continue
        j = int(np.argmin(np.abs(ref.t - t_dump)))  # the pyrx window starting at this dump
        if j == 0 or abs(ref.t[j] - t_dump) > 0.5 * CA_PERIOD or j in paired:
            windows = (
                f"start at {ref.t[1]:.4f} to {ref.t[-1]:.4f} s" if len(ref.t) > 1 else "are one"
            )
            raise ValueError(
                f"the dump at {t_dump:.4f} s has no pyrx window of its own: the reference's "
                f"windows {windows}"
            )
        if previous is not None and j != previous + 1:
            raise ValueError(
                f"the dump at {t_dump:.4f} s is in pyrx window {j} and does not follow the "
                f"one before it, in window {previous}: a dump is missing or out of its place"
            )
        paired.add(j)
        previous = j
        # ref.doppler[j] is set after window j, so pyrx ran window j on ref.doppler[j - 1],
        # which it set where this dump's update sets the model's: the two commands are
        # compared. The channel takes its own a dump later, and the sample that ended its
        # period ran on the step set two dumps before: the code start placed with pyrx's
        # rate for the window is an approximation
        chip_rate = spec.chip_rate * (1.0 + ref.doppler[j - 1] / spec.carrier)
        t_model = code_start_time(e, fs, chip_rate)
        dt = (t_model - ref_start[j] + 0.5 * CA_PERIOD) % CA_PERIOD - 0.5 * CA_PERIOD
        dopp.append(e.doppler - ref.doppler[j - 1])
        code.append(abs(dt) * chip_rate)
        if not (isfinite(dopp[-1]) and isfinite(code[-1])):  # a NaN is no maximum's rival
            raise ValueError(
                f"the dump at {t_dump:.4f} s, in pyrx window {j}: a Doppler difference of "
                f"{dopp[-1]} Hz and a code start {code[-1]} chips apart is no number to compare"
            )
    if not dopp:
        raise ValueError("no epochs to compare")
    return float(np.sqrt(np.mean(np.square(dopp)))), float(max(code))
