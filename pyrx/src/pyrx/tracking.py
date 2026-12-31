"""Code and carrier tracking of one channel.

Each 1 ms epoch correlates 1 ms of code (a code period of GPS L1 C/A, L5 and Galileo
E5a, a quarter of Galileo E1's 4 ms code) at prompt, early, late and noise taps, then
updates the carrier (FLL during pull-in, its discriminator on coherent sums of
2 then 5 epochs, `FLL_STAGES`, so that a weak channel hands over within a hertz;
third-order Costas PLL after, so that a moving antenna's Doppler rate leaves no
phase lag, its integrator held while the prompt power is down so that an obstruction's
onset does not wind it up) and the code offset (carrier aiding every epoch, non-coherent
early/late DLL every 10 ms).
C/N0 is estimated from prompt versus noise-tap power over 1 s, and over the same
window a carrier phase-lock indicator, cos 2φ of the prompt (1 when phase-locked,
near 0 when the carrier spins or there is only noise). A track ends after two
consecutive windows with C/N0 below `CN0_LOST` or the indicator below `PLI_LOCKED`.
The constants follow Pocket SDR's trackers (the DLL and the C/N0 window its Python
tracker's, the third-order PLL its C tracker's) so the loops can be compared with
them number for number; the FLL on coherent sums, the integrator hold and the
two-window loss rule are this receiver's own. Nothing is tuned for the hardware
receiver yet.

A pilot signal (GPS L5, Galileo E5a) carries one chip of a secondary code on every code
period, so its prompt changes sign from epoch to epoch until that code is known. Its
channel pulls in with the FLL on single epochs (`PILOT_FLL_STAGES`), runs the same Costas
loop, and from `T_SEC_SYNC` on tests the last prompts against the secondary code at the
current alignment (Pocket SDR's rule, `SEC_SYNC_RATIO`, here only while the Costas loop is
phase-locked). Once that sync is found the chip is removed from every prompt, and the
carrier loop becomes the same third-order update on the four-quadrant phase of
`T_PILOT_COH` coherent sums (Pocket SDR's pilot loop): whole-cycle phase, and 13 dB more
signal per update. A sum that carries no signal (its coherence below `COAST_COHERENCE`)
is not used: the loop coasts through an outage at the Doppler and Doppler rate it had
instead of updating on noise, which is this receiver's own. The data component of the
same signal is correlated at the pilot's timing and its symbols are kept; it steers
nothing.
"""

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from math import atan, atan2, floor, isnan, log10, pi

import numpy as np

from pyrx.codes import CA_LENGTH, CA_PERIOD
from pyrx.correlator import correlate
from pyrx.samples import SampleFile
from pyrx.signalspec import L1CA, SIGNALS, SignalSpec

B_PLL = 5.0  # Hz, the third-order Costas loop's noise bandwidth
# The PLL's integrator is held while the prompt power summed over T_DLL is below FADE_HOLD of
# its running mean (exponential, time constant T_FADE_REF): an obstruction's onset otherwise
# winds it up on the faded signal and slips a strong channel.
FADE_HOLD = 0.5
T_FADE_REF = 0.5  # s
# FLL pull-in stages: (seconds, bandwidth Hz, epochs summed coherently before the discriminator).
# The sum length sets the pull-in range, ±1/(4 sum) = ±125 Hz then ±50 Hz, and divides the
# discriminator's noise: a weak satellite's acquisition seed can be 100 Hz off, and at 30 dB-Hz
# one epoch alone hands over 10 Hz off.
FLL_STAGES = ((0.3, 5.0, 2), (0.7, 2.0, 5))
# The same for a pilot before its secondary code is known: single epochs, since a sum over a
# sign change cancels. These are the bandwidths and times of Pocket SDR's pull-in; at
# 30 dB-Hz it hands over 10 Hz off. The change of stage is this receiver's: epoch 500
# (counted from one) is the last at 5 Hz and the differences start afresh at 501, which
# therefore moves nothing. Pocket SDR's C tracker is at 2 Hz from epoch 500 on and takes
# the difference of 501 against 500.
PILOT_FLL_STAGES = ((0.5, 5.0, 1), (0.5, 2.0, 1))
T_SEC_SYNC = 1.5  # s into a channel from which the secondary code is searched
SEC_SYNC_RATIO = 0.8  # the code's correlation with the last in-phase prompts over their mean size
# ... accepted only while the Costas loop is phase-locked: cos 2φ of the last prompts. Without
# this the 20-chip code matches noise within a second.
SEC_SYNC_LOCK = 0.5
SEC_SYNC_LOCK_EPOCHS = 100
T_PILOT_COH = 0.020  # s, the coherent sum of the pilot's carrier loop once the code is synced
# A coherent sum is taken into the pilot's loop when its coherence, |sum of the prompts|^2 over
# their count times their summed power, reaches COAST_COHERENCE: 1 on a clean signal, 1/20 on
# noise, 0.28 at 25 dB-Hz. Below it the sum carries no signal and the loop coasts.
COAST_COHERENCE = 0.20
# A sync on a wrong alignment of the secondary code gives coherent sums that cancel, and the
# loop would coast on every one of them for the rest of the track. A sync whose first
# SYNC_CONFIRM_SUMS coherent sums all coast is dropped and the code is searched again. One
# sum taken among them keeps the sync: a wrong alignment whose sums do not all cancel (a
# shift at which the code agrees with itself in most chips, or prompts of unequal size)
# stands, and its loop coasts on most of its sums for the rest of the track.
SYNC_CONFIRM_SUMS = 10
B_DLL = 0.25  # Hz
T_FLL_PULLIN = 1.0  # s
T_DLL = 0.010  # s, non-coherent early/late accumulation
FADE_REF_GAIN = T_DLL / T_FADE_REF  # the running mean's update per 10 ms sum
T_CN0 = 1.0  # s
CN0_LOST = 25.0  # dB-Hz
PLI_LOCKED = 0.25  # cos 2φ of the prompt over a C/N0 window; phase-locked above it
LOST_WINDOWS = 2  # consecutive bad windows that end a track
EL_SPACING = 0.25  # chips each side of prompt
NOISE_TAP = -10.0  # chips
TAPS = np.array([0.0, EL_SPACING, -EL_SPACING, NOISE_TAP])  # prompt, early, late, noise
# A signal with a subcarrier has side peaks in its correlation, and the loops settle beside
# one as well as on the main peak. A tap half a chip from prompt, projected on the prompt
# over a C/N0 window (minus the sum of Re(tap conj(prompt)) over the sum of |prompt|^2),
# reads the correlation there over the correlation at prompt with the sign turned. The noise
# of the two taps is correlated by the replica's own correlation between them, so its part
# is taken out of both sums with the noise tap's power, and the reading is the signal's at
# any strength: 0.5 on the main peak of BOC(1,1), 1.7 to 2 toward the main peak from where
# the loops stand beside a side peak. Above SIDE_PEAK the track is on a side peak. A window
# whose own C/N0 is below the loss rule's is not judged: the difference of two noise sums
# says nothing.
SIDE_PEAK = 1.0

# Relations the loop relies on: the stages make up the pull-in; the loss rule exempts only the
# first C/N0 window from the phase-lock test because the pull-in lies within it; the first
# fade-power sum after the handover covers a whole DLL period because the pull-in ends on a
# DLL boundary.
_N_PULLIN = round(T_FLL_PULLIN / CA_PERIOD)
_N_DLL = round(T_DLL / CA_PERIOD)
_N_COH = round(T_PILOT_COH / CA_PERIOD)


def _pull_in(stages) -> tuple:
    """A stage table's seconds counted in epochs: (last epoch, bandwidth in Hz, epochs a sum,
    whether the differences start afresh at the stage) per stage."""
    out, last = [], 0
    for seconds, bandwidth, n_sum in stages:
        last += round(seconds / CA_PERIOD)
        out.append((last, bandwidth, n_sum, True))
    return tuple(out)


# The schedules in 1 ms epochs counted from one, which is how a loop that runs on a hardware
# channel's dumps counts: the pull-ins as `PullIn` takes them, and the first epoch at which
# the secondary code is searched.
L1_PULL_IN = _pull_in(FLL_STAGES)
PILOT_PULL_IN = _pull_in(PILOT_FLL_STAGES)
# The hardware channel's L1 loop pulls in on single epochs: 5 Hz to epoch 499, 2 Hz from 500
# on, and the difference of 500 is taken against 499.
MODEL_L1_PULL_IN = ((499, 5.0, 1, False), (1000, 2.0, 1, False))
SEC_SEARCH_FROM = round(T_SEC_SYNC / CA_PERIOD)

if not (
    L1_PULL_IN[-1][0] == PILOT_PULL_IN[-1][0] == MODEL_L1_PULL_IN[-1][0] == _N_PULLIN
    and _N_PULLIN <= round(T_CN0 / CA_PERIOD)
    and _N_PULLIN % _N_DLL == 0
    and T_SEC_SYNC >= T_FLL_PULLIN
    # the counts decide as the seconds do, at each boundary and beside it
    and _N_PULLIN * CA_PERIOD <= T_FLL_PULLIN < (_N_PULLIN + 1) * CA_PERIOD
    and (SEC_SEARCH_FROM - 1) * CA_PERIOD < T_SEC_SYNC <= SEC_SEARCH_FROM * CA_PERIOD
    and MODEL_L1_PULL_IN[0][0] * CA_PERIOD < T_FLL_PULLIN / 2
    and T_FLL_PULLIN / 2 <= (MODEL_L1_PULL_IN[0][0] + 1) * CA_PERIOD
):
    raise ValueError("the tracking constants break a relation the loop relies on")


@dataclass
class CarrierLoop:
    """The third-order Costas loop with its integrator hold, from the FLL handover on.

    One instance per channel, updated once per epoch, or once per coherent sum of a pilot
    whose secondary code is known. The arithmetic is in the functions below, which take a
    sum as its two parts and its power: a receiver that runs on a hardware channel's integer
    sums calls them with exact powers, the offline tracker calls the methods here, which
    form the power from the magnitude of a complex sum. Every receiver built on these loops
    therefore runs the same arithmetic.
    """

    err_phase_prev: float = 0.0
    phase_acc: float = 0.0  # the integrated phase term, zero until the handover
    fade_sum: float = 0.0  # prompt power over the current T_DLL window
    fade_ref: float = 0.0  # its running mean over the windows before
    fading: bool = False  # the integrator is held over the current window
    coasting: bool = False  # the last coherent sum carried no signal and was not used

    def fade_window(self, prompt: complex, closes_window: bool) -> None:
        """`fade_window` on one epoch's complex prompt."""
        fade_window(self, abs(prompt) ** 2, closes_window)

    def update(self, prompt: complex, closes_window: bool) -> tuple[float, float]:
        """`costas_update` on one epoch's complex prompt sum."""
        return costas_update(self, prompt.real, prompt.imag, abs(prompt) ** 2, closes_window)

    def update_coherent(self, total: complex, power: float, dt: float) -> tuple[float, float]:
        """`coherent_update` on a complex coherent sum."""
        return coherent_update(self, total.real, total.imag, abs(total) ** 2, power, dt)


def fade_window(loop: CarrierLoop, power: float, closes_window: bool) -> None:
    """Take one epoch's prompt power into the hold's power window; `closes_window` marks the
    epoch that ends a T_DLL window."""
    # the integrator is held while the 10 ms prompt power is below FADE_HOLD of its
    # running mean: at an obstruction's onset it would wind up on the faded signal
    # and slip the loop. The window closes on schedule whatever the prompt.
    loop.fade_sum += power
    if closes_window:
        loop.fading = loop.fade_ref > 0.0 and loop.fade_sum < FADE_HOLD * loop.fade_ref
        loop.fade_ref = (
            loop.fade_sum
            if loop.fade_ref == 0.0
            else loop.fade_ref + FADE_REF_GAIN * (loop.fade_sum - loop.fade_ref)
        )
        loop.fade_sum = 0.0


def costas_update(
    loop: CarrierLoop, re: float, im: float, power: float, closes_window: bool
) -> tuple[float, float]:
    """Take one epoch's prompt sum, its two parts and its power; returns (Doppler increment
    in Hz, phase error in cycles). `closes_window` marks the epoch that ends a T_DLL window.
    A zero in-phase prompt leaves the discriminator undefined: (0.0, nan), only the fade
    window advancing.
    """
    t = CA_PERIOD
    fade_window(loop, power, closes_window)
    if re == 0.0:
        return 0.0, np.nan
    # third order as Pocket SDR's C tracker (a3 = 1.1, b3 = 2.4, W = Bn / 0.7845): no
    # steady-state lag on a Doppler ramp
    err_phase = atan(im / re) / (2.0 * pi)
    w = B_PLL / 0.7845
    if not loop.fading:
        loop.phase_acc += w * w * w * err_phase * t
    increment = (
        2.4 * w * (err_phase - loop.err_phase_prev)
        + 1.1 * w * w * err_phase * t
        + loop.phase_acc * t
    )
    loop.err_phase_prev = err_phase
    return increment, err_phase


def coherent_update(
    loop: CarrierLoop, re: float, im: float, total_power: float, power: float, dt: float
) -> tuple[float, float]:
    """The third-order update on the four-quadrant phase of a coherent sum, the sum of the
    prompts of `dt` seconds with their secondary chips removed: `re` and `im` are its parts,
    `total_power` its squared magnitude and `power` the sum of those prompts' squared
    magnitudes. Returns (Doppler increment in Hz, phase error
    in cycles). The previous error and the integrated term carry over from `costas_update`,
    and so does its integrator hold: the caller keeps `fade_window` running epoch by
    epoch, and a sum completed while that flag is up (the last closed T_DLL window's
    prompt power below FADE_HOLD of its running mean) leaves the integrated term alone.

    A sum whose coherence is below COAST_COHERENCE carries no signal the loop can use
    (noise, or a carrier so far off that it turns within the sum): its phase would
    random-walk the Doppler. The loop coasts on it instead: the
    discriminator reads zero, which takes the last error's proportional term back out
    of the Doppler, and the integrated term (the Doppler rate) keeps steering. Returns
    (increment, nan). One noise sum in seventy still reaches the threshold, so the
    first sum taken after a coasted one moves the Doppler by its proportional term
    with the carried rate, and not by the terms that integrate its error; those take a
    sum's error when the sum before it was taken too.

    The two rules cover different fades. Behind an obstruction the signal is mostly
    attenuated and flickering, not gone: its weak sums pass the coherence gate with a
    noisy phase, and the hold is what keeps them out of the rate estimate that the
    loop then coasts on.
    """
    w = B_PLL / 0.7845
    n = round(dt / CA_PERIOD)
    if not (power > 0.0 and total_power >= COAST_COHERENCE * n * power):
        increment = -2.4 * w * loop.err_phase_prev + loop.phase_acc * dt
        loop.err_phase_prev = 0.0
        loop.coasting = True
        return increment, np.nan
    err_phase = atan2(im, re) / (2.0 * pi)
    if loop.coasting:
        increment = 2.4 * w * (err_phase - loop.err_phase_prev) + loop.phase_acc * dt
    else:
        if not loop.fading:
            loop.phase_acc += w * w * w * err_phase * dt
        increment = (
            2.4 * w * (err_phase - loop.err_phase_prev)
            + 1.1 * w * w * err_phase * dt
            + loop.phase_acc * dt
        )
    loop.err_phase_prev = err_phase
    loop.coasting = False
    return increment, err_phase


def fll_update(
    re: float, im: float, prev_re: float, prev_im: float, bandwidth: float
) -> tuple[float, float]:
    """The pull-in's update from two consecutive coherent sums of the prompt, the later one
    first: returns (Doppler increment in Hz, frequency error in cycles), the error being
    minus the phase the carrier turned from one sum to the next. Sums at a right angle leave
    the discriminator undefined: (0.0, nan).
    """
    dot = re * prev_re + im * prev_im
    cross = re * prev_im - im * prev_re
    if dot == 0.0:
        return 0.0, np.nan
    angle = atan(cross / dot)
    # reassociating the increment moves it by an ulp
    return -(bandwidth / 0.25 * angle / (2.0 * pi)), angle / (2.0 * pi)


class PullIn:
    """The FLL pull-in over a schedule of stages, each (last epoch, bandwidth in Hz, epochs a
    coherent sum, whether the differences start afresh at the stage), epochs counted from one.

    Within a stage the prompts are summed over its sum length, and each completed sum moves
    the Doppler by `fll_update` against the sum before it. A stage that starts afresh drops
    the sum under way and the predecessor, so its first completed sum moves nothing; one
    that does not takes its first difference against the last sum of the stage before.
    """

    def __init__(self, stages):
        self.stages = stages
        self.last = stages[-1][0]  # the pull-in's last epoch
        self._stage = 0
        self.restart()

    def restart(self) -> None:
        """Drop the sum under way and the predecessor: the next completed sum moves nothing."""
        self._re = self._im = 0.0
        self._n = 0
        self._prev = None

    def step(self, epoch: int, re: float, im: float) -> tuple[float, float]:
        """Take the prompt of `epoch`, from 1 to `last` and never an earlier one: `fll_update`'s
        pair on an epoch that completes a sum with a predecessor, (0.0, nan) on any other."""
        while epoch > self.stages[self._stage][0]:
            self._stage += 1
            if self.stages[self._stage][3]:
                self.restart()
        _, bandwidth, n_sum, _ = self.stages[self._stage]
        self._re += re
        self._im += im
        self._n += 1
        if self._n < n_sum:
            return 0.0, np.nan
        update = (0.0, np.nan)
        if self._prev is not None:
            update = fll_update(self._re, self._im, *self._prev, bandwidth)
        self._prev = (self._re, self._im)
        self._re = self._im = 0.0
        self._n = 0
        return update


def secondary_sync(
    match: float, mean_abs: float, coherent: float, power: float, whole: bool
) -> int:
    """The test of the secondary code at one alignment: the polarity, +1 or -1, or 0 for no
    sync.

    `match` is the code's correlation with the last in-phase prompts, one per chip, over the
    code's length, and `mean_abs` those prompts' mean size (Pocket SDR's rule,
    SEC_SYNC_RATIO). `coherent` is the sum of I^2 - Q^2 over the last SEC_SYNC_LOCK_EPOCHS
    prompts and `power` the sum of their I^2 + Q^2: the Costas loop is phase-locked
    (SEC_SYNC_LOCK). `whole` says that every one of the in-phase prompts was nonzero: a zero
    is no evidence of its chip (the signal may be there on the other axis), and the ratio
    holds trivially on the few prompts that are left.
    """
    if whole and abs(match) >= SEC_SYNC_RATIO * mean_abs and coherent >= SEC_SYNC_LOCK * power:
        return 1 if match > 0.0 else -1
    return 0


def symbol_term(spec: SignalSpec, re: float, im: float, chip: int) -> float:
    """What one epoch's data prompt, `re` and `im`, adds to its data symbol: the prompt along
    the signal's data axis with `chip` removed, the data component's secondary chip of that
    epoch times the sync's polarity. A symbol is the sum of its epochs' terms, positive for
    a symbol 0."""
    return chip * (re * spec.data_axis.real + im * spec.data_axis.imag)


def lock_value(sum_d: float, power: float) -> tuple[float, bool]:
    """A window's phase-lock indicator from the sum of I^2 - Q^2 of what it is formed from
    and the sum of their I^2 + Q^2: (cos 2φ, True), or (0.0, False) for a window without
    power, which has none."""
    if power > 0.0:
        return sum_d / power, True
    return 0.0, False


def window_bad(cn0: float, past_pull_in: bool, pli: float, pli_valid: bool) -> bool:
    """The loss rule of one lock window: bad with C/N0 below CN0_LOST or, in a window after
    the pull-in's, a phase-lock indicator below PLI_LOCKED. A window without an indicator
    is not bad on phase."""
    return cn0 < CN0_LOST or (past_pull_in and pli_valid and pli < PLI_LOCKED)


def dll_update(
    sum_e: float, sum_l: float, code_length: int = CA_LENGTH, slope: float = 1.0
) -> tuple[float, float]:
    """The DLL's update from the early and late magnitudes summed over T_DLL: returns (code
    error, code-time advance to apply), both in seconds of code time, for a code of
    `code_length` chips per 1 ms epoch whose discriminator is `slope` times as steep as a
    plain code's. A window without early or late power moves nothing: (nan, 0.0).
    """
    if not sum_e + sum_l > 0.0:
        return np.nan, 0.0
    t = CA_PERIOD
    err_code = (sum_e - sum_l) / (sum_e + sum_l) / 2.0 * t / code_length
    if slope != 1.0:
        err_code /= slope
    return err_code, B_DLL / 0.25 * err_code * t * _N_DLL


@dataclass
class TrackResult:
    """Per-epoch channel state; epoch k integrates 1 ms: one code period, or a quarter of
    Galileo E1's (epoch 0 begins a code period).

    t[k]: s from the source start, the first sample of epoch k's window (the code
        start rounded to the sample grid).
    corr[k]: complex64 prompt, early, late, noise correlator sums of epoch k.
    code_offset[k]: s, the start of epoch k's part of the code (a code period, or a
        quarter of Galileo E1's), reduced into
        [0, CA_PERIOD). The exact start is t[k] + wrap(code_offset[k] - t[k]),
        within half a sample of t[k].
    doppler[k]: Hz, after epoch k's loop update (applies from epoch k+1 on).
    carrier_phase[k]: cycles, accumulated Doppler phase at the end of epoch k:
        the integral over the epoch spacing of the Doppler the NCO applied
        during epoch k, which is doppler[k-1] (doppler[k] takes effect from
        epoch k+1 on). Every channel's
        carrier NCO starts at the receiver's IF phase at sample 0, f_if * t[0]
        modulo one cycle, so the accumulated phases of different channels share
        one origin and are comparable to a fraction of a cycle.
    phase[k]: cycles in [0, 1), the carrier NCO phase at t[k].
    cn0[k]: dB-Hz, a causal estimate: the seed during the first 1 s window, then at
        each window's last epoch the previous value moved halfway to that window's
        estimate and held until the next. The value at an epoch uses the window the
        epoch is in only at that window's last epoch, so it starts to follow a change in
        signal strength within a second and closes half of the remaining gap every second
        after. It is what a receiver can
        report in real time, and what the observations carry as S1C.
    phase_lock[k]: carrier phase-lock indicator of the 1 s window containing epoch k,
        the sum over the window of I_P^2 - Q_P^2 over the sum of I_P^2 + Q_P^2 (cos 2φ
        in [-1, 1], 1 when phase-locked of either data polarity, near 0 when the
        carrier spins or there is only noise), written at the window's end; unlike
        cn0 it describes the epoch's own window. nan in an incomplete final window.
    locked, lost_at: a track ends at the epoch completing the LOST_WINDOWS-th consecutive
        bad window, bad meaning cn0 below CN0_LOST or, from the second window on (the
        first is the FLL pull-in), phase_lock below PLI_LOCKED; lost_at is that epoch's
        t, None when the track ran to the end of the data.
    carrier_error[k]: cycles, the carrier discriminator of epoch k: during pull-in the
        FLL's frequency discriminator (minus the phase change over one coherent sum of
        the stage's epochs, FLL_STAGES) on the epochs that complete a sum with a
        predecessor in the same stage, nan on the other pull-in epochs; the Costas phase
        error after it; nan where the discriminator's denominator is zero (dot product of
        consecutive sums in the FLL, prompt in-phase sum in the PLL).
    code_error[k]: s of code time, the early-minus-late discriminator on the epochs
        that update the DLL, nan between them and where the accumulated early and late
        magnitudes are both zero.
    held[k]: True on an epoch at which the Costas loop's integrator was held: the prompt
        power of the last complete T_DLL window was below FADE_HOLD of its running mean
        (a fade, in which the carrier phase can come back half a cycle or more away).
        False through the pull-in. A pilot channel gives the field the meaning below.

    side_peak: True for a track ended because a tap half a chip from prompt outweighed the
        prompt over a C/N0 window, the noise taken out of both (`SIDE_PEAK`): the loops stood
        beside a side peak of the replica's correlation. The track then ends before the
        window preceding that one. A pilot's sync at or after that end goes with what is
        cut. One before it stands unless the sums after it dropped it, and those may lie
        in the part that is cut: the track then reports no sync, where the same track
        stopped at the cut would report one. The sums were formed, and ten that all
        cancel say the alignment was wrong.

    A pilot signal's channel (`signal` names the signal) adds:

    sec_sync: the epoch at which the secondary code was found, by the sync that stands
        at the track's end; None without one: the code was never found, or a sync was
        dropped (its first SYNC_CONFIRM_SUMS sums all coasted) and the track ended before
        the next. Of a sync that was dropped the marks stay, before `sec_sync` or without
        one: `held` on the epochs that completed its sums, and no carrier_error from its
        epoch to its last sum, after which the channel is on single prompts again.
        Up to and including it the channel runs as described above, on prompts that
        still carry the secondary code. From the next epoch on the carrier loop works
        on coherent sums of T_PILOT_COH: carrier_error is the four-quadrant phase of a
        sum, finite on the epoch that completes one the loop takes, nan on one it coasts
        on and between, and phase_lock is
        cos 2φ of the window's sums (1 when locked, -1 with the loop standing half its
        update rate off, near 0 when the carrier spins).
    sec_origin, sec_polarity: epoch k carries chip (k - sec_origin) modulo the code
        length of the secondary code, times sec_polarity (+1 or -1): the sign the
        Costas loop had settled on. With -1 the carrier NCO stands half a cycle from
        the pilot's phase, for the rest of the track. corr holds the prompts as
        correlated, the secondary chips not removed.
    data_prompt[k]: complex64, the data component's prompt sum of epoch k at the pilot's
        carrier and code timing, as correlated.
    symbols, symbol_epoch: the data component's soft symbols from the first symbol that
        starts after the sync, at epoch symbol_epoch: each the sum of its epochs'
        data prompts, their secondary chips and sec_polarity removed, along the signal's
        data axis; positive for a symbol 0. They run to the end of the track, the
        unlocked windows before a loss included. None without a sync.
    held[k]: on a pilot channel, True on the epoch completing a coherent sum the loop
        coasted on: the sum's coherence was below COAST_COHERENCE, so the signal was gone
        or too faded to use and the loop ran on at the Doppler and Doppler rate it had.
        A sync that stands on a wrong alignment of the code shows here: its loop coasts
        on most of its sums.
        After a stretch of them the phase is an extrapolation and can be whole cycles
        away while every window still reads phase-locked.
    """

    prn: int
    t: np.ndarray
    corr: np.ndarray
    code_offset: np.ndarray
    doppler: np.ndarray
    carrier_phase: np.ndarray
    phase: np.ndarray
    cn0: np.ndarray
    phase_lock: np.ndarray
    locked: bool
    lost_at: float | None
    carrier_error: np.ndarray
    code_error: np.ndarray
    signal: str = "L1CA"
    sec_sync: int | None = None
    sec_origin: int = 0
    sec_polarity: int = 0
    data_prompt: np.ndarray | None = None
    symbols: np.ndarray | None = None
    symbol_epoch: int | None = None
    held: np.ndarray | None = None
    side_peak: bool = False


def _symbols(spec: SignalSpec, prn: int, data_prompt, sec_sync, sec_origin, sec_polarity):
    """Soft symbols of the data component from the first symbol starting after the sync:
    (symbols, epoch of the first one)."""
    data_sec = spec.data_secondary(prn)
    first = sec_sync + 1
    first += (sec_origin - first) % spec.symbol_epochs
    count = (len(data_prompt) - first) // spec.symbol_epochs
    if count <= 0:
        return np.empty(0, dtype=np.float32), first
    k = np.arange(first, first + count * spec.symbol_epochs)
    wiped = data_prompt[k] * (data_sec[(k - sec_origin) % len(data_sec)] * sec_polarity)
    sums = wiped.reshape(count, spec.symbol_epochs).sum(axis=1)
    return (sums * np.conj(spec.data_axis)).real.astype(np.float32), first


def track(
    source,
    f_if: float,
    spec: SignalSpec,
    prn: int,
    code_offset: float,
    doppler: float,
    cn0: float,
    t_start: float = 0.0,
    duration: float | None = None,
) -> TrackResult:
    """Track PRN `prn` of the signal `spec` in `source` (a SampleFile or ArraySamples) from
    an acquisition seed.

    `code_offset` (s) and `doppler` (Hz) are relative to `t_start`; `cn0` seeds the
    estimate. Stops at the end of the data (or of `duration`), or at loss of lock.
    """
    fs = float(source.fs)  # a numpy float32 rate would make the sample arithmetic single
    t = CA_PERIOD
    n = round(fs * t)
    code = spec.replica(prn)
    pilot = spec.pilot
    sec = spec.secondary(prn) if pilot else None
    data_code = (spec.data_replica(prn),) if pilot else ()  # the data component's prompt too
    # the replica's entries per chip and per epoch, and the taps in its entries: a signal with
    # a subcarrier has more than one per chip, and taps at its side peaks beside the four
    per_chip = len(spec.subcarrier)
    per_epoch = len(code) // spec.epochs
    taps = TAPS
    if per_chip > 1 or spec.side_taps:
        taps = per_chip * np.concatenate([TAPS, spec.side_taps])
    n_side = len(spec.side_taps)
    # what the noise alone puts into each side tap's projection, per unit of noise power: the
    # replica's correlation with itself moved by the tap, sign turned (0.5 for BOC(1,1))
    side_noise = np.array(
        [-np.mean(code * np.roll(code, round(tap * per_chip)), dtype=np.float64) for tap in spec.side_taps]
    )  # fmt: skip
    side_floor = 10.0 ** (CN0_LOST / 10.0) * t  # signal over noise power of a window at CN0_LOST
    epoch_chips = spec.code_length // spec.epochs
    end_sample = source.n_samples
    if duration is not None:
        end_sample = min(end_sample, round((t_start + duration) * fs))
    n_max = max(0, int((end_sample / fs - t_start) / t) + 1)

    out_t = np.empty(n_max)
    out_corr = np.empty((n_max, 4), dtype=np.complex64)
    out_coff = np.empty(n_max)
    out_fd = np.empty(n_max)
    out_adr = np.empty(n_max)
    out_phase = np.empty(n_max)
    out_cn0 = np.empty(n_max)
    out_pli = np.full(n_max, np.nan)
    out_err_carrier = np.full(n_max, np.nan)
    out_err_code = np.full(n_max, np.nan)
    out_data = np.empty(n_max, dtype=np.complex64) if pilot else None
    out_held = np.zeros(n_max, dtype=bool)

    # plain floats throughout: a numpy float32 seed would otherwise propagate into
    # t_code and limit the code time to ~1e-10 s
    t_start = float(t_start)
    f_if = float(f_if)
    t_code = t_start + float(code_offset)  # s, start of the code period being integrated
    fd = float(doppler)
    cn0 = float(cn0)
    # carrier NCO phase (cycles) at the current window start, referenced to the
    # IF phase at sample 0 so that all channels share one carrier-phase origin
    phi = (f_if * round(t_code * fs) / fs) % 1.0
    adr = 0.0
    pll = CarrierLoop()
    pull_in = PullIn(PILOT_PULL_IN if pilot else L1_PULL_IN)
    sum_e = sum_l = sum_p = sum_n = sum_d = 0.0
    # pilot: the secondary code's sync, then the coherent sum the carrier loop works on
    sec_sync = None
    sec_origin = sec_polarity = 0
    sync_sums = sync_coasts = 0  # coherent sums since the sync, to SYNC_CONFIRM_SUMS; coasted
    coh_acc = 0j
    coh_pow = 0.0
    coh_n = 0
    sum_ps = 0.0  # the power of what the phase-lock indicator is formed from
    sum_side = np.zeros(n_side)  # each side tap projected on the prompt, sign turned
    side_peak = False
    n_dll = _N_DLL
    n_cn0 = round(T_CN0 / t)
    bad_windows = 0
    lost = False
    lost_at = None
    k = 0
    while True:
        start = round(t_code * fs)
        if start < 0 or start + n > end_sample or k >= n_max:
            break
        fc = f_if + fd
        chip_rate = spec.chip_rate * (1.0 + fd / spec.carrier)
        if per_chip > 1:
            chip_rate *= per_chip  # in entries of the replica
        residual_chips = (start / fs - t_code) * chip_rate
        if spec.epochs > 1:
            residual_chips += (k % spec.epochs) * per_epoch  # this epoch's part of the code
        # float64 throughout the loop state: a float32 leaking into t_code would
        # limit the code time to ~1e-10 s and random-walk the code phase
        c = correlate(
            source.read(start, n), fs, fc, phi, code, chip_rate, residual_chips, taps, *data_code
        ).astype(np.complex128)
        prompt = complex(c[0])
        epoch = k + 1
        out_t[k] = start / fs
        out_phase[k] = phi
        out_corr[k] = c[:4]
        out_coff[k] = t_code % t
        if pilot:
            out_data[k] = c[len(taps)]
        if n_side:
            sum_side -= (c[4 : 4 + n_side] * prompt.conjugate()).real
        lock_term = prompt  # what this epoch adds to the phase-lock indicator, None for nothing
        searching = pilot and sec_sync is None  # not on the epoch that drops a sync

        # carrier: FLL during pull-in on coherent sums of prompts, Costas PLL after
        if epoch <= pull_in.last:
            increment, error = pull_in.step(epoch, prompt.real, prompt.imag)
            if not isnan(error):  # the epoch completed a sum that has a predecessor
                out_err_carrier[k] = error
                fd += increment
        elif sec_sync is None:
            increment, out_err_carrier[k] = pll.update(prompt, epoch % n_dll == 0)
            fd += increment
            if not pilot:
                out_held[k] = pll.fading
        else:
            # the secondary chip removed, the loop works on coherent sums of T_PILOT_COH
            pll.fade_window(prompt, epoch % n_dll == 0)
            coh_acc += prompt * (sec[(k - sec_origin) % len(sec)] * sec_polarity)
            coh_pow += abs(prompt) ** 2
            coh_n += 1
            lock_term = None
            if coh_n == _N_COH:
                increment, out_err_carrier[k] = pll.update_coherent(coh_acc, coh_pow, T_PILOT_COH)
                fd += increment
                out_held[k] = pll.coasting
                lock_term = coh_acc
                coh_acc, coh_pow, coh_n = 0j, 0.0, 0
                if sync_sums < SYNC_CONFIRM_SUMS:
                    sync_sums += 1
                    sync_coasts += pll.coasting
                    if sync_sums == sync_coasts == SYNC_CONFIRM_SUMS:
                        # dropped: the loop is the one before a sync again, on single
                        # prompts from the next epoch, and has not coasted. The sums stay
                        # marked in `held`: their phase was not tracked
                        sec_sync = None
                        sec_origin = sec_polarity = 0
                        pll.coasting = False

        # pilot: the secondary code at the current alignment against the last in-phase
        # prompts, accepted while the Costas loop is phase-locked; the chip is removed from
        # the next epoch on (Pocket SDR's C tracker removes it from the epoch of the sync,
        # which is the first of its first coherent sum)
        if (
            searching
            and epoch >= SEC_SEARCH_FROM
            and epoch >= max(len(sec), SEC_SYNC_LOCK_EPOCHS)
            and epoch % spec.epochs == 0  # a secondary chip ends with a code period
        ):
            last = out_corr[epoch - len(sec) : epoch, 0].real.astype(np.float64)
            match = float(np.dot(last, sec)) / len(sec)
            recent = out_corr[epoch - SEC_SYNC_LOCK_EPOCHS : epoch, 0].astype(np.complex128)
            coherent = float(np.sum(recent.real**2 - recent.imag**2))
            # a zero in-phase prompt, which is all the ratio reads, is no evidence of its
            # chip (the signal may be there on the other axis); it leaves the chip unread,
            # and the ratio holds trivially on the few prompts that are left: no sync on
            # such a window
            whole = bool(np.all(last != 0))
            polarity = secondary_sync(
                match,
                float(np.mean(np.abs(last))),
                coherent,
                float(np.sum(np.abs(recent) ** 2)),
                whole,
            )
            if polarity:
                sec_sync = k
                sync_sums = sync_coasts = 0
                sec_origin = k - (len(sec) - 1)
                sec_polarity = polarity

        # code: non-coherent early/late DLL every T_DLL
        sum_e += float(abs(c[1]))
        sum_l += float(abs(c[2]))
        if epoch % n_dll == 0:
            out_err_code[k], advance = dll_update(sum_e, sum_l, epoch_chips, spec.dll_slope)
            t_code -= advance
            sum_e = sum_l = 0.0

        # C/N0 and the phase-lock indicator every T_CN0; the loss rule at the window end
        sum_p += abs(prompt) ** 2
        sum_n += float(abs(c[3])) ** 2
        if lock_term is not None:
            sum_d += lock_term.real**2 - lock_term.imag**2
            if pilot:
                sum_ps += abs(lock_term) ** 2
        if epoch % n_cn0 == 0:
            if sum_p > 0.0 and sum_n > 0.0:
                s = max(sum_p - sum_n, 0.01 * sum_n)
                cn0 += 0.5 * (10.0 * log10(s / sum_n / t) - cn0)
            # a pilot's indicator is normalized by what it was formed from: single prompts
            # before the sync, coherent sums after
            lock_power = sum_ps if pilot else sum_p
            pli, pli_valid = lock_value(sum_d, lock_power)
            out_pli[k - n_cn0 + 1 : k + 1] = pli if pli_valid else np.nan
            bad = window_bad(cn0, epoch > n_cn0, pli, pli_valid)
            bad_windows = bad_windows + 1 if bad else 0
            lost = bad_windows >= LOST_WINDOWS
            if n_side:
                signal = sum_p - sum_n
                if signal >= side_floor * sum_n:
                    side_peak = bool((sum_side - side_noise * sum_n).max() > SIDE_PEAK * signal)
                    lost = lost or side_peak
                sum_side[:] = 0.0
            sum_p = sum_n = sum_d = sum_ps = 0.0

        # advance one epoch, 1 ms of code, with carrier aiding; the epoch spacing is that
        # length scaled by the Doppler, and the carrier phase integrates over it
        dt = t * (1.0 - fd / spec.carrier)
        adr += (fc - f_if) * dt  # the Doppler the NCO ran with during this epoch
        t_code_next = t_code + dt
        start_next = round(t_code_next * fs)
        phi += fc * (start_next - start) / fs
        phi -= floor(phi)
        t_code = t_code_next

        out_fd[k] = fd
        out_adr[k] = adr
        out_cn0[k] = cn0
        k += 1
        if lost:
            lost_at = start / fs
            break

    if n_side and not lost and k % n_cn0:
        # the data ended inside a window: what there is of it is judged as a whole one is,
        # or a track that moved to a side peak a window earlier would end as a good one.
        # The floor asks of the part what it asks of a whole window at CN0_LOST, the same
        # signal energy against the noise: a few epochs of a good signal read anything
        signal = sum_p - sum_n
        if signal >= side_floor * sum_n * (n_cn0 / (k % n_cn0)):
            side_peak = bool((sum_side - side_noise * sum_n).max() > SIDE_PEAK * signal)
    if side_peak:
        # the window that showed the side peak is not part of the track, nor the one before:
        # a window shows it once most of it is on the side peak (two thirds for a track half
        # a chip off, 16/19 where the loops rest 0.625 chip off), so the move can lie in the
        # window before
        k = max((k - 1) // n_cn0 * n_cn0 - n_cn0, 0)
        lost_at = float(out_t[k])
        if sec_sync is not None and sec_sync >= k:
            sec_sync, sec_origin, sec_polarity = None, 0, 0
    symbols = symbol_epoch = None
    if sec_sync is not None:
        symbols, symbol_epoch = _symbols(
            spec, prn, out_data[:k], sec_sync, sec_origin, sec_polarity
        )
    return TrackResult(
        prn=prn,
        t=out_t[:k],
        corr=out_corr[:k],
        code_offset=out_coff[:k],
        doppler=out_fd[:k],
        carrier_phase=out_adr[:k],
        phase=out_phase[:k],
        cn0=out_cn0[:k],
        phase_lock=out_pli[:k],
        locked=lost_at is None,
        lost_at=lost_at,
        carrier_error=out_err_carrier[:k],
        code_error=out_err_code[:k],
        signal=spec.name,
        sec_sync=sec_sync,
        sec_origin=sec_origin,
        sec_polarity=sec_polarity,
        data_prompt=out_data[:k] if pilot else None,
        symbols=symbols,
        symbol_epoch=symbol_epoch,
        held=out_held[:k],
        side_peak=side_peak,
    )


def track_l1ca(
    source,
    f_if: float,
    prn: int,
    code_offset: float,
    doppler: float,
    cn0: float,
    t_start: float = 0.0,
    duration: float | None = None,
) -> TrackResult:
    """Track GPS L1 C/A PRN `prn`: `track` with the L1 C/A signal."""
    return track(source, f_if, L1CA, prn, code_offset, doppler, cn0, t_start, duration)


def _track_job(args):
    path, fs, iq, f_if, signal, prn, code_offset, doppler, cn0, kwargs = args
    source = SampleFile(path, fs, iq)
    return track(source, f_if, SIGNALS[signal], prn, code_offset, doppler, cn0, **kwargs)


def track_channels(
    path: str | os.PathLike,
    fs: float,
    iq: bool,
    f_if: float,
    seeds: list[tuple[int, float, float, float]],
    workers: int | None = None,
    signal: str = "L1CA",
    **kwargs,
) -> list[TrackResult]:
    """Track several PRNs of one signal in one recording in parallel processes, one channel
    each.

    `seeds` holds `(prn, code_offset, doppler, cn0)` per channel; results come back
    in the same order. Each worker reopens the file, so nothing large is pickled in.
    """
    jobs = [(os.fspath(path), fs, iq, f_if, signal, *seed, kwargs) for seed in seeds]
    if workers is None:
        workers = min(len(jobs), os.cpu_count() or 1)
    if workers <= 1 or len(jobs) == 1:
        return [_track_job(j) for j in jobs]
    # spawn, not fork: the parent holds BLAS threads and forking them is unsafe
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        return list(pool.map(_track_job, jobs))
