"""The model counts in whole milliseconds, nanoseconds and dumps what `pyrx` holds in
seconds: each count is the value it was rounded from, exactly."""

from decimal import Decimal

import pytest
from pyrx import _obsquality, _obstime, observables, tracking
from pyrx.codes import CA_PERIOD

from fpgamodel import loop, obs, session


def exact(seconds: float, unit: float | str) -> Decimal:
    """`seconds` in units of `unit`, both as their shortest decimals."""
    return Decimal(repr(seconds)) / Decimal(repr(unit) if isinstance(unit, float) else unit)


@pytest.mark.parametrize(
    ("count", "seconds", "unit"),
    [
        (obs.TRAVEL_MS, _obstime.TRAVEL_TIME_NOMINAL, "0.001"),
        (obs.AGREE_MS, _obstime.AGREE_TIME, "0.001"),
        (obs.GRID_NS, _obstime.ANCHOR_TOLERANCE, "0.000000001"),
        (obs.E5A_WINDOW_MS[0], _obstime.TRAVEL_TIME_MIN, "0.001"),
        (obs.START_DUMPS, observables.T_LOCK, CA_PERIOD),
        (obs.FADE_DUMPS, _obsquality.FADE_SLIP, CA_PERIOD),
        (obs.FADE_SPAN_DUMPS, _obsquality.FADE_SPAN, CA_PERIOD),
        (loop.N_DLL, tracking.T_DLL, CA_PERIOD),
        (loop.N_COH, tracking.T_PILOT_COH, CA_PERIOD),
        (loop.N_CN0, tracking.T_CN0, CA_PERIOD),
    ],
)
def test_a_count_is_the_seconds_it_was_rounded_from(count, seconds, unit):
    assert isinstance(count, int) and count == exact(seconds, unit)


def test_the_driver_of_pyrx_s_tracks_has_the_loop_s_lengths():
    assert (session.WINDOW_DUMPS, session.SUM_DUMPS) == (loop.N_CN0, loop.N_COH)
