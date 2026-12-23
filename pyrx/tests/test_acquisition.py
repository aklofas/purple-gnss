import numpy as np
import pytest

from pyrx.acquisition import (
    DEFAULT_WINDOW,
    DETECT_THRESHOLD,
    acquire,
    acquire_l1ca,
    acquire_signal,
)
from pyrx.signalspec import E1, E5A, L1CA, L5
from pyrx.synth import synth_l1ca, synth_pilot

FS = 4e6


def _sig(prn=7, doppler=1234.0, code_offset=1000, cn0=45.0, f_if=0.0, iq=True, fs=FS, ms=10):
    return synth_l1ca(prn, fs, f_if, doppler, code_offset, int(fs * 1e-3 * ms), cn0, iq)


def test_acquire_finds_synthetic_signal():
    r = acquire_l1ca(_sig(), FS, 0.0, 7)
    assert r.detected
    assert abs(r.code_offset * FS - 1000) <= 1.0
    assert abs(r.doppler - 1234.0) <= 500.0
    assert 40.0 <= r.cn0 <= 50.0


def test_acquire_absent_prn_not_detected():
    r = acquire_l1ca(_sig(prn=7), FS, 0.0, 9)
    assert not r.detected and r.cn0 < 36.0


def test_acquire_real_samples_with_if():
    fs, f_if = 24e6, 6.0e6
    x = _sig(prn=3, doppler=-2000.0, code_offset=5000, f_if=f_if, iq=False, fs=fs)
    r = acquire_l1ca(x, fs, f_if, 3)
    assert r.detected
    assert abs(r.code_offset * fs - 5000) <= 1.0
    assert abs(r.doppler + 2000.0) <= 500.0


def test_acquire_noninteger_block():
    # 4000.2 samples per code period: the peak drifts 0.2 sample per block,
    # so the 10-block sum smears it by about one sample.
    fs = 4.0002e6
    x = _sig(prn=7, code_offset=2000, fs=fs)
    r = acquire_l1ca(x, fs, 0.0, 7)
    assert r.detected and abs(r.code_offset * fs - 2000) <= 2.0


def test_acquire_doppler_at_edge():
    r = acquire_l1ca(_sig(doppler=5000.0), FS, 0.0, 7)
    assert r.detected and abs(r.doppler - 5000.0) <= 500.0


def test_acquire_short_buffer():
    with pytest.raises(ValueError):
        acquire_l1ca(np.zeros(3999, dtype=np.complex64), FS, 0.0, 7)


def test_acquire_grid_shape_and_bins():
    r = acquire_l1ca(_sig(), FS, 0.0, 7)
    assert r.grid.shape == (21, 4000)
    np.testing.assert_allclose(r.dopplers[[0, 10, 20]], [-5000.0, 0.0, 5000.0])
    assert r.grid.max() == pytest.approx(1.0)


def test_default_window_and_threshold():
    assert DEFAULT_WINDOW == 0.020 and DETECT_THRESHOLD == 36.0


PILOT_FS = 12e6
PILOT_N = round(PILOT_FS * 1e-3)


def _pilot(spec, prn, code_offset, cn0=42.0, doppler=1234.0):
    return synth_pilot(spec, prn, PILOT_FS, 0.0, doppler, code_offset, 20 * PILOT_N, cn0)


def _lag_error(acq, code_offset):
    """Samples between the reported code start and the generated one, modulo a period."""
    return abs((acq.code_offset * PILOT_FS - code_offset + PILOT_N / 2) % PILOT_N - PILOT_N / 2)


def test_pilot_acquisition_any_code_phase():
    # wherever the code period starts within a block, the secondary code's sign changes
    # must not cost signal
    cn0 = []
    for quarter in range(4):
        code_offset = quarter * PILOT_N // 4 + 7
        acq = acquire_signal(_pilot(L5, 6, code_offset), PILOT_FS, 0.0, L5, 6)
        assert acq.detected and acq.prn == 6, quarter
        assert abs(acq.doppler - 1234.0) <= 250.0, quarter
        assert _lag_error(acq, code_offset) <= 1.0, quarter
        cn0.append(acq.cn0)
    assert max(cn0) - min(cn0) <= 1.0, cn0
    # the estimate reads up to 2 dB low between two Doppler bins, as the one-period search does
    assert max(abs(c - 42.0) for c in cn0) <= 2.5, cn0


def test_pilot_acquisition_e5a():
    code_offset = PILOT_N // 2 + 3
    acq = acquire_signal(_pilot(E5A, 2, code_offset), PILOT_FS, 0.0, E5A, 2)
    assert acq.detected and abs(acq.doppler - 1234.0) <= 250.0
    assert _lag_error(acq, code_offset) <= 1.0
    assert abs(acq.cn0 - 42.0) <= 2.5


def test_pilot_acquisition_rejects_absent_prn():
    x = _pilot(L5, 6, 500, cn0=48.0)
    assert not acquire_signal(x, PILOT_FS, 0.0, L5, 11).detected
    assert not acquire_signal(x, PILOT_FS, 0.0, E5A, 6).detected


def test_one_period_search_loses_to_the_secondary_code():
    # a code period starting mid-block: every sign change of the secondary code cancels
    # the two halves of a one-period block (the Doppler on a bin, so that no residual
    # rotation between the halves hides it)
    x = _pilot(L5, 6, PILOT_N // 2, doppler=1000.0)
    args = (x, PILOT_FS, 0.0, L5.code(6), L5.chip_rate, 1e-3)
    assert acquire(*args, two_period=True).cn0 - acquire(*args).cn0 >= 2.0


def test_acquire_signal_l1ca_is_acquire_l1ca():
    x = synth_l1ca(7, 4e6, 0.0, 1234.0, 1000, int(4e6 * 0.02), 45.0, True)
    a, b = acquire_signal(x, 4e6, 0.0, L1CA, 7), acquire_l1ca(x, 4e6, 0.0, 7)
    assert (a.code_offset, a.doppler, a.cn0, a.detected) == (b.code_offset, b.doppler, b.cn0, b.detected)
    assert np.array_equal(a.grid, b.grid)


def test_two_period_search_needs_two_periods():
    with pytest.raises(ValueError, match="two code periods"):
        acquire_signal(np.zeros(PILOT_N + 5, dtype=np.complex64), PILOT_FS, 0.0, L5, 6)


@pytest.mark.parametrize("signal", ["L1CA", "E1"])
def test_acquisition_transforms_on_one_thread(monkeypatch, signal):
    # a transform split over threads sums in another order: at the 192,000 points of an E1
    # search at 24 Msps (96,000 at 12 Msps, as here) the last bits of the result, and the
    # Doppler seed with them, followed the host's core count. Every transform is asked for
    # one thread, whatever the caller's own setting for the transforms is
    import scipy.fft

    from pyrx import acquisition

    asked = []
    for name in ("fft", "ifft"):
        transform = getattr(acquisition.fft, name)

        def spy(x, *args, _transform=transform, **kwargs):
            asked.append(kwargs.get("workers"))
            return _transform(x, *args, **kwargs)

        monkeypatch.setattr(acquisition.fft, name, spy)
    if signal == "L1CA":
        x = _sig()
        search = lambda: acquire_l1ca(x, FS, 0.0, 7)
    else:  # a pilot under a secondary code: blocks of two periods
        x = synth_pilot(E1, 11, 12e6, 0.0, 300.0, 1500, int(12e6 * 0.012), 45.0)
        search = lambda: acquire_signal(x, 12e6, 0.0, E1, 11, doppler_max=500.0)
    alone = search()
    calls = len(asked)
    with scipy.fft.set_workers(8):
        among = search()
    assert alone.detected and calls > 2 and len(asked) == 2 * calls and set(asked) == {1}
    assert np.array_equal(alone.grid, among.grid) and alone.doppler == among.doppler


@pytest.mark.parametrize("doppler", [4760.0, 4850.0, 4990.0, -4800.0, -4990.0])
@pytest.mark.parametrize("cn0", [45.0, 40.0])
def test_a_doppler_between_the_last_two_bins_is_interpolated(doppler, cn0):
    # the last bin was returned as it stood: up to 250 Hz off, where the FLL folds. A
    # parabola through three bins is within 100 Hz at these levels, as between inner bins
    x = synth_l1ca(7, FS, 0.0, doppler, 1000, int(FS * 0.020), cn0, True, seed=3)
    r = acquire_l1ca(x, FS, 0.0, 7)
    assert r.detected and abs(r.doppler - doppler) < 100.0
    assert -5000.0 <= r.doppler <= 5000.0


def test_a_doppler_beyond_the_search_reads_as_its_limit():
    # at 5700 Hz the three powers rise outward ever faster: the parabola through them has
    # no maximum, and its lowest point, 320 Hz inside the limit, is not the answer
    for doppler in (5150.0, 5400.0, 5700.0, -5150.0, -5400.0, -5700.0):
        x = synth_l1ca(7, FS, 0.0, doppler, 1000, int(FS * 0.020), 48.0, True, seed=3)
        assert acquire_l1ca(x, FS, 0.0, 7).doppler == (5000.0 if doppler > 0 else -5000.0)


def test_the_point_beyond_the_grid_is_not_published():
    # grid, bins, code offset and C/N0 are those of the search limits alone
    x = synth_l1ca(7, FS, 0.0, 4850.0, 1000, int(FS * 0.020), 45.0, True, seed=3)
    r = acquire_l1ca(x, FS, 0.0, 7)
    wide = acquire_l1ca(x, FS, 0.0, 7, doppler_max=5500.0)
    assert r.dopplers[0] == -5000.0 and r.dopplers[-1] == 5000.0 and r.grid.shape == (21, 4000)
    assert int(np.argmax(r.grid.max(axis=1))) == 20 and r.code_offset == wide.code_offset
    # the same three powers as the wider search has: the same vertex
    assert r.doppler == pytest.approx(wide.doppler, abs=1e-6)


def test_a_pilot_at_the_edge_of_the_search_is_interpolated():
    x = synth_pilot(L5, 3, 12e6, 0.0, -4930.0, 2000, int(12e6 * 0.020), 47.0)
    r = acquire_signal(x, 12e6, 0.0, L5, 3)
    assert r.detected and abs(r.doppler + 4930.0) < 60.0


def test_a_search_of_one_bin_returns_the_bin():
    x = synth_l1ca(7, FS, 0.0, 100.0, 1000, int(FS * 0.020), 45.0, True, seed=3)
    assert acquire_l1ca(x, FS, 0.0, 7, doppler_max=0.0).doppler == 0.0
