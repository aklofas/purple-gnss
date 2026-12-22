import numpy as np
import pytest

from pyrx.samples import ArraySamples, SampleFile, read_samples


def test_read_iq_negates_q(tmp_path):
    raw = np.array([1, 2, 3, 4, -5, 6], dtype=np.int8)  # I,Q,I,Q,I,Q
    p = tmp_path / "x.bin"
    raw.tofile(p)
    x = read_samples(p, fs=3.0, iq=True)
    assert x.dtype == np.complex64
    np.testing.assert_array_equal(x, np.array([1 - 2j, 3 - 4j, -5 - 6j], dtype=np.complex64))


def test_read_real_file(tmp_path):
    raw = np.array([7, -8, 9], dtype=np.int8)
    p = tmp_path / "x.bin"
    raw.tofile(p)
    x = read_samples(p, fs=3.0, iq=False)
    np.testing.assert_array_equal(x, np.array([7, -8, 9], dtype=np.complex64))


def test_read_offset_and_duration(tmp_path):
    raw = np.arange(10, dtype=np.int8)
    p = tmp_path / "x.bin"
    raw.tofile(p)
    x = read_samples(p, fs=10.0, iq=False, t_start=0.3, duration=0.4)
    np.testing.assert_array_equal(x.real, [3, 4, 5, 6])


def test_read_samples_past_end(tmp_path):
    raw = np.arange(10, dtype=np.int8)
    p = tmp_path / "x.bin"
    raw.tofile(p)
    with pytest.raises(ValueError):
        read_samples(p, fs=10.0, iq=False, t_start=0.5, duration=1.0)


def test_samplefile_matches_read_samples(tmp_path):
    raw = np.arange(-6, 6, dtype=np.int8)  # 6 I/Q pairs
    p = tmp_path / "x.bin"
    raw.tofile(p)
    f = SampleFile(p, fs=6.0, iq=True)
    assert f.n_samples == 6 and f.fs == 6.0
    np.testing.assert_array_equal(f.read(2, 3), read_samples(p, 6.0, True)[2:5])


def test_samplefile_real(tmp_path):
    raw = np.array([3, -4, 5], dtype=np.int8)
    p = tmp_path / "x.bin"
    raw.tofile(p)
    f = SampleFile(p, fs=3.0, iq=False)
    np.testing.assert_array_equal(f.read(1, 2), np.array([-4, 5], dtype=np.complex64))


def test_samplefile_read_past_end(tmp_path):
    raw = np.zeros(4, dtype=np.int8)
    p = tmp_path / "x.bin"
    raw.tofile(p)
    with pytest.raises(ValueError):
        SampleFile(p, fs=4.0, iq=False).read(2, 3)


def test_arraysamples():
    x = np.arange(5, dtype=np.complex64)
    a = ArraySamples(x, fs=5.0)
    assert a.n_samples == 5
    np.testing.assert_array_equal(a.read(3, 2), x[3:5])
    with pytest.raises(ValueError):
        a.read(4, 2)


@pytest.mark.parametrize("n_bytes", [1, 2, 3, 5, 6, 7])
def test_an_odd_last_byte_of_an_iq_file_is_dropped(tmp_path, n_bytes):
    # three bytes gave two samples, the second with the first one's Q; five raised an error
    # of the array arithmetic. The memory-mapped reader has always dropped the byte
    p = tmp_path / "x.bin"
    np.arange(1, n_bytes + 1, dtype=np.int8).tofile(p)
    whole = read_samples(p, 1.0, True)
    mapped = SampleFile(p, 1.0, True)
    assert len(whole) == n_bytes // 2 == mapped.n_samples
    np.testing.assert_array_equal(whole, mapped.read(0, mapped.n_samples))
    np.testing.assert_array_equal(whole, [2 * k + 1 - 1j * (2 * k + 2) for k in range(n_bytes // 2)])
    if n_bytes >= 2:  # from the last whole pair on
        last = read_samples(p, 1.0, True, t_start=n_bytes // 2 - 1)
        np.testing.assert_array_equal(last, whole[-1:])
    with pytest.raises(ValueError, match="requested"):  # an asked count is still owed in full
        read_samples(p, 1.0, True, duration=n_bytes // 2 + 1)
