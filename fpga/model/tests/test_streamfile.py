"""The file a loop's dump stream is kept in: a header, fixed-width records, a CRC."""

import numpy as np
import pytest

from fpgamodel import stream
from fpgamodel.stream import RECORD_V1, Header


def _header(**changes) -> Header:
    values = {
        "version": 1,
        "signal": "L5",
        "prn": 18,
        "fs": 24e6,
        "f_if": 0.0,
        "doppler0": -1234.5678,
        "cn0_0": 44.25,
        "skip_first": True,
        "sources": ("ab" * 32, "cd" * 32),
        "tools": "python 3.12.3 numpy 2.5.4 glibc 2.39",
    }
    values.update(changes)
    return Header(**values)


def _records(n: int = 50) -> np.ndarray:
    rng = np.random.default_rng(3)
    r = np.zeros(n, dtype=RECORD_V1)
    r["count"] = np.arange(1, n + 1)
    r["sample"] = 2**40 + 24_000 * np.arange(n)  # past 32 bits
    r["chip_q"] = rng.integers(0, 4, n)
    r["code_frac"] = rng.integers(0, 2**32, n)
    r["sums"] = rng.integers(-(2**24), 2**24, (n, 8))
    r["carr_step"] = rng.integers(0, 2**32, n)
    r["code_lo"], r["code_hi"] = stream.split_code(7_322_921_413)
    r["locked"] = 1
    r["fading"] = rng.integers(0, 2, n)
    r["doppler"] = rng.normal(0.0, 1e3, n)
    r["cn0"] = 45.0
    r["rate_offset"] = rng.normal(0.0, 1.0, n)
    r["phase_lock"] = np.nan
    r["phase_lock"][n // 2 :] = 0.97
    return r


def test_records_go_through_the_file_unchanged(tmp_path):
    path = tmp_path / "a.stream"
    header, records = _header(), _records()
    stream.write(path, header, records)
    got_header, got = stream.read(path)
    assert got_header == header
    assert got.dtype == RECORD_V1 and got.tobytes() == records.tobytes()  # nan included


def test_the_record_is_the_layout_it_is_said_to_be():
    # count, sample: 16; chip_q, code_frac: 8; eight sums: 32; the two step words: 8; the
    # code word's high part and three flags: 4; four doubles: 32
    assert RECORD_V1.itemsize == 100
    assert RECORD_V1.names == (
        "count", "sample", "chip_q", "code_frac", "sums", "carr_step", "code_lo", "code_hi",
        "locked", "fading", "coasting", "doppler", "cn0", "rate_offset", "phase_lock",
    )  # fmt: skip
    assert RECORD_V1["sums"].shape == (8,) and RECORD_V1["sums"].base == np.dtype("<i4")
    assert RECORD_V1["count"] == np.dtype("<u8") and RECORD_V1["doppler"] == np.dtype("<f8")
    assert stream.HEADER.itemsize == 196


def test_a_code_step_of_34_bits_is_split_and_joined():
    word = 7_322_921_413  # GPS L5 at 24 MHz
    lo, hi = stream.split_code(word)
    assert (lo, hi) == (word & 0xFFFFFFFF, 1) and stream.join_code(lo, hi) == word
    assert stream.split_code(2**34 - 1) == (2**32 - 1, 3)
    assert stream.join_code(*stream.split_code(733_007_751)) == 733_007_751
    with pytest.raises(ValueError):
        stream.split_code(2**34)
    r = _records(3)
    assert list(stream.join_code(r["code_lo"], r["code_hi"])) == [word] * 3


def test_an_empty_stream_is_a_stream(tmp_path):
    path = tmp_path / "none.stream"
    stream.write(path, _header(skip_first=False), _records(0))
    header, got = stream.read(path)
    assert len(got) == 0 and header.skip_first is False


def test_a_header_that_does_not_fit_is_refused(tmp_path):
    for changes in (
        {"signal": "ANINELETTER"},
        {"tools": "x" * 65},
        {"sources": ("ab" * 32,)},
        {"sources": ("ab" * 31, "cd" * 32)},
        {"version": 3},
    ):
        with pytest.raises(ValueError):
            stream.write(tmp_path / "bad.stream", _header(**changes), _records(1))
    with pytest.raises(ValueError):
        stream.write(tmp_path / "bad.stream", _header(), np.zeros(2, dtype="<u8, <u8"))


def test_a_damaged_file_is_refused(tmp_path):
    path = tmp_path / "a.stream"
    stream.write(path, _header(), _records())
    whole = path.read_bytes()

    def refused(data: bytes, reason: str) -> None:
        bad = tmp_path / "bad.stream"
        bad.write_bytes(data)
        with pytest.raises(ValueError, match=reason) as e:
            stream.read(bad)
        assert "bad.stream" in str(e.value)

    refused(whole[:-1], "length")
    refused(whole[: -1 - RECORD_V1.itemsize], "length")
    middle = len(whole) // 2
    refused(whole[:middle] + bytes([whole[middle] ^ 0x01]) + whole[middle + 1 :], "CRC")
    other = whole[:4] + (3).to_bytes(4, "little") + whole[8:-4]
    refused(other + stream.crc(other), "version")
    # the records of one version under the number of another: the lengths do not fit
    other = whole[:4] + (2).to_bytes(4, "little") + whole[8:-4]
    refused(other + stream.crc(other), "length")
    refused(b"PGLX" + whole[4:], "not a stream")
    # a record count past the file, with a CRC that fits the file
    count = stream.HEADER.fields["records"][1]
    more = whole[:count] + (51).to_bytes(8, "little") + whole[count + 8 : -4]
    refused(more + stream.crc(more), "length")
    refused(whole[:100], "not a stream|length")
    refused(b"", "not a stream|length")
