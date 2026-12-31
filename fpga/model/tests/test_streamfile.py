"""The file a loop's dump stream is kept in: a header, fixed-width records, a CRC."""

from dataclasses import replace

import numpy as np
import pytest
import scripted

from fpgamodel import stream
from fpgamodel.loop import EV_GAP, EV_LATE, Tracker
from fpgamodel.stream import RECORD_V1, RECORD_V2, Header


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


def test_records_that_are_no_list_of_records_are_refused(tmp_path):
    # a table of records would be written whole under the count of its rows, a file the
    # reader refuses; a file already there is left as it is
    path = tmp_path / "a.stream"
    stream.write(path, _header(), _records(4))
    before = path.read_bytes()
    r = _records(6)
    for records in (r.reshape(1, 6), r.reshape(6, 1), r.reshape(2, 3), r[0], np.zeros((), dtype=RECORD_V1)):
        with pytest.raises(ValueError, match="one after the other"):
            stream.write(path, _header(), records)
        assert path.read_bytes() == before
    # every other record of a list is a list
    stream.write(path, _header(), r[::2])
    assert stream.read(path)[1].tobytes() == np.ascontiguousarray(r[::2]).tobytes()


def test_header_text_that_does_not_read_back_is_refused(tmp_path):
    # the header's fields are padded with zero bytes, so text that ends in one reads back
    # without it
    path = tmp_path / "a.stream"
    for changes in ({"signal": "\0"}, {"signal": "L5\0"}, {"tools": "tool\0\0"}, {"tools": "\0"}):
        with pytest.raises(ValueError, match="does not fit the header"):
            stream.write(path, _header(**changes), _records(1))
        assert not path.exists()
    # the fields' whole width in characters of several bytes, and no tools' text at all
    for changes in ({"signal": "\u00e9" * 4}, {"tools": "\u20ac" * 21 + "x"}, {"tools": ""}, {"tools": "a\0b"}):
        stream.write(path, _header(**changes), _records(1))
        assert stream.read(path)[0] == _header(**changes)


def test_text_that_is_not_utf_8_is_refused_with_the_file_s_name(tmp_path):
    path = tmp_path / "a.stream"
    stream.write(path, _header(), _records(2))
    whole = path.read_bytes()
    for field in ("signal", "tools"):
        at = stream.HEADER.fields[field][1]
        data = whole[:at] + b"\xff" + whole[at + 1 : -4]
        bad = tmp_path / "bad.stream"
        bad.write_bytes(data + stream.crc(data))
        with pytest.raises(ValueError, match=f"bad.stream: the {field}.* is not UTF-8") as e:
            stream.read(bad)
        assert isinstance(e.value.__cause__, UnicodeDecodeError)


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


def _told(lost_at=(), late_at=()):
    """The version 2 records of an L1 loop on 1,200 dumps of a tone, told of five dumps
    lost before the dumps `lost_at` and of a late commit before those of `late_at`."""
    loop = Tracker(24e6, 6e6, 250.0)
    records = np.zeros(1200, dtype=RECORD_V2)
    count = 0
    for i, d in enumerate(scripted.tone(1200, turn=0.01, early=300, late=200)):
        lost = 5 if i in lost_at else 0
        count += 1 + lost
        if i in late_at:
            loop.late_commit()
        result = loop.update(replace(d, epoch=count), lost)
        records[i] = stream.result_record(result)
        records[i]["count"], records[i]["lost"], records[i]["late"] = count, lost, i in late_at
        records[i]["sums"] = (d.ie, d.qe, d.ip, d.qp, d.il, d.ql, d.ipd, d.qpd)
    return records


def test_a_replay_tells_the_loop_what_was_lost_and_late():
    records = _told(lost_at=(40, 700), late_at=(41, 900))
    assert [int(e) & (EV_GAP | EV_LATE) for e in records["events"][[40, 41, 700, 900]]] == [
        EV_GAP, EV_LATE, EV_GAP, EV_LATE
    ]  # fmt: skip
    got = stream.replay(Tracker(24e6, 6e6, 250.0), records)
    assert got.tobytes() == records.tobytes()
    assert stream.first_difference(got, records) is None
    # a record that does not say the commit was late, or how many dumps were lost
    changed = records.copy()
    changed["late"][900] = 0
    got = stream.replay(Tracker(24e6, 6e6, 250.0), changed)
    assert stream.first_difference(got, changed) == (900, "events")
    changed = records.copy()
    changed["lost"][700] = 0
    with pytest.raises(ValueError, match="dump epoch"):
        stream.replay(Tracker(24e6, 6e6, 250.0), changed)


def test_the_first_difference_is_the_first_record_and_its_first_field():
    records = _told()
    assert stream.first_difference(records, records.copy()) is None
    changed = records.copy()
    changed["cn0"][1100] += 1e-9
    changed["doppler"][1000] = np.nextafter(changed["doppler"][1000], np.inf)
    changed["carr_step"][[1000, 1100]] ^= 1
    assert stream.first_difference(changed, records) == (1000, "carr_step")
    # doubles are compared as bits: a zero of the other sign is another value
    changed = records.copy()
    assert changed["rate_offset"][3] == 0.0
    changed["rate_offset"][3] = -0.0
    assert stream.first_difference(changed, records) == (3, "rate_offset")
    # what the channel gave and what the loop was told is not the loop's to differ in
    changed = records.copy()
    changed["sample"][5], changed["lost"][6] = 1, 1
    assert stream.first_difference(changed, records) is None
    with pytest.raises(ValueError, match="as many"):
        stream.first_difference(records[:-1], records)


def test_only_version_2_records_are_replayed():
    with pytest.raises(ValueError, match="version 2"):
        stream.replay(Tracker(24e6, 6e6, 250.0), np.zeros(3, dtype=RECORD_V1))
