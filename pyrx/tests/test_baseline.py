"""The file a reference track is kept in: every field of a `TrackResult` by name, type, shape
and bytes, and what a comparison says when one of them differs."""

import dataclasses
import time

import baseline
import freeze_set
import numpy as np
import pytest

from pyrx.acquisition import acquire_l1ca, acquire_signal
from pyrx.samples import ArraySamples
from pyrx.signalspec import L1CA, L5
from pyrx.synth import synth_l1ca, synth_pilot
from pyrx.tracking import TrackResult, track

SOURCES = {"pyrx": "0" * 64, "fpgamodel": "1" * 64}


@pytest.fixture(scope="module")
def l1_track() -> TrackResult:
    fs = 2.5e6
    x = synth_l1ca(4, fs, 0.0, 800.0, 500, int(fs * 0.25), 45.0, True)
    acq = acquire_l1ca(x[: int(fs * 0.01)], fs, 0.0, 4)
    return track(ArraySamples(x, fs), 0.0, L1CA, 4, acq.code_offset, acq.doppler, acq.cn0)


@pytest.fixture(scope="module")
def pilot_track() -> TrackResult:
    fs = 12e6
    x = synth_pilot(L5, 6, fs, 0.0, 300.0, 700, int(fs * 1.75), 48.0)
    acq = acquire_signal(x[: int(fs * 0.02)], fs, 0.0, L5, 6)
    r = track(ArraySamples(x, fs), 0.0, L5, 6, acq.code_offset, acq.doppler, acq.cn0)
    assert r.sec_sync is not None and len(r.symbols) > 0  # the fields a pilot adds are filled
    return r


def _written(tmp_path, fields, name="a.track"):
    path = tmp_path / name
    baseline.write(path, fields, SOURCES, baseline.tools())
    return path


@pytest.mark.parametrize("which", ["l1_track", "pilot_track"])
def test_a_track_goes_through_the_file_unchanged(which, request, tmp_path):
    r = request.getfixturevalue(which)
    fields = baseline.from_track(r)
    assert list(fields) == [f.name for f in dataclasses.fields(TrackResult)]
    back = baseline.read(_written(tmp_path, fields))
    assert list(back) == list(fields)
    assert baseline.first_difference(fields, back) is None
    again = baseline.to_track(back)
    for f in dataclasses.fields(TrackResult):
        was, now = getattr(r, f.name), getattr(again, f.name)
        assert type(now) is type(was), f.name  # a Python scalar comes back as one
        if isinstance(was, np.ndarray):
            assert now.dtype == was.dtype and now.tobytes() == was.tobytes(), f.name
        else:
            assert now == was, f.name


def test_a_field_that_is_none_survives_as_absent(l1_track, tmp_path):
    assert l1_track.symbols is None and l1_track.lost_at is None and l1_track.sec_sync is None
    back = baseline.read(_written(tmp_path, baseline.from_track(l1_track)))
    assert back["symbols"] is None and back["lost_at"] is None and back["sec_sync"] is None
    assert back["data_prompt"] is None
    assert baseline.to_track(back).symbols is None


def test_the_bytes_do_not_depend_on_when_they_are_written(l1_track, tmp_path):
    fields = baseline.from_track(l1_track)
    first = _written(tmp_path, fields, "first.track").read_bytes()
    time.sleep(1.0)
    assert _written(tmp_path, fields, "second.track").read_bytes() == first


def _changed(fields, name, value):
    out = dict(fields)
    out[name] = value
    return out


def test_each_kind_of_difference_is_named(pilot_track):
    a = baseline.from_track(pilot_track)
    assert baseline.first_difference(a, dict(a)) is None

    flag = baseline.first_difference(a, _changed(a, "locked", np.asarray(not pilot_track.locked)))
    assert flag.startswith("locked")

    corr = a["corr"].copy()
    corr[17, 2] = -corr[17, 2]  # one sample's sign
    sign = baseline.first_difference(a, _changed(a, "corr", corr))
    assert sign.startswith("corr[17, 2]")

    doppler = a["doppler"].copy()
    doppler[5] = np.nextafter(doppler[5], np.inf)  # one unit in the last place
    assert baseline.first_difference(a, _changed(a, "doppler", doppler)).startswith("doppler[5]")

    dtype = baseline.first_difference(a, _changed(a, "t", a["t"].astype(np.float32)))
    assert dtype.startswith("t:") and "<f8" in dtype and "<f4" in dtype

    shape = baseline.first_difference(a, _changed(a, "cn0", a["cn0"][:-1]))
    assert shape.startswith("cn0:") and "shape" in shape

    absent = baseline.first_difference(a, _changed(a, "symbols", None))
    assert absent.startswith("symbols:") and "absent" in absent

    fewer = {k: v for k, v in a.items() if k != "held"}
    assert baseline.first_difference(a, fewer).startswith("held:")
    assert baseline.first_difference(fewer, a).startswith("held:")


def test_values_that_compare_equal_but_differ_in_bytes_are_a_difference(l1_track):
    a = baseline.from_track(l1_track)
    code_error = a["code_error"].copy()
    assert np.isnan(code_error[0])  # nan between the DLL's updates
    assert baseline.first_difference(a, _changed(a, "code_error", code_error)) is None
    zero = _changed(a, "phase", np.zeros_like(a["phase"]))
    minus = _changed(a, "phase", -zero["phase"])
    assert baseline.first_difference(zero, minus).startswith("phase[0]")


def test_a_damaged_file_is_refused(pilot_track, tmp_path):
    path = _written(tmp_path, baseline.from_track(pilot_track))
    whole = path.read_bytes()

    def refused(data: bytes, reason: str) -> None:
        bad = tmp_path / "bad.track"
        bad.write_bytes(data)
        with pytest.raises(ValueError, match=reason) as e:
            baseline.read(bad)
        assert "bad.track" in str(e.value)

    refused(whole[:-1], "cut short|length")
    middle = len(whole) // 2
    refused(whole[:middle] + bytes([whole[middle] ^ 0x10]) + whole[middle + 1 :], "CRC")
    refused(whole.replace(b"PGTB 1\n", b"PGTB 2\n", 1), "version")
    refused(b"PGTX 1\n" + whole[7:], "not a baseline")
    # a header that promises more bytes than the file holds, with a CRC that fits the file
    line = whole.index(b"\n", 7)
    grown = whole[:line].replace(b'"shape": [', b'"shape": [9', 1) + whole[line:-4]
    refused(grown + baseline.crc(grown), "cut short|length")
    # bytes after the fields the header names, with a CRC that fits the file
    longer = whole[:-4] + b"\0"
    refused(longer + baseline.crc(longer), "length")
    refused(b"", "not a baseline")


def test_a_prefix_of_a_file_never_reads_as_a_track(l1_track, tmp_path):
    whole = _written(tmp_path, baseline.from_track(l1_track)).read_bytes()
    part = tmp_path / "part.track"
    for cut in (7, 40, len(whole) // 3, len(whole) - 5):
        part.write_bytes(whole[:cut])
        with pytest.raises(ValueError):
            baseline.read(part)


def test_the_header_carries_the_sources_and_the_tools(l1_track, tmp_path):
    path = _written(tmp_path, baseline.from_track(l1_track))
    header = baseline.read_header(path)
    assert header["sources"] == SOURCES
    assert header["tools"] == baseline.tools()
    assert set(baseline.tools()) == {"python", "numpy", "libc"}
    assert all(baseline.tools().values())


def test_the_tree_digest_follows_a_source_byte(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "a.py").write_text("x = 1\n")
    (tmp_path / "pkg" / "b.py").write_text("y = 2\n")
    (tmp_path / "pkg" / "notes.txt").write_text("not a source\n")
    first = baseline.tree_digest(tmp_path)
    assert len(first) == 64 and baseline.tree_digest(tmp_path) == first
    (tmp_path / "pkg" / "notes.txt").write_text("changed\n")
    assert baseline.tree_digest(tmp_path) == first  # only the .py files count
    (tmp_path / "pkg" / "b.py").write_text("y = 3\n")
    second = baseline.tree_digest(tmp_path)
    assert second != first
    (tmp_path / "pkg" / "b.py").rename(tmp_path / "pkg" / "c.py")  # a name counts too
    assert baseline.tree_digest(tmp_path) not in (first, second)
    (tmp_path / "pkg" / "c.py").rename(tmp_path / "pkg" / "b.py")
    # contents moved between two files are not the same tree
    (tmp_path / "pkg" / "a.py").write_text("y = 3\n")
    (tmp_path / "pkg" / "b.py").write_text("x = 1\n")
    assert baseline.tree_digest(tmp_path) not in (first, second)


def test_a_scalar_is_stored_with_shape_none_and_text_as_its_bytes(pilot_track, tmp_path):
    header = baseline.read_header(_written(tmp_path, baseline.from_track(pilot_track)))
    listed = {f["name"]: f for f in header["fields"]}
    assert listed["prn"]["shape"] == [] and listed["prn"]["dtype"] == "<i8"
    assert listed["locked"]["dtype"] == "|b1" and listed["signal"]["dtype"] == "|S2"
    assert listed["corr"]["shape"] == [len(pilot_track.t), 4] and listed["corr"]["dtype"] == "<c8"
    assert listed["lost_at"] == {"name": "lost_at", "dtype": "", "shape": [], "present": False}


def test_a_set_s_tracks_are_named_from_its_acquisition_file(tmp_path):
    acq = {
        "signal": np.array([b"L1CA", b"L5", b"E1"], dtype="S4"),
        "prn": np.array([4, 18, 2]),
        "code_offset": np.array([1e-4, 2e-4, 3e-4]),
        "doppler": np.array([1000.0, -2000.0, 3000.0]),
        "cn0": np.array([43.0, 45.0, 46.0]),
    }
    acq = baseline.read(_written(tmp_path, acq, "parked.acq"))
    assert freeze_set.tracks("parked", acq) == ["parked-L1CA-04", "parked-L5-18", "parked-E1-02"]
    assert freeze_set.tracks("parked", acq, loops_only=True) == ["parked-L1CA-04", "parked-L5-18"]
    assert freeze_set.parse("parked-L5-18") == ("parked", "L5", 18)
    assert freeze_set.seed(acq, "L5", 18) == (2e-4, -2000.0, 45.0)
    for bad in ("parked-L2C-01", "walk-L1CA-01", "drive-E1-02", "parked-L5-x"):
        with pytest.raises(ValueError):
            freeze_set.parse(bad)
    assert freeze_set.first_sample("parked") == 0
    assert freeze_set.first_sample("drive") == 5_040_000_000
    assert freeze_set.source("drive", "L5").iq and not freeze_set.source("drive", "L1").iq
