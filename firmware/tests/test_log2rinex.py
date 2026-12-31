"""The host tool that writes RINEX observation and navigation files from a receiver's log.

Each log of record gives, byte for byte, the files `pyrx`'s writers give for the model's
observations and for the data sets of the model's store; `pyrx-pvt` and `pyrx-rtk` take
the files. A log the tool cannot date is refused with one line, and a damaged one is read
around.
"""

import functools
import os
import sys
from dataclasses import replace
from datetime import datetime
from math import hypot
from pathlib import Path

import numpy as np
import pymap3d
import pyrx.rinex
import pytest
import record_sessions
import test_fix
import test_store
from conftest import FIRMWARE, capture_file, needs_record
from pyrx.gpstime import WEEK_S
from pyrx.observations import Observations
from pyrx.rinex import (
    read_rinex_header,
    read_rinex_nav,
    read_rinex_observations,
    write_rinex_nav,
    write_rinex_observations,
)

from fpgamodel import obslog, session
from fpgamodel.fix import FIX_OK
from fpgamodel.obs import Cell, EpochRecord
from fpgamodel.store import Store

sys.path.insert(0, str(FIRMWARE / "tools"))

import log2rinex

CODES = {"L1CA": "G1C", "L5": "G5Q", "E5A": "E5Q"}  # the sessions' signals as RINEX has them
COLUMNS = ("G1C", "G5Q", "E5Q")
BASE = "cors/base_20261103_0300_0330_gps.rnx"  # the half hour of the drive, 1 s
WEEK_MS = 1000 * WEEK_S
ALPHA, BETA = (2**-30, 2**-27, 2**-24, 2**-24), (2**11, 2**14, 2**16, 2**16)  # the fields' units
# A pseudorange is written to the millimeter, so each is up to 0.5 mm off the logged one,
# and a position with its clock moves by at most that times the root of the count of
# satellites times the geometry's factor: five satellites at a GDOP of 4.2 in these
# sessions, 4.7 mm (1.8 mm at most was measured). The Doppler is written to 0.001 Hz, up
# to 0.1 mm/s of range rate off: 0.9 mm/s the same way (0.4 measured). The command's own
# output is rounded far below that: 1e-9 degrees, 0.1 mm of height, 1e-12 s, 0.1 mm/s.
ROUNDING_M, ROUNDING_M_S = 5e-3, 1e-3


@pytest.fixture(autouse=True)
def one_date_of_run(monkeypatch):
    """A file's header names the second it was written in: one second for every file of
    a test, so that two files of the same content are the same bytes."""

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2027, 1, 1, tzinfo=tz)

    monkeypatch.setattr(pyrx.rinex, "datetime", Clock)


@functools.cache
def model(name: str):
    """The model's records of a session of record, as `session.run` gives them."""
    needs_record()
    header, sets = session.read(record_sessions.session_file(name))
    warm = test_fix.warm_sets() if header.warm else ()
    return session.run(header, sets, record_sessions.streams_of(header.set_name), warm)


def observations(epochs) -> list[Observations]:
    """The model's epochs as `pyrx`'s writer takes them, each in the week the session
    comes to name."""
    week = next(e.week for e in epochs if e.week is not None)
    out = []
    for e in epochs:
        sats = tuple(sorted({f"{c.system}{c.prn:02d}" for c in e.cells}))
        values = np.full((4, len(sats), len(COLUMNS)), np.nan)
        lli = np.zeros((len(sats), len(COLUMNS)), dtype=int)
        for c in e.cells:
            at = sats.index(f"{c.system}{c.prn:02d}"), COLUMNS.index(CODES[c.signal])
            phase = np.nan if c.phase is None else c.phase
            values[(slice(None), *at)] = c.pseudorange, phase, c.doppler, c.cn0
            lli[at] = c.lli
        out.append(Observations(week, e.ms / 1000.0, sats, COLUMNS, *values, lli))
    return out


def files_of(log: bytes, folder: Path, *more: str) -> tuple[int, Path, Path]:
    """The tool on a log: its status and the two files it was asked for."""
    folder.mkdir(exist_ok=True)
    (folder / "in.log").write_bytes(log)
    obs, nav = folder / "out.obs", folder / "out.nav"
    status = log2rinex.main([str(folder / "in.log"), "--obs", str(obs), "--nav", str(nav), *more])
    return status, obs, nav


def log_of_record(name: str) -> bytes:
    needs_record()
    return record_sessions.log_file(name).read_bytes()


@pytest.mark.parametrize("name", record_sessions.OF_RECORD)
def test_the_files_are_the_writers_of_the_model_s(name, tmp_path, capsys):
    """What this holds: the tool's reading of the log (every epoch, cell and block of the
    model's session is in the files) and its rule for an epoch without a week. The
    conversion of an epoch for the writer is written here a second time, as the tool has
    it: what a field of the file is, and which values go where, is held by
    test_a_cell_s_fields_as_the_file_has_them and by the files' readers below."""
    records = model(name)
    status, obs, nav = files_of(log_of_record(name), tmp_path, "--marker", "PGNS")
    assert status == 0
    epochs = [content for kind, content in records if kind == session.REC_EPOCH]
    write_rinex_observations(tmp_path / "model.obs", observations(epochs), "PGNS")
    assert obs.read_bytes() == (tmp_path / "model.obs").read_bytes()
    # the data sets of the model's store after the session's blocks, satellites ascending
    store = Store()
    for kind, content in records:
        if kind == session.REC_BLOCK:
            store.block(content[1])
    sets = [store.current[key] for key in sorted(store.current)]
    assert len(sets) >= 3  # the drive has three tagged satellites
    write_rinex_nav(
        tmp_path / "model.nav", [ds.eph for ds in sets], [ds.tow1 for ds in sets], store.iono()
    )
    assert nav.read_bytes() == (tmp_path / "model.nav").read_bytes()
    # and it says what it wrote
    out = capsys.readouterr().out
    undated = sum(e.week is None for e in epochs)
    assert f"EPOCHS {len(epochs)}, {undated} of them logged without a week" in out
    assert f"DATA SETS {len(sets)}" in out


def test_the_marker_has_a_default(tmp_path):
    status, obs, _ = files_of(log_of_record("parked-1s"), tmp_path)
    assert status == 0 and read_rinex_header(obs).marker == "PURPLE"


CELL = Cell("G", 7, "L1CA", 2.1e7, 1234.5, -800.0, 45.0, 0, 0, False)


def made(*epochs: tuple[int, int | None], blocks=(), cells=(CELL,)) -> bytes:
    """A log with the blocks, each as (slot, block), and after them the cells at each
    (ms, week)."""
    head = obslog.LogHeader(0x001F0500, 24_000_000, 1, 1000, 10)
    records = [(obslog.REC_HEADER, head), *((obslog.REC_BLOCK, b) for b in blocks)]
    for i, (ms, week) in enumerate(epochs):
        records.append((obslog.REC_EPOCH, EpochRecord(i, 24_000_000 * i, ms, week, cells)))
    return obslog.pack(records)


def dates(obs: Path) -> list[tuple[int, float]]:
    return [(e.week, e.tow) for e in read_rinex_observations(obs, ("G1C",))]


def test_an_epoch_without_a_week_takes_the_week_a_record_near_it_names(tmp_path, capsys):
    # the next record that names one, and the last one where none follows
    log = made((5000, None), (6000, None), (7000, 2300), (8000, None), (9000, 2300), (10000, None))
    status, obs, _ = files_of(log, tmp_path)
    assert status == 0
    assert dates(obs) == [(2300, float(s)) for s in range(5, 11)]
    assert "EPOCHS 6, 4 of them logged without a week" in capsys.readouterr().out
    # across the week's end the week before, and the week after
    end = WEEK_MS - 1000
    log = made((end - 1000, None), (end, None), (0, 2300), (1000, None))
    status, obs, _ = files_of(log, tmp_path)
    assert status == 0
    assert dates(obs) == [(2299, WEEK_S - 2.0), (2299, WEEK_S - 1.0), (2300, 0.0), (2300, 1.0)]
    log = made((end - 1000, 2300), (end, None), (0, None), (1000, None))
    status, obs, _ = files_of(log, tmp_path)
    assert status == 0
    assert dates(obs) == [(2300, WEEK_S - 2.0), (2300, WEEK_S - 1.0), (2301, 0.0), (2301, 1.0)]
    # the nearest record that names one, in a log of days
    day = 86_400_000
    status, obs, _ = files_of(made((0, 2300), (4 * day, 2300), (5 * day, None)), tmp_path)
    assert status == 0 and [week for week, _ in dates(obs)] == [2300, 2300, 2300]
    # and an epoch that names its week keeps it, whatever the next one names
    status, obs, _ = files_of(made((5000, 2300), (6000, 2301)), tmp_path)
    assert status == 0 and dates(obs) == [(2300, 5.0), (2301, 6.0)]


def test_a_cell_s_fields_as_the_file_has_them(tmp_path):
    # a phase the receiver did not give is a blank field, the two indicator bits follow a
    # phase, and a satellite's second signal has its own columns
    cells = (
        CELL,
        Cell("G", 8, "L1CA", 2.2e7, None, 150.25, 38.5, 0, 0, False),
        Cell("G", 8, "L5", 2.2e7 + 3.0, -77.125, 112.0, 41.0, 3, 0, False),
    )
    status, obs, _ = files_of(made((5000, 2300), cells=cells), tmp_path)
    assert status == 0
    lines = obs.read_text().splitlines()

    def field(value: float, indicator: str = " ") -> str:
        return f"{value:14.3f}{indicator} "

    blank = " " * 16
    first = "G07" + field(2.1e7) + field(1234.5) + field(-800.0) + field(45.0)
    second = "G08" + field(2.2e7) + blank + field(150.25) + field(38.5)
    second += field(2.2e7 + 3.0) + field(-77.125, "3") + field(112.0) + field(41.0)
    assert lines[-2:] == [first.rstrip(), second.rstrip()]


def test_a_log_without_a_data_set_gives_the_observation_file_alone(tmp_path, capsys):
    status, obs, nav = files_of(made((5000, 2300), (6000, 2300)), tmp_path)
    assert status == 0 and len(dates(obs)) == 2 and not nav.exists()
    assert "no data set in the log: no navigation file" in capsys.readouterr().out


def test_the_navigation_file_has_every_data_set_the_blocks_complete(tmp_path, capsys):
    # satellites ascending whatever the blocks' order, a satellite's two issues in theirs,
    # none for a satellite without its subframe 3, the ionosphere parameters that came last
    count = test_store.COUNT

    def page(scale: int) -> dict:
        fields = {"page_sv_id": 56}
        fields.update({f"alpha{i}": scale * unit for i, unit in enumerate(ALPHA)})
        fields.update({f"beta{i}": scale * unit for i, unit in enumerate(BETA)})
        return fields

    blocks = [
        *test_store.issue(150, count, prn=9),
        test_store.block(4, count + 3, page(1), prn=9),
        *test_store.issue(149, count + 5, prn=4),
        *test_store.issue(151, count + 10, prn=4),
        test_store.block(4, count + 13, page(3), prn=4),
        *test_store.issue(152, count + 15, prn=6)[:2],
    ]
    log = made((5000, 2300), blocks=[(k % 3, b) for k, b in enumerate(blocks)])
    status, _, nav = files_of(log, tmp_path)
    assert status == 0 and "DATA SETS 3" in capsys.readouterr().out
    ephs, iono = read_rinex_nav(nav)
    assert [(e.prn, e.iode) for e in ephs] == [(4, 149), (4, 151), (9, 150)]
    # to the four places the file has
    assert iono.alpha == pytest.approx([3 * unit for unit in ALPHA], rel=1e-4)
    assert iono.beta == pytest.approx([3 * unit for unit in BETA], rel=1e-4)
    # each with the time of week of its subframe 1
    assert [e.ttr for e in ephs] == [6.0 * (count + n - 1) for n in (5, 10, 0)]


def refused(
    log: bytes, folder: Path, capsys, reason: str, dropped: int = 0, *more: str
) -> list[str]:
    """The tool refuses the log with status 2 and one line that has the reason, behind a
    line for each frame the capture dropped, and leaves no file."""
    capsys.readouterr()
    status, obs, nav = files_of(log, folder, *more)
    out, err = capsys.readouterr()
    assert status == 2 and not obs.exists() and not nav.exists() and not list(folder.glob("*.part"))
    lines = err.splitlines()
    assert out == "" and len(lines) == dropped + 1 and reason in lines[-1], err
    assert all(": offset " in line for line in lines[:-1]), err
    return lines


def test_the_tool_refuses_what_it_cannot_date(tmp_path, capsys):
    log = log_of_record("parked-1s")
    frames = obslog.split(log)[0]
    assert frames[0][1] == obslog.REC_HEADER
    # no whole frame: nothing, text alone, a frame's first bytes
    for nothing in (b"", b"SERVICE 0x1 0x2\r\n"):
        refused(nothing, tmp_path, capsys, "no whole record")
    lines = refused(log[:20], tmp_path, capsys, "no whole record", 1)
    assert lines[0].endswith("in.log: offset 0: cut short, 20 bytes dropped")
    # no header
    refused(log[frames[1][0] :], tmp_path, capsys, "no header")
    # a header that the capture damaged is named before the refusal
    damaged = bytearray(log)
    damaged[6] ^= 1
    assert refused(bytes(damaged), tmp_path, capsys, "no header", 1)[0].endswith(
        f"offset 0: damaged, {frames[1][0]} bytes dropped"
    )
    # a record before the header is the end of another log: its blocks and its fixes are
    # not this log's, whatever their order says
    for kind in (obslog.REC_FIX, obslog.REC_BLOCK, obslog.REC_EVENT, obslog.REC_EPOCH):
        _, _, payload = next(f for f in frames if f[1] == kind)
        refused(
            obslog.frame(kind, payload) + log, tmp_path, capsys, "a record before the log's header"
        )
    # two logs, as a console holds them when the excerpt has started over
    refused(log + b"O 0x1\r\n" + log, tmp_path, capsys, "2 logs in one file")
    # and when the console had no room for the second one's header
    refused(log + log[frames[1][0] :], tmp_path, capsys, "not after the one before")
    # one epoch twice is not after itself
    at, _, payload = next(f for f in frames if f[1] == obslog.REC_EPOCH)
    again = obslog.frame(obslog.REC_EPOCH, payload)
    end = at + len(again)
    assert log[at:end] == again
    refused(log[:end] + again + log[end:], tmp_path, capsys, "not after the one before")
    # another format's header
    other = np.frombuffer(frames[0][2], obslog.HEADER).copy()
    other["format"] = obslog.FORMAT + 1
    head = obslog.frame(obslog.REC_HEADER, other.tobytes())
    refused(head + log[frames[1][0] :], tmp_path, capsys, f"format {obslog.FORMAT + 1}")
    # no week: the log up to the first epoch that names one, and a log without epochs
    weeks = [
        (offset, np.frombuffer(payload, obslog.EPOCH, 1)[0]["week"])
        for offset, kind, payload in frames
        if kind == obslog.REC_EPOCH
    ]
    first = next(offset for offset, week in weeks if week != obslog.NO_WEEK)
    assert weeks[0][0] < first
    refused(log[:first], tmp_path, capsys, "names no week")
    refused(log[: weeks[0][0]], tmp_path, capsys, "names no week")
    # a file that is not there
    capsys.readouterr()
    missing = [
        str(tmp_path / "none.log"),
        "--obs",
        str(tmp_path / "o"),
        "--nav",
        str(tmp_path / "n"),
    ]
    assert log2rinex.main(missing) == 2
    assert "none.log" in capsys.readouterr().err


def edited(log: bytes, kind: int, edit) -> bytes:
    """The log with the payload of its first record of `kind` edited: every frame whole."""
    out, done = b"", False
    for _, k, payload in obslog.split(log)[0]:
        new = bytearray(payload)
        if k == kind and not done:
            edit(new)
            done = True
        out += obslog.frame(k, bytes(new))
    assert done
    return out


def cell_set(field: str, value, cells: int = 1):
    def edit(payload):
        np.frombuffer(payload, obslog.epoch_dtype(cells))["obs"][0][0][field] = value

    return edit


def test_content_no_receiver_logs_is_refused(tmp_path, capsys):
    # logs whose every frame is whole: what a record says is refused, each with one line
    week = (5000, 2300)
    refused(made(week, cells=(CELL, CELL)), tmp_path, capsys, "epoch 0: two cells of G07 L1CA")
    other = Cell("G", 7, "L1CA", 2.0e7, None, 1.0, 30.0, 0, 0, False)
    refused(
        made(week, week, cells=(CELL, replace(CELL, prn=8), other)),
        tmp_path,
        capsys,
        "two cells of G07 L1CA",
    )
    for prn in (0, 100, 123, 255):
        refused(
            made(week, cells=(replace(CELL, prn=prn),)),
            tmp_path,
            capsys,
            f"epoch 0: a satellite number of {prn}",
        )
    log = made(week, (6000, 2300))
    for field, value in (
        ("doppler", np.inf),
        ("pseudorange", np.nan),
        ("cn0", -np.inf),
        ("phase", np.inf),
    ):
        bad = edited(log, obslog.REC_EPOCH, cell_set(field, value))
        refused(bad, tmp_path, capsys, "epoch 0: G07 L1CA has a value that is not a number")
    # a phase the receiver did not give is not read, whatever its bytes are
    blank = made(week, cells=(replace(CELL, phase=None),))
    assert (
        files_of(edited(blank, obslog.REC_EPOCH, cell_set("phase", np.inf)), tmp_path / "blank")[0]
        == 0
    )
    # a signal and a system the format does not have
    refused(
        edited(log, obslog.REC_EPOCH, cell_set("signal", 4)),
        tmp_path,
        capsys,
        "signal code 4 is none this format has",
    )
    refused(
        edited(log, obslog.REC_EPOCH, cell_set("system", b"Q")), tmp_path, capsys, "system b'Q'"
    )
    # a block whose words do not decode: the receiver logs a block that passed its parity
    blocks = [(0, b) for b in test_store.issue(150, test_store.COUNT, prn=9)]
    whole = made(week, blocks=blocks)
    assert files_of(whole, tmp_path / "whole")[0] == 0 and (tmp_path / "whole" / "out.nav").exists()

    def turned(payload):
        np.frombuffer(payload, obslog.BLOCK)["words"][0][0] ^= 0x0001_0000

    refused(
        edited(whole, obslog.REC_BLOCK, turned),
        tmp_path,
        capsys,
        "block 0, of slot 0 and PRN 9: its words do not decode",
    )
    # a value too wide for its field in the file, a marker too long for its
    refused(edited(log, obslog.REC_EPOCH, cell_set("pseudorange", 1e15)), tmp_path, capsys, "")
    refused(log, tmp_path, capsys, "", 0, "--marker", "M" * 61)
    capsys.readouterr()


def test_the_two_files_are_written_whole_or_not_at_all(tmp_path, capsys, monkeypatch):
    week = (5000, 2300)
    with_sets = made(week, blocks=[(0, b) for b in test_store.issue(150, test_store.COUNT, prn=9)])
    without = made(week, (6000, 2300))
    old = {"out.obs": b"the observations of another log\n", "out.nav": b"its navigation file\n"}

    def folder(name: str, before=old) -> Path:
        (tmp_path / name).mkdir()
        for file, content in before.items():
            (tmp_path / name / file).write_bytes(content)
        return tmp_path / name

    def files(name: str) -> dict:
        return {x.name: x.read_bytes() for x in (tmp_path / name).iterdir() if x.name != "in.log"}

    assert (
        files_of(with_sets, folder("ref", {}))[0] == 0
        and files_of(without, folder("ref2", {}))[0] == 0
    )
    ref, ref2 = files("ref"), files("ref2")
    assert sorted(ref) == ["out.nav", "out.obs"] and sorted(ref2) == ["out.obs"]
    capsys.readouterr()
    # over the files of another log: both replaced; without a data set the older navigation
    # file does not stay beside the new observations
    assert files_of(with_sets, folder("over"))[0] == 0 and files("over") == ref
    assert "removed" not in capsys.readouterr().out
    status, _, nav = files_of(without, folder("none"))
    assert status == 0 and files("none") == ref2
    assert (
        f"no data set in the log: no navigation file (the one at {nav} is removed)"
        in capsys.readouterr().out
    )
    # a log that is refused leaves what was there
    assert (
        files_of(made(week, cells=(CELL, CELL)), folder("refused"))[0] == 2
        and files("refused") == old
    )
    assert (
        files_of(with_sets, folder("marker"), "--marker", "M" * 61)[0] == 2
        and files("marker") == old
    )

    # the second file fails after the first is written: neither is there, nothing is left over
    def fails(*_):
        raise ValueError("a navigation file that cannot be written")

    with monkeypatch.context() as m:
        m.setattr(log2rinex, "write_rinex_nav", fails)
        capsys.readouterr()
        assert files_of(with_sets, folder("second"))[0] == 2 and files("second") == old
        assert files_of(with_sets, folder("second-new", {}))[0] == 2 and files("second-new") == {}
        assert capsys.readouterr().err.count("a navigation file that cannot be written") == 2
    # a folder that is not there, and a path that cannot take the file
    gone = [
        str(tmp_path / "ref" / "in.log"),
        "--obs",
        str(tmp_path / "no" / "out.obs"),
        "--nav",
        str(tmp_path / "out.nav"),
    ]
    assert log2rinex.main(gone) == 2 and not list(tmp_path.glob("out.*"))
    (folder("dir", {}) / "out.nav").mkdir()
    assert files_of(with_sets, tmp_path / "dir")[0] == 2
    assert [x.name for x in (tmp_path / "dir").iterdir() if x.name != "in.log"] == ["out.nav"]
    err = capsys.readouterr().err.splitlines()
    assert len(err) == 2 and all(line.startswith(str(tmp_path)) for line in err)


def test_a_damaged_log_is_read_around(tmp_path, capsys):
    log = log_of_record("parked-1s")
    frames = obslog.split(log)[0]
    epochs = [(i, offset) for i, (offset, kind, _) in enumerate(frames) if kind == obslog.REC_EPOCH]
    # cut in the middle of its last epoch: the files of the whole frames before it
    _, start = epochs[-1]
    cut = start + 100
    status, obs, _ = files_of(log[:cut], tmp_path / "cut")
    assert status == 0
    assert f"offset {start}: cut short, 100 bytes dropped" in capsys.readouterr().err
    assert files_of(log[:start], tmp_path / "whole")[0] == 0
    for name in ("out.obs", "out.nav"):
        assert (tmp_path / "cut" / name).read_bytes() == (tmp_path / "whole" / name).read_bytes()
    assert len(dates(obs)) == len(epochs) - 1
    capsys.readouterr()
    # a byte flipped in an epoch in the middle: that epoch alone is not in the file
    k, start = epochs[len(epochs) // 2]
    damaged = bytearray(log)
    damaged[start + 40] ^= 0x04
    status, obs, _ = files_of(bytes(damaged), tmp_path / "damaged")
    told = f"offset {start}: damaged, {frames[k + 1][0] - start} bytes dropped"
    assert status == 0 and told in capsys.readouterr().err
    status, _, _ = files_of(log[:start] + log[frames[k + 1][0] :], tmp_path / "without")
    assert status == 0
    for name in ("out.obs", "out.nav"):
        assert (tmp_path / "damaged" / name).read_bytes() == (
            tmp_path / "without" / name
        ).read_bytes()
    assert len(dates(obs)) == len(epochs) - 1
    # whole frames that are no record of the format are left out and named: a type the
    # format does not have, a record of another size than its type's
    _, _, payload = frames[k]
    assert files_of(log, tmp_path / "all")[0] == 0
    for extra, said in (
        (obslog.frame(9, b"abc"), "unknown type 9"),
        (
            obslog.frame(obslog.REC_EPOCH, payload[:-1]),
            f"a record of type 2 with {len(payload) - 1} bytes",
        ),
    ):
        capsys.readouterr()
        status, _, _ = files_of(log[:start] + extra + log[start:], tmp_path / "extra")
        told = f"in.log: offset {start}: {said}, {len(extra)} bytes dropped\n"
        assert status == 0 and capsys.readouterr().err.endswith(told)
        for name in ("out.obs", "out.nav"):
            assert (tmp_path / "extra" / name).read_bytes() == (
                tmp_path / "all" / name
            ).read_bytes()
    # the console's lines between the records change nothing
    mixed = b"SERVICE 0x1\r\n".join(log[a:b] for a, b in zip([0, 25, start], [25, start, len(log)]))
    assert log[25:26] == bytes([obslog.SYNC])
    assert files_of(mixed, tmp_path / "mixed")[0] == files_of(log, tmp_path / "plain")[0] == 0
    for name in ("out.obs", "out.nav"):
        assert (tmp_path / "mixed" / name).read_bytes() == (tmp_path / "plain" / name).read_bytes()


@pytest.mark.parametrize("name", ["parked-1s", "parked-100ms", "parked-1s-warm"])
def test_pyrx_pvt_solves_the_parked_sessions_files(name, tmp_path, capsys):
    # imported where it runs: the sanitizers' run collects this file, and an interpreter
    # under their runtime does not get through the import of pyrx's commands
    from pyrx.cli import pvt_main

    log = log_of_record(name)
    status, obs, nav = files_of(log, tmp_path)
    assert status == 0
    capsys.readouterr()
    assert pvt_main([str(obs), str(nav), "-o", str(tmp_path / "pvt.txt")]) == 0
    records = obslog.parse(log)[0]
    epochs = obslog.epochs(records)
    # every epoch of the file is solved: the file's data sets are there for all of them
    assert f"EPOCHS {len(epochs)} of {len(epochs)} " in capsys.readouterr().out
    rows = {}
    for line in (tmp_path / "pvt.txt").read_text().splitlines()[1:]:
        f = line.split()
        rows[round(1000 * float(f[1]))] = [float(x) for x in f[2:]]
    good = [f for f in obslog.fixes(records) if f.status == FIX_OK]
    assert len(good) == {"parked-1s": 1, "parked-100ms": 18, "parked-1s-warm": 18}[name]
    for f in good:
        lat, lon, h, clock_s, ns, gdop, vx, vy, vz, drift_s = rows[f.ms]
        assert ns == f.used["G"].bit_count() == 5 and gdop < 4.3
        east, north, up = pymap3d.ecef2enu(*f.position, lat, lon, h)
        assert hypot(east, north, up) < test_fix.POSITION + ROUNDING_M
        assert abs(f.clock["G"] - 299_792_458.0 * clock_s) < test_fix.RANGE + ROUNDING_M
        assert hypot(f.velocity[0] - vx, f.velocity[1] - vy, f.velocity[2] - vz) < (
            test_fix.SPEED + ROUNDING_M_S
        )
        assert abs(f.drift - 299_792_458.0 * drift_s) < test_fix.SPEED + ROUNDING_M_S


def test_pyrx_rtk_takes_the_drive_s_files(tmp_path, capsys):
    from pyrx.cli import rtk_main  # as pvt_main above

    name = "drive-1s"
    status, obs, nav = files_of(log_of_record(name), tmp_path)
    assert status == 0
    epochs = [content for kind, content in model(name) if kind == session.REC_EPOCH]
    write_rinex_observations(tmp_path / "model.obs", observations(epochs), "PURPLE")
    base = capture_file(Path(os.environ["PYRX_CAPTURES"]), BASE)
    position = [str(x) for x in read_rinex_header(base).position]
    assert len(position) == 3 and any(float(x) for x in position)

    def ends(rover: Path) -> tuple[int, str, str]:
        capsys.readouterr()
        args = [str(rover), str(base), str(nav), "--base-xyz", *position, "--signals", "G1C,G5Q"]
        status = rtk_main(args)
        out, err = capsys.readouterr()
        lines = [line for line in out.splitlines() if not line.startswith("TIME = ")]
        return status, lines[-1] if lines else "", err

    ours = ends(obs)
    assert ours == ends(tmp_path / "model.obs")
    # every epoch is read; no solution is asked of three tagged satellites
    assert ours == (2, "", f"no epoch solved of {len(epochs)} rover epochs read\n"), ours
