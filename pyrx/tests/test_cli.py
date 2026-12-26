import argparse
import bz2
import dataclasses
import gzip
import io
import json
import re
import sys
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from support import AMB_B, AMB_R, ROVER, SIGNALS, check_golden, without_date, without_elapsed
from test_observables import _contradicting

from pyrx import channels, cli
from pyrx.acquisition import AcqResult
from pyrx.cli import (
    _solution_line,
    acq_main,
    nav_main,
    parse_prns,
    pvt_main,
    rinex_main,
    rtk_main,
    trk_main,
)
from pyrx.ephemeris import Ionosphere
from pyrx.pvt import solve
from pyrx.rinex import (
    read_rinex_header,
    read_rinex_nav,
    read_rinex_obs,
    read_rinex_observations,
    write_rinex_nav,
    write_rinex_obs,
    write_rinex_observations,
)
from pyrx.signalspec import L5
from pyrx.signalspec import SIGNALS as SIGNALS_BY_NAME
from pyrx.synth import (
    TOW,
    USUD,
    as_galileo,
    constellation,
    frame,
    synth_l1ca,
    synth_pilot,
    synthetic_pair,
    truth_epoch,
    write_iq_int8,
)
from pyrx.tracking import TrackResult


def test_parse_prns():
    assert parse_prns("1-3,7") == [1, 2, 3, 7]
    assert parse_prns("1,1-3,3") == [1, 2, 3]  # repeats dropped, order kept
    for bad in ("", "0", "33", "5-1", "1-", "a", "1,,2"):
        with pytest.raises(argparse.ArgumentTypeError):
            parse_prns(bad)


def test_prn_argument_errors_are_usage_errors(tmp_path, capsys):
    f = tmp_path / "s.bin"
    write_iq_int8(np.zeros(1000, dtype=complex), f)
    with pytest.raises(SystemExit) as e:
        acq_main([str(f), "--fs", "4e6", "--iq", "--prn", "1-33"])
    assert e.value.code == 2 and "--prn" in capsys.readouterr().err


def test_acq_main_prints_table_and_plots(tmp_path, capsys):
    fs = 4e6
    x = synth_l1ca(7, fs, 0.0, 1234.0, 1000, int(fs * 0.02), 45.0, True)
    f = tmp_path / "s.bin"
    write_iq_int8(x, f)
    rc = acq_main([str(f), "--fs", "4e6", "--iq", "--prn", "7,9", "--plot", str(tmp_path)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "SIG= L1CA, PRN=   7, COFF=  0.25000 ms" in out
    assert "PRN=   9" in out and out.strip().endswith("s")
    assert (tmp_path / "cn0.png").exists() and (tmp_path / "acq_prn07.png").exists()
    assert not (tmp_path / "acq_prn09.png").exists()
    check_golden("cli_acq.out", without_elapsed(out))


def test_acq_main_defaults_to_first_20ms(tmp_path, capsys):
    # Signal at offset 3000 samples for 8 ms, then at offset 1000 for 40 ms: a 10 ms
    # window would pick the first part, the 20 ms default sees 12 ms of the second.
    fs = 4e6
    n_ms = int(fs * 1e-3)
    first = synth_l1ca(7, fs, 0.0, 0.0, 3000, 8 * n_ms, 45.0, True, seed=1)
    rest = synth_l1ca(7, fs, 0.0, 0.0, 1000, 40 * n_ms, 45.0, True)
    x = np.concatenate([first, rest])
    f = tmp_path / "s.bin"
    write_iq_int8(x, f)
    assert acq_main([str(f), "--fs", "4e6", "--iq", "--prn", "7"]) == 0
    assert "COFF=  0.25000 ms" in capsys.readouterr().out


def test_trk_main_tracks_and_logs(tmp_path, capsys):
    fs = 4e6
    x = synth_l1ca(7, fs, 0.0, 1234.0, 1000, int(fs * 2.5), 45.0, True, data_bits=True)
    f = tmp_path / "s.bin"
    write_iq_int8(x, f)
    log = tmp_path / "logs" / "trk.csv"  # directory does not exist yet
    rc = trk_main(
        [str(f), "--fs", "4e6", "--iq", "--prn", "7,9", "--log", str(log), "--plot", str(tmp_path)]
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert "PRN  7" in out and "LOCK" in out and "PRN  9" not in out
    assert "PLI 0." in out
    assert out.strip().endswith("s")
    lines = log.read_text().splitlines()
    assert lines[0] == "time_s,prn,cn0_dbhz,phase_lock,code_offset_ms,doppler_hz,carrier_cycles"
    assert 24 <= len(lines) - 1 <= 26  # 2.5 s at 0.1 s
    assert (tmp_path / "trk_prn07.png").exists()
    check_golden("cli_trk.out", without_elapsed(out))
    check_golden("cli_trk.csv", log.read_text())


def test_nav_main_prints_and_writes_json(tmp_path, capsys):
    fs = 2.5e6
    seq = np.concatenate([np.zeros(100, dtype=np.uint8), frame()])
    n = int(fs * (len(seq) * 0.020 + 0.1))
    x = synth_l1ca(4, fs, 0.0, 800.0, 500, n, 45.0, True, bits=seq)
    f = tmp_path / "s.bin"
    write_iq_int8(x, f)
    out_json = tmp_path / "nav.json"
    rc = nav_main([str(f), "--fs", "2.5e6", "--iq", "--prn", "4", "--json", str(out_json)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "PRN  4  bits sync  subframes 1@30258,2@30264,3@30270  ephemeris IODE 149" in out
    data = json.loads(out_json.read_text())
    assert data["ephemeris"]["4"]["iode"] == 149 and data["ionosphere"] is None
    check_golden("cli_nav.out", without_elapsed(out))
    check_golden("cli_nav.json", out_json.read_text())


def test_rinex_main_writes_obs_and_nav(tmp_path, capsys):
    fs = 2.5e6
    seq = np.concatenate([np.zeros(100, dtype=np.uint8), frame()])
    n = int(fs * (len(seq) * 0.020 + 0.1))
    x = synth_l1ca(4, fs, 0.0, 800.0, 500, n, 45.0, True, bits=seq)
    f = tmp_path / "s.bin"
    write_iq_int8(x, f)
    obs, nav = tmp_path / "o.obs", tmp_path / "o.nav"
    rc = rinex_main(
        [str(f), "--fs", "2.5e6", "--iq", "--prn", "4", "--obs", str(obs), "--nav", str(nav)]
    )
    out = capsys.readouterr().out
    assert rc == 0
    n_epochs = int(re.search(r"PRN  4  epochs (\d+)", out).group(1))
    assert 15 <= n_epochs <= 19 and f"EPOCHS {n_epochs}" in out
    # week 2048 + 142 = 2190, receiver time about 30256 + 0.068 + T_e: 2021-12-26 08:24:1x..3x
    assert obs.read_text().count("> 2021 12 26 08 24 ") == n_epochs
    assert nav.read_text().count("\nG04 ") == 1
    check_golden("cli_rinex.out", without_elapsed(out))
    check_golden("cli_rinex.obs", without_date(obs.read_text()))
    check_golden("cli_rinex.nav", without_date(nav.read_text()))
    assert rinex_main([str(f), "--fs", "2.5e6", "--iq", "--prn", "9", "--obs", str(obs)]) == 2


def test_rinex_main_refuses_channels_that_contradict_each_other(tmp_path, capsys, monkeypatch):
    # two channels that name times 30 s apart at one sample: one line and status 2
    tracks, lnavs = _contradicting([0, 30_000])
    by_prn = {ln.prn: ln for ln in lnavs}
    monkeypatch.setattr(cli, "_acquire_and_track", lambda args: (tracks, 0.0))
    monkeypatch.setattr(cli, "decode_lnav", lambda track: by_prn[track.prn])
    f, obs = tmp_path / "s.bin", tmp_path / "o.obs"
    f.write_bytes(bytes(64))
    assert rinex_main([str(f), "--fs", "4e6", "--iq", "--obs", str(obs)]) == 2
    out, err = capsys.readouterr()
    assert out == "" and err.count("\n") == 1 and not obs.exists()
    assert "contradict each other on the time at sample 0" in err
    assert "PRN 1 at 5042.500 s" in err and "PRN 2 at 5072.500 s" in err


def test_pvt_main_solves_a_synthetic_file(tmp_path, capsys):
    ephs = constellation()
    epochs = [truth_epoch(ephs, USUD, 1e-3, tow=28800.0 + k) for k in range(3)]
    obs, nav, out = tmp_path / "s.obs", tmp_path / "s.nav", tmp_path / "s.pos"
    write_rinex_obs(obs, epochs)
    write_rinex_nav(nav, ephs, {e.prn: 28800.0 for e in ephs})
    assert pvt_main([str(obs), str(nav), "-o", str(out)]) == 0
    text = capsys.readouterr().out
    assert "EPOCHS 3 of 3  mean lat 36.1331" in text and "clock 1.000 ms" in text
    lines = out.read_text().splitlines()
    assert lines[0].startswith("% week tow lat lon height clock_s ns gdop vx vy vz ddtr")
    assert len(lines) == 4 and lines[1].split()[:2] == ["2190", "28800.000"]
    check_golden("cli_pvt.out", without_elapsed(text))
    check_golden("cli_pvt.pos", out.read_text())
    assert pvt_main([str(obs), str(nav), "-o", str(out), "--weights", "rtklib"]) == 0
    check_golden("cli_pvt_rtklib.pos", out.read_text())
    capsys.readouterr()
    assert pvt_main([str(obs), str(nav), "--ts", "2021-12-26 09:00:00"]) == 2
    assert capsys.readouterr() == ("", "no epoch solved of 0 read\n")


def test_rtk_main_fixes_a_synthetic_pair(tmp_path, capsys):
    rng = np.random.default_rng(20)
    ephs = constellation()
    pairs = [
        synthetic_pair(ephs, USUD, ROVER, TOW + 30.0 * k, SIGNALS, AMB_R, AMB_B, rng)
        for k in range(4)
    ]
    rov, base, nav, out = (tmp_path / n for n in ("r.obs", "b.obs", "n.nav", "fix.txt"))
    write_rinex_observations(rov, [p[0] for p in pairs], "ROVR")
    write_rinex_observations(base, [p[1] for p in pairs], "BASE")
    write_rinex_nav(nav, ephs, {e.prn: TOW for e in ephs})
    args = [str(rov), str(base), str(nav), "--base-xyz", *map(str, USUD), "--signals", "G1C,G2W"]
    assert rtk_main([*args, "-o", str(out)]) == 0
    text = capsys.readouterr().out
    assert "EPOCHS 3 fixed 1 float of 4" in text or "EPOCHS 4 fixed 0 float of 4" in text
    assert "baseline E" in text
    lines = out.read_text().splitlines()
    assert lines[0].startswith("% week tow x y z Q ns ratio age") and len(lines) == 5
    assert lines[-1].split()[5] == "1" and abs(float(lines[-1].split()[2]) - ROVER[0]) < 0.01
    check_golden("cli_rtk.out", without_elapsed(text))
    check_golden("cli_rtk.pos", out.read_text())
    assert rtk_main([*args, "--ts", "2021-12-26 09:00:00"]) == 2
    assert capsys.readouterr() == ("", "no epoch solved of 0 rover epochs read\n")


def test_mains_report_no_detection_with_exit_2(tmp_path, capsys):
    fs = 4e6
    x = synth_l1ca(7, fs, 0.0, 1234.0, 1000, int(fs * 0.02), 45.0, True)
    f = tmp_path / "s.bin"
    write_iq_int8(x, f)
    common = [str(f), "--fs", "4e6", "--iq", "--prn", "9"]  # PRN 9 is not in the file
    assert trk_main(common) == 2
    assert nav_main(common) == 2
    assert rinex_main([*common, "--obs", str(tmp_path / "o.obs")]) == 2
    err = capsys.readouterr().err
    assert err.count("no PRN detected") == 3 and "--f-if" in err
    assert not (tmp_path / "o.obs").exists()
    check_golden("cli_no_detection.err", err)


def test_mains_say_why_nothing_was_tracked(tmp_path, capsys, monkeypatch):
    fs = 4e6
    x = synth_l1ca(7, fs, 0.0, 1234.0, 1000, int(fs * 0.02), 45.0, True)
    f = tmp_path / "s.bin"
    write_iq_int8(x, f)
    common = [str(f), "--fs", "4e6", "--iq", "--prn", "9"]
    # no 20 ms window fits between --t-start and the end of a 20 ms file
    assert trk_main([*common, "--t-start", "0.01"]) == 2
    err = capsys.readouterr().err
    assert "no 20 ms acquisition window fits between --t-start 0.01 s and the end" in err
    # a detection on every probe that the bit-sync trial turns down
    monkeypatch.setattr(
        channels, "acquire_l1ca", lambda samples, fs, f_if, prn, **kw: _always_detected(prn)
    )
    assert trk_main(common) == 2
    err = capsys.readouterr().err
    # the trial ran to the end of the 20 ms file, not its full 6 s
    assert "every detection failed the 0.02 s bit-sync trial (PRN 9 at 0 s)" in err
    assert "no PRN detected" not in err


def _always_detected(prn):
    return AcqResult(prn, 0.0005, 0.0, 36.0, True, np.zeros((1, 1), np.float32), np.zeros(1))


def test_pvt_main_weights_by_cn0_unless_asked_for_rtklibs(tmp_path, capsys):
    # one satellite 20 m off at 30 dB-Hz: the default pulls the fix less toward it than
    # RTKLIB's weights, which are what the library's solver uses unless told otherwise
    ephs = constellation()
    ep = truth_epoch(ephs, USUD, 1e-3, tow=28800.0)
    bad = replace(ep.obs[2], pseudorange=ep.obs[2].pseudorange + 20.0, cn0=30.0)
    ep = replace(ep, obs=ep.obs[:2] + [bad] + ep.obs[3:])
    obs, nav = tmp_path / "s.obs", tmp_path / "s.nav"
    write_rinex_obs(obs, [ep])
    write_rinex_nav(nav, ephs, {e.prn: 28800.0 for e in ephs})
    lines = {}
    for mode in ("default", "cn0", "rtklib"):
        out = tmp_path / f"{mode}.pos"
        flags = [] if mode == "default" else ["--weights", mode]
        assert pvt_main([str(obs), str(nav), "-o", str(out), *flags]) == 0
        lines[mode] = out.read_text().splitlines()[1]
    capsys.readouterr()
    assert lines["default"] == lines["cn0"] != lines["rtklib"]
    epochs, (eph_read, iono) = read_rinex_obs(obs), read_rinex_nav(nav)
    assert lines["rtklib"] == _solution_line(solve(epochs, eph_read, iono)[0])
    assert lines["cn0"] == _solution_line(solve(epochs, eph_read, iono, weights="cn0")[0])


def test_rtk_main_looks_at_flagged_phases_unless_asked_for_rtklibs(tmp_path, capsys):
    # a 1 Hz pair whose rover flags a continuous phase twice: the command keeps that
    # ambiguity, waits five updates after a restart and fixes on five satellites or more,
    # where the library's engine restarts at every flag unless told otherwise, as RTKLIB does
    from pyrx.models import Station
    from pyrx.rinex import read_rinex_header, read_rinex_observations
    from pyrx.rtk import RtkOptions, solve_rtk

    rng = np.random.default_rng(21)
    ephs = constellation()
    pairs = [
        synthetic_pair(ephs, USUD, ROVER, TOW + 1.0 * k, ("G1C",), AMB_R, AMB_B, rng)
        for k in range(12)
    ]
    for k in (5, 8):
        lli = pairs[k][0].lli.copy()
        lli[pairs[k][0].sats.index("G03"), 0] = 1
        pairs[k] = (replace(pairs[k][0], lli=lli), pairs[k][1])
    rov, base, nav = (tmp_path / n for n in ("r.obs", "b.obs", "n.nav"))
    write_rinex_observations(rov, [p[0] for p in pairs], "ROVR")
    write_rinex_observations(base, [p[1] for p in pairs], "BASE")
    write_rinex_nav(nav, ephs, {e.prn: TOW for e in ephs})
    args = [str(rov), str(base), str(nav), "--base-xyz", *map(str, USUD), "--signals", "G1C"]
    command = ["--slips", "check", "--min-lock", "5", "--fix-sats", "5", "--change-limit", "0.03"]
    rtklib = ["--slips", "restart", "--min-lock", "0", "--fix-sats", "0"]
    rows = {}
    for name, flags in {"default": [], "command": command, "rtklib": rtklib, "back": ["--backward"]}.items():
        out = tmp_path / f"{name}.pos"
        assert rtk_main([*args, "-o", str(out), *flags]) == 0
        rows[name] = out.read_text().splitlines()[1:]
    capsys.readouterr()
    assert rows["default"] == rows["command"] != rows["rtklib"]

    def library(**options):
        station = Station(np.array(USUD), read_rinex_header(base).delta_enu)
        fixes = solve_rtk(
            read_rinex_observations(rov, ("G1C",)), read_rinex_observations(base, ("G1C",)),
            *read_rinex_nav(nav)[:1], station, read_rinex_header(rov).delta_enu,
            RtkOptions(**options), read_rinex_nav(nav)[1],
        )  # fmt: skip
        return [
            f"{f.week} {f.tow:.3f} {f.position[0]:.4f} {f.position[1]:.4f} {f.position[2]:.4f} "
            f"{1 if f.status == 'fix' else 2} {f.ns} {f.ratio:.1f} {f.age:.2f}"
            for f in fixes
        ]

    ours = {"slips": "check", "min_lock": 5, "min_fix_sats": 5, "change_limit": 0.03}
    assert rows["rtklib"] == library()
    assert rows["command"] == library(**ours)
    assert rows["back"] == library(**ours, backward=True) != rows["command"]
    assert [float(r.split()[1]) for r in rows["back"]] == [TOW + 1.0 * k for k in range(12)]
    with pytest.raises(SystemExit):
        rtk_main([*args, "--slips", "maybe"])
    capsys.readouterr()


@pytest.mark.parametrize(("unit", "falls_back"), [("DBHZ", False), ("", False), ("S/N", True)])
def test_pvt_main_weights_by_cn0_only_for_a_strength_in_db_hz(tmp_path, capsys, unit, falls_back):
    # the C/N0 term reads S1C as dB-Hz: a file that declares another unit gets RTKLIB's weights
    ephs = constellation()
    ep = truth_epoch(ephs, USUD, 1e-3, tow=28800.0)
    bad = replace(ep.obs[2], pseudorange=ep.obs[2].pseudorange + 20.0, cn0=30.0)
    ep = replace(ep, obs=ep.obs[:2] + [bad] + ep.obs[3:])
    obs, nav = tmp_path / "s.obs", tmp_path / "s.nav"
    write_rinex_obs(obs, [ep])
    write_rinex_nav(nav, ephs, {e.prn: 28800.0 for e in ephs})
    rows = {}
    for mode in ("cn0", "rtklib"):
        assert pvt_main([str(obs), str(nav), "-o", str(tmp_path / "a.pos"), "--weights", mode]) == 0
        rows[mode] = (tmp_path / "a.pos").read_text()
    assert rows["cn0"] != rows["rtklib"] and capsys.readouterr().err == ""
    lines = obs.read_text().splitlines(keepends=True)
    [i] = [n for n, line in enumerate(lines) if line[60:].strip() == "SYS / # / OBS TYPES"]
    lines.insert(i + 1, f"{unit:<60s}SIGNAL STRENGTH UNIT\n")
    obs.write_text("".join(lines))
    assert pvt_main([str(obs), str(nav), "-o", str(tmp_path / "a.pos")]) == 0
    err = capsys.readouterr().err
    assert (tmp_path / "a.pos").read_text() == rows["rtklib" if falls_back else "cn0"]
    assert err.count("\n") == (1 if falls_back else 0)
    assert not falls_back or ("SIGNAL STRENGTH UNIT S/N" in err and "rtklib" in err)


def test_pvt_and_rtk_report_a_rejected_file_with_exit_2(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)  # the refusal names the file as the command line does
    ephs = constellation()
    obs, nav = Path("s.obs"), Path("s.nav")
    write_rinex_obs(obs, [truth_epoch(ephs, USUD, 1e-3, tow=28800.0)])
    write_rinex_nav(nav, ephs, {e.prn: 28800.0 for e in ephs})
    obs.write_text(obs.read_text().replace("     3.05", "     2.11", 1))
    assert pvt_main([str(obs), str(nav)]) == 2
    assert rtk_main([str(obs), str(obs), str(nav), "--base-xyz", *map(str, USUD)]) == 2
    err = capsys.readouterr().err
    assert err.count("RINEX 3") == 2 and "Traceback" not in err
    check_golden("cli_rejected.err", err)


def test_a_refusal_names_the_file_it_is_of(tmp_path, capsys, monkeypatch):
    # a command reads two to four files or more: the line alone does not say which. The
    # name is put there once: not left out for a file called `obs` or `nav`, words the
    # messages hold, and not a second time where the reader has named the file itself
    monkeypatch.chdir(tmp_path)
    ephs = constellation()
    write_rinex_obs("rover.obs", [truth_epoch(ephs, USUD, 1e-3, tow=28800.0)])
    write_rinex_nav("s.nav", ephs, {e.prn: 28800.0 for e in ephs})
    text = Path("rover.obs").read_text()
    at = text.index("\n> ") + 3
    Path("base.obs").write_text(text[:at] + "xxxx" + text[at + 4 :])
    Path("obs").write_text(text.replace("     3.05", "     2.11", 1))
    antenna = "        0.0000        0.0000        0.0000                  ANTENNA"
    Path("ant.obs").write_text(text.replace(antenna, antenna.replace("0.0000  ", "x.xxxx  ", 1), 1))
    for name in ("old.nav", "nav"):
        Path(name).write_text(Path("s.nav").read_text().replace("     3.05", "     2.11", 1))
    Path("cut.nav.gz").write_bytes(gzip.compress(Path("s.nav").read_bytes())[:-40])
    line = text[:at].count("\n") + 1
    xyz = ["--base-xyz", *map(str, USUD)]
    for run, name, said in (
        (lambda: rtk_main(["rover.obs", "base.obs", "s.nav", *xyz]), "base.obs", f"line {line}: "),
        (lambda: rtk_main(["base.obs", "rover.obs", "s.nav", *xyz]), "base.obs", f"line {line}: "),
        (lambda: pvt_main(["base.obs", "s.nav"]), "base.obs", f"line {line}: "),
        (lambda: rtk_main(["rover.obs", "rover.obs", "old.nav", *xyz]), "old.nav", "a RINEX 3 "),
        (lambda: rtk_main(["rover.obs", "rover.obs", "s.nav", "--nav-add", "old.nav", *xyz]), "old.nav", "a RINEX 3 "),
        (lambda: pvt_main(["rover.obs", "old.nav"]), "old.nav", "a RINEX 3 "),
        (lambda: pvt_main(["obs", "s.nav"]), "obs", "line 1: a RINEX 3 or 4 observation file"),
        (lambda: pvt_main(["rover.obs", "nav"]), "nav", "a RINEX 3 navigation file"),
        (lambda: rtk_main(["rover.obs", "ant.obs", "s.nav", *xyz]), "ant.obs", "line "),
        (lambda: pvt_main(["rover.obs", "cut.nav.gz"]), "cut.nav.gz", "Compressed file ended"),
    ):  # fmt: skip
        assert run() == 2
        err = capsys.readouterr().err
        assert err.startswith(f"{name}: {said}") and err.count(f"{name}: ") == 1, err
        assert err.count("\n") == 1


def test_rtk_reports_a_malformed_header_with_exit_2(tmp_path, capsys):
    ephs = constellation()
    obs, nav = tmp_path / "s.obs", tmp_path / "s.nav"
    write_rinex_obs(obs, [truth_epoch(ephs, USUD, 1e-3, tow=28800.0)])
    write_rinex_nav(nav, ephs, {e.prn: 28800.0 for e in ephs})
    text = obs.read_text()
    assert "        0.0000        0.0000        0.0000                  ANTENNA: DELTA H/E/N" in text
    obs.write_text(text.replace("        0.0000        0.0000        0.0000                  ANTENNA", "        0.0000        x.xxxx        0.0000                  ANTENNA", 1))
    assert rtk_main([str(obs), str(obs), str(nav), "--base-xyz", *map(str, USUD)]) == 2
    err = capsys.readouterr().err
    assert "malformed ANTENNA: DELTA H/E/N header record" in err and "Traceback" not in err


@pytest.mark.parametrize("main", [acq_main, trk_main, nav_main, rinex_main, pvt_main, rtk_main])
def test_help_golden(main, capsys, monkeypatch):
    if sys.version_info[:2] != (3, 12):
        pytest.skip("the help goldens pin the argparse layout of Python 3.12")
    monkeypatch.setenv("COLUMNS", "80")
    with pytest.raises(SystemExit) as e:
        main(["--help"])
    assert e.value.code == 0
    check_golden(f"help_{main.__name__.removesuffix('_main')}.txt", capsys.readouterr().out)


def test_trk_main_prints_a_line_per_segment(gap_file, tmp_path, capsys):
    log = tmp_path / "trk.csv"
    rc = trk_main(
        [
            str(gap_file),
            "--fs",
            "2.5e6",
            "--iq",
            "--prn",
            "4",
            "--plot",
            str(tmp_path),
            "--log",
            str(log),
        ]
    )
    out = capsys.readouterr().out
    assert rc == 0
    rows = log.read_text().splitlines()[1:]
    times = np.array([float(r.split(",")[0]) for r in rows])
    # a row per 0.1 s of each segment and none between them: from the start to the loss
    # at 17 s, and from 30 s to the end of the file
    first, second = times[times < 30.0], times[times >= 30.0]
    assert (first[0], first[-1], len(first)) == (0.0, 16.9, 170)
    assert second[0] == 30.0 and second[-1] >= 39.5 and len(second) >= 96
    for run in (first, second):
        np.testing.assert_allclose(np.diff(run), 0.1, atol=1e-9, rtol=0)
    lines = [line for line in out.splitlines() if line.startswith("PRN  4")]
    assert len(lines) == 2
    assert lines[0].startswith("PRN  4  C/N0") and "LOST at" in lines[0]
    assert re.match(r"PRN  4 from 30\.0 s  C/N0", lines[1]) and lines[1].endswith("LOCK")
    assert (tmp_path / "trk_prn04.png").exists() and (tmp_path / "trk_prn04_2.png").exists()


@pytest.mark.parametrize(
    ("option", "value"), [("--marker", "M" * 61), ("--marker-type", "GROUND_CRAFT_ON_A_ROOF")]
)
def test_rinex_main_refuses_a_marker_wider_than_its_field(tmp_path, capsys, option, value):
    with pytest.raises(SystemExit) as stop:  # before anything is read or tracked
        rinex_main([str(tmp_path / "none.bin"), "--obs", str(tmp_path / "a.obs"), option, value])
    assert stop.value.code == 2 and "characters" in capsys.readouterr().err


def test_rinex_main_writes_one_nav_record_from_two_segments(gap_file, tmp_path, capsys):
    obs, nav = tmp_path / "g.obs", tmp_path / "g.nav"
    rc = rinex_main(
        [str(gap_file), "--fs", "2.5e6", "--iq", "--prn", "4", "--obs", str(obs), "--nav", str(nav)]
        + ["--marker-type", "GROUND_CRAFT"]
    )
    out = capsys.readouterr().out
    assert rc == 0
    lines = [line for line in out.splitlines() if line.startswith("PRN  4")]
    assert len(lines) == 2 and lines[1].startswith("PRN  4 from 30.0 s  epochs")
    # each line counts its own segment's observations: together they are the file's G04
    # records (16 and 8 of 24 measured; one count for both would double it)
    n1, n2 = (int(re.search(r"epochs (\d+)", line).group(1)) for line in lines)
    assert n1 > 0 and n2 > 0 and n1 + n2 == obs.read_text().count("\nG04 ")
    assert nav.read_text().count("\nG04 ") == 1
    assert "GROUND_CRAFT".ljust(60) + "MARKER TYPE" in obs.read_text()


PILOT_FS = 6e6


def _l5_file(tmp_path, seconds, prn=6):
    x = synth_pilot(L5, prn, PILOT_FS, 0.0, 1234.0, 1500, int(PILOT_FS * seconds), 45.0)
    f = tmp_path / "l5.bin"
    write_iq_int8(x, f)
    return f


def test_acq_main_takes_the_signal(tmp_path, capsys):
    f = _l5_file(tmp_path, 0.02)
    assert acq_main([str(f), "--fs", "6e6", "--iq", "--signal", "L5", "--prn", "6,11"]) == 0
    out = capsys.readouterr().out
    assert "SIG= L5  , PRN=   6, COFF=  0.25000 ms" in out and "PRN=  11" in out
    check_golden("cli_acq_l5.out", without_elapsed(out))


@pytest.mark.parametrize(
    ("signal", "duration", "what"),
    [("L5", "0.0015", "two code periods"), ("L1CA", "0.0005", "one code period")],
)
def test_acq_main_with_too_short_a_window_exits_2(tmp_path, capsys, signal, duration, what):
    f = _l5_file(tmp_path, 0.02)
    args = [str(f), "--fs", "6e6", "--iq", "--signal", signal, "--prn", "6"]
    assert acq_main([*args, "--duration", duration]) == 2
    captured = capsys.readouterr()
    assert captured.out == "" and what in captured.err


def test_acq_main_defaults_to_the_signals_prns(tmp_path, capsys):
    f = _l5_file(tmp_path, 0.02)
    assert acq_main([str(f), "--fs", "6e6", "--iq", "--signal", "E5A"]) == 0
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("SIG= E5A ")]
    assert len(lines) == 36 and "PRN=  36" in lines[-1]


def test_trk_main_tracks_a_pilot(tmp_path, capsys):
    f = _l5_file(tmp_path, 2.6)
    log = tmp_path / "trk.csv"
    rc = trk_main([str(f), "--fs", "6e6", "--iq", "--signal", "L5", "--prn", "6", "--log", str(log)])
    out = capsys.readouterr().out
    assert rc == 0 and "PRN  6" in out and "SYNC 1.5 s" in out and "LOCK" in out
    rows = log.read_text().splitlines()
    assert rows[0].endswith(",synced") and rows[1].endswith(",0") and rows[-1].endswith(",1")
    check_golden("cli_trk_l5.out", without_elapsed(out))
    check_golden("cli_trk_l5.csv", log.read_text())


@pytest.mark.parametrize("signal,prn,span", [("E5A", "37", "1-36"), ("L5", "40", "1-32"), ("L5", "0", "1-32")])
def test_prn_outside_the_signals_set_is_a_usage_error(tmp_path, capsys, signal, prn, span):
    f = tmp_path / "s.bin"
    f.write_bytes(b"\0" * 16)
    for main in (acq_main, trk_main):
        with pytest.raises(SystemExit) as e:
            main([str(f), "--fs", "6e6", "--iq", "--signal", signal, "--prn", prn])
        err = capsys.readouterr().err
        assert e.value.code == 2 and "--prn" in err and f"PRNs {span}" in err


def test_pilot_trial_failure_is_named(tmp_path, capsys, monkeypatch):
    f = _l5_file(tmp_path, 3.2)
    monkeypatch.setattr(channels, "acquire_signal", lambda *a, **k: _always_detected(11))
    assert trk_main([str(f), "--fs", "6e6", "--iq", "--signal", "L5", "--prn", "11"]) == 2
    err = capsys.readouterr().err
    assert "every detection failed the 3.2 s secondary-code trial (PRN 11 at 0 s)" in err


def _pilot_beside(l1, start, n, delay, prn=4):
    """A constructed L5 pilot segment whose code starts arrive `delay` after those of the L1
    track `l1` from its epoch `start` on, the secondary code found 1.5 s in."""
    k = np.arange(start, start + n)
    return TrackResult(
        prn, l1.t[k], np.zeros((n, 4), np.complex64), (l1.code_offset[k] + delay) % 1e-3,
        l1.doppler[k] * (1176.45 / 1575.42), l1.carrier_phase[k] * (1176.45 / 1575.42),
        np.zeros(n), np.full(n, 47.0), np.ones(n), True, None, np.zeros(n), np.zeros(n),
        signal="L5", sec_sync=1500, sec_origin=0, sec_polarity=1,
        data_prompt=np.zeros(n, np.complex64),
    )  # fmt: skip


def test_rinex_main_adds_l5_observations(tmp_path, capsys, monkeypatch):
    fs = 2.5e6
    seq = np.concatenate([np.zeros(100, dtype=np.uint8), frame()])
    n = int(fs * (len(seq) * 0.020 + 0.1))
    f = tmp_path / "s.bin"
    write_iq_int8(synth_l1ca(4, fs, 0.0, 800.0, 500, n, 45.0, True, bits=seq), f)
    l5 = tmp_path / "l5.bin"
    l5.write_bytes(b"\0" * 64)  # the L5 walk is replaced below; only the file's presence counts
    real = cli.track_prns
    walks = []

    def walk(path, fs_, iq, f_if, prns, **kwargs):
        if kwargs.get("signal") != "L5":
            walks.append(real(path, fs_, iq, f_if, prns, **kwargs))
            return walks[-1]
        walks.append((str(path), fs_, iq, f_if, list(prns)))
        (l1,) = walks[0]
        # one segment on the L1 channel's code grid, a later one 0.3 ms off it
        return [_pilot_beside(l1, 500, 7000, 30e-9), _pilot_beside(l1, 9000, 6000, 0.3e-3)]

    monkeypatch.setattr(cli, "track_prns", walk)
    obs = tmp_path / "o.obs"
    args = [str(f), "--fs", "2.5e6", "--iq", "--prn", "4", "--obs", str(obs)]
    assert rinex_main([*args, "--l5", str(l5), "--l5-f-if", "1500"]) == 0
    out = capsys.readouterr().out
    assert walks[1] == (str(l5), 2.5e6, True, 1500.0, [4])  # the PRNs with an L1 time tag
    lines = out.splitlines()
    i = next(n for n, ln in enumerate(lines) if ln.startswith("G5Q PRN  4  epochs "))
    assert lines[i - 1].startswith("PRN  4  epochs ") and re.search(r"P \d+\.\d km  D -?\d", lines[i])
    assert re.fullmatch(r"G5Q PRN  4 from \d+\.\d s  no time tag", lines[i + 1])
    text = obs.read_text()
    assert "G    8 C1C L1C D1C S1C C5Q L5Q D5Q S5Q" in text
    assert "G L1C  " in text and "G L5Q  0.00000" in text
    records = [ln for ln in text.splitlines() if ln.startswith("G04")]
    both = [ln for ln in records if len(ln.rstrip()) > 3 + 16 * 4]
    assert 4 <= len(both) == int(lines[i].split()[4]) < len(records)
    # the same L1 fields as without --l5, but for the blanks a record ends in
    plain = tmp_path / "plain.obs"
    assert rinex_main([*args[:-1], str(plain)]) == 0
    l1_only = [ln for ln in plain.read_text().splitlines() if ln.startswith("G04")]
    assert [ln[: 3 + 16 * 4].rstrip() for ln in records] == [ln.rstrip() for ln in l1_only]


def test_rinex_main_l5_output(tmp_path, capsys, monkeypatch):
    # the whole output of a run with --l5, on a constructed pilot with a coasted stretch
    # between two observations and a window without phase lock
    fs = 2.5e6
    seq = np.concatenate([np.zeros(100, dtype=np.uint8), frame()])
    n = int(fs * (len(seq) * 0.020 + 0.1))
    f = tmp_path / "s.bin"
    write_iq_int8(synth_l1ca(4, fs, 0.0, 800.0, 500, n, 45.0, True, bits=seq), f)
    l5 = tmp_path / "l5.bin"
    l5.write_bytes(b"\0" * 64)  # the L5 walk is replaced below; only the file's presence counts
    real = cli.track_prns

    def walk(path, fs_, iq, f_if, prns, **kwargs):
        if kwargs.get("signal") != "L5":
            walk.l1 = real(path, fs_, iq, f_if, prns, **kwargs)
            return walk.l1
        pilot = _pilot_beside(walk.l1[0], 500, 14000, 30e-9)
        held = np.zeros(14000, dtype=bool)
        held[6100:6301:20] = True  # eleven coasted sums
        lock = np.ones(14000)
        lock[9000:10000] = 0.1
        return [replace(pilot, held=held, phase_lock=lock)]

    monkeypatch.setattr(cli, "track_prns", walk)
    obs = tmp_path / "o.obs"
    args = [str(f), "--fs", "2.5e6", "--iq", "--prn", "4", "--obs", str(obs), "--l5", str(l5)]
    assert rinex_main(args) == 0
    out = capsys.readouterr().out
    records = [ln for ln in obs.read_text().splitlines() if ln.startswith("G04")]
    l5q = [ln[3 + 16 * 5 : 3 + 16 * 6] for ln in records]  # the L5Q field with its indicator
    assert l5q[0].strip() == "" and len(records[0].rstrip()) == 3 + 16 * 4 - 2  # L1 alone
    # one phase blank in the unlocked window with its pseudorange kept, and the slip flag on
    # the phases of the first 2 s, after the coasted stretch and after the unlocked window
    blank = [n for n, ln in enumerate(records) if len(ln) > 3 + 16 * 5 and not l5q[n].strip()]
    assert len(blank) == 1 and records[blank[0]][3 + 16 * 4 : 3 + 16 * 5].strip()
    flagged = [n for n, field in enumerate(l5q) if field[14:15] == "1"]
    first = next(n for n, field in enumerate(l5q) if field.strip())
    assert flagged[0] == first and blank[0] + 1 in flagged and len(flagged) == 3
    check_golden("cli_rinex_l5.out", without_elapsed(out))
    check_golden("cli_rinex_l5.obs", without_date(obs.read_text()))


def test_rinex_main_reports_a_missing_or_empty_l5_file(tmp_path, capsys):
    f = tmp_path / "s.bin"
    f.write_bytes(b"\0" * 64)
    empty = tmp_path / "empty.bin"
    empty.write_bytes(b"")
    args = [str(f), "--fs", "2.5e6", "--iq", "--obs", str(tmp_path / "o.obs")]
    for name in ("absent.bin", "empty.bin"):
        assert rinex_main([*args, "--l5", str(tmp_path / name)]) == 2  # before any tracking
        err = capsys.readouterr().err
        assert err.count("\n") == 1 and name in err and "--l5" in err


@pytest.mark.parametrize(
    "seconds,turned_down,trial",
    [
        (7.5, [(4, 0.0), (4, 5.0)], "2 detections failed the 6 s"),  # a full and a short one
        (3.2, [(4, 0.0)], "1 detection failed the 3.2 s"),  # the data ends before the trial
    ],
)
def test_rinex_main_says_when_no_pilot_is_tracked(
    tmp_path, capsys, monkeypatch, seconds, turned_down, trial
):
    # a wrong --l5-f-if, sample rate or file leaves the L5 columns empty: say so
    fs = 2.5e6
    seq = np.concatenate([np.zeros(100, dtype=np.uint8), frame()])
    f = tmp_path / "s.bin"
    write_iq_int8(synth_l1ca(4, fs, 0.0, 800.0, 500, int(fs * (len(seq) * 0.020 + 0.1)), 45.0, True, bits=seq), f)
    l5 = tmp_path / "l5.bin"
    l5.write_bytes(bytes(int(2 * fs * seconds)))
    real = cli.track_prns

    def walk(path, fs_, iq, f_if, prns, **kwargs):
        if kwargs.get("signal") != "L5":
            return real(path, fs_, iq, f_if, prns, **kwargs)
        kwargs["rejected"].extend(turned_down)
        return []

    monkeypatch.setattr(cli, "track_prns", walk)
    obs = tmp_path / "o.obs"
    args = [str(f), "--fs", "2.5e6", "--iq", "--prn", "4", "--obs", str(obs), "--l5", str(l5)]
    assert rinex_main(args) == 0
    out, err = capsys.readouterr()
    assert "G5Q" not in out and "PRN  4  epochs" in out
    assert err.count("\n") == 1 and "--l5" in err and "no L5 pilot tracked" in err
    assert f"{trial} secondary-code trial" in err and "--l5-f-if" in err
    assert "C5Q L5Q D5Q S5Q" in obs.read_text()
    # the L1 values are there and every L5 cell is empty
    epochs = read_rinex_observations(obs, ("G1C", "G5Q"))
    assert len(epochs) >= 10 and all(e.sats == ("G04",) for e in epochs)
    assert all(np.isfinite(getattr(e, name)[0, 0]) for e in epochs for name in FIELDS)
    assert all(np.isnan(getattr(e, name)[0, 1]) for e in epochs for name in FIELDS)


@pytest.mark.parametrize(
    "flags,limit",
    [([], 0.03), (["--change-limit", "0"], 0.0), (["--change-limit", "0.05"], 0.05)],
)
def test_rtk_main_hands_the_change_limit_to_the_engine(tmp_path, monkeypatch, capsys, flags, limit):
    from pyrx import cli

    rng = np.random.default_rng(22)
    ephs = constellation()
    pairs = [synthetic_pair(ephs, USUD, ROVER, TOW + 1.0 * k, ("G1C",), AMB_R, AMB_B, rng) for k in range(2)]
    rov, base, nav = (tmp_path / n for n in ("r.obs", "b.obs", "n.nav"))
    write_rinex_observations(rov, [p[0] for p in pairs], "ROVR")
    write_rinex_observations(base, [p[1] for p in pairs], "BASE")
    write_rinex_nav(nav, ephs, {e.prn: TOW for e in ephs})
    seen = []
    solve = cli.solve_rtk
    monkeypatch.setattr(cli, "solve_rtk", lambda *a: seen.append(a[5]) or solve(*a))
    args = [str(rov), str(base), str(nav), "--base-xyz", *map(str, USUD), "--signals", "G1C"]
    assert rtk_main([*args, *flags]) == 0
    capsys.readouterr()
    assert seen[0].change_limit == limit and seen[0].slips == "check"


def test_rtk_main_hands_every_option_to_the_engine(tmp_path, monkeypatch, capsys):
    # each option with a value that is not its default: what reaches the engine, and what
    # the options that act in the command itself (the window, the rows) do
    from pyrx import cli
    from pyrx.rtk import RtkOptions

    rng = np.random.default_rng(23)
    ephs = constellation()
    pairs = [synthetic_pair(ephs, USUD, ROVER, TOW + 1.0 * k, SIGNALS, AMB_R, AMB_B, rng) for k in range(4)]
    rov, base, nav, out = (tmp_path / n for n in ("r.obs", "b.obs", "n.nav", "f.pos"))
    write_rinex_observations(rov, [p[0] for p in pairs], "ROVR")
    write_rinex_observations(base, [p[1] for p in pairs], "BASE")
    write_rinex_nav(nav, ephs, {e.prn: TOW for e in ephs})
    calls = []
    solve = cli.solve_rtk
    monkeypatch.setattr(cli, "solve_rtk", lambda *a: calls.append(a) or solve(*a))
    flags = [
        "--mode", "static", "--mask", "20", "--slips", "restart", "--min-lock", "7",
        "--fix-sats", "6", "--change-limit", "0.04", "--backward",
        "--base-delta", "0.1", "0.2", "0.3", "--rover-delta", "0.4", "0.5", "0.6",
        "--ts", "2021-12-26 08:00:01", "--te", "2021-12-26 08:00:02", "-v", "-o", str(out),
        "--signals", "G2W,G1C",
    ]  # fmt: skip
    assert rtk_main([str(rov), str(base), str(nav), "--base-xyz", *map(str, USUD), *flags]) == 0
    rover, base_read, _, station, rover_delta, options, _ = calls[0]
    assert options == RtkOptions(
        mode="static", mask_deg=20.0, slips="restart", min_lock=7, min_fix_sats=6,
        change_limit=0.04, backward=True,
    )  # fmt: skip
    np.testing.assert_array_equal(station.marker, USUD)
    np.testing.assert_array_equal(station.delta_enu, [0.1, 0.2, 0.3])
    np.testing.assert_array_equal(rover_delta, [0.4, 0.5, 0.6])
    assert [o.tow for o in rover] == [TOW + 1.0, TOW + 2.0]
    assert rover[0].signals == ("G2W", "G1C")  # as asked, not the default's order
    # the window bounds the base as well, and the base is read on the same signals
    assert [o.tow for o in base_read] == [TOW + 1.0, TOW + 2.0]
    assert base_read[0].signals == ("G2W", "G1C")
    rows = out.read_text().splitlines()[1:]
    printed = capsys.readouterr().out.splitlines()
    assert len(rows) == 2 and printed[:2] == rows  # -v prints the rows of the file


def test_pvt_main_takes_the_mask_the_window_and_the_rows(tmp_path, capsys):
    ephs = constellation()
    epochs = [truth_epoch(ephs, USUD, 1e-3, tow=28800.0 + k) for k in range(4)]
    obs, nav, out = tmp_path / "s.obs", tmp_path / "s.nav", tmp_path / "s.pos"
    write_rinex_obs(obs, epochs)
    write_rinex_nav(nav, ephs, {e.prn: 28800.0 for e in ephs})
    window = ["--ts", "2021-12-26 08:00:01", "--te", "2021-12-26 08:00:02"]
    assert pvt_main([str(obs), str(nav), *window, "-v", "-o", str(out)]) == 0
    rows = out.read_text().splitlines()[1:]
    printed = capsys.readouterr().out.splitlines()
    assert [row.split()[1] for row in rows] == ["28801.000", "28802.000"] and printed[:2] == rows
    assert [row.split()[6] for row in rows] == ["6", "6"]
    # the lowest of the six satellites stands at 24 degrees
    assert pvt_main([str(obs), str(nav), "--mask", "25", "-o", str(out)]) == 0
    assert [row.split()[6] for row in out.read_text().splitlines()[1:]] == ["5"] * 4


def test_rinex_main_takes_the_interval_and_the_week(tmp_path, capsys):
    fs = 2.5e6
    seq = np.concatenate([np.zeros(100, dtype=np.uint8), frame()])
    x = synth_l1ca(4, fs, 0.0, 800.0, 500, int(fs * (len(seq) * 0.020 + 0.1)), 45.0, True, bits=seq)
    f = tmp_path / "s.bin"
    write_iq_int8(x, f)
    obs = tmp_path / "o.obs"
    args = [str(f), "--fs", "2.5e6", "--iq", "--prn", "4", "--obs", str(obs)]
    assert rinex_main([*args, "--interval", "0.5", "--week", "2200", "--marker", "ROOF"]) == 0
    capsys.readouterr()
    assert read_rinex_header(obs).marker == "ROOF"
    stamps = [line[2:29] for line in obs.read_text().splitlines() if line.startswith(">")]
    # week 2200 begins on 2022-03-06, ten weeks after the decoded week 2190; half-second steps
    assert all(stamp.startswith("2022 03 06 08 24 ") for stamp in stamps) and len(stamps) >= 30
    seconds = [float(stamp[17:]) for stamp in stamps]
    np.testing.assert_allclose(np.diff(seconds), 0.5, atol=1e-9)


@pytest.mark.parametrize("signal,prn,fs", [("E5A", 2, 6e6), ("E1", 11, 12e6)])
def test_acq_and_trk_main_find_and_hold_a_galileo_pilot(tmp_path, capsys, signal, prn, fs):
    x = synth_pilot(SIGNALS_BY_NAME[signal], prn, fs, 0.0, 1234.0, 1500, int(fs * 2.6), 45.0)
    f = tmp_path / "g.bin"
    write_iq_int8(x, f)
    args = [str(f), "--fs", str(fs), "--iq", "--signal", signal, "--prn", f"{prn},{prn + 1}"]
    assert acq_main(args) == 0
    found = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("SIG=")]
    offset = 1500 / fs * 1e3
    assert f"SIG= {signal:<4s}, PRN= {prn:3d}, COFF= {offset:8.5f} ms" in found[0]
    assert float(found[0].split("C/N0=")[1].split()[0]) > 40 > float(found[1].split("C/N0=")[1].split()[0])
    assert trk_main(args) == 0
    out = capsys.readouterr().out
    assert f"PRN {prn:2d}" in out and "SYNC 1." in out and "LOCK" in out and f"PRN {prn + 1:2d}" not in out


@pytest.mark.parametrize("value", ["-0.01", "nan"])
def test_rtk_main_turns_away_a_change_limit_that_is_no_length(value, capsys):
    with pytest.raises(SystemExit) as e:
        rtk_main(["rover.obs", "base.obs", "brdc.nav", "--change-limit", value])
    assert e.value.code == 2
    assert "0 or more" in capsys.readouterr().err


@pytest.mark.parametrize("option", ["--ts", "--te"])
@pytest.mark.parametrize("value", ["2021-13-26 09:00:00", "noon", "2021-12-26T09:00:00+00:00"])
def test_positioning_mains_turn_away_a_time_that_is_none(option, value, tmp_path, capsys):
    rtk = ["r.obs", "b.obs", "n.nav", "--base-xyz", "1", "2", "3"]
    for main, args in ((pvt_main, ["o.obs", "n.nav"]), (rtk_main, rtk)):
        with pytest.raises(SystemExit) as e:
            main([*args, option, value, "-o", str(tmp_path / "rows.txt")])
        assert e.value.code == 2
        out, err = capsys.readouterr()
        assert f"argument {option}" in err and "Traceback" not in err
        assert "YYYY-MM-DD" in err or "time zone" in err
        assert out == "" and not (tmp_path / "rows.txt").exists()  # nothing printed or written


@pytest.mark.parametrize("signals", ["G1C,E6C", "G1C,G2", "G1C,,G5Q", "L1", "E1C,E5Q"])
def test_rtk_main_turns_away_a_signal_of_no_band_in_use(signals, capsys):
    with pytest.raises(SystemExit) as e:
        rtk_main(["r.obs", "b.obs", "n.nav", "--base-xyz", "1", "2", "3", "--signals", signals])
    assert e.value.code == 2
    out, err = capsys.readouterr()
    assert "argument --signals" in err and out == ""


@pytest.mark.parametrize("signals", ["G1C,G1C", "G1C,G1X", "G1C,E5Q,E5X"])
def test_rtk_main_turns_away_a_second_signal_of_a_band(signals, capsys):
    with pytest.raises(SystemExit) as e:
        rtk_main(["r.obs", "b.obs", "n.nav", "--base-xyz", "1", "2", "3", "--signals", signals])
    assert e.value.code == 2
    err = capsys.readouterr().err
    assert "argument --signals" in err and "second signal of band" in err


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "0.00099", "4e-7", "1e-310"])
def test_rinex_main_turns_away_an_interval_that_is_no_step(value, tmp_path, capsys):
    # below a millisecond the epochs run together in the files' time fields, and a step
    # small enough overflowed the epoch count
    obs = tmp_path / "o.obs"
    with pytest.raises(SystemExit) as e:
        rinex_main(["s.bin", "--fs", "2.5e6", "--obs", str(obs), "--interval", value])
    assert e.value.code == 2
    out, err = capsys.readouterr()
    assert "argument --interval: must be 0.001 or more" in err and out == "" and not obs.exists()
    assert cli._interval("0.001") == 0.001


def test_acq_main_with_a_file_shorter_than_its_window_exits_2(tmp_path, capsys):
    f = _l5_file(tmp_path, 0.02)
    args = [str(f), "--fs", "6e6", "--iq", "--signal", "L5", "--prn", "6"]
    for window in (["--duration", "0.03"], ["--t-start", "0.01"]):
        assert acq_main([*args, *window]) == 2
        captured = capsys.readouterr()
        assert captured.out == "" and captured.err.count("\n") == 1


@pytest.mark.parametrize("option", ["--min-lock", "--fix-sats"])
def test_rtk_main_turns_away_a_negative_count(option, capsys):
    with pytest.raises(SystemExit) as e:
        rtk_main(["rover.obs", "base.obs", "brdc.nav", option, "-1"])
    assert e.value.code == 2
    assert "0 or more" in capsys.readouterr().err



def test_segment_lines_end_a_segment_at_the_next_one_of_its_own_satellite(capsys):
    # two satellites, the second with two segments: a segment's rows are those from its start
    # to the start of the next segment of the same PRN, whatever other satellites do between
    def segment(prn, start, n):
        t = start + np.arange(n) * 1e-3
        return TrackResult(
            prn, t, np.zeros((n, 4), np.complex64), t % 1e-3, np.zeros(n), np.zeros(n), np.zeros(n),
            np.zeros(n), np.ones(n), True, None, np.zeros(n), np.zeros(n),
        )  # fmt: skip

    segments = [segment(4, 0.0, 30000), segment(7, 0.0, 9000), segment(7, 12.0, 18000)]

    def rows(r):
        return [(100.0 + k, 2.0e7 + 1000.0 * r.prn + k, float(r.prn)) for k in range(30)]

    cli._print_segments(segments, "", 100.0, rows)
    assert capsys.readouterr().out.splitlines() == [
        "PRN  4  epochs 30  P 20004.0 km  D 4.0 Hz",
        "PRN  7  epochs 12  P 20007.0 km  D 7.0 Hz",
        "PRN  7 from 12.0 s  epochs 18  P 20007.0 km  D 7.0 Hz",
    ]


def _e5a_pilot(l1, prn, start=0, n=14000, sec_sync=1500):
    """A constructed Galileo E5a pilot segment on the sample clock of the L1 track `l1`: code
    starts 0.2 ms into the receiver's millisecond, the secondary code found 1.5 s in."""
    t = l1.t[0] + (start + np.arange(n)) * 1e-3
    return TrackResult(
        prn, t, np.zeros((n, 4), np.complex64), (t + 0.2e-3) % 1e-3, np.full(n, -300.0),
        -0.3 * np.arange(1, n + 1), np.zeros(n), np.full(n, 43.0), np.ones(n), True, None,
        np.zeros(n), np.zeros(n), signal="E5A", sec_sync=sec_sync, sec_origin=0, sec_polarity=1,
        data_prompt=np.zeros(n, np.complex64),
    )  # fmt: skip


def _e1_pilot(l1, prn, start=0, n=14000, sec_origin=0):
    """A constructed Galileo E1 pilot segment on the same time as `_e5a_pilot`'s when
    `sec_origin` is 0, each 4 of it a code period later."""
    e5a = _e5a_pilot(l1, prn, start, n)
    return dataclasses.replace(
        e5a, signal="E1", doppler=np.full(n, -400.0), carrier_phase=-0.4 * np.arange(1, n + 1),
        cn0=np.full(n, 40.0), sec_origin=sec_origin,
    )  # fmt: skip


def test_rinex_main_galileo_output(tmp_path, capsys, monkeypatch):
    # the whole output of a run with --l5 and --galileo on constructed pilots: an E5a pilot of
    # a satellite number GPS has too, one that begins later, and one that never found its
    # secondary code; an E1 pilot of the first on the same time, one of the second a code
    # period off (written only before the E5a pilot begins, and E5a only after it ends), and
    # one of a satellite without E5a
    fs = 2.5e6
    seq = np.concatenate([np.zeros(100, dtype=np.uint8), frame()])
    n = int(fs * (len(seq) * 0.020 + 0.1))
    f = tmp_path / "s.bin"
    write_iq_int8(synth_l1ca(4, fs, 0.0, 800.0, 500, n, 45.0, True, bits=seq), f)
    l5 = tmp_path / "l5.bin"
    l5.write_bytes(b"\0" * 64)  # the pilot walks are replaced below
    real = cli.track_prns
    asked = {}

    def walk(path, fs_, iq, f_if, prns, **kwargs):
        signal = kwargs.get("signal", "L1CA")
        asked[signal] = (str(path), fs_, iq, f_if, list(prns))
        if signal == "L1CA":
            walk.l1 = real(path, fs_, iq, f_if, prns, **kwargs)
            return walk.l1
        if signal == "L5":
            return [_pilot_beside(walk.l1[0], 500, 14000, 30e-9)]
        (l1,) = walk.l1
        if signal == "E1":
            return [_e1_pilot(l1, 4), _e1_pilot(l1, 11, n=10000, sec_origin=4), _e1_pilot(l1, 25)]
        return [
            _e5a_pilot(l1, 4),
            _e5a_pilot(l1, 11, start=6000, n=8000),
            _e5a_pilot(l1, 30, sec_sync=None),
        ]

    monkeypatch.setattr(cli, "track_prns", walk)
    obs = tmp_path / "o.obs"
    args = [str(f), "--fs", "2.5e6", "--iq", "--prn", "4", "--obs", str(obs), "--l5", str(l5)]
    assert rinex_main([*args, "--l5-f-if", "1500", "--galileo"]) == 0
    out = capsys.readouterr().out
    # the E5a pilots of every Galileo satellite are looked for in the --l5 file, the E1
    # pilots in the L1 file, read as that file is
    assert asked["E5A"] == (str(l5), 2.5e6, True, 1500.0, list(range(1, 37)))
    assert asked["E1"] == (str(f), 2.5e6, True, 0.0, list(range(1, 37)))
    lines = out.splitlines()
    i = next(n for n, ln in enumerate(lines) if ln.startswith("E5Q PRN  4  epochs "))
    assert lines[i + 1].startswith("E5Q PRN 11  epochs ") and lines[i + 2] == "E5Q PRN 30  no time tag"
    j = next(n for n, ln in enumerate(lines) if ln.startswith("E1C PRN  4  epochs "))
    assert lines[j - 1].startswith("G5Q PRN  4  epochs ") and j + 3 == i
    assert lines[j + 1].startswith("E1C PRN 11  epochs ") and lines[j + 2].startswith("E1C PRN 25  epochs ")
    text = obs.read_text()
    assert "M: MIXED" in text
    assert "E    8 C1C L1C D1C S1C C5Q L5Q D5Q S5Q" in text
    assert "G    8 C1C L1C D1C S1C C5Q L5Q D5Q S5Q" in text
    assert "E L5Q  0.00000" in text and "G L5Q  0.00000" in text and "E L1C  0.00000" in text
    records = text.splitlines()

    def count(sat, band):
        """Records of a satellite with a pseudorange in the E1 (0) or the E5a (1) columns."""
        cells = [ln[3 + 64 * band : 17 + 64 * band] for ln in records if ln.startswith(sat)]
        return sum(bool(c.strip()) for c in cells)

    # E04: both bands in the same records; the summary lines count what was written
    assert count("E04", 0) == int(lines[j].split()[4]) == count("E04", 1) == int(lines[i].split()[4])
    # E11: the two pilots disagree by a code period, so E1 is written until E5a begins at
    # 6 s plus its sync, neither while both are tracked, and E5a after E1 ends at 10 s
    e11 = [ln for ln in records if ln.startswith("E11")]
    assert all(bool(ln[3:17].strip()) != bool(ln[67:81].strip()) for ln in e11)
    assert count("E11", 0) == int(lines[j + 1].split()[4]) > 3
    assert count("E11", 1) == int(lines[i + 1].split()[4]) > 2
    assert count("E25", 0) == int(lines[j + 2].split()[4]) > 10 and count("E25", 1) == 0
    assert not any(ln.startswith("E30") for ln in records)
    check_golden("cli_rinex_galileo.out", without_elapsed(out))
    check_golden("cli_rinex_galileo.obs", without_date(text))
    # the GPS records are those of a run without --galileo
    plain = tmp_path / "plain.obs"
    assert rinex_main([*args[:7], str(plain), *args[8:]]) == 0
    gps = [ln for ln in plain.read_text().splitlines() if ln.startswith("G")]
    assert [ln for ln in records if ln.startswith("G") and len(ln) > 60] == [
        ln for ln in gps if len(ln) > 60
    ]


def test_rinex_main_galileo_says_which_band_has_no_pilot(tmp_path, capsys, monkeypatch):
    fs = 2.5e6
    seq = np.concatenate([np.zeros(100, dtype=np.uint8), frame()])
    f = tmp_path / "s.bin"
    n = int(fs * (len(seq) * 0.020 + 0.1))
    write_iq_int8(synth_l1ca(4, fs, 0.0, 800.0, 500, n, 45.0, True, bits=seq), f)
    l5 = tmp_path / "l5.bin"
    l5.write_bytes(b"\0" * 64)
    real = cli.track_prns

    asked = {}

    def walk(path, fs_, iq, f_if, prns, **kwargs):
        signal = kwargs.get("signal", "L1CA")
        asked[signal] = (str(path), iq, f_if, kwargs.get("t_start"), kwargs.get("duration"))
        if signal == "L1CA":
            if not hasattr(walk, "l1"):
                walk.l1 = real(path, fs_, iq, f_if, prns, **kwargs)
            return walk.l1
        if signal == "L5":
            return [_pilot_beside(walk.l1[0], 500, 14000, 30e-9)]
        if signal != walk.found:
            return []
        return [(_e5a_pilot if signal == "E5A" else _e1_pilot)(walk.l1[0], 4)]

    monkeypatch.setattr(cli, "track_prns", walk)
    args = [str(f), "--fs", "2.5e6", "--iq", "--prn", "4", "--l5", str(l5), "--galileo"]
    for found, missing in (("E5A", "E1"), ("E1", "E5a")):
        walk.found = found
        obs = tmp_path / f"{found}.obs"
        assert rinex_main([*args, "--obs", str(obs)]) == 0
        err = capsys.readouterr().err
        where = str(f) if missing == "E1" else str(l5)
        assert err.strip() == f"--galileo: no {missing} pilot tracked in {where}"
    assert asked["E1"] == (str(f), True, 0.0, 0.0, None)
    # without --duration each walk runs to the end of its file
    assert asked["L5"] == asked["E5A"] == (str(l5), True, 0.0, 0.0, None)
    asked.clear()
    # The E1 walk reads the L1 file as the L1 walk does: real samples at its intermediate
    # frequency, the same span; the E5a walk the L5 file, I/Q at its own. (The L1 tracks of
    # the first run stand in for this one's.)
    args = [str(f), "--fs", "2.5e6", "--f-if", "625e3", "--t-start", "0.5", "--duration", "17"]
    args += ["--prn", "4", "--l5", str(l5), "--l5-f-if", "1500", "--galileo"]
    assert rinex_main([*args, "--obs", str(tmp_path / "real.obs")]) == 0
    assert asked["E1"] == asked["L1CA"] == (str(f), False, 625e3, 0.5, 17.0)
    assert asked["L5"] == asked["E5A"] == (str(l5), True, 1500.0, 0.5, 17.0)


def test_rinex_main_galileo_needs_the_l5_recording(tmp_path, capsys):
    f = tmp_path / "s.bin"
    f.write_bytes(b"\1" * 64)
    code = rinex_main([str(f), "--fs", "2.5e6", "--obs", str(tmp_path / "o.obs"), "--galileo"])
    assert code == 2 and "--galileo" in capsys.readouterr().err


def test_rtk_main_takes_each_system_from_the_first_navigation_file_that_has_it(
    tmp_path, capsys, monkeypatch
):
    # the rover's own decoded GPS file first, a public file for the systems it lacks: the
    # GPS records of the further files are not used, nor is a later ionosphere
    rng = np.random.default_rng(20)
    gps = constellation()
    pairs = [
        synthetic_pair(gps, USUD, ROVER, TOW + 30.0 * k, SIGNALS, AMB_R, AMB_B, rng)
        for k in range(4)
    ]
    rov, base = tmp_path / "r.obs", tmp_path / "b.obs"
    write_rinex_observations(rov, [p[0] for p in pairs], "ROVR")
    write_rinex_observations(base, [p[1] for p in pairs], "BASE")
    other_gps = [replace(e, af0=e.af0 + 1e-6) for e in gps]
    galileo, later_galileo = as_galileo(gps[:3]), as_galileo(gps[3:5])
    iono = Ionosphere((1e-8, 0.0, 0.0, 0.0), (1e5, 0.0, 0.0, 0.0))
    files = {
        "own.nav": (gps, None),
        "public.nav": (other_gps + galileo, iono),
        "third.nav": (later_galileo, Ionosphere((2e-8, 0.0, 0.0, 0.0), (1e5, 0.0, 0.0, 0.0))),
    }
    monkeypatch.setattr(cli, "read_rinex_nav", lambda path: files[Path(path).name])
    real, seen = cli.solve_rtk, {}

    def spy(rover, base, ephs, *rest):
        seen["ephs"], seen["iono"] = ephs, rest[-1]
        return real(rover, base, ephs, *rest)

    monkeypatch.setattr(cli, "solve_rtk", spy)
    args = [str(rov), str(base), "own.nav", "--base-xyz", *map(str, USUD), "--signals", "G1C,G2W"]
    assert rtk_main(args) == 0
    assert seen["ephs"] == gps and seen["iono"] is None
    capsys.readouterr()
    assert rtk_main([*args, "--nav-add", "public.nav", "--nav-add", "third.nav"]) == 0
    assert seen["ephs"] == gps + galileo and seen["iono"] is iono
    assert capsys.readouterr().err == ""
    # a system asked for that no file has ephemerides of takes no part: said, not silent
    asked = [*args[:-1], "G1C,G2W,E1C"]
    assert rtk_main(asked) == 0
    assert "no Galileo ephemeris" in capsys.readouterr().err
    assert rtk_main([*asked, "--nav-add", "public.nav"]) == 0
    assert capsys.readouterr().err == ""


def test_navigation_passes_over_a_model_of_zeros_when_another_file_has_one(monkeypatch):
    # a first file that states zeros only kept a later file's coefficients out, and the
    # solver then took its defaults
    zeros = Ionosphere((0.0,) * 4, (0.0,) * 4)
    real = Ionosphere((1e-8, 0.0, 0.0, 0.0), (1e5, 0.0, 0.0, 0.0))
    later = Ionosphere((2e-8, 0.0, 0.0, 0.0), (1e5, 0.0, 0.0, 0.0))
    files = {"z.nav": ([], zeros), "n.nav": ([], None), "r.nav": ([], real), "l.nav": ([], later)}
    monkeypatch.setattr(cli, "read_rinex_nav", lambda path: files[path])
    assert cli._navigation(["z.nav", "n.nav", "r.nav", "l.nav"])[1] is real
    assert cli._navigation(["z.nav"])[1] is zeros
    assert cli._navigation(["n.nav", "z.nav"])[1] is zeros
    assert cli._navigation(["n.nav"])[1] is None


@pytest.mark.parametrize("version", ["2.11", "4.00"])
def test_pvt_and_rtk_refuse_a_navigation_file_of_another_version_or_kind(
    tmp_path, capsys, version
):
    ephs = constellation()
    epochs = [truth_epoch(ephs, USUD, 1e-3, tow=28800.0 + k) for k in range(3)]
    obs, nav, other = tmp_path / "s.obs", tmp_path / "s.nav", tmp_path / "o.nav"
    write_rinex_obs(obs, epochs)
    write_rinex_nav(nav, ephs, {e.prn: 28800.0 for e in ephs})
    text = nav.read_text()
    other.write_text(f"{version:>9s}" + text[9:])
    rtk = [str(obs), str(obs), str(nav), "--base-xyz", *map(str, USUD), "--signals", "G1C"]
    for run, message in (
        (lambda: pvt_main([str(obs), str(other)]), f"{other}: a RINEX 3 navigation file is required"),
        (lambda: pvt_main([str(obs), str(obs)]), f"{obs}: not a RINEX navigation file"),
        (lambda: rtk_main([*rtk, "--nav-add", str(other)]), f"{other}: a RINEX 3 navigation file is required"),
        (lambda: rtk_main([*rtk, "--nav-add", str(obs)]), f"{obs}: not a RINEX navigation file"),
    ):  # fmt: skip
        assert run() == 2
        assert capsys.readouterr().err.strip() == message


@pytest.mark.parametrize("name", ["cut.nav.gz", "plain.nav.gz", "binary.nav"])
def test_pvt_and_rtk_refuse_a_navigation_file_they_cannot_expand_or_read(tmp_path, capsys, name):
    # a gzip file cut short raised EOFError out of both commands; the two others were
    # refused in a line that did not name the file
    ephs = constellation()
    epochs = [truth_epoch(ephs, USUD, 1e-3, tow=28800.0 + k) for k in range(3)]
    obs, nav, bad = tmp_path / "s.obs", tmp_path / "s.nav", tmp_path / name
    write_rinex_obs(obs, epochs)
    write_rinex_nav(nav, ephs, {e.prn: 28800.0 for e in ephs})
    packed = gzip.compress(nav.read_bytes())
    bad.write_bytes({"cut": packed[:-40], "plain": nav.read_bytes(), "binary": b"\xff\xfe" * 40}[
        name.split(".")[0]
    ])
    rtk = [str(obs), str(obs), str(nav), "--base-xyz", *map(str, USUD), "--signals", "G1C"]
    for run in (
        lambda: pvt_main([str(obs), str(bad)]),
        lambda: rtk_main([*rtk, "--nav-add", str(bad)]),
    ):
        assert run() == 2
        err = capsys.readouterr().err
        assert err.startswith(f"{bad}: ") and err.count("\n") == 1


def _zipped(data: bytes) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        z.writestr("s.obs", data)
    return buffer.getvalue()


ENVELOPES = {
    "gzip named .obs": ("g.obs", gzip.compress),
    "gzip named .GZ": ("g.obs.GZ", gzip.compress),
    "gzip named .gz": ("g.obs.gz", gzip.compress),
    "bzip2": ("b.obs.bz2", bz2.compress),
    "bzip2 named .obs": ("b.obs", bz2.compress),
    "zip": ("z.zip", _zipped),
}


def _small_run(tmp_path):
    """A rover and a base file that fix, and their navigation file."""
    rng = np.random.default_rng(20)
    ephs = constellation()
    pairs = [
        synthetic_pair(ephs, USUD, ROVER, TOW + 30.0 * k, SIGNALS, AMB_R, AMB_B, rng)
        for k in range(4)
    ]
    rov, base, nav = (tmp_path / n for n in ("r.obs", "b.obs", "n.nav"))
    write_rinex_observations(rov, [p[0] for p in pairs], "ROVR")
    write_rinex_observations(base, [p[1] for p in pairs], "BASE")
    write_rinex_nav(nav, ephs, {e.prn: TOW for e in ephs})
    return rov, base, nav


@pytest.mark.parametrize("envelope", list(ENVELOPES))
def test_pvt_and_rtk_read_an_observation_file_whatever_holds_it(tmp_path, capsys, envelope):
    # header and body come from one expansion of the file, told by its content: a gzip file
    # without the suffix ended pyrx-pvt in a traceback and pyrx-rtk with status 2
    rov, base, nav = _small_run(tmp_path)
    name, pack = ENVELOPES[envelope]
    (tmp_path / "rover").mkdir()
    (tmp_path / "base").mkdir()
    rov_packed, base_packed = tmp_path / "rover" / name, tmp_path / "base" / name
    rov_packed.write_bytes(pack(rov.read_bytes()))
    base_packed.write_bytes(pack(base.read_bytes()))
    rtk = [str(nav), "-v", "--base-xyz", *map(str, USUD)]
    for run in (
        lambda r, b: pvt_main([str(r), str(nav), "-v"]),
        lambda r, b: rtk_main([str(r), str(b), *rtk]),
    ):
        assert run(rov, base) == 0
        plain = capsys.readouterr()
        assert run(rov_packed, base_packed) == 0
        got = capsys.readouterr()
        assert without_elapsed(got.out) == without_elapsed(plain.out) and got.err == plain.err


def test_pvt_and_rtk_name_a_file_they_cannot_read(tmp_path, capsys):
    obs, base, nav = _small_run(tmp_path)
    missing, folder = tmp_path / "nope.obs", tmp_path / "folder.obs"
    folder.mkdir()
    cut, junk, crx = tmp_path / "cut.obs.gz", tmp_path / "junk.obs", tmp_path / "bad.crx"
    cut.write_bytes(gzip.compress(obs.read_bytes())[:60])
    junk.write_bytes(bytes(range(256)) * 4)
    crx.write_text("3.0".ljust(20) + "COMPACT RINEX FORMAT".ljust(40) + "CRINEX VERS   / TYPE\nx\n")
    rtk = ["--base-xyz", *map(str, USUD)]
    for bad in (missing, folder, cut, junk, crx):
        for run in (
            lambda f: pvt_main([str(f), str(nav)]),
            lambda f: rtk_main([str(f), str(base), str(nav), *rtk]),
            lambda f: rtk_main([str(obs), str(f), str(nav), *rtk]),
        ):
            assert run(bad) == 2
            err = capsys.readouterr().err
            assert err.startswith(f"{bad}: ") and err.count("\n") == 1, err
    for run in (
        lambda: pvt_main([str(obs), str(tmp_path / "nope.nav")]),
        lambda: rtk_main([str(obs), str(base), str(tmp_path / "nope.nav"), *rtk]),
        lambda: rtk_main([str(obs), str(base), str(nav), "--nav-add", str(tmp_path / "nope.nav"), *rtk]),
    ):
        assert run() == 2
        err = capsys.readouterr().err
        assert err.startswith(f"{tmp_path / 'nope.nav'}: ") and err.count("\n") == 1, err


def _refused(main, args, capsys, option):
    with pytest.raises(SystemExit) as e:
        main(args)
    assert e.value.code == 2
    err = capsys.readouterr().err
    assert f"argument {option}: " in err and "would be written over" in err, err


def test_an_output_that_is_an_input_is_refused_before_anything_is_written(tmp_path, capsys):
    # by file identity: under its own name, another spelling of it, a symbolic and a hard link
    rec, l5 = tmp_path / "rec.bin", tmp_path / "l5.bin"
    rec.write_bytes(bytes(range(200)) * 50)
    l5.write_bytes(bytes(range(100)) * 50)
    (tmp_path / "sub").mkdir()
    soft, hard = tmp_path / "soft.obs", tmp_path / "hard.obs"
    soft.symlink_to(rec)
    hard.hardlink_to(rec)
    before = rec.read_bytes(), l5.read_bytes()
    sample = [str(rec), "--fs", "2.5e6"]
    free = str(tmp_path / "free.obs")
    for name in (rec, tmp_path / "sub" / ".." / "rec.bin", soft, hard):
        _refused(rinex_main, [*sample, "--obs", str(name)], capsys, "--obs")
        _refused(rinex_main, [*sample, "--obs", free, "--nav", str(name)], capsys, "--nav")
        _refused(trk_main, [*sample, "--log", str(name)], capsys, "--log")
        _refused(nav_main, [*sample, "--json", str(name)], capsys, "--json")
    _refused(rinex_main, [*sample, "--l5", str(l5), "--obs", str(l5)], capsys, "--obs")
    assert (rec.read_bytes(), l5.read_bytes()) == before and not Path(free).exists()


def test_pvt_and_rtk_refuse_an_output_that_is_one_of_their_files(tmp_path, capsys):
    rov, base, nav = _small_run(tmp_path)
    extra = tmp_path / "extra.nav"
    extra.write_bytes(nav.read_bytes())
    before = [f.read_bytes() for f in (rov, base, nav, extra)]
    for name in (rov, nav):
        _refused(pvt_main, [str(rov), str(nav), "-o", str(name)], capsys, "-o/--out")
    rtk = [str(rov), str(base), str(nav), "--nav-add", str(extra), "--base-xyz", *map(str, USUD)]
    for name in (rov, base, nav, extra):
        _refused(rtk_main, [*rtk, "-o", str(name)], capsys, "-o/--out")
    assert [f.read_bytes() for f in (rov, base, nav, extra)] == before
    assert rtk_main([*rtk, "-o", str(tmp_path / "fix.txt")]) == 0


FIELDS = ("pseudorange", "carrier_phase", "doppler", "cn0")


@pytest.mark.parametrize(
    "keep, flags, status, said, written",
    [
        # nothing decoded: no time, so no observations
        ((), [], 2, "no observations, nothing written", ()),
        # subframes without the first: the time of week is known, the week is not
        ((2, 3), [], 2, "week unknown (no subframe 1); give --week, nothing written", ()),
        # with the week given the observations are written; there is no ephemeris to write
        ((2, 3), ["--week", "2200"], 0, "no ephemeris decoded, navigation file not written", ("o.obs",)),
    ],
)
def test_rinex_main_says_what_it_could_not_write(
    tmp_path, capsys, monkeypatch, keep, flags, status, said, written
):
    fs = 2.5e6
    seq = np.concatenate([np.zeros(100, dtype=np.uint8), frame()])
    x = synth_l1ca(4, fs, 0.0, 800.0, 500, int(fs * (len(seq) * 0.020 + 0.1)), 45.0, True, bits=seq)
    write_iq_int8(x, tmp_path / "s.bin")
    decode = cli.decode_lnav

    def decoded(track):
        result = decode(track)
        kept = [s for s in result.subframes if s.sf_id in keep]
        return dataclasses.replace(result, subframes=kept, ephemeris=None)

    monkeypatch.setattr(cli, "decode_lnav", decoded)
    args = [str(tmp_path / "s.bin"), "--fs", "2.5e6", "--iq", "--prn", "4"]
    outputs = ["--obs", str(tmp_path / "o.obs"), "--nav", str(tmp_path / "n.nav")]
    assert rinex_main([*args, *outputs, *flags]) == status
    out, err = capsys.readouterr()
    assert (out if status == 0 else err).count(said + "\n") == 1
    assert (err == "") == (status == 0)
    assert tuple(sorted(f.name for f in tmp_path.iterdir() if f.suffix != ".bin")) == written
