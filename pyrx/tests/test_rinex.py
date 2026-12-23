import re
from dataclasses import replace
from datetime import datetime
from math import isfinite, isnan, nan

import numpy as np
import pytest
from conftest import capture_file
from support import ALL_SIGNALS, AMB_B, AMB_R, IONO, ROVER, check_golden, without_date

from pyrx.ephemeris import URA_BOUNDS, Ionosphere, ura_index, ura_metres
from pyrx.gpstime import gps_datetime
from pyrx.lnav import assemble_ephemeris, decode_subframe, encode_subframe
from pyrx.observations import Epoch, Observation
from pyrx.orbits import sat_id, select_ephemeris, usable
from pyrx.rinex import (
    read_rinex_header,
    read_rinex_nav,
    read_rinex_obs,
    read_rinex_observations,
    write_rinex_nav,
    write_rinex_obs,
    write_rinex_observations,
)
from pyrx.synth import (
    SF1,
    SF2,
    SF3,
    TOW,
    USUD,
    as_galileo,
    constellation,
    ephemeris,
    synthetic_pair,
    truth_epoch,
)


def test_gps_datetime():
    assert gps_datetime(2190, 30259.5) == datetime(2021, 12, 26, 8, 24, 19, 500000)


def test_ura_metres():
    # the nominal values of RINEX 3.05 Table A6, which a navigation record states
    assert [ura_metres(i) for i in range(16)] == [
        2.0, 2.8, 4.0, 5.7, 8.0, 11.3, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0, 1024.0, 2048.0,
        4096.0, 8192.0,
    ]  # fmt: skip


@pytest.mark.filterwarnings("ignore::FutureWarning")  # xarray, raised inside georinex
def test_obs_round_trip(tmp_path):
    georinex = pytest.importorskip("georinex")
    epochs = [
        Epoch(
            2190,
            30260.0,
            [
                Observation(4, 22235454.255, -116848778.204, 421.142, 43.3),
                Observation(16, 20653742.563, 108536284.235, -698.28, 46.9),
            ],
        ),
        Epoch(2190, 30261.0, [Observation(4, 22235373.830, -116848357.260, 420.9, 43.2)]),
        Epoch(2190, 30262.0, []),
    ]
    write_rinex_obs(tmp_path / "t.obs", epochs)
    text = (tmp_path / "t.obs").read_text()
    lines = text.splitlines()
    assert (
        lines[0].rstrip()
        == "     3.05           OBSERVATION DATA    G: GPS              RINEX VERSION / TYPE"
    )
    assert "G    4 C1C L1C D1C S1C                                      SYS / # / OBS TYPES" in text
    assert "> 2021 12 26 08 24 20.0000000  0  2" in text
    assert "G04  22235454.255  -116848778.204         421.142          43.300" in text
    ds = georinex.load(tmp_path / "t.obs")
    assert ds["C1C"].sel(sv="G16").dropna("time").item() == pytest.approx(20653742.563, abs=5e-4)
    assert ds["L1C"].sel(sv="G04").isel(time=1).item() == pytest.approx(-116848357.260, abs=5e-4)
    assert len(ds.time) == 2


def test_write_rinex_obs_refuses_an_epoch_without_a_week(tmp_path):
    obs = [Observation(4, 22235454.255, -116848778.204, 421.142, 43.3)]
    with pytest.raises(ValueError, match="week unknown: no ephemeris decoded and none given"):
        write_rinex_obs(tmp_path / "u.obs", [Epoch(None, 1.0, obs)])
    assert not (tmp_path / "u.obs").exists()


def test_nav_round_trip(tmp_path):
    pytest.importorskip("georinex")
    sfs = [
        decode_subframe(encode_subframe(i, 5044 + i, f), 0, 0, prn=4)
        for i, f in ((1, SF1), (2, SF2), (3, SF3))
    ]
    eph = assemble_ephemeris(sfs)
    iono = Ionosphere(
        (12 * 2**-30, -(2**-27), -(2**-24), 2 * 2**-24),
        (114688.0, -163840.0, -196608.0, 917504.0),
    )
    write_rinex_nav(tmp_path / "t.nav", [eph], {4: sfs[0].tow_s}, iono)
    text = (tmp_path / "t.nav").read_text()
    assert text.startswith(
        "     3.05           N: GNSS NAV DATA    G: GPS              RINEX VERSION / TYPE"
    )
    assert "GPSA   1.1176E-08 -7.4506E-09 -5.9605E-08  1.1921E-07       IONOSPHERIC CORR" in text
    [rec], iono_read = read_rinex_nav(tmp_path / "t.nav")
    for name in (
        "af0", "af1", "af2", "crs", "delta_n", "m0", "cuc", "e", "cus", "sqrt_a", "toe",
        "cic", "omega0", "cis", "i0", "crc", "omega", "omega_dot", "idot", "tgd",
    ):  # fmt: skip
        assert getattr(rec, name) == pytest.approx(getattr(eph, name), rel=1e-11, abs=1e-20), name
    assert (rec.prn, rec.wn, rec.toc, rec.ura, rec.health, rec.iode, rec.iodc, rec.fit) == (
        4, 142, 28800, 0, 0, 149, 917, 0
    )  # fmt: skip
    assert iono_read.alpha == pytest.approx(iono.alpha, rel=1e-4)
    assert iono_read.beta == pytest.approx(iono.beta, rel=1e-4)


@pytest.mark.parametrize("index, written", [(1, "2.8"), (3, "5.7"), (5, "1.13"), (15, "8.192")])
def test_nav_writer_states_the_accuracy_of_table_a6(tmp_path, index, written):
    # 2.8 m, not 2.828; and no accuracy prediction is 8192 m, which reads back as index 15
    [eph] = constellation()[:1]
    write_rinex_nav(tmp_path / "u.nav", [replace(eph, ura=index)], {eph.prn: 28800.0})
    accuracy = (tmp_path / "u.nav").read_text().splitlines()[-2][4:23]
    assert accuracy.strip().startswith(written + "0000") and float(accuracy) == ura_metres(index)
    [back], _ = read_rinex_nav(tmp_path / "u.nav")
    assert back.ura == index


def test_ura_index_round_trips_the_nominal_values():
    assert [ura_index(ura_metres(i)) for i in range(16)] == list(range(16))
    assert ura_index(2.4) == 0 and ura_index(2.41) == 1
    assert ura_index(6144.0) == 14 and ura_index(7000.0) == 15  # 6144 m is the top interval's bound
    assert len(URA_BOUNDS) == 15 and URA_BOUNDS[0] == 2.4 and URA_BOUNDS[14] == 6144.0


def test_read_rinex_obs_round_trip(tmp_path):
    epochs = [
        Epoch(2190, 30260.0, [
            Observation(4, 22235454.255, -116848778.204, 421.142, 43.3),
            Observation(16, 20653742.563, 108536284.235, -698.28, 46.9),
        ]),
        Epoch(2190, 30261.0, [Observation(4, 22235373.830, -116848357.260, 420.9, 43.2)]),
    ]  # fmt: skip
    write_rinex_obs(tmp_path / "t.obs", epochs)
    assert read_rinex_obs(tmp_path / "t.obs") == epochs
    assert (
        read_rinex_obs(
            tmp_path / "t.obs",
            (datetime(2021, 12, 26, 8, 24, 20, 500000), datetime(2021, 12, 26, 9)),
        )
        == epochs[1:]
    )


def test_read_rinex_obs_without_doppler(tmp_path):
    lines = [
        "     3.04           OBSERVATION DATA    M                   RINEX VERSION / TYPE",
        "G    2 C1C L1C                                              SYS / # / OBS TYPES",
        "  2021    12    26     8    24   20.0000000     GPS         TIME OF FIRST OBS",
        "                                                            END OF HEADER",
        "> 2021 12 26 08 24 20.0000000  0  2",
        "G04  22235454.255  -116848778.204",
        "G16  20653742.563",
    ]
    (tmp_path / "s.obs").write_text("\n".join(lines) + "\n")
    [epoch] = read_rinex_obs(tmp_path / "s.obs")
    assert (epoch.week, epoch.tow) == (2190, 30260.0)
    assert [o.prn for o in epoch.obs] == [4, 16]
    assert epoch.obs[0].pseudorange == 22235454.255 and isnan(epoch.obs[0].doppler)
    assert isnan(epoch.obs[1].carrier_phase) and isnan(epoch.obs[1].cn0)


def test_write_rinex_obs_leaves_missing_values_blank(tmp_path):
    nan = float("nan")
    rows = [Observation(4, 22235454.255, 0.0, nan, nan), Observation(5, 2.0e7, nan, -5.0, 40.0)]
    write_rinex_obs(tmp_path / "m.obs", [Epoch(2190, 30260.0, rows)])
    text = (tmp_path / "m.obs").read_text()
    assert "nan" not in text
    # a missing value is sixteen blanks: its fourteen columns and both indicators
    assert text.splitlines()[-2:] == [
        "G04  22235454.255  " + "         0.000  " + " " * 32,
        "G05  20000000.000  " + " " * 16 + "        -5.000  " + "        40.000  ",
    ]
    [epoch] = read_rinex_obs(tmp_path / "m.obs")
    o, p = epoch.obs
    assert (o.prn, o.pseudorange) == (4, 22235454.255)
    assert isnan(o.carrier_phase) and isnan(o.doppler) and isnan(o.cn0)  # 0.000 is "missing"
    assert isnan(p.carrier_phase) and (p.pseudorange, p.doppler, p.cn0) == (2.0e7, -5.0, 40.0)


ZERO_OBS = """\
     3.04           OBSERVATION DATA    M                   RINEX VERSION / TYPE
G    4 C1C L1C D1C S1C                                      SYS / # / OBS TYPES
  2021    12    26     8    24   20.0000000     GPS         TIME OF FIRST OBS
                                                            END OF HEADER
> 2021 12 26 08 24 20.0000000  0  3
G04         0.000  -116848778.204           0.000          43.300
G16  20653742.563           0.000        -698.280           0.000
G25         0.000           0.000           0.000           0.000
"""


def test_readers_take_numeric_zero_as_missing(tmp_path):
    (tmp_path / "z.obs").write_text(ZERO_OBS)
    [epoch] = read_rinex_obs(tmp_path / "z.obs")  # a zero pseudorange has no single-point use
    assert [o.prn for o in epoch.obs] == [16]
    o = epoch.obs[0]
    assert o.pseudorange == 20653742.563 and o.doppler == -698.28
    assert isnan(o.carrier_phase) and isnan(o.cn0)
    [obs] = read_rinex_observations(tmp_path / "z.obs", ("G1C",))
    assert obs.sats == ("G04", "G16")  # G25 has neither code nor phase
    assert isnan(obs.pseudorange[0, 0]) and obs.carrier_phase[0, 0] == -116848778.204
    assert isnan(obs.doppler[0, 0]) and obs.cn0[0, 0] == 43.3
    assert obs.pseudorange[1, 0] == 20653742.563 and isnan(obs.carrier_phase[1, 0])


def test_read_rinex_nav_without_ionosphere(tmp_path):
    sfs = [
        decode_subframe(encode_subframe(i, 5044 + i, f), 0, 0, prn=4)
        for i, f in ((1, SF1), (2, SF2), (3, SF3))
    ]
    eph = assemble_ephemeris(sfs)
    write_rinex_nav(tmp_path / "n.nav", [eph], {4: sfs[0].tow_s})
    ephs, iono = read_rinex_nav(tmp_path / "n.nav")
    assert iono is None and len(ephs) == 1


def test_read_rinex_header_of_a_hatanaka_file(captures):
    h = read_rinex_header(capture_file(captures, "igs/TLSG00FRA_R_20213600000_01D_30S_MO.crx.gz"))
    assert h.marker == "TLSG" and h.delta_enu[2] == 0.441


GAL_NAV = """\
     3.05           N: GNSS NAV DATA    M: MIXED            RINEX VERSION / TYPE
                                                            END OF HEADER
E01 2021 12 26 00 10 00-5.458160885610e-04-8.071765478235e-12 0.000000000000e+00
     1.000000000000e+00 3.565625000000e+01 3.232277494475e-09 1.742238364867e+00
     1.659616827965e-06 2.746939426288e-04 5.688518285751e-06 5.440608743668e+03
     6.000000000000e+02 2.235174179077e-08 3.002451169377e+00 6.519258022308e-08
     9.756833324185e-01 2.242500000000e+02-2.166523904760e-01-5.679879446920e-09
    -1.050043738536e-10 5.170000000000e+02 2.190000000000e+03 0.000000000000e+00
     3.120000000000e+00 0.000000000000e+00 9.313225746155e-10 6.984919309616e-10
     1.775000000000e+03
E01 2021 12 26 00 10 00-5.458170000000e-04-8.071765478235e-12 0.000000000000e+00
     1.000000000000e+00 3.565625000000e+01 3.232277494475e-09 1.742238364867e+00
     1.659616827965e-06 2.746939426288e-04 5.688518285751e-06 5.440608743668e+03
     6.000000000000e+02 2.235174179077e-08 3.002451169377e+00 6.519258022308e-08
     9.756833324185e-01 2.242500000000e+02-2.166523904760e-01-5.679879446920e-09
    -1.050043738536e-10 2.580000000000e+02 2.190000000000e+03 0.000000000000e+00
     3.120000000000e+00 0.000000000000e+00 9.313225746155e-10 0.000000000000e+00
     1.775000000000e+03
G04 2021 12 26 00 00 00-1.976881176233e-04 1.477928890381e-12 0.000000000000e+00
     1.440000000000e+02-5.093750000000e+01 4.405897809043e-09 1.002758171737e+00
    -2.583488821983e-06 1.603024313226e-03 9.605661034584e-06 5.153669235229e+03
     0.000000000000e+00-1.117587089539e-08 1.083721621721e+00 6.519258022308e-08
     9.607089453838e-01 1.943750000000e+02-3.125643079512e+00-7.928187383685e-09
     9.464679956196e-11 1.000000000000e+00 2.190000000000e+03 0.000000000000e+00
     2.000000000000e+00 0.000000000000e+00-4.190951585770e-09 9.120000000000e+02
    -7.182000000000e+03 4.000000000000e+00
"""


def test_read_rinex_nav_galileo_record(tmp_path):
    (tmp_path / "m.nav").write_text(GAL_NAV)
    ephs, iono = read_rinex_nav(tmp_path / "m.nav")
    assert iono is None and sorted(sat_id(e) for e in ephs) == ["E01", "G04"]
    e = next(e for e in ephs if e.system == "E")
    assert (e.prn, e.wn, e.toe, e.iode, e.iodc, e.health) == (1, 2190 % 1024, 600.0, 1, 1, 0)
    assert e.ura == ura_index(3.12) == 1
    assert e.tgd == 9.313225746155e-10 and e.tgd2 == 6.984919309616e-10
    assert e.toc == 600.0 and e.sqrt_a == pytest.approx(5440.608743668)
    # the transmission time is kept, in the week of the record: negative for the GPS one
    assert e.ttr == 1775.0 and next(e for e in ephs if e.system == "G").ttr == -7182.0
    (tmp_path / "u.nav").write_text(GAL_NAV.replace(" 1.775000000000e+03", " 9.999000000000e+08"))
    unknown = read_rinex_nav(tmp_path / "u.nav")[0]
    assert [e.ttr for e in unknown if e.system == "E"] == [None]  # a writer's "not known"


@pytest.mark.parametrize(
    "sisa,ura,ok",
    [("-1.000000000000e+00", 15, False), (" 6.000000000000e+00", 3, True),
     (" 6.010000000000e+00", 15, False), (" 3.120000000000e+00", 1, True)],
)  # fmt: skip
def test_a_galileo_record_without_an_accuracy_prediction_is_not_usable(tmp_path, sisa, ura, ok):
    # SISA -1 is "no accuracy prediction available": it once read as the best URA index.
    # RTKLIB excludes it, and an SISA over 6 m, in the single-point and the relative solution
    lines = GAL_NAV.splitlines(keepends=True)
    for first in (2, 10):  # the SISA is the first field of each Galileo record's seventh line
        assert lines[first + 6][4:23] == " 3.120000000000e+00"
        lines[first + 6] = "    " + sisa + lines[first + 6][23:]
    (tmp_path / "m.nav").write_text("".join(lines))
    (e,) = [e for e in read_rinex_nav(tmp_path / "m.nav")[0] if e.system == "E"]
    assert e.health == 0 and e.ura == ura and usable(e) is ok


def test_read_rinex_nav_galileo_records_with_and_without_the_spare_field(tmp_path):
    # the line with the data sources and the week ends in a spare field that some records of
    # a combined file write as a number and others leave blank: mixed for one satellite, the
    # ones that write it must not have their accuracy read as their health word
    head, body = GAL_NAV.split("END OF HEADER\n")
    record = body.split("\n")[:8]
    assert record[5].endswith(" 0.000000000000e+00")
    later = list(record)
    later[0] = later[0].replace("00 10 00", "00 20 00")
    later[3] = later[3].replace(" 6.000000000000e+02", " 1.200000000000e+03")
    later[5] = later[5][: -len(" 0.000000000000e+00")]
    # and a third with the three spare fields after the transmission time written too
    third = list(record)
    third[0] = third[0].replace("00 10 00", "00 30 00")
    third[3] = third[3].replace(" 6.000000000000e+02", " 1.800000000000e+03")
    third[7] = third[7] + " 0.000000000000e+00" * 3
    # in either order: the parser takes its layout from the satellite's first record, so the
    # one with the spares after the transmission time must also come first once
    for records in (record + later + third, third + later + record):
        (tmp_path / "m.nav").write_text(head + "END OF HEADER\n" + "\n".join(records) + "\n")
        ephs, _ = read_rinex_nav(tmp_path / "m.nav")
        assert [(e.prn, e.toe) for e in ephs] == [(1, 600.0), (1, 1200.0), (1, 1800.0)]
        for e in ephs:
            assert e.health == 0 and e.ura == ura_index(3.12) and e.ttr == 1775.0
            assert e.tgd == 9.313225746155e-10 and e.tgd2 == 6.984919309616e-10
            assert e.wn == 2190 % 1024 and e.idot == -1.050043738536e-10


def test_read_rinex_nav_leaves_the_header_alone(tmp_path):
    # a header comment that begins like a Galileo record is no record: the lines five and
    # seven below it, here inside the first record, keep their fields
    comment = f"{'E01 2021 was the year of this file':<60s}COMMENT\n"
    first, rest = GAL_NAV.split("\n", 1)
    (tmp_path / "m.nav").write_text(first + "\n" + comment + rest)
    ephs, _ = read_rinex_nav(tmp_path / "m.nav")
    assert sorted(sat_id(e) for e in ephs) == ["E01", "G04"]
    e = next(e for e in ephs if e.system == "E")
    assert (e.wn, e.health, e.ura, e.tgd2) == (2190 % 1024, 0, 1, 6.984919309616e-10)


GPSA = "GPSA   1.1176D-08 -7.4506D-09 -5.9605D-08  1.1921D-07       IONOSPHERIC CORR\n"
GPSB = "GPSB   1.1469D+05 -1.6384D+05 -1.9661D+05  9.1750D+05       IONOSPHERIC CORR\n"
ALPHA = (1.1176e-08, -7.4506e-09, -5.9605e-08, 1.1921e-07)
BETA = (1.1469e05, -1.6384e05, -1.9661e05, 9.1750e05)
ZEROS = (0.0, 0.0, 0.0, 0.0)
END_COMMENT = "the header ends at END OF HEADER below".ljust(60) + "COMMENT\n"
TIME_CORR = "GPUT -9.3132257462D-10-1.776356839D-15 319488 2190".ljust(60) + "TIME SYSTEM CORR\n"


@pytest.mark.parametrize(
    "records, alpha, beta",
    [
        (GPSA + GPSB, ALPHA, BETA),
        (END_COMMENT + GPSA + GPSB, ALPHA, BETA),  # the label is in columns 61 to 80
        (GPSA.replace("-7.4506D-09", " " * 11) + GPSB, (ALPHA[0], 0.0, *ALPHA[2:]), BETA),
        (GPSA, ALPHA, ZEROS),
        (GPSB, ZEROS, BETA),
        (GPSA.replace("1.1176", "9.9999") + GPSB + GPSA, ALPHA, BETA),  # the last of a type
        ((GPSA + GPSB).replace("D", "d"), ALPHA, BETA),
        ((GPSA + GPSB + TIME_CORR).replace("D", "d"), ALPHA, BETA),
        # numbers that fill their twelve columns touch
        ("GPSA -1.11760D-08-7.45060D-09-5.96050D-08-1.19210D-07".ljust(60) + "IONOSPHERIC CORR\n",
         (-1.1176e-08, -7.4506e-09, -5.9605e-08, -1.1921e-07), ZEROS),
        (TIME_CORR, None, None),
    ],
    ids=["both", "comment", "blank", "alpha", "beta", "last", "d", "d-time", "touch", "none"],
)  # fmt: skip
def test_read_rinex_nav_reads_the_klobuchar_records_by_column(tmp_path, records, alpha, beta):
    # as RTKLIB reads them: four fields of twelve columns, a blank one zero, a group that is
    # not there zeros, the last record of a type
    first, rest = GAL_NAV.split("\n", 1)
    (tmp_path / "k.nav").write_text(first + "\n" + records + rest)
    ephs, iono = read_rinex_nav(tmp_path / "k.nav")
    assert sorted(sat_id(e) for e in ephs) == ["E01", "G04"]
    if alpha is None:
        assert iono is None
    else:
        assert (iono.alpha, iono.beta) == (alpha, beta)


def test_read_rinex_nav_refuses_a_klobuchar_field_that_is_no_number(tmp_path):
    first, rest = GAL_NAV.split("\n", 1)
    (tmp_path / "k.nav").write_text(first + "\n" + GPSA.replace("1.1176D-08", "1.1176X-08") + rest)
    with pytest.raises(ValueError, match="line 2: malformed IONOSPHERIC CORR record"):
        read_rinex_nav(tmp_path / "k.nav")


def test_read_rinex_nav_takes_a_lowercase_d_exponent(tmp_path):
    # RINEX 3.05 6.8 allows E, e, D and d
    (tmp_path / "m.nav").write_text(GAL_NAV)
    ephs, _ = read_rinex_nav(tmp_path / "m.nav")
    header, body = GAL_NAV.split("END OF HEADER\n")
    (tmp_path / "d.nav").write_text(header + "END OF HEADER\n" + body.replace("e", "d"))
    assert "5.170000000000d+02" in (tmp_path / "d.nav").read_text()
    lower, _ = read_rinex_nav(tmp_path / "d.nav")
    assert lower == ephs and len(ephs) == 2


def test_read_rinex_nav_skips_fnav_records(tmp_path):
    # the satellite's F/NAV record alone (data sources 258): no Galileo record is read
    head, body = GAL_NAV.split("END OF HEADER\n")
    lines = body.split("\n")
    assert " 2.580000000000e+02" in lines[13] and lines[16].startswith("G04")
    (tmp_path / "m.nav").write_text(head + "END OF HEADER\n" + "\n".join(lines[8:]))
    ephs, _ = read_rinex_nav(tmp_path / "m.nav")
    assert [sat_id(e) for e in ephs] == ["G04"]
    # and with the data sources of an I/NAV record it is one
    text = head + "END OF HEADER\n" + "\n".join(lines[8:]).replace(" 2.58", " 5.17")
    (tmp_path / "m.nav").write_text(text)
    assert sorted(sat_id(e) for e in read_rinex_nav(tmp_path / "m.nav")[0]) == ["E01", "G04"]


def test_nav_writer_dates_a_next_week_data_set_in_its_own_week(tmp_path):
    # an ephemeris broadcast in the last two hours of a week has toe and toc at the start
    # of the next week: the record's epoch and week field belong to that week, with the
    # transmission time left in the broadcast week (negative relative to it)
    sf1 = dict(SF1, wn=142, toc=0)
    sf2 = dict(SF2, toe=0)
    sfs = [
        decode_subframe(encode_subframe(i, 99600 + i, f), 0, 0, prn=4)
        for i, f in ((1, sf1), (2, sf2), (3, SF3))
    ]
    eph = assemble_ephemeris(sfs)
    write_rinex_nav(tmp_path / "w.nav", [eph], {4: sfs[0].tow_s})
    text = (tmp_path / "w.nav").read_text()
    assert "G04 2022 01 02 00 00 00" in text  # Sunday of week 2191, not week 2190
    rows = text.split("END OF HEADER\n")[1].splitlines()
    assert float(rows[5].split()[2].replace("D", "E")) == 2191.0
    assert (
        float(rows[7].split()[0].replace("D", "E")) == sfs[0].tow_s - 604800
    )  # in the record's week
    [rec], _ = read_rinex_nav(tmp_path / "w.nav")
    assert (rec.wn, rec.toe, rec.toc) == (143, 0.0, 0.0)


def test_obs_writer_carries_the_loss_of_lock_indicator(tmp_path):
    epochs = [
        Epoch(
            2190,
            30260.0,
            [
                Observation(4, 22235454.255, -116848778.204, 421.142, 43.3, lli=3),
                Observation(16, 20653742.563, 108536284.235, -698.28, 46.9),
            ],
        )
    ]
    write_rinex_obs(tmp_path / "l.obs", epochs)
    text = (tmp_path / "l.obs").read_text()
    assert "G04  22235454.255  -116848778.2043        421.142          43.300" in text
    assert "G16  20653742.563   108536284.235        -698.280          46.900" in text
    [back] = read_rinex_observations(tmp_path / "l.obs", ("G1C",))
    assert back.sats == ("G04", "G16") and back.lli[:, 0].tolist() == [3, 0]


def test_read_rinex_nav_drops_a_record_with_a_blank_field(tmp_path):
    # the record alone: the satellites before and after it are read
    health = " 0.000000000000e+00-4.190951585770e-09 9.120000000000e+02"
    assert GAL_NAV.count(health) == 1
    after = GAL_NAV[GAL_NAV.index("G04 2021") :].replace("G04 2021 12 26 00 00", "G05 2021 12 26 02 00")
    damaged = GAL_NAV.replace(health, " " * 19 + health[19:]) + after
    (tmp_path / "b.nav").write_text(damaged)
    ephs, _ = read_rinex_nav(tmp_path / "b.nav")
    assert sorted((sat_id(e), e.toc) for e in ephs) == [("E01", 600.0), ("G05", 7200.0)]


@pytest.mark.parametrize("write", [write_rinex_obs, write_rinex_observations])
def test_writers_put_the_marker_type_after_the_marker_name_when_given(tmp_path, write):
    write(tmp_path / "a.obs", [], "MARK")
    assert "MARKER TYPE" not in (tmp_path / "a.obs").read_text()
    write(tmp_path / "b.obs", [], "MARK", marker_type="GROUND_CRAFT")
    lines = (tmp_path / "b.obs").read_text().splitlines()
    i = lines.index("MARK".ljust(60) + "MARKER NAME")
    assert lines[i + 1] == "GROUND_CRAFT".ljust(60) + "MARKER TYPE"
    assert read_rinex_header(tmp_path / "b.obs").marker == "MARK"


def test_write_rinex_obs_keeps_the_order_of_its_rows(tmp_path):
    rows = [Observation(16, 20653742.563, 1.0, 2.0, 46.9), Observation(4, 22235454.255, 3.0, 4.0, 43.3)]
    write_rinex_obs(tmp_path / "o.obs", [Epoch(2190, 30260.0, rows)])
    records = (tmp_path / "o.obs").read_text().split("END OF HEADER")[1].splitlines()[2:]
    assert [r[:3] for r in records] == ["G16", "G04"]


def test_write_rinex_obs_golden(tmp_path):
    ephs = constellation()
    epochs = [truth_epoch(ephs, USUD, 1e-3, tow=28800.0 + k) for k in range(3)]
    obs = epochs[1].obs
    obs[2] = replace(obs[2], lli=1)  # a nonzero LLI (no Doppler: the epochs have no velocity)
    obs[4] = replace(obs[4], carrier_phase=nan, cn0=nan)
    write_rinex_obs(tmp_path / "o.obs", epochs, "GOLD")
    check_golden("write_rinex_obs.obs", without_date((tmp_path / "o.obs").read_text()))
    write_rinex_obs(tmp_path / "e.obs", [])
    check_golden("write_rinex_obs_empty.obs", without_date((tmp_path / "e.obs").read_text()))


def test_write_rinex_observations_golden(tmp_path):
    rng = np.random.default_rng(3)
    ephs = constellation() + as_galileo(constellation())
    pairs = [
        synthetic_pair(ephs, USUD, ROVER, TOW + 30.0 * k, ALL_SIGNALS, AMB_R, AMB_B, rng)
        for k in range(2)
    ]
    rover = [p[0] for p in pairs]
    P, lli = rover[0].pseudorange.copy(), rover[0].lli.copy()
    sats, signals = rover[0].sats, rover[0].signals
    blank = sats.index("G02"), signals.index("G1C")
    flagged = sats.index("G03"), signals.index("G2W")
    assert isfinite(P[blank]) and isfinite(rover[0].carrier_phase[flagged])
    P[blank] = nan  # a missing pseudorange
    lli[flagged] = 3  # slip and half-cycle on a written phase
    rover[0] = replace(rover[0], pseudorange=P, lli=lli)
    write_rinex_observations(tmp_path / "o.obs", rover, "GOLD")
    first, _ = read_rinex_observations(tmp_path / "o.obs", ALL_SIGNALS)
    assert isnan(first.pseudorange[blank]) and first.lli[flagged] == 3
    check_golden("write_rinex_observations.obs", without_date((tmp_path / "o.obs").read_text()))
    write_rinex_observations(tmp_path / "e.obs", [])
    check_golden(
        "write_rinex_observations_empty.obs", without_date((tmp_path / "e.obs").read_text())
    )


def test_write_rinex_nav_golden(tmp_path):
    ephs = constellation()  # the writer is GPS-only
    write_rinex_nav(tmp_path / "n.nav", ephs, {e.prn: TOW for e in ephs}, IONO)
    check_golden("write_rinex_nav.nav", without_date((tmp_path / "n.nav").read_text()))
    write_rinex_nav(tmp_path / "e.nav", [], {})
    check_golden("write_rinex_nav_empty.nav", without_date((tmp_path / "e.nav").read_text()))


@pytest.mark.parametrize("write", [write_rinex_obs, write_rinex_observations])
@pytest.mark.parametrize(
    ("kwargs", "what"),
    [
        ({"marker": "M" * 61}, "MARKER NAME"),
        ({"marker_type": "T" * 21}, "MARKER TYPE"),
        ({"program": "P" * 21}, "program"),
    ],
)
def test_writers_refuse_a_header_value_wider_than_its_field(tmp_path, write, kwargs, what):
    # a longer value would push the label out of column 61, or run into the next field
    with pytest.raises(ValueError, match=what):
        write(tmp_path / "a.obs", [], **kwargs)
    assert not (tmp_path / "a.obs").exists()


@pytest.mark.parametrize("write", [write_rinex_obs, write_rinex_observations])
def test_writers_take_header_values_that_fill_their_fields(tmp_path, write):
    write(tmp_path / "a.obs", [], "M" * 60, "P" * 20, marker_type="T" * 20)
    lines = (tmp_path / "a.obs").read_text().splitlines()
    assert "M" * 60 + "MARKER NAME" in lines and "T" * 20 + " " * 40 + "MARKER TYPE" in lines
    assert all(len(line) <= 80 and line[60:] == line[60:].strip() for line in lines)


def test_nav_writer_refuses_a_program_name_wider_than_its_field(tmp_path):
    with pytest.raises(ValueError, match="program"):
        write_rinex_nav(tmp_path / "a.nav", [], {}, program="P" * 21)


def _nav_records(tmp_path):
    """A written navigation file of six GPS satellites as (header lines, records of eight
    lines), and the time of ephemeris of them all."""
    ephs = constellation()
    write_rinex_nav(tmp_path / "s.nav", ephs, dict.fromkeys((e.prn for e in ephs), 28800.0))
    lines = (tmp_path / "s.nav").read_text().splitlines()
    body = next(i for i, line in enumerate(lines) if "END OF HEADER" in line) + 1
    return lines[:body], [lines[i : i + 8] for i in range(body, len(lines), 8)]


@pytest.mark.parametrize("after", [1, 4, 5])
@pytest.mark.parametrize("blank", ["", "   "])
def test_read_rinex_nav_reads_past_a_blank_line_between_records(tmp_path, after, blank):
    # the parser stops at an empty line and reads nothing after it, without a word
    head, records = _nav_records(tmp_path)
    body = [line for k, r in enumerate(records, 1) for line in r + ([blank] if k == after else [])]
    (tmp_path / "b.nav").write_text("\n".join(head + body) + "\n")
    assert [e.prn for e in read_rinex_nav(tmp_path / "b.nav")[0]] == [1, 2, 3, 4, 5, 6]


def _newer_unhealthy(record: list[str]) -> list[str]:
    """The record an hour later, with health 63 and the worst accuracy."""
    new = list(record)
    new[0] = new[0][:15] + f"{int(new[0][15:17]) + 1:02d}" + new[0][17:]
    new[3] = new[3][:4] + f"{28800.0 + 3600.0:19.12E}" + new[3][23:]
    new[6] = " " * 4 + f"{4096.0:19.12E}" + f"{63.0:19.12E}" + new[6][42:]
    return new


@pytest.mark.parametrize("kept", range(1, 9))
def test_read_rinex_nav_leaves_out_a_record_cut_by_the_end_of_the_file(tmp_path, capsys, kept):
    # six of the eight lines read as a whole record with health 0 and accuracy index 0,
    # which the selection then prefers to the healthy record before it
    head, records = _nav_records(tmp_path)
    new = _newer_unhealthy(records[0])
    whole = [line for r in records for line in r]
    (tmp_path / "c.nav").write_text("\n".join(head + whole + new[:kept]) + "\n")
    ephs = read_rinex_nav(tmp_path / "c.nav")[0]
    err = capsys.readouterr().err
    newer = [e for e in ephs if e.toe == 28800.0 + 3600.0]
    if kept == 8:
        assert len(ephs) == 7 and not usable(newer[0]) and err == ""
    else:
        assert len(ephs) == 6 and not newer
        assert err.count("\n") == 1 and f"line {len(head) + len(whole) + 1}" in err


@pytest.mark.parametrize("missing", range(1, 8))
def test_read_rinex_nav_refuses_a_record_cut_short_inside_the_file(tmp_path, missing):
    head, records = _nav_records(tmp_path)
    body = records[0] + records[1][:missing] + records[2]
    (tmp_path / "d.nav").write_text("\n".join(head + body) + "\n")
    with pytest.raises(ValueError, match=f"line {len(head) + 8 + missing + 1}: .* cut short"):
        read_rinex_nav(tmp_path / "d.nav")


# (line of the record, columns kept): a line cut where a field ends, and inside a number
_LINE_CUTS = [(0, 61), (0, 50), (1, 61), (3, 61), (3, 73), (4, 30), (6, 61), (6, 79), (7, 15)]


@pytest.mark.parametrize("last", [False, True])
@pytest.mark.parametrize("line,kept", _LINE_CUTS)
def test_read_rinex_nav_leaves_out_a_record_with_a_line_cut_short(
    tmp_path, capsys, line, kept, last
):
    # the parser gives the numbers it finds to the fields in order: a fourth line without
    # its last number read as a healthy record with another rate of the node, another
    # group delay and week 0; a line cut inside a number cost the record without a word,
    # and the last line cut inside its number read as another transmission time
    head, records = _nav_records(tmp_path)
    cut = list(records[1])
    cut[line] = cut[line][:kept]
    body = records[0] + (records[2] + cut if last else cut + records[2])
    (tmp_path / "f.nav").write_text("\n".join(head + body) + "\n")
    assert [e.prn for e in read_rinex_nav(tmp_path / "f.nav")[0]] == [1, 3]
    start = 23 if line == 0 else 4
    first = start + 19 * ((kept - start) // 19) + 1
    at = len(head) + (16 if last else 8) + line + 1
    err = capsys.readouterr().err
    assert err.count("\n") == 1 and "G02" in err
    assert f"columns {first} to {first + 18} of line {at} " in err


@pytest.mark.parametrize("line,field", [(2, 0), (5, 1), (5, 3), (7, 0)])
def test_read_rinex_nav_leaves_out_a_record_with_a_blank_field(tmp_path, capsys, line, field):
    # every later number would move up by one field
    head, records = _nav_records(tmp_path)
    blank = list(records[1])
    a = 4 + 19 * field
    blank[line] = blank[line][:a] + " " * 19 + blank[line][a + 19 :]
    (tmp_path / "g.nav").write_text("\n".join(head + records[0] + blank + records[2]) + "\n")
    assert [e.prn for e in read_rinex_nav(tmp_path / "g.nav")[0]] == [1, 3]
    assert f"columns {a + 1} to {a + 19} of line {len(head) + 8 + line + 1} " in (
        capsys.readouterr().err
    )


@pytest.mark.parametrize("kept,whole", [(23, True), (30, False), (41, False), (42, True)])
def test_a_fit_interval_cut_inside_its_number_is_no_fit_interval(tmp_path, capsys, kept, whole):
    head, records = _nav_records(tmp_path)
    cut = records[1][:7] + [records[1][7][:kept]]
    (tmp_path / "h.nav").write_text("\n".join(head + records[0] + cut) + "\n")
    prns = [e.prn for e in read_rinex_nav(tmp_path / "h.nav")[0]]
    assert prns == ([1, 2] if whole else [1])
    assert capsys.readouterr().err.count("\n") == (0 if whole else 1)


def test_read_rinex_nav_leaves_out_a_galileo_record_with_a_line_cut_short(tmp_path, capsys):
    lines = GAL_NAV.splitlines()
    assert lines[2].startswith("E01") and lines[10].startswith("E01")
    lines[6] = lines[6][:61]  # the fifth line of the first Galileo record, a field short
    (tmp_path / "i.nav").write_text("\n".join(lines) + "\n")
    # the other Galileo record is an F/NAV one, which is not kept
    assert [sat_id(e) for e in read_rinex_nav(tmp_path / "i.nav")[0]] == ["G04"]
    assert "E01 has no number in columns 62 to 80 of line 7 " in capsys.readouterr().err


def test_read_rinex_nav_refuses_a_line_that_begins_no_record(tmp_path):
    head, records = _nav_records(tmp_path)
    (tmp_path / "e.nav").write_text("\n".join(head + records[0] + ["    1.0"] + records[1]) + "\n")
    with pytest.raises(ValueError, match=f"line {len(head) + 9}: not the first line"):
        read_rinex_nav(tmp_path / "e.nav")


def test_read_rinex_nav_frames_the_records_of_other_systems_by_their_own_lengths(tmp_path):
    # a GLONASS record has three lines after its first up to RINEX 3.04 and four from 3.05
    # on, an SBAS record three; a file may hold them between the GPS records
    head, records = _nav_records(tmp_path)
    orbit = "    " + " 1.000000000000E+00" * 4
    glonass = "R09 2021 12 26 08 15 00" + " 1.000000000000E-04" * 3
    sbas = "S23 2021 12 26 08 15 00" + " 1.000000000000E-04" * 3
    body = [*records[0], glonass, *[orbit] * 3, *records[1], glonass, *[orbit] * 4, sbas]
    body += [*[orbit] * 3, *[line for r in records[2:] for line in r]]
    (tmp_path / "m.nav").write_text("\n".join(head + body) + "\n")
    assert [e.prn for e in read_rinex_nav(tmp_path / "m.nav")[0]] == [1, 2, 3, 4, 5, 6]


NUMBERS, BLANKS = " 0.000000000000E+00" * 2, " " * 38


@pytest.mark.parametrize(
    "spares", [(NUMBERS, BLANKS), (NUMBERS, ""), (BLANKS, NUMBERS), (BLANKS, BLANKS)]
)
def test_read_rinex_nav_reads_a_gps_record_whatever_follows_its_fit_interval(tmp_path, spares):
    # the two spare fields that end a GPS record come as numbers, as blanks or not at all:
    # numbers in a satellite's first record and blanks in its second lost the second
    head, records = _nav_records(tmp_path)
    first, later = list(records[0]), list(records[0])
    later[0] = later[0][:15] + f"{int(later[0][15:17]) + 2:02d}" + later[0][17:]
    later[3] = later[3][:4] + f"{28800.0 + 7200.0:19.12E}" + later[3][23:]
    first[7], later[7] = first[7][:42] + spares[0], later[7][:42] + spares[1]
    (tmp_path / "s2.nav").write_text("\n".join(head + first + later) + "\n")
    ephs = read_rinex_nav(tmp_path / "s2.nav")[0]
    assert sorted((e.prn, e.toe) for e in ephs) == [(1, 28800.0), (1, 36000.0)]


@pytest.mark.parametrize(
    "comments",
    [
        ["END OF HEADER below"],
        ["END OF HEADER below", "G04 2021 12 26 00 00 00"],
        ["END OF HEADER", "C01 2021 12 26 00 00 00"],
    ],
)
def test_read_rinex_nav_reads_no_header_end_and_no_record_out_of_comments(tmp_path, comments):
    # the two together cost the first record after the header
    head, records = _nav_records(tmp_path)
    free = [f"{text:<60s}COMMENT" for text in comments]
    body = [line for r in records for line in r]
    (tmp_path / "c2.nav").write_text("\n".join([head[0], *free, *head[1:], *body]) + "\n")
    assert [e.prn for e in read_rinex_nav(tmp_path / "c2.nav")[0]] == [1, 2, 3, 4, 5, 6]


@pytest.mark.parametrize("end", [None, "END OF HEADER", " " * 59 + "END OF HEADER"])
def test_read_rinex_nav_refuses_a_header_without_its_end_record(tmp_path, end):
    # the label is in columns 61 to 80; without it the file read as no records and a model
    head, records = _nav_records(tmp_path)
    lines = head[:-1] + ([] if end is None else [end]) + [line for r in records for line in r]
    (tmp_path / "t.nav").write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="no END OF HEADER record"):
        read_rinex_nav(tmp_path / "t.nav")


@pytest.mark.parametrize("version", ["2.11", "4.00", "4.02", "", "3.x5", "nan"])
def test_read_rinex_nav_refuses_a_version_other_than_3(tmp_path, version):
    head, records = _nav_records(tmp_path)
    head[0] = f"{version:>9s}" + head[0][9:]
    (tmp_path / "v.nav").write_text("\n".join(head + [x for r in records for x in r]) + "\n")
    with pytest.raises(ValueError, match="a RINEX 3 navigation file is required"):
        read_rinex_nav(tmp_path / "v.nav")


@pytest.mark.parametrize("first_tail", ["", " " * 19, " " * 57, " " * 19 + f"{0.0:19.12E}" * 2])
def test_read_rinex_nav_reads_a_fit_interval_after_a_record_without_one(tmp_path, first_tail):
    # a fit interval that is not known is zero or blank (RINEX 3.05, table A6): a
    # satellite's first record without the field cost the later ones theirs, and one
    # with numbers in the two spare fields after the blank was lost itself
    head, records = _nav_records(tmp_path)
    first, later = list(records[0]), list(records[0])
    later[0] = later[0][:15] + f"{int(later[0][15:17]) + 2:02d}" + later[0][17:]
    later[3] = later[3][:4] + f"{28800.0 + 7200.0:19.12E}" + later[3][23:]
    first[7], later[7] = first[7][:23] + first_tail, later[7][:23] + f"{6.0:19.12E}"
    (tmp_path / "f.nav").write_text("\n".join(head + first + later) + "\n")
    ephs = read_rinex_nav(tmp_path / "f.nav")[0]
    assert sorted((e.toe, e.fit) for e in ephs) == [(28800.0, 0), (36000.0, 1)]


def test_read_rinex_nav_refuses_a_file_that_is_no_navigation_file(tmp_path):
    write_rinex_obs(tmp_path / "s.obs", [])
    with pytest.raises(ValueError, match="not a RINEX navigation file"):
        read_rinex_nav(tmp_path / "s.obs")
    (tmp_path / "empty.nav").write_text("")
    with pytest.raises(ValueError, match="a RINEX 3 navigation file is required"):
        read_rinex_nav(tmp_path / "empty.nav")


@pytest.mark.parametrize("health", [" 9.999999999999e-01", " 1.000000000000e+00"])
def test_read_rinex_nav_takes_a_bit_field_as_the_nearest_integer(tmp_path, health):
    # RINEX 3.05, 6.9; cut off instead, a health of nearly 1 read as healthy
    lines = GAL_NAV.split("\n")
    assert lines[2].startswith("E01") and lines[8][23:42] == " 0.000000000000e+00"
    lines[8] = lines[8][:23] + health + lines[8][42:]
    (tmp_path / "h.nav").write_text("\n".join(lines))
    e = next(e for e in read_rinex_nav(tmp_path / "h.nav")[0] if e.system == "E")
    assert e.health == 1 and not usable(e)


@pytest.mark.parametrize(
    "name, line, field", [("iode", 1, 0), ("code_l2", 5, 1), ("l2p", 5, 3), ("health", 6, 1), ("iodc", 6, 3)]
)  # fmt: skip
def test_read_rinex_nav_takes_a_gps_bit_field_as_the_nearest_integer(tmp_path, name, line, field):
    head, records = _nav_records(tmp_path)
    record, at = list(records[0]), 4 + 19 * field
    record[line] = record[line][:at] + " 9.999999999999E-01" + record[line][at + 19 :]
    (tmp_path / "h.nav").write_text("\n".join(head + record) + "\n")
    [e] = read_rinex_nav(tmp_path / "h.nav")[0]
    assert getattr(e, name) == 1


@pytest.mark.parametrize(
    "field, message",
    [
        ("1_0D-09", "malformed IONOSPHERIC CORR record"),
        ("nan", "malformed IONOSPHERIC CORR record"),
        ("inf", "malformed IONOSPHERIC CORR record"),
        ("1.0D+200", "IONOSPHERIC CORR value beyond what GPS sends"),
        ("1.1946D-07", "IONOSPHERIC CORR value beyond what GPS sends"),
    ],
)
def test_read_rinex_nav_refuses_a_klobuchar_value_no_satellite_sends(tmp_path, field, message):
    # float() takes 1_0 for 10, and the first of these values overflowed the solver's weights
    first, rest = GAL_NAV.split("\n", 1)
    record = GPSA.replace("1.1176D-08", f"{field:>10s}")
    (tmp_path / "k.nav").write_text(first + "\n" + record + rest)
    with pytest.raises(ValueError, match=f"line 2: {message}"):
        read_rinex_nav(tmp_path / "k.nav")


def test_read_rinex_nav_takes_the_largest_klobuchar_values_a_satellite_sends(tmp_path):
    # -128 and 127 at each scale factor, as a file rounds them
    alpha = (-1.1921e-07, 9.4622e-07, -7.6294e-06, 7.5698e-06)
    beta = (-2.6214e05, 2.0808e06, -8.3886e06, 8.3231e06)
    records = "".join(
        name + "".join(f"{v:12.4E}".replace("E", "D") for v in values).ljust(55) + "IONOSPHERIC CORR\n"
        for name, values in (("GPSA ", alpha), ("GPSB ", beta))
    )
    first, rest = GAL_NAV.split("\n", 1)
    (tmp_path / "k.nav").write_text(first + "\n" + records + rest)
    assert read_rinex_nav(tmp_path / "k.nav")[1] == Ionosphere(alpha, beta)


@pytest.mark.parametrize(
    "fit, iodc, hours",
    [
        (0, 917, 4), (1, 100, 6), (1, 239, 6), (1, 240, 8), (1, 247, 8), (1, 248, 14),
        (1, 255, 14), (1, 496, 14), (1, 497, 26), (1, 503, 26), (1, 504, 6), (1, 1021, 26),
        (1, 1023, 26),
    ],
)  # fmt: skip
def test_write_rinex_nav_gives_the_fit_interval_of_the_issue(tmp_path, fit, iodc, hours):
    # IS-GPS-200N, table 20-XII: with the flag set the issue of data, clock tells 6, 8, 14
    # and 26 hours apart
    eph = ephemeris(fit=fit, iodc=iodc, iode=iodc & 0xFF)
    write_rinex_nav(tmp_path / "f.nav", [eph], {eph.prn: TOW})
    last = (tmp_path / "f.nav").read_text().splitlines()[-1]
    assert float(last[23:42]) == hours
    assert read_rinex_nav(tmp_path / "f.nav")[0][0].fit == fit


def test_write_rinex_nav_lays_a_record_out_as_table_a6_has_it(tmp_path):
    # eight lines of 80 columns: the satellite and its epoch in 23, then fields of 19
    eph = replace(constellation()[0], fit=1, iodc=497, iode=497 & 0xFF)
    write_rinex_nav(tmp_path / "r.nav", [eph], [TOW])
    lines = (tmp_path / "r.nav").read_text().split("END OF HEADER\n")[1].splitlines()
    rows = [
        (eph.af0, eph.af1, eph.af2),
        (eph.iode, eph.crs, eph.delta_n, eph.m0),
        (eph.cuc, eph.e, eph.cus, eph.sqrt_a),
        (eph.toe, eph.cic, eph.omega0, eph.cis),
        (eph.i0, eph.crc, eph.omega, eph.omega_dot),
        (eph.idot, eph.code_l2, 2190, eph.l2p),
        (ura_metres(eph.ura), eph.health, eph.tgd, eph.iodc),
        (TOW, 26.0, 0.0, 0.0),
    ]
    assert len(lines) == 8 and lines[0][:23] == f"G{eph.prn:02d} 2021 12 26 08 00 00"
    assert all(line[:4] == "    " for line in lines[1:])
    for line, start, row in zip(lines, [23] + [4] * 7, rows, strict=True):
        assert len(line) == start + 19 * len(row) == 80
        fields = [line[start + 19 * k : start + 19 * (k + 1)] for k in range(len(row))]
        assert all(re.fullmatch(r"[ -]\d\.\d{12}E[+-]\d\d", f) for f in fields), line
        assert [float(f) for f in fields] == [pytest.approx(v, rel=1e-12) for v in row]


def test_write_rinex_nav_writes_one_exponent_letter(tmp_path):
    # RINEX 3.05, 6.8: a file uses one
    ephs = constellation()
    write_rinex_nav(tmp_path / "n.nav", ephs, {e.prn: TOW for e in ephs}, IONO)
    text = (tmp_path / "n.nav").read_text()
    assert "E-0" in text and not re.search(r"\dD[+-]\d", text)
    assert read_rinex_nav(tmp_path / "n.nav")[1] == IONO


def test_a_navigation_file_with_two_data_sets_serves_both_sides_of_the_change(tmp_path):
    # the later set alone is out of reach of an epoch before it took over
    old = replace(ephemeris(), iodc=10, iode=10, toe=28800.0, toc=28800.0)
    new = replace(old, iodc=11, iode=11, toe=36000.0, toc=36000.0)
    write_rinex_nav(tmp_path / "one.nav", [new], [28800.0])
    write_rinex_nav(tmp_path / "two.nav", [old, new], [28740.0, 28800.0])
    one, two = (read_rinex_nav(tmp_path / name)[0] for name in ("one.nav", "two.nav"))
    assert select_ephemeris(one, old.prn, 28770.0) is None
    assert select_ephemeris(two, old.prn, 28770.0).iode == 10
    assert select_ephemeris(two, old.prn, 36000.0 - 3000.0).iode == 11
    with pytest.raises(ValueError):
        write_rinex_nav(tmp_path / "bad.nav", [old, new], [28740.0])
