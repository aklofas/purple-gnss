import gzip
import re
from datetime import datetime, timedelta
from math import nan

import numpy as np
import pytest

from pyrx.observations import Epoch, Observation, Observations, from_epoch, to_epoch
from pyrx.rinex import (
    observation_lines,
    read_rinex_header,
    read_rinex_obs,
    read_rinex_observations,
    signal_strength_unit,
    write_rinex_obs,
    write_rinex_observations,
)
from pyrx.signals import signal_frequency, wavelength

HEADER = """\
     3.04           OBSERVATION DATA    M                   RINEX VERSION / TYPE
TEST                                                        MARKER NAME
                    SEPT POLARX5TR      5.4.0               REC # / TYPE / VERS
                    TRM59800.00     NONE                    ANT # / TYPE
  4628684.7755   119996.7157  4372109.7032                  APPROX POSITION XYZ
        0.4410        0.0000        0.0000                  ANTENNA: DELTA H/E/N
G    8 C1C L1C D1C S1C C2W L2W D2W S2W                      SYS / # / OBS TYPES
E    4 C1C L1C C5Q L5Q                                      SYS / # / OBS TYPES
  2021    12    26     0     0    0.0000000     GPS         TIME OF FIRST OBS
                                                            END OF HEADER
"""


def _rec(sat, *fields):
    """One observation record: each field is a value or (value, lli); None leaves it blank."""
    out = sat
    for f in fields:
        v, lli = f if isinstance(f, tuple) else (f, 0)
        out += " " * 16 if v is None else f"{v:14.3f}{lli or ' '} "
    return out.rstrip() + "\n"


RINEX = (
    HEADER
    + "> 2021 12 26 00 00  0.0000000  0  3\n"
    + _rec(
        "G04",
        22235454.255,
        (-116848778.204, 1),
        421.142,
        43.3,
        22235459.1,
        (-91052200.5, 2),
        -328.1,
        30.0,
    )
    + _rec("G16", 20653742.563, 108536284.235, -698.28, 46.9)
    + _rec("E11", 24000000.0, 126000000.0, 24000001.0, 94000000.0)
    + "> 2021 12 26 00 00 30.0000000  0  1\n"
    + _rec("G04", 22235373.83, -116848357.26, 420.9, 43.2, 22235378.7, -91051872.5, -327.9, 30.1)
)


def test_signal_frequency_and_wavelength():
    assert signal_frequency("G2W") == 1227.60e6 and signal_frequency("E5Q") == 1176.45e6
    assert wavelength("G1C") == pytest.approx(0.190293672798, rel=1e-9)
    with pytest.raises(KeyError):
        signal_frequency("G6X")


def test_read_rinex_observations_two_bands(tmp_path):
    (tmp_path / "t.obs").write_text(RINEX)
    a, b = read_rinex_observations(tmp_path / "t.obs", ("G1C", "G2W", "E1C", "E5Q"))
    assert (a.week, a.tow, a.sats) == (2190, 0.0, ("E11", "G04", "G16"))
    assert a.signals == ("G1C", "G2W", "E1C", "E5Q")
    g04 = a.sats.index("G04")
    assert a.pseudorange[g04, 0] == 22235454.255 and a.carrier_phase[g04, 1] == -91052200.5
    assert a.lli[g04, 0] == 1 and a.lli[g04, 1] == 2 and a.lli[a.sats.index("G16"), 0] == 0
    e11 = a.sats.index("E11")
    assert a.pseudorange[e11, 2] == 24000000.0 and np.isnan(a.pseudorange[e11, 0])
    assert np.isnan(a.pseudorange[a.sats.index("G16"), 1])  # no L2 on G16
    assert b.tow == 30.0 and b.sats == ("G04",)


def test_read_rinex_observations_missing_signal_is_nan(tmp_path):
    (tmp_path / "t.obs").write_text(RINEX)
    [a, _] = read_rinex_observations(tmp_path / "t.obs", ("G1C", "G5Q"))
    assert a.signals == ("G1C", "G5Q") and np.all(np.isnan(a.pseudorange[:, 1]))
    assert a.sats == ("G04", "G16")  # no Galileo signal requested, so E11 is not read
    assert a.lli.dtype.kind == "i" and a.lli[:, 1].tolist() == [0, 0]


def test_to_epoch(tmp_path):
    (tmp_path / "t.obs").write_text(RINEX)
    [a, _] = read_rinex_observations(tmp_path / "t.obs", ("G1C", "E1C"))
    ep = to_epoch(a)
    assert (ep.week, ep.tow, [o.prn for o in ep.obs]) == (2190, 0.0, [4, 16])
    assert ep.obs[0].pseudorange == 22235454.255 and ep.obs[0].doppler == 421.142


def test_from_epoch_keeps_the_rows_and_their_order():
    rows = [Observation(16, 2.1e7, -3.5, 420.0, 44.0, 1), Observation(4, 2.2e7, nan, -80.0, 39.5)]
    obs = from_epoch(Epoch(2190, 12.0, rows))
    assert (obs.week, obs.tow, obs.sats, obs.signals) == (2190, 12.0, ("G16", "G04"), ("G1C",))
    assert obs.pseudorange.shape == (2, 1) and obs.lli.tolist() == [[1], [0]]
    assert obs.carrier_phase[0, 0] == -3.5 and np.isnan(obs.carrier_phase[1, 0])
    assert to_epoch(obs).obs[1] == rows[0]  # to_epoch sorts by PRN
    empty = from_epoch(Epoch(2190, 12.0, []))
    assert empty.sats == () and empty.pseudorange.shape == (0, 1)


def test_read_rinex_header(tmp_path):
    (tmp_path / "t.obs").write_text(RINEX)
    h = read_rinex_header(tmp_path / "t.obs")
    assert h.marker == "TEST" and h.antenna == "TRM59800.00     NONE"
    assert h.receiver.startswith("SEPT POLARX5TR")
    np.testing.assert_array_equal(h.position, [4628684.7755, 119996.7157, 4372109.7032])
    np.testing.assert_array_equal(h.delta_enu, [0.0, 0.0, 0.441])


def _with_record(tmp_path, label, fields):
    """The fixture file with the 60 columns before `label` replaced by `fields`."""
    lines = RINEX.splitlines(keepends=True)
    [i] = [n for n, line in enumerate(lines) if line[60:].strip() == label]
    lines[i] = f"{fields:<60s}{label}\n"
    (tmp_path / "t.obs").write_text("".join(lines))
    return tmp_path / "t.obs"


@pytest.mark.parametrize("label", ["APPROX POSITION XYZ", "ANTENNA: DELTA H/E/N"])
def test_a_blank_header_record_reads_as_absent(tmp_path, label):
    # a blank position is how a file of a moving receiver says it has none
    h = read_rinex_header(_with_record(tmp_path, label, ""))
    position_blank = label == "APPROX POSITION XYZ"
    blank, kept = (h.position, h.delta_enu) if position_blank else (h.delta_enu, h.position)
    np.testing.assert_array_equal(blank, [0.0, 0.0, 0.0])
    assert np.any(kept != 0.0)


def test_header_numbers_filling_their_fields_are_read_by_column(tmp_path):
    # three F14.4 fields with no blank between them
    record = "-12345678.9012-23456789.0123-34567890.1234"
    h = read_rinex_header(_with_record(tmp_path, "APPROX POSITION XYZ", record))
    np.testing.assert_array_equal(h.position, [-12345678.9012, -23456789.0123, -34567890.1234])


@pytest.mark.parametrize(
    "fields,values",
    [
        ("  4628684.7755   119996.7157", [4628684.7755, 119996.7157, 0.0]),
        ("        0.4410", [0.441, 0.0, 0.0]),
        ("                             -0.0830", [0.0, 0.0, -0.083]),
    ],
)
@pytest.mark.parametrize("label", ["APPROX POSITION XYZ", "ANTENNA: DELTA H/E/N"])
def test_a_blank_field_of_a_header_record_reads_as_zero(tmp_path, label, fields, values):
    # an item that is not known may be left blank (RINEX 3.05, 6.5), and RTKLIB reads each
    # field on its own: a height alone is an antenna offset
    h = read_rinex_header(_with_record(tmp_path, label, fields))
    got = h.position if label == "APPROX POSITION XYZ" else h.delta_enu[[2, 0, 1]]
    np.testing.assert_array_equal(got, values)


@pytest.mark.parametrize(
    "fields", ["  4628684.7755     x.xxxx     4372109.7032", "1.0 2.0", "  4628684.7755   n/a"]
)
def test_a_malformed_header_record_is_refused(tmp_path, fields):
    with pytest.raises(ValueError, match="malformed APPROX POSITION XYZ"):
        read_rinex_header(_with_record(tmp_path, "APPROX POSITION XYZ", fields))


def test_write_rinex_observations_round_trip(tmp_path):
    (tmp_path / "t.obs").write_text(RINEX)
    signals = ("G1C", "G2W", "E1C", "E5Q")
    epochs = read_rinex_observations(tmp_path / "t.obs", signals)
    write_rinex_observations(tmp_path / "w.obs", epochs, "TEST")
    text = (tmp_path / "w.obs").read_text()
    assert "G    8 C1C L1C D1C S1C C2W L2W D2W S2W" in text and "E    8 C1C L1C D1C S1C C5Q" in text
    assert "nan" not in text
    back = read_rinex_observations(tmp_path / "w.obs", signals)
    assert [b.tow for b in back] == [0.0, 30.0]
    for b, e in zip(back, epochs, strict=True):  # every value of both epochs
        assert b.sats == e.sats
        for name in ("pseudorange", "carrier_phase", "doppler", "cn0"):
            np.testing.assert_allclose(getattr(b, name), getattr(e, name), atol=5e-4, rtol=0)
        np.testing.assert_array_equal(b.lli, e.lli)


def test_read_rinex_observations_skips_event_records(tmp_path):
    event = (
        ">                              4  1\n"
        "antenna moved                                               COMMENT\n"
    )
    (tmp_path / "e.obs").write_text(HEADER + event + RINEX[len(HEADER) :])
    epochs = read_rinex_observations(tmp_path / "e.obs", ("G1C",))
    assert [e.tow for e in epochs] == [0.0, 30.0] and epochs[0].sats == ("G04", "G16")


def _event(flag, *records):
    return f">                              {flag}{len(records):3d}\n" + "".join(records)


def _header_record(label):
    [line] = [x for x in HEADER.splitlines(keepends=True) if x[60:].strip() == label]
    return line


CHANGED = {
    "MARKER NAME": "OTHER",
    "APPROX POSITION XYZ": "  4628684.7755   119996.7157  4372110.7032",
    "ANTENNA: DELTA H/E/N": "        0.7410        0.0000        0.0000",
}


@pytest.mark.parametrize("label", list(CHANGED))
def test_reader_refuses_an_event_that_changes_the_station(tmp_path, label):
    # the readers and the commands hold one marker, position and antenna offset for a file:
    # an event that states another one is refused, one that repeats the header's is not
    body = RINEX[len(HEADER) :]
    second = body.rindex(">")
    same = _header_record(label)
    epochs = read_rinex_observations(
        _with_body(tmp_path, body[:second] + _event(4, same) + body[second:]), ("G1C",)
    )
    assert [e.tow for e in epochs] == [0.0, 30.0]
    other = CHANGED[label].ljust(60) + label + "\n"
    with pytest.raises(ValueError, match=f"line 17: {label} changes inside the file"):
        read_rinex_observations(
            _with_body(tmp_path, body[:second] + _event(4, same, other) + body[second:]), ("G1C",)
        )


def test_reader_refuses_a_new_site_and_skips_the_other_events(tmp_path):
    body = RINEX[len(HEADER) :]
    second = body.rindex(">")
    comment = "note".ljust(60) + "COMMENT\n"
    with pytest.raises(ValueError, match="line 15: a new site occupation"):
        site = _event(3, _header_record("MARKER NAME"))
        read_rinex_observations(
            _with_body(tmp_path, body[:second] + site + body[second:]), ("G1C",)
        )
    # start of antenna movement, an external event, slip records: skipped
    slips = _event(6, _rec("G04", None, 1.0))
    for event in (_event(2), _event(2, comment), _event(5, comment), slips):
        epochs = read_rinex_observations(
            _with_body(tmp_path, body[:second] + event + body[second:]), ("G1C",)
        )
        assert [e.tow for e in epochs] == [0.0, 30.0]
        np.testing.assert_array_equal(epochs[1].lli, [[0]])


def test_a_lost_lock_before_the_window_is_carried_onto_the_first_phase_inside(tmp_path):
    # RTKLIB hands a loss-of-lock bit 0 of the epochs a time window screens out to the
    # satellite's next epoch read (saveslips, restslips); here it waits for the first phase
    # of that satellite and signal inside the window. The half-cycle bit is not carried
    def epoch(sec, *records):
        return f"> 2021 12 26 00 00 {sec:2d}.0000000  0{len(records):3d}\n" + "".join(records)

    body = (
        epoch(0, _rec("G04", 2.2e7, (1.1e8, 3), 1.0, 40.0, 2.2e7, (9.0e7, 2), 1.0, 30.0))
        + epoch(10, _rec("G04", 2.2e7, 1.1e8, 1.0, 40.0, 2.2e7, (9.0e7, 1), 1.0, 30.0))
        + epoch(10, _rec("G16", 2.0e7, (1.0e8, 1), 1.0, 40.0))
        + epoch(20, _rec("G04", 2.2e7, None, 1.0, 40.0, 2.2e7, 9.0e7, 1.0, 30.0))
        + epoch(30, _rec("G04", 2.2e7, 1.1e8, 1.0, 40.0), _rec("G16", 2.0e7, 1.0e8, 1.0, 40.0))
        + epoch(40, _rec("G04", 2.2e7, 1.1e8, 1.0, 40.0), _rec("G16", 2.0e7, 1.0e8, 1.0, 40.0))
    )
    path = _with_body(tmp_path, body)
    t0 = datetime(2021, 12, 26, 0, 0, 20)
    inside = read_rinex_observations(path, ("G1C", "G2W"), (t0, t0 + timedelta(seconds=20)))
    assert [e.tow for e in inside] == [20.0, 30.0, 40.0]
    assert inside[0].sats == ("G04",) and inside[0].lli.tolist() == [[0, 1]]  # L2 at once
    assert inside[1].sats == ("G04", "G16")
    assert inside[1].lli.tolist() == [[1, 0], [1, 0]]  # L1 at its first phase, 10 s later
    assert inside[2].lli.tolist() == [[0, 0], [0, 0]]
    whole = read_rinex_observations(path, ("G1C", "G2W"))
    assert [e.lli.tolist() for e in whole[2:]] == [[[0, 0]], [[0, 0], [0, 0]], [[0, 0], [0, 0]]]
    # the bounds are exact and include both ends
    ends = read_rinex_observations(path, ("G1C",), (t0, t0 + timedelta(seconds=10)))
    assert [e.tow for e in ends] == [20.0, 30.0]


def _single_point_cases():
    body = RINEX[len(HEADER) :]
    second = body.rindex(">")
    first, rest = HEADER.split("\n", 1)
    event = _event(4, "antenna checked".ljust(60) + "COMMENT\n")
    comment = "the header ends at END OF HEADER below".ljust(60) + "COMMENT\n"
    return {
        "blank-time event": HEADER + body[:second] + event + body[second:],
        "header comment": first + "\n" + comment + rest + body,
        "RINEX 4": RINEX.replace("     3.04", "     4.02", 1),
        "out of order": HEADER + body[second:] + body[:second],
        "cut in its last record": RINEX + "> 2021 12 26 00 01  0.0000000  0  1\nG04  2223",
    }


@pytest.mark.parametrize("case", list(_single_point_cases()))
def test_the_single_point_reader_is_the_observation_reader(tmp_path, case):
    # the parser it once used stopped at an event with a blank time, raised KeyError on a
    # header comment that mentions END OF HEADER and IndexError on a file cut in its last
    # record, refused RINEX 4 and kept the file's order
    (tmp_path / "t.obs").write_text(_single_point_cases()[case])
    epochs = read_rinex_obs(tmp_path / "t.obs")
    assert [(e.tow, [o.prn for o in e.obs]) for e in epochs] == [(0.0, [4, 16]), (30.0, [4])]
    assert epochs[0].obs[0].lli == 1 and epochs[0].obs[1].lli == 0


def test_the_single_point_reader_refuses_what_the_observation_reader_refuses(tmp_path):
    (tmp_path / "t.obs").write_text(RINEX.replace("0.0000000  0  3", "0.0000000  0  2", 1))
    with pytest.raises(ValueError, match="line 14: a record outside an epoch"):
        read_rinex_obs(tmp_path / "t.obs")


END_OF_HEADER = "".ljust(60) + "END OF HEADER\n"
SCALE_FACTOR = "G   10  1 L1C".ljust(60) + "SYS / SCALE FACTOR\n"


@pytest.mark.parametrize(
    "change, message",
    [
        (("     3.04", "     2.11"), "a RINEX 3 or 4 observation file is required"),
        (("OBSERVATION DATA", "N: GNSS NAV DATA"), "not a RINEX observation file"),
        (("0.0000000     GPS", "0.0000000     GLO"), "time system GLO not supported"),
        ((END_OF_HEADER, SCALE_FACTOR + END_OF_HEADER), "a scale factor other than 1"),
        (("     3.04", "      nan"), "a RINEX 3 or 4 observation file is required"),
        (("     3.04", "      inf"), "a RINEX 3 or 4 observation file is required"),
        (("     3.04", "     9.00"), "a RINEX 3 or 4 observation file is required"),
        ((END_OF_HEADER, "".ljust(60) + "COMMENT\n"), "no END OF HEADER record"),
    ],
)
def test_readers_reject_profiles_they_do_not_implement(tmp_path, change, message):
    (tmp_path / "t.obs").write_text(RINEX.replace(*change, 1))
    with pytest.raises(ValueError, match=message):
        read_rinex_observations(tmp_path / "t.obs", ("G1C",))
    with pytest.raises(ValueError, match=message):
        read_rinex_obs(tmp_path / "t.obs")


def test_reader_and_writer_reject_a_system_they_do_not_handle(tmp_path):
    (tmp_path / "t.obs").write_text(RINEX)
    with pytest.raises(ValueError, match="R1C"):
        read_rinex_observations(tmp_path / "t.obs", ("G1C", "R1C"))
    a = np.array([[22235454.255]])
    glonass = Observations(2190, 0.0, ("R04",), ("R1C",), a, a, a, a, np.zeros((1, 1), dtype=int))
    with pytest.raises(ValueError, match="R"):
        write_rinex_observations(tmp_path / "w.obs", [glonass])


def test_reader_rejects_an_in_file_change_of_observation_types(tmp_path):
    event = (
        ">                              4  1\n"
        + "G    8 L1C C1C D1C S1C C2W L2W D2W S2W".ljust(60)
        + "SYS / # / OBS TYPES\n"
    )
    (tmp_path / "e.obs").write_text(HEADER + event + RINEX[len(HEADER) :])
    with pytest.raises(ValueError, match="observation types"):
        read_rinex_observations(tmp_path / "e.obs", ("G1C",))


def test_an_epoch_after_a_power_failure_is_read_as_any_other(tmp_path):
    # epoch flag 1: RTKLIB reads the epoch and leaves the slips to the indicators on its
    # phases, and so does this reader. The values and the indicators are those of flag 0:
    # the epoch's own indicators, here 1 and 3, are neither cleared nor added to
    record = _rec("G04", 2.2e7, (-1.1e8, 2), 420.9, 43.2, 2.2e7, (-9.1e7, 3), -327.9, 30.1)
    body = RINEX[len(HEADER) : RINEX.rindex(">")] + "> 2021 12 26 00 00 30.0000000  0  1\n" + record
    plain = read_rinex_observations(_with_body(tmp_path, body), ("G1C", "G2W"))
    flagged = body.replace("30.0000000  0  1", "30.0000000  1  1")
    assert flagged != body
    after = read_rinex_observations(_with_body(tmp_path, flagged), ("G1C", "G2W"))
    assert [e.tow for e in after] == [0.0, 30.0]
    for a, b in zip(after, plain, strict=True):
        np.testing.assert_array_equal(a.carrier_phase, b.carrier_phase)
        np.testing.assert_array_equal(a.lli, b.lli)
    assert after[1].lli.tolist() == [[2, 3]]  # one without bit 0: none is added


def _with_body(tmp_path, body):
    (tmp_path / "b.obs").write_text(HEADER + body)
    return tmp_path / "b.obs"


def test_reader_rejects_a_scale_factor_given_inside_the_file(tmp_path):
    # the header records an event may carry are checked as the header's own are: values
    # after a factor of 10 would be read ten times too large
    glonass = "R   10  1 L1C".ljust(60) + "SYS / SCALE FACTOR\n"  # not a system that is read
    galileo = SCALE_FACTOR.replace("G   10", "E  100")
    one = SCALE_FACTOR.replace("G   10", "E    1")  # says what the reader assumes
    cases = ((SCALE_FACTOR, True), (galileo, True), (glonass, False), (one, False))
    for record, refused in cases:
        event = ">                              4  1\n" + record
        (tmp_path / "e.obs").write_text(HEADER + event + RINEX[len(HEADER) :])
        if refused:
            with pytest.raises(ValueError, match="scale factor"):
                read_rinex_observations(tmp_path / "e.obs", ("G1C",))
        else:
            assert len(read_rinex_observations(tmp_path / "e.obs", ("G1C",))) == 2


def test_reader_accepts_galileo_time_and_rinex_4(tmp_path):
    text = RINEX.replace("     3.04", "     4.02", 1).replace("     GPS", "     GAL", 1)
    (tmp_path / "t.obs").write_text(text)
    assert [e.tow for e in read_rinex_observations(tmp_path / "t.obs", ("G1C",))] == [0.0, 30.0]


def test_reader_sorts_merges_and_normalises_epochs(tmp_path):
    # epochs out of order; the first repeated with one satellite repeated (its first record
    # wins) and one added; a satellite written as 'G 4'; a final epoch missing a record
    body = (
        "> 2021 12 26 00 00 30.0000000  0  1\n"
        + _rec("G04", 22235373.83, -116848357.26, 420.9, 43.2)
        + "> 2021 12 26 00 00  0.0000000  0  2\n"
        + _rec("G 4", 22235454.255, -116848778.204, 421.142, 43.3)
        + _rec("G16", 20653742.563, 108536284.235, -698.28, 46.9)
        + "> 2021 12 26 00 00  0.0000000  0  2\n"
        + _rec("G04", 1.0, 2.0, 3.0, 4.0)
        + _rec("G25", 23000000.0, 120000000.0, 100.0, 40.0)
        + "> 2021 12 26 00 01  0.0000000  0  2\n"
        + _rec("G04", 22235293.4, -116847936.3, 420.7, 43.1)
    )
    (tmp_path / "t.obs").write_text(HEADER + body)
    a, b = read_rinex_observations(tmp_path / "t.obs", ("G1C",))
    assert (a.tow, a.sats) == (0.0, ("G04", "G16", "G25")) and (b.tow, b.sats) == (30.0, ("G04",))
    assert a.pseudorange[0, 0] == 22235454.255 and a.pseudorange[2, 0] == 23000000.0


def test_reader_drops_a_final_record_cut_inside_a_field(tmp_path):
    body = RINEX[len(HEADER) :]
    (tmp_path / "t.obs").write_text(HEADER + body[: body.rindex("G04") + 12])
    [a] = read_rinex_observations(tmp_path / "t.obs", ("G1C",))
    assert a.tow == 0.0


def test_reader_drops_a_final_epoch_short_of_records(tmp_path):
    body = RINEX[len(HEADER) :].replace("0.0000000  0  1", "0.0000000  0  2", 1)
    (tmp_path / "t.obs").write_text(HEADER + body + "\n")  # a blank line is not a record
    [a] = read_rinex_observations(tmp_path / "t.obs", ("G1C",))
    assert a.tow == 0.0


def test_reader_refuses_an_epoch_damaged_inside_the_file(tmp_path):
    # a file may end inside its last epoch; an epoch whose count runs past the next epoch's
    # line, or a record cut inside a field with another record after it, is damage, and
    # once read as an early end of the file (the later epochs gone without a word) and as a
    # shortened value
    body = RINEX[len(HEADER) :]
    (tmp_path / "t.obs").write_text(HEADER + body.replace("0.0000000  0  3", "0.0000000  0 99", 1))
    with pytest.raises(ValueError, match="truncated observation record"):
        read_rinex_observations(tmp_path / "t.obs", ("G1C",))
    start = body.index("G04")
    cut = body[: start + 10] + body[body.index("\n", start) :]  # 2223545 of 22235454.255
    (tmp_path / "t.obs").write_text(HEADER + cut)
    with pytest.raises(ValueError, match="truncated observation record"):
        read_rinex_observations(tmp_path / "t.obs", ("G1C",))
    # in the last epoch too, when a record follows the cut one: a last epoch of two records
    # with the first cut inside its first field
    last = body.rindex(">")
    two = body[:last] + "> 2021 12 26 00 00 30.0000000  0  2\nG04  2223537\n" + _rec("G16", 2.0e7, 1.0e8)
    (tmp_path / "t.obs").write_text(HEADER + two)
    with pytest.raises(ValueError, match="truncated observation record"):
        read_rinex_observations(tmp_path / "t.obs", ("G1C",))
    # a count that takes the file's last line, an epoch line, for its last record
    four = body[: body.index("\n", last)].replace("0.0000000  0  3", "0.0000000  0  4", 1)
    (tmp_path / "t.obs").write_text(HEADER + four)
    with pytest.raises(ValueError, match="line 15: truncated observation record"):
        read_rinex_observations(tmp_path / "t.obs", ("G1C",))


def test_reader_ignores_a_scale_factor_of_a_system_it_does_not_read(tmp_path):
    glonass = "R   10  1 L1C".ljust(60) + "SYS / SCALE FACTOR\n"
    (tmp_path / "t.obs").write_text(RINEX.replace(END_OF_HEADER, glonass + END_OF_HEADER, 1))
    assert len(read_rinex_observations(tmp_path / "t.obs", ("G1C",))) == 2


def test_reader_ignores_blank_lines_after_a_file_cut_in_its_last_epoch(tmp_path):
    # the file ends inside its last epoch whether or not blank lines follow the cut
    body = RINEX[len(HEADER) :]
    cut = body[: body.rindex("G04") + 12]
    short = body.replace("0.0000000  0  1", "0.0000000  0  2", 1)
    for text in (cut + "\n\n", cut + "\n \n\n", short + "\n\n"):
        [a] = read_rinex_observations(_with_body(tmp_path, text), ("G1C",))
        assert a.tow == 0.0


@pytest.mark.parametrize(
    "factor, refused",
    [
        ("   1", False),
        ("0001", False),
        ("    ", False),
        ("  10", True),
        ("0010", True),
        ("  1x", True),
    ],
)
def test_a_scale_factor_is_compared_as_a_number(tmp_path, factor, refused):
    record = f"G {factor}  1 L1C".ljust(60) + "SYS / SCALE FACTOR\n"
    in_header = RINEX.replace(END_OF_HEADER, record + END_OF_HEADER, 1)
    in_event = HEADER + ">                              4  1\n" + record + RINEX[len(HEADER) :]
    for text in (in_header, in_event):
        (tmp_path / "t.obs").write_text(text)
        if refused:
            with pytest.raises(ValueError, match="scale factor"):
                read_rinex_observations(tmp_path / "t.obs", ("G1C",))
        else:
            assert len(read_rinex_observations(tmp_path / "t.obs", ("G1C",))) == 2


@pytest.mark.parametrize("count, line", [(" 2", 14), (" 1", 13), ("-1", 12)])
def test_reader_refuses_a_record_its_epoch_does_not_count(tmp_path, count, line):
    # an epoch count that is too small leaves records behind the epoch: they are named, not
    # skipped on the way to the next epoch line
    body = RINEX[len(HEADER) :].replace("0.0000000  0  3", f"0.0000000  0 {count}", 1)
    with pytest.raises(ValueError, match=f"line {line}: a record outside an epoch"):
        read_rinex_observations(_with_body(tmp_path, body), ("G1C",))


def test_reader_refuses_an_event_whose_count_is_wrong(tmp_path):
    body = RINEX[len(HEADER) :]
    second = body.rindex(">")
    comment = "antenna moved".ljust(60) + "COMMENT\n"
    # two records declared, one written: the next epoch's line would be taken for the second
    over = body[:second] + ">                              4  2\n" + comment + body[second:]
    with pytest.raises(ValueError, match="line 17: an event's count runs into the next epoch"):
        read_rinex_observations(_with_body(tmp_path, over), ("G1C",))
    under = body[:second] + ">                              4  1\n" + comment * 2 + body[second:]
    with pytest.raises(ValueError, match="line 17: a record outside an epoch"):
        read_rinex_observations(_with_body(tmp_path, under), ("G1C",))
    # a comment that starts with '>' is a record of its event, not an epoch line
    text = ">> moved".ljust(60) + "COMMENT\n"
    event = ">                              4  2\n" + comment + text
    epochs = read_rinex_observations(
        _with_body(tmp_path, body[:second] + event + body[second:]), ("G1C",)
    )
    assert [e.tow for e in epochs] == [0.0, 30.0]
    # the file may end inside an event
    assert (
        len(read_rinex_observations(_with_body(tmp_path, over[: over.rindex(">")]), ("G1C",))) == 1
    )


def test_a_record_with_its_satellite_cut_is_a_cut_record(tmp_path):
    # 'G' in place of the last record: the file ends inside its last epoch, which is dropped
    # whole, not kept with the satellites before the cut
    body = RINEX[len(HEADER) :]
    last = body.rindex(">")
    for stub in ("G", "G0"):
        two = (
            body[:last] + "> 2021 12 26 00 00 30.0000000  0  2\n" + _rec("G16", 2.0e7, 1.0e8) + stub
        )
        [a] = read_rinex_observations(_with_body(tmp_path, two + "\n"), ("G1C",))
        assert a.tow == 0.0
    # inside the file it is damage
    first = "> 2021 12 26 00 00  0.0000000  0  2\n" + _rec("G04", 2.2e7, 1.1e8) + "G\n"
    with pytest.raises(ValueError, match="line 13: truncated observation record"):
        read_rinex_observations(_with_body(tmp_path, first + body[last:]), ("G1C",))


def test_writer_declares_a_phase_shift_per_phase_code(tmp_path):
    # RINEX 3.05 Table A23 and its example header: a reference or unshifted code (G L1C,
    # G L2W) has a blank correction, a shifted one (E L1C, E L5Q) an applied 0.00000
    (tmp_path / "t.obs").write_text(RINEX)
    signals = ("G1C", "G2W", "E1C", "E5Q")
    epochs = read_rinex_observations(tmp_path / "t.obs", signals)
    write_rinex_observations(tmp_path / "w.obs", epochs)
    lines = (tmp_path / "w.obs").read_text().splitlines()
    shifts = [line[:60].rstrip() for line in lines if line[60:].strip() == "SYS / PHASE SHIFT"]
    assert shifts == ["G L1C", "G L2W", "E L1C  0.00000", "E L5Q  0.00000"]
    assert lines.index("G L1C".ljust(60) + "SYS / PHASE SHIFT") < lines.index(END_OF_HEADER[:-1])


@pytest.mark.parametrize("writer", ["L1", "signals"])
def test_an_epoch_of_a_hundred_satellites_keeps_its_count_in_three_columns(tmp_path, writer):
    # the count is I3 in columns 33 to 35, right after the epoch flag
    path = tmp_path / "w.obs"
    if writer == "L1":
        obs = [Observation(prn, 2.0e7, 2.0e7, 2.0e7, 2.0e7) for prn in range(100)]
        write_rinex_obs(path, [Epoch(2190, 0.0, obs)])
    else:
        sats = tuple(f"G{n:02d}" for n in range(100))
        values = np.full((100, 1), 2.0e7)
        lli = np.zeros((100, 1), dtype=int)
        epoch = Observations(2190, 0.0, sats, ("G1C",), values, values, values, values, lli)
        write_rinex_observations(path, [epoch], "TEST")
    lines = path.read_text().splitlines()
    [at] = [n for n, x in enumerate(lines) if x.startswith(">")]
    assert lines[at][29:] == "  0100" and len(lines[at]) == 35
    assert len(lines) == at + 101 and lines[-1].startswith("G99")
    [back] = read_rinex_observations(path, ("G1C",))
    assert len(back.sats) == 100


def test_a_blank_observation_descriptor_keeps_its_column(tmp_path):
    # a header whose third GPS descriptor is blanked: the five after it stay in their
    # columns (they moved one to the left, and a pseudorange was read from a C/N0)
    signals = ("G1C", "G2W")
    (tmp_path / "w.obs").write_text(RINEX)
    whole = read_rinex_observations(tmp_path / "w.obs", signals)
    blanked = RINEX.replace("G    8 C1C L1C D1C S1C", "G    8 C1C L1C     S1C", 1)
    assert blanked != RINEX
    (tmp_path / "b.obs").write_text(blanked)
    got = read_rinex_observations(tmp_path / "b.obs", signals)
    assert len(got) == len(whole) == 2
    for a, b in zip(got, whole, strict=True):
        np.testing.assert_array_equal(a.pseudorange, b.pseudorange)
        np.testing.assert_array_equal(a.carrier_phase, b.carrier_phase)
        np.testing.assert_array_equal(a.cn0, b.cn0)
        assert np.isnan(a.doppler[:, 0]).all()
        np.testing.assert_array_equal(a.doppler[:, 1], b.doppler[:, 1])


def test_the_descriptor_count_bounds_the_descriptors_read(tmp_path):
    # RTKLIB walks the count: text after the last counted slot is no descriptor
    (tmp_path / "c.obs").write_text(RINEX.replace("G    8 C1C", "G    4 C1C", 1))
    epochs = read_rinex_observations(tmp_path / "c.obs", ("G1C", "G2W"))
    assert np.isfinite(epochs[0].pseudorange[:, 0]).all()
    assert np.isnan(epochs[0].pseudorange[:, 1]).all()
    (tmp_path / "x.obs").write_text(RINEX.replace("G    8 C1C", "G    x C1C", 1))
    with pytest.raises(ValueError, match="line 7: malformed SYS / # / OBS TYPES record"):
        read_rinex_observations(tmp_path / "x.obs", ("G1C",))


def _labeled(text, label):
    return text.ljust(60) + label + "\n"


def _with_event(tmp_path, *records):
    body = RINEX[len(HEADER) :]
    second = body.rindex(">")
    return _with_body(tmp_path, body[:second] + _event(4, *records) + body[second:])


def test_an_event_that_repeats_the_observation_types_changes_nothing(tmp_path):
    same = [x for x in HEADER.splitlines(keepends=True) if "SYS / # / OBS TYPES" in x]
    epochs = read_rinex_observations(_with_event(tmp_path, *same), ("G1C",))
    assert [e.tow for e in epochs] == [0.0, 30.0]
    other = _labeled("G    8 C1C L1C D1C S1C C2L L2L D2L S2L", "SYS / # / OBS TYPES")
    with pytest.raises(ValueError, match="observation types change inside the file"):
        read_rinex_observations(_with_event(tmp_path, other), ("G1C",))


@pytest.mark.parametrize(
    "record, message",
    [
        (
            _labeled("  2021    12    26     0     0   30.0000000     GLO", "TIME OF FIRST OBS"),
            "line 16: the time system changes inside the file",
        ),
        (_labeled("S/N", "SIGNAL STRENGTH UNIT"), "line 16: SIGNAL STRENGTH UNIT changes"),
        (
            _labeled("     3.04           OBSERVATION DATA    M", "RINEX VERSION / TYPE"),
            "line 16: a second RINEX VERSION / TYPE record",
        ),
    ],
    ids=["time system", "strength unit", "version"],
)
def test_reader_refuses_an_event_that_restates_what_the_caller_took_from_the_header(
    tmp_path, record, message
):
    with pytest.raises(ValueError, match=message):
        read_rinex_observations(_with_event(tmp_path, record), ("G1C",))


def test_an_event_that_repeats_the_header_s_time_system_and_unit_is_skipped(tmp_path):
    records = (
        _labeled("  2021    12    26     0     0   30.0000000     GPS", "TIME OF FIRST OBS"),
        _labeled("  2021    12    26     0     0   30.0000000", "TIME OF FIRST OBS"),
        _labeled("DBHZ", "SIGNAL STRENGTH UNIT"),
    )
    epochs = read_rinex_observations(_with_event(tmp_path, *records), ("G1C",))
    assert [e.tow for e in epochs] == [0.0, 30.0]


def test_reader_refuses_a_second_header_before_the_first_one_ends(tmp_path):
    # an older file without its END OF HEADER ahead of a whole one read as the second alone
    old = HEADER.replace("     3.04", "     2.11", 1).replace(END_OF_HEADER, "")
    (tmp_path / "two.obs").write_text(old + RINEX)
    with pytest.raises(ValueError, match="line 10: a second RINEX VERSION / TYPE record"):
        read_rinex_observations(tmp_path / "two.obs", ("G1C",))
    with pytest.raises(ValueError, match="line 10: a second RINEX VERSION / TYPE record"):
        read_rinex_obs(tmp_path / "two.obs")


def test_a_blank_first_descriptor_leaves_the_phase_a_phase(tmp_path):
    # the phase of 1.17e8 cycles was read as the pseudorange
    (tmp_path / "w.obs").write_text(RINEX)
    whole = read_rinex_observations(tmp_path / "w.obs", ("G1C",))
    (tmp_path / "b.obs").write_text(RINEX.replace("G    8 C1C L1C", "G    8     L1C", 1))
    got = read_rinex_observations(tmp_path / "b.obs", ("G1C",))
    assert np.isnan(got[0].pseudorange).all()
    np.testing.assert_array_equal(got[0].carrier_phase, whole[0].carrier_phase)


def _epoch(sec, *records, minute=0):
    return f"> 2021 12 26 00 {minute:02d} {sec:10.7f}  0{len(records):3d}\n" + "".join(records)


@pytest.mark.parametrize("seconds", ["60.0000000", "-1.0000000", "61.5000000"])
def test_reader_refuses_seconds_outside_a_minute(tmp_path, seconds):
    # 60.0 s was taken as the next minute's epoch and its row replaced the true one
    body = (
        f"> 2021 12 26 00 00 {seconds}  0  1\n"
        + _rec("G04", 2.1e7, 1.1e8, 1.0, 40.0)
        + _epoch(0.0, _rec("G04", 2.2e7, 1.1e8, 1.0, 40.0), minute=1)
    )
    with pytest.raises(ValueError, match="line 11: epoch seconds outside 0 to below 60"):
        read_rinex_observations(_with_body(tmp_path, body), ("G1C",))
    with pytest.raises(ValueError, match="line 11: epoch seconds outside 0 to below 60"):
        read_rinex_obs(_with_body(tmp_path, body))


def test_reader_reads_seconds_up_to_the_end_of_the_minute(tmp_path):
    body = _epoch(59.9999999, _rec("G04", 2.1e7, 1.1e8, 1.0, 40.0))
    [epoch] = read_rinex_observations(_with_body(tmp_path, body), ("G1C",))
    assert epoch.tow == pytest.approx(60.0, abs=1e-6)


@pytest.mark.parametrize("extension", ["", " " * 22 + "12345"])
def test_an_epoch_inside_an_event_is_found_by_its_frame(tmp_path, extension):
    # digits after column 60 (a later version's extension of the epoch line) passed for a
    # header label, and the event swallowed the epoch
    comment = "note".ljust(60) + "COMMENT\n"
    rec = _rec("G04", 2.2e7, 1.1e8, 1.0, 40.0)
    swallowed = _epoch(10.0, rec).replace("\n", extension + "\n", 1)
    event = ">" + " " * 30 + "4  3\n" + comment  # a count of 3 with one record
    body = _epoch(0.0, rec) + event + swallowed + _epoch(20.0, rec)
    with pytest.raises(ValueError, match="line 15: an event's count runs into the next epoch"):
        read_rinex_observations(_with_body(tmp_path, body), ("G1C",))


def test_a_comment_that_begins_like_an_epoch_is_a_comment(tmp_path):
    comment = "> 2021 12 26 was a quiet day".ljust(60) + "COMMENT\n"
    body = _epoch(0.0, _rec("G04", 2.2e7, 1.1e8, 1.0, 40.0)) + _event(4, comment)
    assert len(read_rinex_observations(_with_body(tmp_path, body), ("G1C",))) == 1


def _phases(tmp_path, *epochs, start=20, end=30):
    """(second, indicator) of G04's L1C phases inside the window, from (second, indicator) rows."""
    body = "".join(
        _epoch(float(sec), *(_rec("G04", 2.2e7, (1.1e8, lli), 1.0, 40.0) for lli in llis))
        for sec, *llis in epochs
    )
    tlim = (datetime(2021, 12, 26, 0, 0, start), datetime(2021, 12, 26, 0, 0, end))
    got = read_rinex_observations(_with_body(tmp_path, body), ("G1C",), tlim)
    return [(round(e.tow), int(e.lli[0, 0])) for e in got]


def test_of_a_repeated_satellite_before_the_window_the_first_row_counts(tmp_path):
    # as inside the window, and as without one: the second row's flag marked the window
    assert _phases(tmp_path, (10, 0, 1), (20, 0)) == [(20, 0)]
    assert _phases(tmp_path, (10, 1, 0), (20, 0)) == [(20, 1)]
    assert _phases(tmp_path, (10, 0, 1), (20, 0), start=0) == [(10, 0), (20, 0)]


def test_a_first_row_with_a_code_alone_counts_before_the_window(tmp_path):
    # as inside the window: the row with the flagged phase is the satellite's second
    code_alone = _rec("G04", 2.2e7, None, 1.0, 40.0)
    flagged = _rec("G04", 2.2e7, (1.1e8, 1), 1.0, 40.0)
    clean = _rec("G04", 2.2e7, 1.1e8, 1.0, 40.0)
    tlim = (datetime(2021, 12, 26, 0, 0, 20), datetime(2021, 12, 26, 0, 0, 30))
    for first, flag in ((code_alone, 0), (flagged, 1)):
        body = _epoch(10.0, first, flagged) + _epoch(20.0, clean)
        [epoch] = read_rinex_observations(_with_body(tmp_path, body), ("G1C",), tlim)
        assert int(epoch.lli[0, 0]) == flag


def test_an_epoch_repeated_at_once_before_the_window_adds_no_flag(tmp_path):
    # the satellite's first row of the two epochs counts; repeated farther on in the file
    # the epoch is taken as a new one, and its flag is carried
    assert _phases(tmp_path, (10, 0), (10, 1), (20, 0)) == [(20, 0)]
    assert _phases(tmp_path, (10, 1), (10, 0), (20, 0)) == [(20, 1)]
    assert _phases(tmp_path, (10, 0), (12, 0), (10, 1), (20, 0)) == [(20, 1)]


def test_a_flag_after_the_window_marks_nothing_inside_it(tmp_path):
    # in a file out of time order an epoch after the window's end comes before one inside
    assert _phases(tmp_path, (20, 0), (40, 1), (30, 0)) == [(20, 0), (30, 0)]
    assert _phases(tmp_path, (40, 1), (20, 0), (30, 0)) == [(20, 0), (30, 0)]


def test_a_flag_before_the_window_marks_the_earliest_phase_inside_it(tmp_path):
    # by time, whatever the order of the epochs in the file
    assert _phases(tmp_path, (10, 1), (20, 0), (30, 0)) == [(20, 1), (30, 0)]
    assert _phases(tmp_path, (10, 1), (30, 0), (20, 0)) == [(20, 1), (30, 0)]
    assert _phases(tmp_path, (30, 0), (20, 0), (10, 1)) == [(20, 1), (30, 0)]


def test_header_and_unit_are_read_from_the_file_as_expanded(tmp_path):
    # by content, not by suffix: a gzip file named .obs gave the header reader bytes
    text = RINEX.replace(END_OF_HEADER, "S/N".ljust(60) + "SIGNAL STRENGTH UNIT\n" + END_OF_HEADER)
    (tmp_path / "p.obs").write_text(text)
    (tmp_path / "g.obs").write_bytes(gzip.compress(text.encode()))
    plain, packed = read_rinex_header(tmp_path / "p.obs"), read_rinex_header(tmp_path / "g.obs")
    assert (packed.marker, packed.antenna, packed.receiver) == ("TEST", plain.antenna, plain.receiver)
    assert plain.receiver == "SEPT POLARX5TR"
    np.testing.assert_array_equal(packed.position, plain.position)
    np.testing.assert_array_equal(packed.delta_enu, plain.delta_enu)
    assert signal_strength_unit(tmp_path / "g.obs") == "S/N"


def test_the_readers_share_one_expansion_of_a_file(tmp_path):
    path = tmp_path / "g.obs"
    path.write_bytes(gzip.compress(RINEX.encode()))
    lines = observation_lines(path)
    assert lines == RINEX.splitlines()
    path.unlink()  # the file is not opened again
    assert read_rinex_header(path, lines).marker == "TEST"
    assert signal_strength_unit(path, lines) == ""
    assert [e.tow for e in read_rinex_observations(path, ("G1C",), lines=lines)] == [0.0, 30.0]
    assert [e.tow for e in read_rinex_obs(path, lines=lines)] == [0.0, 30.0]


def test_a_file_that_cannot_be_expanded_is_refused_with_its_name(tmp_path):
    cut, junk = tmp_path / "cut.obs.gz", tmp_path / "junk.obs"
    cut.write_bytes(gzip.compress(RINEX.encode())[:60])
    junk.write_bytes(bytes(range(256)) * 4)
    for path in (cut, junk):
        for read in (observation_lines, read_rinex_header, signal_strength_unit, read_rinex_obs):
            with pytest.raises(ValueError, match=re.escape(f"{path}: ")):
                read(path)
    with pytest.raises(FileNotFoundError):
        observation_lines(tmp_path / "nope.obs")


def _one_row(tmp_path, phase, lli, pseudorange=2.2e7):
    """Write one G04 row on two signals and return its text and what the reader makes of it."""
    a = np.array([[pseudorange, 2.1e7]])
    obs = Observations(
        2190, 0.0, ("G04",), ("G1C", "G2W"), a, np.array([[phase, 9.0e7]]),
        np.array([[-1234.5, 321.0]]), np.array([[44.0, 31.0]]), np.array([[lli, 2]]),
    )  # fmt: skip
    write_rinex_observations(tmp_path / "w.obs", [obs], "TEST")
    row = (tmp_path / "w.obs").read_text().splitlines()[-1]
    return row, read_rinex_observations(tmp_path / "w.obs", ("G1C", "G2W"))[0]


@pytest.mark.parametrize(
    "phase, lli, written, flag",
    [
        (-999999999.999, 2, -999999999.999, 2),  # the widest values the field holds
        (9999999999.999, 0, 9999999999.999, 0),
        (-1000000001.250, 2, -1.250, 3),  # too wide: 1e9 cycles taken off, bit 0 set
        (-999999999.9996, 0, 1e9, 1),  # rounds to -1e9: not clipped to zero, a missing value
        (12345678901.234, 2, 345678901.234, 3),
        (-7.5e12, 1, 1e9, 1),
    ],
)
def test_a_phase_too_wide_for_its_field_is_clipped_and_flagged(tmp_path, phase, lli, written, flag):
    # RINEX 3.05, 6.7. The digit too many moved the indicator and every field after it
    row, back = _one_row(tmp_path, phase, lli)
    assert len(row) == 3 + 16 * 8 - 2 and row[3 + 16 + 14] == (str(flag) if flag else " ")
    assert back.carrier_phase[0, 0] == written
    assert back.lli.tolist() == [[flag, 2]]
    assert (back.pseudorange[0, 0], back.doppler[0, 0], back.cn0[0, 0]) == (2.2e7, -1234.5, 44.0)
    np.testing.assert_array_equal(back.carrier_phase[0, 1], 9.0e7)
    np.testing.assert_array_equal(back.pseudorange[0, 1], 2.1e7)


def test_a_value_no_field_can_hold_is_not_written(tmp_path):
    # a pseudorange of 1e10 m took fifteen columns, and the phase after it lost a digit
    with pytest.raises(ValueError, match=r"G04 G1C: 10000000000.0 does not fit F14.3"):
        _one_row(tmp_path, 123.456, 0, pseudorange=1e10)
    assert _one_row(tmp_path, 123.456, 0, pseudorange=9999999999.999)[1].carrier_phase[0, 0] == 123.456


def _refused_with(message, read, *args):
    with pytest.raises(ValueError, match="^" + re.escape(message) + "$"):
        read(*args)


@pytest.mark.parametrize(
    "change, message",
    [
        (("     3.04", "     2.11"), "line 1: a RINEX 3 or 4 observation file is required"),
        (("     3.04", "     5.00"), "line 1: a RINEX 3 or 4 observation file is required"),
        (("     3.04", "     x.xx"), "line 1: a RINEX 3 or 4 observation file is required"),
        (("OBSERVATION DATA", "N: GNSS NAV DATA"), "line 1: not a RINEX observation file"),
        (
            ("0.0000000     GPS", "0.0000000     GLO"),
            "line 9: time system GLO not supported (GPS or GAL)",
        ),
        (
            (END_OF_HEADER, SCALE_FACTOR + END_OF_HEADER),
            "line 10: a scale factor other than 1 (SYS / SCALE FACTOR) is not supported",
        ),
    ],
)
def test_a_refusal_of_the_header_names_its_line(tmp_path, change, message):
    assert change[0] in RINEX
    (tmp_path / "t.obs").write_text(RINEX.replace(*change, 1))
    _refused_with(message, read_rinex_observations, tmp_path / "t.obs", ("G1C",))
    _refused_with(message, read_rinex_obs, tmp_path / "t.obs")


def test_a_header_without_its_first_record_is_refused(tmp_path):
    (tmp_path / "t.obs").write_text(RINEX.split("\n", 1)[1])
    _refused_with("a RINEX 3 or 4 observation file is required", read_rinex_obs, tmp_path / "t.obs")


def test_a_malformed_header_record_is_named_with_its_line(tmp_path):
    assert "   119996.7157  4372109.7032" in RINEX
    path = tmp_path / "t.obs"
    path.write_text(RINEX.replace("   119996.7157  4372109.7032", "   x.xxxx       4372109.7032", 1))
    _refused_with(f"{path}: line 5: malformed APPROX POSITION XYZ header record", read_rinex_header, path)


def test_a_refusal_inside_an_event_names_the_record_that_caused_it(tmp_path):
    # the line named was the event's last one, here a comment
    comment = _labeled("note", "COMMENT")
    types = _labeled("G    8 L1C C1C D1C S1C C2W L2W D2W S2W", "SYS / # / OBS TYPES")
    position = _labeled("  4628684.7755   x.xxxx", "APPROX POSITION XYZ")
    for record, message in (
        (SCALE_FACTOR, "line 17: a scale factor other than 1 inside the file"),
        (types, "line 17: observation types change inside the file"),
        (position, "line 17: malformed APPROX POSITION XYZ record"),
    ):
        path = _with_event(tmp_path, comment, record, comment)
        _refused_with(message, read_rinex_observations, path, ("G1C",))


def test_a_malformed_station_record_of_the_header_is_named_when_an_event_restates_it(tmp_path):
    damaged = HEADER.replace("   119996.7157  4372109.7032", "   x.xxxx       4372109.7032", 1)
    body = RINEX[len(HEADER) :] + _event(4, _header_record("APPROX POSITION XYZ"))
    (tmp_path / "t.obs").write_text(damaged + body)
    message = "line 5: malformed APPROX POSITION XYZ record"
    _refused_with(message, read_rinex_observations, tmp_path / "t.obs", ("G1C",))


@pytest.mark.parametrize(
    "old, new, message",
    [
        ("> 2021 12 26 00 00 30", "> 2021 1x 26 00 00 30", "line 15: malformed epoch line"),
        ("> 2021 12 26 00 00 30", "> 2021 13 26 00 00 30", "line 15: malformed epoch line"),
        ("> 2021 12 26 00 00 30.0000000  0", "> 2021 12 26 00 00 30.0000000  x", "line 15: malformed epoch line"),
        ("> 2021 12 26 00 00 30.0000000  0  ", "> 2021 12 26 00 00 30.0000000  0 x", "line 15: malformed epoch line"),
        ("> 2021 12 26 00 00 30.0000000  0", "> 2021 12 26 00 00 30", "line 15: malformed epoch line"),
        ("  22235454.255", "  2223x454.255", "line 12: malformed observation record"),
        ("-116848778.2041", "-116848778.204x", "line 12: malformed observation record"),
    ],
)
def test_a_line_that_cannot_be_read_is_named(tmp_path, old, new, message):
    assert old in RINEX
    (tmp_path / "t.obs").write_text(RINEX.replace(old, new, 1))
    _refused_with(message, read_rinex_observations, tmp_path / "t.obs", ("G1C",))


def test_the_window_is_exact_and_carries_bit_0_alone(tmp_path):
    # a millisecond outside is outside (RTKLIB's 25 ms are not taken); a half-cycle bit
    # before the window is not carried; a carried bit 0 joins the indicator of its phase
    def body(before, first):
        return "".join(
            _epoch(sec, _rec("G04", 2.2e7, (1.1e8, lli), 1.0, 40.0))
            for sec, lli in ((19.999, before), (20.0, first), (30.0, 0), (30.001, 1))
        )

    tlim = (datetime(2021, 12, 26, 0, 0, 20), datetime(2021, 12, 26, 0, 0, 30))
    for before, first, expected in ((2, 0, 0), (1, 2, 3), (3, 0, 1), (0, 2, 2)):
        got = read_rinex_observations(_with_body(tmp_path, body(before, first)), ("G1C",), tlim)
        assert [(e.tow, e.lli.tolist()) for e in got] == [(20.0, [[expected]]), (30.0, [[0]])]
