"""RINEX observation and navigation files: writers (3.05) and readers.

Written layouts follow the RINEX 3.05 tables: fixed-width header lines with the
label in columns 61-80, observation records with one 14.3 field per observable
followed by the two indicator columns, navigation records in seven lines of four
19.12 values. Times are GPS time; the GPS epoch is 1980-01-06. The readers take
our own files and public ones, observation files of RINEX 3 and 4 and navigation
files of RINEX 3 (plain, gzip or Hatanaka compressed):
navigation files go through georinex; the observation readers parse the text
themselves, because georinex drops the loss-of-lock indicators of some columns
and stops at an event record without a time.
"""

import gzip
import io
import re
import sys
import warnings
import zlib
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from math import fmod, isnan, nan
from pathlib import Path

import numpy as np

from pyrx.ephemeris import Ephemeris, Ionosphere, ura_index, ura_metres
from pyrx.gpstime import GPS_EPOCH, WEEK_S, full_week, gps_datetime, week_tow
from pyrx.observations import Epoch, Observations, from_epoch, to_epoch

# georinex navigation variable -> Ephemeris field
_NAV_NAMES = {
    "SVclockBias": "af0",
    "SVclockDrift": "af1",
    "SVclockDriftRate": "af2",
    "IODE": "iode",
    "Crs": "crs",
    "DeltaN": "delta_n",
    "M0": "m0",
    "Cuc": "cuc",
    "Eccentricity": "e",
    "Cus": "cus",
    "sqrtA": "sqrt_a",
    "Toe": "toe",
    "Cic": "cic",
    "Omega0": "omega0",
    "Cis": "cis",
    "Io": "i0",
    "Crc": "crc",
    "omega": "omega",
    "OmegaDot": "omega_dot",
    "IDOT": "idot",
    "CodesL2": "code_l2",
    "L2Pflag": "l2p",
    "health": "health",
    "TGD": "tgd",
    "IODC": "iodc",
}
_GAL_NAMES = {k: v for k, v in _NAV_NAMES.items() if v in (
    "af0", "af1", "af2", "crs", "delta_n", "m0", "cuc", "e", "cus", "sqrt_a", "toe",
    "cic", "omega0", "cis", "i0", "crc", "omega", "omega_dot", "idot",
)}  # fmt: skip


def _line(content: str, label: str) -> str:
    if len(content) > 60:  # the label starts in column 61
        raise ValueError(f"{label} record is longer than 60 characters: {content!r}")
    return f"{content:<60s}{label}\n"


def _field(value: str, width: int, what: str) -> str:
    """`value`, refused when it would run past the `width` characters of its header field."""
    if len(value) > width:
        raise ValueError(f"{what} {value!r} is longer than its {width} characters")
    return value


def _pgm_line(program: str) -> str:
    date = datetime.now(UTC).strftime("%Y%m%d %H%M%S UTC")
    program = _field(program, 20, "program name")
    return _line(f"{program:<20s}{'':<20s}{date:<20s}", "PGM / RUN BY / DATE")


def _e19(value: float) -> str:
    return f"{value:19.12E}"


# RINEX 3.05 Table A23: the phase codes whose phase is shifted against their band's reference
# signal (by a fraction of a cycle, or "must be aligned" to it). The writers take aligned
# phases, so these codes get a 0.00000 correction in SYS / PHASE SHIFT and the reference and
# unshifted codes a blank one, as the standard's example header has it.
PHASE_SHIFTED = {
    "G": {"1S", "1L", "1X", "1P", "1W", "1N", "2C", "2S", "2L", "2X", "5Q", "5X"},
    "E": {"1C", "1X", "5Q", "5X", "7Q", "7X", "8Q", "8X", "6C", "6X"},
}


def _phase_shift_line(signal: str) -> str:
    system, code = signal[0], signal[1:]
    value = f" {0.0:8.5f}" if code in PHASE_SHIFTED.get(system, ()) else ""
    return _line(f"{system} L{code}{value}", "SYS / PHASE SHIFT")


def write_rinex_obs(
    path,
    epochs: list[Epoch],
    marker: str = "PYRX",
    program: str = "pyrx",
    marker_type: str | None = None,
) -> None:
    """Write GPS L1 C/A observations (C1C L1C D1C S1C) as a RINEX 3.05 observation file.

    `marker_type` is written as the MARKER TYPE record when given (RINEX 3.05 requires
    it for markers other than geodetic and non-geodetic ones, e.g. GROUND_CRAFT for a
    receiver on a vehicle).
    """
    epochs = [e for e in epochs if e.obs]
    if any(e.week is None for e in epochs):
        raise ValueError("week unknown: no ephemeris decoded and none given")
    # a record keeps the blanks its last field ends in, and an empty file its G1C header
    rows = [from_epoch(e) for e in epochs]
    _write_observations(path, rows, ("G1C",), marker, program, marker_type, strip=False)


def _write_observations(path, epochs, signals, marker, program, marker_type, strip) -> None:
    """The observation file of both writers: `epochs` as `Observations` with rows, `signals`
    for the header and the columns, `strip` to end each record at its last field. The
    header has no GLONASS record (`GLONASS COD/PHS/BIS`, `GLONASS SLOT / FRQ #`): the
    files hold GPS and Galileo alone and no reader of them asks for one."""
    systems = sorted({s[0] for s in signals})
    if not set(systems) <= {"G", "E"}:
        raise ValueError(f"systems {systems}: only GPS (G) and Galileo (E) are written")
    sat_sys = "M: MIXED" if len(systems) != 1 else {"G": "G: GPS", "E": "E: Galileo"}[systems[0]]
    out = [
        _line(
            f"{3.05:9.2f}{'':11s}{'OBSERVATION DATA':<20s}{sat_sys:<20s}", "RINEX VERSION / TYPE"
        ),
        _pgm_line(program),
        _line(marker, "MARKER NAME"),
        *([_line(_field(marker_type, 20, "MARKER TYPE"), "MARKER TYPE")] if marker_type else []),
        _line("", "OBSERVER / AGENCY"),
        _line(f"{'':<20s}{program:<20s}", "REC # / TYPE / VERS"),
        _line("", "ANT # / TYPE"),
        _line(f"{0.0:14.4f}{0.0:14.4f}{0.0:14.4f}", "APPROX POSITION XYZ"),
        _line(f"{0.0:14.4f}{0.0:14.4f}{0.0:14.4f}", "ANTENNA: DELTA H/E/N"),
    ]
    for system in systems:
        codes = [k + sig[1:] for sig in signals if sig[0] == system for k in "CLDS"]
        for i in range(0, len(codes), 13):
            head = f"{system}  {len(codes):3d} " if i == 0 else "       "
            out.append(_line(head + " ".join(codes[i : i + 13]), "SYS / # / OBS TYPES"))
    if epochs:
        t = gps_datetime(epochs[0].week, epochs[0].tow)
        sec = t.second + t.microsecond * 1e-6
        stamp = f"{t.year:6d}{t.month:6d}{t.day:6d}{t.hour:6d}{t.minute:6d}{sec:13.7f}     GPS"
        out.append(_line(stamp, "TIME OF FIRST OBS"))
    out.extend(_phase_shift_line(sig) for sig in signals)
    out.append(_line("", "END OF HEADER"))
    for e in epochs:
        t = gps_datetime(e.week, e.tow)
        sec = t.second + t.microsecond * 1e-6
        out.append(
            f"> {t.year:4d} {t.month:02d} {t.day:02d} {t.hour:02d} {t.minute:02d} "
            f"{sec:10.7f}  0{len(e.sats):3d}\n"
        )
        for i, sat in enumerate(e.sats):
            fields = []
            for j, sig in enumerate(signals):
                if sig[0] != sat[0]:
                    continue
                phase, lli = e.carrier_phase[i, j], e.lli[i, j]
                if not isnan(phase) and len(f"{phase:.3f}") > 14:
                    # clipped into the field by whole 1e9 cycles, with the lost lock that says
                    # so (RINEX 3.05, 6.7); not to zero, which reads as a missing value
                    phase, lli = fmod(round(phase, 3), 1e9) or 1e9, lli | 1
                for a, ind in (
                    (e.pseudorange[i, j], 0),
                    (phase, lli),
                    (e.doppler[i, j], 0),
                    (e.cn0[i, j], 0),
                ):
                    if not isnan(a) and len(f"{a:.3f}") > 14:  # it would move every field after it
                        raise ValueError(f"{sat} {sig}: {a} does not fit F14.3")
                    fields.append("" if isnan(a) else f"{a:14.3f}{ind or ' '} ")
            record = sat + "".join(f"{f:16s}" for f in fields)
            out.append((record.rstrip() if strip else record) + "\n")
    Path(path).write_text("".join(out))


def _load(path):
    """The GPS and Galileo records of a navigation file, as georinex reads them."""
    import georinex

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)  # xarray, raised inside georinex
        warnings.simplefilter("ignore", RuntimeWarning)  # numpy, on a file with one epoch
        return georinex.load(path, use={"G", "E"})


def _open_text(path):
    return gzip.open(path, "rt") if str(path).endswith(".gz") else open(path)


@dataclass(frozen=True)
class RinexHeader:
    marker: str
    position: np.ndarray  # APPROX POSITION XYZ (m), zeros when absent
    delta_enu: np.ndarray  # ANTENNA: DELTA H/E/N as (E, N, U) (m), zeros when absent
    antenna: str
    receiver: str


def _three_numbers(text: str) -> np.ndarray:
    """The three F14.4 numbers of a header record. A blank field is zero, which is how a
    file says it does not know the item (RINEX 3.05, 6.5; the position of a moving
    receiver is a blank record). Numbers that fill their fields touch, so a record that
    does not split into three is read by column."""
    fields = text.split()
    if len(fields) != 3:
        fields = [text[i : i + 14] for i in (0, 14, 28)]
    return np.array([float(v) if v.strip() else 0.0 for v in fields])


def observation_lines(path) -> list[str]:
    """The text lines of an observation file, expanded from whatever holds it: plain text,
    or what the `hatanaka` package expands (gzip, bzip2, zip, .Z and Hatanaka compression),
    told by the file's content and not by its name.

    The readers of this module take these lines as `lines` in place of expanding the file
    again, so a header and a body can come from one expansion. A file that is there but
    cannot be expanded, or is no text, raises ValueError with its name; one that cannot
    be opened raises the OSError of the attempt.
    """
    import hatanaka

    try:
        text = hatanaka.decompress(Path(path))
        return (text.decode() if isinstance(text, bytes) else text).splitlines()
    except Exception as e:
        if isinstance(e, OSError) and e.filename is not None:
            raise  # missing, a directory, no permission: the error names the path
        reason = "not text" if isinstance(e, UnicodeDecodeError) else str(e).strip()
        raise ValueError(f"{path}: {reason.splitlines()[0] if reason else 'unreadable'}") from None


def read_rinex_header(path, lines: list[str] | None = None) -> RinexHeader:
    """Marker, approximate position, antenna offset and equipment of an observation file
    (of its `lines` when the caller has them from `observation_lines`)."""
    marker = antenna = receiver = ""
    position, delta = np.zeros(3), np.zeros(3)
    for n, line in enumerate(_header_lines(path, lines), 1):
        label = line[60:].strip()
        if label == "MARKER NAME":
            marker = line[:60].strip()
        elif label in ("APPROX POSITION XYZ", "ANTENNA: DELTA H/E/N"):
            try:
                values = _three_numbers(line[:42])
            except ValueError:
                raise ValueError(f"{path}: line {n}: malformed {label} header record") from None
            if label == "APPROX POSITION XYZ":
                position = values
            else:
                delta = values[[1, 2, 0]]  # H, E, N in the file; (E, N, U) here
        elif label == "ANT # / TYPE":
            antenna = line[20:40].rstrip()
        elif label == "REC # / TYPE / VERS":
            receiver = line[20:40].rstrip()
    return RinexHeader(marker, position, delta, antenna, receiver)


def _header_lines(path, lines: list[str] | None = None) -> list[str]:
    """The header of an observation file, up to and with its END OF HEADER record."""
    header = []
    for line in observation_lines(path) if lines is None else lines:
        header.append(line)
        if line[60:].strip() == "END OF HEADER":
            break
    return header


def signal_strength_unit(path, lines: list[str] | None = None) -> str:
    """The SIGNAL STRENGTH UNIT of an observation file's header (DBHZ for dB-Hz), empty when
    the file has no such record or a blank one."""
    for line in _header_lines(path, lines):
        if line[60:].strip() == "SIGNAL STRENGTH UNIT":
            return line[:20].strip()
    return ""


def _scaled(line: str) -> bool:
    """A header record that gives GPS or Galileo observations a scale factor other than 1."""
    if line[60:].strip() != "SYS / SCALE FACTOR" or line[0] not in "GE":
        return False
    factor = line[2:6].strip()  # an I4 field: 0001 is the number 1
    return factor != "" and not (factor.isdigit() and int(factor) == 1)


def _obs_types(records: list[tuple[int, str]]) -> dict[str, list[str]]:
    """The observation descriptors of SYS / # / OBS TYPES records (line number and line), by
    system: as many as the system's record counts, each from its own four columns, as
    RTKLIB walks them. A slot left blank is an empty name that keeps its place, so the
    descriptors after it keep their columns."""
    types: dict[str, list[str]] = {}
    want, system = 0, ""
    for n, line in records:
        if line[0] != " ":
            system = line[0]
            types[system] = []
            try:
                want = int(line[3:6])
            except ValueError:
                raise ValueError(f"line {n}: malformed SYS / # / OBS TYPES record") from None
        elif not system:
            raise ValueError(f"line {n}: malformed SYS / # / OBS TYPES record")
        slots = [line[7 + 4 * k : 10 + 4 * k].strip() for k in range(13)]
        types[system] += slots[: max(want - len(types[system]), 0)]
    return types


_STATION_RECORDS = ("MARKER NAME", "APPROX POSITION XYZ", "ANTENNA: DELTA H/E/N")


def _station_value(label: str, line: str):
    """What a station record says, an absent one (an empty line) as blank fields."""
    return line[:60].strip() if label == "MARKER NAME" else tuple(_three_numbers(line[:42]))


def _check_observation_header(lines: list[str], signals: tuple[str, ...]) -> None:
    """Reject what the observation readers do not implement.

    They read RINEX 3 and 4 observation files whose times are GPS or Galileo
    system time (GST is steered to GPST), store observations unscaled, and return
    GPS and Galileo signals only. A refusal names the line that causes it.
    """
    if not lines or lines[-1][60:].strip() != "END OF HEADER":
        raise ValueError("no END OF HEADER record")
    version = where = None
    for n, line in enumerate(lines, 1):
        label = line[60:].strip()
        if label == "RINEX VERSION / TYPE":
            if version is not None:  # two files in one: which header's would the body be?
                raise ValueError(f"line {n}: a second RINEX VERSION / TYPE record")
            try:
                version, where = float(line[:9]), f"line {n}: "
            except ValueError:
                version, where = nan, f"line {n}: "
            if line[20] != "O":
                raise ValueError(f"line {n}: not a RINEX observation file")
        elif label == "TIME OF FIRST OBS":
            tsys = line[48:51].strip()
            if tsys and tsys not in ("GPS", "GAL"):
                raise ValueError(f"line {n}: time system {tsys} not supported (GPS or GAL)")
        elif _scaled(line):
            raise ValueError(
                f"line {n}: a scale factor other than 1 (SYS / SCALE FACTOR) is not supported"
            )
    if version is None or not 3 <= version < 5:  # nan and inf fail the comparison too
        raise ValueError(f"{where or ''}a RINEX 3 or 4 observation file is required")
    for sig in signals:
        if sig[0] not in "GE":
            raise ValueError(f"signal {sig}: only GPS (G) and Galileo (E) signals are read")


def _parse_epoch_line(line: str) -> tuple[datetime | None, int, int]:
    """Time (None for an event record, whose time may be blank), epoch flag and record count."""
    flag = int(line[31])
    count = int(line[32:35].strip() or 0)
    if flag > 1:
        return None, flag, count
    f = line[1:31].split()
    seconds = float(f[5])
    if not 0 <= seconds < 60:  # 60.0 would be the next minute's epoch, and take its place
        raise ValueError("epoch seconds outside 0 to below 60")
    t = datetime(int(f[0]), int(f[1]), int(f[2]), int(f[3]), int(f[4])) + timedelta(
        seconds=seconds
    )
    return t, flag, count


_EPOCH_FRAME = re.compile(r"> (?: {27}|\d{4}(?: [ \d]\d){4}[ \d]{2}\d\.\d{7})  \d[ \d]{3}")


def _epoch_line(line: str) -> bool:
    """A line of an event that is an epoch line, not one of the event's header records:
    it begins with `>` and has no header label, or has the frame of an epoch line (time or
    blanks, flag, count) and no letter where a label stands. A later version of the format
    extends the epoch line past column 60, where digits are no label."""
    if not line.startswith(">"):
        return False
    label = line[60:]
    return not label.strip() or bool(_EPOCH_FRAME.match(line) and not re.search("[A-Za-z]", label))


def read_rinex_observations(
    path,
    signals: tuple[str, ...] = ("G1C",),
    tlim: tuple[datetime, datetime] | None = None,
    lines: list[str] | None = None,
) -> list[Observations]:
    """Every satellite by every requested signal, one `Observations` per epoch.

    Parses the RINEX 3 text itself (the file as `observation_lines` expands it, or the
    `lines` the caller has from there) so the loss-of-lock indicators come through. A
    blank or 0.0 field is a missing value.
    `tlim` bounds the epochs in GPS time, both ends included exactly (RTKLIB lets an
    epoch 25 ms outside in); a phase flagged as having lost lock (indicator bit 0) in
    an epoch before the first bound hands the bit to the earliest phase of its
    satellite and signal inside the bounds, much as RTKLIB carries it to the
    satellite's next epoch read. A flag in an epoch after the last bound marks nothing.
    A satellite is kept at an epoch when it has a pseudorange or carrier phase on
    any requested signal; epochs without satellites are dropped. Epochs come out
    in time order; of a repeated epoch or satellite the first record with a pseudorange
    or phase on a requested signal is kept (RTKLIB sorts the records and keeps one of
    those equal in time, receiver and satellite, and takes epochs within 25 ms of each
    other as one; here time tags that differ are epochs of their own). An epoch the file
    ends inside is dropped (blank lines at the end of the file are not part of it): RTKLIB
    drops one whose last records are missing and reads what columns a record cut short
    has, where this reader drops the epoch in both cases. An epoch damaged inside the
    file raises ValueError
    with the line named: a count that runs into the next epoch, a record cut inside a
    field or inside its satellite with another line after it, a record its epoch does
    not count (RTKLIB skips that one) and an event whose count runs into the next
    epoch. So do epoch seconds outside 0 to below 60 (RTKLIB carries them into the
    next minute). An epoch with flag 1 (a power failure since the previous epoch) is
    read as an ordinary one, as RTKLIB reads it: the receiver's own indicators on the
    phases it took up again are what says they slipped. The records of an event
    (flags 2 to 6) are skipped: no value is read from them, the slips of a flag-6
    record included. Files outside the implemented profile raise ValueError (see
    `_check_observation_header`); so does a change of the observation types, or a
    scale factor, inside the file, and what would move the station under a caller
    that holds one marker, position and antenna offset for the file: a new site
    occupation (flag 3), and a flag-4 event whose MARKER NAME, APPROX POSITION XYZ
    or ANTENNA: DELTA H/E/N differs from the header's (RTKLIB uses the last one
    stated for the whole run). An event that states the header's observation types
    again changes nothing and is skipped. One that states another time system or
    another unit of signal strength than the header's is refused, since the caller
    took both from the header, and so is a second RINEX VERSION / TYPE record, in
    the header or in an event: the file is then two files in one.
    """
    lines = observation_lines(path) if lines is None else list(lines)
    while lines and not lines[-1].strip():
        lines.pop()
    declared: list[tuple[int, str]] = []
    station = dict.fromkeys(_STATION_RECORDS, (0, ""))  # the header's line of each, numbered
    time_system = unit = ""
    i = 0
    for i, line in enumerate(lines):
        label = line[60:].strip()
        if label == "SYS / # / OBS TYPES":
            declared.append((i + 1, line))
        elif label in station:
            station[label] = (i + 1, line)
        elif label == "TIME OF FIRST OBS":
            time_system = line[48:51].strip()
        elif label == "SIGNAL STRENGTH UNIT":
            unit = line[:20].strip()
        elif label == "END OF HEADER":
            break
    _check_observation_header(lines[: i + 1], signals)
    types = _obs_types(declared)
    # column of each requested signal's C, L, D, S code within its system's record
    columns = []
    for sig in signals:
        codes = types.get(sig[0], [])
        columns.append([codes.index(k + sig[1:]) if k + sig[1:] in codes else None for k in "CLDS"])
    n_sig = len(signals)
    by_time: dict[datetime, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    lost: set[tuple[str, int]] = set()  # satellite and signal index
    last_out: tuple[datetime | None, dict] = (None, {})  # the last epoch the window left out
    while i + 1 < len(lines):
        i += 1
        line = lines[i]
        if not line.startswith(">"):
            if line.strip():  # left behind by an epoch or event count that is too small
                raise ValueError(f"line {i + 1}: a record outside an epoch")
            continue
        try:
            t, flag, count = _parse_epoch_line(line)
        except (ValueError, IndexError) as e:
            reason = e if str(e).startswith("epoch seconds") else "malformed epoch line"
            raise ValueError(f"line {i + 1}: {reason}") from None
        first = i + 1
        records = lines[first : first + max(count, 0)]
        i += len(records)
        if flag > 1:  # event records: header lines or comments follow
            for n, r in enumerate(records, first + 1):
                if _epoch_line(r):
                    raise ValueError(f"line {n}: an event's count runs into the next epoch")
            numbered = list(enumerate(records, first + 1))
            again = _obs_types(
                [(n, r) for n, r in numbered if r[60:].strip() == "SYS / # / OBS TYPES"]
            )
            changed = [system for system, codes in again.items() if codes != types.get(system)]
            for n, r in numbered:
                if r[60:].strip() == "SYS / # / OBS TYPES" and r[0] in changed:
                    raise ValueError(f"line {n}: observation types change inside the file")
            for n, r in numbered:
                label = r[60:].strip()
                if label == "RINEX VERSION / TYPE":
                    raise ValueError(f"line {n}: a second RINEX VERSION / TYPE record")
                if label == "TIME OF FIRST OBS" and r[48:51].strip() not in ("", time_system):
                    raise ValueError(f"line {n}: the time system changes inside the file")
                # no unit stated is dB-Hz to the caller
                restated = label == "SIGNAL STRENGTH UNIT"
                if restated and (r[:20].strip() or "DBHZ") != (unit or "DBHZ"):
                    raise ValueError(f"line {n}: SIGNAL STRENGTH UNIT changes inside the file")
            for n, r in numbered:
                if _scaled(r):
                    raise ValueError(f"line {n}: a scale factor other than 1 inside the file")
            if flag == 3:
                raise ValueError(f"line {first}: a new site occupation (epoch flag 3)")
            for n, r in numbered:
                label = r[60:].strip()
                if flag != 4 or label not in station:
                    continue
                values = []
                for where, text in ((n, r), station[label]):
                    try:
                        values.append(_station_value(label, text))
                    except ValueError:
                        raise ValueError(f"line {where}: malformed {label} record") from None
                if values[0] != values[1]:
                    raise ValueError(f"line {n}: {label} changes inside the file")
            continue
        cut = [n for n, r in enumerate(records) if not _whole(r)]
        if cut or len(records) < count:
            # the file may end inside its last epoch, on a missing or a cut record. A count
            # that runs into the next epoch's line, or a cut record with a line after it, is
            # damage inside the file
            inside = i < len(lines) - 1 or any(r.startswith(">") for r in records)
            if cut and (inside or cut[0] != len(records) - 1):
                raise ValueError(f"line {first + cut[0] + 1}: truncated observation record")
            break  # the file ends inside this epoch
        kept = tlim is None or tlim[0] <= t <= tlim[1]
        before = tlim is not None and t < tlim[0]
        if kept:
            epoch = by_time.setdefault(t, {})
        else:
            # of a repeated satellite the first record counts outside the window too: in
            # this epoch and in one of the same time that follows it at once (an epoch
            # repeated farther on is taken as new, which can only add a flag)
            if last_out[0] != t:
                last_out = (t, {})
            epoch = last_out[1]
        for n, rec in enumerate(records, first + 1):
            if rec[:1] not in types:  # the satellite number is `_whole`'s check
                continue
            sat = f"{rec[0]}{int(rec[1:3]):02d}"
            if sat in epoch:
                continue
            row = np.full((4, n_sig), nan)
            lli = np.zeros(n_sig, dtype=int)
            for j, sig in enumerate(signals):
                if sig[0] != sat[0]:
                    continue
                for k, col in enumerate(columns[j]):
                    if col is None or not (kept or k < 2):
                        continue
                    field = rec[3 + 16 * col : 3 + 16 * col + 14].strip()
                    ind = rec[3 + 16 * col + 14 : 3 + 16 * col + 15].strip()
                    try:
                        value = float(field) if field else 0.0
                        if value != 0.0:  # 0.0 is a missing value, as a blank
                            row[k, j] = value
                            if k == 1:
                                lli[j] = int(ind) if ind else 0
                    except ValueError:
                        raise ValueError(f"line {n}: malformed observation record") from None
                # a lock lost before the window waits for the earliest phase inside it
                if before and lli[j] & 1:
                    lost.add((sat, j))
            if np.isfinite(row[0]).any() or np.isfinite(row[1]).any():
                epoch[sat] = (row, lli)
    epochs = []
    for t in sorted(by_time):
        sats = sorted(by_time[t])
        if not sats:
            continue
        for sat in sats:
            row, lli = by_time[t][sat]
            for j in range(n_sig):
                if (sat, j) in lost and np.isfinite(row[1, j]):
                    lost.remove((sat, j))
                    lli[j] |= 1
        rows = np.array([by_time[t][s][0] for s in sats])  # (n_sat, 4, n_sig)
        ns = (t - GPS_EPOCH).total_seconds()
        week = int(ns // WEEK_S)
        epochs.append(
            Observations(
                week,
                round(ns - week * WEEK_S, 6),
                tuple(sats),
                tuple(signals),
                rows[:, 0],
                rows[:, 1],
                rows[:, 2],
                rows[:, 3],
                np.array([by_time[t][s][1] for s in sats], dtype=int),
            )
        )
    return epochs


def _whole(rec: str) -> bool:
    """An observation record with its satellite, not ending inside an observation field.

    A record that ends at a field boundary reads as whole: its last fields may be blank and
    a writer may leave trailing blanks out.
    """
    if not (rec[:1].isalpha() and rec[1:3].strip().isdigit() and len(rec) >= 3):
        return False
    n = len(rec) - 3
    return n % 16 >= 14 or rec[3 + 16 * (n // 16) :].strip() == ""


def read_rinex_obs(
    path, tlim: tuple[datetime, datetime] | None = None, lines: list[str] | None = None
) -> list[Epoch]:
    """GPS L1 C/A observations (C1C L1C D1C S1C) of a RINEX 3 or 4 observation file.

    The epochs of `read_rinex_observations`, with its input profile, its refusals and
    its time order, as the single-point solver takes them. A blank or 0.0 field is a
    missing value. A satellite without a pseudorange at an epoch is skipped and an
    epoch without satellites dropped; a missing carrier phase, Doppler or C/N0 is
    `nan`. `tlim` bounds the epochs in GPS time.
    """
    epochs = [to_epoch(obs) for obs in read_rinex_observations(path, ("G1C",), tlim, lines)]
    return [e for e in epochs if e.obs]


def _navigation_lines(path) -> tuple[list[str], int]:
    """The lines of a RINEX 3 navigation file and how many of them are its header.

    A header record is known by its label in columns 61 to 80, the END OF HEADER record
    like any other: free text in a comment is no label. Refused are a file that does not
    begin with a RINEX VERSION / TYPE record of version 3 (the records of version 2 and of
    version 4 are laid out otherwise), a file of another kind, such as an observation file,
    and one without an END OF HEADER record. A file that is there but cannot be expanded,
    or is no text, raises ValueError with its name, as `observation_lines` does.
    """
    try:
        with _open_text(path) as f:
            lines = f.read().split("\n")
    except (EOFError, UnicodeDecodeError, gzip.BadGzipFile, zlib.error) as e:
        reason = "not text" if isinstance(e, UnicodeDecodeError) else str(e)
        raise ValueError(f"{path}: {reason}") from None
    try:
        version = float(lines[0][:9]) if lines[0][60:].strip() == "RINEX VERSION / TYPE" else nan
    except ValueError:
        version = nan
    if not 3 <= version < 4:  # nan fails the comparison too
        raise ValueError("a RINEX 3 navigation file is required")
    if lines[0][20:21] != "N":
        raise ValueError("not a RINEX navigation file")
    for i, line in enumerate(lines):
        if line[60:].strip() == "END OF HEADER":
            return lines, i + 1
    raise ValueError("no END OF HEADER record")


_NUMBER = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([EeDd][+-]?\d+)?")
# the largest magnitudes subframe 4 can carry: eight bits, two's complement, at the scale
# factors of IS-GPS-200 table 20-X; a file gives them rounded to five digits
_KLOBUCHAR_MAX = {
    "GPSA": tuple(128 * s for s in (2**-30, 2**-27, 2**-24, 2**-24)),
    "GPSB": tuple(128 * s for s in (2**11, 2**14, 2**16, 2**16)),
}


def _read_iono(header: list[str]) -> Ionosphere | None:
    """The GPS Klobuchar coefficients of a navigation file's header, None without a GPSA
    or GPSB record. Read as RTKLIB reads them: a record is known by its label in columns
    61 to 80, its four coefficients are fields of twelve columns, a blank field is zero,
    the last record of a kind counts, and a kind the header lacks is four zeros. Unlike
    RTKLIB, a field that is no plain number, or a value that no satellite can send, is
    refused: the model would otherwise carry it into every pseudorange."""
    coeffs = {}
    for n, line in enumerate(header, 1):
        if line[60:].strip() == "IONOSPHERIC CORR" and line[:4] in ("GPSA", "GPSB"):
            fields = [line[5 + 12 * i : 17 + 12 * i].strip() for i in range(4)]
            if not all(_NUMBER.fullmatch(v) for v in fields if v):
                raise ValueError(f"line {n}: malformed IONOSPHERIC CORR record")
            values = [float(v.upper().replace("D", "E")) if v else 0.0 for v in fields]
            limits = _KLOBUCHAR_MAX[line[:4]]
            if any(abs(v) > 1.001 * top for v, top in zip(values, limits, strict=True)):
                raise ValueError(f"line {n}: IONOSPHERIC CORR value beyond what GPS sends")
            coeffs[line[:4]] = tuple(values)
    if not coeffs:
        return None
    zeros = (0.0, 0.0, 0.0, 0.0)
    return Ionosphere(coeffs.get("GPSA", zeros), coeffs.get("GPSB", zeros))


def _transmitted(r) -> float | None:
    """The record's transmission time, None for the 0.9999E9 a writer puts where it does
    not know it."""
    ttr = float(r["TransTime"].values)
    return ttr if abs(ttr) < 0.9999e9 else None


def _gps_record(r, prn, toc) -> Ephemeris:
    f = {ours: float(r[theirs].values) for theirs, ours in _NAV_NAMES.items()}
    for k in ("iode", "iodc", "health", "code_l2", "l2p"):
        f[k] = round(f[k])  # RINEX 3.05, 6.9: a bit field is the nearest integer
    return Ephemeris(
        prn=prn,
        wn=round(float(r["GPSWeek"].values)) % 1024,
        ura=ura_index(float(r["SVacc"].values)),
        toc=toc,
        fit=1 if float(r["FitIntvl"].values) > 4 else 0,
        aodo=0,
        ttr=_transmitted(r),
        **f,
    )


def _galileo_record(r, prn, toc) -> Ephemeris | None:
    """A Galileo record, or None for an F/NAV record (RTKLIB keeps I/NAV, data-source bit 9)."""
    if not round(float(r["DataSrc"].values)) & 512:
        return None
    f = {ours: float(r[theirs].values) for theirs, ours in _GAL_NAMES.items()}
    iodnav = round(float(r["IODnav"].values))
    sisa = float(r["SISA"].values)  # m; negative for no accuracy prediction available
    return Ephemeris(
        prn=prn,
        wn=round(float(r["GALWeek"].values)) % 1024,
        code_l2=0,
        # RTKLIB reads no prediction and an SISA over 6 m alike, as an accuracy it excludes
        ura=ura_index(sisa) if 0.0 <= sisa <= 6.0 else 15,
        health=round(float(r["health"].values)),
        iodc=iodnav,
        iode=iodnav,
        l2p=0,
        toc=toc,
        fit=0,
        aodo=0,
        system="E",
        tgd=float(r["BGDe5a"].values),
        tgd2=float(r["BGDe5b"].values),
        ttr=_transmitted(r),
        **f,
    )


_GALILEO_RECORD = re.compile(r"E[ \d]\d \d{4} ")
_GPS_RECORD = re.compile(r"G[ \d]\d \d{4} ")
_FIELD = 19  # columns of a field of a broadcast-orbit line, after four blanks


# the lines of a navigation record after its first (RINEX 3.05, tables A6 to A20; a GLONASS
# record has three up to version 3.04 and four from 3.05 on)
_RECORD_REST = {"G": (7,), "E": (7,), "C": (7,), "J": (7,), "I": (7,), "S": (3,), "R": (3, 4)}
_RECORD_START = re.compile(r"[A-Z][ \d]\d ")
# the fields of each line of a GPS and of a Galileo record that are read (tables A6 and
# A8); what a line holds after them is spare
_RECORD_FIELDS = {"G": (3, 4, 4, 4, 4, 4, 4, 2), "E": (3, 4, 4, 4, 4, 3, 4, 1)}
_FIT_INTERVAL = ("G", 7, 1)  # the one of them a file may leave blank


def _field_without_a_number(record: list[str]) -> tuple[int, int] | None:
    """The first field of a GPS or Galileo record that is read and is not a number in
    all of its nineteen columns, as (line of the record, columns before the field); None
    for a record without one and for a record of another system."""
    system = record[0][0]
    for k, (line, count) in enumerate(zip(record, _RECORD_FIELDS.get(system, ()), strict=False)):
        for j in range(count):
            a = (23 if k == 0 else 4) + _FIELD * j
            field = line[a : a + _FIELD]
            if not field.strip() and (system, k, j) == _FIT_INTERVAL:
                continue
            if len(field) < _FIELD or not _NUMBER.fullmatch(field.strip()):
                return k, a
    return None


def _whole_records(lines: list[str], body: int, path) -> list[str]:
    """The lines of the navigation records from line `body` on, whole records only.

    The parser behind `_load` takes whatever lines follow a record's first one for the
    rest of it and stops reading at an empty line, so the records are framed here, each
    by the number of lines its system's records have. Lines that are empty or blank
    between records are left out, as RTKLIB skips them. A record
    that the end of the file cuts short is left out too, with a line on stderr: a station
    file may be read while it grows, and the parser would fill the missing lines with
    zeros, a health word and an accuracy of 0 among them. A record cut short with more of
    the file after it, and a line that begins no record, are damage inside the file: a
    ValueError names the line.

    The parser also gives the numbers it finds in a line to the fields in order, so a
    field that is blank or cut off moves every later one up, and a line cut inside a
    number reads as another number. Every field of a GPS and of a Galileo record that is
    read must therefore be a number in all of its columns (a writer fills them to the
    last); only a GPS fit interval may be blank. A record with a field that is not is
    left out alone, with a line on stderr, wherever in the file it is.
    """

    def continues(line: str) -> bool:
        return line.startswith("    ") and bool(line.strip())

    out: list[str] = []
    i = body
    while i < len(lines):
        first = lines[i]
        if not first.strip():
            i += 1
            continue
        if not _RECORD_START.match(first):
            raise ValueError(f"line {i + 1}: not the first line of a navigation record")
        allowed = _RECORD_REST.get(first[0])
        most = max(allowed) if allowed else len(lines)
        have = 0
        while have < most and i + 1 + have < len(lines) and continues(lines[i + 1 + have]):
            have += 1
        if allowed and have not in allowed:
            if any(line.strip() for line in lines[i + 1 + have :]):
                raise ValueError(f"line {i + 2 + have}: the record of {first[:3]} is cut short")
            print(
                f"{path}: the record of {first[:3]} at line {i + 1} is cut by the end of the "
                "file and left out",
                file=sys.stderr,
            )
            break
        bad = _field_without_a_number(lines[i : i + 1 + have])
        if bad:
            print(
                f"{path}: the record of {first[:3]} has no number in columns {bad[1] + 1} to "
                f"{bad[1] + _FIELD} of line {i + 1 + bad[0]} and is left out",
                file=sys.stderr,
            )
        else:
            out += lines[i : i + 1 + have]
        i += 1 + have
    return out


def _navigation_text(lines: list[str], body: int, path) -> io.StringIO:
    """The navigation file of `_navigation_lines` as the parser behind `_load` reads every
    record of it.

    Of the header only the first line and the END OF HEADER record are passed on. That
    parser takes the words END OF HEADER anywhere in a line for the header's end and reads
    on from there, so a comment holding them and a second one that begins like a record
    cost the record after them; it refuses a blank ionosphere coefficient and a lowercase
    exponent in a time correction. Nothing of the header is read through it: `_read_iono`
    reads the ionosphere records.

    Only whole records are passed on (`_whole_records`), without their spare fields. A
    Galileo record ends two of its lines in spare fields: the sixth, after IDOT, the data
    sources and the week, and the eighth, after the transmission time. A GPS record ends
    its eighth in two, after the transmission time and the fit interval. A file writes
    them as numbers in some records and leaves them blank, or out, in others, and that
    parser takes one layout per satellite: with both kinds in a file it reads the fields
    after a spare one off in one of them (the accuracy as the health word, or a group
    delay as the accuracy), drops a record, or refuses the file. Without them, every
    record reads the same. For the same reason a GPS fit interval left blank, as one that
    is not known may be, is given as the zero that says so: a GPS record with the blank
    and numbers in the spare fields after it is one that parser drops.

    An exponent written with a lowercase d, which RINEX 3.05 (6.8) allows beside E, e and
    D, becomes a D: that parser reads a record with one as empty.
    """
    records = [line.replace("d", "D") for line in _whole_records(lines, body, path)]
    for i, line in enumerate(records):
        if _GALILEO_RECORD.match(line):
            records[i + 5] = records[i + 5][: 4 + 3 * _FIELD].rstrip()
            records[i + 7] = records[i + 7][: 4 + _FIELD].rstrip()
        elif _GPS_RECORD.match(line):
            last = records[i + 7][: 4 + 2 * _FIELD].rstrip()
            if len(last) <= 4 + _FIELD:  # no fit interval: zero is "not known" (table A6)
                last = f"{last:<{4 + _FIELD}s}{0.0:19.12E}"
            records[i + 7] = last
    return io.StringIO("\n".join([lines[0], lines[body - 1], *records]) + "\n")


def read_rinex_nav(path) -> tuple[list[Ephemeris], Ionosphere | None]:
    """GPS and Galileo ephemerides and Klobuchar coefficients (None without a GPSA or
    GPSB record, see `_read_iono`).

    Galileo keeps the I/NAV records only, the kind RTKLIB's `rnx2rtkp` selects. RTKLIB
    reads both kinds and removes repeats before it selects, which can leave it without
    the I/NAV record of an issue (`orbits.select_ephemeris`).
    """
    lines, body = _navigation_lines(path)
    ds = _load(_navigation_text(lines, body, path))
    ephs = []
    for sv in ds.sv.values:
        recs = ds.sel(sv=sv).dropna(dim="time", how="all")
        name = str(sv).split("_")[0]  # georinex suffixes a second record at the same time
        prn = int(name[1:])
        for t in recs.time.values:
            r = recs.sel(time=t)
            toc = week_tow(t)[1]
            eph = _galileo_record(r, prn, toc) if name[0] == "E" else _gps_record(r, prn, toc)
            if eph is not None:
                ephs.append(eph)
    return ephs, _read_iono(lines[:body])


def write_rinex_observations(
    path,
    epochs: list[Observations],
    marker: str = "PYRX",
    program: str = "pyrx",
    marker_type: str | None = None,
) -> None:
    """Write multi-signal observations as a RINEX 3.05 observation file.

    One `SYS / # / OBS TYPES` record per system (continued on a second line past
    thirteen codes) with the C, L, D and S codes of its
    signals and a `SYS / PHASE SHIFT` line per phase code: the phases are taken as
    already aligned to their band's reference signal, so a code Table A23 shifts
    carries a 0.00000 correction and a reference code a blank one; a `nan` leaves
    its field blank; a nonzero loss-of-lock indicator is written after the phase.
    `marker_type` as in `write_rinex_obs`.
    """
    epochs = [e for e in epochs if e.sats]
    signals = epochs[0].signals if epochs else ()
    _write_observations(path, epochs, signals, marker, program, marker_type, strip=True)


def _fit_hours(eph: Ephemeris) -> float:
    """The curve fit interval of a GPS data set in hours, from its fit interval flag and
    its issue of data, clock (IS-GPS-200N, table 20-XII)."""
    if eph.fit == 0:
        return 4.0
    if 240 <= eph.iodc <= 247:
        return 8.0
    if 248 <= eph.iodc <= 255 or eph.iodc == 496:
        return 14.0
    if 497 <= eph.iodc <= 503 or 1021 <= eph.iodc <= 1023:
        return 26.0
    return 6.0


def write_rinex_nav(
    path,
    ephemerides: list[Ephemeris],
    transmit_tow: dict[int, float] | list[float],
    iono: Ionosphere | None = None,
    program: str = "pyrx",
) -> None:
    """Write decoded GPS ephemerides (and Klobuchar parameters) as a RINEX 3.05 navigation file.

    `transmit_tow` gives the seconds of week of the subframe 1 each ephemeris came from:
    a list with one time per ephemeris, or, with one ephemeris per satellite, a dict by
    PRN. The record's epoch (toc) and week field are those of the data set's own
    week: an ephemeris broadcast in the last hours of a week has its toe and toc in
    the next one (the subframe's week number is the transmission week), and a reader
    that dates toe by the record's week would otherwise place it a week early. The
    transmission time is written in the record's week too, negative in that case.
    """
    out = [
        _line(
            f"{3.05:9.2f}{'':11s}{'N: GNSS NAV DATA':<20s}{'G: GPS':<20s}", "RINEX VERSION / TYPE"
        ),
        _pgm_line(program),
    ]
    if iono is not None:
        for name, coeffs in (("GPSA", iono.alpha), ("GPSB", iono.beta)):
            values = "".join(f"{c:12.4E}" for c in coeffs)  # E as in the records (6.8)
            out.append(_line(f"{name} {values}", "IONOSPHERIC CORR"))
    out.append(_line("", "END OF HEADER"))
    if isinstance(transmit_tow, dict):
        transmit_tow = [transmit_tow[eph.prn] for eph in ephemerides]
    for eph, sent in zip(ephemerides, transmit_tow, strict=True):
        ttr = sent
        w = full_week(eph.wn)
        if eph.toe < ttr - WEEK_S / 2:  # the transmission time is then negative in that week
            w, ttr = w + 1, ttr - WEEK_S
        elif eph.toe > ttr + WEEK_S / 2:
            w, ttr = w - 1, ttr + WEEK_S
        t = gps_datetime(w, eph.toc)
        out.append(
            f"G{eph.prn:02d} {t.year:4d} {t.month:02d} {t.day:02d} {t.hour:02d} {t.minute:02d} "
            f"{t.second:02d}{_e19(eph.af0)}{_e19(eph.af1)}{_e19(eph.af2)}\n"
        )
        rows = [
            (eph.iode, eph.crs, eph.delta_n, eph.m0),
            (eph.cuc, eph.e, eph.cus, eph.sqrt_a),
            (eph.toe, eph.cic, eph.omega0, eph.cis),
            (eph.i0, eph.crc, eph.omega, eph.omega_dot),
            (eph.idot, eph.code_l2, w, eph.l2p),
            (ura_metres(eph.ura), eph.health, eph.tgd, eph.iodc),
            (ttr, _fit_hours(eph), 0.0, 0.0),
        ]
        for row in rows:
            out.append("    " + "".join(_e19(float(v)) for v in row) + "\n")
    Path(path).write_text("".join(out))
