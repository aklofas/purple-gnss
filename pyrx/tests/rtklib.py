"""Run RTKLIB's rnx2rtkp and read its solution and status files, for the reference tests."""

import shutil
import subprocess
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from conftest import skip_or_fail

# RTKLIB single-point mode with the models pyrx applies: GPS only, 15 deg mask, Klobuchar
# from the navigation file, Saastamoinen; ECEF output with the time as week and seconds.
# The status file with its residuals is asked for on the command line (`-y 2`)
SINGLE_CONF = """\
pos1-posmode=single
pos1-elmask=15
pos1-navsys=1
pos1-ionoopt=brdc
pos1-tropopt=saas
pos1-sateph=brdc
out-solformat=xyz
out-outhead=on
out-timesys=gpst
out-timeform=tow
"""


def parse_pos(path) -> list[dict]:
    """Solutions of a `.pos` written with `-t`: time (hh:mm:ss), lat, lon, height, q, ns."""
    out = []
    for line in Path(path).read_text().splitlines():
        if line.startswith("%") or not line.strip():
            continue
        f = line.split()
        out.append(
            {
                "time": f[1][:8],
                "lat": float(f[2]),
                "lon": float(f[3]),
                "height": float(f[4]),
                "q": int(f[5]),
                "ns": int(f[6]),
            }
        )
    return out


def parse_stat_residuals(path) -> dict[int, dict[tuple[int, float], float]]:
    """Pseudorange residuals (m) of the first frequency per GPS PRN from the `$SAT` lines of
    a `.stat` file, each under its epoch (week, time of week to 1 ms)."""
    out: dict[int, dict[tuple[int, float], float]] = {}
    for line in Path(path).read_text().splitlines():
        f = line.split(",")
        if f[0] == "$SAT" and f[3].startswith("G") and int(f[4]) == 1:
            out.setdefault(int(f[3][1:]), {})[(int(f[1]), round(float(f[2]), 3))] = float(f[7])
    return out


def paired_residuals(ours: dict, theirs: dict, count: int) -> tuple[list[float], list[float]]:
    """The residuals of two solutions at the same epochs: for each satellite of `theirs`
    the last `count` epochs both have, as two lists in step. A satellite with fewer in
    common is refused: an RMS over rows that are not the same observations compares
    nothing."""
    a, b = [], []
    for prn, rows in theirs.items():
        common = sorted(set(rows) & set(ours.get(prn, {})))[-count:]
        if len(common) < count:
            raise ValueError(f"G{prn:02d}: {len(common)} epochs in common, {count} wanted")
        a += [ours[prn][k] for k in common]
        b += [rows[k] for k in common]
    return a, b


def rnx2rtkp_single(obs, nav, out_dir) -> tuple[list[dict], dict[int, dict]]:
    """Single-point solutions and pseudorange residuals from rnx2rtkp; skips without the tool."""
    exe = shutil.which("rnx2rtkp")
    if exe is None:
        skip_or_fail("rnx2rtkp not on the path")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pos = out_dir / "fix.pos"
    subprocess.run(
        [exe, "-p", "0", "-t", "-y", "2", "-o", str(pos), str(obs), str(nav)],
        check=True,
        capture_output=True,
    )
    return parse_pos(pos), parse_stat_residuals(pos.with_suffix(".pos.stat"))


def horizontal(a: dict, b: dict) -> float:
    """Horizontal distance (m) between two solutions."""
    dn = (a["lat"] - b["lat"]) * 111.2e3
    de = (a["lon"] - b["lon"]) * 111.2e3 * np.cos(np.radians(b["lat"]))
    return float(np.hypot(dn, de))


def rms(values) -> float:
    v = np.asarray(values, dtype=float)
    return float(np.sqrt(np.mean(v**2)))


def _plain(path, out_dir) -> Path:
    """A copy of a RINEX file decompressed (gzip, Hatanaka) for rnx2rtkp."""
    import hatanaka

    path = Path(path)
    if not path.name.endswith((".gz", ".crx", ".Z")):
        return path
    copy = Path(out_dir) / path.name
    plain = Path(out_dir) / path.name.replace(".crx.gz", ".rnx").replace(".gz", "")
    if plain.exists():
        return plain
    shutil.copyfile(path, copy)
    return Path(hatanaka.decompress_on_disk(copy, delete=True))


def rnx2rtkp_models(
    obs, nav, out_dir, ts: str | None = None, te: str | None = None
) -> tuple[dict[tuple[int, float], dict], dict[tuple[int, float], np.ndarray]]:
    """Single-point solutions with the models of SINGLE_CONF, keyed by (week, tow to 0.1 s).

    Returns the solutions (`xyz` ECEF m, `q`, `ns`) and the ENU velocities of the
    `.stat` file's `$VELACC` lines; skips without the tool.
    """
    exe = shutil.which("rnx2rtkp")
    if exe is None:
        skip_or_fail("rnx2rtkp not on the path")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    conf = out_dir / "single.conf"
    conf.write_text(SINGLE_CONF)
    pos = out_dir / "fix.pos"
    span = [] if ts is None else ["-ts", *ts.split()]
    span += [] if te is None else ["-te", *te.split()]
    obs, nav = _plain(obs, out_dir), _plain(nav, out_dir)
    subprocess.run(
        [exe, "-k", str(conf), "-y", "2", *span, "-o", str(pos), str(obs), str(nav)],
        check=True,
        capture_output=True,
    )
    sols = {}
    for line in pos.read_text().splitlines():
        if line.startswith("%") or not line.strip():
            continue
        f = line.split()
        key = (int(f[0]), round(float(f[1]), 1))
        sols[key] = {"xyz": np.array([float(v) for v in f[2:5]]), "q": int(f[5]), "ns": int(f[6])}
    vel = {}
    for line in pos.with_suffix(".pos.stat").read_text().splitlines():
        f = line.split(",")
        if f[0] == "$VELACC":
            vel[(int(f[1]), round(float(f[2]), 1))] = np.array([float(v) for v in f[4:7]])
    return sols, vel


# RTKLIB single-baseline mode with the models and options pyrx mirrors; the antenna offsets
# are the marker-to-ARP heights, the base position the marker
RTK_CONF = """\
pos1-posmode={mode}
pos1-frequency={freq}
pos1-soltype={soltype}
pos1-elmask=15
pos1-snrmask_r=off
pos1-dynamics=off
pos1-tidecorr=off
pos1-ionoopt=brdc
pos1-tropopt=saas
pos1-sateph=brdc
pos1-navsys={navsys}
pos2-armode=continuous
pos2-arthres=3
pos2-arlockcnt={arlockcnt}
pos2-arelmask=0
pos2-arminfix=10
pos2-elmaskhold=0
pos2-aroutcnt=5
pos2-maxage=30
pos2-slipthres=0.05
pos2-rejionno=30
pos2-niter=1
out-solformat=xyz
out-outhead=on
out-timesys=gpst
out-timeform=tow
ant1-antdelu={rover_up}
ant2-postype=xyz
ant2-pos1={base_x}
ant2-pos2={base_y}
ant2-pos3={base_z}
ant2-antdelu={base_up}
"""


def _rtk_run(rover, base, nav, out_dir, conf, name, ts, te) -> dict[tuple[int, float], dict]:
    exe = shutil.which("rnx2rtkp")
    if exe is None:
        skip_or_fail("rnx2rtkp not on the path")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    conf_path = out_dir / "rtk.conf"
    conf_path.write_text(conf)
    pos = out_dir / f"{name}.pos"
    span = (["-ts", *ts.split()] if ts else []) + (["-te", *te.split()] if te else [])
    rover, base, nav = (_plain(f, out_dir) for f in (rover, base, nav))
    subprocess.run(
        [
            exe,
            "-k",
            str(conf_path),
            "-y",
            "2",
            *span,
            "-o",
            str(pos),
            str(rover),
            str(base),
            str(nav),
        ],
        check=True,
        capture_output=True,
    )
    sols = {}
    for line in pos.read_text().splitlines():
        if line.startswith("%") or not line.strip():
            continue
        f = line.split()
        sols[(int(f[0]), round(float(f[1]), 1))] = {
            "xyz": np.array([float(v) for v in f[2:5]]),
            "q": int(f[5]),
            "ns": int(f[6]),
            "ratio": float(f[14]),
        }
    return sols


def _frequencies(freq: str) -> str:
    """`freq` if it is one the runners accept. RTKLIB's own values go on to `l1+2+3+4+5`;
    on any other it says `invalid option value` on standard error, which the runners do
    not read, and runs its default (two frequencies) with exit status 0."""
    if freq not in ("l1", "l1+2", "l1+2+3"):
        raise ValueError(f"pos1-frequency={freq}: the runners accept l1, l1+2 or l1+2+3")
    return freq


def _direction(soltype: str) -> str:
    """`soltype` if it is a direction the runners accept: RTKLIB runs forward on a value
    it does not know, as it runs its default on an unknown frequency value."""
    if soltype not in ("forward", "backward"):
        raise ValueError(f"pos1-soltype={soltype}: the runners accept forward or backward")
    return soltype


_SYSTEMS = (1, 8, 9).__contains__  # GPS, Galileo, both


def _mode(mode: str) -> str:
    """`mode` if it is one the runners accept. RTKLIB keeps its default, single-point, on a
    value it does not know, with exit status 0, and takes the beginning of a name for the
    name (`s` is single)."""
    if mode not in ("kinematic", "static"):
        raise ValueError(f"pos1-posmode={mode}: the runners accept kinematic or static")
    return mode


def _whole(name: str, value, allowed) -> int:
    """`value` if it is a whole number that `allowed` passes: RTKLIB reads these options
    with atoi, which makes a number of anything, and a `pos1-navsys` of 0 runs GPS and
    GLONASS."""
    if type(value) is not int or not allowed(value):
        raise ValueError(f"{name}={value}: not a value the runners accept")
    return value


def up_offset(delta_enu) -> float:
    """The height of an antenna above its marker, for a station whose east and north
    offsets are zero: the runners hand RTKLIB the up offset alone."""
    east, north, up = delta_enu
    if east != 0.0 or north != 0.0:
        raise ValueError(f"antenna {east} m east, {north} m north: the runners take up alone")
    return float(up)


def rnx2rtkp_rtk(
    rover, base, nav, out_dir, base_xyz, base_up, rover_up, mode="kinematic", freq="l1+2",
    navsys=1, ts=None, te=None, soltype="forward", arlockcnt=0,
) -> dict[tuple[int, float], dict]:  # fmt: skip
    """RTKLIB's relative solutions keyed by (week, tow to 0.1 s): `xyz`, `q`, `ns`, `ratio`.

    `soltype` forward or backward (the filter's direction), `arlockcnt` the updates a
    restarted ambiguity waits before the integer search. `freq` is `l1`, `l1+2` or `l1+2+3`
    (RTKLIB's frequency slots: the second is L2 and E5b, the third L5 and E5a), `mode`
    kinematic or static, `navsys` 1 (GPS), 8 (Galileo) or 9 (both)."""
    conf = RTK_CONF.format(
        mode=_mode(mode), freq=_frequencies(freq), navsys=_whole("pos1-navsys", navsys, _SYSTEMS),
        rover_up=rover_up, base_up=base_up,
        base_x=base_xyz[0], base_y=base_xyz[1], base_z=base_xyz[2], soltype=_direction(soltype),
        arlockcnt=_whole("pos2-arlockcnt", arlockcnt, lambda n: n >= 0),
    )  # fmt: skip
    return _rtk_run(rover, base, nav, out_dir, conf, "fix", ts, te)


def rnx2rtkp_ttff(
    rover, base, nav, out_dir, base_xyz, base_up, rover_up, mode, freq, navsys, starts, length_s
) -> list[float | None]:
    """Time of week of RTKLIB's first fixed epoch when restarted at each start; None if none.

    Each window runs from its start to `length_s` after it, both ends included.
    """
    conf = RTK_CONF.format(
        mode=_mode(mode), freq=_frequencies(freq), navsys=_whole("pos1-navsys", navsys, _SYSTEMS),
        rover_up=rover_up, base_up=base_up,
        base_x=base_xyz[0], base_y=base_xyz[1], base_z=base_xyz[2], soltype="forward",
        arlockcnt=0,
    )  # fmt: skip
    out = []
    for k, ts in enumerate(starts):
        te = (datetime.strptime(ts, "%Y/%m/%d %H:%M:%S") + timedelta(seconds=length_s)).strftime(
            "%Y/%m/%d %H:%M:%S"
        )
        sols = _rtk_run(rover, base, nav, out_dir, conf, f"w{k:02d}", ts, te)
        fixed = sorted(tow for (_, tow), v in sols.items() if v["q"] == 1)
        out.append(fixed[0] if fixed else None)
    return out
