"""The constants a running receiver's rules are built with in the core are the model's,
written into a header by a generator and committed."""

import ctypes
import re
import subprocess
import sys

import pytest
from conftest import FIRMWARE
from pyrx import bitsync, lnav
from pyrx.signalspec import SIGNALS

import corelib
import obslib
from fpgamodel import fix, nav, obslog, store
from fpgamodel import obs as rules
from fpgamodel.loop import GAP_LIMIT
from hostcc import host_cc

GENERATOR = FIRMWARE / "tools" / "gen_obs_consts.py"
HEADER = FIRMWARE / "core" / "obs_consts.h"


def defined() -> dict[str, str]:
    return dict(re.findall(r"^#define (\w+)\s+(\S+)", HEADER.read_text(), re.MULTILINE))


def test_the_header_is_what_the_generator_writes(tmp_path):
    out = tmp_path / "obs_consts.h"
    subprocess.run([sys.executable, str(GENERATOR), str(out)], check=True, capture_output=True)
    assert out.read_bytes() == HEADER.read_bytes()


def test_the_values_are_the_model_s():
    # read back from the committed text, a few of each kind
    d = defined()
    assert int(d["NAV_BIT_START"].rstrip("u")) == nav.BIT_START == 1500
    assert int(d["NAV_SYNC_WINDOW"].rstrip("u")) == bitsync.SYNC_WINDOW
    assert float(d["NAV_MIN_EDGE_CONTRAST"]) == bitsync.MIN_EDGE_CONTRAST
    assert int(d["NAV_HISTORY_BITS"].rstrip("u")) == nav.HISTORY_BITS
    assert int(d["NAV_PREAMBLE"].rstrip("u"), 16) == int("".join(map(str, lnav.PREAMBLE)), 2)
    assert int(d["NAV_EV_RESTART"].rstrip("u")) == nav.NAV_EV_RESTART
    assert int(d["EVT_DATA_SET"]) == store.EVT_DATA_SET


def test_the_observations_values_are_the_model_s():
    d = defined()
    assert int(d["OBS_HISTORY"].rstrip("u")) == rules.HISTORY == 16
    assert int(d["OBS_TRAVEL_MS"]) == rules.TRAVEL_MS and int(d["OBS_AGREE_MS"]) == rules.AGREE_MS
    assert float(d["OBS_TURN_LIMIT"]) == rules.TURN_LIMIT
    # a value no short decimal names is written by its bits
    assert float.fromhex(d["OBS_M_PER_MS"]) == rules.M_PER_MS == 299792.458
    assert float.fromhex(d["OBS_NEAR_WRAP"]) == rules.NEAR_WRAP
    assert int(d["OBS_CAUSE_NAMED"].rstrip("u")) == rules.CAUSE_NAMED
    assert int(d["OBS_NO_WEEK"].rstrip("u"), 16) == obslog.NO_WEEK
    assert int(d["OBS_FLAG_PHASE"]) == obslog.FLAG_PHASE
    assert int(d["EVT_SET_LATE"]) == rules.EVT_SET_LATE


def test_a_signal_has_one_code_for_the_loops_the_observations_and_the_log():
    d = defined()
    for name, chips in (("L1CA", 1023), ("L5", 10230), ("E5A", 10230)):
        assert corelib.SIGNALS[name] == obslog.SIGNAL_CODES[name]
        assert int(d[f"OBS_CHIPS_{name}"].rstrip("u")) == chips
        assert rules.code_units(name) == 4 * chips << 32
    assert list(rules.SYSTEMS) == sorted(rules.SYSTEMS, key=obslog.SIGNAL_CODES.get)


def test_the_fix_s_values_are_the_model_s():
    d, text = defined(), HEADER.read_text()
    assert [int(d[f"FIX_{name}"]) for name in ("OK", "FEW", "GDOP", "RESIDUAL", "DIVERGED")] == [
        fix.FIX_OK, fix.FIX_FEW, fix.FIX_GDOP, fix.FIX_RESIDUAL, fix.FIX_DIVERGED,
    ]  # fmt: skip
    assert float.fromhex(d["FIX_MASK"]) == fix.MASK and float(d["FIX_MAX_GDOP"]) == fix.FIX_MAX_GDOP
    assert float.fromhex(d["FIX_F_REL"].strip("()")) == fix.F_REL < 0.0
    assert float.fromhex(d["FIX_LAMBDA_L1"]) == fix.LAMBDA_L1
    assert int(d["FIX_SIGNAL_GALILEO"].rstrip("u")) == obslog.SIGNAL_CODES["E1"]
    assert int(d["FIX_MAX_PRN"].rstrip("u")) == fix.MAX_PRN

    def table(name: str) -> list[float]:
        return [
            float(v)
            for v in re.search(rf"{name}\[\d+\] = \{{([^}}]+)\}}", text)[1].split(",")
            if v.strip()
        ]

    assert table("FIX_URA_BOUNDS") == list(fix.URA_BOUNDS)
    assert table("FIX_CHI2") == list(fix._CHI2[:32])
    assert table("FIX_IONO_DEFAULT") == [*fix.IONO_DEFAULT.alpha, *fix.IONO_DEFAULT.beta]


def test_the_log_s_values_are_the_model_s():
    d = {
        name: int(value.rstrip("u"), 0)
        for name, value in defined().items()
        if name.startswith("OLOG_")
    }
    assert d.pop("OLOG_SYNC") == obslog.SYNC == 0xA5
    assert d.pop("OLOG_FORMAT") == obslog.FORMAT
    assert d.pop("OLOG_OVERHEAD") == obslog.OVERHEAD == len(obslog.frame(1, b""))
    for kind in ("HEADER", "EPOCH", "BLOCK", "FIX", "EVENT"):
        assert d.pop(f"OLOG_REC_{kind}") == getattr(obslog, f"REC_{kind}")
    sizes = {"HEADER": obslog.HEADER, "EPOCH": obslog.EPOCH, "CELL": obslog.OBSERVATION,
             "BLOCK": obslog.BLOCK, "FIX": obslog.FIX, "EVENT": obslog.EVENT}  # fmt: skip
    for name, dtype in sizes.items():
        assert d.pop(f"OLOG_{name}_BYTES") == dtype.itemsize
    assert d == {}
    assert obslog.epoch_dtype(3).itemsize == obslog.EPOCH.itemsize + 3 * obslog.OBSERVATION.itemsize


def test_the_parity_masks_are_the_table_s():
    text = HEADER.read_text()
    masks = [int(m, 16) for m in re.findall(r"0x([0-9A-F]{6})u", text.split("NAV_PARITY_TAPS")[1])]
    flags = [int(f) for f in re.search(r"NAV_PARITY_D29\[6\] = \{([\d, ]+)\}", text)[1].split(",")]
    assert len(masks) == len(flags) == len(lnav._PARITY) == 6
    for mask, flag, (start, taps) in zip(masks, flags, lnav._PARITY, strict=True):
        assert [24 - k for k in range(23, -1, -1) if mask >> k & 1] == list(taps)
        assert flag == (start == 29)


def test_the_store_has_a_place_for_every_satellite_of_the_binding():
    d = defined()
    places = {"G": int(d["EPH_GPS_PRNS"].rstrip("u")), "E": int(d["EPH_GALILEO_PRNS"].rstrip("u"))}
    assert places == obslib.PRNS
    assert places == {"G": len(SIGNALS["L1CA"].prns), "E": len(SIGNALS["E1"].prns)}


def test_the_gap_a_decoder_rides_through_is_a_loop_s():
    # the decode takes the loops' limit from their header: one number for both
    loop_h = (FIRMWARE / "core" / "loop.h").read_text()
    assert int(re.search(r"#define LOOP_GAP_LIMIT (\d+)u", loop_h)[1]) == GAP_LIMIT
    assert "LOOP_GAP_LIMIT" in (FIRMWARE / "core" / "nav.c").read_text()
    assert "GAP_LIMIT" not in HEADER.read_text()


@pytest.mark.parametrize("slots", [1, 2, 32])
def test_the_log_s_largest_frame_holds_every_kind_whatever_the_slots(tmp_path, slots):
    # with one slot a fix is longer than an epoch with its cells
    core = FIRMWARE / "core"
    source = tmp_path / "most.c"
    source.write_text(
        '#include "olog.h"\n'
        "size_t most(void) { return OLOG_MAX; }\n"
        "size_t fix_in_most(void) { static const struct fix f; uint8_t out[OLOG_MAX];"
        " return olog_fix(out, sizeof out, &f); }\n"
        "size_t epoch_in_most(void) { static struct obs_epoch e; uint8_t out[OLOG_MAX];"
        " e.count = OBS_SLOTS; return olog_epoch(out, sizeof out, &e); }\n"
    )
    library = tmp_path / "libmost.so"
    host_cc("-fPIC", "-shared", f"-DOBS_SLOTS={slots}", f"-I{core}", "-o", library, source, core / "olog.c")
    lib = ctypes.CDLL(str(library))
    fix_bytes = 8 + obslog.FIX.itemsize
    epoch_bytes = 8 + obslog.EPOCH.itemsize + slots * obslog.OBSERVATION.itemsize
    assert (lib.fix_in_most(), lib.epoch_in_most()) == (fix_bytes, epoch_bytes)
    assert lib.most() == max(fix_bytes, epoch_bytes)
