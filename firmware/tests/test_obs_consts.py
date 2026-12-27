"""The constants a running receiver's rules are built with in the core are the model's,
written into a header by a generator and committed."""

import re
import subprocess
import sys

from conftest import FIRMWARE
from pyrx import bitsync, lnav
from pyrx.signalspec import SIGNALS

import obslib
from fpgamodel import nav, store
from fpgamodel.loop import GAP_LIMIT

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
