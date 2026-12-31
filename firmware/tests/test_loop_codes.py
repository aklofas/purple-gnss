"""The signals' constants and secondary codes the tracking loops' core is built with are
pyrx's, written into a header by a generator and committed."""

import subprocess
import sys

import pytest
from conftest import FIRMWARE
from pyrx.codes import CA_PERIOD
from pyrx.signalspec import SIGNALS

import corelib

GENERATOR = FIRMWARE / "tools" / "gen_loop_codes.py"
HEADER = FIRMWARE / "core" / "loop_codes.h"
NAMES = ("L1CA", "L5", "E5A")


@pytest.fixture(scope="module")
def core():
    return corelib.Core()


def test_the_header_is_what_the_generator_writes(tmp_path):
    out = tmp_path / "loop_codes.h"
    subprocess.run([sys.executable, str(GENERATOR), str(out)], check=True, capture_output=True)
    assert out.read_bytes() == HEADER.read_bytes()


def test_the_core_has_the_signals_of_the_binding():
    assert corelib.SIGNALS == {name: k for k, name in enumerate(NAMES)}


@pytest.mark.parametrize("name", NAMES)
def test_a_signal_s_constants_are_pyrx_s(name, core):
    spec, got = SIGNALS[name], core.codes(name)
    assert spec.epochs == 1 and CA_PERIOD == 1e-3  # a dump is one code period of 1 ms
    assert (got.carrier, got.chip_rate, got.dll_slope) == (spec.carrier, spec.chip_rate, spec.dll_slope)
    assert got.epoch_chips == spec.code_length
    # by their bits: an axis of -0.0 is not the one of 0.0
    assert (got.data_axis_re.hex(), got.data_axis_im.hex()) == (
        spec.data_axis.real.hex(),
        spec.data_axis.imag.hex(),
    )
    assert got.prns == len(spec.prns) and spec.prns == range(1, got.prns + 1)
    assert got.symbol_epochs == spec.symbol_epochs
    if spec.pilot:
        assert got.n_sec == len(spec.secondary(1)) and got.n_data_sec == len(spec.data_secondary(1))
        assert got.symbol_epochs == got.n_data_sec  # a symbol lasts the data component's code
    else:
        assert (got.n_sec, got.n_data_sec) == (0, 0)


@pytest.mark.parametrize("name", NAMES)
def test_each_secondary_code_is_pyrx_s(name, core):
    spec = SIGNALS[name]
    for prn in spec.prns:
        if spec.pilot:
            assert core.secondary(name, prn) == spec.secondary(prn).tolist(), prn
            assert core.secondary(name, prn, data=True) == spec.data_secondary(prn).tolist(), prn
        else:
            assert core.secondary(name, prn) == [] and core.secondary(name, prn, data=True) == []
    # no code for a PRN the signal does not have
    for prn in (0, len(spec.prns) + 1, 0xFFFFFFFF):
        assert core.secondary(name, prn) is None and core.secondary(name, prn, data=True) is None


def test_the_e5a_pilots_differ_and_the_others_share(core):
    # the table holds one code per satellite only where the satellites' codes differ
    e5a, l5 = SIGNALS["E5A"], SIGNALS["L5"]
    assert len({e5a.secondary(prn).tobytes() for prn in e5a.prns}) == len(e5a.prns)
    assert len({l5.secondary(prn).tobytes() for prn in l5.prns}) == 1
    assert [core.codes(name).sec_codes for name in NAMES] == [0, 1, 36]
    # and each table is as many bytes as its codes' chips
    assert [core.sec_bytes(name) for name in NAMES] == [0, 20, 36 * 100]
    for name in NAMES:
        assert core.sec_bytes(name) == core.codes(name).sec_codes * core.codes(name).n_sec


def test_the_header_names_the_tables_source():
    # as pyrx carries it: the GPS interface specification, and for the Galileo codes the
    # document, its owner and where its terms are kept
    text = " ".join(HEADER.read_text().split())
    for words in (
        "IS-GPS-705",
        "European GNSS (Galileo) Open Service Signal-In-Space Interface Control Document",
        "Tables 22 and 23",
        "European Union",
        "pyrx/src/pyrx/data",
        "NOTICE.txt",
        "tools/gen_loop_codes.py",
    ):
        assert words in text, words
    notice = (FIRMWARE.parent / "pyrx" / "src" / "pyrx" / "data" / "NOTICE.txt").read_text()
    assert "Issue 2.2" in text and "Issue 2.2" in notice
