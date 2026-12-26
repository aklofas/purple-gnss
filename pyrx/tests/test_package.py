import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import skip_or_fail

import pyrx

# modules of the signal chain, the synthesizer and the plots; the positioning and RINEX
# modules (orbits, pvt, rtk, rinex, models) must load none of them
SIGNAL_CHAIN = {
    "acquisition",
    "tracking",
    "codes",
    "correlator",
    "samples",
    "bitsync",
    "navdecode",
    "observables",
    "_obstime",
    "_obsquality",
    "lnav",
    "signalspec",
    "synth",
    "plots",
}


def test_version():
    assert pyrx.__version__ == "0.1.0"


def test_ruff_is_clean():
    ruff = shutil.which("ruff", path=str(Path(sys.executable).parent))
    if ruff is None:
        skip_or_fail("ruff not installed")
    root = Path(__file__).resolve().parents[1]
    run = subprocess.run(
        [ruff, "check", "--no-cache", str(root)], capture_output=True, text=True, check=False
    )
    assert run.returncode == 0, run.stdout


def test_a_missing_ruff_skips_and_fails_under_the_gate(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda *args, **kwargs: None)
    for off in (None, "", "0"):
        if off is None:
            monkeypatch.delenv("PYRX_REQUIRE_CAPTURES", raising=False)
        else:
            monkeypatch.setenv("PYRX_REQUIRE_CAPTURES", off)
        with pytest.raises(pytest.skip.Exception):
            test_ruff_is_clean()
    monkeypatch.setenv("PYRX_REQUIRE_CAPTURES", "1")
    # a skip is caught too: left to pass through, it would end this test as skipped
    with pytest.raises((pytest.fail.Exception, pytest.skip.Exception), match="ruff") as raised:
        test_ruff_is_clean()
    assert isinstance(raised.value, pytest.fail.Exception)


@pytest.mark.parametrize("module", ["pyrx.orbits", "pyrx.pvt", "pyrx.rtk", "pyrx.rinex", "pyrx.models"])
def test_positioning_does_not_load_the_signal_chain(module):
    code = f"import sys, {module}; print(*sorted(m for m in sys.modules if m.startswith('pyrx.')))"
    run = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
    loaded = {m.removeprefix("pyrx.") for m in run.stdout.split()}
    assert not loaded & SIGNAL_CHAIN, sorted(loaded & SIGNAL_CHAIN)
