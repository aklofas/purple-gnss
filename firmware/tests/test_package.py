import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import FIRMWARE, skip_or_fail


def test_ruff_is_clean():
    ruff = shutil.which("ruff", path=str(Path(sys.executable).parent))
    if ruff is None:
        skip_or_fail("ruff not installed")
    run = subprocess.run(
        [ruff, "check", "--no-cache", str(FIRMWARE)], capture_output=True, text=True, check=False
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
