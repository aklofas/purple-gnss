import os
import sys
from pathlib import Path

import pytest

# the table of the reference sets and the reader of pyrx's reference tracks are kept with
# pyrx's tests; the model's loops are held to the same sets
sys.path.append(str(Path(__file__).resolve().parents[3] / "pyrx" / "tests"))


def env_switch(name: str) -> bool:
    """Whether the environment switch `name` is on: unset, empty and 0 are off."""
    return os.environ.get(name, "") not in ("", "0")


def skip_or_fail(reason: str) -> None:
    """Skip a test that lacks a recording or a tool, or fail it when PYRX_REQUIRE_CAPTURES is
    set: a gate run must not pass by skipping the tests that need them."""
    if env_switch("PYRX_REQUIRE_CAPTURES"):
        pytest.fail(f"{reason} (PYRX_REQUIRE_CAPTURES is set)")
    pytest.skip(reason)


def capture_file(captures: Path, name: str) -> Path:
    """Path of a recording in the captures directory; where it is missing the test is
    skipped, or fails in a gate run (`skip_or_fail`)."""
    path = captures / name
    if not path.is_file():
        skip_or_fail(f"recording {name} not found in {captures}")
    return path


@pytest.fixture
def captures() -> Path:
    """Directory of recordings named by PYRX_CAPTURES; skip when unset."""
    value = os.environ.get("PYRX_CAPTURES")
    if not value or not Path(value).is_dir():
        skip_or_fail("PYRX_CAPTURES not set")
    return Path(value)
