"""What the firmware tests share: the tree's paths, `make`, and the skips for a host without
the cross compiler or without the third-party checkouts."""

import shutil
import subprocess
import sys
from pathlib import Path

FIRMWARE = Path(__file__).resolve().parents[1]
REPO = FIRMWARE.parent
THIRD_PARTY = ("cmsis-core", "cmsis-device-h7", "freertos-kernel")

sys.path.insert(0, str(REPO / "fpga"))

from tb.conftest import env_switch, skip_or_fail  # noqa: F401


def make(*args: str) -> subprocess.CompletedProcess:
    """Run make in firmware/ and keep its output; the caller judges the exit status."""
    return subprocess.run(
        ["make", "-C", str(FIRMWARE), *args], capture_output=True, text=True, check=False
    )


def needs_cross() -> None:
    if shutil.which("arm-none-eabi-gcc") is None:
        skip_or_fail("arm-none-eabi-gcc not installed")


def needs_submodules() -> None:
    for name in THIRD_PARTY:
        if not any((FIRMWARE / "third_party" / name).glob("*")):
            skip_or_fail(f"firmware/third_party/{name} is not checked out (git submodule update --init)")
