"""What the firmware tests share: the tree's paths, `make`, and the skips for a host without
the cross compiler, the third-party checkouts or the recordings."""

import functools
import hashlib
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest

FIRMWARE = Path(__file__).resolve().parents[1]
REPO = FIRMWARE.parent
THIRD_PARTY = ("cmsis-core", "cmsis-device-h7", "freertos-kernel")

sys.path[:0] = [str(REPO / "fpga"), str(FIRMWARE / "tests" / "host")]
sys.path.append(str(REPO / "fpga" / "model" / "tests"))  # the model's limit cases, after this folder's own
sys.path.append(str(REPO / "pyrx" / "tests"))  # the reader of pyrx's reference tracks

from tb.conftest import env_switch, skip_or_fail  # noqa: F401
from tb.support import PILOT_RECORDING, RECORDING

BUILD = FIRMWARE / "build"


def script_errors_end_a_test():
    """What a scripted far end found wrong in the frames it saw fails the test that made it,
    whether the test asks or not (a test that means to see an error empties the list)."""
    yield
    linklib = sys.modules.get("linklib")
    scripts = list(linklib.SCRIPTS) if linklib else []
    errors = [e for s in scripts for e in s.errors]
    for s in scripts:
        s.errors.clear()  # told once, also for a script that outlives its test
    assert not errors, "\n".join(errors)


_script_errors = pytest.fixture(autouse=True, name="_script_errors")(script_errors_end_a_test)
# what a loop in C is held to: the edge vectors, committed with the model's tests, and the
# streams of record, kept beside the recordings and listed with their digests
VECTORS = REPO / "fpga" / "model" / "tests" / "vectors"
RECORD = "loops/record"
RECORD_DIGESTS = {
    Path(line.split()[1]).stem: line.split()[0]
    for line in (REPO / "fpga" / "model" / "tests" / "streams_of_record.sha256").read_text().splitlines()
}
RECORD_STREAMS = list(RECORD_DIGESTS)
VECTOR_NAMES = sorted(p.stem for p in VECTORS.glob("*.stream"))


def the_streams_and_the_vectors_are_there() -> None:
    """The loops' streams and vectors a build is compared over, counted: a comparison over
    a list that has lost a file passes on what is left."""
    assert len(RECORD_STREAMS) == 37 and len(VECTOR_NAMES) == 38
    assert {name.split("-")[1] for name in RECORD_STREAMS} == {"L1CA", "L5", "E5A"}
    assert {name.split("-")[0] for name in VECTOR_NAMES} == {"l1", "l5", "e5a"}


def make(*args: str) -> subprocess.CompletedProcess:
    """Run make in firmware/ and keep its output; the caller judges the exit status."""
    return subprocess.run(
        ["make", "-C", str(FIRMWARE), f"PYTHON={sys.executable}", *args],
        capture_output=True, text=True, check=False,
    )  # fmt: skip


def needs_cross() -> None:
    if shutil.which("arm-none-eabi-gcc") is None:
        skip_or_fail("arm-none-eabi-gcc not installed")


def needs_qemu() -> None:
    """The core's Cortex-M7 build runs on QEMU's mps2-an500."""
    if shutil.which("qemu-system-arm") is None:
        skip_or_fail("qemu-system-arm not installed")


def needs_submodules() -> None:
    for name in THIRD_PARTY:
        if not any((FIRMWARE / "third_party" / name).glob("*")):
            skip_or_fail(f"firmware/third_party/{name} is not checked out (git submodule update --init)")


def needs_captures() -> None:
    """The playback programs are built with samples of the two recordings."""
    captures = os.environ.get("PYRX_CAPTURES")
    for recording in (RECORDING, PILOT_RECORDING):
        if not (captures and (Path(captures) / recording).is_file()):
            skip_or_fail(f"PYRX_CAPTURES does not name the directory holding {recording}")


def capture_file(captures: Path, name: str) -> Path:
    """Path of a file in the captures directory, as the model's tests name one; the test
    is skipped, or fails under the gate, without it."""
    path = captures / name
    if not path.is_file():
        skip_or_fail(f"recording {name} not found in {captures}")
    return path


def needs_record() -> None:
    """The streams of record, which the excerpts of the service program are cut from."""
    captures = os.environ.get("PYRX_CAPTURES")
    if not (captures and (Path(captures) / RECORD).is_dir()):
        skip_or_fail(f"PYRX_CAPTURES does not name the directory holding {RECORD}")


@functools.cache
def record_stream(name: str) -> Path:
    """The file of a stream of record, its bytes the listed ones; the test is skipped, or
    fails under the gate, without it."""
    captures = os.environ.get("PYRX_CAPTURES")
    path = Path(captures or "") / RECORD / f"{name}.stream"
    if not (captures and path.is_file()):
        skip_or_fail(f"PYRX_CAPTURES does not name the directory holding {RECORD}/{name}.stream")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == RECORD_DIGESTS[name], f"{path} is not the listed stream"
    return path


HOST_HELPERS = ("linklib", "servicelib")


def drives_the_library(module) -> bool:
    """Whether a test module holds one of the host helpers or a class or function of one."""
    return any(
        (v.__name__ if isinstance(v, types.ModuleType) else getattr(v, "__module__", "")) in HOST_HELPERS
        for v in vars(module).values()
    )


def pytest_collection_modifyitems(items) -> None:
    """Every test of a module that drives the link library is a `hostlib` test: the
    sanitizer run selects them by that mark, so a new host test file joins it unasked."""
    for item in items:
        if drives_the_library(item.module):
            item.add_marker("hostlib")
