"""The host tests of the link library once more, with the library built under the address
and undefined-behavior sanitizers: an out-of-bounds access the plain build runs through
stops the run there."""

import os
import re
import subprocess
import sys

from conftest import FIRMWARE, skip_or_fail

import linklib


def test_the_host_tests_pass_under_the_sanitizers():
    if os.environ.get("LINK_LIB"):
        return  # this is the sanitizer's own run
    runtime = subprocess.run(
        ["cc", "-print-file-name=libasan.so"], capture_output=True, text=True, check=True
    ).stdout.strip()
    if not os.path.isabs(runtime):
        skip_or_fail("the compiler has no address sanitizer runtime")
    library = linklib.build(sanitize=True)
    env = os.environ | {
        "LINK_LIB": str(library),
        "LD_PRELOAD": runtime,
        # the interpreter's own allocations at exit are not this library's leaks
        "ASAN_OPTIONS": "detect_leaks=0",
    }
    run = subprocess.run(
        [sys.executable, "-m", "pytest", str(FIRMWARE / "tests"), "-m", "hostlib", "-q",
         "-p", "no:cacheprovider"],
        capture_output=True, text=True, check=False, env=env,
    )  # fmt: skip
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
    passed = re.search(r"(\d+) passed", run.stdout)
    assert passed and int(passed[1]) >= 30 and "skipped" not in run.stdout, run.stdout[-500:]
