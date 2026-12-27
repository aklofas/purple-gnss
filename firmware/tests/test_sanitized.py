"""The host tests of the link library once more, with the library built under the address
and undefined-behavior sanitizers: an out-of-bounds access the plain build runs through
stops the run there. And the tracking loops' core under the same sanitizers, over the edge
vectors and a stream of record of each signal: an integer product that overflows or an
index past the ring stops that run."""

import os
import re
import subprocess
import sys

from conftest import FIRMWARE, VECTORS, record_stream, skip_or_fail

import corelib
import linklib

# run with the sanitized library's path, the vectors' directory and streams' paths: every
# file through the core, each result field for field against the file
CORE_RUN = """
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import corelib
from fpgamodel import stream
core = corelib.Core(Path(sys.argv[2]))
# a signal just past the last is refused before a table is read with it
assert core.refuses(corelib.Config(len(corelib.SIGNALS), 1, 24e6, 0.0, 0.0, 45.0, False))
assert core.refuses(corelib.Config(-1, 1, 24e6, 0.0, 0.0, 45.0, False))
files = sorted(Path(sys.argv[3]).glob("*.stream")) + [Path(p) for p in sys.argv[4:]]
records = 0
for path in files:
    header, want = stream.read(path)
    assert corelib.first_difference(core.replay(header, want), want) is None, path.name
    records += len(want)
print(f"{len(files)} files, {records} records")
"""


def test_the_host_tests_pass_under_the_sanitizers():
    if os.environ.get("LINK_LIB"):
        return  # this is the sanitizer's own run
    runtime = _sanitizer_runtime()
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


def _sanitizer_runtime() -> str:
    runtime = subprocess.run(
        ["cc", "-print-file-name=libasan.so"], capture_output=True, text=True, check=True
    ).stdout.strip()
    if not os.path.isabs(runtime):
        skip_or_fail("the compiler has no address sanitizer runtime")
    return runtime


def test_the_core_runs_clean_under_the_sanitizers():
    runtime = _sanitizer_runtime()
    library = corelib.library("libcore_san.so", "core-lib-sanitize")
    streams = [record_stream(name) for name in ("parked-L1CA-29", "parked-L5-18", "parked-E5A-11")]
    env = os.environ | {"LD_PRELOAD": runtime, "ASAN_OPTIONS": "detect_leaks=0"}
    run = subprocess.run(
        [sys.executable, "-c", CORE_RUN, str(FIRMWARE / "tests" / "host"), str(library),
         str(VECTORS), *map(str, streams)],
        capture_output=True, text=True, check=False, env=env,
    )  # fmt: skip
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
    counted = re.fullmatch(r"(\d+) files, (\d+) records\n", run.stdout)
    assert counted and int(counted[1]) == 41 and int(counted[2]) > 100_000, run.stdout
    assert "runtime error" not in run.stderr and "AddressSanitizer" not in run.stderr


def test_the_receiver_s_rules_pass_under_the_sanitizers():
    # the host tests of the decode, the store, the observations, the fix and the log once
    # more on the sanitized build, two of the sessions of record among them: a field read
    # past a word, a bit past the ring, a satellite past the store's places, a slot past
    # the receiver's, a sum past 64 bits, a row past the fix's or a byte past a frame
    # stops the run
    if os.environ.get("OBS_LIB"):
        return  # this is the sanitizer's own run
    runtime = _sanitizer_runtime()
    library = corelib.library("libcore_san.so", "core-lib-sanitize")
    env = os.environ | {"OBS_LIB": str(library), "LD_PRELOAD": runtime, "ASAN_OPTIONS": "detect_leaks=0"}
    run = subprocess.run(
        [sys.executable, "-m", "pytest", str(FIRMWARE / "tests" / "test_obs_host.py"), "-q",
         "-p", "no:cacheprovider", "-p", "no:xdist", "-k", "not without_data"],
        capture_output=True, text=True, check=False, env=env,
    )  # fmt: skip
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
    passed = re.search(r"(\d+) passed", run.stdout)
    assert passed and int(passed[1]) >= 310 and "skipped" not in run.stdout, run.stdout[-500:]
    assert "runtime error" not in run.stderr and "AddressSanitizer" not in run.stderr


def _sanitized(script: str) -> subprocess.CompletedProcess:
    """A script on the sanitized core: its arguments are the binding's directory and the
    library."""
    runtime = _sanitizer_runtime()
    library = corelib.library("libcore_san.so", "core-lib-sanitize")
    env = os.environ | {"LD_PRELOAD": runtime, "ASAN_OPTIONS": "detect_leaks=0"}
    return subprocess.run(
        [sys.executable, "-c", script, str(FIRMWARE / "tests" / "host"), str(library)],
        capture_output=True, text=True, check=False, env=env,
    )  # fmt: skip


def test_sums_far_past_the_channel_s_limit_overflow_nothing():
    # a sum of 2^31 - 1 in a pilot's 20 ms sum, far past the channel's 2^24, would overflow
    # a product: the track ends at the first such dump and no product is formed
    run = _sanitized("""
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import corelib
from pyrx.signalspec import SIGNALS
core = corelib.Core(Path(sys.argv[2]))
sec = SIGNALS["L5"].secondary(18)
loop = corelib.Loop(core, corelib.config("L5", 18, 24e6, 0.0, 100.0))
big = 2**31 - 1
for k in range(1, 1600):
    chip = int(sec[(k - 1) % len(sec)])
    r = loop.update([0, 0, (big if k > 1500 else 1000) * chip, big if k > 1500 else 0, 0, 0, 0, 0])
    assert (r.ended != 0) == (k > 1500) and r.epoch == min(k, 1500), k
print("ran through", r.ended)
""")
    assert run.returncode == 0 and run.stdout == "ran through 4\n", run.stderr[-2000:]
    assert "runtime error" not in run.stderr and "AddressSanitizer" not in run.stderr


def test_the_sanitizers_see_a_fault_in_the_core():
    # the runs above show nothing unless the build would stop on a fault: an update given
    # four sums where it reads eight
    run = _sanitized("""
import ctypes
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import corelib
core = corelib.Core(Path(sys.argv[2]))
loop = corelib.Loop(core, corelib.config("L1CA", 1, 24e6, 6.0e6, 0.0))
libc = ctypes.CDLL(None)
libc.malloc.restype = ctypes.c_void_p
four = ctypes.cast(libc.malloc(16), ctypes.POINTER(ctypes.c_int32))
for i in range(4):
    four[i] = 1000
result = corelib.Result()
core.lib.loop_update(loop.state, four, 0, ctypes.byref(result))
print("ran through")
""")
    assert run.returncode != 0 and "ran through" not in run.stdout
    assert "heap-buffer-overflow" in run.stderr, run.stderr[-2000:]
