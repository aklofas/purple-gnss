"""The host tests of the link library once more, with the library built under the address
and undefined-behavior sanitizers: an out-of-bounds access the plain build runs through
stops the run there. And the tracking loops' core under the same sanitizers, over the edge
vectors and a stream of record of each signal: an integer product that overflows or an
index past the ring stops that run. And the link's tests on the library as a program for
the processor has it: optimized, without the debug build's check."""

import functools
import os
import re
import subprocess
import sys

import pytest
from conftest import FIRMWARE, VECTORS, record_stream, skip_or_fail

import corelib
import hostcc
import linklib

TESTS = FIRMWARE / "tests"
# the host tests by their mark, without this file's own; the service program is built from
# its sources and takes nothing from the link's library
HOSTLIB = ("-m", "hostlib", str(TESTS), f"--ignore={TESTS / 'test_sanitized.py'}")
PROGRAM = ("test_service_loops.py", "test_service_obs.py")
GUARD = "test_frames.py::test_a_second_entry_stops_a_debug_build"


def pytest_again(env: dict, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "no:xdist", *args],
        capture_output=True, text=True, check=False, env=os.environ | env, cwd=TESTS,
    )  # fmt: skip


def selected(env: dict, *args: str) -> list[str]:
    """The tests a run with these arguments takes, by collection alone."""
    listed = pytest_again(env, "--collect-only", *args)
    assert listed.returncode == 0, listed.stdout[-3000:] + listed.stderr[-3000:]
    return sorted(line for line in listed.stdout.splitlines() if "::" in line)


def passes(env: dict, *args: str) -> tuple[int, str]:
    """Run the tests once more in `env`: how many passed, none failing, and what the run
    wrote to its error output. A test skipped there for a missing recording skips the
    caller, or fails it under the gate: a run that leaves a test out shows nothing."""
    run = pytest_again(env, *args)
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
    counts = {what: int(n) for n, what in re.findall(r"(\d+) (passed|skipped)", run.stdout.splitlines()[-1])}
    if "skipped" in counts:
        skip_or_fail(f"{counts['skipped']} tests of the run on the other build were skipped")
    return counts["passed"], run.stderr


@functools.cache
def host_tests() -> list[str]:
    return selected({}, *HOSTLIB)


def test_every_module_that_drives_the_library_is_in_the_run():
    # the mark is given by what a module holds; here by what its text imports
    named = [
        path.name
        for path in sorted(TESTS.glob("test_*.py"))
        if path.name != "test_sanitized.py"
        and re.search(r"^(from|import) (linklib|servicelib)\b(?! import [A-Z_, ]+$)", path.read_text(), re.MULTILINE)
    ]
    assert len(named) >= 14 and set(PROGRAM) < set(named)
    assert host_tests() == selected({}, *named)
    assert GUARD in host_tests()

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


def test_a_test_s_own_program_is_built_with_the_makefile_s_compiler_and_flags():
    cc, sanitize = hostcc.words()
    assert cc[1:] == ("-std=c11", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off")
    assert sanitize == ("-g", "-fsanitize=address,undefined,float-cast-overflow", "-fno-sanitize-recover=all")
    by_name = re.compile(r"""\[\s*["'](cc|gcc|clang)["']""")  # a command that begins with a compiler's name
    assert [p.name for p in sorted([*TESTS.glob("*.py"), *TESTS.glob("*/*.py")]) if by_name.search(p.read_text())] == []
    # the co-simulation's programs, the passes', the identity pass's and the service's, run
    # under the sanitizers
    cosim = (TESTS / "test_cosim.py").read_text()
    assert cosim.count("sanitize=True") == cosim.count("host_cc(") == 3


def test_the_host_tests_pass_under_the_sanitizers():
    runtime = _sanitizer_runtime()
    env = {
        "LINK_LIB": str(linklib.build("host-lib-sanitize")),
        "HOST_SANITIZE": "1",  # the service program is built under them too
        "LD_PRELOAD": runtime,
        # the interpreter's own allocations at exit are not this library's leaks
        "ASAN_OPTIONS": "detect_leaks=0",
    }
    passed, _ = passes(env, *HOSTLIB)
    assert passed == len(host_tests()) > 300


def test_the_link_s_tests_pass_on_the_library_as_a_program_has_it(tmp_path):
    # the debug build's check stops a second entry; without it that one test has no end
    link = [test for test in host_tests() if not test.startswith(PROGRAM)]
    env = {"LINK_LIB": str(linklib.build("host-lib-release"))}
    said = subprocess.run(["make", "-C", str(FIRMWARE), "-n", "host-lib-release", f"BUILD={tmp_path}"],
                          check=True, capture_output=True, text=True).stdout  # fmt: skip
    (command,) = (line for line in said.splitlines() if "-o " in line)
    assert " -O2 " in command and "LINK_DEBUG" not in command and " -Werror " in command
    passed, _ = passes(env, *HOSTLIB, *(f"--ignore={TESTS / name}" for name in PROGRAM), f"--deselect={GUARD}")
    assert passed == len(link) - 1 > 290


def _sanitizer_runtime() -> str:
    runtime = subprocess.run(
        [hostcc.words()[0][0], "-print-file-name=libasan.so"], capture_output=True, text=True, check=True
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
    runtime = _sanitizer_runtime()
    library = corelib.library("libcore_san.so", "core-lib-sanitize")
    env = {"OBS_LIB": str(library), "LD_PRELOAD": runtime, "ASAN_OPTIONS": "detect_leaks=0"}
    # the file's cases are other ones on this library: counted in the same environment
    cases = selected(env, "test_obs_host.py")
    with_data = [case for case in cases if "without_data" not in case]
    assert 0 < len(cases) - len(with_data) < 10 < len(with_data)
    passed, said = passes(env, "test_obs_host.py", "-k", "not without_data")
    assert passed == len(with_data) > 500
    assert "runtime error" not in said and "AddressSanitizer" not in said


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
# the smallest sum of 32 bits, whose size no such integer holds, in each place of a dump
small = -2**31
for tap in range(8):
    loop = corelib.Loop(core, corelib.config("L5", 18, 24e6, 0.0, 100.0))
    for k in range(1, 4):
        loop.update([0, 0, 1000 * int(sec[k - 1]), 0, 0, 0, 0, 0])
    sums = [0] * 8
    sums[tap] = small
    r = loop.update(sums)
    assert (r.ended, r.epoch) == (4, 3), (tap, r.ended, r.epoch)
# and with more lost dumps than a loop rides through before it: the lost dumps end the
# track, and the sums are not looked at
loop = corelib.Loop(core, corelib.config("L5", 18, 24e6, 0.0, 100.0))
loop.update([0, 0, 1000, 0, 0, 0, 0, 0])
r = loop.update([small] * 8, 101)
print("the smallest", r.ended, r.epoch, r.gap)
""")
    assert run.returncode == 0, run.stderr[-2000:]
    # (a track the lost dumps end keeps its last dump's number)
    assert run.stdout == "ran through 4\nthe smallest 2 1 101\n", run.stdout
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


FAULTS = {
    "a sum past 32 bits": ("int32_t top = INT32_MAX; int32_t r = top + argc;", "signed integer overflow"),
    "a shift by the width": ("uint32_t one = 1u; int32_t r = (int32_t)(one << (31 + argc));",
                             "shift exponent 32 is too large"),
    "a double no integer holds": ("double big = 1e30 * argc; int32_t r = (int64_t)big != 0;",
                                  "outside the range of representable values"),
}  # fmt: skip


@pytest.mark.parametrize("fault", FAULTS)
def test_the_sanitizers_stop_each_kind_of_undefined_arithmetic(fault, tmp_path):
    # the control above is the address half; this is the other, on the flags of the build
    _sanitizer_runtime()
    lines, said = FAULTS[fault]
    source = tmp_path / "fault.c"
    source.write_text(
        f"#include <stdint.h>\nint main(int argc, char **argv)\n{{\n    (void)argv;\n    {lines}\n"
        "    return r == 12345;\n}\n"
    )
    hostcc.host_cc("-o", tmp_path / "fault", source, sanitize=True)
    run = subprocess.run([str(tmp_path / "fault")], capture_output=True, text=True, check=False)
    assert run.returncode != 0 and "runtime error" in run.stderr and said in run.stderr, run.stderr[-2000:]
    hostcc.host_cc("-o", tmp_path / "plain", source)
    assert subprocess.run([str(tmp_path / "plain")], check=False).returncode == 0


def test_the_sanitized_core_checks_its_conversions_of_doubles():
    library = corelib.library("libcore_san.so", "core-lib-sanitize")
    wanted = subprocess.run(["nm", "-D", "--undefined-only", str(library)], check=True, capture_output=True, text=True)
    for handler in ("float_cast_overflow", "mul_overflow", "shift_out_of_bounds"):
        assert f"__ubsan_handle_{handler}" in wanted.stdout, handler
    assert "__asan_report_load" in wanted.stdout
