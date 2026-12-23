"""cocotb benches as pytest tests: build once per (toplevel, sources, parameters), then run
one cocotb test case per pytest function. SIM selects the simulator (icarus, verilator).

A bench declares its schedule once, as BUILDS in its test file: build name to (top level,
parameters, cases). `schedule` turns it into pytest parameters and `run_scheduled` runs one;
`test_cases_listed.py` checks that every cocotb case of the bench is in it. The RTL files
are listed once too, in rtl/sources.txt, for the benches and the board build.

Cases on the recordings are skipped here, at the pytest level, unless PYRX_CAPTURES names
their directory (failed instead when PYRX_REQUIRE_CAPTURES is set, so that a gate run
cannot pass by skipping them): a case must not skip inside the simulator (cocotb runs a
case named by `testcase=` whatever its `skip=` says), and `run_cocotb` fails if one does.

The switches (PYRX_REQUIRE_CAPTURES, FPGA_SLOW, WAVES) are on at any value but 0 and the
empty one. cocotb reads WAVES as well and by its own words (1, yes, y, on, true, enable):
set it to 1."""

import functools
import hashlib
import os
import subprocess
from importlib.metadata import version
from pathlib import Path
from xml.etree import ElementTree

import pytest
from cocotb_tools.runner import Runner, get_results, get_runner

from tb.support import PILOT_RECORDING, RECORDING

TB = Path(__file__).resolve().parent
FPGA = TB.parent
RTL = FPGA / "rtl"
SIM = os.environ.get("SIM", "icarus")
# every RTL file, a module after the ones it instantiates
RTL_SOURCES = [RTL / name for name in (RTL / "sources.txt").read_text().split()]
# the modules' defaults are 10,230-chip code memories and the data code; the small set keeps
# the two parameters tested
SMALL = {"CODE_LEN": 1023, "DATA_CODE": 0}

CAPTURES = os.environ.get("PYRX_CAPTURES")
if CAPTURES:
    # the simulator runs in its own directory, so a relative path has to be made absolute here
    CAPTURES = os.environ["PYRX_CAPTURES"] = str(Path(CAPTURES).resolve())
needs_captures = pytest.mark.needs_captures  # a case on the recording (see pytest.ini)
needs_pilot_captures = pytest.mark.needs_captures(PILOT_RECORDING)  # on the L5 band recording


def env_switch(name: str) -> bool:
    """Whether the environment switch `name` is on: unset, empty and 0 are off."""
    return os.environ.get(name, "") not in ("", "0")


def skip_or_fail(reason: str) -> None:
    """Skip a case that lacks a recording or a tool, or fail it when PYRX_REQUIRE_CAPTURES is
    set: a gate run must not pass by skipping the cases that need them."""
    if env_switch("PYRX_REQUIRE_CAPTURES"):
        pytest.fail(f"{reason} (PYRX_REQUIRE_CAPTURES is set)")
    pytest.skip(reason)


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    # before any fixture: a build is not worth making for a case that cannot run. A case can
    # carry the marker once per recording it needs
    for marker in item.iter_markers("needs_captures"):
        recording = marker.args[0] if marker.args else RECORDING
        if not (CAPTURES and (Path(CAPTURES) / recording).is_file()):
            skip_or_fail(
                f"PYRX_CAPTURES does not name the directory holding the recording {recording}"
            )

_built: dict[tuple[Path, str], Runner] = {}
BUILT_FROM = "built-from"  # in a build directory: the digest of what it was built from


def build_dir_for(toplevel: str, sources: list[Path], parameters: dict) -> Path:
    """One build directory per (toplevel, sources, parameters, simulator, WAVES): the waves
    dump module is compiled in only at build time, so a WAVES toggle must not reuse a build."""
    key = (toplevel, tuple(str(s) for s in sources), tuple(sorted(parameters.items())), SIM, waves())
    digest = hashlib.sha1(repr(key).encode()).hexdigest()[:8]
    return TB / "sim_build" / f"{toplevel}-{SIM}-{digest}"


def waves() -> bool:
    return env_switch("WAVES")


@functools.cache
def tools_version() -> str:
    """The simulator's and cocotb's versions. An environment made again brings newer ones
    and leaves the build directories, whose images the older tools made."""
    command = ["iverilog", "-V"] if SIM == "icarus" else [SIM, "--version"]
    banner = subprocess.run(command, capture_output=True, text=True, check=True).stdout
    return f"{banner.splitlines()[0]}, cocotb {version('cocotb')}"


def sources_digest(sources: list[Path]) -> str:
    """A digest of what a build was made from: the tools' versions and the sources'
    contents."""
    digest = hashlib.sha1(tools_version().encode())
    for source in sources:
        digest.update(Path(source).read_bytes())
    return digest.hexdigest()


def image_path(build_dir: Path, toplevel: str) -> Path:
    """The file a build leaves for the simulator to run."""
    return build_dir / ("sim.vvp" if SIM == "icarus" else toplevel)


def build(toplevel: str, sources: list[Path], parameters: dict | None = None) -> Runner:
    """A runner for `toplevel` built from `sources`, kept for the session.

    A build directory is current when its marker holds the digest of the sources' contents
    and the tools' versions and its image is there; the files' times decide nothing, since
    a source restored or checked out can be older than an image built from other text.
    Anything else is compiled again, and the marker is written only after that
    compilation. A pytest-xdist worker never compiles: the workers of a run share one
    build directory per bench, and several building it at once leave it broken, so a
    worker fails on a directory that is not current."""
    parameters = parameters or {}
    build_dir = build_dir_for(toplevel, sources, parameters)
    digest = sources_digest(sources)
    if (build_dir, digest) not in _built:
        marker = build_dir / BUILT_FROM
        current = (
            marker.is_file()
            and marker.read_text() == digest
            and image_path(build_dir, toplevel).is_file()
        )
        runner = get_runner(SIM)
        runner.build_dir = build_dir  # what `run_cocotb` reads; a current build is not built
        if not current and os.environ.get("PYTEST_XDIST_WORKER"):
            pytest.fail(
                f"{build_dir.name} is not built from the current sources, and the workers of a "
                "parallel run would all build it at once: run the bench without -n first",
                pytrace=False,
            )
        if not current:
            marker.unlink(missing_ok=True)
            runner.build(
                sources=list(sources),
                hdl_toplevel=toplevel,
                parameters=parameters,
                build_dir=build_dir,
                timescale=("1ns", "1ps"),
                waves=waves(),
                always=True,
            )
            marker.write_text(digest)
        _built[build_dir, digest] = runner
    return _built[build_dir, digest]


def run_cocotb(runner: Runner, toplevel: str, module: str, testcase: str) -> None:
    """Run one cocotb test case from `module` (importable from fpga/) and fail on any error."""
    test_dir = Path(runner.build_dir) / f"test-{testcase}"
    test_dir.mkdir(exist_ok=True)
    xml = runner.test(
        hdl_toplevel=toplevel,
        hdl_toplevel_lang="verilog",  # not taken from a build: a current one is not built again
        test_module=module,
        testcase=testcase,
        build_dir=runner.build_dir,
        test_dir=test_dir,
        timescale=("1ns", "1ps"),
        waves=waves(),
    )
    n_tests, n_failed = get_results(xml)
    assert n_tests == 1 and n_failed == 0, f"{testcase}: {n_failed} of {n_tests} failed, see {xml}"
    skipped = ElementTree.parse(xml).getroot().iter("skipped")
    assert not list(skipped), f"{testcase} skipped inside the simulator: gate it with needs_captures"


def case_name(case) -> str:
    """The cocotb case a schedule entry names: a string, or a `pytest.param` with its marks."""
    return case if isinstance(case, str) else case.values[0]


def schedule(builds: dict) -> list:
    """One pytest parameter per (build, case) of a bench's BUILDS, carrying the case's marks."""
    return [
        pytest.param(name, case_name(case), marks=getattr(case, "marks", ()), id=f"{name}-{case_name(case)}")
        for name, (_, _, cases) in builds.items()
        for case in cases
    ]  # fmt: skip


def run_scheduled(builds: dict, module: str, name: str, case: str, wrappers: tuple = ()) -> None:
    """Run `case` of the cocotb `module` in the build `name` of `builds`; `wrappers` are the
    bench's own Verilog files, after the RTL."""
    toplevel, parameters, _ = builds[name]
    run_cocotb(build(toplevel, [*RTL_SOURCES, *wrappers], parameters), toplevel, module, case)
