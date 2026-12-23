"""The bench build cache: the settings that select a build directory, a build made again
when the contents of a source change, and no build in a parallel worker."""

import os
import time
from importlib.metadata import version
from pathlib import Path

import pytest

from tb import conftest
from tb.conftest import (
    BUILT_FROM,
    SIM,
    build,
    build_dir_for,
    image_path,
    run_cocotb,
    sources_digest,
    tools_version,
)

SRC = [Path("rtl/channel.v")]
A = 'module top(input wire clk); initial $display("IMAGE A"); endmodule\n'
B = A.replace("IMAGE A", "IMAGE B")
icarus_only = pytest.mark.skipif(SIM != "icarus", reason="reads the text of an Icarus image")


def test_waves_setting_selects_its_own_build(monkeypatch):
    monkeypatch.delenv("WAVES", raising=False)
    plain = build_dir_for("tb_channel", SRC, {})
    monkeypatch.setenv("WAVES", "1")
    assert build_dir_for("tb_channel", SRC, {}) != plain
    for off in ("", "0"):
        monkeypatch.setenv("WAVES", off)
        assert build_dir_for("tb_channel", SRC, {}) == plain


def test_parameters_and_sources_select_their_own_builds():
    base = build_dir_for("tb_channel", SRC, {})
    assert build_dir_for("tb_channel", SRC, {"CODE_LEN": 1024}) != base
    assert build_dir_for("tb_channel", SRC + [Path("tb/tb_channel.v")], {}) != base
    assert build_dir_for("tb_channel", SRC, {}) == base


@pytest.fixture
def source(monkeypatch, tmp_path):
    """A source file whose builds go under the temporary directory, in a serial run that has
    built nothing yet."""
    monkeypatch.setattr(conftest, "TB", tmp_path)
    monkeypatch.setattr(conftest, "_built", {})
    monkeypatch.delenv("PYTEST_XDIST_WORKER", raising=False)  # this test may run in a worker
    path = tmp_path / "top.v"
    path.write_text(A)
    return path


def image_file(source: Path) -> Path:
    return image_path(build_dir_for("top", [source], {}), "top")


def image(source: Path) -> str:
    """Which text the built image was compiled from."""
    return "A" if "IMAGE A" in image_file(source).read_text() else "B"


def marker(source: Path) -> Path:
    return build_dir_for("top", [source], {}) / BUILT_FROM


def new_run(monkeypatch, worker: bool = False) -> None:
    """What a later pytest process starts with: no runner kept, and its own worker setting."""
    monkeypatch.setattr(conftest, "_built", {})
    if worker:
        monkeypatch.setenv("PYTEST_XDIST_WORKER", "gw0")
    else:
        monkeypatch.delenv("PYTEST_XDIST_WORKER", raising=False)


@icarus_only
def test_a_source_changed_during_a_run_is_built_again(source):
    build("top", [source])
    assert image(source) == "A"
    source.write_text(B)
    build("top", [source])
    assert image(source) == "B"


@icarus_only
def test_a_source_replaced_by_an_older_file_is_built_again(source, monkeypatch):
    # the file's time says nothing: a source restored from a backup or checked out by git can
    # be older than the image built from the text it replaces
    build("top", [source])
    new_run(monkeypatch)
    source.write_text(B)
    an_hour_ago = time.time() - 3600
    os.utime(source, (an_hour_ago, an_hour_ago))
    build("top", [source])
    assert image(source) == "B"
    assert marker(source).read_text() == sources_digest([source])


@icarus_only
def test_a_failed_build_leaves_no_marker(source, monkeypatch):
    build("top", [source])
    new_run(monkeypatch)
    source.write_text("module top(input wire clk); not verilog\n")
    with pytest.raises(RuntimeError, match="return code"):
        build("top", [source])
    assert not marker(source).exists()
    # and the next run builds, although the old image is newer than the restored source
    new_run(monkeypatch)
    source.write_text(B)
    an_hour_ago = time.time() - 3600
    os.utime(source, (an_hour_ago, an_hour_ago))
    build("top", [source])
    assert image(source) == "B"


@icarus_only
def test_a_change_in_any_of_several_sources_is_built_again(source, monkeypatch):
    sources = [source.parent / "sub.v", source]
    sources[0].write_text("module sub; endmodule\n")
    image = image_path(build_dir_for("top", sources, {}), "top")
    build("top", sources)
    assert "IMAGE A" in image.read_text()
    new_run(monkeypatch)
    source.write_text(B)  # the later one
    build("top", sources)
    assert "IMAGE B" in image.read_text()
    built = image.stat().st_mtime_ns
    new_run(monkeypatch)
    sources[0].write_text("module sub; wire unused; endmodule\n")  # the earlier one
    build("top", sources)
    assert image.stat().st_mtime_ns != built


def test_a_build_made_by_another_simulator_or_cocotb_is_built_again(source, monkeypatch):
    # a rebuilt environment brings newer tools and leaves the build directories: an image
    # an older simulator made is not current, and a parallel worker refuses it
    assert SIM in tools_version().lower() and f"cocotb {version('cocotb')}" in tools_version()
    build("top", [source])
    built = image_file(source).stat().st_mtime_ns
    monkeypatch.setattr(conftest, "tools_version", lambda: "another simulator, cocotb 9")
    new_run(monkeypatch, worker=True)
    with pytest.raises(pytest.fail.Exception, match="without -n"):
        build("top", [source])
    new_run(monkeypatch)
    build("top", [source])
    assert image_file(source).stat().st_mtime_ns != built
    assert marker(source).read_text() == sources_digest([source])


def test_a_parallel_worker_refuses_a_bench_that_is_not_built(source, monkeypatch):
    # the workers of a pytest -n run share a bench's build directory: one that would have to
    # build fails instead, before anything is made
    new_run(monkeypatch, worker=True)
    with pytest.raises(pytest.fail.Exception, match="without -n"):
        build("top", [source])
    assert not build_dir_for("top", [source], {}).exists()


def test_a_parallel_worker_uses_a_current_build_without_compiling(source, monkeypatch):
    build("top", [source])
    built = image_file(source).stat().st_mtime_ns
    new_run(monkeypatch, worker=True)
    os.utime(source)  # newer than the image, with the same contents
    runner = build("top", [source])
    assert image_file(source).stat().st_mtime_ns == built
    # and the runner that built nothing runs a case
    (source.parent / "cocotb_nothing.py").write_text(
        "import cocotb\n\n\n@cocotb.test()\nasync def nothing(dut):\n    pass\n"
    )
    monkeypatch.syspath_prepend(source.parent)  # the runner hands sys.path to the simulator
    run_cocotb(runner, "top", "cocotb_nothing", "nothing")


def test_a_parallel_worker_refuses_a_missing_image(source, monkeypatch):
    build("top", [source])
    image_file(source).unlink()
    new_run(monkeypatch, worker=True)
    with pytest.raises(pytest.fail.Exception, match="without -n"):
        build("top", [source])
    assert not image_file(source).exists()  # and compiled nothing
    new_run(monkeypatch)
    build("top", [source])  # a serial run makes it again
    assert image_file(source).is_file()


def test_a_parallel_worker_refuses_a_changed_source(source, monkeypatch):
    build("top", [source])
    built = image_file(source).stat().st_mtime_ns
    new_run(monkeypatch, worker=True)
    source.write_text(B)
    with pytest.raises(pytest.fail.Exception, match="without -n"):
        build("top", [source])
    assert image_file(source).stat().st_mtime_ns == built
