"""The bench build cache: the settings that select a build directory, and no build in a
parallel worker."""

from pathlib import Path

import pytest

from tb.conftest import BUILT_FROM, build, build_dir_for, refuse_parallel_build, sources_digest

SRC = [Path("rtl/channel.v")]


def test_waves_setting_selects_its_own_build(monkeypatch):
    monkeypatch.delenv("WAVES", raising=False)
    plain = build_dir_for("tb_channel", SRC, {})
    monkeypatch.setenv("WAVES", "1")
    assert build_dir_for("tb_channel", SRC, {}) != plain


def test_parameters_and_sources_select_their_own_builds():
    base = build_dir_for("tb_channel", SRC, {})
    assert build_dir_for("tb_channel", SRC, {"CODE_LEN": 1024}) != base
    assert build_dir_for("tb_channel", SRC + [Path("tb/tb_channel.v")], {}) != base
    assert build_dir_for("tb_channel", SRC, {}) == base


def test_a_parallel_worker_does_not_build(monkeypatch, tmp_path):
    # the workers of a pytest -n run share a bench's build directory: one that would have to
    # build fails instead, and a directory built from the current sources is used as it is
    source = tmp_path / "top.v"
    source.write_text("module top; endmodule\n")
    build_dir = tmp_path / "build"
    monkeypatch.delenv("PYTEST_XDIST_WORKER", raising=False)  # this test may run in a worker
    refuse_parallel_build(build_dir, sources_digest([source]))  # a serial run builds
    monkeypatch.setenv("PYTEST_XDIST_WORKER", "gw0")
    with pytest.raises(pytest.fail.Exception, match="without -n"):
        refuse_parallel_build(build_dir, sources_digest([source]))
    build_dir.mkdir()
    (build_dir / BUILT_FROM).write_text(sources_digest([source]))
    refuse_parallel_build(build_dir, sources_digest([source]))
    source.write_text("module top; wire changed; endmodule\n")
    with pytest.raises(pytest.fail.Exception, match="without -n"):
        refuse_parallel_build(build_dir, sources_digest([source]))
    with pytest.raises(pytest.fail.Exception, match="without -n"):
        build("top", [source])
    assert not build_dir_for("top", [source], {}).exists()  # refused before anything is made
