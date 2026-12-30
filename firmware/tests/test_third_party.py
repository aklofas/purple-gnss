"""The third-party sources: three submodules at their pins, each replaceable by another
checkout through a make variable."""

import shutil
import subprocess
from pathlib import Path

import pytest
from conftest import FIRMWARE, REPO, THIRD_PARTY, make, needs_cross, needs_submodules, skip_or_fail

PINS = {
    "cmsis-core": "b7487de1303e2eb77c402432e368691e9dcfb5f0",
    "cmsis-device-h7": "277b283ad9ab79ea85ee42920e371b019d7defb0",
    "freertos-kernel": "89592801dd8b73329a7583719b7e3567b50910e5",
}
VARIABLES = {
    "cmsis-core": "CMSIS_CORE",
    "cmsis-device-h7": "CMSIS_DEVICE",
    "freertos-kernel": "FREERTOS_KERNEL",
}


def printed_paths(output: str) -> dict[str, Path]:
    lines = [line for line in output.splitlines() if line.split("=")[0] in VARIABLES.values()]
    assert [line.split("=")[0] for line in lines] == list(VARIABLES.values()), output
    return {line.split("=")[0]: Path(line.split("=", 1)[1]) for line in lines}


def test_make_prints_the_three_paths():
    needs_submodules()
    run = make("paths")
    assert run.returncode == 0, run.stderr
    paths = printed_paths(run.stdout)
    for name, variable in VARIABLES.items():
        assert paths[variable].is_dir()
        assert paths[variable] == FIRMWARE / "third_party" / name


def git(where, *args) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(where), *args], capture_output=True, text=True, check=False)


def off_their_pins(repo: Path, pins: dict[str, str]) -> list[str] | None:
    """What keeps the submodule checkouts of `repo` (path to pinned commit) from being the
    pinned sources: a checkout at another commit than the repository records or than
    its pin, and a file edited, added or deleted in one. None where `repo` is no git
    checkout, in which nothing can be said."""
    run = git(repo, "submodule", "status")
    if run.returncode != 0:
        return None
    status = {line[1:].split()[1]: line for line in run.stdout.splitlines()}
    found = []
    for path, pin in pins.items():
        line = status.get(path, "")
        # the first column is a space for a checkout at the commit the repository records
        if not (line[:1] == " " and line[1:].split()[0] == pin):
            found.append(f"{path}: not at {pin[:12]}: '{line}'")
        changed = git(repo / path, "status", "--porcelain", "--ignored").stdout.splitlines()
        found += [f"{path}: {line}" for line in changed]
    return found


def test_the_submodules_are_at_their_pins():
    needs_submodules()
    assert set(THIRD_PARTY) == set(PINS)
    found = off_their_pins(REPO, {f"firmware/third_party/{name}": pin for name, pin in PINS.items()})
    if found is None:
        skip_or_fail("the tree is no git checkout: its third-party sources cannot be held to their pins")
    assert found == []


def test_a_changed_file_in_a_checkout_is_off_its_pin(tmp_path, monkeypatch):
    # a throwaway repository with one submodule, and every way its sources can differ
    # from the commit the repository records
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    for name in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{name}_NAME", "a test")
        monkeypatch.setenv(f"GIT_{name}_EMAIL", "test@example.invalid")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    lib, top = tmp_path / "lib", tmp_path / "top"
    for repo in (lib, top):
        assert git(tmp_path, "init", "-q", repo.name).returncode == 0
    for name in ("a.c", "b.c"):
        (lib / name).write_text(name)
    assert git(lib, "add", ".").returncode == 0 and git(lib, "commit", "-q", "-m", "one").returncode == 0
    added = git(top, "-c", "protocol.file.allow=always", "submodule", "add", "-q", str(lib), "third_party/lib")
    assert added.returncode == 0 and git(top, "commit", "-q", "-m", "pin").returncode == 0, added.stderr
    checkout = top / "third_party" / "lib"
    pin = git(checkout, "rev-parse", "HEAD").stdout.strip()
    pins = {"third_party/lib": pin}
    assert off_their_pins(top, pins) == []
    assert off_their_pins(top, {"third_party/lib": "0" * 40}) == [
        f"third_party/lib: not at 000000000000: ' {pin} third_party/lib (heads/{git(lib, 'branch', '--show-current').stdout.strip()})'"
    ]
    (checkout / "a.c").write_text("edited")
    assert off_their_pins(top, pins) == ["third_party/lib:  M a.c"]
    (checkout / "new.c").write_text("added")
    (checkout / "b.c").unlink()
    assert off_their_pins(top, pins) == ["third_party/lib:  M a.c", "third_party/lib:  D b.c", "third_party/lib: ?? new.c"]
    assert git(checkout, "add", "-A").returncode == 0 and git(checkout, "commit", "-q", "-m", "moved").returncode == 0
    (moved,) = off_their_pins(top, pins)
    assert moved.startswith(f"third_party/lib: not at {pin[:12]}: '+")
    # a tree that is no checkout: nothing to compare, and no error
    assert off_their_pins(tmp_path, pins) is None


def test_third_party_check_builds():
    needs_cross()
    needs_submodules()
    run = make("third-party-check")
    assert run.returncode == 0, run.stdout + run.stderr


def test_a_program_builds_against_another_checkout(tmp_path):
    needs_cross()
    needs_submodules()
    args = []
    for name, variable in VARIABLES.items():
        shutil.copytree(FIRMWARE / "third_party" / name, tmp_path / name, symlinks=True,
                        ignore=shutil.ignore_patterns(".git"))  # fmt: skip
        args.append(f"{variable}={tmp_path / name}")
    run = make("third-party-check", f"BUILD={tmp_path / 'build'}", *args)
    assert run.returncode == 0, run.stdout + run.stderr
    paths = printed_paths(run.stdout)
    assert all(paths[variable] == tmp_path / name for name, variable in VARIABLES.items())
    # every tree is in the build, and nothing of it came from the tree's own checkouts
    deps = "".join(p.read_text() for p in (tmp_path / "build").rglob("*.d"))
    assert "third_party/" not in deps
    assert all(f"{tmp_path / name}/" in deps for name in VARIABLES)
