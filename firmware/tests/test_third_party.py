"""The third-party sources: three submodules at their pins, each replaceable by another
checkout through a make variable."""

import shutil
import subprocess
from pathlib import Path

from conftest import FIRMWARE, REPO, THIRD_PARTY, make, needs_cross, needs_submodules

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


def test_the_submodules_are_at_their_pins():
    needs_submodules()
    run = subprocess.run(
        ["git", "-C", str(REPO), "submodule", "status"], capture_output=True, text=True, check=True
    )
    status = {line[1:].split()[1]: line for line in run.stdout.splitlines()}
    assert set(THIRD_PARTY) == set(PINS)
    for name, pin in PINS.items():
        line = status[f"firmware/third_party/{name}"]
        # the first column is a space for a checkout at the commit the repository records
        assert line[0] == " " and line[1:].split()[0] == pin, line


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
