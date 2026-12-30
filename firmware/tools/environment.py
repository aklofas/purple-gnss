"""environment.py [--check FILE]: the versions of the tools a build, a test run or a bench
row stands on, one `name: version` line each.

`firmware/environment.txt` is this tool's output on the machine the README's measured rows
and the tests' figures were taken on. With `--check FILE` the tool prints the lines that
differ from FILE's, the file's first, and ends with status 1 when there is one: run it
before a figure is measured again or compared with the README's. A tool that is not
installed is `not installed`.
"""

import argparse
import importlib.metadata
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

# name: the command that prints the version, and the pattern of the version in its output
COMMANDS = {
    "host compiler": (["cc", "--version"], r"\) (\S+)"),
    "host C library": (["ldd", "--version"], r"\) (\S+)"),
    "make": (["make", "--version"], r"GNU Make (\S+)"),
    "arm-none-eabi-gcc": (["arm-none-eabi-gcc", "--version"], r"\) (\S+ \S+)"),
    "arm-none-eabi-ld": (["arm-none-eabi-ld", "--version"], r"\) (\S+)"),
    "qemu-system-arm": (["qemu-system-arm", "--version"], r"version (\S+)"),
    "iverilog": (["iverilog", "-V"], r"version (\S+ \(\S+\) \(\S+\))"),
    "verilator": (["verilator", "--version"], r"Verilator (.+)"),
    "yosys": (["yosys", "-V"], r"Yosys (\S+)"),
    "nextpnr-nexus": (["nextpnr-nexus", "--version"], r"Version (\S+)\)"),
    "openFPGALoader": (["openFPGALoader", "-V"], r"openFPGALoader (\S+)"),
    "STM32_Programmer_CLI": (["STM32_Programmer_CLI", "--version"], r"version: (\S+)"),
}
PACKAGES = ("numpy", "scipy", "numba", "georinex", "pytest", "pytest-xdist", "cocotb", "ruff", "pyserial")
ABSENT = "not installed"


def of_command(command: list[str], pattern: str) -> str:
    if shutil.which(command[0]) is None:
        return ABSENT
    said = subprocess.run(command, capture_output=True, text=True, check=False)
    found = re.search(pattern, re.sub(r"\x1b\[[0-9;]*m", "", said.stdout + said.stderr))
    return found[1].strip() if found else "version not read"


def newlib() -> str:
    """The C library the programs for the processor link, by its own header."""
    if shutil.which("arm-none-eabi-gcc") is None:
        return ABSENT
    said = subprocess.run(["arm-none-eabi-gcc", "-E", "-dM", "-include", "_newlib_version.h", "-"],
                          input="", capture_output=True, text=True, check=False)  # fmt: skip
    found = re.search(r'_NEWLIB_VERSION "([^"]+)"', said.stdout)
    return found[1] if found else "version not read"


def package(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return ABSENT


def environment() -> dict[str, str]:
    found = {"machine": f"{platform.machine()} {platform.system()}"}
    found |= {name: of_command(*how) for name, how in COMMANDS.items()}
    found["newlib"] = newlib()
    found["python"] = platform.python_version()
    found |= {name: package(name) for name in PACKAGES}
    return found


def lines(found: dict[str, str]) -> str:
    return "".join(f"{name}: {version}\n" for name, version in found.items())


def read(text: str) -> dict[str, str]:
    return dict(line.split(": ", 1) for line in text.splitlines())


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--check", type=Path, metavar="FILE", help="print what differs from FILE's lines")
    args = p.parse_args(argv)
    found = environment()
    if args.check is None:
        sys.stdout.write(lines(found))
        return
    try:
        kept = read(args.check.read_text())
    except (OSError, ValueError) as e:
        p.error(f"{args.check}: {e}")
    differs = [name for name in dict.fromkeys([*kept, *found]) if kept.get(name) != found.get(name)]
    for name in differs:
        print(f"{name}: {kept.get(name, 'not in the file')} | here: {found.get(name, 'not read here')}")
    raise SystemExit(1 if differs else 0)


if __name__ == "__main__":
    main()
