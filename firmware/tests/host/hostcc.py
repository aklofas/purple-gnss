"""The host compiler as the Makefile names it, for a test that builds a program of its own:
one compiler and one set of flags for every host build, the libraries' and the tests'."""

import functools
import os
import shlex
import subprocess
from pathlib import Path

FIRMWARE = Path(__file__).resolve().parents[2]


def unpreloaded() -> dict[str, str]:
    """The environment without a sanitizer's preload: a compiler started from a run under
    the sanitizers is not a part of that run."""
    return {k: v for k, v in os.environ.items() if k != "LD_PRELOAD"}


@functools.cache
def words() -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The compiler with the flags of every host build, and the sanitizers' flags."""
    cc, sanitize = subprocess.run(
        ["make", "-C", str(FIRMWARE), "-s", "host-cc"], check=True, capture_output=True, text=True, env=unpreloaded()
    ).stdout.splitlines()
    return tuple(shlex.split(cc)), tuple(shlex.split(sanitize))


def host_cc(*args, sanitize: bool = False) -> None:
    """Compile with the Makefile's host compiler and flags and, with `sanitize`, under its
    sanitizers; `args` are the rest of the command."""
    cc, flags = words()
    subprocess.run([*cc, *(flags if sanitize else ()), *map(str, args)], check=True, env=unpreloaded())
