"""Where the bench tools find the build directory and the Nucleo's console."""

import glob
import os
import re
import sys
from pathlib import Path

# make passes its BUILD as FIRMWARE_BUILD; a tool run by hand uses firmware/build
BUILD = Path(os.environ.get("FIRMWARE_BUILD") or Path(__file__).resolve().parents[1] / "build")


def refuse(why: str):
    """End a tool that cannot do what it was asked: one line that says why, exit status 2."""
    print(why, file=sys.stderr)
    raise SystemExit(2)


def captures() -> Path:
    """The recordings' directory, PYRX_CAPTURES of the environment; refused when it names
    none."""
    named = os.environ.get("PYRX_CAPTURES", "")
    if not named or not Path(named).is_dir():
        refuse(f"PYRX_CAPTURES names the recordings' directory, not '{named}': set it in the environment")
    return Path(named)


def write_all(files: dict[Path, str | bytes]) -> None:
    """Write files that belong together: each under a temporary name first, then renamed to
    its own in the order given. A failure while one is written leaves every file as it was.
    The files are written in that order too: give last the one make takes as its target."""
    temporary = [path.with_name(path.name + ".tmp") for path in files]
    try:
        for tmp, content in zip(temporary, files.values(), strict=True):
            tmp.parent.mkdir(exist_ok=True)
            if isinstance(content, bytes):
                tmp.write_bytes(content)
            else:
                tmp.write_text(content)
        for tmp, path in zip(temporary, files, strict=True):
            tmp.replace(path)
    finally:
        for tmp in temporary:
            tmp.unlink(missing_ok=True)


def console_port() -> str:
    """PORT from the environment, or the ST-LINK's virtual COM port when the host has exactly
    one. The by-id name follows the board; a ttyACM number goes to whichever device came
    first."""
    port = os.environ.get("PORT")
    if port:
        return port
    found = sorted(glob.glob("/dev/serial/by-id/*STLINK*-if02"))
    if len(found) != 1:
        raise SystemExit(f"{len(found)} ST-LINK consoles under /dev/serial/by-id: name one with PORT")
    return found[0]


# the make options a program's OPTIONS line names, each with make's default
MAKE_DEFAULTS = {"QUAD": "0", "PRESCALER": "14", "SSHIFT": "0", "IOSPEED": "1", "HEADER_ALT": "0",
                 "CLOCK": "hsi", "MOVER": "blocking"}  # fmt: skip
NAMED = {"CLOCK": ("hsi", "pll"), "MOVER": ("blocking", "dma")}


def row_options() -> tuple[int, ...]:
    """The make options of the row asked for, as an OPTIONS line numbers them: each from
    the environment, where make takes it from too, or make's default."""
    values = []
    for name, default in MAKE_DEFAULTS.items():
        value = os.environ.get(name) or default
        try:
            values.append(NAMED[name].index(value) if name in NAMED else int(value))
        except ValueError:
            refuse(f"{name} of the environment is none of make's values: '{value}'")
    return tuple(values)


def image_asked() -> tuple[int, int]:
    """N_CHANNELS and BUILD_ID of the image asked for: CHANNELS and BUILD_ID of the
    environment, or those of the image load.sh loaded last (build/loaded-image)."""
    record = Path(__file__).resolve().parents[1] / "build" / "loaded-image"
    loaded = dict(line.split("=", 1) for line in record.read_text().splitlines()) if record.exists() else {}
    channels = os.environ.get("CHANNELS") or loaded.get("CHANNELS")
    build_id = os.environ.get("BUILD_ID") or loaded.get("BUILD_ID")
    try:
        return int(channels), int(build_id, 16)
    except (TypeError, ValueError):
        refuse("no image on record: run load.sh IMAGE first, or give CHANNELS and BUILD_ID")


def console_baud() -> int:
    """BAUD from the environment, the rate the program on the board was built with;
    115200 without one, as make's default."""
    return int(os.environ.get("BAUD") or 115200)


def named_baud(options: str) -> tuple[str, bool]:
    """A program's OPTIONS line without its BAUD field, the console's rate the program was
    built with, and whether that rate is the environment's: true as well when the
    environment names none, and for the line of a program from before it named the rate."""
    m = re.search(r" BAUD 0x([0-9A-F]{8})(?= |$)", options)
    if m is None:
        return options, True
    asked = os.environ.get("BAUD")
    return options[: m.start()] + options[m.end() :], not asked or int(m[1], 16) == int(asked)


if __name__ == "__main__":
    print(console_port())
