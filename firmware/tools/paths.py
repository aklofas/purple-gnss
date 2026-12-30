"""Where the bench tools find the build directory and the Nucleo's console."""

import glob
import os
from pathlib import Path

# make passes its BUILD as FIRMWARE_BUILD; a tool run by hand uses firmware/build
BUILD = Path(os.environ.get("FIRMWARE_BUILD") or Path(__file__).resolve().parents[1] / "build")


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


def console_baud() -> int:
    """BAUD from the environment, the rate the program on the board was built with;
    115200 without one, as make's default."""
    return int(os.environ.get("BAUD") or 115200)


if __name__ == "__main__":
    print(console_port())
