"""Read the Nucleo's console into a file: readcon.py SECONDS FILE [BANNER]. The file
holds the bytes as they came: the records of the receiver's log stay whole between the
lines, and a reader takes them out before it reads text (console.text_of).

The file is made when the port is open, which tells a script that started the reader that
the record runs, and every read is written to it at once. With BANNER the seconds count
from the first time the console has printed that text, a program's banner after a restart:
without it in the first 30 seconds the reader ends with a line and exit status 3."""

import sys
import time
from pathlib import Path

import serial

from paths import console_baud, console_port, refuse

WAIT = 30.0  # seconds for the banner: the board is started again after the reader


def main() -> None:
    try:
        seconds, out = float(sys.argv[1]), Path(sys.argv[2])
        banner = sys.argv[3].encode() if len(sys.argv) == 4 else None
        if len(sys.argv) not in (3, 4) or not 0 < seconds < float("inf") or banner == b"":
            raise ValueError
    except (IndexError, ValueError):
        refuse("usage: readcon.py SECONDS FILE [BANNER]")
    with serial.Serial(console_port(), console_baud(), timeout=0.2) as s, out.open("wb") as file:
        s.reset_input_buffer()
        end, tail = time.monotonic() + (WAIT if banner else seconds), b""
        while time.monotonic() < end:
            got = s.read(4096)
            file.write(got)
            file.flush()
            if banner and banner in tail + got:
                banner, end = None, time.monotonic() + seconds
            elif banner:
                tail = (tail + got)[-len(banner) :]
    if banner:
        print(f"the console did not print '{banner.decode()}' in {WAIT:g} seconds")
        sys.exit(3)


if __name__ == "__main__":
    main()
