"""Read the Nucleo's console for N seconds into a file: readcon.py SECONDS FILE. The file
holds the bytes as they came: the records of the receiver's log stay whole between the
lines, and a reader takes them out before it reads text (console.text_of)."""

import sys
import time
from pathlib import Path

import serial

from paths import console_baud, console_port

with serial.Serial(console_port(), console_baud(), timeout=0.2) as s:
    s.reset_input_buffer()
    buf, end = b"", time.time() + float(sys.argv[1])
    while time.time() < end:
        buf += s.read(4096)
Path(sys.argv[2]).write_bytes(buf)
