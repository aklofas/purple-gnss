# Purple GNSS

**An Open Source RTK GNSS Receiver.**

[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)

## Where we are today

This project is early and pre-release, and every interface will change. Three
parts exist today: the reference receiver in Python, the FPGA's tracking
core, which has run on an evaluation board, and the first layers of the
firmware: the link driver, which has run beside it, the tracking loops,
which have run on the microcontroller beside it, on recorded dumps, and steer
no channel yet, and the chain from the loops' results to observations, a
standalone fix and a log, which has run there on a recorded session. The
receiver's own hardware is in design:

| Part                                   | Status                                                                                                                                                                   | Start here                         |
| -------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------- |
| **`pyrx`**, offline receiver in Python | Working: recorded GPS L1 C/A and L5 and Galileo E1 and E5a samples to RINEX, and RINEX to a standalone or RTK fix; GPS L5, Galileo E5a and Galileo E1 pilots tracked; checked against Pocket SDR and RTKLIB | [`pyrx/README.md`](pyrx/README.md) |
| **`fpga`**, tracking channel RTL       | In simulation and on a board: a core of tracking channels on two sample inputs, each channel for GPS L1 C/A or for a GPS L5 or Galileo E5a pilot with its data component, bit-exact against its Python model, with a register bus and SPI slave; on the Lattice LIFCL-40-EVN board a ten-channel build returned the model's sums from recorded GPS L1 and L5 and Galileo E5a samples played back over the SPI link | [`fpga/README.md`](fpga/README.md) |
| **`firmware`**, link, loops and observations in C | In simulation and on a board: the driver for the link to the FPGA core and the service of its dumps; on an STM32H7 board wired to the evaluation board it served ten channels at a dump a millisecond each, every dump the model's. On a host and an emulated Cortex-M7: the tracking loops of a channel, their step words equal to the Python model's on every dump of the 37 streams made from two sets of recordings; on the board's processor, beside that service, on excerpts of them, no word different. The observation chain, from the loops' results to navigation data, observations, a standalone fix and a log: on a host its logs the model's byte for byte; on the board's processor, beside the service and the loops, on a recorded session, no record different | [`firmware/README.md`](firmware/README.md) |
| **Hardware**                           | In design                                                                                                                                                                |                                    |

## Quick start

Install the receiver (Python 3.12 or later) in a virtual environment at the
repository root, which the other pages' commands name `.venv`, download Pocket SDR's
[sample recording](https://gpspp.sakura.ne.jp/pocketsdr/L1L5_20211226_082401_24MHz.zip)
(590 MB) and extract `L1_20211226_082401_24MHz_I.bin` from it, 30 seconds of
GPS L1, then get a position out of it:

```sh
python3 -m venv .venv && . .venv/bin/activate
pip install -e pyrx
pyrx-rinex L1_20211226_082401_24MHz_I.bin --fs 24e6 --f-if 6e6 --obs out.obs --nav out.nav
pyrx-pvt out.obs out.nav
```

`pyrx-rinex` takes about half a minute on a recent desktop. It prints a line for
each satellite it tracked, seven in this recording, then
`EPOCHS 28  from 2021-12-26 08:24:22 to 2021-12-26 08:24:49` and its run time.
`pyrx-pvt` then prints `EPOCHS 28 of 28` followed by the mean latitude,
longitude, height and receiver clock offset, a position from every epoch, and
its run time.

After the install, `pyrx-rinex` acquires and tracks GPS satellites in a
recording, decodes their navigation messages and writes the observations and
ephemerides as RINEX files, and `pyrx-pvt` solves a position from them.
`pyrx-rtk` gives an RTK fix from rover and base observation files, a navigation
file and the base's coordinates (`--base-xyz`); see
[RTK from the command line](pyrx/README.md#rtk-from-the-command-line).

## Documentation

→ **[`docs/index.md`](docs/index.md)** routes readers by what they want to do. Or jump straight in:

| If you are…                                                        | Start here                                                                                           |
| ------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------- |
| New to GNSS and want to understand the steps from satellite to fix | [`docs/fundamentals/`](docs/fundamentals/01-what-gnss-is.md), a series written for technical readers |
| Running the receiver on a recording                                | [`pyrx/README.md`](pyrx/README.md), processing commands and recordings                               |
| Looking up a term                                                  | [`docs/fundamentals/glossary.md`](docs/fundamentals/glossary.md)                                     |
| Seeing each stage work, with figures                               | [`pyrx/notebooks/`](pyrx/notebooks/README.md), three executed notebooks from samples to an RTK fix   |

## License

Licensed under **MIT** ([`LICENSE-MIT`](LICENSE-MIT)) or **Apache-2.0** ([`LICENSE-APACHE`](LICENSE-APACHE)),
at your option.

Three files are not ours to license: the Galileo E1 code tables in `pyrx/src/pyrx/data/` and
the pages of the Galileo interface document that govern them, which belong to the European
Union and are reproduced unmodified under that document's own terms
([`NOTICE.txt`](pyrx/src/pyrx/data/NOTICE.txt)). One module follows another project's
source: `pyrx/src/pyrx/ambiguity.py` is a translation of RTKLIB's `lambda.c`, and RTKLIB's
copyright notice and its BSD 2-clause license are in [`NOTICE`](NOTICE). The firmware is
built with three libraries that are not files of this repository: they are fetched as
submodules under `firmware/third_party/`, each under its own license
([Third-party sources](firmware/README.md#third-party-sources)).
