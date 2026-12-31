# Purple GNSS documentation

Purple GNSS is an open-source RTK GNSS receiver built from scratch: the antenna and
processing hardware, the firmware on it, and the positioning math that turns
raw satellite measurements into a centimeter-level fix. The project is early.
What exists today is `pyrx`, an offline receiver in Python that takes recorded
radio samples all the way to an RTK fix, each stage checked against a reference
of its own (Pocket SDR for acquisition and tracking, the broadcast ephemeris and
the IGS orbits for the navigation data, RTKLIB and surveyed station coordinates
for the fixes); `fpga`, the first hardware piece: a tracking channel in
Verilog for GPS L1 C/A and for the GPS L5 and Galileo E5a pilots, a register
core and an SPI link around it, a bit-true model of them, and benches that hold
the Verilog to the model and compare the model's tracking loops against `pyrx`;
and `firmware`, the microcontroller's side in C: the driver for the link to that
core, the tracking loops, and the chain from the loops' results to observations,
a standalone fix and a log, each held to the model.

These pages are mostly about GNSS itself. If you are technical but have never
worked with radio or satellite navigation, and you want to understand every
step between a satellite and a position on a map, start with the fundamentals
series. It is written to be read in order.

## Pick your starting point

| What you want to do | Start here | Then read |
|---|---|---|
| Learn how a GNSS fix works, from zero | [What a GNSS is](fundamentals/01-what-gnss-is.md) | The rest of the [fundamentals series](#the-fundamentals-series), in order |
| Run the receiver on a recording | [`pyrx/README.md`](../pyrx/README.md) | The fundamentals page for whichever stage you are looking at |
| See each stage work, with figures | [pyrx/notebooks](../pyrx/notebooks/README.md) | The fundamentals page of the stage you are looking at |
| Form observations in firmware, or check them against `pyrx` | [From a dump to an observation](receiver-rules.md): every rule in the form `pyrx` has it and in the form of a receiver that runs | The sections of [`pyrx/README.md`](../pyrx/README.md#observables) it links for the reasons and the measurements |
| Write firmware against the FPGA core | The [register map](../fpga/README.md#register-map) and the [SPI transaction](../fpga/README.md#spi-transaction) in `fpga/README.md` | Its rules for [serving dumps](../fpga/README.md#dump-service) and [reading measurements](../fpga/README.md#measurement-reads), then [what the loops ask of the firmware](../fpga/README.md#what-the-loops-ask-of-the-firmware); the link driver that keeps them is in [`firmware/`](../firmware/README.md) |
| Bring up the two boards and run the firmware on them | [The board test](../firmware/README.md#the-board-test) in `firmware/README.md` | The [evaluation-board target](../fpga/targets/evn/README.md) for the FPGA's image and the wires |
| Simulate the FPGA core or build it for a board | [Running the bench](../fpga/README.md#running-the-bench) in `fpga/README.md` | The [evaluation-board target](../fpga/targets/evn/README.md) and its first test |
| Look up a term you met in the code or a paper | [Glossary](fundamentals/glossary.md) | The page the glossary entry points to |
| Go deeper than these pages | [Further reading](fundamentals/glossary.md#further-reading) | |

## The fundamentals series

The nine pages each follow the signal one step further on its way from the
satellite to a fix. Each one opens with who it is for and what you will learn,
and closes with a pointer to where that stage lives in `pyrx`. The glossary at
the end collects the terms and further reading.

1. [What a GNSS is](fundamentals/01-what-gnss-is.md): the constellations, the orbits, why four satellites, and why time is the real product.
2. [The signal](fundamentals/02-the-signal.md): carrier, spreading code, and data message, and why the signal arrives below the noise.
3. [From antenna to samples](fundamentals/03-antenna-to-samples.md): what a radio front-end does, for people who have never met one.
4. [Finding a satellite](fundamentals/04-acquisition.md): correlation and the acquisition search.
5. [Staying locked](fundamentals/05-tracking.md): the code and carrier tracking loops.
6. [Reading the message](fundamentals/06-navigation-message.md): frames, ephemeris, and time of week.
7. [The measurements](fundamentals/07-measurements.md): pseudorange, carrier phase, and Doppler.
8. [A standalone fix](fundamentals/08-standalone-fix.md): satellite positions, clocks, the atmosphere, and least squares.
9. [RTK](fundamentals/09-rtk.md): differencing, integer ambiguities, and how centimeters become possible.
10. [Glossary and further reading](fundamentals/glossary.md).

## What kind of pages live here?

- **Understand how it works:** the fundamentals series above. Conceptual, few equations, no code.
- **Run something:** [`pyrx/README.md`](../pyrx/README.md) documents every command, the recordings it was checked on, and the algorithms as implemented.
- **Build the FPGA channel:** [`fpga/README.md`](../fpga/README.md) documents the channel, its register map, the SPI link, the model, the benches and the evaluation-board target. The rules a master has to keep are in its [Dump service](../fpga/README.md#dump-service), [Measurement reads](../fpga/README.md#measurement-reads) and [Writes](../fpga/README.md#writes) sections.
- **Write the firmware:** [`firmware/README.md`](../firmware/README.md) documents the microcontroller's link driver and dump service, the tracking loops of a channel, the observation chain (navigation data, observations, a standalone fix, a log and its converter to RINEX), their host tests and the programs of the evaluation board's test. The loops do not steer a channel on the board yet.
- **Hardware:** not yet. The processing board has not been started; the builds of `fpga` and of `firmware` for two evaluation boards are the only hardware targets. Its documentation will appear here when there is something to document.
