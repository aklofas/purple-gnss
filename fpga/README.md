# FPGA

The hardware receiver's FPGA side: shared Verilog cores, a bit-true Python model of them, a
cocotb bench that holds the two to exact agreement, and one top level per board.

The FPGA does what has to happen at the sample rate: the correlator channels with their
NCOs, the latches that time measurements and outside events, and the link to the MCU. What
is slower is the firmware's: acquisition, the tracking loops that steer the NCOs from the
channels' sums, bit and frame sync, the navigation data and the position. The loops are
here as well, in the model, as the benches close them around the RTL
([Closed-loop tracking](#closed-loop-tracking)), and so is what follows them, from a
loop's results to observations, a fix and a log, as the reference the firmware's C is
held to ([Observations and a fix](#observations-and-a-fix)).

```
fpga/
  rtl/        shared Verilog modules
  model/      fpgamodel: the bit-true model of the channel and the reference of the
              receiver's processor, in Python (installable package)
  tb/         cocotb benches, run as pytest tests
  targets/    one directory per board: top level, pin file, build script
```

`fpgamodel` holds two groups of modules. The model of the FPGA's channel, which the
benches hold the RTL to: `channel`, `quantize`, `regmap`, `frame` and `compare`. And the
reference of the receiver's processor, which the firmware's C is held to and which models
nothing of the FPGA (it takes the channel's types and word arithmetic from `channel` and
the identity word from `regmap`, and `loop.track_model` runs a loop on the model's
channel): the loops (`loop`), the decode (`nav`), the data sets (`store`), the
observations (`obs`), the fix (`fix`), the log's reader and writer (`obslog`) and the
sessions (`session`). `stream` is the file of a loop's results, which the tests of both
read.

To run the benches, start at [Running the bench](#running-the-bench); to write firmware
against the core, at [Register map](#register-map) and [SPI transaction](#spi-transaction);
to write a tracking loop or a receiver in another language, or to check one against the
model, at [The arithmetic](#the-arithmetic) and
[Observations and a fix](#observations-and-a-fix); to build for a board, at its target's
README.

## Boards

| Target | Board | Notes |
|---|---|---|
| [`targets/evn`](targets/evn/README.md) | Lattice LIFCL-40-EVN | SPI (one or four data lanes) and the event input on the Raspberry Pi header, sample pins on a PMOD header, fabric clock from the internal oscillator, GPLL as a lock check |

Ten channels are what the device takes with this toolchain. The count stated is the
largest that places and routes from three placement seeds (`SEED=1`, `2`, `3`) with the
fabric clock at least 20 % above its 40.1 MHz constraint and the SCK domain at least 20 %
above its 25 MHz. Ten channels fill 62 % of the logic cells and route from all three
in six to seven minutes, at 85.9 to 93.5 MHz and 170.4 to 175.3 MHz. Eleven
(21,569 cells, 67 %) were tried from six seeds and route from two, seeds 1 and 6, in 12
and 19 minutes, at 59.5 and 61.3 MHz and 175.7 and 124.6 MHz. From seeds 2 to 5 the
router was stopped after 45 minutes with 757 to 2,231 overused wires, more than at its
best in each run (216 to 1,522). Twelve (23,018 cells, 71 %) route from one seed of six,
seed 6, at 59.9 MHz, and thirteen (25,083 cells, 78 %) from none of seeds 1 to 3. A
build that routes from one seed is a valid image, so an eleven-channel one can be had by
trying seeds. Which seeds route is chance at this fill: a version of the design that
differed by one term in the SPI slave routed eleven from five of the same six seeds and
twelve from none. A count that fails one seed of the first three is not the count stated.

Synthesis of the `evn` target with Yosys, nextpnr-nexus and prjoxide (LIFCL-40: 32,256 logic
cells as nextpnr counts them, each a LUT4 site, and 84 EBR):

| Channels | LUT4 | FF | EBR | fmax, fabric clock | fmax, SCK | Bitstream (compressed) |
|---|---|---|---|---|---|---|
| 1 (`build.sh`) | 4,538 | 2,240 | 38 | 116.9 MHz | 198.3 MHz | 344 KB |
| 10 (`build.sh 10`) | 19,985 | 11,897 | 56 | 90.3 MHz | 175.3 MHz | 664 KB |
| 11 (`build.sh 11`) | 21,569 | 12,970 | 58 | 59.5 MHz | 175.7 MHz | 709 KB |
| 12 with 1,023-chip code memories and no data code (`build.sh 12 ca`) | 20,690 | 12,550 | 48 | 68.5 MHz | 181.5 MHz | 672 KB |

The LUT4 column is nextpnr's count of logic cells in use, carry and wide-function cells
included, the unit of the device's 32,256. The SCK column is its figure for the paths inside
the SCK domain: it says nothing about the pads, the clock's way in from its pin or the timing
at the master. LUT4 counts move by a few percent from one version of the tools to the next
and with an unrelated small change (each build's `report.txt` names the versions); the
flip-flop and EBR counts do not.

Each of the two playback RAMs takes 18 EBR: a 32-bit word only fits the block's 512 × 36 geometry,
so 9,216 words need 18 blocks (packing 18 samples into 36-bit words would hold 165,888 samples
in the same 18 blocks; 16 blocks hold 131,072 samples as 32-bit words). A channel adds about
1,700 LUT4, 1,073 flip-flops and two EBR, one per code memory ((10 channels − 1
channel) / 9). In a synthesis that keeps the modules apart, with a carry or wide-function
cell counted as two logic cells, three fifths of a channel's logic and 792 of its
flip-flops are the correlator (`rtl/channel.v`: the NCOs, the code lookup, the eight
accumulators, their holding registers and the measurement latch), and two fifths and 281
flip-flops the channel's slot of the register map (`rtl/ch_slot.v`: the step, phase, length
and first-sample words, the pending and missed logic and the slot's share of the readback
mux). The stored copies of the three phase words are 80 of the slot's flip-flops in the
default build (32, 32 and 16 bits; 76 with 1,023-chip code memories). They serve the three-way reload: a write to one phase word loads all
three into the NCOs, the other two as they were last written. Without the copies a phase
write would load its own word only, so a master that rewrites one phase word after a run
would find the other two where the run left them; one that writes all three, as
[Phase words](#phase-words) asks, would see no difference. That is the remaining trim
when the channel count matters. With 1,023-chip code memories and no data code
(`build.sh 12 ca`) a channel has one EBR and six sums, and twelve route from seed 1, the
only one tried, with the fabric clock at 68.5 MHz.
The fabric clock on the EVN is 37.5 MHz nominal, from the internal oscillator, whose
tolerance puts it between 34.9 and 40.1 MHz; the target design's is 38.4 MHz. The SPI slave's frame
logic is a second clock domain, clocked by SCK and constrained at its rated 25 MHz.

## Running the bench

From the repository root, in the virtual environment that holds `pyrx` (Python 3.12 or
later), with Icarus Verilog on
the path (Verilator too for lint and the closed-loop run, and Yosys for the check of the
core's parameter limits in the synthesis tool, which is skipped without it, as the lint test
is without ruff):

```
uv pip install --python .venv/bin/python -e 'fpga/model[dev]'
.venv/bin/pytest fpga
```

or, with plain pip, `pip install -e 'fpga/model[dev]'` and then `pytest fpga`. Install `pyrx`
first (the repository's quick start): `fpgamodel` depends on it, and the name `pyrx` on PyPI is
an unrelated package.

Tests on the two recordings (`L1_20211226_082401_24MHz_I.bin` and
`L5_20211226_082401_24MHz_IQ.bin`) need `PYRX_CAPTURES` set to the directory holding them, exactly as the
`pyrx` suite does; without it they skip (the SPI board sequence still runs on synthetic
samples). The tests of the loops and of the observations also read files kept under
`loops/` of that directory, each taken only with the digest listed for it beside the
tests, and skip without them: `pyrx`'s reference tracks (`loops/frozen/`, written by
`python pyrx/tests/freeze.py OUT`), the L1 loop's first streams (`loops/frozen/streams/`,
`python fpga/model/tests/freeze_streams.py OUT`), the streams of record (`loops/record/`,
`python fpga/model/tests/record_streams.py OUT`) and the sessions and logs of record
(`loops/record/sessions/` and `loops/record/logs/`,
`python fpga/model/tests/record_sessions.py OUT`, then the same with `--logs`; it reads
`pyrx`'s reference observations too, `python pyrx/tests/freeze_obs.py OUT`). The sections
below say what each is. The `parked` set's files are made from the two recordings. The
`drive` set's are made from a car-roof capture that is not distributed
([`pyrx`'s table of recordings](../pyrx/README.md#tests)), so outside the project the
tests on that set skip.
With `PYRX_REQUIRE_CAPTURES=1` as well, a test fails when a file it reads is missing, so
a gate run, `PYRX_CAPTURES=… PYRX_REQUIRE_CAPTURES=1 .venv/bin/pytest fpga`, needs the two
recordings and the kept files of both sets and cannot pass by skipping them. That check
comes first: with it set and a recording missing, the closed-loop runs fail too, whether or not `FPGA_SLOW` asks for them. The same switch fails
the tests that need Yosys or ruff when the tool is missing. A switch (`PYRX_REQUIRE_CAPTURES`,
`FPGA_SLOW`, `WAVES`) is off when it is unset, empty or 0.
The closed-loop RTL runs are skipped unless `FPGA_SLOW=1` is set as well; run them with
`PYRX_CAPTURES=… FPGA_SLOW=1 SIM=verilator .venv/bin/pytest fpga/tb/test_loop.py` (about three
minutes for L1 C/A, one for the L5 pilot and five for the two bands at common latches). The
same switch runs the two recorders: `test_streams_of_record.py` makes the 37 streams of
record again from the samples and `test_sessions_of_record.py` the sessions and their logs,
each compared with the kept files (two minutes and five on 16 processes, 4 GB of
temporary files each). Run all three before a change to the model's loops, its channel
or its receiver is merged: the default run shows that the model gives the kept files'
results from their inputs, these that the files still come from the samples. Lint: `verilator --lint-only -Wall fpga/rtl/*.v --top-module rx_spi` is clean,
and so is the build with 1,023-chip code memories and no data code (add
`-GCODE_LEN=1023 -GDATA_CODE=0`); the
board top adds the Lattice primitives, see the target README.

The cocotb benches build the RTL with Icarus by default (`SIM=verilator` selects Verilator,
`WAVES=1` records traces) under `fpga/tb/sim_build/`. The channel and closed-loop benches
stream their samples from a hex file through a small Verilog wrapper, so simulation time is
spent in the simulator, not in Python; the core and SPI benches load the playback RAM through
register writes. Run the benches serially: the cases of a bench share its build directory,
and the workers of a `pytest -n` run would all build it at once, so a worker never builds:
it fails its cases, and says so, unless the build directory holds an image and a
`built-from` marker with the digest of the sources as they are now and of the simulator's
and cocotb's versions (a serial run writes it; the files' times decide nothing). A case that draws random
numbers logs its seed, and `COCOTB_RANDOM_SEED=N` with the same case repeats the run (cocotb
derives each case's numbers from the seed and the case's name, so another case, or a copy of
the bench under another module name, draws other numbers).
The whole `fpga` run takes about thirty minutes; the two channel cases on
200 ms of the L1 recording are 90 s each, the two on 100 ms of the L5 band recording 45 s each.

## Sample encoding and channel arithmetic

The core has two sample inputs (`N_INPUTS`), and each channel takes the samples of the one
its `CH_CTRL` names. A sample is two bits, in one of two formats chosen at run time for each
input (`INPUT_FMT`, bit i for input i):

| `INPUT_FMT` bit | Bit 1 | Bit 0 | Sample value |
|---|---|---|---|
| 0 | sign: set means negative | magnitude: set means 3, clear 1 | real, ±1 or ±3, the MAX2771's 2-bit output |
| 1 | the real part is negative | the imaginary part is negative | complex, each part ±1 |

The complex sample is the one the receiver computes with, `pyrx`'s: a satellite's signal turns
at plus its Doppler. Bit 0 is the sign of that sample's imaginary part, not of whatever a front
end or a file calls Q. The L5 band recording's Q byte has the other sense (`pyrx.samples` reads
the file as I − jQ), so the model's quantizer `fpgamodel.quantize.to_iq_sign` takes `pyrx`'s
samples, and a board turns the pin at the top level. With the other sense a channel sees the
conjugate signal, which turns at minus its Doppler: in a second of the recording the 1 ms
prompts are 9.3 dB (GPS L5) and 10.5 dB (Galileo E5a) down and the pilot loop below coasts on
nearly every 20 ms sum (49 and 48 of 50; `fpga/model/tests/test_pilot_loop.py`). Samples count
only while valid, so a channel fed from a playback RAM freezes when the run ends.

One valid serves both inputs: their samples come in pairs, on the pins and from the two
playback RAMs, which play together. The pins of both inputs and the valid pass one register
in the core before the source select, so that one flip-flop samples each pin and every
channel sees its value. A sample on the pins is therefore counted, and taken in by the
channels, one clock after the edge that sampled the pins; `SAMPLE_CNT`, the measurement
strobe and the event stamp count the registered samples, the ones the channels see. So
sample n of input 0 and sample n of input 1 are what the two inputs' pins held at one clock
edge, and the bands' measurements share a time only if both front ends changed their pins
for the same sampling instant: two converters clocked from one source, with their outputs
meeting the setup and hold of that edge. The core does not align inputs that arrive on
different edges; that, and the pins' timing against the clock, belong to the top level and
its constraints.

Real samples need a nonzero IF. At zero IF a real stream holds one projection of the signal
only, so at some carrier phases a component is absent from the samples altogether: a pilot,
which is in quadrature to its data component, can vanish from them.

Every channel of a core is the same (`rtl/channel.v`'s parameters), and what a channel
tracks is set at run time: its input, its code and the code's length. By default
`CODE_LEN` = 10230 with `DATA_CODE` = 1: each channel has a code memory of 10,230 chips and a
second one for a data component's code, as a signal tracked on its pilot needs (GPS L5,
Galileo E5a), and takes a shorter code by its `CH_CODE_LEN` (1,023 for L1 C/A). With
`CODE_LEN` = 1023 and `DATA_CODE` = 0 the channels hold an L1 C/A code and nothing more
(`build.sh N ca`). The sample format does not depend on the build.

A code is whatever its memory holds, entry by entry, so the entries need not be chips.
Galileo E1's 4,092-chip codes with their square subcarrier load as 8,184 half chips
(`pyrx.signalspec.E1.replica`; E1-C in the code memory, E1-B in the data code's), with
`CH_CODE_LEN` = 8184 and a code step for 2.046 MHz: a code period is then 4 ms. On the L1
recording's Galileo E02 (46.7 dB-Hz), with the NCOs fixed where `pyrx`'s acquisition found the
satellite, the model's prompt sums over four whole periods are 29,001 to 33,311 in magnitude
on the code and 527 to 2,837 four chips away. `recording_e1_one_code_period` in
`fpga/tb/cocotb_channel.py` holds the RTL to the model's dumps over two periods, with the
sums on the code above 14,500 and the ones four chips away below 4,644, and
`e1_code_period_through_the_core` in `fpga/tb/cocotb_core.py` holds one period through the
register map. That is a correlation, not a tracking loop (see "Not built" below).

The core does not elaborate with more
than 32 channels (the map's slots) or with a code longer than 16,352 chips (511 words:
the word index of `CODE_WR_ADDR` has nine bits and stops one past a code's last word), and `targets/evn/build.sh` takes a channel count from 1 to 32.

Per sample, a channel (`rtl/channel.v`, `fpgamodel.channel.Channel`) does the following, all
in integers; the model's `step` method is the definition and the cocotb benches hold the RTL to
it exactly.

1. The top three bits of the 32-bit carrier NCO select one of eight local-oscillator phases.
   Each component of the oscillator takes the values ±1 and ±2: (cos, sin) runs through (2, 1), (1, 2),
   (−1, 2), (−2, 1), (−2, −1), (−1, −2), (1, −2), (2, −1). The product of a ±1/±3 sample and
   a ±1/±2 oscillator value is one of ±1, ±2, ±3, ±6: a lookup, no multiplier. The in-phase
   mix is sample × cos, the quadrature mix is −sample × sin, the replica being exp(−j·phase)
   as in `pyrx.correlator`. A complex sample (I, Q) times the same replica is
   (I·cos + Q·sin, Q·cos − I·sin), each ±1 or ±3 since |cos| and |sin| differ.
2. The code phase is a chip index, 0 to `CH_CODE_LEN` − 1, and a 34-bit fraction of a chip. The prompt
   chip is the code bit at the index; early and late are the chips `SPACING_Q` quarter chips
   ahead and behind (0.25 chip by default, pyrx's spacing; 0.5 chip as the alternative),
   decided on the top two bits of the fraction. A set code bit is a chip of value −1 and
   negates the mix.
3. Six accumulators, early/prompt/late × I/Q, 25 bits wide, wrapping on overflow: a dump
   of up to 2,796,202 samples at ±6 each cannot wrap them, and 20 code periods of 38,400
   samples (1 ms at 38.4 MHz) are 768,000. Of a 4 ms code at that rate, 153,600 samples a
   period, 18 periods are inside the bound and 19 are not. Nothing checks the count, and a
   code step far below the code's rate makes a dump that long. A channel with the
   data code has two more, `IPD` and `QPD`: the same mix times the data code's chip at the
   chip index, the prompt position, on the pilot's code phase (the two codes of a satellite
   are chip-aligned). That makes eight sums per dump.
4. The two NCOs advance by their step words; a carry out of the code fraction advances the
   chip index. When the index passes the end of the code, a code period ends and the step
   words written since the last one take effect. Every `CH_INTEG` code periods (1 to 20,
   1 by default) the sums are also dumped into the holding registers, the accumulators
   restart with the next sample and the dump count increments, so a dump is 1 to 20 ms of
   L1 C/A and a step update never waits longer than one code period. A pilot channel is
   run with `CH_INTEG` = 1: every 1 ms code period carries one chip of the pilot's secondary
   code, which the loop outside the FPGA removes before it sums further, and the data
   component's symbols are formed outside from the 1 ms `IPD`/`QPD` sums. The count of
   periods toward a dump survives a disable, as the sums do; the integration restart
   (`CH_CTRL` bit 1, below the channel table) written to a disabled channel zeroes both.
   To start a long integration on a chosen code period (a data-bit edge after a
   reacquisition, say), write that bit to the running channel during the code period before it: the dump at that period's end holds
   the periods since the last dump, and every later dump follows it by `CH_INTEG`. The write
   has to be on the register bus two clocks or more before the clock that takes the
   period's last sample; later than that it ends the period after. A master on the SPI
   cannot place a write to the clock: it writes early in the period, and the time of the
   next dump says which period it ended.

The carrier step word is `round(f / f_sample × 2^32)` modulo 2^32 (a negative frequency is its
two's complement) with `f` the IF plus Doppler
(`fpgamodel.channel.nco_step`). The sign of the IF is the sign of `f`, and nothing else in
the core knows it. A complex input carries a signal below zero frequency as it is. A real
input holds both signs of every frequency, and the step's sign chooses the one the channel
follows: with the opposite step the sums are the conjugate ones. They are that exactly when
the opposite channel starts from the complement of the other's phase word, every bit
inverted, since the two phases then stay complements and the oscillator's eight steps mirror
each other. From the negated phase word, 0 for 0, the two differ at every sample whose phase
lies exactly on the boundary between two of the eight steps, where the two oscillators fall
to different sides. That is a few counts in a 1 ms dump at most settings (6 at most in
noise at 6 MHz plus a Doppler, from phase 0) and more than a thousand where every sample is
on a boundary: from phase 0 at exactly a quarter of the sample rate, 6 MHz at 24 MHz, up to
1,864 in 160 dumps of noise whose sums are about 530 rms. A front end whose oscillator is above the band
delivers the signal at IF − Doppler with its phase reversed; a negative IF, `f` = −IF +
Doppler, follows the image whose phase is the signal's, so Doppler and carrier phase keep
their sense. That is for front ends that mix from above: the MAX2771's mixer takes its
oscillator below the band only (its data sheet asks for low-side injection), so with that
part every IF is positive. The code step word is `round(chip rate / f_sample × 2^34)`,
chips per sample with 34 fraction bits (`fpgamodel.channel.code_step`), so the chip index
advances at most once per sample and the sample rate only has to exceed the chip rate: L1 C/A
at 38.4 MHz is 0.027 chips per sample, a 10.23 Mchip/s code 0.266 (0.426 at the 24 MHz of the
L5 band recording). The cost of the sample formats and the 3-level oscillator against a float
correlator is measured below.

Both words are rounded to the nearest integer, an exact half to the even one (Python's
`round`), which leaves the carrier within f_sample / 2^33 of the frequency asked for (0.0045 Hz
at 38.4 MHz) and the code within f_sample / 2^35 (0.0011 chips/s). The carrier word is taken
modulo 2^32, so `f` must be less than f_sample in size, and `f` and `f` − f_sample are one
word. The code word must fit its 34 bits, so the chip rate runs from 0 to just under f_sample.
A code step of 0 is a word the channel takes and cannot leave: step words reach a running
channel at the end of a code period, and with a step of 0 no period ends, so the channel
takes no later step, gives no dump and keeps a restart waiting. Write the steps before the
enable, and if a channel was enabled with a code step of 0 (its step frame was lost and its
enable landed), disable it, write the steps and enable it again: a disabled channel takes
them at once.

Not built: anything for secondary codes in the FPGA and the search for them; tracking of
Galileo E1, which wants dumps at the 1 ms epochs inside its 4 ms code (`CODE_EPOCHS` is in
the map for that and reads 1) and a check against the side peaks of its correlation; and
sixteen channels, eight satellites on two bands, which this device does not hold with this
toolchain ([Boards](#boards)).

## Register map

`rx_core` exposes everything on a 16-bit word-address, 32-bit data bus (`fpgamodel.regmap`
holds the same constants). A write lands on the clock where `bus_we` is high; a read returns
its word the clock after `bus_re`. Unmapped addresses read zero and ignore writes. Reads have
no side effects: the SPI slave fetches a read frame's words ahead of sending them, whether or
not the master goes on to clock them out, and a master repeats a read whose check failed, so
no register snapshots, latches or clears on a read; anything that needs a snapshot takes it on
a write.

The words used below. A *channel* is one correlator with its registers. The map has 32
channel *slots*, a build fills the first `N_CHANNELS` of them, and channel k is the one in
slot k. An *input* is one of the two sample streams, and each channel takes one (`CH_CTRL`
bits 3:2); the *source* is where both inputs' samples come from, the pins or the playback
RAMs (`CTRL` bit 2). A code *period* is `CH_CODE_LEN` chips. An *epoch* is the unit dumps
are counted in, one code period in every build so far (`CODE_EPOCHS`). A *dump* is the set
of sums over `CH_INTEG` epochs, handed to the master together.

Global block at `0x0000`:

| Offset | Name | Access | Notes |
|---|---|---|---|
| 0x00 | `ID` | R | `0x50474E53` |
| 0x01 | `VERSION` | R | `0x001F0500`: bits 15:0 = `0x0500`, the register map's version; bit 16 = measurement latch, bit 17 = `CH_START_SAMPLE`, bit 18 = SCK-clocked slave with a four-lane data phase, bit 19 = event stamp, bit 20 = SPI frames with a word count and a check byte in the header. A master compares the whole word: an image with another map version or without bit 20 lays out its registers or its frames differently, and this page describes neither |
| 0x02 | `CTRL` | RW | bit0 global enable, bit1 soft reset (self-clearing, resets everything but the RAM contents: playback samples and code chips; the other bits of the write that sets it are cleared with the rest, as is a write on the bus clock right after it, so write the mode again afterwards; a second soft reset on that clock is taken, and the clock after it is then lost as well), bit2 source of both inputs (0 pins, 1 playback); bit 3 reads 0 and is ignored (the sample format is `INPUT_FMT`) |
| 0x03 | `STATUS` | R | bit0 pll_lock, bit1 playback running, bit2 playback done. On the register bus a read on the clock right after a `PLAYBACK_CTRL` start still returns the last run's done; the clock after that shows the new run. A read over the SPI is always later |
| 0x04 | `SAMPLE_CNT_LO` | R | valid samples since reset, counted while `CTRL` bit 0 is set; live. The count is 48 bits and wraps to 0 (after 85 days at 38.4 MHz) |
| 0x05 | `SAMPLE_CNT_HI` | R | bits 47:32 of the same count, live: for a coherent 48-bit value use `MEAS_SAMPLE_LO/HI` after a `MEAS_TRIG`, or read `LO`, `HI`, `LO` and retry when `LO` wrapped |
| 0x06 | `DUMP_PENDING` | R | bit k = channel k holds a dump that has not been acknowledged (`DUMP_ACK[k]`) |
| 0x08 | `MEAS_TRIG` | W | write 1: measurement strobe on the next valid sample after the write; a write on the clock of a periodic strobe gets its own strobe one valid sample later |
| 0x09 | `MEAS_PERIOD` | RW | valid samples between periodic strobes, counted from the write: `MEAS_PERIOD` valid samples pass after it without a periodic strobe and the next one is latched (its `MEAS_SAMPLE` is the sample count after the write plus `MEAS_PERIOD`); 0 = off |
| 0x0A | `N_CHANNELS` | R | channels in this build, 1 to 32 (the core's `N_CHANNELS` parameter): 1, 10, 11 or 12 in the EVN builds of [Boards](#boards) |
| 0x0B | `PLAYBACK_CTRL` | W | bit0 start, one-shot from sample 0 of both playback RAMs |
| 0x0C | `PLAYBACK_LEN` | RW | samples to play; a run plays at most `PB_DEPTH` of them, and the register reads back what was written, not the clamped length. 0 is done at once, and 0 is its reset value |
| 0x0D | `PB_DEPTH` | R | size of each playback RAM in samples |
| 0x0E | `MEAS_SEQ` | R | measurement strobes since reset (32 bits; wraps to 0); read it before and after a channel's `MEAS_*` words and read again if it changed |
| 0x0F | `LINK_STATUS` | R | the SPI slave's error counters; each counts frames modulo its width (65,536, 256 and 256), so compare two reads. Bits 15:0: frames rejected by their header, for a command byte without the signature or a check byte that does not match; nothing of such a frame reaches the bus. Bits 23:16: frames in which a request found no room on its way to the fabric side, a write word or a frame's header, a read's included (only a stalled fabric clock does this; from the first request refused, the rest of the frame is dropped too). Bits 31:24: read frames in which a word was due and had not arrived (the frame returns zeros from that word on and the complement of its CRC-16); the slave takes a word of the frame at the last bit of the one before it, so a read cut short can count here for a word the master did not go on to clock out. A read that finds a word of an earlier frame still waiting when its header ends counts here too, and is answered the same way ([Frame spacing](#frame-spacing)). A soft reset zeroes all three, on the fabric side: an event still on its way across from the SCK side when the reset is written counts after it |
| 0x10 | `CODE_LEN_MAX` | R | chips of code memory per code, the largest `CH_CODE_LEN` a channel takes (the core's `CODE_LEN` parameter): 10230 in the default build and 1023 in the one with C/A-length memories; a build can set any length up to 16,352 |
| 0x11 | `N_SUMS` | R | correlator sums per dump: 6, or 8 in a build with the data code |
| 0x12 | `CODE_EPOCHS` | R | epochs per code period: 1 in every build so far. An epoch is `CH_CODE_LEN` / `CODE_EPOCHS` chips, `CH_INTEG` counts epochs per dump and `DUMP_CNT` counts dumps. The number is one for the whole core, while the code length is each channel's: it can describe a build in which every channel is dumped the same number of times per code period, not Galileo E1 with four epochs in its code beside channels with one, which needs the number per channel |
| 0x13 | `BUILD_ID` | R | which image this is: the core's `BUILD_ID` parameter, 0 unless a build sets it. `targets/evn/build.sh` sets bits 31:4 to the first seven hexadecimal digits of the commit the image was built from, bit 0 when the tree had uncommitted changes and bits 3:1 to zero, and writes the word into `report.txt`; it reads 0 from a build made outside a checkout and in the benches, but for the case that sets one |
| 0x14 | `N_INPUTS` | R | sample inputs: 2 |
| 0x15 | `INPUT_FMT` | RW | bit i: the format of input i's samples (0 real, 1 complex, see above; reset 0; write it while the channels on that input are disabled: a change while one runs corrupts that dump, and since a disabled channel keeps its partial sums, enable each of them with the integration restart (`CH_CTRL` bit 1) or discard its first dump after a change) |
| 0x16 | `LINK_STATUS2` | R | bits 15:0: write frames whose last word did not land, counted modulo 65,536: a CRC-16 that did not match, a frame that ended after its header and before its CRC-16 was complete, a word that found no room on its way to the fabric side (such a frame counts in `LINK_STATUS` bits 23:16 as well). A write frame whose header found no room is an overrun in `LINK_STATUS` and is not counted here, and neither is one rejected by its header (`LINK_STATUS` bits 15:0): [Writes](#writes) says what a master does with the three counts. A soft reset zeroes it. Bits 31:16 read zero |
| 0x40 + k | `DUMP_ACK[k]` | W | one word per channel, k = 0 to 31: a write clears channel k's bit of `DUMP_PENDING` if, and only if, the word (all 32 bits) equals the `DUMP_CNT` of the dump in the channel's holding registers; a dump that lands on the clock of the write wins. A word for a channel the build does not have is ignored. Reads 0 |
| 0x100 | `PB_ADDR0` | RW | word index into input 0's playback RAM; a `PB_DATA0` write at or past the end (`PB_DEPTH` / 16 words) is dropped and leaves it there |
| 0x101 | `PB_DATA0` | W | 16 samples of input 0, bits [2i+1:2i] = sample 16·addr+i; auto-increments `PB_ADDR0`; burst it with a fixed address (command bit 6 = 0) |
| 0x110 | `PB_ADDR1` | RW | the same for input 1's playback RAM, with its own index |
| 0x111 | `PB_DATA1` | W | 16 samples of input 1, as `PB_DATA0`; auto-increments `PB_ADDR1` |
| 0x200 | `EVT_CTRL` | RW | event stamp: bit0 enable, bit1 edge (0 rising, 1 falling) |
| 0x201 | `EVT_SEQ` | R | events stamped since reset (32 bits; wraps to 0) |
| 0x202, 0x203 | `EVT_SAMPLE_LO/HI` | R | the 48-bit sample count at the latest event, the count `MEAS_SAMPLE` uses |
| 0x204 | `EVT_MISSED` | R | events dropped because they came before 16 samples had passed since the last stamp (32 bits; wraps to 0) |

Channel k at `0x1000 + k·0x100` (up to 32 channels):

| Offset | Name | Access | Notes |
|---|---|---|---|
| 0x00 | `CH_CTRL` | RW | bit0 enable; bit1 `INTEG_RESTART`: write 1 to start the channel's integration again (below the table), reads 0; bits 3:2 the sample input the channel takes, 0 or 1 (reset 0). The input is taken from a write that finds the channel disabled, so the write that enables a channel can name its input; a write to an enabled channel, the one that disables it included, leaves the input as it is, and so does a 2 or a 3, whose enable and restart bits are taken all the same |
| 0x01, 0x02 | `CH_START_SAMPLE_LO/HI` | R | the 48-bit sample count of the first sample the channel accepted after its latest enable (the sample its NCOs run from; the carrier phase of [Measurement reads](#measurement-reads) does not need it). 0 after a reset; a disabled channel keeps its last value, and so does an enabled one until it accepts its first sample |
| 0x03 | `CARR_STEP` | W | carrier NCO step, cycles per sample × 2^32; staged until `CODE_STEP` is written |
| 0x04 | `CODE_STEP` | W | bits 31:0 of the code NCO step, chips per sample × 2^34; its write commits `CARR_STEP`, `CODE_STEP_HI` and itself together, and they take effect at the end of the code period, or at once while disabled and in the seven clocks after the enable is written |
| 0x05 | `CARR_PHASE` | W | carrier NCO phase; written only while disabled |
| 0x06 | `CODE_PHASE_FRAC` | W | bits 31:0 of the code phase's 34-bit chip fraction; written only while disabled |
| 0x07 | `CODE_CHIP` | W | the code phase in quarter chips, 0 to 4·`CH_CODE_LEN` − 1 (4091 for L1 C/A): the chip index of the prompt tap times four, plus the top two bits of the chip fraction; written only while disabled; a value past the end is ignored |
| 0x08 | `SPACING_Q` | RW | early/late offset in quarter chips, 1 or 2 (reset 1; 0 and 3 act as 1 and read back as written). A write acts from the next sample, so the dump under way when it lands holds early and late sums of both spacings |
| 0x09 | `CODE_WR_ADDR` | RW | code word address, 10 bits: bits 8:0 the word index in a code (0..31 for 1023 chips, 0..319 for 10,230), bit 9 (0x200, `fpgamodel.regmap.CODE_WR_DATA_CODE`) selects the data code's memory. Each `CODE_WR_DATA` write that is taken adds 1, so after a memory's last word the index stands one past it (32 for 1023 chips, 320 for 10,230, whatever `CH_CODE_LEN` is) and stays there: it does not carry into bit 9 and does not wrap, and further writes are dropped until the address is written again. Write it before each code. A write to the address itself is taken on an enabled channel too, where `CODE_WR_DATA` is not |
| 0x0A | `CODE_WR_DATA` | W | 32 chips, bit i = chip 32·index+i, set = chip value −1 (chip 0 is the first chip of the code's period, the first one a signal definition lists: Galileo E5a-I code 1, listed as 3CEA9D… in hexadecimal, has 0xB9573C in bits 23:0 of word 0); auto-increments `CODE_WR_ADDR`; burst it with a fixed address (command bit 6 = 0). Taken only while the channel is disabled: a write to an enabled channel changes nothing, the address included. A write to a word the build does not have (an index past the memory's last word, or the data code in a build without one) is dropped and leaves the address where it is |
| 0x0B | `DUMP_CNT` | R | dumps since the reset, counted when the dump lands two clocks after its last sample: the first dump is 1. 32 bits; it wraps to 0 after 2^32 dumps (49.7 days of 1 ms dumps), and 0 is then a dump's count like any other |
| 0x0C | `DUMP_MISSED` | R | dumps that landed while the pending bit was still set (16 bits; wraps to 0, so compare two reads modulo 2^16) |
| 0x0D | `CH_INTEG` | RW | epochs (code periods, with `CODE_EPOCHS` = 1) per dump, 1 to 20 (reset 1; a write of 0 stores 1, of more than 20 stores 20); takes effect at the next dump, or at once while disabled and in the seven clocks after the enable is written |
| 0x0E | `CODE_STEP_HI` | W | bits 33:32 of the code NCO step (reset 0): 0 for any code below a quarter chip per sample, L1 C/A included; 1 for a 10.23 Mchip/s code at 38.4 MHz. Staged like `CARR_STEP` until `CODE_STEP` is written |
| 0x0F | `DUMP_HEAD` | R | the same word as 0x0B, the first word of a dump burst |
| 0x10..0x15 | `IE, QE, IP, QP, IL, QL` | R | the last dump: the in-phase and quadrature sums of the early, prompt and late taps, each a two's-complement number of 25 bits, sign-extended to the 32-bit word. Like every word it crosses the link high byte first |
| 0x16, 0x17 | `IPD, QPD` | R | the data code's prompt sums of the last dump, in a build with `N_SUMS` = 8 |
| the rest of 0x10..0x2F | `DUMP_TAIL` | R | bits 31:24 the channel's number k, bits 23:16 zero, bits 15:0 the low half of `DUMP_CNT`. Every offset of the dump block that holds no sum in this build reads this word (from 0x18 on with eight sums, from 0x16 on with six): an auto-increment read of `N_SUMS` + 2 words from 0x0F is `DUMP_HEAD`, the build's sums, `DUMP_TAIL` |
| 0x30..0x35 | `MEAS_CODE_PHASE_FRAC, MEAS_CODE_CHIP, MEAS_CARR_PHASE, MEAS_DUMP_CNT, MEAS_SAMPLE_LO, MEAS_SAMPLE_HI` | R | the measurement latch: the channel's code phase (low 32 fraction bits, and the quarter-chip index as in `CODE_CHIP`), carrier NCO phase and dump count as they stood before the strobed sample (the count includes a dump completed the sample before, which `DUMP_CNT` shows two clocks later), and that sample's count (48 bits, the same in every channel) |
| 0x36 | `CH_CODE_LEN` | RW | chips per code period of this channel's code, 4 to `CODE_LEN_MAX` (reset: `CODE_LEN_MAX`): the code is the first `CH_CODE_LEN` chips of the code memory, and of the data code's. Taken only while the channel is disabled; a value outside the range is ignored. A write that is taken also sets the code phase to chip 0 with fraction 0, in the channel and in the stored `CODE_CHIP` and `CODE_PHASE_FRAC`, and loads the stored `CARR_PHASE` with them: write the length first, then the phase words |

### Phase words

A write to any of `CARR_PHASE`, `CODE_PHASE_FRAC` or `CODE_CHIP` on a disabled channel loads all
three into the NCOs, so write all three. The code phase in chips is `CODE_CHIP` / 4 +
`CODE_PHASE_FRAC` / 2^34; `fpgamodel.compare.start_phase` gives the two words for a code
offset. The step and phase words are write-only (they read
zero): the live phase is read through the measurement latch, and reading written values back
would cost a third of each channel's readback mux. A phase load leaves the running sums alone, so on a channel
that has run before, the first dump after it carries the earlier partial period, unless the
write that enables the channel carries the integration restart.

`CH_CTRL` bit 1 starts a channel's integration again. Bit 0 and the input field of the same
write are taken as in any `CH_CTRL` write, so write the restart with the enable bit and the
input as they should stay. What it does depends on the channel as that write leaves it:

- On a running channel, one whose enable was written at least eight clocks earlier, the
  code period under way becomes the last of the current integration: at its end the sums
  dump as usual, the count of periods starts again and the next `CH_INTEG` is taken, as at
  any dump. The period under way is the one whose last sample is taken two clocks or more
  after the clock of the write. Written twice in one period it acts once, and with
  `CH_INTEG` = 1 it changes nothing.
- On a channel that is disabled, or enabled by this write or by one in the seven clocks
  before it, the count of periods and the running sums are zeroed. Samples the channel had
  already taken are added first, and a dump among them lands (two clocks at most), so a
  write that disables with the restart loses nothing of the integration that was ending.
  The holding registers, the pending bit and `DUMP_CNT` are not touched.

A restart of the first kind that is still waiting when the channel is disabled stays
waiting and ends the first code period after the next enable; a restart of the second
kind drops it. After a phase load, a `CH_CODE_LEN` or an `INPUT_FMT` change, or a change of
its input, on a channel that has run before, write the restart in the `CH_CTRL` write that
enables the channel: its first dump then holds no sample from before the enable. The first
code period after a phase load runs from the loaded code phase to the code's end, so that
dump is a whole number of periods only for a loaded phase of 0, and is short by the loaded
phase otherwise. A channel that moves to another input is disabled first; `INPUT_FMT` is
written next if the input's format changes, with every channel of that input disabled; and
one `CH_CTRL` write then enables it with the input and the restart.

A slot given to another signal keeps what the old one left. The holding registers, the
pending bit and `DUMP_CNT` survive a disable and a restart, and a dump can still land in the
two clocks after the disable. So before the enable for the new signal, serve the slot once
more, or read `DUMP_CNT` and write it to `DUMP_ACK[k]`: the pending bit is then clear, and
the first dump with a later count is the new signal's first. `CH_START_SAMPLE` keeps the old
enable's count until the channel accepts its first sample, and its two words change with
that sample, so read it after the first dump of the new enable.

### Dump service

The service of a dump is two transfers: a read burst, then a write that acknowledges the dump
by its count. Start one when the channel's bit of `DUMP_PENDING` is set.

A dump lands two clocks after the channel takes the last sample of its integration: on that
clock the holding registers and `DUMP_CNT` change together, and on the next one the pending
bit is set and, if it was set already, `DUMP_MISSED` counts. One that lands while the previous
dump is being read replaces the holding registers at once, so a read can mix two dumps. Read
`N_SUMS` + 2 words from 0x0F in one auto-increment burst (eight words in a build with six
sums, ten with eight): `DUMP_HEAD`, the build's sums and `DUMP_TAIL`. The burst is whole when
the low 16 bits of head and tail agree, and it is channel k's when bits 31:24 of the tail are
k and bits 23:16 are zero. If not, discard what was read and read again without
acknowledging (the new dump is pending, and `DUMP_MISSED` counted the one it replaced). The
tail holds 16 bits of the count, so a burst that takes 65,536 of the channel's dumps or more
(65.5 s at 1 ms dumps) can pass the test with the sums of two dumps: a master that can be
held up that long bounds the time of a burst. Take
the burst's length from `N_SUMS`: a longer burst still ends on `DUMP_TAIL`, since the rest of
the dump block reads it, but eight words from a build with eight sums end on `IPD`. The burst
is one read frame: head and tail are compared on a burst that has passed the frame's own check
([Reads](#reads)), and one that failed it is read again like any read.

Then write the head's word, the dump's count, to `DUMP_ACK[k]`. The pending bit clears only
if that is the count of the dump in the holding registers when the write lands, so a dump
that was not read is never acknowledged: if a newer one landed after the burst, the write
matches nothing, the bit stays set and the next service reads that dump (the bench's
`read_dump` and `read_dumps_now` are the reference).

Send every acknowledgment as a write frame of its own, of one word, and only for a dump that
was read. The `DUMP_ACK` words are contiguous, and on the register bus one burst can
acknowledge many channels, but over the SPI a burst is not safe: its words before the last
go to the bus as they arrive, before the frame's CRC-16 is checked ([Writes](#writes)). A
word for a channel that was not read, sent as the count acknowledged last there, is one bit
error away from the count of the dump that waits there unread whenever the count sent is
even, and that error clears the
dump's bit although the frame fails; repeating the frame does not bring the dump back. The
one word of a one-word frame is the frame's last, and lands only with a matching CRC-16.

The core's `dump_irq` output (the DUMP_IRQ pin of a board) is the OR of the pending bits, a
level: it stays high for as long as any channel has a dump waiting, and does not move for a
dump that lands while it is high. A master that takes it as an edge reads `DUMP_PENDING`
again after serving, and serves until that reads zero.

Three rules go with it:

- `DUMP_CNT` starts again at 0 with any reset, soft (`CTRL` bit 1) or hard, and the first
  dump after it is count 1. So the count acknowledged last is 0 for a channel never
  acknowledged and after every reset: a count kept across a reset could equal that of a
  later dump not yet read.
- A write has no reply. The link's counters say when a write frame did not land
  ([Writes](#writes)), and the service does not depend on them: if an acknowledgment does not
  arrive, the bit stays set and the next service reads the same `DUMP_CNT` again: drop a dump
  whose count has already been taken, and acknowledge it again.
- `DUMP_MISSED` counts a dump that lands while the bit is set, also when the earlier dump was
  read and only its acknowledgment was still on the way. The record of a lost dump is
  `DUMP_CNT`, which counts every dump: a step of d between two dumps read, taken modulo
  2^32, means d − 1 dumps lost (after count 7, count 9: one dump, the eighth). Servicing a
  dump within one dump period keeps that from happening.

### Measurement reads

The measurement latch is what pseudoranges are built from: one strobe, by `MEAS_TRIG` or
every `MEAS_PERIOD` samples, captures every channel's state on the same sample, so the code
phases of different channels are comparable to the sample. A periodic strobe can land while
the six words are being read, so read `MEAS_SEQ` before and after them and read again when it
changed; for pseudoranges, which pair several channels on one strobe, put the one check around
the whole set of channel reads. A `MEAS_TRIG` strobe waits for the next valid sample, so
words read right after the write can be the strobe before, with `MEAS_SEQ` the same on both
sides: read `MEAS_SEQ` before the write and wait until it has moved before reading the
latch. A disabled channel, or one still in the eight clocks after its enable, latches its
frozen state on every strobe.

The latched code phase is a time within one code period. A transmit time also needs the
number of periods since a known epoch, which the core does not keep: `MEAS_DUMP_CNT` counts
dumps, of `CH_INTEG` periods each and shifted by a restart, so the firmware counts the code
periods of each channel itself, from the dumps it reads, and puts the data's bit and frame
timing on top.

The carrier NCO advances only on the samples a channel accepts: from the phase it holds at its
first accepted sample (`CH_START_SAMPLE`) it adds its step word at every sample, modulo one
cycle, and `MEAS_CARR_PHASE` is that sum at the latched sample. While the loop is locked the
sum is the phase of the received carrier at that sample, whatever phase the channel was loaded
with and whenever it was enabled: the loop has steered both out (on a signal with data bits
it holds that phase or the one half a cycle from it, until the data's polarity says which).
The carrier phase an observable needs is

    MEAS_CARR_PHASE / 2^32 − f_IF × MEAS_SAMPLE / f_sample      (cycles, modulo one)

with neither the loaded phase nor the start sample in it. It is the integral of the Doppler
from sample 0 plus the carrier's phase there, so every channel of a band has one origin, the
IF's phase at sample 0 (`pyrx`'s origin too), wherever it started, and the differences between
satellites keep their integers. A phase that subtracts the loaded phase and counts the samples
from the channel's own start keeps f_IF × (start sample) / f_sample less the loaded phase, a
different fraction of a cycle in every channel.

f_IF is the band's carrier frequency less the local oscillator's, signed as in the step word
([Sample encoding and channel arithmetic](#sample-encoding-and-channel-arithmetic): negative
for an oscillator above the band), and it is that nominal frequency exactly, not the frequency
of a step word. An NCO runs at a multiple of f_sample / 2^32 (0.009 Hz at 38.4 MHz), and the
word nearest an IF of 6.18 MHz is 0.0018 Hz low. The loop makes up for that as for any other
frequency error, so the latched phase follows the carrier, and a rounded IF in the formula
would put a ramp of 154 cycles a day into every phase of the band. f_IF / f_sample is a ratio
of two integers (103 / 640 for 6.18 MHz at 38.4 MHz): reduce `MEAS_SAMPLE` modulo the
denominator first and the term is exact for any run, where a product in floating point loses
the fraction as the count grows (single precision within a second). Only a latch predicted
from the words written, as the benches compare the core with the model, is the loaded phase
plus the step words over the samples from `CH_START_SAMPLE` on.

A disabled channel keeps its NCO phases, so one enabled again without the three phase words
starts from where it stopped: write them before every enable, for the code phase's sake.

The latch gives the phase modulo one cycle, and the whole cycles between two strobes are
the receiver's to count. `fpgamodel.obs.Turns` counts them from the step words the loop
wrote: the word of a dump's result is in force from the second code period after that
dump, and with every period between two strobes taken as equally long the words give the
phase's advance to a small part of a cycle. The latched phases give its fraction exactly,
so the estimate only has to name the whole turns; what it is off by after that is kept as
a residual, and a count whose residual is over a quarter of a cycle is not believed (the
phase then carries the lost-lock bit). The words of the last 19 periods are kept, so a
set that comes some dumps after its strobe is still counted from the words that were in
force at it.

A strobe's latches are taken as one record, a latch set: the strobe's sequence number,
its sample count and the four words of every channel the set holds, read under the one
`MEAS_SEQ` check. The sequence number, the sample count and the dump counts are extended
by their differences from one set to the next (`fpgamodel.obs.Extender`), so none wraps
in a run of any length, as long as a counter moves by less than half its range between
two sets.

`fpgamodel.channel.Channel.measurement` returns the latch's first four words for the model;
its `sample`, like `Dump.sample`, is the channel's own count of the samples it processed
while enabled, which equals `MEAS_SAMPLE` only for a channel whose enable was in effect
before the first valid sample and never dropped since.

### Event stamp

The event stamp ties an outside edge to the sample count: an IMU's data-ready line, a pulse
per second, on the bench a timer output of the MCU. The `evt_in` pin passes a two-flop
synchronizer, and the chosen edge latches the sample count as it stands two to three clocks
after the pin changed, depending on where in a clock period it did: the index of the sample
going in on that clock, or of the next one to come when none is. With the pins as the source
and a sample on every clock, that sample was on them a clock earlier, one to two clocks
after the event pin changed; with samples that skip clocks the next one to come can be any
number of clocks later. A pulse must last longer than
a fabric clock period to be seen. `EVT_SEQ` counts the stamps. Read `EVT_SEQ`, the two sample
words and `EVT_SEQ` again, and read again when it changed: that check is what keeps a read
whole, since a stamp can be replaced 16 samples after it was taken. An edge that comes before
16 samples have passed since the last stamp is not stamped but counted in `EVT_MISSED`; the
spacing is counted in samples, so with no samples flowing only the first edge is stamped.

The stamp goes to the first edge the pin shows, with no debouncing and no check that the level
holds. A glitch ahead of the real edge therefore takes the stamp, and the real edge shows only
as a count in `EVT_MISSED` (within 16 samples of the glitch) or as a second stamp. A source
that can glitch needs conditioning ahead of the pin.

### Enable timing and playback start

Three things to know when driving the bus. A channel's enable takes effect eight clocks after
it is written (the channel spends them re-reading the chips around its code phase, so a phase
or code write followed at once by enable is still exact). The sample rate must exceed the
chip rate, because the chip index advances at most once per sample. And playback runs from the clock `PLAYBACK_CTRL` is written, whatever the global enable, the
source and the channels are doing, so write it last: `INPUT_FMT` and each channel's
`CH_CODE_LEN`, code and samples, steps and phases,
`CH_CTRL`, `CTRL` (enable and the playback source), `PLAYBACK_LEN` (0 after a reset, which
ends a run at once), then `PLAYBACK_CTRL`, at least eight clocks
after the last `CH_CTRL` write on the direct bus (any SPI transaction is far longer). The
first two have reset values that suit only some signals: real samples on both inputs, and
the build's longest code, so an L1 C/A channel in a build for 10,230 chips that is left at
its reset length ends its first code period after 10 ms instead of 1. `CH_CODE_LEN` comes
before the phase words because it zeroes the code phase. A channel
enabled or a source selected after the start misses samples and nothing flags it, and
`PLAYBACK_CTRL` written while a run is in progress is unsupported. So is a write to
`PB_DATA0` or `PB_DATA1` during a run: the RAM is read as it is played, and a word written
ahead of the playback's index is played in place of the one loaded. The last dump of a run
lands a few clocks after `STATUS` shows it done, so read `DUMP_PENDING` once more after
that.

## SPI transaction

`rx_spi` puts `rx_core` behind an SPI slave (`spi_slave.v`) with four data lanes. Mode 0 (clock
idle low, data sampled on the rising edge), MSB first, CS active low. A single-lane master uses
lane 0 as MOSI and lane 1 as MISO; the data phase alone can use all four lanes.

| Clocks | Content |
|---|---|
| 8 | command byte, on lane 0 |
| 16 | word address, high byte first, on lane 0 |
| 8 | word count N, on lane 0: 1 to 255, and 0 for 256 |
| 8 | check byte, on lane 0: the CRC-8 of the four bytes before it |
| read: 8 | dummy clocks while the slave fetches the first word; the slave drives no lane (a master may: an OCTOSPI reading on one line keeps lane 0 driven and holds lanes 2 and 3 at 0 and 1) |
| 32 or 8 per word | N 32-bit data words, high byte first: on one lane (lane 0 in for a write, lane 1 out for a read), or on four lanes with the high nibble of each byte first and lane 3 its most significant bit |
| 16 or 4 | the CRC-16 of the five header bytes and the N words, high byte first, on the lanes the data used and from the side that sent the data |
| read: 8 or 2 | closing byte, from the slave: the complement of the CRC-16's low byte as the slave sent it |

| Command bit | Meaning |
|---|---|
| 7 | 1 write, 0 read |
| 6 | 1 auto-increment the word address per word, 0 fixed |
| 5 | 1 data on four lanes, 0 on one |
| 4:0 | the signature `00001` |

So the commands are 0x01 and 0x41 (read, fixed and auto-increment), 0x21 and 0x61 the same on
four lanes, 0x81 and 0xC1 the writes, 0xA1 and 0xE1 the four-lane writes
(`fpgamodel.regmap.CMD_*`). `fpgamodel.frame` is the reference for the frame and its two
CRCs: the bench's SPI master builds every frame with it and checks every read with it. Three
frames as the bytes on the wire, each with its header first:

```
write CODE_STEP_HI = 0, channel 0        81 10 0E 01 85  00 00 00 00  07 F8
write CARR_STEP, CODE_STEP, channel 0    C1 10 03 02 FE  40 00 00 00  2B A5 E3 54  A2 5C
read ID                                  01 00 00 01 C0
the slave's reply                        50 47 4E 53  2C 1A  E5
```

(sent in this order the two writes set 6 MHz and 1.023 Mchip/s at 24 MHz: the code step is
the 34-bit word 0x0_2BA5E354, its high bits first and its low word last, since the write of
`CODE_STEP` commits all three words; the reply follows the read's eight dummy clocks: the
word, the CRC-16, the closing byte).

A frame carries the words its header announces and no more, so a longer burst goes as
several frames: the 9,216 words of a playback RAM as 36 frames of 256, the 320 words of a
10,230-chip code as two. In auto-increment mode the next frame starts at the address after
the last word of the one before; a burst into `PB_DATA0`, `PB_DATA1` or `CODE_WR_DATA` uses
the same fixed address in every frame, since those registers advance their own index. After
a frame's last clock, the last of a write's CRC-16 or of a read's closing byte, the slave
ignores SCK until the frame ends: further clocks write nothing, fetch nothing and count
nothing. Raising CS ends the frame and drops what was incomplete, once CS has been high over
three fabric clock edges with SCK idle ([Frame end](#frame-end),
[Frame spacing](#frame-spacing)).

The slave drives lane 1, or all four in a four-lane read, only while it sends a read's
words, CRC-16 and closing byte; at every other time, and whenever CS is high, all four lanes
are high impedance, so a top level or a board pulls them to a level. Its outputs change on
the falling edge of SCK.

### Header checks

The header is checked twice. A frame that fails either check is ignored up to its CS rise
and counted once in `LINK_STATUS` bits 15:0: nothing of it reaches the bus, and the slave
drives no lane.

The signature is compared when the command byte is complete. It rejects every frame of the
format before this one (that of `VERSION` `0x000F0500`, whose commands end in `10110`),
as sent and slipped by one or two clocks, and a slave of that format rejects these eight
commands. It also rejects a frame that has slipped ahead of the command byte: with these
commands, one, two or three stray clocks ahead of the byte, or its first one, two or three
clocks lost, always fail it, whatever the neighboring bits are.

The check byte is compared at the header's end: the CRC-8 of the command, the address and
the count ([The two CRCs](#the-two-crcs)). It catches every error of up to three bits in
the header's 40 and every error burst within eight bits, so a wrong address or count is
turned away before the first word moves. A header that is wrong in a way both checks pass
(727 of the 91,390 patterns of four wrong bits do pass the check byte) is left to the
CRC-16, which covers the header as each side has it: but the words before the last of a
write burst have then already gone where the damaged header said.

### Reads

After the dummy clocks the slave sends the N words, the CRC-16 and the closing byte, and
releases the lanes. The master computes the CRC-16 over the header it sent and the words it
received, and takes the words only if that CRC and the closing byte are both right
(`fpgamodel.frame.check_read`). A read that fails is repeated, which is always safe: no
register reacts to a read. Bound the repeats, during service as at first contact: a link on
which every read fails is down, and only a master that leaves the loop finds that out.

If a word was not there in time (an underrun, counted in `LINK_STATUS` bits 31:24), the
slave sends zeros from that word on and then a CRC-16 with every bit inverted, so the master
discards the frame without having to read a counter. The closing byte, the complement of
the low byte sent, is then the low byte of the right CRC. The mark is as strong as the
checks it turns around: no single wrong bit lets a marked reply pass the master's two
checks, two in the right places do in a read of six words or more.

The closing byte is there for the read that nobody answers. After a header the slave
rejected, in a frame it ignores, or from an FPGA that is not configured or is held in
reset, the master samples lanes at rest: zeros on one lane, and 0x88 in every byte on four
lanes with a master that holds lane 3 high and lane 2 low until the data (the target README
has the observation). For 512 of the 16,777,216 headers of each read command, two for each
count, the CRC-16 of the header and of data that is all 0x00 is itself 0x0000, and for as
many it is 0x8888 over data that is all 0x88: a CRC alone would take those replies for good
ones. A byte that must be the complement of the byte before it cannot come from lanes that
hold still.

The CRC-16 is of the words as the slave sent them: it covers the link, not the fetch behind
it.

### Writes

The master sends the N words and then the CRC-16 of the header and those words. Words 1 to
N − 1 are queued for the bus as they arrive. Word N is held back, and is queued on the clock
edge that brings the last bit of a matching CRC-16; if any bit of the CRC differs, or the
frame ends first, it is dropped. A queued word is written a few fabric clocks after its
edge, behind the words queued before it. So a one-word write lands whole or not at all,
and a burst that fails has written its earlier words as the wire carried them. For a
master:

- On a running channel, write `CARR_STEP` and `CODE_STEP` as one auto-increment frame of
  two words, every time. `CODE_STEP`, the frame's last word, commits both, so the update
  lands whole or not at all. A frame that fails leaves its `CARR_STEP` staged, and the next
  whole frame replaces it; a `CODE_STEP` written in a frame of its own after that would
  commit the staged word. `CODE_STEP_HI`, which is not next to them, is a one-word frame of
  its own before the two. It is staged as `CARR_STEP` is, but no later pair replaces it: if
  its frame is lost, every pair after it commits the old high bits with the new low word.
  It changes only when a slot goes to a code of another rate, so write it then, and again
  before the pair if the link's counts moved over its frame.
- After a burst into a playback RAM or a code memory that failed, write the index
  (`PB_ADDR0`, `PB_ADDR1`, `CODE_WR_ADDR`) again and repeat the frame: its earlier words
  were written, and the index moved with them. The index is a write like any other, in a
  frame of its own, and a burst behind an index that did not land goes over another block:
  read the index back before the data, and after a failure go back to the last index that
  was read back.
- A write has no reply, so read the link's counters around the writes that matter.
  `LINK_STATUS2` counts the write frames whose last word did not land: a CRC-16 that did
  not match, a frame that ended after its header and before its CRC-16 was complete, a word
  that found no room on its way to the fabric side. Bits 15:0 and 23:16 of `LINK_STATUS` count the frames,
  writes among them, that were rejected by their header or lost a request; a write whose
  header was rejected or found no room is counted there only. When any of the three counts
  has changed over a round of writes, the round has to be made good, and the table below
  says with which writes. The counts do not say which frame it was, and for the two writes
  of a service round they do not need to: a step update is sent again as its one frame, with
  the newest values, and an acknowledgment by its count. An update that lands only as a
  repeat takes effect a code period later than the one it was computed for, and no register
  says which period took it. If the read of the counts fails, read them again before
  sending anything again: a repeat made on a guess sends the one-shot writes twice.
- A `CH_CTRL` write with the restart bit is not repeated as it stood. If the first one
  landed, the repeat finds the channel running and ends the code period under way: with
  `CH_INTEG` = 3, a repeat during the second period puts the dumps at the ends of periods
  2 and 5 where 3 and 6 were meant. After a write that enabled the channel, read `CH_CTRL`
  (a one-word frame lands whole, so bit 0 says whether it did) and repeat the write only if
  it did not land; after a restart on a running channel, the time of the next dump says the
  same.

What the same write does when it is sent again, for every register a master writes:

| Register | The same write again |
|---|---|
| `CTRL` | bits 0 and 2 are levels: no effect. Bit 1 resets again, and what was written since the first reset is gone. Write it as a one-word frame: as a word inside a burst it acts before the frame's check, it zeroes the counts of the frames before it, and when the frame ends right after it, it can zero the count of its own frame too |
| `INPUT_FMT`, `EVT_CTRL`, `PLAYBACK_LEN`, `SPACING_Q`, `CH_INTEG` | levels: no effect |
| `MEAS_TRIG` | a second strobe, on a later sample |
| `MEAS_PERIOD` | starts the count to the next strobe again, also with the value it already holds: every later strobe moves |
| `PLAYBACK_CTRL` | starts the run again from sample 0 |
| `PB_ADDR0`, `PB_ADDR1`, `CODE_WR_ADDR` | no effect until data is written |
| `PB_DATA0`, `PB_DATA1`, `CODE_WR_DATA` | writes the word again, at the next index: write the index first |
| `DUMP_ACK[k]` | no effect: the count is that of no later dump |
| `CH_CTRL` | without the restart bit, no effect on the enable; the input is taken by a write that finds the channel disabled, so a disable sent twice with another input field changes the input the second time. With the restart bit: not as it stood (above) |
| `CARR_STEP`, `CODE_STEP_HI` | no effect: they are staged |
| `CODE_STEP` | commits what is staged at that moment: send it again only as the last word of its pair |
| `CARR_PHASE`, `CODE_PHASE_FRAC`, `CODE_CHIP` | on a disabled channel each loads the three stored words again: no effect if nothing else was written in between. Ignored by an enabled channel |
| `CH_CODE_LEN` | sets the code phase to 0 again: the phase words come after it |

A write can also be lost, or land where it was not sent, without any count moving:

- A frame that ends inside its header, one that follows another frame without a frame end
  between them ([Frame spacing](#frame-spacing)), and one sent during a hard reset
  ([Readiness](#readiness)) are lost.
- A header can be damaged into another header that passes both checks
  ([Header checks](#header-checks)), and the bit that tells a write from a read is one of
  those the damage can change. A write taken for a read (`81 10 0E 01` arriving as
  `01 10 0E 0A`: both have the check byte 0x85) writes nothing, and on four lanes the slave
  drives its reply onto lanes the master is still driving. A read taken for a write puts
  what the lanes hold into registers: the words before the last land, and only the last is
  stopped by the CRC-16 and counted.
- A clock gained or lost after the command byte is out of the signature's reach. Of the
  headers shifted that way about one in 500 passes the check byte (134 of the 72,192 single
  slips of the one-word writes of a ten-channel core), with an address or a count that was
  not sent, and a count above one puts words on the bus ahead of the CRC-16. A slip among
  the words leaves the CRC-16 alone, which one slipped frame in 65,536 passes.

So "whole or not at all" holds for the frame as the slave decoded it. A master that must
know a setting holds reads it back where it can be read, and takes the first dumps and
latches of a channel as the check of the words that cannot.

### The two CRCs

| | Polynomial | Start value | Over |
|---|---|---|---|
| CRC-8, the check byte | 0x07 (x^8 + x^2 + x + 1) | 0xFF | command, address, count |
| CRC-16 | 0x1021 (x^16 + x^12 + x^5 + 1) | 0xFFFF | the five header bytes and the N words |

Both take the bits in the order one lane carries them, the most significant first, with no
reflection and no final inversion; on four lanes a nibble is four such bits, lane 3 first.
The dummy clocks are not covered. Over the ASCII bytes `123456789` they give 0xFB and 0x29B1
(the CRC-16 is the one catalogs list as CRC-16/CCITT-FALSE). The CRC-16 catches every error
of up to three bits in the 8,248 bits of the longest frame, its own 16 included, and every
error burst within 16 bits.

### Frame end

A frame ends when CS has stayed high over three fabric clock edges in a row, not on the CS edge
itself, so a high pulse on CS shorter than a fabric clock period inside a frame does not end
it: with four lanes switching at once over a poor ground return, CS at the slave's pin shows
such pulses. CS falling clears that count of edges at once, without the fabric clock, and both
clock domains take the frame end from it, so the rule holds for a pulse in a frame's first
fabric clocks and for pulses that fall on one fabric clock edge after another as well. SCK
has no such protection, being the clock.

### SCK rate

The frame logic is clocked by SCK itself and crosses to the fabric clock through two small
FIFOs, so SCK is not tied to the fabric clock by a ratio. What bounds it is the first word of
a read: it has the eight dummy clocks to arrive, of which the way there and back takes up to
five fabric clocks and two SCK clocks, so six SCK periods must exceed five fabric clock
periods plus the routing and setup of the two crossings (about 3 ns in the EVN builds):
f_SCK < 6 / (5 / f_fabric + 3 ns). The rated SCK of 25 MHz is inside that for a fabric clock
of 21.1 MHz or more, and well inside it on the EVN (34.9 MHz at the slowest: 240 ns against
146 ns). A board that runs the fabric at 19.2 MHz is bound to 22.7 MHz, and one at 38.4 MHz
to 45 MHz by this rule; in simulation the first word was in time at each of 150 random phases for
SCK up to 1.1 times the fabric clock, and at 40 MHz against 34.9 MHz every word of a long burst was
right. A read that outruns its data returns zeros from the missing word on, then the
complement of its CRC-16, and is counted in `LINK_STATUS`. Later words have a whole word time
to arrive. Writes are taken at one word per fabric clock, far faster than a link can send
them; if the fabric clock stalls and a word finds no room, that word and the rest of its frame
are dropped and the frame is counted, as an overrun and in `LINK_STATUS2`. A read fetches the
words its header announces and none past them, the first when the header arrives and the
others as the queue to the SCK side has room (after an underrun, or once the master has cut
the read short, nothing leaves that queue, and the fetching stops when it is full), so a
read that the master cuts short or discards has still fetched: that is why no register
reacts to a read.

### Frame spacing

CS must stay high for at least five fabric clocks between frames (144 ns at the slowest fabric
clock), with SCK idle, and it must fall at least one SCK period before the first rising edge
of SCK. What a shorter gap does is undefined, and nothing counts it. With the logic as it is:

- A gap that at most two fabric clock edges fall into leaves the frame open. A frame that
  has had its last clock ignores the next frame's clocks: nothing reaches the bus and no lane
  is driven, so a read there fails the master's check and a write there is lost. A frame
  that was cut short takes them for its own: a write as more of its data, and a read drives
  its lanes again as soon as CS is low, all four after a four-lane read, while the master
  sends its next header on them.
- From three edges on, the next frame is a frame of its own as long as the fabric clock runs.
  If the fabric clock stops between the third edge and the fourth, the queue of read words
  is cleared on the slave's side and not on the fabric's, and it can show words of the read
  before, whether that read was whole or cut short. The slave does not send them:
  a read that finds a word waiting when its header ends is answered as an underrun, with
  zeros and the complemented CRC-16, and counted as one. When the clock is back inside the
  read's header the read is answered as usual, unless it came back in the header's last
  clocks, when the read is still marked.
- No frame ends while the fabric clock is stopped: the first frame of the stall is taken, as
  far as the queue to the fabric side holds it, and what is sent after it is ignored like
  the frame after a short gap.

A frame is over only at that third edge, and SCK still clocks it until then: a write cut short
inside a word stays unwritten only if SCK is idle after CS rises.

The tolerance for pulses on CS covers the framing alone. CS itself releases the lanes, so read
data sampled under a pulse is not the slave's but whatever pulls the lane, and nothing counts
that: a link that shows such pulses needs a better ground return, and the filter only keeps it
from losing the frame as well.

### Readiness

The slave gives no sign of being ready. During a hard reset (a board's power-on reset or reset
input, see the target README) it ignores frames without counting them, and a frame under way
when the reset ends is parsed from wherever it stands, so a hard reset must not come while a
frame is in flight. A master that may be running when the FPGA is configured or reset reads
`ID` and `VERSION` until both are right, giving up after a timeout, and then writes a soft
reset, which zeroes `LINK_STATUS` and `LINK_STATUS2`, before its first other write. No
count reports a reset frame cut inside its header, so the master makes sure of it: it writes
a nonzero `PLAYBACK_LEN` and reads it back, writes the reset, and reads `PLAYBACK_LEN` and
`CTRL` as 0 before it goes on. After a soft reset every setting is written again. Those
reads are safe to repeat blindly as one-word reads on one lane (`01 00 00 01 C0` and
`01 00 01 01 D5`): a read the slave does not answer fails the master's check, and no part
of either that a slave coming out of reset could take for a header passes the slave's two
checks, whichever level lane 0 holds after the header.

### Master timing and settings

On the EVN, wired to a NUCLEO-H723ZG's OCTOSPI with 20 cm jumper wires, the builds of this
map and frame ran the board sequence of the target's README: one channel returned the
model's dumps on one lane and on four at 4.27, 16 and 21.3 MHz and at 32 MHz with the
master sampling half a clock late, and the first and last channel of a ten-channel build
on four lanes at those rates and on one lane at 21.3 MHz. With an L1 C/A channel on one sample input and a
pilot channel on the other in one playback, on the first and last slot of that build and
with the two swapped, both
returned the model's sums from the L1 and the GPS L5 samples on four lanes at the four rates
and on one lane at 4.27 and 21.3 MHz. Both link counter
words stayed zero and no read failed its check. Frames a healthy master never sends were
counted as the register table says and wrote nothing, on one lane and on four at 4.27 and
21.3 MHz: a wrong check byte on a write and on a read and a write in the frame format before
this one in `LINK_STATUS` bits 15:0, a wrong CRC-16 on a write and a write that ended inside
its CRC-16 in `LINK_STATUS2`. That run had the MCU's data pins at medium speed; at their
fastest setting, on one ground wire, some 256-word write frames on four lanes at 16 and
21.3 MHz reached the slave with one clock edge too many and were counted in `LINK_STATUS2`
([Wiring to the Nucleo](targets/evn/README.md#wiring-to-the-nucleo)).

The programs of the [firmware tree](../firmware/README.md) ran the identity, playback and
damaged-frame rows again on the one-channel and the ten-channel build, with the processor's
own loop moving the bytes and with a DMA channel, and the playback rows at 25 MHz from the
microcontroller's PLL as well: one lane and four, sampled on time and half a clock late,
both movers, with the L1 recording and with the two bands, and all 16 rows passed. With a Galileo
E5a pilot of the recording in the GPS L5 pilot's place, the two-band playback returned the
model's sums on the ten-channel build on one lane and on four: at 4.27, 16 and 21.3 MHz
and at 32 MHz sampled half a clock late with the processor's own loop moving the bytes,
and at 25 MHz, sampled on time and half a clock late, with both movers. With the data
pins at their slowest setting the L1 playback passed on one lane and four at 21.3 MHz and
at 25 MHz and on four lanes at 16 MHz, and failed every pass on four lanes at 32 MHz
sampled late. The dump service on ten channels, with its times, is in the firmware's
[measured times](../firmware/README.md#measured-times).

Earlier builds ran the same sequence, and what they showed is no evidence for this frame:
they had register map 0x0400, with one kind of channel per build, and the frame before
this one, without a count or a CRC. Their L1 C/A builds returned the model's dumps on one
lane and on four at the same four rates, and from the first and last channel of a
twelve-channel build at those rates on four lanes. Their builds with 10,230-chip codes
returned the model's eight sums from recorded GPS L5 samples, one bit per part: one channel
on four lanes at the same rates and on one lane at 4.27 and 21.3 MHz, the first and last
channel of an eight-channel build on four lanes at 21.3 MHz and at 32 MHz sampled late, and
those two channels at 21.3 MHz with a Galileo E5a signal as well.

The pin timing that follows was measured on the slave of map 0x0300. Read data changed 14 to 18 ns after the falling edge of SCK, measured at the master's
end of the wires, so a master that samples on the next rising edge needs SCK low for that long
plus its own setup time: above about 20 MHz, sample half a clock late (the OCTOSPI's SSHIFT).

The shape (command, address, count and check byte, dummy cycles, data) is the STM32
OCTOSPI's indirect mode: instruction 8 bits on one line, then the word address, the count and
the check byte as one address of 32 bits on one line (the peripheral sends an address high
byte first, so AR = address << 16 | count byte << 8 | check byte, the count byte being the
header's: 0 for 256 words, which packed as the number 256 would add one to the address; an address of 16 bits and two
alternate bytes are the same frame, since ABR's high byte goes out first: the reference
manual does not say so, the board run showed it), 8 dummy cycles on reads and 0
on writes, data on one line or four with the CRC-16 and the closing byte as part of it: DLR =
4n + 2 for a read of n words (4n + 3 bytes) and 4n + 1 for a write (4n + 2 bytes), CKMODE 0,
DLYBYP 1, SSHIFT as above, CSHT long enough for the gap between frames (NCS stays high for CSHT + 1 clock cycles:
CSHT of at least 5 · f_SCK / f_fabric, rounded up, minus 1, which is 3 at 25 MHz against 34.9 MHz), DEVSIZE 31 (the peripheral's size check, made for
byte addresses, then binds only at word address 0xFFFF, where the map has nothing), FMODE 00
for a write frame and 01 for a read (indirect write and indirect read), EN set once the rest
is written, and every other field at its reset value of 0: DQSE,
CSBOUND, REFRESH, MAXTRAN and DMM among them (a data strobe corrupts the reads, and a
chip-select boundary or a refresh period lets NCS go in the middle of a burst), which matters
to a configuration copied from a memory's. The one profile: SCK up to 25 MHz where the
fabric clock allows it ([SCK rate](#sck-rate)), the kernel clock
over PRESCALER + 1, on one lane or four. Words go high byte first, so a little-endian MCU swaps the bytes of each
word: a 32-bit write to the OCTOSPI's data register sends its low byte first. On a write,
feed the FIFO four bytes per write to the data register while four are left. In the board
run named above the extra clock edge also depended on the feed: of the 256-word frames sent
at 16 MHz it reached the slave in 158 of 234 fed as single bytes and in 117 of 234 fed four
at a time, at 21.3 MHz in 100 of 250 and in none of 258. What ended it at every rate was
medium speed on the data pins or the second ground wire.
The STM32H7's CRC unit can compute both CRCs (the repository's firmware computes them in
software and does not use it): it takes a polynomial of 8 or 16 bits and a
start value (POLYSIZE, CRC_POL, CRC_INIT), and both are used without input or output
reversal. A byte goes in by an 8-bit write to its data register; a 32-bit write takes the
word's high byte first, which is the wire's order for a register's value, so the CRC unit
gets each word as it is and the OCTOSPI gets it byte-swapped (the CRC-16 of the `ID` reply
above is 0x2C1A; over the swapped word it comes to 0xA3AC).

## Closed-loop tracking

`fpgamodel.loop.Tracker` closes pyrx's tracking loops around a channel's dumps the way the
firmware's core does ([the core in C](../firmware/README.md#the-tracking-loops-core)): FLL
pull-in then a third-order Costas PLL on the carrier (its integrator held while the prompt
power is down), a non-coherent early-minus-late DLL every
10 ms, the constants of `pyrx.tracking`; the Costas loop, its hold and the DLL discriminator
are pyrx's own functions, called by both. Fed pyrx's own correlator sums, it
reproduces pyrx's Doppler increments exactly from the FLL-to-PLL handover on
(`fpga/model/tests/test_loop.py`); the pull-ins differ, the tracker keeping the 1 ms two-stage
FLL (5 Hz, then 2 Hz) where pyrx pulls in on 2 ms then 5 ms coherent sums. Closed around a channel it
differs from pyrx in three further deliberate ways: pyrx moves its correlation window in time at each DLL
update, while a channel can only change its code NCO rate, so the DLL output becomes a
chip-rate offset spread over the next 10 ms, with carrier aiding folded into the code step;
step words written after dump k take effect at dump k + 1 (at its end: the first code
period they shape is the one that dump k + 2 ends), one epoch later than pyrx applies
its update; and C/N0 comes from the second and fourth moments of the prompt magnitude rather
than from pyrx's noise tap, which the channel does not have (data bits and the residual
carrier of pull-in leave the moments alone). The loss rule is pyrx's on that C/N0: two
consecutive 1 s windows bad by C/N0 or, after the pull-in window, by the phase-lock indicator
(the same sums of the prompt I/Q); it is the firmware's rule. A channel started mid-period, as `fpgamodel.compare.start_phase` places it
from an acquisition, dumps a partial period first; the tracker's `skip_first` drops that dump,
as the firmware's core does. pyrx's fade slip flag on an L1 phase reads the loop's
integrator hold epoch by epoch (`TrackResult.held`); every update's result carries that
state for its dump (`fading`, [below](#what-an-update-returns)).

On the first 3 s of `L1_20211226_082401_24MHz_I.bin` (PRN 26, 48.7 dB-Hz), against
`pyrx.tracking.track_l1ca` from the same acquisition seed, pairing each dump with the pyrx
epoch its update governs, from 2 s on: the pull-ins differ by design, the FLL hands over to the
PLL at 1 s, and the two loops enter that handover from different carrier phases (pyrx starts
its NCO at the IF phase of its first window, the channel's has run from sample 0), so the first
second after it is a transient that says nothing about tracking.

| Loop around | Doppler compared with pyrx's | Doppler, RMS difference | Code-period start, largest difference |
|---|---|---|---|
| the model (`fpga/model/tests/test_loop.py`) | the loop's own value, `Tracker.doppler` | 0.072 Hz | 0.0005 chips |
| the RTL over SPI (`fpga/tb/test_loop.py`, `FPGA_SLOW=1 SIM=verilator`, three minutes) | the value the carrier step word written after each dump implies (one step is 0.0056 Hz at 24 Msps) | 0.072 Hz | 0.0005 chips |

Both rows were measured with the integrator hold in the loop. Bounds: 0.1 Hz RMS and 0.001
chips, set from measured failures (a PLL gain of twice or half
the value reaches 0.20 or 0.10 Hz, a doubled FLL gain 0.10 Hz, a doubled DLL gain 0.0015
chips, a dead DLL 0.0057 chips). The RTL run also replays the same samples and the same step
schedule through the model and requires every dump to be equal: the closed loop is bit-exact
too, and the step word's quantization is far below the difference, which is why the two rows
agree to the digit.

### Pilot signals

`fpgamodel.loop.PilotTracker` is the loop of a signal tracked on its pilot (GPS L5, Galileo
E5a), on a channel that dumps every 1 ms code period. From the secondary code's sync on, per
dump, in pyrx's order: the prompt goes into the hold's power window; the prompt with the epoch's secondary
chip removed adds to a coherent sum of 20 ms, on which pyrx's carrier loop runs
(`pyrx.tracking.coherent_update`, which coasts on a sum that carries no signal: one whose
coherence is below `pyrx.tracking.COAST_COHERENCE`, 0.20); the early and
late magnitudes move the code rate every 10 ms through pyrx's DLL discriminator. The calls
are pyrx's own. C/N0, the loss rule and the three differences above (the DLL as a rate offset,
the step words one period late, C/N0 from the prompt's moments) are the L1 tracker's, and the
phase-lock indicator is formed from the coherent sums as pyrx forms it for a pilot. The data
component steers no loop. From the sync on the loop sums each dump's `IPD` + j·`QPD` into
the data symbols as pyrx sums them from its data prompt (`pyrx.tracking.symbol_term`), and
the update that completes a symbol gives its sum. The signs are
`pyrx.signalspec`'s: with the pilot's prompt, its secondary chip removed, turned to real and
positive, a symbol 0 lies on `data_axis` of the data prompt (+j for GPS L5, −j for Galileo
E5a), each dump is first multiplied by its chip of `data_secondary` and by the sync's
polarity, and a symbol is the sum of `symbol_epochs` dumps (10 and 20).

The tracker starts from an acquisition's Doppler and C/N0, as a receiver's does, on its
channel's dumps from the first: it pulls the carrier in on pyrx's pilot schedule, runs the
Costas loop on single prompts while it searches the secondary code with pyrx's test, and
counts its 20 ms sums from the sync, not from multiples of 20. Fed pyrx's own sums from the
first epoch on, it reproduces pyrx's Doppler exactly on every epoch, pyrx's sync, and pyrx's
decision to take or to coast on every 20 ms sum, on the 23 GPS L5 and Galileo E5a tracks of
the two sets of recordings ([below](#against-pyrx-on-the-recordings);
`fpga/model/tests/test_pilot_cold.py`).

On `L5_20211226_082401_24MHz_IQ.bin` (24 MHz, zero IF) as 1-bit I/Q samples, the loop closed
on the channel's dumps from the acquisition, against `pyrx.tracking.track` of the same
satellite, which correlates the recording's 2-bit samples in float. The model's rows run
from the sync to the end of the recording, the RTL's from 2 s after the sync:

| Loop around | Satellite | Span | Doppler, RMS difference | Code-period start, largest difference |
|---|---|---|---|---|
| the model (`fpga/model/tests/test_against_pyrx.py`) | GPS L5 PRN 18, 45 dB-Hz | 28.7 s | 0.052 Hz | 0.0030 chips |
| the model | Galileo E5a PRN 8, 41 dB-Hz | 28.7 s | 0.068 Hz | 0.0027 chips |
| the RTL over SPI (`fpga/tb/test_loop.py`, `FPGA_SLOW=1 SIM=verilator`) | GPS L5 PRN 18 | 1 s | 0.040 Hz | 0.0010 chips |

In each run the loop stayed locked and took every 20 ms sum, and in the model runs every data
symbol that pyrx reads clear of zero (above a tenth of the median soft value) has the same
sign from the channel's `IPD`/`QPD` sums. Each row is held to 1.5 times its figures as
measured, which the table rounds (the RTL row's are 0.0404 Hz and 0.00103 chips). The RTL
run starts its channel where the model's channel stood 2,000 epochs after the sync and
continues the model's loop from there; it replays its samples and step schedule through the
model and requires every dump's eight sums and the final Doppler to be equal. Early and late are the L1 channel's taps, a quarter
chip from prompt on the top two bits of the chip fraction: at 0.426 chips per sample the code
still agrees with pyrx's to 0.002 chips, so no finer spacing was added.

Not in the loop: what the observations make of an outage it coasted through (the loop
itself coasts on a sum without signal, as above, and every result's `coasting` says
when); that rule is in `fpgamodel.obs` ([Observations and a fix](#observations-and-a-fix)).
And the data symbols are decoded nowhere: neither the model nor the firmware decodes the
navigation data of a signal tracked on its pilot.

### What an update returns

An update takes one dump with the count of dumps lost before it and returns a
`fpgamodel.loop.StepResult`. A reader of the results needs no state of the loop beside
them, and no real in them is ever nan (a value that is not valid is 0.0 beside a flag that
says so), so two loops are compared result for result, byte for byte
(`fpga/model/tests/test_step_result.py`). An update of a loop that has ended changes
nothing and gives the last result again without its events.

| Field | What it holds |
|---|---|
| `epoch` | the loop's count of the dump, from 1, the dumps lost before it counted; a partial first dump it skipped adds none: 0, or the count of the dumps lost before it |
| `carr_step`, `code_step` | the words for the channel, 32 and 34 bits |
| `doppler`, `rate_offset` | what the words were made from: the Doppler in Hz and the chips per second the DLL adds to the Doppler-scaled chip rate |
| `ended` | 0 while the track goes on; else why it ended: 1 the lock was lost, 2 more dumps were lost than a loop rides through, 3 the code word's high part is no longer the one the channel was started with (the result has the new word), 4 a dump held a sum larger than a channel's can be (above 2^24 in size, or, of the real sums the model also takes, one that is no number: nothing is taken from that dump) |
| `events` | bits, of this dump alone: 1 a lock window closed, 2 a 20 ms sum was completed, 4 the loop coasted on it, 8 the secondary code was found, 16 its sync was dropped, 32 dumps were lost before this one, 64 the step words of the dump before reached the channel late, 128 a data symbol ended |
| `sync_origin`, `sync_polarity` | the secondary code's, set with event 8 and kept until event 16, whose result has both 0 again; the origin is the sync's `epoch` less the code's length |
| `gap` | the dumps lost, with event 32 |
| `symbol` | the data symbol's sum, with event 128 |
| `phase_error`, `phase_valid` | the phase error this update took, in cycles, and whether it took one: it does not during the pull-in, on a single prompt without an in-phase part (a 20 ms sum without one is taken), between a pilot's 20 ms sums, or on a sum the loop coasted on |
| `fading`, `coasting` | levels: the integrator is held; the last 20 ms sum was not taken (a dropped sync clears it, on the result that has event 4 for its last sum) |
| `cn0`, `phase_lock`, `lock_valid`, `no_power` | of the last lock window closed (before the first, the C/N0 the loop was started with and no lock value); `no_power` counts the windows in a row without a lock value |

- **Dumps that never came.** Up to `GAP_LIMIT`, 100 in a row, a loop rides through: its
  epoch count moves on by the number lost, so that every schedule and a pilot's secondary
  chip stay on the signal's time, and the step words stay. What was in progress and cannot
  be completed is dropped and starts again on its own grid: the pull-in's previous prompt,
  the 10 ms window of the hold and of the DLL (the window a gap ends in is void: it is not
  judged and moves nothing at its close), a pilot's 20 ms sum and its data symbol, and the
  ring the secondary code is searched in, which then needs its full length of prompts in a
  row again. A lock window closes at the first dump at or after its scheduled close. More
  lost dumps end the track. On the parked recordings with dumps withheld from the loop
  (`fpga/model/tests/test_gaps.py`; GPS L1 PRN 29, GPS L5 PRN 18, Galileo E5a PRN 11): a
  second after a gap of 1, 20 or 100 dumps at 2.5 s the carrier phase was within 0.0011
  cycle of the run without the gap (the test's bound is 0.01), and with dumps withheld
  during the pull-in, where the search begins or around the sync the track was locked at
  4.2 s, a pilot's sync on the true alignment: where it stands without the gap, or whole
  periods of the secondary code later.
- **A late commit.** Step words that reached the channel after its next period had begun
  change nothing in a loop's arithmetic. Told of it (`late_commit`), the loop says so in
  its next result, once.
- **A window without power.** A lock window in which no prompt had power has no lock
  value and is not bad on phase, and the C/N0 estimate stays where it stood. After a
  pilot's sync the lock value is of the 20 ms sums: a window in which none of them had
  power has no lock value either, though its prompts move the C/N0. A loop whose
  input goes dead with its C/N0 above the loss limit therefore does not end by itself:
  `no_power` counts such windows in a row, and ending such a track is left to the
  channel's owner: neither the model's receiver nor the firmware's core has a rule for
  it.
- **A sync on trial.** A pilot's secondary sync whose first `SYNC_CONFIRM_SUMS` (10)
  completed sums all coast is dropped with the last of them, as in pyrx: such a sync was
  taken on a wrong alignment, where the sums cancel. The loop is then the one before a
  sync again, and the search runs on from the next dump. The data symbols given since
  that sync are void, and the result's event tells a reader so
  (`fpga/model/tests/test_sync_drop.py`). One sum taken among the ten keeps the sync.
  How often a wrong sync is taken, dropped and kept was counted on modeled prompts of a
  phase-locked pilot in noise ([pyrx's pilot tracker](../pyrx/README.md#pilot-signals)
  has the counts): at 28 dB-Hz on GPS L5 the rule drops 431 of 452 wrong syncs, and none
  was taken from 32 dB-Hz up or on Galileo E5a.
- **The code word's high part.** A running channel is written two words a dump, the
  carrier's and the low 32 bits of the code word; the high part is a frame of its own
  ([Writes](#writes)) that is not sent then. A tracked chip rate does not cross a multiple
  of a quarter of the sample rate: a loop whose word would need another high part ends
  its track, and its last result has that word. Of two reasons on one dump the first
  stands: a track whose lock is lost on such a dump has ended for its lock.

### The arithmetic

The step words are the loops' output, and a loop written in another language must give the
same words and the same decisions dump for dump. `fpgamodel.loop` states what that takes,
and the model's loops keep to it (`fpga/model/tests/test_contract.py`): every real is
binary64 and every operation is rounded once, in the order written, with nothing fused and
nothing reassociated; the powers of the integer sums are exact, formed in 64-bit integers
where binary64 would round them; a magnitude is `sqrt` of the exact power, and a sum over
a window is a running sum in the order of the dumps (no `hypot`, no `pow`, no sum in
pairs: each rounds differently); the schedules are tests of the epoch count. `sqrt` is
rounded correctly by every library, while `atan`, `atan2` and `log10` may differ in the
last place between two libraries, so a loop on another library is held to the words and
the decisions, not to the doubles.

Three sets of files hold a loop to that. The first two are what a loop in another
language is compared with, [the core in C](../firmware/README.md#the-tracking-loops-core)
among them:

- **The streams of record**: the dump stream of the model's loop on every GPS L1 C/A, GPS
  L5 and Galileo E5a track of the two sets of recordings
  ([below](#against-pyrx-on-the-recordings)), from the acquisition
  (`fpga/model/tests/record_streams.py`): 37 streams, what
  the channel gave at each of 1,422,452 dumps and the loop's result after it, field for
  field (`fpgamodel.stream` has the layout). They are kept beside the recordings, under
  `loops/record/` of the captures directory, with their digests in
  `fpga/model/tests/streams_of_record.sha256`; a loop fed a stream's sums gives the
  stream's results in every field (`test_streams_of_record.py`). A kept file (a stream,
  a session, a log, a reference track of `pyrx`) is read by its listed digest: a file
  with other bytes stops the test or the tool that asks for it, with the file's name.
- **The edge vectors**: 38 small streams in `fpga/model/tests/vectors/` whose dumps are
  made by hand (`make_vectors.py`), for what a recording does not reach: the schedules'
  boundaries, undefined angles, lost dumps, a sync on a wrong alignment, sums at the limit
  of coherence and of the channel and one past it, a dead input, noise alone. The events each must show
  are a table written by hand in `test_vectors.py`, not the model's output.
- **The limit cases** (`limit_cases.py`, `test_limit_cases.py`): dump sequences that stand
  on a limit of a decision or one count off it, by integers, each with what the loop must
  make of it: a 10 ms window at half the mean power and one count under, a lock value of
  exactly a quarter and one of 0.248, a search at exactly half coherence, a 20 ms sum on
  the coherence a loop takes and one three counts under it.

### Against pyrx on the recordings

The recordings are two sets (`pyrx/tests/freeze_set.py`): `parked`, the two band
recordings of 2021-12-26, whole, in which nothing fades, and `drive`, a minute of a
car-roof drive that passes an obstruction, where the loops hold, coast and lose. pyrx's
track of every satellite the acquisition finds is kept as a reference file
(`pyrx/tests/freeze.py`; 42 tracks under `loops/frozen/` of the captures directory, their
digests in `pyrx/tests/golden/track_baselines.sha256`; five are the parked set's Galileo
E1 tracks, which no loop of the model runs on), and the model's 37 streams of record
are measured against them (`fpga/model/tests/test_against_pyrx.py`, which reads the files
and tracks nothing).

On the parked set a budget holds for every satellite at 35 dB-Hz and above, the code within
1 m on L1 C/A and 0.5 m on L5 and E5a and the Doppler within 5 cm/s RMS, L1 from 2 s into
the track and a pilot from its secondary sync, to the end of the recording (30 s):

| Tracks | Doppler, RMS difference | Code-period start, largest difference | Worst track |
|---|---|---|---|
| 7 GPS L1 C/A | 0.053 to 0.146 Hz (1.01 to 2.77 cm/s) | 0.0006 to 0.0015 chips (0.17 to 0.45 m) | PRN 29 at 40.0 dB-Hz |
| 5 GPS L5 and 7 Galileo E5a pilots | 0.032 to 0.138 Hz (0.80 to 3.50 cm/s) | 0.0013 to 0.0090 chips (0.04 to 0.26 m) | E5a PRN 11 at 35.7 dB-Hz |

Each track also has a pin of its own, 1.5 times what it measured when its stream was made
and never above the budget. A pin stays when a stream made again measures more and is
still inside it; a pin above 1.5 times its track's figure is listed in the test with its
reason, and none is. The decisions: all 23 pilots of the two sets find the secondary code
at pyrx's epoch on pyrx's alignment, and none of those syncs is dropped; the model has a
data symbol wherever pyrx has one; on the parked pilots every one has pyrx's sign (1,431
to 2,872 symbols a track, none of them near zero), and on the drive, of the symbols pyrx
reads clear of zero (94 % of a track's or more), four of two E5a tracks have another, in
the fades. On the
drive there is no budget: in a fade two loops hold at different dumps, and the difference
is an error of neither (L1 0.21 to 2.12 Hz and 0.0015 to 0.0034 chips, the pilots 0.03 to
0.43 Hz and 0.0027 to 0.0080 chips); above its pins stands a ceiling a signal, twice the
largest of those figures on L1 C/A, on L5 and on E5a. Four of its tracks end in the window in which pyrx's
end; a fifth, GPS L1 PRN 22, ends at 12 s where pyrx goes on, on the model's own C/N0
estimate (23.5 and 16.8 dB-Hz in two windows without phase lock, where pyrx's noise tap
reads 36.2 dB-Hz in the second), and is listed in the test as the one difference.

### What the loops ask of the firmware

The figures above were measured with a master that does what the benches do. For a firmware
these are requirements, not properties of the core:

- **Every dump, or the count of those lost.** The loops run on the count of dumps: the
  FLL differences consecutive prompts, the DLL, the C/N0 windows and a pilot's 20 ms sums
  are schedules on it, and it chooses a pilot's secondary chip. A firmware that finds a
  step of more than one in `DUMP_CNT` has lost dumps ([Dump service](#dump-service)) and
  gives the loop their number with the next dump: the loop moves every schedule on by it
  and rides through up to 100 in a row ([above](#what-an-update-returns)).
  `Tracker.update` and `PilotTracker.update` raise on a dump whose count is not the
  previous one plus one plus the number lost, and the benches end there; they raise as
  well on a number lost that is no count (negative, not an integer, past 32 bits), and a
  call that raises has changed nothing in the loop.
- **Feedback within a period.** The step words computed from dump k are committed before
  the code period after it ends, so that they take effect at dump k + 1: every figure above
  was measured with that delay. A commit that lands later waits for the end of the next
  period, and the loop then runs with a delay that was not measured; told of it, the loop
  reports the late commit in its next result and changes nothing. One round of service,
  with the loop arithmetic of every channel in it and whatever else the firmware does
  where a dump is served, therefore fits in a dump period, 1 ms.
- **The round's length on the link.** For ten channels with a dump each: a read of
  `DUMP_PENDING` before and after, and per channel the ten-word burst, the one-word
  acknowledgment and the two-word step write. That is 2 × 104 + 10 × (392 + 88 + 120) =
  6,208 SCK periods on one lane and 2 × 62 + 10 × (134 + 52 + 60) = 2,584 on four, 0.25 ms
  and 0.10 ms at 25 MHz, before the gaps between the 32 frames and the master's own time;
  on one lane the periods alone exceed 1 ms below 6.2 MHz. The six latch words of ten
  channels after a strobe, one burst per channel inside two reads of `MEAS_SEQ`, add 2,848
  periods or 1,144. The closed-loop bench is not a schedule to copy: it reads
  `DUMP_PENDING` around every dump and the latch word by word, which for ten channels
  would be 14,736 periods on one lane, 1.2 ms at its 12.1 MHz.
- **The round, measured.** The firmware's service on a NUCLEO-H723ZG
  ([measured times](../firmware/README.md#measured-times)), the processor at 520 MHz and
  four lanes at 25 MHz: the burst, the acknowledgment and the step write of one dump took
  25 us at longest, a step pair was committed 31 us after its dump raised `DUMP_IRQ`
  (the median; 0.4 ms at longest), and ten channels at 1,022 dumps a second each, with a
  measurement set a strobe, took a quarter of the processor: for ten minutes every dump
  was the model's and every commit was shown to be in time. The same service held at a
  period of 13,000 samples, a third of that one, and not at 11,000. At the processor's
  64 MHz boot clock one dump's service took about 0.3 ms, and ten channels were not served.
  With a loop of the firmware's core on each of the ten slots of that service, run on
  recorded sums (four GPS L1 C/A, three GPS L5 and three Galileo E5a loops;
  [with the tracking loops](../firmware/README.md#with-the-tracking-loops)), an update took
  a few microseconds, the ten loops a few percent of the processor at a dump a millisecond
  each, and the service held as without them, down to the same period. With the
  firmware's observation chain beside the loops
  ([with the observation chain](../firmware/README.md#with-the-observation-chain)) the
  service no longer held at that shortest period: the decode has a long step where the
  dumps are served. The figures are in those two sections, each with the run it is of.
- **A commit shown to be in time.** A firmware that must know whether a commit took effect
  at the next dump needs an instant before which the dump had not landed, in its own
  clock: a read of `DUMP_PENDING` that began with the channel's bit clear, or the rise of
  `DUMP_IRQ` taken by a timer capture, which is why that line goes to a capture input. The
  line rises three fabric clocks after the period's last sample (the dump lands after
  two, the pending bit is set on the next), and a step word is written a few fabric
  clocks after its last SCK edge ([Writes](#writes)); the firmware's rule allows a commit
  the code period less thirteen samples, four timer ticks and 2,000 parts per million after
  that instant, with the two clocks' ratio measured from the event stamps
  ([Event stamp](#event-stamp)). Without the capture the same rule holds from the reads
  alone and shows a commit only when a read came less than a period before it: in a board
  run with a read every millisecond and a period of 150,000 samples, 3.9 ms, the reads
  alone showed every commit.
- **A pilot's secondary code.** The loop finds the code's origin and polarity in its
  prompts as `pyrx.tracking.track` does, and gives them with the result of the sync. From
  `T_SEC_SYNC` (1.5 s) into the channel, at each end of a code period, the in-phase prompts
  of the last periods, one per chip of the secondary code, are correlated with the code.
  The sync is the first epoch k at which none of those prompts is zero and the
  correlation is `SEC_SYNC_RATIO` (0.8) of the prompts' mean size or more while the Costas
  loop is phase-locked (cos 2φ of the last 100 prompts at least `SEC_SYNC_LOCK`, 0.5).
  Epochs count from 0 here, so the result of the sync has `epoch` k + 1. The origin is k
  less the code's length plus 1 (that result's `epoch` less the length),
  the epoch that carried chip 0, and the polarity is the correlation's sign: −1 when the
  loop has locked half a cycle from the pilot. From the next epoch on, the prompt of epoch
  n is multiplied by chip (n − origin) modulo the length and by the polarity, and the
  20 ms sums count from there, not from multiples of 20. The data prompts take the same
  polarity, and so does the carrier phase of an observation, which is half a cycle on when
  it is −1.
- **A pilot's phase error.** pyrx's observations need the phase of each 20 ms sum against
  the NCO: after a sum whose phase is `pyrx.observables.NEAR_WRAP` (0.35 cycle) or more in
  size, near the discriminator's wrap at half a cycle, the satellite's phases are flagged
  as a possible slip. The result of the update that took a sum carries it (`phase_error`
  with `phase_valid`), beside `coasting` for the sums the loop did not take, and a
  firmware that writes observations keeps both.

### At 38.4 MHz

The same pilot loop at the target design's sample rate, on a synthetic GPS L5 signal (PRN 18
at 45 dB-Hz, `pyrx.synth.synth_pilot`) in both sample formats, the real one at an IF on
either side of zero: a local oscillator 5.25 MHz below L5, and one 6.75 MHz above it, whose
real samples hold the spectrum inverted. `pyrx.tracking.track` works on the quantized
samples, the values the channel takes; the loop is closed on the model channel's dumps from
the acquisition and finds the secondary code at pyrx's epoch, and the two are compared from
500 epochs after the sync, for 1.1 s (`fpga/model/tests/test_pilot_loop_38m4.py`):

| Samples | Doppler, RMS difference | Code-period start, largest difference |
|---|---|---|
| 1-bit I/Q at zero IF | 0.025 Hz | 0.0016 chips |
| 2-bit real at an IF of 5.25 MHz | 0.030 Hz | 0.0010 chips |
| 2-bit real at an IF of −6.75 MHz | 0.110 Hz | 0.0020 chips |

In all three the loop stayed locked and took every 20 ms sum of the compared span; the bounds
are 1.5 times the rows. The two loops pull in on schedules of their own and enter the Costas
loop apart, and what is left of that still swings the third row's Doppler 2 s in.
At 10.23 / 38.4 chips per sample `CODE_STEP_HI` is 1. This is the model alone: nothing in
the RTL knows the sample rate, and the benches hold it to the model at 24 MHz and 8 MHz.

### Two bands at common latches

GPS PRN 18 is on both recordings, two channels of one front end on one sample clock
(L1 C/A at 41.3 dB-Hz, L5 at 45.5 dB-Hz). A C/A channel on input 0 runs the L1 loop and a
pilot channel on input 1 the pilot loop, each from its acquisition at the start of the
recording and closed on its own dumps, and from 3.6 s on, 2 s after the pilot's sync, a
measurement strobe every 240,000 samples (10 ms) latches both channels on the same sample.
Each latch is compared with pyrx's track of its file at that sample, and the two bands with
each other, over 110 latches in 1.09 s (`fpga/model/tests/test_common_latch.py`):

| Between the bands, each taken against pyrx | Largest | Bound |
|---|---|---|
| the code phase at the latch, as time | 0.80 ns | 1.20 ns |
| the carrier phase's change since the first latch | 0.0049 cycles | 0.0074 cycles |

An L5 latch taken one sample late reads 42 ns. The RTL run (`common_latch_rtl` in
`fpga/tb/test_loop.py`, with `FPGA_SLOW=1 SIM=verilator`, five minutes) drives a
two-channel core over SPI, its pilot channel started where the model's stood 2,000 epochs
after the sync, one lane serving both channels: 4,700 C/A dumps,
1,185 pilot dumps and 118 common latches, every dump, step word and latch equal to what the
model's two loops give on the same samples.

## Observations and a fix

What the firmware makes of the loops' results is in the model too: the navigation data,
the observations of every channel at the epochs of one receiver clock, a standalone fix
and the receiver's log. [From a dump to an observation](../docs/receiver-rules.md) states
the rules and how they differ from `pyrx`'s, which sees a whole recording; the modules
below hold them in the form of a receiver that runs, every decision a function of what a
channel has given up to a dump, and are what
[the firmware's C](../firmware/README.md#the-observation-chain) repeats.

| Module | What it holds | Its tests (`fpga/model/tests/`) |
|---|---|---|
| `fpgamodel.nav` | the navigation data decode of a GPS L1 C/A channel as the dumps arrive: the bit phase, the frame, the time tag, the blocks, the chain of words that pass parity | `test_nav.py`: prompts made by hand, where every decision's dump is known, and the reference tracks' prompts, where `pyrx`'s decode of the whole track says what the bits, the subframes and the time are |
| `fpgamodel.store` | the data sets a receiver keeps: how a set is assembled, which is current, when it may be used, the week the satellites name | `test_store.py` |
| `fpgamodel.obs` | the receiver clock, the pseudorange in integers to its last step, the carrier's whole turns, when a channel gives an observation and a phase, the two flag bits and their causes, the epochs | `test_obs_latch.py` (the arithmetic between a latch and an observation), `test_obs_rules.py` (results, decode steps and strobes made by hand) |
| `fpgamodel.fix` | a standalone fix of an epoch in plain binary64 arithmetic, its contract with another language in the module's text | `test_fix.py`: `pyrx`'s solver on the recorded sessions, 36 skies made by hand (`fix_cases.py`), the fixes that cannot be had |
| `fpgamodel.obslog` | the log: framed records that share a console with text, and a reader that goes around damage | `test_obslog.py` |
| `fpgamodel.session` | a session: the tracks of one set under one receiver clock and a measurement strobe, its file, and the two drivers of the rules | `test_sessionfile.py`, and the three below |

The rules are measured against `pyrx` in two steps, on the two sets of
[Against pyrx on the recordings](#against-pyrx-on-the-recordings), each at observations
every second and every 100 ms:

- **Rules against rules** (`test_rules_against_pyrx.py`). The rules are driven by `pyrx`'s
  own reference tracks (`session.from_tracks`) and laid beside the observations `pyrx`'s
  builder makes of the same tracks, cell by cell. Where both give a value it is the same
  one: phase, Doppler and C/N0 bit for bit, the pseudorange within three roundings of
  `pyrx`'s time of the week in seconds (2.1 at most on these sessions; a rounding is at
  most 3.5 cm of range). Where they differ in what they give, the cell
  falls in a named class, each the consequence of a rule that cannot look ahead (the
  rules page's [last section](../docs/receiver-rules.md#where-the-two-forms-differ)),
  the count of every class is pinned, and the class for anything else is empty.
- **Loops against loops** (`test_loops_under_rules.py`). The recorded sessions, the
  model's loops on the model's channels, against the same rules on `pyrx`'s tracks at the
  same strobes. Parked, from 5 s into a track, every track whose slot has its time is
  inside a budget (18 of the set's 19: the GPS L5 pilot of PRN 8 has no L1 C/A channel
  beside it and is given no time): the
  pseudoranges within 1 m (L1 C/A) and 0.5 m (the pilots), the phase difference constant
  within 0.05 cycle and within 0.01 cycle of a whole number of cycles, the Dopplers
  within 5 cm/s RMS and the C/N0 within 3 dB, with each track's own limit pinned at one
  and a half times what it measures where that is inside the budget. On the drive the two
  sets of loops do not see the same fades, and what each side gives is pinned track by track.

**The sessions of record** (`record_sessions.py`, `test_sessions_of_record.py`) are what a
receiver in another language is compared with. A session is a set's [streams of
record](#the-arithmetic) run together under a measurement strobe that runs free until the
clock is set and falls on the clock's grid from then on; its file holds the clock, the
strobes and every strobe's latch set, and names the streams it stands on
(`fpgamodel.session` has the layout). There are five: the parked and the drive set at 1 s
and at 100 ms, and the parked set at 1 s started with the data sets its own run decoded.
The model's log of a session (`session.run`, then `session.log`: the decode, the store,
the observations, a fix after every epoch) is its log of record. The order is
`session.run`'s: before each latch set every slot the set holds, slots ascending, is given
its stream's records up to the dump under way at the strobe, and where that dump was lost,
the next record, whose result serves it. What a slot's stream holds after the last set
that holds the slot is no part of the log: a block decoded there is not logged, and a
track's end is told only when a set holds the slot at or after its last dump. Sessions and
logs are kept beside the streams, under `loops/record/sessions/` and `loops/record/logs/`
of the captures directory, with their digests in `sessions_of_record.sha256` and
`logs_of_record.sha256` beside the tests. A receiver that is given a session's streams and
latch sets (and, for the session that starts with data sets, those sets) must write the
log of record byte for byte, as the firmware's core does on a host. The log's format is
in `fpgamodel.obslog` and in [The log](../firmware/README.md#the-log); its header holds
the identity word of this core's image (`regmap.VERSION_ALL`), the session's sample rate,
its grid and its count of tracks. The logs' doubles are those of the C library they were
made on, so on another library the Doppler, the C/N0 and a fix are held within limits and everything else by its
bits.

The model's fix makes `pyrx.pvt.solve_epoch`'s decision with the same satellites at every
epoch of every session and is within a millimeter of its position (`test_fix.py`). The
parked set gives a fix once its first data sets are whole, at the last of its 18 epochs
at 1 s, and at all 18 when started with them; the drive, which decodes the data sets of
three satellites in its minute, gives none.

## Quantization loss

The channel works on 2-bit real or 1-bit complex samples with a 3-level local oscillator.
`fpgamodel.compare` measures what that costs against `pyrx`'s float correlator as the
ratio of the two post-correlation SNRs on the same samples, and the loss column is that
ratio in dB: how far the channel's SNR is below `pyrx`'s. An SNR is the prompt power on
the tracked PRN less the noise power, over the noise power, the noise power being the mean
prompt power on eight PRNs absent from the signal. Each is taken over 100 windows of one
code period on L1 and 50 on the pilots, with a fixed NCO.

On L1 the two sides' windows differ: `pyrx`'s are sample-aligned 1 ms blocks, and the
model's are its dumps, the first of them partial for a nonzero code offset and counted with
the rest. That is not a loss to add to the column. With `pyrx`'s windows started on the
code periods instead, the two L1 rows below move by 0.01 dB or less, and on three more PRNs
of the recording the figure moves by 0.06 to 0.25 dB, the scatter of an estimate from 100
windows. For a pilot, whose secondary code can change sign at every code period, `pyrx`'s
windows start with the code periods as the dumps do.

| Signal | What the number measures | Loss |
|---|---|---|
| Synthetic L1 C/A at 45 dB-Hz (`pyrx.synth`), float samples for `pyrx`, 2-bit for the model | 2-bit quantization plus the 3-level LO | 0.89 dB |
| Recording `L1_20211226_082401_24MHz_I.bin`, PRN 26 at 48.7 dB-Hz | The 3-level LO alone: the recording already holds 2-bit samples (values ±1 and ±3), so `pyrx` sees the same quantization | 0.27 dB |
| Synthetic GPS L5 pilot, PRN 18 at 45 dB-Hz (`pyrx.synth.synth_pilot`), float I/Q samples for `pyrx`, 1-bit I/Q for the model | 1-bit quantization of each part plus the 3-level LO | 2.37 dB |
| Synthetic Galileo E5a pilot, PRN 8 at 45 dB-Hz, the same | the same | 1.98 dB |
| Recording `L5_20211226_082401_24MHz_IQ.bin`, GPS L5 PRN 18 at 45.5 dB-Hz | 1-bit against 2-bit samples, plus the LO's share: the recording holds ±1 and ±3 in each part, so `pyrx`'s float correlator works on 2-bit data here | 1.42 dB |
| The same recording, Galileo E5a PRN 8 at 40.9 dB-Hz | the same | 1.69 dB |

The bench bounds are 1.5 dB total on synthetic L1 signal and 0.8 dB on the L1 recording; each
pilot row is held to ±0.3 dB (`fpga/model/tests/test_compare.py`). A pilot row's 50 ms estimate
moves by a few tenths of a dB from one noise realization to the next, so the rows do not show a
difference between the two signals; what they show is that 1-bit samples and the 3-level LO
together cost about 2 dB against float samples, and about 1.5 dB against the recording's 2-bit
ones.
