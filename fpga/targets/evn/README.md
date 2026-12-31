# LIFCL-40-EVN target

`top.v` wraps `rx_spi` for the Lattice CrossLink-NX evaluation board (FPGA-EB-02028): SPI with
four data lanes, the dump interrupt and the event input on the Raspberry Pi header JP5, two
sample pins for each of the two inputs on PMOD header J17, five LEDs, SW2 as reset.

## Build and load

From this directory (`fpga/targets/evn`):

```
./build.sh            # one channel: build/n1/top.bit, report.txt
./build.sh 10         # ten channels, the most that route from every seed tried: build/n10/
./build.sh 12 ca      # twelve channels with 1,023-chip code memories and no data code: build/ca12/
./build.sh 1 ca       # one L1 C/A channel, the image of the first test below: build/ca1/
SEED=2 ./build.sh 10  # the same design placed from another seed: build/n10-s2/
openFPGALoader -b crosslinknx_evn build/ca1/top.bit
```

The first argument is the channel count, 1 to 32 (1 without it); the second is `ca` or
nothing. `SEED` is a number from 1 to 999, and a seed other than 1 adds `-s` and the seed
to the directory's name. The load goes to the FPGA's SRAM: the image is gone at power-off.

Without a second argument every channel has code memories of 10,230 chips and the data code
(`CODE_LEN` 10230, `DATA_CODE` 1: eight sums per dump, see the register map's `CODE_LEN_MAX`
and `N_SUMS`), for GPS L5 and Galileo E5a and, at `CH_CODE_LEN` 1023, for L1 C/A; with `ca`
every channel is an L1 C/A channel and nothing more (`CODE_LEN` 1023, six sums). The sample
format is chosen at run time in either.

Yosys `synth_nexus`, nextpnr-nexus for `LIFCL-40-9BG400C` with `evn.pdc`, `prjoxide pack
--compress`. The script clears the output directory first and stops on any tool failure.
nextpnr can abort while writing the PLL parameters and leave a truncated FASM that prjoxide
packs without complaint, so the script also requires nextpnr's closing log line and the FASM's
PLL and oscillator sections; and because nextpnr drops a port constraint whose selector matches
nothing without a warning, it counts the pull-ups and pull-downs in the FASM against the ones
`evn.pdc` asks for. `report.py` compares the pins nextpnr constrained and their I/O standards
with the sites and standards `evn.pdc` names, the constraint SCK was timed against with the
file's `create_clock` (a `create_clock` that names no net is only a warning to nextpnr, which
then times SCK against 12 MHz) and the fabric clock's constraint with the 40.125 MHz that the
oscillator can reach; it refuses a clock slower than its constraint and a report without the
LUT4, flip-flop or EBR figure, and prints the utilization and the fmax of the fabric clock and
of the SPI clock domain, each with its margin over the constraint in percent. Place and route start from
nextpnr's seed 1 unless `SEED` says otherwise: a design near the device's capacity can route
from one seed and not from another, so a channel count is judged on several. A
one-channel build takes about a minute and a ten-channel one six to seven; a count that does
not route can run for 45 minutes and more without ending ([Boards](../../README.md#boards)),
so give a large count a time limit. Every check comes before the bitstream is packed, and the packed file takes the name `top.bit` only once its SHA-256 and the tools' versions are in `report.txt`, so a failed run leaves no `top.bit`.
`report.txt` also records the source commit, the image's `BUILD_ID` word (the commit's first
seven digits and a bit for uncommitted changes, which the loaded image reads back at 0x0013),
the SHA-256 of `top.bit` (two images of the same
map version read the same `VERSION`: compare `sha256sum build/n1/top.bit` with it before
loading) and the versions of the three tools.

Lint, with `lint_stubs.v` standing in for the two Lattice primitives and allowing their many
unused ports and the registers that start from an initial value at configuration:

```
verilator --lint-only -Wall -Wno-DECLFILENAME -Wno-PINMISSING -Wno-PINCONNECTEMPTY \
    -Wno-PROCASSINIT --top-module top ../../rtl/*.v top.v lint_stubs.v
```

## Clocking

The board's only fabric clock source is the 12 MHz oscillator on L13, below the GPLL's 18 MHz
minimum reference (data sheet fIN); JP5 reaches three clock pins as well (L5, L7 and M2), with
nothing on them, and the 125 and 200 MHz oscillators reach only the SERDES
reference pins. The fabric therefore runs from the device's internal oscillator, 450 MHz / 12
= 37.5 MHz nominal; the oscillator is specified at 418.5 to 481.5 MHz, so the fabric runs
between 34.9 and 40.1 MHz (the receiver does not depend on the rate: NCO step words absorb it
and the SPI slave runs on SCK); on one board the oscillator measured 463 MHz, 38.6 MHz in the
fabric. A GPLL referenced from the same oscillator runs
alongside, 37.5 MHz × 3 = 112.5 MHz on CLKOP with a 1125 MHz VCO, only to check that a
bitstream from the open toolchain configures a PLL that locks. nextpnr derives another rate
for that output, 40.1 MHz from a 401.3 MHz VCO, and times the one counter on it against that;
the counter's path reaches over 500 MHz, so the report's figure for it is of no consequence.

SCK comes in on N7, the Raspberry Pi header's SPI0 clock position, which is not a clock pin,
where Lattice's guidance (TN-02095, section 6.3) asks for a dedicated clock pin for any external
clock. It reaches a global clock net over general routing, and the timing report's SCK figure
covers the paths behind that net only. The link has run that way at 21.3 MHz on four lanes and
at 32 MHz with the master sampling late. JP5 pin 31 (L7) is a clock pin, for a build that
wants SCK on one. For a precise clock later,
J17 pins 1 and 2 (D10, D9) are the GPLL0 dedicated inputs and are left free.

### PLL settings

The open toolchain's defaults for the `PLL` primitive leave the GPLL powered down: LED0 off
and LED4 dark, CLKOP not running. With the settings below it locks: LED0 on and LED4 blinking,
by the arithmetic at 1.6 to 1.8 Hz (34.9 to 40.1 MHz × 3 / 2^26; on one board 47 to 54
blinks were counted in 30 s);
LED1 blinks either way, since the fabric runs from the oscillator.

| Setting | Default | `top.v` | Why |
|---|---|---|---|
| `PLLPD_N` | `UNUSED` | `USED` | the PLL power bit (TN-02095 `lmmi_pllpd_n`, "0: PLL is not used"); with the default the PLL stays powered down and CLKOP never runs, whatever the other settings. Adding this alone to the as-built configuration made the PLL lock |
| `FBK_MASK` | 0b00001000 | 0b00000000 | the feedback divider's minimum-ratio mask (TN-02095 Table C.3); it binds only for ratios below 8, and with the default the feedback divides by 8 instead of `FBK_MMD_DIG` = 3. With `PLLPD_N` alone the PLL locked with LED4 visibly faster than with the mask cleared; the rate was not measured, and a ratio of 8 would put CLKOP at 300 MHz and the VCO at 3 GHz, above its 800 to 1600 MHz range, so what the PLL settled on is not known. `FBK_MMD_PULS_CTL` 0b0001 is the pulse width the table gives for ratios above 2 |
| `V2I_KVCO_SEL`, `KP_VCO`, `V2I_1V_EN` | 85, 0b11001, off | 60, 0b00011, on | the values LiteX's `NXPLL` (`litex/soc/cores/clock/lattice_nx.py`) uses for a 1.0 V core, which it says are the defaults in Lattice's reference designs though not the primitive's; the EVN's core runs at 1.0 V. TN-02095's own register table gives other `lmmi_v2i_kvco_sel` defaults, 4'b1001 for 0.9 V and 4'b0100 for 1 V, 55 and 30 by its "10 + Dec × 5" formula; `KP_VCO` and `V2I_1V_EN` agree with it. Not needed for lock: the variant with `PLLPD_N` alone kept the primitive's 0.9 V defaults and locked too; the set is kept because the EVN's core runs at 1.0 V, and whether it changes anything measurable (jitter, lock range) is untested. `V2I_KVCO_SEL` is written out whatever its value: without an explicit value nextpnr drops the PLL's FASM, which the build's FASM check catches |

`PLLRESET_ENA` is on as well, so the power-on reset `top.v` drives reaches the PLL. What was
shown is that the toolchain's default leaves the PLL powered down, so any LIFCL design built with
it needs `PLLPD_N` set; `FBK_MASK` matters only when the feedback ratio is below 8. `SEL_FBK` is not in
prjoxide's database and is dropped from the bitstream without a warning; the feedback path is
set by `CLKMUX_FB` alone. The loop-filter constants (`CSET`, `CRIPPLE`, the charge-pump
currents) are the toolchain defaults, not values computed for this frequency plan as Radiant
and LiteX's `NXPLL` do; the PLL locks with them.

## Wiring to the Nucleo

JP5 is the Raspberry Pi header (bank 6; 3.3 V with J33 on 1-2, the default; EB-02028's Table 3.1
calls that jumper J42, a typo: J42 is the core-current header across R162). The board ships with
JP5 unpopulated (its 2 × 20 receptacle is "DNL" in the bill of materials), so solder a header on
first. The pins are numbered as on the Pi, odd pins in one row and even in the other (Table 8.3).
The supply pins (1 and 17 for 3.3 V, 2 and 4 for 5 V) are live only with JP3 and JP4 closed,
and both are open by default (leave them open), so tell the orientation from the grounds
instead: with the board unpowered, pins 6, 9, 14, 20 and 25 ring through to the board's
ground on a continuity meter (30, 34 and 39 too) and their neighbors do not. The SPI lines sit
on the Pi's SPI0 positions, the two further data lanes and the event input on free pins beside
them. A NUCLEO-H723ZG drives them from OCTOSPI1 in indirect mode, with the data on one line
(SCK, lanes 0 and 1, CS and the grounds: the table's first three rows, the sixth and the
last two) or on four. Any SPI master in mode 0 that keeps the timing rules of the
[SPI transaction](../../README.md#spi-transaction) works on those one-lane wires. Every
solder bridge on the Nucleo stays at its default (SB59 and SB63 route NCS and CLK to CN10;
SB67 also takes PE2 to CN9 pin 14, which stays unconnected; UM2407's Table 14 calls IO2
unusable with SB67 fitted, but the bridge only branches PE2 off, and the four-lane runs used
PE2 on CN10 with it in place).

| JP5 pin | Ball | Signal | Direction | Nucleo CN10 pin | STM32 pin | Nucleo function |
|---|---|---|---|---|---|---|
| 23 | N7 | SPI SCK (pulled down) | in | 15 | PB2 | CLK |
| 19 | N4 | SPI lane 0, MOSI (pulled down) | in / out | 23 | PD11 | IO0 |
| 21 | K6 | SPI lane 1, MISO (pulled down) | in / out | 21 | PD12 | IO1 |
| 26 | N5 | SPI lane 2 (pulled down) | in / out | 25 | PE2 | IO2 |
| 18 | K7 | SPI lane 3 (pulled down) | in / out | 19 | PD13 | IO3 |
| 24 | P6 | SPI CS (active low, pulled up) | in | 13 | PG6 | NCS |
| 22 | K5 | DUMP_IRQ (high while any bit of `DUMP_PENDING` is set) | out | 29 | PA0 | TIM2 channel 1, a capture input |
| 29 | K8 | event input (pulled down) | in | 24 | PE10 | TIM1_CH2N, a rising edge every 100 ms |
| 25 | | GND | | 17 | GND | |
| 20 | | GND, the second ground wire | | 22 | GND | |

DUMP_IRQ goes to a capture input of a 32-bit timer, PA0 with TIM2, so that the firmware has
the instant of each rise in the count it measures every other time in. CN10 pin 20 (PE7),
beside the lanes, does not serve: of the timers it reaches only TIM1's external trigger
input, which captures nothing.

Three rules: join the grounds with two wires, not one (JP5 pins 25 and 20 to CN10 pins 17
and 22); set the MCU's four data pins to medium speed (`OSPEEDR` 01) for the link alone
and to their slowest (00) for a master that uses the event stamps on four lanes, as the
firmware's service does (the clock and chip select pins can stay at the fastest); and do
not join the two boards' 3.3 V supplies. The
first two come from the runs that follow. On jumper wires, four lanes switching together put
nanosecond pulses on chip select at the FPGA, more with a single ground wire and with the MCU's
pins at their fastest drive setting; the slave ignores pulses shorter than a fabric clock, and
with it the sequence below ran clean at every rate judged (4.27, 16 and 21.3 MHz, and 32 MHz
sampled late, with the builds of register map 0x0400), on two ground wires and on one, at
the fastest drive setting. A later run on one ground wire did not repeat that: at the
fastest setting, on four lanes at 16 and 21.3 MHz, the slave received one clock edge too many
in some write frames of 256 words. The checked frame's CRC-16 failed on each such frame and
`LINK_STATUS2` counted it; the builds of map 0x0400 returned wrong sums at 16 MHz in the same
run with `LINK_STATUS` zero. With the four data pins at medium speed (`OSPEEDR` 01; the clock
and chip select pins still at the fastest) the builds with the checked frame ran clean at
each of those four rates in that run, and the builds of map 0x0400 at 16 MHz. At the fastest setting the
second ground wire did the same: with it in, the playback passed more than 160 times at 21.3 MHz
and more than 60 times at 16 MHz without a counted frame, where minutes before, on one wire, none of ten
passes at either rate was clean, and the builds of map 0x0400 passed 20 of 20 at 16 MHz.
Hence both rules. The slave releases every lane
when it is not sending read data, so no read returns a driven idle level: from an FPGA that is
not configured a one-lane read returns zeros (the device keeps weak pull-downs on its pins
then, as the loaded design does on the lanes), and a four-lane read by the OCTOSPI at
21.3 MHz returned `0x88888888` in every word, as it did while SW2 held the design in reset:
that master drives IO3 high and IO2 low through the command and the address, and the
pull-down had not brought lane 3 down by the end of the read. With a wire off, a read returns
whatever the MCU's own pin floats to. Those reads were of the frame without a CRC; a read
frame now ends in a closing byte that lanes at rest cannot produce
([Reads](../../README.md#reads)).

The event input is one more wire among the lanes, and their edges reach it. The firmware's
service program makes a rising edge on it every 100 ms. On four lanes with the data pins at
medium speed the core stamped 371 to 490 edges a second at 8 and 25 MHz and 260 to 279 at
21.3 MHz, and 519 to 553 at 25 MHz with the pins one setting faster (`OSPEEDR` 10); on one
lane, and on four lanes with the pins at their slowest (`OSPEEDR` 00), it stamped ten. At
the slowest setting the playback still passed on one lane and four at 21.3 and 25 MHz and
on four lanes at 16 MHz, and failed on four lanes at 32 MHz sampled late. So a master
that uses the event stamps on four lanes sets its data pins to their slowest and stays at
25 MHz or below, as the firmware's service rows do.

One configuration pin was checked as an ordinary pin: with a bitstream from this toolchain,
ball D14 (MSPI DQ2, pin 11 of the parallel configuration header J20) was seen toggling as an
output, 0 V to 3.3 V. That shows nothing for the others. The four pins that JTAG shares with
the slave SPI port (TCK/SCLK, TMS/SCSN, TDI/SI, TDO/SO) stay JTAG pins while JTAG_EN is high,
as it is on this board (TN-02099, Table 4.4), and the persistence settings of a bitstream can
keep further ones. Whether a board that uses those four for the link after configuration can
still hand them to a debugger is not decided and has not been tried.

J17 (PMOD0) pins 3 and 4 (D7, D8) are the live sample pins of input 0 and pins 7 and 8 (D6,
D5) those of input 1: the sign and magnitude of a real sample, or for an input whose
`INPUT_FMT` bit is set the signs of the real and imaginary parts (a front end's Q
can have the other sense, see the main README). Nothing drives them on the EVN, so they are
pulled down, and `pin_valid` is tied high, so select the playback source before enabling.

| LED (silkscreen) | Ball | Meaning (lit = active) |
|---|---|---|
| LED0 (D3) | E17 | PLL lock |
| LED1 (D4) | F13 | fabric heartbeat, about 1.1 Hz |
| LED2 (D5) | G13 | a dump is pending (held about 56 ms) |
| LED3 (D6) | F14 | SPI chip select active (held about 56 ms) |
| LED4 (D7) | L16 | PLL heartbeat, about 1.7 Hz |

SW2 (G14) resets everything but the RAM contents (playback samples and code chips), the PLL
(only the power-on reset reaches it), the two heartbeat counters and the two timers that
hold LED2 and LED3 on. Press it
only while the link is idle: a frame under way when a reset begins or ends is not supported.
After configuration the design holds itself in reset for 65,536 fabric clocks (1.9 ms at the
slowest), and frames sent in that time are ignored. A master that is already running, as the
Nucleo is whenever the bitstream is loaded again or SW2 is pressed, reads `ID` and `VERSION`
until both are right and then writes a soft reset, before anything else
([Readiness](../../README.md#readiness)).

## First test on the board

Before the first step: a header soldered on JP5; J33 on 1-2 (bank 6 at 3.3 V) and JP3 and JP4
open; the Nucleo's solder bridges as shipped; the wires of the table above, with two ground
wires and no supply wire between the boards.

Programs for the Nucleo that take these steps are in
[`firmware/`](../../../firmware/README.md#the-board-test): `id` reads the identity as step 2
does, `playback` takes steps 2 to 4 with the L1 recording and `playback_l5` with both bands
at once, each with a generator and a checker on the host for steps 3 and 5, and `corrupt`
sends the frames a healthy master never sends. Steps 2 to 4 say what such a program has to
do, for the OCTOSPI as step 2 sets it up, so that one can be written for another master;
the host side, steps 3 and 5, is Python on `pyrx` and `fpgamodel`.

1. Load `build/ca1/top.bit` (`./build.sh 1 ca`) over the board's FTDI JTAG. LED1 blinking shows the fabric running;
   LED0 on with LED4 blinking shows the PLL locked. If LED0 stays off, check that the PLL
   settings above reached the bitstream (`grep IP_PLL_ build/ca1/top.fasm` shows `PLLPD_N` and
   `FBK_MASK`) and whether LED4 runs at all, and note what was seen.
2. Put the six pins on OCTOSPI1 (alternate function 9 on PB2, PD11, PD12, PE2 and PD13, 10 on
   PG6; the OCTOSPI I/O manager's port 1; the four data pins at medium speed, `OSPEEDR` 01,
   the clock and chip select at the fastest) and configure it for indirect mode (IMODE and
   ADMODE = 1 line, DMODE = 1 line or 4):
   instruction 8 bits, address 32 bits (AR = address << 16 | count byte << 8 | check byte,
   sent high byte first: the word address, the header's count byte, which is the word count
   and 0 for 256 words, and the header's check byte), 8 dummy cycles on reads and none on
   writes, DLR = 4n + 2 for a read of n words and 4n + 1 for a write (the CRC-16 and a
   read's closing byte are clocked as data), CKMODE 0 (clock idle low), SSHIFT 0 (1 above about 20 MHz: the read
   data is 14 to 18 ns behind the falling edge of CLK, as measured on the slave of register
   map 0x0300), DLYBYP 1 (no delay block), DEVSIZE
   31 (the address is a word index, and with 31 the OCTOSPI's byte-based size check binds
   only at word address 0xFFFF, where the map has nothing),
   and a prescaler for a CLK of up to 25 MHz (kernel clock / (PRESCALER + 1)). FMODE is 00
   for a write frame and 01 for a read (indirect write and indirect read), and EN is set
   once the rest is written. Every other
   OCTOSPI field stays at its reset value of 0 (DQSE, CSBOUND, REFRESH, MAXTRAN, DMM: do not
   start from a flash memory's configuration). Do not go
   much below 1 MHz: a dump's service in step 4 is a burst of eight words and a write,
   416 CLK cycles on one line (520 with a poll of `DUMP_PENDING`) plus the host's
   turnaround, against 0.64 ms between
   dumps (`DUMP_MISSED` counts up when it no longer fits). The OCTOSPI holds NCS high for at
   least a CLK cycle between commands; the slave wants five fabric clocks, 144 ns at the
   slowest, so above 6.9 MHz set CSHT for it
   ([Frame spacing](../../README.md#frame-spacing)). Words go out high byte first, so
   byte-swap each 32-bit word of a little-endian buffer, and feed the FIFO four bytes per
   write to the data register while four are left
   ([Master timing and settings](../../README.md#master-timing-and-settings)). The command bytes are 0x01 read and
   0x81 write, plus 0x40 to auto-increment the address and 0x20 for data on four lanes.
   Every frame carries its word count and check byte; append the CRC-16 to every write, and
   take a read's words only when its CRC-16 and closing byte are right
   ([SPI transaction](../../README.md#spi-transaction); `fpgamodel.frame` is the
   reference). Read `ID` (0x0000) and `VERSION` (0x0001) until they are `0x50474E53` and
   `0x001F0500` (register map 0x0500, checked frames), then write the soft reset (`CTRL`
   (0x0002) = 2) and make sure of it as [Readiness](../../README.md#readiness) says; after
   it `LINK_STATUS` (0x000F) and `LINK_STATUS2` (0x0016) read 0. Read what the image is,
   since the steps below depend on it: `N_CHANNELS` (0x000A) = 1, `CODE_LEN_MAX` (0x0010) =
   1023 and `N_SUMS` (0x0011) = 6 for `ca1`.
3. On the host, acquire the first 3 ms of the recording `L1_20211226_082401_24MHz_I.bin`
   (real samples at 24 MHz, IF 6 MHz; `pyrx.acquisition.acquire_l1ca`,
   PRN 1 to 32, keep the strongest) and convert the samples with
   `fpgamodel.quantize.to_sign_mag`. With chip rate = 1.023 MHz × (1 + Doppler / 1575.42 MHz),
   `fpgamodel.compare.start_phase(code_offset, chip rate)` gives `CODE_CHIP` and
   `CODE_PHASE_FRAC`; `fpgamodel.channel.nco_step(6 MHz + Doppler, 24 MHz)` gives `CARR_STEP`
   and `fpgamodel.channel.code_step(chip rate, 24 MHz)` gives `CODE_STEP` (below 2^32 for
   L1 C/A, so `CODE_STEP_HI` stays at its reset value 0). Use 24 MHz for both even though
   playback runs at the EVN fabric clock: the step words are per sample. Then, over
   SPI and in this order: `CODE_WR_ADDR` (0x1009) = 0 and the PRN's 32 code words
   (`fpgamodel.quantize.code_bits(pyrx.codes.gps_ca(prn))`, also what `Channel` takes) to
   `CODE_WR_DATA` (0x100A) as two bursts of 16, reading `CODE_WR_ADDR` between them (expect
   16); `PB_ADDR0` (0x0100) = 0 and the 4,500 sample words (`fpgamodel.quantize.pack_words`) to
   `PB_DATA0` (0x0101) as 18 frames, a frame holding at most 256 words, then read `PB_ADDR0`
   (expect 4500); both data bursts use a fixed address
   (command bit 6 = 0), and the read-backs show how many words the link delivered. Then
   `CARR_STEP`, `CODE_STEP`, `CARR_PHASE` = 0, `CODE_PHASE_FRAC`, `CODE_CHIP` (0x1003 to
   0x1007); `CH_CTRL` (0x1000) = 1; `CTRL` = 5 (enable, playback source); `PLAYBACK_LEN` =
   72000 (samples); and `PLAYBACK_CTRL` = 1 last, since playback runs from that write.
4. Poll `DUMP_PENDING` or watch DUMP_IRQ, and whenever bit 0 is set read eight words (`N_SUMS` + 2 of this L1 C/A build) from 0x100F in one auto-increment
   burst: `DUMP_HEAD` (the dump's count), the sums `IE..QL` (25 bits, sign-extended to 32) and
   `DUMP_TAIL` (the count's low 16 bits, under a zero for channel 0). If the tail is not the
   head's low 16 bits, a dump landed during the read, so discard what was read and read again
   without acknowledging. Otherwise write the head's word to `DUMP_ACK[0]` (0x0040): bit 0 of
   `DUMP_PENDING` clears unless a newer dump has landed, which the next read then returns.
   A dump whose count was taken already (its acknowledgment did not arrive) is dropped and
   acknowledged again, and the program bounds its wait for the done bit
   ([Dump service](../../README.md#dump-service)). Playback runs one sample per fabric clock, so a dump arrives
   about every 0.64 ms. When `STATUS` bit 2 (done) is set, read `DUMP_PENDING` once more
   (the last dump lands a few clocks after the last sample); when that shows nothing
   pending, `DUMP_MISSED` (0x100C) must read 0 and `SAMPLE_CNT_LO` 72000 (a new run does
   not clear the count, and an enabled channel takes no phase or code write: before a second
   run write a soft reset and start again at step 3; after a press of SW2, do the reads and
   the soft reset of step 2 first).
5. Run `fpgamodel.channel.Channel` on the same code words and 2-bit samples with the same steps and phase
   (`set_steps`, `set_phase(0, CODE_PHASE_FRAC, CODE_CHIP)`, `enabled = True`, `run`): the
   board returns as many dumps as the model, and each dump's count (the model's `epoch`
   field) and six sums equal the model's (the board reports no sample index, so the model's
   `sample` field is not compared).
   In `fpga/tb/cocotb_spi.py`, `board_sequence_over_spi` is this sequence in simulation on
   one lane with synthetic samples, `board_sequence_over_spi_quad` the same on four lanes and
   `board_sequence_over_spi_recording` on one lane with the recording, each on the
   default build of one channel, whose dumps hold eight sums, and on the six-sum build
   of this step. At the end
   `LINK_STATUS` and `LINK_STATUS2` must still read 0.

The default build (`./build.sh`, `build/n1/top.bit`) takes the same steps for a pilot
signal, GPS L5 or Galileo E5a, and nothing of step 3's L1 arithmetic carries over:

- `CODE_LEN_MAX` (0x0010) reads 10230 and `N_SUMS` (0x0011) reads 8.
- The recording is `L5_20211226_082401_24MHz_IQ.bin`, complex samples at 24 MHz and zero
  IF: read it with `pyrx.samples.read_samples(path, 24e6, iq=True)` and quantize `pyrx`'s
  samples, not the file's bytes, with `fpgamodel.quantize.to_iq_sign` (one bit per part).
  `INPUT_FMT` (0x0015) = 1 says input 0 is complex; write it before the channel's enable.
- Acquire on the first 20 ms with `pyrx.acquisition.acquire_signal(x, 24e6, 0.0, spec,
  prn)`, `spec` being `pyrx.signalspec.L5` or `E5A` (PRN 18 and PRN 8 are in the
  recording).
- The chip rate is 10.23 MHz × (1 + Doppler / 1176.45 MHz). `start_phase(code_offset, chip
  rate, 10230)` gives the phase words (its third argument is the code length, 1,023 when
  left out), `nco_step(Doppler, 24 MHz)` the carrier step, and `code_step(chip rate,
  24 MHz)` a word above 2^32: its bits 33:32, which are 1, go to `CODE_STEP_HI` (0x100E),
  written before `CODE_STEP`, which takes the low 32 bits.
- Both codes are loaded, the pilot's 320 words (`code_bits(spec.code(prn))`) from
  `CODE_WR_ADDR` = 0 and the data code's (`code_bits(spec.data_code(prn))`) from 0x200,
  each as two frames (256 words and 64).
- A dump is a burst of ten words.
- The model is `Channel(pilot words, code_len=10230, data_bits=data words)` with
  `sample_iq = True`; its dumps hold eight sums.

`pilot_dump_read_on_four_lanes_and_on_one` in the same bench file exercises these differences
in simulation.

An L1 C/A channel in the default build takes one more write, `CH_CODE_LEN` (0x1036) = 1023
before the phase words, since a channel's length is `CODE_LEN_MAX` after a reset. Its dump
is ten words too, and `IPD`/`QPD` are then sums against whatever the data code's memory
holds: load known words there to compare them, or leave them out.

Both bands at once need a build of two channels or more (`./build.sh 2`, or the ten-channel
image; a one-channel image drops every write to channel 1): the
L1 samples to `PB_DATA0` and the 1-bit I/Q samples to `PB_DATA1` (0x0111, after `PB_ADDR1`
(0x0110) = 0), `INPUT_FMT` = 2, the C/A channel enabled with `CH_CTRL` = 1 and the pilot
channel, in another slot (channel k's registers are at 0x1000 + 0x100·k), with `CH_CTRL` =
5 (input 1); one `PLAYBACK_CTRL` write starts both streams. Step 4 then serves every
channel whose bit of `DUMP_PENDING` is set, each with its own burst and its own
acknowledgment at 0x0040 + k.
`recording_l1_on_input_0_l5_and_e5a_on_input_1` in `fpga/tb/cocotb_core.py` is that in
simulation.

What has run on a board with this map and frame: the L1 C/A steps, on a one-channel build
and on the first and last channel of a ten-channel build, and the two bands at once with a
GPS L5 signal of the recording on input 1 and with a Galileo E5a signal in its place; every
dump's sums were the model's. In simulation the E5a signal runs on the core's register bus
(the case named above), not through the SPI slave. The record, with the rates, lanes and
builds, is in
[Master timing and settings](../../README.md#master-timing-and-settings). The dump
interrupt and the event input have run with the firmware's service program, ten channels
on the pins' samples served for ten minutes with every dump the model's
([measured times](../../../firmware/README.md#measured-times)); in a separate run of 60 s
the timer captured 477,653 rises of `DUMP_IRQ` for 613,340 dumps, the line not moving for a
dump that lands while it is high. Two checks of the capture input found no coupled edge,
each in a run of its own, and neither pairs a capture with the edge that made it: of
254,289 captured rises with the data pins at their slowest the closest two were 17 us
apart and none was captured over another, and with the pins at medium speed, where the
event wire counts hundreds of coupled edges a second, the idle line gave none in 35 s of
the program's reads.
