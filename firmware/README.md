# Firmware

The receiver's microcontroller side, in C11. What exists is its first layer: the driver for
the link to the FPGA core and the dump service on top of it, for a NUCLEO-H723ZG wired to
the core's [LIFCL-40-EVN build](../fpga/targets/evn/README.md). There is no acquisition, no
tracking loop and no position here yet. The service program commits steps from a fixed
schedule where a loop would commit its own, so every dump the core must return is known
from the model, and a run is judged dump for dump.

Everything here runs on a host and against the simulated core. On the boards, the runs that
[`fpga/README.md`](../fpga/README.md#master-timing-and-settings) records were made with
earlier versions of the identity, playback and damaged-frame programs; the programs as they
are in this tree, the service program among them, have not run on a board.

```
firmware/
  link/                    the portable link code: frames, registers, session, dump service
  targets/nucleo-h723zg/   the board (clocks, OCTOSPI, timer, console) and the programs
  tests/                   the host tests; host/ drives the link code, cosim/ the simulated core
  tools/                   generators, console checkers and row scripts for the board test
  third_party/             CMSIS core, STM32H7 device files, FreeRTOS kernel (submodules)
```

The link code (`link/`) asks three calls of a board, in `link_transport.h`: begin a frame,
wait for its end with a bound, and read a free-running timer. On top of them:

- **Registers** (`fpga_link.h`). Every read and write returns a status. A read's words are
  taken only when its CRC-16 and closing byte are right, and a read that failed is sent
  again a bounded number of times. A write frame has no answer: the slave's counters say
  whether one was lost, and only what can be sent again without harm is sent again.
- **Session** (`fpga_link.h`). Opened by the core's
  [readiness](../fpga/README.md#readiness) procedure, which also reads the image's shape;
  ended when the core stops answering.
- **Slots** (`fpga_link.h`). A slot is programmed in the documented order, each step
  that can be read back is read back, and the slot is not enabled on a doubt.
- **Dumps and measurements** (`fpga_service.h`). A dump is handed out once, by its count,
  and acknowledged only when its head and tail agree; lost dumps are counted. A measurement
  set is every named slot's latch from one strobe, or nothing.
- **The service pass** (`fpga_service.h`). One call serves every pending dump, the most
  urgent slot first, commits the step pair the slot's owner returns for
  it, and lets other traffic through a frame at a time where there is room. Of every
  commit it says whether the commit was shown to be in time, that is, before the slot's
  next dump could have landed. The rule can mark a commit that was in time; it never shows
  one that was not. Its evidence is a read of `DUMP_PENDING` or the captured instant at
  which `DUMP_IRQ` rose, and the ratio of the timer to the sample clock, measured from the
  core's event stamps (`clock_ratio.h`).

The programs (`targets/nucleo-h723zg/`), each printing to the ST-LINK's serial console at
115200 baud:

| Program       | What it does                                                                                              |
| ------------- | --------------------------------------------------------------------------------------------------------- |
| `id`          | opens a session and reports the identity and the link's counters, pass after pass                         |
| `playback`    | the EVN's [first test](../fpga/targets/evn/README.md#first-test-on-the-board) on the GPS L1 recording     |
| `playback_l5` | the same with an L1 C/A channel and a GPS L5 or Galileo E5a pilot channel in one playback                 |
| `corrupt`     | sends the damaged frames a healthy master never sends and checks that each is counted and writes nothing  |
| `service`     | serves ten slots on the pins' samples for a set time, committing a step pair after every dump             |

The `service` program has two shells around one pass: a bare loop (`KERNEL=0`) and three
tasks under FreeRTOS (`KERNEL=1`), where a link task owns the link, a second task hands it
requests through a queue and a third prints. Two movers put a frame's bytes on the link: the
processor's own loop (`MOVER=blocking`) and a channel of the MDMA, with the processor
waiting for the frame's end (`MOVER=dma`).

## Building and testing on a host

The tests need a C compiler, `arm-none-eabi-gcc`, the three submodules, Icarus Verilog and
the Python environment of the [FPGA bench](../fpga/README.md#running-the-bench) (`pyrx`,
`fpgamodel`, cocotb). From the repository root:

```
git submodule update --init
PYRX_CAPTURES=… PYRX_REQUIRE_CAPTURES=1 .venv/bin/pytest firmware/tests
```

`PYRX_CAPTURES` names the directory that holds the two recordings, as for the `fpga`
tests: the playback programs are built with their samples. Without the recordings, the cross
compiler, the submodules or a sanitizer runtime the tests that need them skip, and with
`PYRX_REQUIRE_CAPTURES=1` they fail instead, so a gate run cannot pass by skipping. The run
takes about six minutes, five of them the co-simulation (`tests/test_cosim.py`).

The programs are built by `make` in `firmware/`, into `firmware/build/`:

```
make                                   # every program, with the default options
make flash-service KERNEL=1 QUAD=1     # build one with options and flash it over the ST-LINK
```

Sources are compiled as `-std=c11 -Wall -Wextra -Werror -ffp-contract=off` (no fused
multiply-add: a product and a sum round as the host's do) and linked without the
compiler's start files; the kernel is configured for static allocation and its build has no
heap. Each third-party tree can be replaced by another checkout, and
every build prints the three it used (`make paths` prints them alone):

```
make CMSIS_CORE=<dir> CMSIS_DEVICE=<dir> FREERTOS_KERNEL=<dir>
```

| Variable         | Default    | Meaning                                                                                 |
| ---------------- | ---------- | --------------------------------------------------------------------------------------- |
| `QUAD`           | 0          | 1: data on four lanes                                                                   |
| `CLOCK`          | `hsi`      | `hsi`: the 64 MHz the microcontroller boots with; `pll`: a 520 MHz core, the OCTOSPI on a 200 MHz clock of its own |
| `PRESCALER`      | 14         | SCK is the OCTOSPI's clock over `PRESCALER` + 1: 4.27 MHz by default, 25 MHz with `CLOCK=pll PRESCALER=7` |
| `SSHIFT`         | 0          | 1: read data is sampled half a clock late                                               |
| `IOSPEED`        | 1          | the data pins' `OSPEEDR` setting, 1 medium                                              |
| `HEADER_ALT`     | 0          | 1: the header's count and check byte go out as two alternate bytes                      |
| `MOVER`          | `blocking` | `blocking` or `dma`                                                                     |
| `PILOT`          | `l5`       | the pilot signal of `playback_l5`, `l5` or `e5a`                                        |
| `KERNEL`         | 0          | `service`: 0 the bare loop, 1 under FreeRTOS                                            |
| `PERIOD_SAMPLES` | 37500      | `service`: the slots' code period in samples, a millisecond at a 37.5 MHz fabric clock  |
| `SECONDS`        | 60         | `service`: the run's length                                                             |
| `SET_READ`       | 0          | `service`: 1 reads a measurement set at each strobe                                     |
| `BULK`           | 0          | `service`: 1 writes a playback memory beside the service                                |
| `STANDIN`        | 1          | `service`: 0 leaves out the stand-in for a loop's arithmetic                            |

What the tests cover:

- **The link code on the host.** `link/` is built as a shared library and driven from
  Python through a scripted transport, one test file per layer (`test_frames.py`,
  `test_read.py`, `test_write.py`, `test_counters.py`, `test_check_writes.py`,
  `test_session.py`, `test_slot.py`, `test_dump.py`, `test_set_read.py`, `test_pass.py`,
  `test_in_time.py`, `test_ratio.py`). `test_sanitized.py` runs them once more with the
  library built under the address and undefined-behavior sanitizers. `link/fpga_regs.h` is
  generated from the model's register map, and `test_regs_header.py` compares it.
- **The target builds.** `test_target_builds.py` builds every program with each option;
  `test_sources.py` and `test_third_party.py` check what the sources and the build must and
  must not carry.
- **The tools.** `test_tools.py` runs the console checkers on consoles written there, one
  that passes and the ways a console must not pass, and the row scripts against stand-ins
  for the board.
- **The co-simulation.** `test_cosim.py` builds the programs for the host, with
  `tests/cosim/board_cosim.c` in place of the board, and runs them against the RTL of the
  core behind its SPI slave: every frame is byte for byte what the register layer hands
  the OCTOSPI and is clocked through the slave's pins. The playback and damaged-frame
  programs are judged by the checkers that read the console on the bench. The service
  program runs with the simulation's time as its clock: on four lanes and on one its dumps
  equal the model's one by one, and its commits are judged in time or not against the
  simulated core's own periods. Further cases hold a commit back past its dump (the slot is
  marked at that dump), stop the edges on the event input (no slot is programmed), damage
  an acknowledgment, a step pair and a code load (the first two are found and sent again,
  the last ends the run), read measurement sets and write a playback memory beside the
  service, program a slot while the others are served, and offer an image of one channel
  (refused before any write to a slot).

What the co-simulation does not cover: nothing of the board runs in it. The clock tree, the
OCTOSPI with either mover, the timer capture, the console and the FreeRTOS shell are compiled
and linked for the target and checked by tests that read the sources and the linked
symbols, and are first executed on the board. Simulated time is exact and the program takes
none of it between frames, so how long a pass takes on the processor is not measured there
either.

## The board test

Load an image of the core into the EVN and record which one it is, then run rows; each row
script builds the program with the row's options, flashes it and judges its console
against the model. The console is found as the one ST-LINK on the host (`PORT` names
another), and `PYTHON` names an interpreter that has `pyrx`, `fpgamodel` and `pyserial`.

```
tools/load.sh n10        # checks the image's hash against its report, loads it, records it
```

### Wiring

Ten wires between the EVN's header JP5 and the Nucleo's CN10; the
[EVN's wiring section](../fpga/targets/evn/README.md#wiring-to-the-nucleo) has the balls,
the rules (two ground wires, the data pins at medium speed, no supply wire) and what they
come from.

| JP5 pin | Signal      | CN10 pin | STM32 pin | Used as                                          |
| ------- | ----------- | -------- | --------- | ------------------------------------------------ |
| 23      | SCK         | 15       | PB2       | OCTOSPI1 CLK                                     |
| 19      | lane 0      | 23       | PD11      | OCTOSPI1 IO0                                     |
| 21      | lane 1      | 21       | PD12      | OCTOSPI1 IO1                                     |
| 26      | lane 2      | 25       | PE2       | OCTOSPI1 IO2                                     |
| 18      | lane 3      | 19       | PD13      | OCTOSPI1 IO3                                     |
| 24      | chip select | 13       | PG6       | OCTOSPI1 NCS                                     |
| 22      | `DUMP_IRQ`  | 29       | PA0       | TIM2 channel 1, a capture input                  |
| 29      | event input | 24       | PE10      | TIM1 channel 2N, a rising edge every 100 ms      |
| 25      | GND         | 17       | GND       |                                                  |
| 20      | GND         | 22       | GND       |                                                  |

TIM2 is the program's clock, a free-running 32-bit count, so a rise of `DUMP_IRQ` is
captured in the units every bound and deadline is counted in. The FPGA stamps each edge on
its event input with its sample count; the edges come from a second timer on the same
clock, and the two give the ratio of the timer to the sample clock.

### Link rows

The first five rows qualify an image and the link under it. `bench.sh` and `bench_l5.sh`
take `QUAD PRESCALER SSHIFT [N [IOSPEED]]`, run N passes (default 5) and exit 0 only when
every pass equals the model; `HEADER_ALT`, `CLOCK`, `MOVER` and `PILOT` come from the
environment. `matrix.sh LABEL` runs a row for each line on its standard input, with
`BENCH` naming the row script, and keeps the logs under `build/LABEL/`.

| Row | Command                                                                                   | A pass shows                                    |
| --- | ----------------------------------------------------------------------------------------- | ----------------------------------------------- |
| 1   | `make flash-id`, then `python3 tools/console.py 60`                                       | every whole pass clean, `PASS`                  |
| 2   | the same with `HEADER_ALT=1`                                                              | the same                                        |
| 3   | `tools/bench.sh` on one lane and four, `PRESCALER` 14, 3 and 2, and 1 with `SSHIFT` 1     | exit status 0                                   |
| 4   | `tools/bench_l5.sh` on the same rows (an image with two sample inputs and the data code)  | exit status 0                                   |
| 5   | `make flash-corrupt` on one lane and with `QUAD=1`, `PRESCALER` 14 and 2, then `python3 tools/readcon.py 10 FILE` | `corrupt: PASS` in every pass |

```
printf '0 14 0\n1 3 0\n1 2 0\n1 1 1\n' | tools/matrix.sh n10-link
printf '1 7 0\n1 7 1\n' | CLOCK=pll MOVER=dma BENCH=tools/bench_l5.sh tools/matrix.sh n10-pll-dma
```

### Service rows

`service_row.sh ROW [VAR=value ...]` builds and flashes `service` with the row's variables
(the table above; each left out has its default), starts the program again, records its
console for the run's seconds and ten more and judges the record with `check_service.py`,
which replays the run through the model. It prints one line, the row, its variables and
the verdict, and exits 0, 1 or 2:

| Verdict             | Exit | Meaning                                                                                     |
| ------------------- | ---- | ------------------------------------------------------------------------------------------- |
| `HOLDS`             | 0    | every slot's dumps are the model's in every second and nothing went wrong: every commit shown in time, no dump lost, the link's counters and the failed reads at zero, no failed request |
| `DOES NOT HOLD`     | 1    | something of that went wrong, and the reasons follow; a slot that was marked is compared through its mark and left out from there on |
| `UNMARKED MISMATCH` | 2    | a slot's dumps or latches differ from the model's with no mark before: the service returned wrong data without knowing |
| `NO VERDICT`        | 2    | the record is not one whole run of the row asked for, or the row could not be built, flashed or recorded |

A mark is the program's own: the dump after which a commit was not shown to be in time, or
the last one before a dump was lost. The service needs the ten-channel image and the edges
on the event input (without them it programs no slot). The rows, as a file for `matrix.sh`:

```
# Z: a code period four times the default, as the reference; then the default period
Z KERNEL=1 QUAD=1 CLOCK=pll PRESCALER=7 PERIOD_SAMPLES=150000
# A: the bare loop; B: under the kernel; C: with the DMA mover; each on one lane and four,
# at 21.3 MHz from the boot clock and at 25 MHz from the PLL
A1 KERNEL=0 QUAD=0 PRESCALER=2
A2 KERNEL=0 QUAD=1 PRESCALER=2
A3 KERNEL=0 QUAD=0 CLOCK=pll PRESCALER=7
A4 KERNEL=0 QUAD=1 CLOCK=pll PRESCALER=7
B4 KERNEL=1 QUAD=1 CLOCK=pll PRESCALER=7
C4 KERNEL=1 QUAD=1 CLOCK=pll PRESCALER=7 MOVER=dma
# D: with the measurement sets; E: and with bulk writes; F: shorter periods; G: ten minutes
D KERNEL=1 QUAD=1 CLOCK=pll PRESCALER=7 SET_READ=1
E KERNEL=1 QUAD=1 CLOCK=pll PRESCALER=7 SET_READ=1 BULK=1
F1 KERNEL=1 QUAD=1 CLOCK=pll PRESCALER=7 SET_READ=1 PERIOD_SAMPLES=30000
G KERNEL=1 QUAD=1 CLOCK=pll PRESCALER=7 SET_READ=1 SECONDS=600
```

```
BENCH=tools/service_row.sh tools/matrix.sh n10-service < rows.txt
```

Rows B and C take the four link settings of row A; row F goes on to shorter periods until
a run no longer holds (the generator refuses a period under 11,000 samples); rows D to G
take the mover that did better in B and C.

### Measured times

Measured values are added with the board run.

## Third-party sources

Three submodules under `third_party/`, each at a release tag and none of them changed:

| Directory         | Repository                                                                                    | Pin                            | License    | Used for                                             |
| ----------------- | --------------------------------------------------------------------------------------------- | ------------------------------ | ---------- | ---------------------------------------------------- |
| `cmsis-core`      | [STMicroelectronics/cmsis-core](https://github.com/STMicroelectronics/cmsis-core)             | `b7487de` (`v5.9.0_20250520`)  | Apache-2.0 | the Cortex-M7 core header                            |
| `cmsis-device-h7` | [STMicroelectronics/cmsis_device_h7](https://github.com/STMicroelectronics/cmsis_device_h7)   | `277b283` (`v1.10.8`)          | Apache-2.0 | the STM32H723 register header, startup and system files |
| `freertos-kernel` | [FreeRTOS/FreeRTOS-Kernel](https://github.com/FreeRTOS/FreeRTOS-Kernel)                       | `8959280` (`V11.3.3`)          | MIT        | the kernel and its `ARM_CM7/r0p1` port               |

The linker script, the C start-up code and the kernel's configuration are this tree's own
(`targets/nucleo-h723zg/h723zg.ld`, `crt.c`, `FreeRTOSConfig.h`).
