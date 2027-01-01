# Firmware

The receiver's microcontroller side, in C11, described for whoever builds, tests or
changes it: what each part does, what holds it to the model, and how to build it, test it
on a host and run it on the two boards. It has three layers: the
driver for the link to the FPGA core with the dump service on top of it, for a
NUCLEO-H723ZG wired to the core's [LIFCL-40-EVN build](../fpga/targets/evn/README.md);
the tracking loops of a channel, which make the step words of the next code period from
each dump's sums; and the observation chain, which makes of the loops' results and the
core's measurement latches the navigation data, the observations of every channel at the
epochs of one receiver clock, a standalone fix of each epoch and a log of all of it.
There is no acquisition here, and the loops do not steer a channel: the service
program commits steps from a fixed schedule where a loop would commit its own, so every
dump the core must return is known from the model, and a run is judged by every dump (a
CRC-32 over each slot's dumps, compared with the model's once a second).
Built with `LOOPS=1` it runs the loops beside that schedule, on recorded dumps kept in
flash, and with `OBS=1` the observation chain as well, on a recorded session.

The link code, the core and the programs run on a host and against the simulated core
(what touches the microcontroller's registers runs only on the boards), and the five programs have
run on the two boards: the identity, playback and damaged-frame programs on the rows that
[`fpga/README.md`](../fpga/README.md#master-timing-and-settings) records, with either
mover, and the service program on the rows of [Measured times](#measured-times), where ten
slots returned the model's dumps for ten minutes with every commit shown in time. The
loops have run on a host and, compiled for the processor, in an emulator
([The tracking loops' core](#the-tracking-loops-core)), and the service program built with
them has run on the boards, where no word of a loop differed from its stream of record's
([With the tracking loops](#with-the-tracking-loops)). The observation chain has run on a
host and in the emulator, where it writes the model's logs
([The observation chain](#the-observation-chain)); the service program built with it has
run on the boards, where no record differed from the model's
([With the observation chain](#with-the-observation-chain)).

```
firmware/
  link/                    the portable link code: frames, registers, session, dump service
  core/                    the tracking loops of one channel and the observation chain,
                           portable: no link, no kernel
  targets/nucleo-h723zg/   the board (clocks, OCTOSPI, timer, console) and the programs
  targets/qemu-mps2-an500/ the replay programs of the loops and of the chain for an
                           emulated Cortex-M7
  tests/                   the host tests; host/ drives the link code, the core and the
                           chain, cosim/ the simulated core
  tools/                   generators, console checkers and row scripts for the board test,
                           and the log's converter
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
  next dump could have landed. The rule can mark a commit that was in time; by its
  construction, and in the cases of `tests/test_in_time.py`, it shows none that was not.
  Its evidence is a read of `DUMP_PENDING` or the captured instant at
  which `DUMP_IRQ` rose, and the ratio of the timer to the sample clock, measured from the
  core's event stamps (`clock_ratio.h`). Evidence half a turn of the timer old (8 s at
  260 MHz) is dropped, since the timer cannot tell it from new. A program that knows the
  two clocks' rated ratio gives it, and a measurement is then taken only when it is within an eighth of the rated
  ratio and within one part in 512 of the ratio in use (the first one when the
  measurement before it agrees with it to one part in 1024): a stamp a second spans ten
  edges, and one edge the program did not make among them moves the measurement by a
  tenth. A ratio that four stamps in a row have not renewed is dropped, the service program
  drops one that is five seconds old whether its stamps were read or not, and without one
  no commit is shown in time. The window of one part in 512 is no wider than the part of
  the code period the rule leaves for the ratio (2,000 parts per million), which the
  build checks. The rule's claim holds from a floor of its margins on, which
  `fpga_service.h` states where they are declared (7 samples, or 8 with a period rounded
  to the nearest; the service program has 12), and under the conditions listed there.

The programs (`targets/nucleo-h723zg/`), each printing to the ST-LINK's serial console at
115200 baud (or at the `BAUD` it was built with):

| Program       | What it does                                                                                              |
| ------------- | --------------------------------------------------------------------------------------------------------- |
| `id`          | opens a session and reports the identity and the link's counters, pass after pass                         |
| `playback`    | the EVN's [first test](../fpga/targets/evn/README.md#first-test-on-the-board) on the GPS L1 recording     |
| `playback_l5` | the same with an L1 C/A channel and a GPS L5 or Galileo E5a pilot channel in one playback                 |
| `corrupt`     | sends the damaged frames a healthy master never sends and checks that each is counted and writes nothing  |
| `service`     | serves ten slots on the pins' samples for a set time, committing a step pair after every dump             |

The `service` program has two shells around one pass: a bare loop (`KERNEL=0`) and three
tasks under FreeRTOS (`KERNEL=1`), where a link task owns the link, a second task hands it
requests through a queue and a third prints; with the observation chain a fourth forms
the epochs and the fixes. Two movers put a frame's bytes on the link: the
processor's own loop (`MOVER=blocking`) and a channel of the MDMA, with the processor
waiting for the frame's end (`MOVER=dma`).

## The tracking loops' core

`core/loop.h` is the loop of one channel. `loop_init` takes a signal (GPS L1 C/A, or GPS
L5 or Galileo E5a tracked on its pilot), a PRN, the sample rate, the IF and an
acquisition's Doppler and C/N0, and gives the words to start the channel with.
`loop_update` takes the eight sums of one dump with the count of dumps lost before it and
gives a result: the carrier and code step words for the next code period, whether the
track goes on, the dump's events (a lock window closed, a pilot's secondary code found or
its sync dropped, a 20 ms sum taken or coasted on, a data symbol), the phase error, the
hold, and the last lock window's C/N0 and lock value. `loop_late_commit` tells a loop that
its last words reached the channel late. The state is one `struct loop` a channel, 1,152
bytes, 800 of them the last 100 prompts a pilot's secondary code is searched in. Nothing
in the core allocates, waits or calls a kernel, and its count of epochs is 64 bits wide.

It is the model's loop in C: [`fpga/README.md`](../fpga/README.md#closed-loop-tracking)
describes the loop, [what an update returns](../fpga/README.md#what-an-update-returns)
and [the arithmetic](../fpga/README.md#the-arithmetic) both keep to. The signals' constants and
secondary codes are pyrx's, in a generated header that is committed (`core/loop_codes.h`
from `tools/gen_loop_codes.py`; `test_loop_codes.py` generates it again and compares).
Three things differ from the model, each at an edge: the model takes each dump with its
count and raises an error for one that is not the last one's plus one plus the dumps
lost, where the core is told only how many were lost; for a pilot the core has the secondary
codes of GPS PRNs 1 to 32 and Galileo PRNs 1 to 36 and refuses a start on another; and
where the model raises an error for a frequency no step word says (a carrier at or past
the sample rate, a chip rate that is negative, reaches it or rounds to the whole turn of
the code word), the core ends the track on the words it last gave, with the reason it
gives for a code word whose high part has changed. A track whose lock is lost on that
very dump ends for its lock in both, with its last words.

What holds the core to the model:

| Build | Held to | Test |
| --- | --- | --- |
| the host's, without optimization and with `-O2` (`make core-lib`) | every field of every result, the doubles bit for bit: the 37 [streams of record](../fpga/README.md#the-arithmetic) (1,422,452 dumps of two sets of recordings), the 38 edge vectors, the limit cases, and dumps made by hand beside the model | `test_core_host.py` |
| the host's under the address and undefined-behavior sanitizers (`make core-lib-sanitize`) | the edge vectors and a stream of record of each signal, run clean; sums far past the channel's width end the track and overflow nothing; an update given fewer sums than it reads stops the run | `test_sanitized.py` |
| the Cortex-M7's objects, the ones a board's program links (`make core-objects`), in a replay program on QEMU's `mps2-an500` (`make replay-m7`) | every word, decision and event of every result of all 37 streams and 38 vectors, 1,460,754 dumps; the objects hold no fused multiply-add | `test_core_m7.py`, `test_core_objects.py` |
| the service program with `LOOPS=1`, on the host and in the co-simulation | the loops' words equal to the excerpts', dump for dump, and the restarts, in both; a lost dump and a late commit told to the loop, on the host | `test_service_loops.py`, a case of `test_cosim.py` |

On the Cortex-M7 the doubles are not compared: the processor's C library is another one
than the host's, and its `atan` differs from the host's in the last place on some
inputs. A word that differed there would be a decision the processor takes
differently from the model; none does. Of the six doubles of a result, the rate offset
and the phase error make the next update's words and the lock value is read against its
limits only, so the words and the decisions hold them; the Doppler and the C/N0 are held
within limits [in a session's log](#the-observation-chain); the data symbol's sum, which
nothing of the receiver reads, is compared with nothing.

The replay program also counts the instructions of an update, with the emulator's timer
under `-icount`: over all the streams of record 605 a dump on GPS L1 C/A, 853 on GPS L5
and 858 on Galileo E5a, where the stand-in the service rows ran with takes 85. These are
instructions, not time. On the board's processor at 520 MHz an update took 2.53 us on
average and 12.2 us at longest, over ten slots of which four ran GPS L1 C/A, three GPS L5
and three Galileo E5a ([With the tracking loops](#with-the-tracking-loops)). Of a
synced pilot's 853, 168 are the remainders of the 64-bit epoch count by the code lengths,
and 160 to 190 on every signal are the conversions between 64-bit integers and doubles,
which the processor's floating-point unit does not do.

In the service program (`LOOPS=1`, `targets/nucleo-h723zg/service_loops.c`) every slot
runs a loop of the core in the stand-in's place. The loops cannot close around the
board's channels there, whose samples are the pins' constant levels: each slot's loop
runs on an excerpt of a stream of record kept in flash, one dump of the excerpt for each
dump of the slot, and its step words are compared with the excerpt's on the processor.
The words the program commits stay its schedule's (the excerpts' belong to a recording at
another sample rate and would set another dump period). `tools/gen_excerpt.py` writes the
excerpts: the first `EXCERPT_DUMPS` dumps of the strongest parked GPS L1 C/A, GPS L5 and
Galileo E5a tracks, 24 bytes a dump, and slot k runs excerpt k modulo three. At an
excerpt's end the slot's loop is set up anew and the excerpt starts over; a lost dump is
given to the loop as lost, and the slot's comparison rests until the excerpt starts over;
a commit that was not shown in time is told to the loop. With the default 6,900 dumps the
excerpts are 496,800 bytes, and the program takes 511,176 bytes of flash and 38,968 bytes
of RAM more than without the loops.

## The observation chain

`core/` also holds what makes observations and a position of the loops' results. Each
file is a module of the model ([`fpga/model`](../fpga/README.md#observations-and-a-fix))
in C and gives the model's answers; the rules themselves, with their reasons, are in
[From a dump to an observation](../docs/receiver-rules.md).

| File | What it holds | The model's module |
| --- | --- | --- |
| `nav.[ch]` | the navigation data decode of a GPS L1 C/A channel as its dumps arrive: the bit phase, the frame, the time tag, the 300-bit blocks and the chain of words that pass parity | `fpgamodel.nav` |
| `eph.[ch]` | the data sets a receiver keeps: for each satellite the one in use, the ionosphere parameters, the week | `fpgamodel.store` |
| `obs.[ch]` | the receiver clock and, at each epoch, every channel's pseudorange, carrier phase, Doppler and C/N0 with the two flag bits and the causes behind them | `fpgamodel.obs` |
| `fix.[ch]` | a standalone fix of one epoch: position, a clock for each system, velocity and clock drift, by least squares on the pseudoranges and Dopplers | `fpgamodel.fix` |
| `olog.[ch]` | the log: a header, and every block, epoch, fix and event as a framed record | `fpgamodel.obslog` |
| `obs_consts.h` | the constants of the five, written from the model's by `tools/gen_obs_consts.py` and committed | |

A program gives the chain three things: every result of a slot's loop (`nav_dump` with the
dump's prompt for a GPS L1 C/A slot, then `obs_dump` with the result and the decode's
step), every block the decode completes (`eph_block`), and every measurement set it reads
from the core (`obs_set`: the latch set of the model and of the rules). A slot's results
come in the order of their dumps, and one that is not after the slot's last is not taken;
a set may come before the results of its dumps, between them or after them.
`obs_epoch_ready` then gives the events and the epochs that are ready: a set's epoch once every slot the set holds has had the result of the dump that
was under way at the strobe, or has ended. A loop that ends on lost dumps or on a sum past
the limit gives its end under the number of its last dump (0 before its first whole one):
`obs_dump` takes the end from that result too, the track ends at that dump, and the sets
that waited for the slot go on without it. A slot keeps the state of its last 16 results
for that, so a slot's part of a set's epoch is the same whenever the set comes, and there
is no epoch, with an event, when it comes later. The week is not kept with those states:
an epoch's week, and whether the vote on it leaves a GPS L1 C/A slot out, are the store's
when the epoch is formed, so a program puts a block into the store before it asks for the
epochs. A track's end is told with the next set that is taken, wherever the strobes lie.
`fix_solve` takes an epoch and the store. None of it allocates, waits or calls a kernel,
and none of it locks: the calls are one caller's, and no dump is given while an epoch is
formed. The receiver has room for 32 slots. It takes a sample rate as p samples in q
milliseconds in lowest terms and refuses one with p over 52,480 or q over 32,767, and an
epoch interval that does not divide a week: 38.4 MHz is 38,400 samples in one millisecond
and 24 MHz 24,000, while 16.3676 MHz, 81,838 in five, is refused.

What holds the chain to the model:

| Build | Held to | Test |
| --- | --- | --- |
| the host's, without optimization and with `-O2` (`make core-lib`) | the model's own cases, made by hand, with the core beside the model: every dump, block, set, epoch and fix goes to both, and each answer of the core's is the model's in every field, a double by its bits. Then whole sessions: the streams and latch sets of each [session of record](../fpga/README.md#observations-and-a-fix) through the loops, the decode, the store, the observations, the fix and the log give the session's log of record byte for byte, five logs | `test_obs_host.py`, `test_obs_consts.py` |
| the host's under the address and undefined-behavior sanitizers (`make core-lib-sanitize`) | the same file once more, two of the sessions among its cases, run clean | `test_sanitized.py` |
| the Cortex-M7's objects in a session program on QEMU's `mps2-an500` (`make session-m7`) | four of the five sessions of record (the drive at ten epochs a second is left out: it adds minutes of emulation and no rule) and one made by hand with lost dumps, late commits and a clock set again: the same records in the same order, every integer, flag and cause, and every pseudorange and phase bit for bit; the Doppler and the C/N0 within a millionth of a hertz and of a decibel, a fix within a millimeter (3 mm for a clock, 1 mm/s for the velocity and the drift) | `test_obs_m7.py` |
| the service program with `OBS=1`, on the host and in the co-simulation | on the host, the chain behind the service's own handlers writes the model's log of the session excerpt byte for byte at each rate, and so does a session made by hand that holds what the parked one does not (fades, a sum near the wrap, a window without lock, a dropped sync); a lost dump, dumps lost past the excerpt's end and a late commit reach it; a record that finds the console full is dropped whole and counted. Beside the simulated core the run ends before its first epoch, and its records are the log's header, once for each start of the excerpt | `test_service_obs.py`, a case of `test_cosim.py` |

On the Cortex-M7 a pseudorange and a phase are made of integers and of sums, products,
quotients and one rounding to an integer, which every binary64 rounds alike, so they are
compared by their bits. The Doppler and the C/N0 are the loops' doubles and a fix rests
on the library's sines, so those are held within limits (the loops' other doubles are held
by the words they make:
[the tracking loops' core](#the-tracking-loops-core)). That a fix there has the model's
status and satellites is what these runs showed, and no more: a test that falls within
a last place of its limit, an elevation at the mask, may fall the other way on another
library. On the host the library built with `-O2` calls `sincos` for a sine and a
cosine of one angle, and its fixes are the model's doubles because glibc's `sincos`
gives what its `sin` and `cos` give, which a test compares. Under QEMU, counted in
instructions on the sessions of record: the decode of a dump takes about 250 and the
observations' part of a dump about 280, beside a loop update's 605 to 858; a latch set
of 19 slots with its epoch about 36,000, a fix about 110,000, and the bytes of a log
record 10,000 to 17,000.

### The log

The log is a stream of framed binary records that shares the console with the programs'
text lines. A frame is the byte `0xA5`, a type byte, the payload's length in 16 bits, the
payload and a CRC-32 (zlib's) over type, length and payload; everything is little endian
and nothing is padded. No text line begins with `0xA5`, and a line or a record is sent
whole, so a reader takes a capture apart by first bytes and CRCs and goes around damage:
a whole frame anywhere is a frame, and at the start of a line a `0xA5` that begins no
whole frame is a damaged one, dropped with what follows it up to the next whole frame.
The lines between the two go with it, so the tools that judge a capture's text give no
verdict on a run with a dropped frame in it (`console.py` fails such a reading). A
damaged frame that no whole one follows is dropped up to the end its length names, the
text behind it kept, and to the capture's end when that length ends past it: the one
case the reader calls cut short. Each dropped frame is told with its offset, its reason
and the count of bytes that went with it.
`fpgamodel.obslog` reads and writes the format.

| Type | Record | Payload, bytes | Fields |
| --- | --- | --- | --- |
| 1 | header | 17 | the format's version (1) in 16 bits, the identity word of the core's image in 32, the sample rate as a fraction of two 32-bit integers, the interval of the epochs in ms in 16 bits, the count of slots in 8 |
| 2 | epoch | 23 and 38 a cell | the latch set's sequence number and sample count in 64 bits each, receiver time in ms of the week in 32 bits, the week in 16 (`0xFFFF` while unknown), the count of cells in 8; then each cell |
| 3 | block | 51 | the slot and the PRN in 8 bits each, the block's first dump in 64 bits, a byte with the two bits before the block (bit 1 the earlier one, bit 0 the last), its ten words of 30 bits with the data polarity applied, each in 32 bits with the word's first bit as bit 29 |
| 4 | fix | 87 | receiver time in 32 bits and the week in 16 as in an epoch, the status in 8, the satellites used as two 32-bit masks, GPS then Galileo (bit PRN - 1), then as binary64 the position (ECEF, m; three), the receiver clock's error against the time of GPS and of Galileo (m), the velocity (m/s; three) and the clock's drift (m/s), zeros where the fix has none |
| 5 | event | 2 | the code and the slot in 8 bits each (`0xFF` when it is no slot's) |

A cell of an epoch is one channel's observation: a byte each for the system's letter, the
PRN and the signal (0 GPS L1 C/A, 1 GPS L5, 2 Galileo E5a, 3 Galileo E1), a byte of flags
(bits 0 and 1 the
lost-lock and half-cycle bits of the RINEX indicator, bit 2 a phase is given, bit 3 the
dump under way at the strobe was lost), the causes of the lost-lock bit in 16 bits, and
the pseudorange (m), the carrier phase (cycles, 0 when none is given), the Doppler (Hz)
and the C/N0 (dB-Hz) as binary64. A fix's status is 0 for a fix, 1 for fewer satellites
than unknowns (among those the epoch gives, which without a week is none, or among those
above the mask of 15 degrees), 2 for a geometry too weak (a GDOP over 30), 3 for
pseudoranges that contradict each other, 4 for an iteration that did not settle or a
set of equations without a solution, the position's or the velocity's: a velocity that
is not had costs the fix its position too, so a fix is whole or it is none. The events: 1 a track
ended, 2 a channel's time tag dropped, 3 the clock set, 4 the clock set again, 5 a latch
set skipped, 6 a latch set that came too late, 7 a sequence number that repeated, 8 a new
data set became a satellite's current one. `core/obs_consts.h` names the codes and the
cause bits. Event 6 is every set that gives no epoch because a slot no longer keeps what
the set's dump needs: a set that comes 16 results or more after its dump's, one that
names a dump before a slot's first result or a dump between two results that neither told
as lost, and one whose strobe fell in a lost dump of a slot whose next result came more
than 16 dumps after it (the carrier words of the strobe's period are gone by then, and no
slot gives an epoch).

`tools/log2rinex.py LOG --obs OUT.obs --nav OUT.nav` writes the RINEX observation and
navigation files of a log, or of a console capture with the text lines between the
records: every epoch through `pyrx`'s writer, a phase left blank where the receiver gave
none, and the GPS data sets the log's blocks complete. On the logs of record its files
are byte for byte the ones `pyrx`'s writers give for the model's epochs and store, and
`pyrx-pvt` and `pyrx-rtk` read them (`test_log2rinex.py`). A file that holds more than one
log is refused, with one line and status 2: the service program's console begins one each
time its excerpt starts over, so a capture that runs past the excerpt's end is not
converted. The two files are written whole or not at all, and never as the files of two
logs: a log that completes no data set has no navigation file, and a file at the `--nav`
path is then removed. Frames the capture damaged are left out and named with the bytes
dropped, with status 0.
A log is refused with one line and status 2, nothing written or removed, when it holds no
whole record, is of another format or names no week, when its first record is not its
header, when a record's content is none a receiver logs (a cell of a system or signal the
format does not have, a block whose words do not decode, a value that is not a number, two
cells of one satellite and signal in an epoch) and when the files cannot hold it (a
satellite number that is not 1 to 99, a value too wide for its field).

### In the service program

Built with `OBS=1` (which needs `LOOPS=1` and `SET_READ=1`;
`targets/nucleo-h723zg/service_obs.c`), the service program runs the chain beside the
loops. As for the loops, the chain cannot run on the board's channels, whose samples are
the pins' constant levels: it runs on an excerpt of a session of record kept in flash,
ten tracks of the parked recordings over 30.2 s (five GPS L1 C/A slots, the GPS L5
pilots of four of those satellites and a Galileo E5a pilot) with the 303 latch sets the
model took of them. `tools/gen_session.py` writes the excerpt, 794,544 bytes, and beside it the
model's log of the same tracks at the rate asked for, `OBS_HZ` observations a second
(`build/session_<hz>.olog`). The image with the chain takes 966,396 bytes of the
megabyte of flash, with the loops' excerpts cut to 1,000 dumps for it, and the chain's
state, 164,320 bytes, lies in the AXI SRAM (the link's buffers stay in the DTCM).

A board row of the chain shows the chain's own arithmetic on the processor and in time,
beside the link's traffic: the decode, the store, the slot rules, the pseudorange and the
phase, the fix with the processor's C library, and the log, all from recorded inputs.
Three things it does not show. The loops' results do not reach the chain there: each
result the chain is given is rebuilt from the excerpt (among its fields the carrier word,
the events and a lock value of 1 or 0), while the loops run beside it on excerpts of their
own and are held by their step words; slot 1's loop runs a GPS L5 track and its entry in
the chain is a GPS L1 C/A one. An observation's Doppler and C/N0 are the excerpt's, the
model's doubles kept in flash, so the comparison of those two on the board is of a value
with itself, and the ones the processor's loops compute are compared nowhere on the board.
And the excerpt is of the parked recordings, in which nothing fades: compiled for the
processor, the hold, the coast, the loss of a track and the flags that follow them have
run in the emulator only ([The observation chain](#the-observation-chain)).

What runs where:

- **Where a dump is served** (the link task, or the bare loop's pass): each dump of a
  slot gives the chain the next dump of the slot's track, through the decode's step and
  the observations' part of a dump. A dump the link lost is given as lost, and a commit
  that was not shown in time is told.
- **At a strobe**: the measurement period is a hundred code periods, so the core's own
  strobes come at the session's rate, and the real sets are read as without the chain.
  The program asks for the set every 5 ms, from one asking to the next (under the kernel
  the traffic's task sleeps to the tick after the due time), so that a set is in hand
  within the dumps the chain keeps a slot's state for. A second prints the first eight
  sets it read, and those are the ones the checker compares with the model; the others
  are counted in the second's `T` line (`unprinted`), and the checker prints both counts.
  At ten strobes a second about two sets in ten are read and not compared. A set of the excerpt goes into the chain
  at a strobe that finds every slot at the dump that was under way at that set (a slot
  that is there takes no more dumps of its track until then), so no record depends on
  the periods of the board's slots.
- **Between passes** (a task of its own below the link's and the traffic's, or the bare
  loop between two passes): the blocks into the store, the set's epoch, its fix, and
  every record of the log into the console's queue.
- **The console**: a text line is queued whole and never dropped; a record is queued
  whole or, when the queue has no room for it, dropped and counted. Text that finds no
  room waits for the port where it is written. Under the kernel that is the task that
  prints. In the bare loop it would be between two dumps, so on the board the chain
  runs under the kernel: a program built with `OBS=1` and `KERNEL=0` is the form the
  host simulation runs, and on the board it prints `REFUSED KERNEL 0x00000000` once a
  second and serves nothing.

A chain that cannot start refuses the setup, with no record queued: `REFUSED OBS_SLOTS`
with the program's count of slots when the excerpt has more (a slot without dumps would
keep every set waiting), `REFUSED OBS_INIT` when the core refuses the excerpt's sample
rate or interval, `REFUSED OBS_SLOT` with the slot whose start it refuses. A set of the
excerpt that the core refuses ends the run with `SET_FAILED` and the set's number. No
excerpt the generator makes from a session of record meets any of them, and a run that
ends so has no verdict.

At the excerpt's end the chain is set up anew and the excerpt starts over, as the log
does with a new header. Each second the program prints three lines, each beginning with
the second's number: an `O` line (then, since the setup: the dumps given to the chain,
the sets, the epochs, the fixes, the records queued and dropped, the excerpt's restarts,
the lost dumps told, and the results given with a late commit's flag: two commits of a
slot that are late before one of its dumps count once), an `OT` line
(for the decode's step, the observations' part of a dump, a set's work through its epoch
and a fix: the timer counts spent, the calls and the longest call; a set that gives no
epoch is not timed, and one that gives one is timed with the event records queued before
it) and an `OS` line, which is of
the core's own latch sets, the ones the program reads at the strobes: how many came in
the second and how late, as the sum, the least and the most. A set's lateness is counted
in dumps: how many dumps past the one that was under way at the strobe a slot had been
handed when the set was in hand, in the slot where that is most (below zero while
every slot's dump of the strobe is still to come). The chain forms a set's epoch from
each slot's state before that dump's result, with the result's Doppler and C/N0, and
keeps the state before each of a slot's last sixteen results, so a set that is sixteen
dumps late or more would give no epoch.

`tools/check_obs.py CONSOLE --log build/session_<hz>.olog` holds the records of a console
capture to the model's log, around again each time the excerpt starts over, by the rule
of the emulator's test: equal in every integer, flag and cause and in every pseudorange
and phase bit, the Doppler and the C/N0 within a millionth, a fix within a millimeter
(3 mm for a clock, 1 mm/s for the velocity and the drift). Records may be missing only
when the program's own count says it dropped some, and among the records it had queued
at that count no more of them than it says.

| Verdict              | Exit | Meaning |
| -------------------- | ---- | ------- |
| `EQUAL`              | 0    | every record of the run is the log's, in the log's order, and the run went as far as the program's counts say; the line gives the number of records and how often the log began |
| `DIFFERS`            | 1    | a record is not the log's (the first one is named), a frame arrived damaged, records are missing that the program does not count as dropped, or the run fell short of the program's own counts |
| `NOTHING TO COMPARE` | 2    | no whole run in the capture, no record, no epoch among the records, a line with the program's counts that is torn, missing or twice in a second, or a checker that could not compare (the error is named) |

Records that are the log's as far as they go are not enough for `EQUAL`: a chain that
stops forming epochs leaves such a record. So the run is held to the `O` line of each
of its seconds as well. The chain was given dumps in every second (one that waits for a
set that does not come takes no more of them); the records begin the log
once more than the program counts the excerpt started over (as often as it counts, when
records were dropped); the capture holds the epochs the program counts, less the records
dropped; and at least one record is an epoch. When the chain was told of lost dumps or
late commits, the verdict's line says so after its counts: the records are then another
log's, whatever the comparison gave, and the service's verdict is the row's. One
difference is the replay's own: a set whose dump under way was lost is formed from the
next result, as a receiver forms it, but the excerpt holds the Doppler and the C/N0 of
the dump under way alone, and that cell carries zero for both.

The run is the one `check_service.py` judges, the first after the program's last banner
in the capture ([Service rows](#service-rows)); a reference that is not a log of the
model's is nothing to compare with either.

## Building and testing on a host

The tests need `make`, a C compiler with the runtime of its address and
undefined-behavior sanitizers, `arm-none-eabi-gcc` with its binutils, `qemu-system-arm`,
the three submodules, Icarus Verilog and the Python environment of the
[FPGA bench](../fpga/README.md#running-the-bench) (`pyrx` and `fpgamodel` with their
`dev` extras, which bring cocotb and `ruff`). `.venv` in the commands of this page is
that virtual environment, at the repository root. From the repository root:

```
git submodule update --init
PYRX_CAPTURES=… PYRX_REQUIRE_CAPTURES=1 .venv/bin/pytest firmware/tests
```

`PYRX_CAPTURES` names the directory that holds the two recordings, as for the `fpga`
tests: the playback programs are built with their samples. The loops' tests read the
streams of record from its `loops/record/`, and the service program with the loops is
built with excerpts of them; both take a stream only when its bytes have the digest the
repository lists for it. The chain's tests read the sessions of record and their logs
from `loops/record/sessions/` and `loops/record/logs/` and `pyrx`'s reference tracks from
`loops/frozen/`, by their digests as well, and the service program with the chain is
built with an excerpt of one session. Without the recordings, the streams, the sessions,
the cross compiler, the emulator, the submodules, `ruff` or a sanitizer runtime the tests
that need them skip, and with
`PYRX_REQUIRE_CAPTURES=1` they fail instead, so a gate run cannot pass by skipping. The run
takes about twenty-six minutes, most of them the co-simulation (`tests/test_cosim.py`) and
the builds for the board (`tests/test_target_builds.py`).

[`environment.txt`](environment.txt) is the record of the tools the tests' counts and the
measured rows of this page were taken with: the two compilers and their C libraries, the
emulator, the simulators, the FPGA tools and the Python packages, a version each.
`tools/environment.py` writes these lines for the machine it runs on, and
`tools/environment.py --check environment.txt` prints the ones that differ there and ends
with status 1 when one does: run it before a figure is measured again or held against one
of this page. The record is written again, by the tool, when the rows are.

The programs are built by `make` in `firmware/`, into `firmware/build/`. The build runs
the generators of `tools/`: `PYTHON` names an interpreter that has `pyrx` and `fpgamodel`
(`python3` when it is not given), and `PYRX_CAPTURES` the recordings' directory, as for
the tests. The service program serves its slots only with the settings of its rows
([Service rows](#service-rows)), and the one flashed here is row B4; built for the boot
clock it ends with `SETUP_FAILED`:

```
export PYRX_CAPTURES=…
make PYTHON=../.venv/bin/python        # every program, with the default options
# one program with options, built and flashed over the ST-LINK
make PYTHON=../.venv/bin/python flash-service KERNEL=1 QUAD=1 CLOCK=pll PRESCALER=7 SSHIFT=1 IOSPEED=0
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
| `PRESCALER`      | 14         | SCK is the OCTOSPI's clock over `PRESCALER` + 1: 4.27 MHz by default, 25 MHz with `CLOCK=pll PRESCALER=7`; no build checks it against the core's fabric clock, which bounds it ([SCK rate](../fpga/README.md#sck-rate)) |
| `SSHIFT`         | 0          | 1: read data is sampled half a clock late                                               |
| `IOSPEED`        | 1          | the data pins' `OSPEEDR` setting, 1 medium; the service rows take 0, the slowest        |
| `HEADER_ALT`     | 0          | 1: the header's count and check byte go out as two alternate bytes                      |
| `MOVER`          | `blocking` | `blocking` or `dma`                                                                     |
| `BAUD`           | 115200     | the console's rate in baud; the bench tools open the port at the `BAUD` of their environment; under the kernel the service program gives the port sixteen characters a tick of a millisecond, so no rate carries more than about 16,000 bytes a second there (the bare loop gives it sixteen at each of its turns) |
| `PILOT`          | `l5`       | the pilot signal of `playback_l5`, `l5` or `e5a`                                        |
| `KERNEL`         | 0          | `service`: 0 the bare loop, 1 under FreeRTOS                                            |
| `PERIOD_SAMPLES` | 37500      | `service`: the slots' code period in samples, a millisecond at a 37.5 MHz fabric clock  |
| `SECONDS`        | 60         | `service`: the run's length                                                             |
| `SET_READ`       | 0          | `service`: 1 reads a measurement set at each strobe                                     |
| `BULK`           | 0          | `service`: 1 writes a playback memory beside the service                                |
| `STANDIN`        | 1          | `service`: 0 leaves out the stand-in for a loop's arithmetic                            |
| `LOOPS`          | 0          | `service`: 1 runs the core's tracking loops in the stand-in's place                     |
| `EXCERPT_DUMPS`  | 6900       | `service` with `LOOPS=1`: the dumps of each excerpt the loops run on (1000 with `OBS=1`, when it is not given) |
| `OBS`            | 0          | `service` with `LOOPS=1 SET_READ=1`: 1 runs the core's observation chain on a recorded session; on the board with `KERNEL=1` (with `KERNEL=0` the program refuses) |
| `OBS_HZ`         | 10         | `service` with `OBS=1`: observations a second, 1, 2, 5 or 10                            |

Both clocks come from the microcontroller's own 64 MHz oscillator, and the rates named on
this page are its nominal ones. With `hsi` the core, the AHB bus and the timers run at
64 MHz and the APB buses, the console's port on one of them, at 32 MHz: at the regulator's
scale after reset an APB clock with a peripheral on it may be 42.5 MHz at most. With `pll`
both PLLs take 2.667 MHz (64 MHz / 24) and the regulator is at its highest scale, where
520 MHz is the data sheet's limit for the core. The oscillator is between 63.7 and
64.3 MHz at 30 °C, 1 % further to either side from -20 to 105 °C and 0.03 % further up
over the supply, so on a part whose
oscillator is fast the core runs over that limit: up to 522.4 MHz at 30 °C and 527.8 MHz
hot, with the OCTOSPI's clock at up to 203.0 MHz and a 25 MHz SCK at up to 25.4 MHz. The
vendor's clock example for this board reaches 520 MHz from the same oscillator. Every
other rate of both trees stays inside its limit over that tolerance:
`tests/test_clock_tree.py` counts them from the numbers `board.c` writes and holds them to
the data sheet's and the reference manual's tables. A program whose clock setup does not
come about prints `CLOCK_FAILED` and the number of the step, at the console's rate, and
does nothing else.

What the tests cover:

- **The link code on the host.** `link/` is built as a shared library and driven from
  Python through a scripted transport, one test file per layer (`test_frames.py`,
  `test_read.py`, `test_write.py`, `test_counters.py`, `test_check_writes.py`,
  `test_session.py`, `test_slot.py`, `test_dump.py`, `test_set_read.py`, `test_pass.py`,
  `test_in_time.py`, `test_ratio.py`). `test_sanitized.py` runs them once more with the
  library built under the address and undefined-behavior sanitizers, and the service's
  host program with it, and a third time on the library as a program for the processor
  has it, with `-O2` and without the debug build's check (`make host-lib-release`); each
  of these runs must pass exactly the tests it selects. `link/fpga_regs.h` is
  generated from the model's register map, and `test_regs_header.py` compares it;
  `test_mirrors.py` holds the structures the tests write in Python to the C ones, every
  field's offset and size.
- **The loops' core.** The table [above](#the-tracking-loops-core).
- **The observation chain.** The table [above](#the-observation-chain); `test_log2rinex.py`
  for the log's converter.
- **The console.** `test_console.py` runs the queue of text and records
  (`targets/nucleo-h723zg/console.c`, which knows no register) on a port that takes bytes
  at a set pace, with a second context that hands in records and sends wherever the
  queue's lock is free.
- **The target builds.** `test_target_builds.py` builds every program on one lane and on
  four, with the PLL's clock and with the DMA mover; one program with each other option
  of the lanes and of the run (`HEADER_ALT`, `SSHIFT`, `IOSPEED`, `PILOT`, `SECONDS`,
  `STANDIN`, `BAUD`); the service program bare and under the kernel, there with and
  without the sets and the bulk writes, with the loops in each shell and with the chain
  at each rate; and the service with one bench row's options in full. It does not build
  every combination.
  `test_sources.py` and `test_third_party.py` check what the sources and the build must and
  must not carry: which layer a file may include, that a program names no device, and
  that each submodule's checkout is its pinned commit with no file changed.
- **The board's files.** Nothing runs them off the board, so they are held by what can be
  counted or run without a register: `test_clock_tree.py` counts the two clock trees from
  the numbers `board.c` writes, `test_ospi.py` runs the OCTOSPI mover's arithmetic and
  holds the mover's uses of it by their text, and `test_capture.py` runs the read of the
  dump line's captured rise on a model of the interrupt's latch, with a rise at every
  place in it.
- **The tools.** `test_tools.py` runs the console checkers on consoles written there, one
  that passes and the ways a console must not pass, and the row scripts against stand-ins
  for the board. `test_bench_programs.py` builds the board-test programs for the host
  with the link's calls stood in for (`tests/host/bench_host.c`) and reads what each
  prints of a call that failed.
- **This page and the sources' form.** `test_readme.py` holds this page to the tree: the
  files it names, the variable table, the examples of `make` (each passes the Makefile's
  checks, and the one that is flashed is a row that held), the pins, the wires and the
  links; every test file is named on it. `test_package.py` runs `ruff` over `firmware/`.
- **The co-simulation.** `test_cosim.py` builds the programs for the host under the
  sanitizers, with
  `tests/cosim/board_cosim.c` in place of the board, and runs them against the RTL of the
  core behind its SPI slave: every frame is byte for byte what the register layer hands
  the OCTOSPI and is clocked through the slave's pins. The playback programs
  are judged by the checkers that read the console on the bench. The damaged-frame
  program judges itself and prints `corrupt: PASS`: the test reads that line, and on the
  bench a person does (row 5), no checker. The service
  program runs with the simulation's time as its clock: on four lanes and on one its dumps
  equal the model's one by one, and its commits are judged in time or not against the
  simulated core's own periods. Further cases hold a commit back past its dump (the slot is
  marked at that dump), stop the edges on the event input (no slot is programmed), damage
  an acknowledgment, a step pair and a code load (the first two are found and sent again,
  the last ends the run), read measurement sets and write a playback memory beside the
  service, program a slot while the others are served, offer an image of one channel
  (refused before any write to a slot), run the loops on three slots through an
  excerpt's end, and run the observation chain on two of them through its excerpt's end
  (cut after one latch set there: no epoch is reached beside the simulated core).

What the co-simulation does not cover: nothing of the board runs in it. The clock tree, the
OCTOSPI with either mover, the timer capture, the console and the FreeRTOS shell are compiled
and linked for the target and checked by tests that read the sources and the linked
symbols, and are executed only on the boards ([The board test](#the-board-test)). Simulated
time is exact and the program takes none of it between frames, so how long a pass takes on
the processor is not measured there either.

## The board test

Run the commands of this section from `firmware/`. They need the ten-channel image of the
[EVN target](../fpga/targets/evn/README.md#build-and-load) (`./build.sh 10` there makes
`build/n10/`; `EVN_BUILD` names another directory of images), `openFPGALoader` and
`STM32_Programmer_CLI` on the path, `PYRX_CAPTURES` as for the tests (the playback
programs, the loops' excerpts and the chain's session are built from the recordings), and
`PYTHON`, an interpreter that has `pyrx`, `fpgamodel` and `pyserial` (`python3` when it
is not set). Neither package asks for `pyserial`: `pip install pyserial` brings it.

Load an image of the core into the EVN and record which one it is, then run rows; each row
script builds the program with the row's options, flashes it and judges its console
against the model. The console is found as the one ST-LINK on the host; with none or
several the tools stop and ask for `PORT`. The first row of a code period takes minutes
longer than its run: the checker computes the model's dumps for the period and keeps them
in `build/service_cache`.

```
tools/load.sh n10        # checks the image's hash against its report, loads it, records it
```

### Wiring

Ten wires between the EVN's header JP5 and the Nucleo's CN10, eight signals and two
grounds. Read the
[EVN's wiring section](../fpga/targets/evn/README.md#wiring-to-the-nucleo) before the first
wire: it has what must hold first (a header soldered on JP5 and its orientation told from
the ground pins, J33 on 1-2, JP3 and JP4 open so that no pin of JP5 carries a supply), the
balls, each signal's direction, the rules (two ground wires, the data pins at medium speed
for the link rows and at their slowest for the service, no supply wire) and what they come
from.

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
environment, and each of them that is not the default is in the name of the row's log.
They exit 1 when a pass differs and 2 for a run that does not count: the console could
not be read, or no whole pass came in twenty seconds, or a pass was cut short by the
next one's first line (the board started again, or lines were lost), none of which
says how the link did. `matrix.sh LABEL` runs a row for each line on its standard
input, the last one also when no newline ends it, with `BENCH` naming the row script,
and keeps the logs under `build/LABEL/`; a row that does not count is not a row that
passed.

Every pass is held to the row and the image asked for. The programs print their make
options in each pass, and the session's lines name the image they met: a pass of a
program built with other options, or on an image with another channel count or
`BUILD_ID`, fails. The image asked for is the one `load.sh` loaded last, whose record
(`build/loaded-image`) has its channel count, its kind (`full`, or `ca` for one built
without the data code: six sums a dump where a full image has eight) and its `BUILD_ID`;
`CHANNELS`, `BUILD_ID` and `KIND` of the environment name another. `console.py` takes
the row's make options from the environment as make does, each with make's default.
It throws the first second it reads away, as `bench.sh` does before its passes: while
nobody reads, the ST-LINK keeps the first bytes the board sends, through a flash, and
gives them to the next reader first, so a reading would begin with lines of the
program that ran before.
The checkers read a pass strictly: a word is `0x` and eight digits, a value is named
once where it belongs, and a line that is none of the program's forms fails the pass it
is in, a cut line and a counter that lost a digit among them. In a saved log, a pass
that the next pass line cuts short is judged as it stands and fails. The identity
program counts the read frames that failed their check from before it opens its
session, so a failed read of the open fails the pass.

| Row | Command                                                                                   | A pass shows                                    |
| --- | ----------------------------------------------------------------------------------------- | ----------------------------------------------- |
| 1   | `make flash-id`, then `$PYTHON tools/console.py 60`                                       | every whole pass clean, `PASS`                  |
| 2   | the same with `HEADER_ALT=1` in the environment of both                                   | the same                                        |
| 3   | `tools/bench.sh` on one lane and four, `PRESCALER` 14, 3 and 2, and 1 with `SSHIFT` 1     | exit status 0                                   |
| 4   | `tools/bench_l5.sh` on the same rows (an image with two sample inputs and the data code)  | exit status 0                                   |
| 5   | `make flash-corrupt` on one lane and with `QUAD=1`, `PRESCALER` 14 and 2, then `$PYTHON tools/readcon.py 10 FILE` | `corrupt: PASS` in every pass, each under the options line of the row |

Row 3 as lines for `matrix.sh` (row 4 with `BENCH=tools/bench_l5.sh`), and two rows of the
two-band playback at 25 MHz on the PLL with the DMA mover:

```
printf '0 14 0\n0 3 0\n0 2 0\n0 1 1\n1 14 0\n1 3 0\n1 2 0\n1 1 1\n' | tools/matrix.sh n10-link
printf '1 7 0\n1 7 1\n' | CLOCK=pll MOVER=dma BENCH=tools/bench_l5.sh tools/matrix.sh n10-pll-dma
```

### Service rows

`service_row.sh ROW [VAR=value ...]` builds and flashes `service` with the row's variables
(those of [the table of make's variables](#building-and-testing-on-a-host) but `PILOT` and
`EXCERPT_DUMPS`, which the script refuses; each left out has its default), begins the
record of its console, starts the program again, records for the run's seconds and ten
more from the banner the program prints at its start, and judges the record with
`check_service.py`,
which replays the run through the model and compares, for each slot and second, the
CRC-32 the program prints over all the slot's dumps so far with the same CRC over the
model's. It prints one line, the row, its variables and
the verdict, and exits 0, 1 or 2:

| Verdict             | Exit | Meaning                                                                                     |
| ------------------- | ---- | ------------------------------------------------------------------------------------------- |
| `HOLDS`             | 0    | every slot's dumps are the model's in every second and nothing went wrong: every commit shown in time, no dump lost, no second without a dump of a slot, the link's counters and the failed reads at zero, no failed request, and with `SET_READ=1` a measurement set in every second, each latch the model's in the sets the program printed (eight a second at most; the checker's line before the verdict counts them and those read and not printed) |
| `DOES NOT HOLD`     | 1    | something of that went wrong, or a run after the judged one lost its session, and the reasons follow; a slot that was marked is compared through its mark and left out from there on |
| `UNMARKED MISMATCH` | 2    | a slot's dumps or latches differ from the model's with no mark before: the service returned wrong data without knowing |
| `NO VERDICT`        | 2    | the record is not one whole run of the row asked for, a record of the log in the run arrived damaged, the checker could not judge (the error is named), or the row could not be built, flashed or recorded |

A mark is the program's own: the dump after which a commit was not shown to be in time, or
the last one before a dump was lost.

The run judged is the first one after the last banner in the record, which is the run
the row's restart began: what an earlier program sent comes before that banner. A record
without the banner, or whose first run after it ended in a failure (`SETUP_FAILED`,
`RATIO_FAILED`, `OPEN_FAILED` and the like) or without its `END` line, gets no verdict,
with the line the run ended on. A setup the core does not take is refused before a slot
is programmed: `REFUSED WRITE` with the status of the level write that failed, or
`REFUSED INPUT_FMT` with the format the core holds in place of the one written, which
the setup reads back (with another format the pilot slots would run on samples read as
real, and no mark would say so). The failed reads a run prints are its own, the reads of
its open among them (a read that fails after a run's last printed second is counted
with the next run's): the link's count runs on from run to run. A run that the session's
end cut (the core was reset or
loaded anew under it) ends with `SESSION_OVER` and the session's number; such a run
anywhere after the judged one makes the row not hold, and so does a `FAULT` or a
`KERNEL_FAILED` line anywhere after the judged run's `END`. A fault of the processor is
such a line, in every program: `FAULT` and six words (the address of the instruction that faulted, the return
address it had, the fault status registers CFSR and HFSR, the fault addresses MMFAR and
BFAR), once a second. Under the kernel the run's last second prints an `H` line before
`END`: the least the stacks of the link's, the traffic's, the chain's and the report's
task have had free since the program began, in words (0 for a task the build does not
have); the checker reads it and judges nothing by it. Any other run in the record that ended, whole or in a
failure, is named in a line before the verdict and is not judged.

A damaged record of the log takes the lines up to the next whole record with it, so a
run with one in it gets no verdict, with the record's place in the capture: what is left
can hold fewer latch lines than the program printed, each of them right. Counts and
latches are held to what the run's seconds can hold at 50 MHz of sample clock before the
model is replayed to them, so one wrong digit in a count ends in no verdict and not in a
replay without end. The model's streams are kept in `build/service_cache` under the
slot's parameters and a digest of the model's sources: a changed model replays.

A row with `LOOPS=1` is built without the stand-in and judged with the loops' lines as
well. The program's `SERVICE` line says whether the loops are in it, and the length of an
excerpt. With them it prints
an `X` line a second (the time in the loops' updates and in the longest one, the updates,
and since the setup the updates whose words were compared, those that differed, the
excerpts started over and the most windows without power a loop gave; then what the loops
were told, lost dumps and late commits) and a `W` line for a slot's first update whose
words were not its excerpt's. Such a row holds only when no word differed and every dump
handed out went to a loop, each compared while no dump was lost. After a lost dump the
slot's comparison rests until its excerpt starts over (but for a loop whose start was
refused, which has no words to compare and differs at every dump), so the checker computes from each
slot's lost dumps, second by second, the fewest updates that can have been compared (all
but those from the first update of a second with a lost dump to the end of the excerpt
that second ends in), and a record that counts fewer gets no verdict.

A row with `OBS=1` (and `OBS_HZ`) runs the observation chain as well
([In the service program](#in-the-service-program)). After the service's verdict the row
script holds the records of the same console to the model's log with `check_obs.py`,
prints that verdict behind the first (`HOLDS; records EQUAL`) and exits with the worse
status of the two.

The service needs the ten-channel image and the edges
on the event input (without them it programs no slot), and two settings beside them:

- **`CLOCK=pll`.** At the 64 MHz the microcontroller boots with, the service of one dump
  takes about 0.3 ms, and ten slots at the default period cannot be served: the first
  slots' dumps leave the next slot's programming no room, and after five seconds the
  program ends the run with a `SETUP_FAILED` line that names the slot it had come to. The
  row has no verdict. `make flash-service` with nothing else on its line builds for that
  clock, and prints that line.
- **`IOSPEED=0` on four lanes.** With the data pins at medium speed or faster their edges
  couple into the event wire: the core stamped 260 to 553 edges a second where the program
  makes ten, and the clock ratio measured from them was twice the true one. The rated
  ratio the program gives refuses such a measurement; the rows keep the edges away.
  The setting is this bench's: the data sheet rates a pin at setting 0 for 12 MHz into
  30 or 50 pF and for 16 MHz into 10 pF, with edges of up to 13.3 ns into 30 pF, and a
  lane at 25 Mbit/s carries 12.5 MHz. The rows held at it on these wires, at the edge of
  the table and with no margin of the document's; a board with the lanes laid out takes
  setting 1, rated for 60 MHz and more.

The rows, as a file for `matrix.sh`:

```
# Z: a code period four times the default, as the reference; then the default period
Z KERNEL=1 QUAD=1 CLOCK=pll PRESCALER=7 SSHIFT=1 IOSPEED=0 PERIOD_SAMPLES=150000
# A: the bare loop; B: under the kernel; C: with the DMA mover; each on one lane and four
A3 KERNEL=0 QUAD=0 CLOCK=pll PRESCALER=7 SSHIFT=1 IOSPEED=0
A4 KERNEL=0 QUAD=1 CLOCK=pll PRESCALER=7 SSHIFT=1 IOSPEED=0
B4 KERNEL=1 QUAD=1 CLOCK=pll PRESCALER=7 SSHIFT=1 IOSPEED=0
C4 KERNEL=1 QUAD=1 CLOCK=pll PRESCALER=7 SSHIFT=1 IOSPEED=0 MOVER=dma
# D: with the measurement sets; E: and with bulk writes; F: shorter periods; G: ten minutes
D KERNEL=1 QUAD=1 CLOCK=pll PRESCALER=7 SSHIFT=1 IOSPEED=0 MOVER=dma SET_READ=1
E KERNEL=1 QUAD=1 CLOCK=pll PRESCALER=7 SSHIFT=1 IOSPEED=0 MOVER=dma SET_READ=1 BULK=1
F1 KERNEL=1 QUAD=1 CLOCK=pll PRESCALER=7 SSHIFT=1 IOSPEED=0 MOVER=dma SET_READ=1 PERIOD_SAMPLES=30000
G KERNEL=1 QUAD=1 CLOCK=pll PRESCALER=7 SSHIFT=1 IOSPEED=0 MOVER=dma SET_READ=1 SECONDS=600
# O: the observation chain beside the loops, at 1, 5 and 10 observations a second
O1 KERNEL=1 QUAD=1 CLOCK=pll PRESCALER=7 SSHIFT=1 IOSPEED=0 MOVER=dma SET_READ=1 LOOPS=1 OBS=1 OBS_HZ=1 SECONDS=120
O5 KERNEL=1 QUAD=1 CLOCK=pll PRESCALER=7 SSHIFT=1 IOSPEED=0 MOVER=dma SET_READ=1 LOOPS=1 OBS=1 OBS_HZ=5 SECONDS=120
O10 KERNEL=1 QUAD=1 CLOCK=pll PRESCALER=7 SSHIFT=1 IOSPEED=0 MOVER=dma SET_READ=1 LOOPS=1 OBS=1 OBS_HZ=10 SECONDS=120
# the same with MOVER=blocking, and at 5 and 10 a second with BAUD=230400 as well;
# OG: ten minutes; OGs: at the shortest period the loops hold at
OG KERNEL=1 QUAD=1 CLOCK=pll PRESCALER=7 SSHIFT=1 IOSPEED=0 MOVER=dma SET_READ=1 LOOPS=1 OBS=1 OBS_HZ=10 SECONDS=600 BAUD=230400
OGs KERNEL=1 QUAD=1 CLOCK=pll PRESCALER=7 SSHIFT=1 IOSPEED=0 MOVER=dma SET_READ=1 LOOPS=1 OBS=1 OBS_HZ=10 SECONDS=600 PERIOD_SAMPLES=13000 BAUD=230400
```

```
BENCH=tools/service_row.sh tools/matrix.sh n10-service < rows.txt
```

Rows B and C take the link settings of row A (B3 and C3 are the rows on one lane); row F
goes on to shorter periods until a run no longer holds (the generator refuses a period
under 11,000 samples); rows D to G take the DMA mover, which did better in B and C, and
row D runs with `MOVER=blocking` as well. Row D0 is row D with `STANDIN=0`. The rows of
[With the tracking loops](#with-the-tracking-loops) are rows D to G with `LOOPS=1`.

### What a program prints when it cannot go on

A line of its own: a word, then numbers in hexadecimal. A status among them is the
link's (`link/link_transport.h`): 1 nobody answered (a read's closing byte), 2 a read's
CRC-16 was wrong, 3 a frame outlasted its bound, 4 a call refused before any frame, 5 a
dump whose head and tail disagree, 6 the last dump again, 7 a dump after lost ones, 8 a
counter or a sequence that moved, 9 the FPGA stopped answering, 10 its identity never
came, 11 a register did not read back as written, 12 a stepped request with frames to
go.

| Line | Printed by | After the word | What it says |
| --- | --- | --- | --- |
| `CLOCK_FAILED` | every program, in place of its banner, again and again | the step of the clock setup that did not come about | 1 the regulator's scale 0 was not ready; 2 the PLLs did not stop to be set, 3 did not lock; 4 the flash's wait states did not read back; 5 the switch to the PLL did not come and the boot clock runs; 6 nor did the way back, and which clock runs is not known |
| `OPEN_FAILED` | every program | the status | the session could not be opened: the FPGA is not configured, in reset or not wired (10), or its reset did not read back (11) |
| `READ_FAILED`, `WRITE_FAILED` | the identity, playback and damaged-frame programs | the register's address and the status | a read or a write at that address failed |
| `DUMP_FAILED` | the playback programs | the slot and the status | a take of one of that slot's dumps failed, its burst or its acknowledgment, and the status is of the first that did in the pass; the dump comes again at the next round |
| `RAW_FAILED` | the damaged-frame program | the frame's command byte and the status | a frame sent as its bytes could not be moved: the transfer failed, which is not the damage the program puts in |
| `RATIO_FAILED` | `service` | the number of the event last read | no two stamps of the event input came, or the ratio of the two clocks they give is not one the program can use; no slot is programmed |
| `SLOT_FAILED` | `service` | the slot and the status | the slot's programming failed |
| `SETUP_FAILED` | `service` | where the setup was (1: programming a slot) and the slot it had come to | the setup did not end in its five seconds: the dumps of the slots that run leave the next slot's programming no room (the boot clock), or the link gives the requests no answer |
| `SET_FAILED` | `service` with `OBS=1` | the number of the excerpt's set | the chain's core refused that set; the run is cut |
| `KERNEL_FAILED` | `service` under the kernel, again and again | `stack` and a task's name, `assert`, or `chain` | a task's stack overflowed; an assertion of the kernel failed; the chain's task had not ended a set's work a second into the next run's setup |
| `REFUSED` | `service` | a name and a value | the setup is refused before a slot is programmed. `N_CHANNELS`, `N_SUMS`, `N_INPUTS`, `CODE_LEN_MAX`: the image's count of channels, of sums a channel, of inputs or its longest code is not what the program needs, and the value is the image's. `WRITE`, `INPUT_FMT`: [Service rows](#service-rows). `OBS_SLOTS`, `OBS_INIT`, `OBS_SLOT`, `KERNEL`: [In the service program](#in-the-service-program) |
| `SESSION_OVER` | `service` | the session's number | the FPGA stopped answering during the run: it was reset or loaded anew |
| `FAULT` | every program, once a second | six words | a fault of the processor ([Service rows](#service-rows)) |

### Measured times

The service rows as they ran on the two boards. The EVN held the ten-channel image, and its
fabric clock ran at 38.3 MHz as the microcontroller's timer counts it (the timer's clock
comes from the microcontroller's internal oscillator, not from a crystal), so the default
period of 37,500 samples was 0.98 ms and a slot returned 1,022 dumps a second. The image is the one whose `BUILD_ID` is `0x1B859A70`,
which every console of these rows prints: the RTL of commit `6b9d47c` (the id's digits
are of the commit the image was built from, which has the same `fpga/rtl`), built from
placement seed 1 with Yosys 0.71+218 and nextpnr 0.11.1-147-g4a262a28, earlier than the
versions of [`environment.txt`](environment.txt), which are those of the programs for the
processor; the bitstream's SHA-256 begins `19e877d6c666`. Every row had `CLOCK=pll` (the core at 520 MHz with
both caches on, the timer at 260 MHz), SCK at 25 MHz with read data sampled half a clock
late, the data pins at their slowest, ten slots and the stand-in for a loop's arithmetic,
and ran for 60 s, row G for 600.

The three sections are three runs of the bench, each on the program of its time: this one
on the link service alone, [With the tracking loops](#with-the-tracking-loops) on the
service with the loops' core, [With the observation chain](#with-the-observation-chain) on
the service with the loops and the chain, which are the latest rows. For ten slots at a
dump a millisecond with the loops and the chain, read row OG there; for the shortest
period, row F5 of the loops' tables holds and row OGs, the same period with the chain,
does not.

The rows of the first two were run again on the program of the latest rows, and each has
the verdict it has in its table. In the rows that hold the link's share is within 0.6 % of
the processor of its figure there, and the loops take 2.68 to 2.76 us an update at the
default period where their table has 2.53, and 2.74 to 2.82 % of the processor for 2.59 %.
The rows that do not hold are further from holding. At 11,000 samples row F6 lost 316
dumps with the stand-in and 17,951 with the loops, where the bullets below have none and
50. On the boot clock at 150,000 samples the least time from a dump's evidence to its
commit's end is 0.33 ms, for 0.31 and 0.30 ms in the rows of the bullet below; the link's
share reads 80 % and 79 % for their 77 % and 74 %, and commits were marked in every
second, 328 and 332 of them, and 51 and 60 dumps lost, where those rows were marked in the
first seconds only and lost none. The row on one lane is at its limit, and a small change
of the program decides which of the two it is: of seventeen earlier programs of this
repository run again for it on the same boards, four were marked in the first seconds only
and nine in every second, and twice one of the four was a single change away from one of
the nine on either side. The blocking mover, run at 13,000 and 11,000 samples as well,
holds at both with the stand-in, at 79 % and 90 % of the processor, and at 11,000 samples
with the loops, at 94 %, where the DMA mover holds at the first and not at the second
(11,000 samples is the shortest period the build takes for the pilots' 10,230 chips).

| Row | Shell  | Mover    | Lanes | Period, samples | Beside the dumps            | Verdict       | Dumps     | Latency, us: median, 99 %, longest | Link's share |
| --- | ------ | -------- | ----- | --------------- | --------------------------- | ------------- | --------- | ---------------------------------- | ------------ |
| Z   | kernel | blocking | 4     | 150,000         |                             | holds         | 153,365   | 27, 78, 1,023                      | 9.4 %        |
| A3  | bare   | blocking | 1     | 37,500          |                             | holds         | 613,374   | 47, 215, 259                       | 44.7 %       |
| A4  | bare   | blocking | 4     | 37,500          |                             | holds         | 613,319   | 31, 86, 160                        | 28.4 %       |
| B3  | kernel | blocking | 1     | 37,500          |                             | holds         | 613,488   | 43, 215, 378                       | 48.3 %       |
| B4  | kernel | blocking | 4     | 37,500          |                             | holds         | 613,491   | 27, 90, 438                        | 32.2 %       |
| C3  | kernel | DMA      | 1     | 37,500          |                             | holds         | 613,614   | 47, 223, 406                       | 23.7 %       |
| C4  | kernel | DMA      | 4     | 37,500          |                             | holds         | 613,535   | 31, 121, 385                       | 25.1 %       |
| D   | kernel | DMA      | 4     | 37,500          | measurement sets            | holds         | 613,340   | 31, 121, 402                       | 25.2 %       |
| E   | kernel | DMA      | 4     | 37,500          | sets and bulk writes        | holds         | 613,308   | 31, 223, 381                       | 27.3 %       |
| D0  | kernel | DMA      | 4     | 37,500          | sets, no stand-in           | holds         | 613,178   | 31, 129, 413                       | 24.6 %       |
| F1  | kernel | DMA      | 4     | 30,000          | sets                        | holds         | 766,653   | 31, 156, 377                       | 30.5 %       |
| F2  | kernel | DMA      | 4     | 25,000          | sets                        | holds         | 919,828   | 31, 156, 309                       | 35.5 %       |
| F3  | kernel | DMA      | 4     | 20,000          | sets                        | holds         | 1,149,619 | 59, 156, 201                       | 42.3 %       |
| F4  | kernel | DMA      | 4     | 16,000          | sets                        | holds         | 1,437,221 | 62, 156, 227                       | 49.9 %       |
| F5  | kernel | DMA      | 4     | 13,000          | sets                        | holds         | 1,768,314 | 78, 180, 252                       | 57.0 %       |
| F6  | kernel | DMA      | 4     | 11,000          | sets                        | does not hold | 2,090,083 | 86, 180, 335                       | 61.4 %       |
| G   | kernel | DMA      | 4     | 37,500          | sets, ten minutes           | holds         | 6,131,365 | 31, 121, 403                       | 25.2 %       |

A row holds when every dump of every slot is the model's, none was lost, every commit was
shown in time, no read failed its check and the link's counters stayed zero. The latency
runs from a dump's evidence to the end of the frame that commits its step pair: from the
captured rise of `DUMP_IRQ` under the kernel, where the link task wakes on it, and from a
read of `DUMP_PENDING` in the bare loop, which reads without a pause and takes no capture.
The program prints the median and the 99th percentile of each second's latencies, from a
histogram with bins of 3.9 us (the bin's upper edge; a bin counts to 65,535 and stays
there; the last bin holds every latency from 0.996 ms on, and a median or percentile
that falls in it is given as the second's longest), and the second's longest; the table
gives the median of the seconds' medians, the largest of their 99th percentiles and the
longest of the run. The link's share is the part of a second the link's owner was at work,
the run's mean, counted from where the run's seconds begin (the setup is no part of the
first). In the bare loop it is the time of the passes that took a dump or sent a frame of
a request. Under the kernel it is the link task's time, and an interrupt's time goes to
the task it interrupted: with the DMA mover the link task sleeps over a frame, the
interrupts that end the frame fall on the task that runs meanwhile, most often the idle
task, and their time is in no share. It has not been measured, so the two movers' shares
differ by more than the movers do. A second's lines hold what was gathered since the lines before them: when
the report comes late they hold more than a second, a report less than two seconds late
is followed by the next at once, and one later than that takes the number of the second
it ends in, so that the numbers between are missing from the console and the run gets no
verdict.

The rows above ran before three changes to the pass, the guard on the clock ratio and the
rule's margin (see the clock ratio below). Four rows with those changes, under the kernel
on four lanes, row D with each mover:

| Row | Mover    | Period, samples | Beside the dumps     | Verdict | Dumps     | Latency, us: median, 99 %, longest | Link's share |
| --- | -------- | --------------- | -------------------- | ------- | --------- | ---------------------------------- | ------------ |
| D   | DMA      | 37,500          | measurement sets     | holds   | 613,358   | 31, 121, 403                       | 25.3 %       |
| D   | blocking | 37,500          | measurement sets     | holds   | 613,270   | 27, 90, 436                        | 32.4 %       |
| E   | DMA      | 37,500          | sets and bulk writes | holds   | 613,320   | 31, 223, 367                       | 27.5 %       |
| F5  | DMA      | 13,000          | sets                 | holds   | 1,769,166 | 62, 180, 253                       | 57.6 %       |

- **Ten slots at a dump a millisecond hold** (rows A to E and G), on one lane and on four,
  in a bare loop and under the kernel, with either mover, with a measurement set read at
  each strobe (row D) and with a playback memory written beside it in frames of 64 words
  (row E: 56,121 requests done in the minute against 693 in row D; the difference is the
  blocks, an address or 256 words each). Row G is row D for ten minutes: 6.1 million
  dumps, each the model's.
- **The reserve.** The service holds down to a period of 13,000 samples, 2.9 times the
  default dump rate, on 57 % of the processor. At 11,000 samples it does not: 13 commits
  on five slots were not shown in time and three services began past their deadline; no
  dump was lost and none was wrong, and each of the five slots returned the model's dumps
  up to its mark. In no row of this run did the service return a dump that was wrong
  without a mark before it.
- **One dump's service**, read once over the debug port out of the running program of
  row G: the burst, the acknowledgment and the step pair, three frames, had taken 25 us at
  longest up to then, and the longest frame of a request 31 us. The stand-in's arithmetic
  is 0.6 % of the processor (row D against D0). The two CRCs are computed in software, a
  table lookup a byte; their time is in every figure here and was not measured apart, and
  the processor's CRC unit is not used.
- **The mover.** On four lanes under the kernel the DMA mover leaves the link task with
  25.1 % of the processor where the blocking mover takes 32.2 %, and on one lane 23.7 %
  against 48.3 %, with the same record of commits; its latency is a little longer (a
  median of 31 us against 27 us). The service rows from D on use it, and row D holds
  with the blocking mover too. `MOVER` defaults to `blocking`, the mover without an
  interrupt in its path; the link rows pass with either.
- **What the DMA mover showed** on the way (probe builds, the peripheral's registers read
  over the debug port): a channel enabled while the OCTOSPI is still in write mode moves
  bytes out of an empty FIFO before the read begins, so the read mode is set first; the
  handler's interrupt enable shares a register with the main code's enable of the
  request, so that update is made with interrupts masked; a read's last bytes below the
  FIFO threshold are moved; the peripheral's transfer-complete flag is set at the wire's
  end with bytes still in the FIFO, so a frame ends at the channel's end and then that
  flag; and after a write that timed out the next frames were clean. A read that times
  out was not produced, and no frame in any row reached the slave with a clock edge too
  many; whether the FIFO ever stalled in those rows is not shown.
- **The boot clock cannot serve ten slots.** At 64 MHz, in a bare loop at a period of
  150,000 samples (2,556 dumps a second over the ten slots), the link's share was 77 % on
  one lane and 74 % on four, about 0.3 ms of the processor for each dump, and commits were
  marked in the first seconds. At the default period the slots' programming does not
  finish: every deadline is past, a request never has room, and the run ends with
  `SETUP_FAILED` with two to four of the ten slots programmed, in the bare loop and under
  the kernel, on one lane and on four.
- **The clock ratio.** The ratio wanders, and both clocks are internal oscillators, the
  FPGA's and the microcontroller's: the ratio measured over one second
  differed from the next second's by up to 423 parts per million, and over ten minutes it
  ranged over 995. The rule's margin for the ratio's error is 2,000 parts per million of
  the time allowed, 2 us at the default period. The rows of the first table ran with a
  margin of 50 and a guard of one part in 8192 between a measurement and the one before,
  which a third of the seconds missed, so that the ratio in use was up to 7 s old; in
  those rows no commit at the default period finished later than 0.44 ms after its
  evidence, of the 0.98 ms allowed.
- **The dump line.** With the wire off the capture input, row D's build took no capture in
  ten seconds and marked its commits (the kernel then wakes on its tick alone, a
  millisecond, which is longer than the period), and lost dumps, each counted; nothing was
  wrong without a mark. The input has a pull-down, so a line that is not wired reads low
  and has no edges. A slot left unserved, whose dump
  holds the line high for good, leaves the served slots without captures: under the
  kernel they are served on the tick and their commits marked, and the run goes to its
  end.
- **The link's limits** are `LINK_CONFIG_DEFAULT`'s, unchanged by the runs: nothing
  measured asks for another. A read frame is sent at most 4 times: in the rows above no
  read failed its check, among more than 17 million dump bursts. A frame may take 1 ms and
  20 us a word: the longest frame the programs send, 256 words on one lane at 4.27 MHz,
  is 1.93 ms on the wire against 6.12 ms, and no frame timed out. A session ends after 8
  read frames in a row without an answer, and opening one waits 2 s: no read went
  unanswered. A torn dump is read again up to 3 times: none was torn in a row that holds.
  A measurement set whose sequence moved while it was read is read again up to 3 times:
  no set read failed, and how many were read again is not counted. The link counters are
  checked every
  millisecond, or at once when a slot has 4 commits not yet covered: no check found a
  count.

### With the tracking loops

The service rows again on the program that can be built with the loops' core: first with
the stand-in, then
built with `LOOPS=1`, a loop of the core on every slot in the stand-in's place, on its
excerpt of a stream of record (four slots GPS L1 C/A, three GPS L5, three Galileo E5a).
Both tables have the configuration of the rows above: the ten-channel image with its
fabric clock at 38.3 MHz, `CLOCK=pll` (the core at 520 MHz with both caches on, the timer
at 260 MHz), under the kernel, four lanes, SCK at 25 MHz with read data sampled half a
clock late, the data pins at their slowest, ten slots, 60 s a row and 600 for row G.

With the stand-in:

| Row | Mover    | Period, samples | Beside the dumps              | Verdict       | Dumps     | Latency, us: median, 99 %, longest | Link's share | Stand-in's share |
| --- | -------- | --------------- | ----------------------------- | ------------- | --------- | ---------------------------------- | ------------ | ---------------- |
| Z   | blocking | 150,000         |                               | holds         | 153,378   | 27, 78, 1,027                      | 9.5 %        | 0.17 %           |
| D   | DMA      | 37,500          | measurement sets              | holds         | 613,412   | 31, 121, 395                       | 25.3 %       | 0.68 %           |
| D   | blocking | 37,500          | measurement sets              | holds         | 613,315   | 27, 86, 447                        | 32.3 %       | 0.69 %           |
| D0  | DMA      | 37,500          | sets, no stand-in             | holds         | 613,304   | 31, 129, 398                       | 24.7 %       |                  |
| E   | DMA      | 37,500          | sets and bulk writes          | holds         | 613,557   | 31, 223, 378                       | 27.4 %       | 0.68 %           |
| F1  | DMA      | 30,000          | measurement sets              | holds         | 766,744   | 31, 121, 371                       | 30.5 %       | 0.85 %           |
| F2  | DMA      | 25,000          | measurement sets              | holds         | 920,439   | 31, 156, 348                       | 35.6 %       | 1.02 %           |
| F3  | DMA      | 20,000          | measurement sets              | holds         | 1,150,191 | 59, 156, 246                       | 42.5 %       | 1.27 %           |
| F4  | DMA      | 16,000          | measurement sets              | holds         | 1,438,000 | 62, 203, 285                       | 49.8 %       | 1.60 %           |
| F5  | DMA      | 13,000          | measurement sets              | holds         | 1,769,832 | 62, 180, 253                       | 57.6 %       | 1.96 %           |
| F6  | DMA      | 11,000          | measurement sets              | does not hold | 2,091,714 | 86, 226, 395                       | 61.4 %       | 2.32 %           |
| G   | DMA      | 37,500          | measurement sets, ten minutes | holds         | 6,134,721 | 31, 133, 415                       | 25.2 %       | 0.68 %           |

With the loops (`LOOPS=1`, no stand-in):

| Row | Mover    | Period, samples | Beside the dumps              | Verdict       | Dumps     | Latency, us: median, 99 %, longest | Link's share | Loops' share | Update, us: mean, longest | Updates compared | Differed |
| --- | -------- | --------------- | ----------------------------- | ------------- | --------- | ---------------------------------- | ------------ | ------------ | ------------------------- | ---------------- | -------- |
| D   | DMA      | 37,500          | measurement sets              | holds         | 613,597   | 35, 129, 399                       | 27.5 %       | 2.59 %       | 2.53, 11.9                | 613,597          | 0        |
| D   | blocking | 37,500          | measurement sets              | holds         | 613,445   | 27, 117, 418                       | 34.7 %       | 2.59 %       | 2.53, 11.8                | 613,445          | 0        |
| E   | DMA      | 37,500          | sets and bulk writes          | holds         | 613,414   | 35, 234, 379                       | 29.7 %       | 2.59 %       | 2.53, 11.8                | 613,414          | 0        |
| F1  | DMA      | 30,000          | measurement sets              | holds         | 766,711   | 35, 168, 368                       | 33.3 %       | 3.24 %       | 2.53, 11.9                | 766,711          | 0        |
| F2  | DMA      | 25,000          | measurement sets              | holds         | 920,163   | 35, 183, 308                       | 38.8 %       | 3.89 %       | 2.54, 12.2                | 920,163          | 0        |
| F3  | DMA      | 20,000          | measurement sets              | holds         | 1,149,987 | 66, 195, 250                       | 46.3 %       | 4.86 %       | 2.53, 11.9                | 1,149,987        | 0        |
| F4  | DMA      | 16,000          | measurement sets              | holds         | 1,437,743 | 66, 172, 234                       | 54.4 %       | 6.07 %       | 2.53, 11.9                | 1,437,743        | 0        |
| F5  | DMA      | 13,000          | measurement sets              | holds         | 1,769,527 | 90, 195, 288                       | 61.9 %       | 7.47 %       | 2.53, 11.9                | 1,769,527        | 0        |
| F6  | DMA      | 11,000          | measurement sets              | does not hold | 2,094,356 | 141, 250, 621                      | 64.6 %       | 8.79 %       | 2.52, 11.9                | 1,948,858        | 0        |
| G   | DMA      | 37,500          | measurement sets, ten minutes | holds         | 6,132,762 | 35, 133, 410                       | 27.4 %       | 2.59 %       | 2.53, 12.2                | 6,132,762        | 0        |

The link's share has the loops' or the stand-in's time in it. The loops' share is the part
of a second spent in `loop_update`, the run's mean, and an update's time is that call's
alone, between two reads of the timer: an interrupt that falls inside it is counted. The
updates compared are those whose step words were checked against the excerpt's.

- **No word differed on the processor.** No row printed a `W` line: 15,966,207 updates
  were compared with their excerpts' words, 6,132,762 of them in the ten minutes of row G,
  and each gave the words of the stream of record. An excerpt is 6,900 dumps, so at the
  default period a slot's loop was set up anew eight times a minute, 880 times over the
  ten slots in row G, and gave the stream's words from its first dump each time.
- **Every row run with both holds with the loops where it holds with the stand-in** (D
  with each mover, E, F1 to F5 and G). Ten loops at a dump a
  millisecond each leave row D with 27.5 % of the processor in the link's task where the
  stand-in leaves 25.3 % (34.7 % against 32.3 % with the blocking mover), and the service
  holds down to the same period of 13,000 samples, at 61.9 % against 57.6 %. At 11,000
  samples it holds with neither. With the loops every slot was marked in the first second
  and 50 dumps were lost, each counted and given to its loop as lost, after which a slot's
  comparison rests, and the late commits were told to the loops; no dump was wrong without
  a mark, and of the 1,948,858 updates
  compared none differed.
- **The loops' time.** At the default period, 10,227 updates a second over the ten slots,
  the loops take 2.59 % of the processor, 2.53 us an update, where the stand-in takes
  0.68 %, 0.67 us a dump. The share goes with the update rate, 7.47 % at row F5's 29,492
  updates a second, and the mean update is 2.52 to 2.54 us in every row. The longest update
  of a row took 11.8 to 12.2 us. The time by signal was not measured: a row's figures are
  one total over its ten slots.
- **The latency** from a dump's evidence to the end of its commit has a median of 35 us
  with the loops against 31 us (one bin of the histogram) with the DMA mover at the
  default period, and of 90 us against 62 us at 13,000 samples.
- **The Galileo E5a pilot.** `playback_l5` built with `PILOT=e5a`, a GPS L1 C/A channel on
  one sample input and a Galileo E5a pilot channel on the other, on the first and the last
  slot and with the two swapped, returned the model's sums in five passes of five at each
  of 16 settings: one lane and four at 4.27, 16 and 21.3 MHz and at 32 MHz sampled half a
  clock late, on the boot clock with the blocking mover, and one lane and four at 25 MHz
  on the PLL, sampled on time and half a clock late, with each mover.

### With the observation chain

The rows O as they ran on the two boards, with the image and the settings of the rows
above: the chain beside the ten loops at 1, 5 and 10 observations a second, with each
mover (`b` the blocking one), on a console at 115,200 baud and at 230,400 (the rows built
with `BAUD=230400`; give such a row a name of its own, as `O5-230`, since a row's files
are named by it), for 120 s each; row OG for ten minutes; row OGs for ten minutes at
13,000 samples a period, the shortest at which the loops alone hold with the DMA mover.

| Row  | Mover    | Observations a second | Console, baud | Period, samples | Seconds | Verdict       | Dumps      | Records sent | Records dropped | Records against the model's log | Latency, us: median, 99 %, longest | Link's share | Loops' share | Chain's share |
| ---- | -------- | --------------------- | ------------- | --------------- | ------- | ------------- | ---------- | ------------ | --------------- | ------------------------------- | ---------------------------------- | ------------ | ------------ | ------------- |
| O1   | DMA      | 1                     | 115,200       | 37,500          | 120     | holds         | 1,225,726  | 253          | 0               | equal                           | 39, 183, 588                       | 31.3 %       | 2.76 %       | 1.07 %        |
| O5   | DMA      | 5                     | 115,200       | 37,500          | 120     | holds         | 1,225,813  | 793          | 60              | equal                           | 39, 183, 646                       | 31.4 %       | 2.76 %       | 1.10 %        |
| O10  | DMA      | 10                    | 115,200       | 37,500          | 120     | holds         | 1,225,538  | 853          | 744             | equal                           | 39, 199, 601                       | 31.4 %       | 2.77 %       | 1.14 %        |
| O1b  | blocking | 1                     | 115,200       | 37,500          | 120     | holds         | 1,225,657  | 253          | 0               | equal                           | 31, 121, 713                       | 39.7 %       | 2.79 %       | 1.08 %        |
| O5b  | blocking | 5                     | 115,200       | 37,500          | 120     | holds         | 1,225,822  | 787          | 66              | equal                           | 31, 121, 643                       | 39.7 %       | 2.79 %       | 1.12 %        |
| O10b | blocking | 10                    | 115,200       | 37,500          | 120     | holds         | 1,225,977  | 862          | 735             | equal                           | 31, 121, 703                       | 39.7 %       | 2.80 %       | 1.16 %        |
| O5   | DMA      | 5                     | 230,400       | 37,500          | 120     | holds         | 1,225,908  | 853          | 0               | equal                           | 39, 195, 644                       | 31.3 %       | 2.76 %       | 1.10 %        |
| O10  | DMA      | 10                    | 230,400       | 37,500          | 120     | holds         | 1,226,024  | 1,597        | 0               | equal                           | 39, 183, 602                       | 31.4 %       | 2.76 %       | 1.15 %        |
| O5b  | blocking | 5                     | 230,400       | 37,500          | 120     | holds         | 1,225,877  | 853          | 0               | equal                           | 31, 133, 714                       | 39.7 %       | 2.79 %       | 1.12 %        |
| O10b | blocking | 10                    | 230,400       | 37,500          | 120     | holds         | 1,225,699  | 1,597        | 0               | equal                           | 31, 121, 577                       | 39.7 %       | 2.79 %       | 1.16 %        |
| OG   | DMA      | 10                    | 230,400       | 37,500          | 600     | holds         | 6,129,353  | 7,981        | 0               | equal                           | 39, 195, 792                       | 31.4 %       | 2.77 %       | 1.17 %        |
| OGs  | DMA      | 10                    | 230,400       | 13,000          | 600     | does not hold | 17,679,704 | 16,975       | 5,769           | equal                           | 105, 262, 1,496                    | 66.0 %       | 7.96 %       | 3.83 %        |

The records sent are those the console's queue took, and each of them reached the capture
whole; the records dropped are those the queue had no room for. The chain's share is the
part of the run spent in its four parts, timed as an update of a loop is:

| Row  | Console, baud | The decode's step, us: mean, longest | The rules on a dump, us: mean, longest | A set's epoch, us: mean, longest | A fix, us: mean, longest | Epochs |
| ---- | ------------- | ------------------------------------ | -------------------------------------- | -------------------------------- | ------------------------ | ------ |
| O1   | 115,200       | 0.68, 125.3                          | 0.70, 2.2                              | 80.75, 211.0                     | 47.12, 937.5             | 72     |
| O5   | 115,200       | 0.68, 125.0                          | 0.70, 2.2                              | 75.44, 277.4                     | 70.17, 901.0             | 372    |
| O10  | 115,200       | 0.68, 125.2                          | 0.70, 2.2                              | 75.82, 283.8                     | 68.09, 903.6             | 744    |
| O1b  | 115,200       | 0.71, 125.0                          | 0.70, 2.0                              | 82.94, 360.4                     | 43.73, 810.9             | 72     |
| O5b  | 115,200       | 0.71, 125.0                          | 0.70, 2.0                              | 73.71, 326.1                     | 74.02, 1,001.8           | 372    |
| O10b | 115,200       | 0.71, 125.4                          | 0.70, 2.0                              | 73.38, 354.1                     | 69.35, 1,027.9           | 744    |
| O5   | 230,400       | 0.68, 125.2                          | 0.70, 2.2                              | 75.61, 264.1                     | 70.50, 988.3             | 372    |
| O10  | 230,400       | 0.68, 125.2                          | 0.70, 2.2                              | 75.96, 276.5                     | 69.53, 908.0             | 744    |
| O5b  | 230,400       | 0.71, 125.0                          | 0.70, 2.0                              | 73.77, 332.5                     | 70.97, 1,023.9           | 372    |
| O10b | 230,400       | 0.71, 125.1                          | 0.70, 2.0                              | 71.49, 348.8                     | 66.49, 961.3             | 744    |
| OG   | 230,400       | 0.68, 125.5                          | 0.72, 2.1                              | 75.82, 296.3                     | 66.40, 956.0             | 3,720  |
| OGs  | 230,400       | 0.68, 125.3                          | 0.71, 2.2                              | 283.62, 332.4                    | 178.52, 2,196.6          | 10,602 |

The decode's step and the rules run where a dump is served, in the link's task; a set's
epoch and its fix run in the task below it, so their times have in them the dumps served
meanwhile.

| Row  | Console, baud | Records, bytes a second | Text, bytes a second | The line carries | Of it used | All tasks' share | Sets of the core's own | Dumps late: mean, least, most |
| ---- | ------------- | ----------------------- | -------------------- | ---------------- | ---------- | ---------------- | ---------------------- | ----------------------------- |
| O1   | 115,200       | 346                     | 9,622                | 11,520           | 86.5 %     | 31.9 %           | 1,225                  | 2.3, 0, 6                     |
| O5   | 115,200       | 1,481                   | 9,622                | 11,520           | 96.4 %     | 35.3 %           | 1,225                  | 2.3, 0, 6                     |
| O10  | 115,200       | 1,615                   | 9,622                | 11,520           | 97.5 %     | 53.4 %           | 1,225                  | 2.3, 0, 6                     |
| O1b  | 115,200       | 346                     | 9,622                | 11,520           | 86.5 %     | 40.1 %           | 1,225                  | 2.2, -1, 6                    |
| O5b  | 115,200       | 1,478                   | 9,622                | 11,520           | 96.4 %     | 42.9 %           | 1,225                  | 2.2, -1, 6                    |
| O10b | 115,200       | 1,620                   | 9,622                | 11,520           | 97.6 %     | 59.0 %           | 1,226                  | 2.2, -1, 6                    |
| O5   | 230,400       | 1,611                   | 9,622                | 23,040           | 48.8 %     | 31.9 %           | 1,226                  | 2.3, 0, 6                     |
| O10  | 230,400       | 3,180                   | 9,622                | 23,040           | 55.6 %     | 32.0 %           | 1,226                  | 2.4, 0, 6                     |
| O5b  | 230,400       | 1,611                   | 9,622                | 23,040           | 48.8 %     | 40.1 %           | 1,226                  | 2.4, -1, 6                    |
| O10b | 230,400       | 3,180                   | 9,622                | 23,040           | 55.6 %     | 40.2 %           | 1,225                  | 2.3, -1, 6                    |
| OG   | 230,400       | 3,179                   | 9,615                | 23,040           | 55.5 %     | 32.1 %           | 6,130                  | 2.3, 0, 6                     |
| OGs  | 230,400       | 6,611                   | 9,615                | 23,040           | 70.4 %     | 72.8 %           | 17,682                 | 8.1, 1, 19                    |

The records' bytes a second are the excerpt's mean and no steady rate: a round of the
excerpt forms no epoch until the receiver clock is set, so a 120 s row at 10 observations
a second formed 744 epochs, 6.2 a second, and sent 3,180 bytes of records a second. A
receiver that forms ten epochs a second of ten cells, each with a fix, writes 10 x (8 + 23
+ 10 x 38 + 8 + 87) = 5,060 bytes a second by the record sizes, and the records of its
navigation blocks beside them.

- **No record differed.** 33,657 records reached the captures, 7,981 of them in the ten
  minutes of row OG, and each was the model's record of the excerpt in the model's order,
  by the rule of [In the service program](#in-the-service-program). An excerpt is 30.2 s
  of ten tracks, so a 120 s row went through it four times and row OG 20 times. Records
  were missing only where the program counted them as dropped.
- **No word differed in the loops beside the chain.** 35,791,140 updates were compared
  with their excerpts' words in these rows (275,958 fewer than the rows' dumps, all of
  them row OGs': a lost dump is no update, and after one the slot's comparison rests until
  its excerpt starts over). Row D with the loops alone, built from the same sources, holds
  as before with each mover: 613,211 and 613,350 updates compared, the loops at 2.74 to
  2.82 % of the processor and 2.68 to 2.76 us an update (2.59 % and 2.53 us in the table
  above, whose loop had no check of a sum past the channel's limit). With the chain the
  loops' excerpts are 1,000 dumps and the loops take 2.76 to 2.80 %.
- **The chain's time.** At a dump a millisecond the chain takes 1.07 to 1.17 % of the
  processor at every rate, nearly all of it where the dumps are served: the decode's step
  0.68 to 0.71 us for each dump of an L1 slot, the rules 0.70 to 0.72 us for each dump of
  a slot. A set's epoch takes 71 to 83 us in the mean and 211 to 360 us at the longest of
  a row. Its fix takes 44 to 74 us in the mean over all epochs and 811 to 1,028 us at the
  longest: 800 of the 8,328 epochs gave a position, the excerpt having the data sets a
  position needs only in its last seconds.
- **The decode's longest step is 125 to 126 us**, the one that commits a slot's bit phase:
  it takes the 2,000 prompts kept of the window at once. The excerpt's five L1 tracks
  commit at the same dump, so one pass of the link's task can carry up to five such steps.
  At the default period each row's longest latency is of a second with that dump, 588 to
  792 us with the DMA mover and 577 to 714 us with the blocking one, of the 0.98 ms
  allowed; in the other seconds it is at most 471 us. No dump was lost in any row at the
  default period. Each further L1 slot that commits at the same dump adds a step: by that
  arithmetic, which no row has tried, the default period has room for one more with the
  DMA mover and for two more with the blocking one.
- **Row OGs does not hold.** At 13,000 samples a period is 0.34 ms, of which the link's
  task leaves 34 % in the mean, 115 us: one such step is longer than that, and the five
  together take 0.6 ms. Once in every round of the excerpt commits came late there and
  dumps were lost: in the ten minutes the chain was told of 815 lost dumps and was given
  652 results with a late commit's flag, and 4 dumps were torn and read again. Every slot
  was marked, so the row's dumps are judged through their first marks only. The records
  were still the model's, 16,975 of them: the chain is told of each lost dump and each
  late commit as the loops are, and these fell where the slots commit, 1.2 s into a round
  and long before a slot's first tag, where they change no record. A lost dump or a late
  commit after the tags changes a record, in the model as in the program, and the checker
  compares with the log of the excerpt without losses: in a row whose `O` lines count lost
  dumps or late commits, `DIFFERS` therefore does not show a defect. The loops alone held
  at this period (row F5 above).
- **The console.** The text lines are 9,622 bytes a second, of the 11,520 a line at
  115,200 baud carries. A row at 1 observation a second sent every record (253 in 120 s);
  at 5 a second 60 to 66 of the records were dropped and at 10 a second 735 to 744, the
  queue full and the report task waiting for the port: all tasks together took up to
  59.0 % of the processor in those rows. At 230,400 baud no record was dropped at 5 or at
  10 a second (853 and 1,597 in 120 s), and the tasks took 31.9 to 40.2 %. Row OGs goes
  through the excerpt 57 times in its ten minutes where row OG goes through it 20 times,
  and the text and the records it sent came to 16,226 bytes a second. That is about what
  the port is given, sixteen characters at a tick of a millisecond as a rule, at any rate
  above 160,000 baud (at 115,200 the line itself carries 11,520 bytes a second): 5,769 of
  the row's records were dropped.
- **A latch set in hand.** The program asks for the core's own set every 5 ms. At the
  default period the rows' 18,384 sets were in hand -1 to 6 dumps after the dump that was
  under way at their strobe (below zero: before every slot's dump of the strobe had been
  served), inside the sixteen dumps the chain keeps a slot's state for. Asked for every 50
  ms, as the program before this one asked, the sets of the same rows came up to 61 dumps
  late. In row OGs 5 ms is nearly fifteen periods, and its sets came 1 to 19 dumps late,
  past the sixteen in all but 173 of its 600 seconds: a receiver at that period has to ask
  oftener. No record of a row depends on it, the rows' sets being the excerpt's.

## Third-party sources

Three submodules under `third_party/`, each at a release tag and none of them changed:

| Directory         | Repository                                                                                    | Pin                            | License    | Used for                                             |
| ----------------- | --------------------------------------------------------------------------------------------- | ------------------------------ | ---------- | ---------------------------------------------------- |
| `cmsis-core`      | [STMicroelectronics/cmsis-core](https://github.com/STMicroelectronics/cmsis-core)             | `b7487de` (`v5.9.0_20250520`)  | Apache-2.0 | the Cortex-M7 core header                            |
| `cmsis-device-h7` | [STMicroelectronics/cmsis_device_h7](https://github.com/STMicroelectronics/cmsis_device_h7)   | `277b283` (`v1.10.8`)          | Apache-2.0 | the STM32H723 register header, startup and system files |
| `freertos-kernel` | [FreeRTOS/FreeRTOS-Kernel](https://github.com/FreeRTOS/FreeRTOS-Kernel)                       | `8959280` (`V11.3.3`)          | MIT        | the kernel and its `ARM_CM7/r0p1` port               |

The linker script, the empty `_init` that the device's startup file calls and the kernel's
configuration are this tree's own (`targets/nucleo-h723zg/h723zg.ld`, `crt.c`,
`FreeRTOSConfig.h`).
