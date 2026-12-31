# From a dump to an observation

The rules by which a tracked channel becomes a pseudorange, a carrier phase, a Doppler, a
C/N0 and two flag bits, in the order things happen. Every rule is stated in two forms:

- **From a recording** is what `pyrx` does. It holds the whole track of every channel
  before it forms an observation, so a rule can look both ways: a subframe decoded late
  dates the samples before it, and a window is judged with every sum in it. The function
  that holds the rule is named.
- **In a receiver that runs** is the form of the same rule when a decision cannot wait for
  what comes later and the state it needs must be bounded. It is held twice: in the
  model, `fpgamodel` ([Observations and a fix](../fpga/README.md#observations-and-a-fix)),
  and in C in the firmware's core
  ([The observation chain](../firmware/README.md#the-observation-chain)), which gives the
  model's answers. The model's functions are named first, the core's after them. The form
  says where its result is another than `pyrx`'s; the last section lists those places and
  names the class each makes when the two forms are compared on a recording.

Only rules are here. Why a threshold has its value, and what was measured on recordings,
is in [`pyrx/README.md`](../pyrx/README.md): [Observables](../pyrx/README.md#observables),
[L5 observations](../pyrx/README.md#l5-observations), [Galileo
observations](../pyrx/README.md#galileo-observations), [Navigation message
decode](../pyrx/README.md#navigation-message-decode) and [Tracking
loops](../pyrx/README.md#tracking-loops). The concepts are in the fundamentals series,
from [Reading the message](fundamentals/06-navigation-message.md) and [The
measurements](fundamentals/07-measurements.md).

Words used below:

- A **dump** is one channel's correlator sums over 1 ms of code: a code period of GPS L1
  C/A, GPS L5 and Galileo E5a, a quarter of Galileo E1's. `pyrx` calls it a tracking epoch
  and numbers a channel's dumps from 0; dump numbers on this page are `pyrx`'s. The
  running receiver has two more counts: the loop's `epoch` counts a channel's dumps from 1
  (0 for a partial first dump that it skips), and the count the core latches is of the
  dumps completed before the strobe's sample. Where the partial first dump was skipped,
  the latched count is the `epoch` of the dump under way at the strobe, one more than
  `pyrx`'s number of that dump.
- A **strobe** is one sample at which the FPGA core latches the state of every channel
  ([Measurement reads](../fpga/README.md#measurement-reads)). What it latches is the
  strobe's **latch set**, or set.
- An **epoch** is an instant at which observations are formed.
- A **phase** is a carrier-phase observation. The **lost-lock bit** and the **half-cycle
  bit** are bits 0 and 1 of the RINEX loss-of-lock indicator (values 1 and 2).
- The signals are named as RINEX names them: `G1C` (GPS L1 C/A), `G5Q` (the GPS L5 pilot),
  `E5Q` (the Galileo E5a pilot), `E1C` (the Galileo E1 pilot).

## A dump

**From a recording.** A track is a `TrackResult` with one row a dump: the prompt sum
(`corr`), the time of the dump's first sample (`t`) and the start of its code within the
millisecond (`code_offset`), the Doppler after the dump's loop update (`doppler`), the
accumulated Doppler phase at the dump's end (`carrier_phase`), the C/N0 estimate (`cn0`)
and the phase-lock indicator of the 1 s window the dump lies in (`phase_lock`). The mark
`held` is set on an L1 C/A dump at which the carrier loop's integrator was held, and on a
pilot's dump that completes a 20 ms sum the loop coasted on. A pilot also has the dump at
which its secondary code was found (`sec_sync`), the chip of that code a dump carries
(`sec_origin`), the sign the loop settled on (`sec_polarity`), and in `carrier_error` the
phase of every sum the loop took.

**In a receiver that runs.** The loop's result of a dump (`StepResult` of
`fpgamodel.loop`; `struct loop_result` in `firmware/core/loop.h`) carries what the rules
below read of the loop: the dump's number (`epoch`) and the count of dumps lost before it
(`gap`); the carrier step word the dump's update gave (`carr_step`); the loop's end
(`ended`); the Doppler and the C/N0; whether the integrator is held (`fading`, the `held`
of an L1 C/A dump); the completion of a 20 ms sum the loop coasted on (`LOOP_EV_COAST`,
the `held` of a pilot's dump; `coasting` stays up from there until a sum is taken); the
close of a lock window with its value (`LOOP_EV_WINDOW`, `phase_lock`, `lock_valid`); the
phase error a sum was taken with (`phase_error`); a secondary sync with its origin and
polarity; a sync that was dropped; dumps that were lost (`LOOP_EV_GAP`) and a commit that
came late (`LOOP_EV_LATE`). The result has no time stamp, no code start and no accumulated
phase. Their place is taken by what the core latches of the channel on a strobe's sample:
the code phase, the carrier NCO's phase and the count of dumps. The prompt sums are the
dump's own, read from the core.

## A bit (GPS L1 C/A)

**From a recording** (`settled_bit_stream`, `bit_sync`, `window_clear`). The prompts are
read from the first dump whose time stamp is `T_FLL_PULLIN + T_PLL_SETTLE` (1.5 s) or more
after the track's start. A change of the in-phase prompt's sign from one dump to the next
is an edge at the later of the two, counted by that dump's index modulo `EPOCHS_PER_BIT`
(20); a prompt of zero has no sign. The index counts from the first dump read, and so do
the windows of `SYNC_WINDOW` (2,000) dumps over which the counts are taken, the last
window taking the remainder. A window is clear when its strongest phase has `MIN_EDGES`
(5) edges or more and `MIN_EDGE_CONTRAST` (3.0) times the mean count of the other nineteen
or more. The bit phase is the one with the most edges over all clear windows together, and
a clear window whose own strongest phase is another does not count. The bits begin at the
first dump of that phase in the first window that counts and run to the end of the track;
a bit is 1 where the sum of its 20 prompts is negative. A track without a window that
counts has no bits.

**In a receiver that runs** (`Decoder._window`, `Decoder._prompt` of `fpgamodel.nav`;
`window`, `prompt` in `firmware/core/nav.c`). The edges are counted from the channel's
dump 1,500, in windows of 2,000 dumps and with the same test. A dump that was lost counts
as a prompt of zero. More dumps lost in a row than a loop rides through, `GAP_LIMIT`
(100), start the decoder over at the dump after them, and the windows are then counted
from that dump. The first clear window commits the bit phase, 3.5 s into a track at the
earliest. That window's prompts are kept, so the bits begin at the first dump of the phase
inside it, as `pyrx`'s do, and a subframe that begins inside the window is not lost. The
counting goes on: when three clear windows in a row each name a phase other than the
committed one, the same one or not (a window that is not clear neither counts nor breaks
the row), the bit phase, the frame and the time tag are dropped and the channel starts
over, its windows counted from the next dump; a block whose last bit ends with that window
is still given. `pyrx` decides once, by all the windows of a track; the receiver decides
at its first clear window and can take the decision back.

## A frame and a time tag (GPS L1 C/A)

**From a recording** (`frame_sync`, `header_pair`, `decode_block`, `transmit_times`).
Every bit position is tried, the earliest first, in both polarities of the bits. A
subframe start is verified where the preamble stands at a bit and 300 bits later, the TLM
and HOW words of both subframes pass parity (the first word's parity chains from the two
bits before it, zeros where the stream does not hold them), the first HOW's subframe ID is
1 to 5, its count is one of the 100,800 of a week (the field has room for 131,072) and the
second HOW's count is the first's plus one, modulo 100,800. From a verified start every
block of 300 bits is decoded on its own: it is taken when `decode_subframe` accepts it and
its count is the one its place in the sequence requires, and a block that is refused is
dropped alone. `decode_subframe` takes a block in either polarity of the data and refuses
one in which a word fails parity, the TLM word does not begin with the preamble, the ID is
not 1 to 5, a subframe 4 or 5 has a data ID other than 01, or words 3 to 10 of a subframe
1, 2 or 3 are all zeros or all ones. A verified start whose blocks all fail is passed
over. The polarity in which the start verified is the stream's.

Each decoded subframe tags the dump of its first bit with a time of week, and the code
start of dump k was transmitted at `tow_s + (k - epoch) * 1 ms` for every dump of the
channel, those before the subframe included. All subframes of a channel must name the same
mapping within 1 ns, or the channel has no time.

**In a receiver that runs** (`Decoder._bit`, `Decoder._decode`, `Decoder._word`; `bit`,
`decode`, `word` in `nav.c`). The same test, applied as the bits arrive. A channel has its
tag once a pair of headers has verified and a block on that frame grid has decoded, by
`decode_subframe`'s whole test and with the count its place requires. The tag holds from
the later of two dumps: the second header's last bit and the end of the first block that
decoded. With the tag comes the data polarity. Every later block is decoded on its own, in
either polarity, and one that fails is dropped alone. A pair of headers that contradicts
the tag drops it. A channel gives no observation before its tag, where `pyrx` carries the
time back to the channel's first bit.

The receiver also checks every word of 30 bits as it ends, 0.6 s after it began, and keeps
a chain of the words that pass parity. A subframe's first word that passes and begins with
the preamble, in either polarity, reads the data polarity and begins the chain or carries
it on. A later word that passes carries it on, and a word that fails breaks it until the
next first word that passes. A slip of half a cycle turns the bits from one bit on, and
the parity of a word whose bits are turned from any of them on fails, whatever the data;
the two bits before a word are part of its check, so a slip between two words fails the
second. A turn and a turn back inside one word do not always fail it: turned from bit 8 to
bit 27 of a word, or from bit 12 to bit 25, a word passes whatever its data, and the chain
goes on over it. While the chain stands and no such span fell in it, the polarity it read
still holds. At the naming of a frame the chain is formed from the words received since
the first of the two headers, so it stands with the second header's two words at least.

## The receiver clock, and channels that contradict each other

**From a recording** (`prepare`, `_time0`, `_agreeing`, `agreement`). A recording has one
clock. Sample 0 is given the GPS time `rx0`: the latest transmit time that a channel names
at sample 0 plus `TRAVEL_TIME_NOMINAL` (68 ms), rounded to the millisecond. The transmit
times of all channels are counted in one week, the one in which the signals at sample 0
were transmitted. The week's number is the one the first channel with a subframe 1 names
(the 10-bit number plus 2048, less one where that subframe was decoded past the end of the
week of sample 0), unless the caller gives the week. The caller can also give the clock.

A subframe can pass parity with changed bits, so the channels are compared before any of
them sets the clock or the week. The times are compared around the week, whichever week
each channel counts in: each is taken as its distance after the one that follows the
widest gap between the times around the week, so that times that agree never lie on both
sides of the place where the count starts over (`_around_the_week`). Among three or more
channels, the largest set whose transmit times at sample 0 lie within `AGREE_TIME` (25 ms)
of each other is the majority when it has `AGREE_MIN` (3) members or more and is the only
set of its size; a channel outside it is left out of the run, and without a majority the
run is refused. The same holds for the week among the channels with a subframe 1, which
must name it alike. One or two channels stand as they are, unless two contradict each
other; then the run is refused as well.

**In a receiver that runs** (`Receiver._agreeing`, `Receiver._set_clock` of
`fpgamodel.obs`; `agreeing`, `set_clock` in `firmware/core/obs.c`). There is no clock
before the first tag. At the first strobe at which a tagged channel's time stands (two
that contradict each other set no clock), the clock is the latest transmit time that the
channels whose times stand name at that strobe's sample plus 68 ms, rounded to the
millisecond: a whole number of milliseconds of the week, assigned to a sample count. From
then on receiver time is that anchor plus samples at the nominal rate, in integers; it is
not moved for drift. The week is the one a decoded subframe 1 names, and until one has
decoded the epochs carry no week.

The channels are compared by the same majority and the same count around the week: at
every strobe on the transmit time at the strobe's sample among the tagged channels, and at
every epoch on the week among the satellites the data store holds a week for (a satellite
whose subframe 1 has decoded or whose data set was loaded, tracked at that epoch or not).
A channel outside the majority on the time is refused: it gives no observation until the
frame rule tags it again, and an L5 pilot that takes its time from it loses that time. A
satellite outside the majority on the week keeps its tag and its pilots go on; its L1 C/A
observation alone is left out, at every epoch at which the store's name for it is another
week than the majority's. Without a majority among three or more, on the time or on the
week, no L1 C/A observation is given at that strobe, the epochs carry no week where the
week has none, and a pilot that has its time goes on; of two channels that contradict each
other neither is used.

A clock that was set from a channel the majority then refuses is set anew from the
majority at that strobe, and every channel's phase and every pilot's time start again
with the lost-lock bit. A clock that was set while fewer than three channels had a tag
has been compared with no majority: at the first strobe with one it is held to the clock
that majority would set, once, in whole milliseconds, and set anew in the same way when
the two are more than `AGREE_TIME` (25 ms) apart, whichever week each counts in. One case
escapes: a clock set from a lone channel's wrong tag stays when that channel ends and no
more than two channels have a tag afterward. The strobes stay where they are when the
clock is set anew, so the epochs go on only where a later strobe's sample reads a multiple
of the interval on the new clock: with one strobe an interval, only when the clock moved
by a whole number of intervals. Where `pyrx` refuses a recording, the receiver withholds
and goes on.

## A strobe and an epoch

**From a recording** (`prepare`, `code_starts`, `_Segment.at`). Epoch i is the receiver
time i times the interval (1 s by default), which is the time `i * interval - rx0` of the
recording. The epochs run from the earliest first bit of an L1 C/A channel to the latest
last code start of one, an epoch is written when an L1 C/A channel gives an observation at
it, and a pilot is read at those epochs only. The code start of a dump is its time stamp
put on the exact start by `code_offset`. At an epoch a channel is read between the two
code starts that bracket it: dump k is the one whose code start is the last at or before
the epoch, and `f` is how far the epoch lies from that code start to the next. A channel
gives nothing before the dump of its first bit, at its dump 0, or from its last code start
on.

**In a receiver that runs** (`Receiver.strobe`, `Extender`; `obs_set`, `obs_epoch_ready`,
`strobe` in `obs.c`). Observations are formed at strobes. Once the clock is set, an epoch
is a strobe on whose sample receiver time is a multiple of the interval, with no part of
a millisecond left; before that the strobes run free and give no epoch. A latch set holds
the strobe's sequence number, its sample count and every channel's latched words. A set
whose sequence number or sample count is not after the last set's is not an epoch, a
skipped sequence number is reported, and the sample count, the dump counts and the
sequence number are extended by their differences so that none wraps, as long as none
moves by half its range between two sets. A strobe at which no channel gives an
observation gives no epoch either, so a gap in a log's epochs need not be a lost set. The
observations of an epoch are in the order of system letter (`E` before `G`), satellite
number and signal.

Beside its epochs the receiver reports events, by number (`EVT_TRACK_END` to
`EVT_DATA_SET` in `fpgamodel.obs`, `fpgamodel.store` and `firmware/core/obs_consts.h`): 1
a channel's track ended; 2 a channel was refused by the majority on the time; 3 the clock
was set; 4 the clock was set anew (every pseudorange steps, and receiver time can go
back); 5 sequence numbers were skipped, once however many; 6 a set came too late for an
epoch, and no channel gives one; 7 a set was not after the one before it; 8 a new data set
became a satellite's current one. The decode's own drop of a tag is no event.

Every rule is a function of dump numbers, never of the order in which a strobe's latch set
and the dumps' results arrive. A channel's part of an epoch is formed from the channel's
state before the result of the dump that ends the code period under way at the strobe,
which the latched dump count names, with the Doppler and the C/N0 of that result, and from
nothing later: an event at a dump is the business of the phases after it, as in `pyrx`. A
latch set comes some dumps after its strobe, so the state before each of a channel's last
16 results is kept (a lost dump takes no place among them); a set that comes later than
that gives no epoch and is reported, and so does one that names a dump before a channel's
first result or a dump between two results that neither told as lost. Two things are not
kept by dump number and are read as they stand when a set is taken: the week, with the
vote on it (a set taken after a subframe 1 has decoded carries the week, whichever dumps
it names), and the place of a channel's end among the epochs, which is told with the next
set taken. A channel's observations end with its loop's end: at the dump whose result
carries the end, and where a loop ends without a dump of its own (on more lost dumps than
it rides through, or on a sum larger than a channel's can be) at its last dump. A strobe
after that dump gives the channel no observation and waits for no result of it, while the
channel itself counts on.

## The pseudorange

**From a recording** (`l1_observables`, `joint_observables`). The transmit time at an
epoch is that of dump k's code start plus the fraction `f` of the dump's 1 ms. The
pseudorange is `C_LIGHT * (t_rx - t_tx)`, both times in seconds of the week of the time
origin.

**In a receiver that runs** (`code_time`, `Clock.at`, `pseudorange`; `obs_clock_at`,
`obs_pseudorange`, `cell` in `obs.c`). A channel's count of code periods at a strobe is
its latched dump count (a dump being one code period, and the count taken from the
channel's start), and the fraction of a period is its latched code phase over the code's
length. The transmit time is the time of a known period, from the tag, plus periods and
fraction at 1 ms a period; the pseudorange is receiver time less transmit time, times the
speed of light. There is no code start and no interpolation between two dumps: the latch
is the channel's state on the strobe's sample. The arithmetic is in integers to the last
step and then in a fixed order of double-precision operations, so that the result does not
depend on the processor.

## A pilot's time

**From a recording** (`_prepared`, `_pilot_time0`, `_secondary_time0`). A pilot gives
observations from the dump after the one at which its secondary code was found. Its
signal's description says where its time comes from (`SignalSpec.time_source`).

A GPS L5 pilot (`"l1"`) takes it from the L1 C/A segments of its satellite on the same
sample clock. At every pilot code start inside a time-tagged L1 C/A segment, the L1 C/A
transmit time there, rounded to the code period of 1 ms, is that code start's transmit
time. Each of them must lie within `ANCHOR_TOLERANCE` (1 microsecond) of the millisecond
grid and all must name the same time for the pilot's dump 0; otherwise the segment has no
time and gives nothing. With a time, the whole segment has it, the part before L1 C/A was
tracked included.

A Galileo E5a or E1 pilot (`"secondary"`) takes it from its own secondary code, which
lasts 100 ms. The code start that carries chip 0 left the satellite at a multiple of 100
ms, and the receiver clock says which: the multiple that puts the travel time of dump 0's
code start between `TRAVEL_TIME_MIN` (22 ms) and 100 ms more. Two such pilots of one
satellite must name the same transmit time at an epoch: where they stand more than
`PILOT_AGREEMENT` (1 microsecond) apart, neither is written there. A row that is not
written does not move its channel's record of the previous observation, which the
lost-lock rules count from.

**In a receiver that runs** (`SlotRules._pilot`, `Receiver._name_pilots`; `pilot`,
`name_pilots` in `obs.c`). A pilot's time is named only once its sync has stood: the ten
20 ms sums after it were not all coasted on (`LOOP_EV_SYNC_DROPPED` says they were). A
pilot whose sync is dropped gives nothing until a new sync has stood, and its first phase
then carries the lost-lock bit. A Galileo E5a pilot's time is named anew from the new
sync's origin; a GPS L5 pilot keeps its time, which does not rest on the sync.

A GPS L5 pilot takes its time from its satellite's L1 C/A channel at the same strobe: the
L1 C/A transmit time there, less the pilot's own latched code phase as time, must be a
whole number of milliseconds within 1 microsecond, and that number names the pilot's count
of code periods; a strobe at which it is further off names no time. The time is named
once, at the first strobe at which the L1 C/A channel's time stands in the comparison of
the channels and the pilot's sync has stood. Every later strobe at which the L1 C/A
channel's time stands checks it, and a strobe that contradicts it ends the pilot's
observations until a strobe names a time again, then with the lost-lock bit. At a strobe
at which the L1 C/A channel's time does not stand (the channel has no tag, has ended or is
not in the set, two channels contradict each other, three or more have no majority) the
pilot's time is not checked, and the pilot goes on by its own count. When the majority
refuses the L1 C/A channel, the pilot's time goes with it. Without an L1 C/A channel an L5
pilot gives nothing, as in `pyrx`.

A Galileo E5a pilot takes its time from its sync's origin and the clock, in the same
window of 22 to 122 ms, once a sync, at the first strobe after both exist, and again after
a clock set anew. The sync's origin counts the first whole dump as 0, as `pyrx`'s does.
The FPGA channel does not track Galileo E1, so the E1 rules are `pyrx`'s alone.

## The carrier phase

**From a recording** (`_Segment.at`, `l1_observables`, `joint_observables`).
`carrier_phase[k]` is the accumulated Doppler phase at the end of dump k, and every
channel's carrier NCO starts on the phase the intermediate frequency has run to since
sample 0, so the channels share one origin. At an epoch the accumulation is interpolated
between the end of dump k - 1 and the end of dump k by `f`. The phase written is its
negative (a phase grows with the range). On L1 C/A half a cycle is taken off while the
Costas loop stands on inverted data: the data polarity at a dump is that of the latest
subframe begun at or before it, and before the first subframe the one frame sync settled
on (`_carrier_state`). On a pilot half a cycle is taken off where the loop settled on the
inverted secondary code (`sec_polarity`), and the signal's alignment is added
(`phase_align`: -0.25 cycle for `G5Q` and `E5Q`, +0.5 cycle for `E1C`).

**In a receiver that runs** (`Turns`; `obs_turns_word`, `obs_turns_at` in `obs.c`). The
fraction of a cycle is the latched NCO phase less the phase of the intermediate frequency
at the strobe's sample, that frequency over the sample rate taken as a ratio of integers
([Measurement reads](../fpga/README.md#measurement-reads)). The whole turns since the
channel's first strobe, epoch or not, are counted between strobes from the loop's carrier
step words in order: every code period between two strobes is taken as equally long, and
the word of dump j's result is in force from the period of dump j + 2. The words give an
estimate of the turns between the two strobes; the whole number counted is the one that,
with the difference of the two latched fractions, lies nearest to the estimate. The
distance left is a check of the count: where it is past a quarter of a cycle the count is
not believed, and the channel's next phase carries the lost-lock bit. The check is made at
every strobe, also at one whose latch set gives no epoch (off the grid, too late, or not
after the set before it); the bit then waits for the channel's next phase. The phase
reported is `pyrx`'s: the negated accumulation, half a cycle where the data polarity (L1
C/A) or the sync's polarity (a pilot) is inverted, the signal's alignment added.

## When a phase is given

**From a recording** (`_Segment.at`). An observation has a phase when the 1 s window of
its dump is phase-locked: `phase_lock[k]` is `PLI_LOCKED` (0.25) or more. The window is
the dump's own, which closes after it, and a window without a value (the last, incomplete
one of a track, or one without power) gives no phase. An observation without a phase keeps
its pseudorange, Doppler, C/N0 and flag bits. An L1 C/A phase whose half cycle is open is
written, with the half-cycle bit.

**In a receiver that runs** (`SlotRules.dump`, `SlotRules.state`, `Receiver._cell`;
`obs_dump`, `state_of`, `cell` in `obs.c`). A phase is given when the channel's last
closed lock window was locked. An L1 C/A channel must also have its tag, and a word of the
chain must have ended after the channel's last event; a pilot must have its time. An event
is a dump at which the integrator is held while the fade mark is up (the next section's)
or the close of a window that is not locked. An event before the frame was named is
settled by the words it was named on.

So no observation waits for its window: a phase inside a window that then closes unlocked
has been given, and the next phase carries the lost-lock bit. And the receiver gives no
phase whose half cycle is open, where `pyrx` writes it with the half-cycle bit. A word
ends at most 0.6 s after an event, so that is the wait where the data is whole; where the
chain is broken the wait lasts to the end of the next subframe's first word that passes,
6.6 s at most where the next one does.

Four cases escape the rule. Three of them end at the next subframe's first word that
passes, which reads the polarity anew: the lost-lock bit is set on the first phase after
it, and the phases since the slip have gone out half a cycle off. A slip with no event
before it is not looked for. A slip in the second half of the last bit of the word an
event falls in leaves that word's parity whole and fails the next word's, and the event is
then settled by a word in which the slip does not show. And a word whose bits are noise
passes parity once in 64 times. The fourth leaves nothing to read anew: a turn and a turn
back over bits 8 to 27 of one word (0.4 s) or bits 12 to 25 (0.28 s) pass that word's
parity, so the phases in between go out half a cycle off behind a chain that stands, and
no bit follows.

## The two flags

The lost-lock bit is set on an observation for any of the causes below. `pyrx` keeps the
bits on an observation without a phase too, and scans for most causes from the channel's
previous observation with a phase, so a cause that falls between sparse observations, or
on one without a phase, is reported on the next observation that has one. The marks of a
fade, a coasted sum and a sum near the wrap count for the phases after their dump, the
phase at a dump being the loop's state before that dump's update: the scan runs from the
dump of the previous phase to the dump before the current one. The receiver sets the bit
only on a phase, the first it gives after a cause: an observation whose phase is withheld
carries no lost-lock bit, and a cause that falls while no phase is given waits for the
next phase.

| Cause | Signals | From a recording | In a receiver that runs |
|---|---|---|---|
| A first observation | all | the channel's first observation (`_Segment.at`) | the channel's first phase given |
| The start of a track | all | the dump's time stamp is `T_LOCK` (2 s) or less after the track's first | a phase at dump 2,000 or an earlier one, lost dumps counted |
| A window without phase lock | all | the window of any dump after the previous phase's, the current one included, is not locked or has no value | a lock window closed not locked since the previous phase given |
| A fade | `G1C` | a scanned dump has the fade mark (`_faded`): the integrator was held at `FADE_SLIP` (0.050 s, 50 dumps) or more of the dumps of the `FADE_SPAN` (0.5 s, 500 dumps) that ends with it | a dump held (`fading`) while the same mark is up, since the previous phase given |
| A coasted sum | `G5Q`, `E5Q`, `E1C` | a scanned dump completes a coasted sum or is one of the `COAST_RETURN` (20) dumps after one (`_coasting`) | the same mark, from `LOOP_EV_COAST` |
| A sum near the wrap | `G5Q`, `E5Q`, `E1C` | a scanned dump completes a sum the loop took at a phase error of `NEAR_WRAP` (0.35 cycle) or more (`_near_wrap`) | the same mark, from `phase_error` of a sum taken |
| A change of data polarity | `G1C` | a subframe begun after the previous observation, at this dump or before, has another polarity than the one in force at that observation (`_carrier_state`) | a subframe's first word read the other polarity since the previous phase (the dump is kept, so a change and a change back set the bit too) |
| Lost dumps, a late commit | all | none: a recording loses no dump | `LOOP_EV_GAP` or `LOOP_EV_LATE` since the previous phase given |
| The turn count's check | all | none | the remainder past a quarter of a cycle |
| A time named again | all | none | the tag, the clock or a pilot's time was named again |

The half-cycle bit belongs to `G1C` alone; a pilot's phase has no half-cycle ambiguity.

**From a recording** (`_carrier_state`, `_half_cycle_open`). The bit is set where no
decoded subframe establishes the data polarity: before the first subframe begins; from the
end of the last subframe before a change of polarity to the start of the first subframe
after it; and where fades leave it open. Two slips of half a cycle between two subframes
of one polarity would not show in the data. So take the fades that have a held dump
between the end of one subframe and the start of the next, where the two have the same
polarity: the bit is set from the dump after the first held dump of the first of them to
the last dump at which any of them has its mark up. After the last subframe the bit is set
from the dump after the first held dump of the first fade there to the end of the track. A
run of windows without phase lock counts as a fade does, its unlocked dumps standing for
the held ones.

**In a receiver that runs** (`Receiver._cell`; `cell` in `obs.c`). The half-cycle bit is
carried on an observation without a phase while the half cycle is open, and never with a
phase. An engine that reads the indicators as RTKLIB does reads none on an observation
without a phase, and `pyrx`'s RINEX writer leaves the indicator blank beside a blank
phase, so such an engine never sees this bit: what it acts on is the lost-lock bit of the
first phase given after the half cycle was open.

## Doppler and C/N0

**From a recording.** The Doppler and the C/N0 written at an epoch are `doppler[k]` and
`cn0[k]` of the dump k the epoch was read at: the Doppler after that dump's loop update,
positive for an approaching satellite, and the C/N0 estimate as of that dump.

**In a receiver that runs** (`Receiver._cell`; `cell` in `obs.c`). They are those of the
result of the dump that ends the code period under way at the strobe, so an epoch is
complete once every channel has served that dump. A channel whose dump was lost takes
the next result it gets, and its observation says so. Where that result comes more than 16
dumps after the strobe's dump, the carrier words of the strobe's period are no longer
kept: the strobe gives no epoch for any channel and is reported like a set that came
too late.

## What an RTK engine does with the two bits

`pyrx`'s engine (`pyrx.rtk`) reads the indicators as RTKLIB does, for the satellites both
receivers contribute at an epoch:

- An indicator marks a slip when the lost-lock bit is set, or when the half-cycle bit
  differs from that receiver's previous indicator of the satellite and signal
  (`Rtk._flagged`). The lost-lock bit says the phase is not continuous with the one before
  it, so a receiver sets it on the first phase after an event.
- A marked slip restarts the ambiguity of that satellite and signal. With `slips="check"`,
  which is `pyrx`'s own and not RTKLIB's, a phase that the rover alone flags, with a code
  at both receivers and an ambiguity that the previous epoch updated, is first tested
  against the satellite's other signal and a trial update of the rest of the epoch, and
  keeps its ambiguity when it passes; a slip the base flags always restarts
  (`_update_biases`, `_test_asked`).
- An ambiguity whose phase carries the half-cycle bit at either receiver stays out of the
  integer search (`_resolve_ambiguities`). With `slips="check"`, an ambiguity that goes on
  and whose half cycle was established keeps it when a later phase carries the bit.

## Where the two forms differ

A test runs the model's rules on `pyrx`'s own tracks of two sets of recordings and lays
them beside `pyrx`'s observations of them, cell by cell (`test_rules_against_pyrx.py` in
`fpga/model/tests`). The phase, the Doppler and the C/N0 of those tracks are `pyrx`'s own,
handed to the rules, so where both forms give them they are the same bit for bit; what the
test compares is which cells are given and how they are flagged. The pseudorange is each
form's own, and the two lie within three roundings of `pyrx`'s time of the week, which
`pyrx` holds in seconds as a double (2.1 at most on those recordings; one rounding is 1.1
mm of range on the parked recordings, 8.7 mm on the drive and 35 mm at a week's end, and
the receiver's value is exact to its last step). Every cell that one form gives and the
other does not, or that the two flag differently, falls in one of the classes named below,
and the test's class for anything else, `other`, is empty on those recordings. Each bullet
below names the class its difference makes in the test. A bullet without a class is a
difference that made no cell of its own on those recordings, so the test does not show it.

- **Before the tag and the clock** (class `before`). `pyrx` carries a time tag back to a
  channel's first bit and a clock back to sample 0. The receiver gives no observation of a
  channel before its tag, and no epoch before the clock.
- **The lock window** (classes `window-start`, `window-shift`, `window-tail`). `pyrx`
  judges a dump by its own window, the receiver by the last window that closed. They
  differ in a track's first window (nothing has closed), for up to a window after each
  change of lock, and in a track's last, incomplete window (which has no value in `pyrx`).
- **An open half cycle** (class `half-cycle`). `pyrx` writes the L1 C/A phase with the
  half-cycle bit. The receiver withholds it, and the lost-lock bit that `pyrx` put on an
  earlier phase lands on the first phase the receiver gives. The two also hold it open
  over different stretches. `pyrx` looks both ways from the subframes that decoded: back
  to the first held dump of a fade, before its mark is up, and on to the last dump a fade
  marks, or to the track's end after the last subframe. The receiver holds it open from a
  fade's held dumps under the mark, or the close of an unlocked window, to the next word
  of the chain. So it gives phases that `pyrx` writes with the bit, and withholds some
  that `pyrx` writes plain.
- **The fade mark** (class `fade-flag`). It stays up for as long as the last 500 dumps
  hold 50 held ones, up to 0.45 s after the last held dump, and `pyrx` sets the lost-lock
  bit on every phase that follows a dump with the mark. The receiver sets the bit once, on
  the first phase it gives after the held dumps.
- **A channel's first phase** (class `first-phase`). It comes later in the receiver than
  in `pyrx`; each carries the lost-lock bit.
- **The start of a track.** `pyrx` flags a phase whose dump has a time stamp 2 s or less
  after the track's first, the receiver a phase at dump 2,000 or an earlier one; the two
  can part at that edge.
- **A slip of half a cycle with no event before it.** `pyrx` knows the polarity of the
  next subframe and sets the half-cycle bit on the phases in between. The receiver has
  given them when the next subframe's first word shows the change, and sets the lost-lock
  bit on the first phase after it.
- **A pilot's time** (class `before` as well). `pyrx` gives a GPS L5 segment its time for
  all of its dumps after the sync, or no time at all where a code start contradicts it.
  The receiver names the time at the first strobe at which the sync has stood and the L1
  C/A channel has its tag, and a strobe that contradicts it ends the observations until a
  time is named again. A Galileo E5a pilot's observations likewise begin once its sync has
  stood and the clock is set.
- **Causes of the lost-lock bit that a recording does not have.** Lost dumps, a late
  commit, the turn count's check, and a tag, a clock or a pilot's time named again.
- **The lost-lock bit without a phase.** `pyrx` keeps the bit on an observation without a
  phase; the receiver sets it on a phase only. A cell without a phase can so differ in the
  bit alone. No class of the test is named for it: none occurs on those recordings, and
  one would show in `other`.
- **Channels that contradict each other.** `pyrx` refuses a recording without an agreeing
  majority; the receiver withholds the observations and goes on. On the week, `pyrx` asks
  the channels that decoded a subframe 1 and leaves an outvoted one out of the whole run;
  the receiver asks every satellite its data store holds a week for and leaves an outvoted
  one's L1 C/A observation out of the epochs at which the store names that week.
- **The bit phase.** `pyrx` takes it from all clear windows of a track; the receiver
  commits to its first clear window and drops the phase when three clear windows in a row
  each name a phase other than it. `pyrx` begins the count of edges at a time stamp, the
  receiver at dump 1,500.
- **A frame that a later pair of headers contradicts.** `pyrx` keeps the earliest start
  that verified for the whole track; the receiver drops the frame and the tag and names
  them again from the next pair.
- **An epoch of pilots alone.** `pyrx` writes an epoch only where an L1 C/A channel gives
  an observation; the receiver gives one where any channel does.
- **Galileo E1.** Tracked and observed by `pyrx` only.

## Changing a rule

A rule is held in up to three places, and by files that are kept beside the recordings.
What a change touches, in the order to make it:

1. The rule's two forms on this page, and its bullet in the section above.
2. `pyrx`, where the form from a recording changes. Its observations of the two sets of
   recordings are held byte for byte to reference files
   ([Tests](../pyrx/README.md#tests) of its README): a rule that moves one of them
   means new reference observations (`pyrx/tests/freeze_obs.py`) and their digests in
   `pyrx/tests/golden/obs_baselines.sha256`.
3. The model (`nav`, `store` and `obs` of `fpgamodel`) with its cases, which need no
   recording: `test_nav.py`, `test_store.py`, `test_obs_rules.py` and `test_obs_latch.py`
   in `fpga/model/tests`. A constant the model imports from `pyrx` follows by itself.
4. The core (`nav.c`, `eph.c` and `obs.c` in `firmware/core`). Its constants are
   generated: `firmware/tools/gen_obs_consts.py` writes `core/obs_consts.h`, and
   `firmware/tests/test_obs_consts.py` fails while the header is not what the generator
   writes. `firmware/tests/test_obs_host.py` runs the model's cases again on the model and
   the core as a pair and counts them (`RULES`, `LATCHES` and the counts beside them), so
   a new case of the model changes a count there.
5. What is pinned from the recordings: the classes' counts (`TABLE` and `UNTIMED` of
   `test_rules_against_pyrx.py`), and what the sessions of record hold (`HELD` and
   `BLOCKS` of `test_sessions_of_record.py`).
6. The sessions and logs of record ([Observations and a
   fix](../fpga/README.md#observations-and-a-fix)), when a record of a log moves:
   `fpga/model/tests/record_sessions.py OUT` makes the sessions again where a rule moves
   the clock's strobe or a latch set, and with `--logs` the logs from the sessions; their
   digests are in `sessions_of_record.sha256` and `logs_of_record.sha256` beside it. The
   files are made in that order, after the reference observations, and a change that makes
   them again says which rule moved them.

The cases of items 3 and 4 run in under ten minutes, about two on eight workers (`-n 8`),
and tell most of what a change did:

```sh
pytest fpga/model/tests/test_nav.py fpga/model/tests/test_store.py \
       fpga/model/tests/test_obs_rules.py fpga/model/tests/test_obs_latch.py
pytest firmware/tests/test_obs_consts.py firmware/tests/test_obs_host.py
```

They are a first reading and not the gate: the three test suites, with the recordings,
are.