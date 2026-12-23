"""Register map of the FPGA receiver core, the bench's and the firmware's view of rx_core.v.

Word addresses. The global block starts at 0, channel k at CH_BASE + k * CH_STRIDE. The
bench checks the offsets in rx_core.v and ch_slot.v against these constants name for name;
the model itself does not use them.
"""

ID_VALUE = 0x50474E53  # "PGNS"
# 0x0100 had readable step and phase words, no MEAS_SEQ, a latched SAMPLE_CNT_HI; 0x0200 an
# oversampled single-lane slave with unsigned command bytes, a quarter-chip code NCO limited to
# a quarter chip per sample, and one code period per dump; 0x0300 six sums in every build with
# EPOCH_TAIL fixed at 0x16 and the measurement latch at 0x18; 0x0400 one code length for all
# channels of a build, read at 0x10 as CODE_LEN, and one sample input with its format in CTRL
# bit 3 and its playback RAM at 0x100
VERSION_BASE = 0x0500
VERSION_LATCH = 1 << 16  # measurement latch implemented
VERSION_START_SAMPLE = 1 << 17  # CH_START_SAMPLE implemented
VERSION_QUAD_LINK = 1 << 18  # SCK-clocked SPI slave with a four-lane data phase
VERSION_EVENT_STAMP = 1 << 19  # event-stamp block present
VERSION_CHECKED_FRAMES = 1 << 20  # SPI frames with a word count, a check byte and CRCs
VERSION_ALL = (
    VERSION_BASE | VERSION_LATCH | VERSION_START_SAMPLE | VERSION_QUAD_LINK | VERSION_EVENT_STAMP
    | VERSION_CHECKED_FRAMES
)

# global block
ID = 0x00
VERSION = 0x01
# bit0 enable, bit1 soft reset (keeps RAM contents), bit2 source (0 pins, 1 playback)
CTRL = 0x02
STATUS = 0x03  # bit0 pll_lock, bit1 playback running, bit2 playback done
SAMPLE_CNT_LO = 0x04
SAMPLE_CNT_HI = 0x05
DUMP_PENDING = 0x06
MEAS_TRIG = 0x08
MEAS_PERIOD = 0x09
N_CHANNELS = 0x0A
PLAYBACK_CTRL = 0x0B
PLAYBACK_LEN = 0x0C
PB_DEPTH = 0x0D
MEAS_SEQ = 0x0E  # measurement strobes since reset: read before and after the MEAS_* words
# 15:0 frames rejected by their header, 23:16 request overruns (a write word or a header
# refused, a read's header included), 31:24 read underruns
LINK_STATUS = 0x0F
LINK_STATUS_REJECTED_MASK = 0xFFFF
LINK_STATUS_OVERRUN_SHIFT = 16
LINK_STATUS_UNDERRUN_SHIFT = 24
# what the build is
CODE_LEN_MAX = 0x10  # chips of code memory per code: the largest CH_CODE_LEN
N_SUMS = 0x11  # correlator sums per dump: 6, or 8 in a build with the data code
CODE_EPOCHS = 0x12  # epochs per code period; a dump is CH_INTEG epochs, fewer after a restart
# 31:4 the first seven hexadecimal digits of the commit an image was built from, bit 0 set
# when the tree had uncommitted changes; 0 where no build script gave one
BUILD_ID = 0x13
N_INPUTS = 0x14  # sample inputs: 2
# bit i set: input i carries complex samples of one bit per part; clear: real sign and magnitude
INPUT_FMT = 0x15
LINK_STATUS2 = 0x16  # 15:0 write frames whose header was taken and whose last word did not land
LINK_STATUS2_LOST_MASK = 0xFFFF
# DUMP_ACK + k, write-only: clears slot k's pending bit if the word is the count of the dump in
# its holding registers; a dump that arrives on the clock of the write stays pending
DUMP_ACK = 0x40
PB_ADDR0 = 0x100  # input 0's playback memory: the word index and the data word
PB_DATA0 = 0x101
PB_ADDR1 = 0x110  # input 1's
PB_DATA1 = 0x111
EVT_CTRL = 0x200  # bit0 enable, bit1 edge (0 rising, 1 falling)
EVT_SEQ = 0x201  # events stamped since reset: read before and after the stamp words
EVT_SAMPLE_LO = 0x202  # global sample count at the latest event's edge
EVT_SAMPLE_HI = 0x203
EVT_MISSED = 0x204  # events dropped for arriving within 16 samples of the last stamp

CTRL_ENABLE = 1 << 0
CTRL_RESET = 1 << 1
CTRL_SOURCE_PLAYBACK = 1 << 2
STATUS_PLL_LOCK = 1 << 0
STATUS_PB_RUNNING = 1 << 1
STATUS_PB_DONE = 1 << 2
EVT_ENABLE = 1 << 0
EVT_FALLING = 1 << 1

# channel block
CH_BASE = 0x1000
CH_STRIDE = 0x100
N_SLOTS = 32  # channel slots of the map; a build has N_CHANNELS of them
# bit0 enable; bit1 integration restart (write 1, reads 0); bits 3:2 the sample input, taken
# from a write that finds the channel disabled and names input 0 or 1 (2 and 3 leave it)
CH_CTRL = 0x00
CH_START_SAMPLE_LO = 0x01  # global sample count of the first sample accepted after the enable
CH_START_SAMPLE_HI = 0x02
CARR_STEP = 0x03
CODE_STEP = 0x04  # bits 31:0 of the code step, chips per sample x 2^34; commits the step words
CARR_PHASE = 0x05
CODE_PHASE_FRAC = 0x06
CODE_CHIP = 0x07
SPACING_Q = 0x08
CODE_WR_ADDR = 0x09  # word index in a code; CODE_WR_DATA_CODE selects the data code's memory
CODE_WR_DATA = 0x0A
DUMP_CNT = 0x0B  # dumps so far
DUMP_MISSED = 0x0C
CH_INTEG = 0x0D  # epochs per dump, 1 to 20 (a restart ends a dump early)
CODE_STEP_HI = 0x0E  # bits 33:32 of the code step, staged until the CODE_STEP write
DUMP_HEAD = 0x0F  # DUMP_CNT again, right before the sums
IE = 0x10
QE = 0x11
IP = 0x12
QP = 0x13
IL = 0x14
QL = 0x15
IPD = 0x16  # the data code's prompt sums, in a build with N_SUMS = 8
QPD = 0x17
DUMP_BLOCK_END = 0x2F  # every offset after the build's last sum up to here reads DUMP_TAIL
DUMP_BURST = DUMP_HEAD  # an auto-increment read from here: DUMP_HEAD, the sums, DUMP_TAIL
DUMP_TAIL_SLOT_SHIFT = 24  # DUMP_TAIL: the slot's number from this bit up, the count's low half
MEAS_CODE_PHASE_FRAC = 0x30
MEAS_CODE_CHIP = 0x31
MEAS_CARR_PHASE = 0x32
MEAS_DUMP_CNT = 0x33
MEAS_SAMPLE_LO = 0x34
MEAS_SAMPLE_HI = 0x35
MEAS_BURST = MEAS_CODE_PHASE_FRAC  # an auto-increment read from here: the six latched words
MEAS_BURST_WORDS = 6
CH_CODE_LEN = 0x36  # chips per code period, CH_CODE_LEN_MIN to CODE_LEN_MAX; only while disabled
CH_CODE_LEN_MIN = 4
CODE_WR_DATA_CODE = 0x200  # the CODE_WR_ADDR bit that selects the data code's memory
CH_CTRL_ENABLE = 1 << 0
CH_CTRL_INTEG_RESTART = 1 << 1
CH_CTRL_INPUT_SHIFT = 2

# How a register is accessed: a read-only word takes no write, a write-only word reads 0,
# and every other register reads back what it holds. Addresses of the global block (DUMP_ACK
# standing for the word of every slot), then offsets in a channel's block (DUMP_BLOCK_END
# for every offset that reads DUMP_TAIL)
READ_ONLY = (
    ID, VERSION, STATUS, SAMPLE_CNT_LO, SAMPLE_CNT_HI, DUMP_PENDING, N_CHANNELS, PB_DEPTH,
    MEAS_SEQ, LINK_STATUS, CODE_LEN_MAX, N_SUMS, CODE_EPOCHS, BUILD_ID, N_INPUTS,
    LINK_STATUS2, EVT_SEQ, EVT_SAMPLE_LO, EVT_SAMPLE_HI, EVT_MISSED,
)  # fmt: skip
WRITE_ONLY = (MEAS_TRIG, PLAYBACK_CTRL, DUMP_ACK, PB_DATA0, PB_DATA1)
CH_READ_ONLY = (
    CH_START_SAMPLE_LO, CH_START_SAMPLE_HI, DUMP_CNT, DUMP_MISSED, DUMP_HEAD, IE, QE, IP, QP,
    IL, QL, IPD, QPD, DUMP_BLOCK_END, MEAS_CODE_PHASE_FRAC, MEAS_CODE_CHIP, MEAS_CARR_PHASE,
    MEAS_DUMP_CNT, MEAS_SAMPLE_LO, MEAS_SAMPLE_HI,
)  # fmt: skip
CH_WRITE_ONLY = (
    CARR_STEP, CODE_STEP, CARR_PHASE, CODE_PHASE_FRAC, CODE_CHIP, CODE_WR_DATA, CODE_STEP_HI,
)  # fmt: skip


def ch_ctrl(enable: bool = True, input: int = 0, restart: bool = False) -> int:
    """The CH_CTRL word for an enable bit, a sample input and the integration restart."""
    word = (CH_CTRL_ENABLE if enable else 0) | (input << CH_CTRL_INPUT_SHIFT)
    return word | (CH_CTRL_INTEG_RESTART if restart else 0)


def pb_addr(input: int) -> int:
    """Address of the word index of an input's playback memory."""
    return (PB_ADDR0, PB_ADDR1)[input]


def pb_data(input: int) -> int:
    """Address of the data word of an input's playback memory."""
    return (PB_DATA0, PB_DATA1)[input]


def dump_ack(k: int) -> int:
    """Address of slot k's acknowledgment word."""
    return DUMP_ACK + k


def dump_tail(n_sums: int) -> int:
    """Offset of DUMP_TAIL, right after the sums of a build with `n_sums` sums per dump."""
    return IE + n_sums


def dump_tail_word(k: int, dump_cnt: int) -> int:
    """The DUMP_TAIL word of slot k at a dump count: the slot's number in bits 31:24, zero
    in bits 23:16, the count's low half."""
    return (k << DUMP_TAIL_SLOT_SHIFT) | (dump_cnt & 0xFFFF)


def dump_burst_words(n_sums: int) -> int:
    """Words of a dump burst from DUMP_BURST: DUMP_HEAD, the build's sums, DUMP_TAIL."""
    return n_sums + 2


def ch(k: int, offset: int) -> int:
    """Address of register `offset` of channel `k`."""
    return CH_BASE + k * CH_STRIDE + offset


# SPI command byte: bit 7 write, bit 6 auto-increment, bit 5 data on four lanes, bits 4:0 a
# fixed signature that a frame shifted by one, two or three clocks does not carry, and
# neither does a command of the frame before `VERSION_CHECKED_FRAMES` (its signature was
# 10110), as sent or shifted by one or two
CMD_SIGNATURE = 0b00001
CMD_SIGNATURE_MASK = 0x1F
CMD_READ = CMD_SIGNATURE
CMD_WRITE = 0x80 | CMD_SIGNATURE
CMD_INCR = 0x40
CMD_QUAD = 0x20
# the three flag bits under one kind of name: CMD_WRITE is a write's whole command byte, the
# flag is bit 7 alone
CMD_WRITE_FLAG = 0x80
CMD_INCR_FLAG = CMD_INCR
CMD_QUAD_FLAG = CMD_QUAD
CMD_DUMMY_CLOCKS = 8  # SCK cycles between a read's header and its first data bit
CMD_MAX_WORDS = 256  # words of one frame; the header's count byte is the number modulo 256
