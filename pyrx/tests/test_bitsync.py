import numpy as np
import pytest

from pyrx.bitsync import (
    MIN_EDGE_CONTRAST,
    MIN_EDGES,
    BitStream,
    bit_sync,
    decode_block,
    frame_sync,
    header_pair,
    window_clear,
)
from pyrx.gpstime import WEEK_S
from pyrx.lnav import PREAMBLE, data_bits, encode_subframe, encode_word
from pyrx.synth import SF1, SF2, SF3

rng = np.random.default_rng(1)


@pytest.fixture(autouse=True)
def _own_generator():
    """Every test draws from a generator of its own, whatever ran before it."""
    global rng  # noqa: PLW0603
    rng = np.random.default_rng(1)


def _frame_bits(tow0=5044, n_sf=3, d29=0, d30=0):
    out = []
    for i, f in zip(range(1, n_sf + 1), (SF1, SF2, SF3, SF1, SF2)):
        sf = encode_subframe((i - 1) % 3 + 1, (tow0 + i - 1) % 100800, f, d29, d30)
        d29, d30 = int(sf[28 + 270]), int(sf[29 + 270])
        out.append(sf)
    return np.concatenate(out)


def _prompts(bits, phase, cn0_scale=0.25, tail=0):
    """Per-ms prompt I: +/-1 per 20 ms with noise, bit edges at epoch phase (mod 20), and
    `tail` epochs of noise alone after the last bit."""
    sym = np.repeat(np.where(bits == 1, -1.0, 1.0), 20)  # 1 -> negative I, matching the test
    p = np.concatenate([np.zeros(phase), sym, np.zeros(tail)])
    return p + cn0_scale * rng.standard_normal(len(p))


def test_bit_sync_finds_phase_and_bits():
    bits = rng.integers(0, 2, 200).astype(np.uint8)
    stream = bit_sync(_prompts(bits, phase=7), start_epoch=1500)
    assert stream is not None and stream.phase == 7
    assert stream.epoch[0] == 1507
    np.testing.assert_array_equal(stream.bits[:200], bits)


def test_bit_sync_rejects_no_transitions():
    assert bit_sync(np.ones(2000) + 0.1 * rng.standard_normal(2000), 0) is None


def test_frame_sync_finds_subframes_and_tow():
    bits = _frame_bits()
    stream = bit_sync(_prompts(bits, phase=3, tail=40), start_epoch=1500)
    sfs = frame_sync(stream, prn=4)
    assert [s.sf_id for s in sfs] == [1, 2, 3]
    assert [s.tow_s for s in sfs] == [5044 * 6 - 6, 5045 * 6 - 6, 5046 * 6 - 6]
    assert sfs[0].epoch == 1503 and sfs[1].epoch == 1503 + 300 * 20


def test_decode_inverted_stream():
    bits = _frame_bits()
    stream = bit_sync(-_prompts(bits, phase=0), start_epoch=0)
    sfs = frame_sync(stream, prn=4)
    assert [s.sf_id for s in sfs] == [1, 2, 3] and sfs[1].fields["iode"] == 149


def test_frame_sync_takes_the_earliest_start_across_polarities():
    # the Costas loop can lock on either data sign and slip half a cycle later: here the
    # first three subframes arrive complemented and a later stretch, after a slip, plain
    # but with corrupted data words. The plain stretch verifies as a start (preambles and
    # HOWs intact) yet decodes no block; the earliest verified start, in the complemented
    # polarity, must win and the stream be reported inverted
    head = _frame_bits() ^ 1
    # the tail is encoded from the wire's own parity history (a subframe ends in two zero
    # bits), so its first word's parity does not chain from the complemented head: the
    # verified start in this polarity is the tail's second subframe
    tail = _frame_bits(tow0=5054, n_sf=3)
    tail[400] ^= 1  # word 4 of the tail's second and third subframes fail parity
    tail[700] ^= 1
    bits = np.concatenate([head, tail])
    stream = BitStream(bits, np.arange(len(bits)) * 20, 0, 1.0)
    sfs = frame_sync(stream, prn=4)
    assert [s.sf_id for s in sfs] == [1, 2, 3] and stream.inverted is True


def test_frame_sync_passes_over_a_verified_start_that_decodes_nothing():
    # the earliest verified start (preambles and HOWs intact, every data word corrupted)
    # decodes no block; a later stretch in the other polarity carries three good subframes
    # with their own TOW sequence and must be found, with the polarity reported
    head = _frame_bits()
    head[100] ^= 1  # word 4 of the first two head subframes fails parity
    head[400] ^= 1
    head[898:900] ^= 1  # the third fails through its last two bits, which the tail chains from
    tail = _frame_bits(tow0=5054, n_sf=3) ^ 1
    bits = np.concatenate([head, tail])
    stream = BitStream(bits, np.arange(len(bits)) * 20, 0, 1.0)
    sfs = frame_sync(stream, prn=4)
    assert [s.sf_id for s in sfs] == [1, 2, 3] and stream.inverted is True
    assert [s.tow_s for s in sfs] == [5054 * 6 - 6, 5055 * 6 - 6, 5056 * 6 - 6]


def test_frame_sync_rejects_chance_preamble():
    # random bits containing the preamble pattern but no valid parity: nothing decoded
    bits = rng.integers(0, 2, 1200).astype(np.uint8)
    bits[100:108] = [1, 0, 0, 0, 1, 0, 1, 1]
    bits[400:408] = [1, 0, 0, 0, 1, 0, 1, 1]
    stream = bit_sync(_prompts(bits, phase=0), 0)
    assert frame_sync(stream) == []


def test_decode_drops_corrupted_subframe():
    bits = _frame_bits()
    bits[300 + 150] ^= 1  # inside subframe 2
    stream = bit_sync(_prompts(bits, phase=0), 0)
    assert [s.sf_id for s in frame_sync(stream)] == [1, 3]


def test_frame_sync_handles_preamble_pair_at_stream_end():
    # a chance preamble pair whose second copy ends inside the last 30 bits must be
    # rejected, not read past the end of the stream
    bits = rng.integers(0, 2, 400).astype(np.uint8)
    bits[80:88] = [1, 0, 0, 0, 1, 0, 1, 1]
    bits[380:388] = [1, 0, 0, 0, 1, 0, 1, 1]
    stream = BitStream(bits, np.arange(400) * 20, 0, 1.0)
    assert frame_sync(stream) == []


def test_bit_sync_accepts_weak_signal():
    # noise sign flips spread over all 20 phases; the edge phase must still win by contrast
    bits = rng.integers(0, 2, 1400).astype(np.uint8)
    stream = bit_sync(_prompts(bits, phase=7, cn0_scale=0.6), start_epoch=0)
    assert stream is not None and stream.phase == 7
    np.testing.assert_array_equal(stream.bits[:1400], bits)


def test_bit_sync_rejects_noise_only():
    assert bit_sync(rng.standard_normal(2000), 0) is None


def test_frame_sync_reports_polarity():
    bits = _frame_bits()
    s = bit_sync(_prompts(bits, phase=0), 0)
    frame_sync(s, prn=4)
    assert s.inverted is False
    s = bit_sync(-_prompts(bits, phase=0), 0)
    frame_sync(s, prn=4)
    assert s.inverted is True
    s = bit_sync(_prompts(rng.integers(0, 2, 1200).astype(np.uint8), phase=0), 0)
    assert frame_sync(s) == [] and s.inverted is None


def test_frame_sync_accepts_the_week_rollover_pair():
    # the TOW count goes 100799 -> 0 once a week; a start verified on that pair must not be
    # rejected, and the decoded seconds of week wrap with it
    bits = _frame_bits(tow0=100799)
    stream = bit_sync(_prompts(bits, phase=0), 0)
    sfs = frame_sync(stream, prn=4)
    assert [s.tow_s for s in sfs] == [604788, 604794, 0]


def test_decode_drops_a_parity_clean_subframe_with_the_wrong_tow_count():
    # a bit-error pattern can leave a word parity-clean with a changed TOW count; the
    # count of each block is fixed by its position in the sequence, so such a block is
    # dropped on its own instead of poisoning the channel's time tags
    tow0 = 5044
    out, d29, d30 = [], 0, 0
    for i, count in ((1, tow0), (2, tow0 + 1), (3, tow0 + 3), (1, tow0 + 3), (2, tow0 + 4)):
        sf = encode_subframe(i, count, {1: SF1, 2: SF2, 3: SF3}[i], d29, d30)
        d29, d30 = int(sf[298]), int(sf[299])
        out.append(sf)
    stream = bit_sync(_prompts(np.concatenate(out), phase=0), 0)
    sfs = frame_sync(stream, prn=4)
    assert [(s.sf_id, s.tow_s) for s in sfs] == [
        (1, tow0 * 6 - 6), (2, (tow0 + 1) * 6 - 6), (1, (tow0 + 3) * 6 - 6), (2, (tow0 + 4) * 6 - 6)
    ]  # fmt: skip


def _cn0_scale(cn0_dbhz):
    """Noise scale of `_prompts` for a C/N0 over 1 ms: unit noise over an amplitude sqrt(2 C/N0 T)."""
    return 1.0 / np.sqrt(2.0 * 10 ** (cn0_dbhz / 10) * 1e-3)


def test_bit_sync_keeps_a_strong_prefix_before_a_weak_suffix():
    # 20 s at 45 dB-Hz then 120 s at 28 dB-Hz, where the edge contrast no longer stands out:
    # the sync is decided where it can be, and the bits run on to the end of the data
    bits = rng.integers(0, 2, 7000).astype(np.uint8)
    p = np.concatenate(
        [_prompts(bits[:1000], phase=7, cn0_scale=_cn0_scale(45.0)),
         _prompts(bits[1000:], phase=0, cn0_scale=_cn0_scale(28.0))]
    )  # fmt: skip
    stream = bit_sync(p, start_epoch=0)
    assert stream is not None and stream.phase == 7 and stream.epoch[0] == 7
    assert len(stream.bits) >= 6990
    np.testing.assert_array_equal(stream.bits[:1000], bits[:1000])


def test_bit_sync_starts_after_a_weak_prefix():
    # 60 s at 28 dB-Hz then 20 s at 45 dB-Hz: synced from the strong part, bits exact there
    bits = rng.integers(0, 2, 4000).astype(np.uint8)
    p = np.concatenate(
        [_prompts(bits[:3000], phase=7, cn0_scale=_cn0_scale(28.0)),
         _prompts(bits[3000:], phase=0, cn0_scale=_cn0_scale(45.0))]
    )  # fmt: skip
    stream = bit_sync(p, start_epoch=100)
    assert stream is not None and stream.phase == 7
    j = (stream.epoch - 100 - 7) // 20  # input bit index of every stream bit
    assert j[0] >= 2900 and j[-1] == 3999
    np.testing.assert_array_equal(stream.bits[j >= 3000], bits[j[j >= 3000]])


def test_bit_sync_returns_nothing_when_no_window_agrees_on_the_summed_phase():
    # two windows that each pass the contrast test on different phases, whose summed
    # counts peak on a third phase neither chose: no sync
    edges = (
        [20 * n for n in range(1, 11)] + [20 * n + 1 for n in range(11, 20)]
        + [20 * n + 2 for n in range(100, 110)] + [20 * n + 1 for n in range(110, 119)]
    )  # fmt: skip
    flips = np.zeros(4000)
    flips[edges] = 1
    assert bit_sync(np.where(np.cumsum(flips) % 2 == 0, 1.0, -1.0), 0) is None


def test_frame_sync_prefers_the_earlier_start_over_the_plain_polarity():
    # two clean stretches that both decode: the first complemented, the second plain with
    # its own TOW sequence. The earliest verified start must win whatever its polarity, so
    # the complemented head is decoded and the stream reported inverted; a scan that tried
    # the plain polarity at every position first would return the tail instead
    head = _frame_bits() ^ 1
    tail = _frame_bits(tow0=5054, n_sf=3)
    bits = np.concatenate([head, tail])
    stream = BitStream(bits, np.arange(len(bits)) * 20, 0, 1.0)
    sfs = frame_sync(stream, prn=4)
    assert [s.tow_s for s in sfs] == [5044 * 6 - 6, 5045 * 6 - 6, 5046 * 6 - 6]
    assert stream.inverted is True


def test_frame_sync_decodes_through_a_half_cycle_slip_in_one_tow_sequence():
    # one TOW-continuous frame sequence whose suffix arrives complemented, as after a Costas
    # half-cycle slip mid-stream: parity is invariant under complementing a word together with
    # the two bits it chains from, so the later subframes still decode, in the complemented
    # polarity (their raw bits flipped against the preamble, which the observables read as the
    # half-cycle indicator); the one whose first word chains from the plain tail fails parity
    # and is dropped
    bits = _frame_bits(n_sf=5)  # subframes 1 2 3 1 2 with TOW counts 5044..5048
    bits[900:] ^= 1  # the slip at the start of the fourth subframe
    stream = BitStream(bits, np.arange(len(bits)) * 20, 0, 1.0)
    sfs = frame_sync(stream, prn=4)
    assert [s.tow_s for s in sfs] == [5044 * 6 - 6, 5045 * 6 - 6, 5046 * 6 - 6, 5048 * 6 - 6]
    assert stream.inverted is False
    assert [bool(np.array_equal(s.bits[:8], PREAMBLE)) for s in sfs] == [True, True, True, False]


def test_frame_sync_drops_a_block_with_a_damaged_preamble():
    # four bit errors in the TLM word pass its parity; the block was read, and its first
    # eight bits told the observables that the data sign had turned for 6 s
    bits = _frame_bits(n_sf=4)
    bits[2 * 300 + np.array([0, 2, 3, 7])] ^= 1
    stream = BitStream(bits, np.arange(len(bits)) * 20, 0, 1.0, False)
    sfs = frame_sync(stream, prn=4)
    assert [s.sf_id for s in sfs] == [1, 2, 1]
    assert all(np.array_equal(s.bits[:8], PREAMBLE) for s in sfs)


@pytest.mark.parametrize("zeros", [range(7, 2000, 20), (20, 40, 60, 80, 100)])
def test_bit_sync_takes_no_edge_from_a_zero_prompt(zeros):
    # a prompt of exactly zero has no sign: it was counted as an edge on either side, and
    # zeros at one bit phase passed for the bit edges of a constant sign
    p = np.ones(2000)
    p[list(zeros)] = 0.0
    assert bit_sync(p, 0) is None


def test_bit_sync_finds_the_edges_among_zero_prompts():
    bits = rng.integers(0, 2, 200).astype(np.uint8)
    p = _prompts(bits, phase=7)
    p[rng.choice(len(p), 150, replace=False)] = 0.0  # scattered blanks
    p[7 + 20 * np.arange(0, 200, 9)] = 0.0  # and some on the first epoch of a bit
    stream = bit_sync(p, start_epoch=1500)
    assert stream is not None and stream.phase == 7
    np.testing.assert_array_equal(stream.bits[:200], bits)


def _counts(peak, others, at=7):
    """One window's edge counts: `peak` at one phase and `others` (19 counts) at the rest."""
    counts = np.insert(np.asarray(others, dtype=int), at, peak)
    assert counts.shape == (20,)
    return counts


def test_a_window_is_clear_by_the_two_limits():
    # the peak needs MIN_EDGES edges
    assert window_clear(_counts(5, [0] * 19)) and not window_clear(_counts(4, [0] * 19))
    # and MIN_EDGE_CONTRAST times the mean of the other nineteen: on the limit when nineteen
    # times the peak is three times their sum, here 38 and then 57 edges beside it
    for others, peak in (([2] * 19, 6), ([0, 4] * 9 + [2], 6), ([3] * 19, 9), ([5] * 3 + [3] * 14 + [0] * 2, 9)):
        assert 19 * peak == 3 * sum(others)
        assert window_clear(_counts(peak, others)) and not window_clear(_counts(peak - 1, others))
        more = list(others)
        more[-1] += 1  # one edge more beside the peak
        assert not window_clear(_counts(peak, more))
    assert window_clear(_counts(6, [2] * 19, at=0)) and window_clear(_counts(6, [2] * 19, at=19))
    assert (MIN_EDGES, MIN_EDGE_CONTRAST) == (5, 3.0)


def test_a_header_pair_verifies_in_one_polarity():
    pair = _frame_bits(n_sf=2)
    assert header_pair(pair, 0) == (0, 0, 5044, 1)
    assert header_pair(pair ^ 1, 0) is None  # the caller tries the other polarity itself
    # the second header must carry the next count
    first = encode_subframe(1, 5044, SF1)
    for count, verified in ((5045, True), (5046, False), (5044, False), (5043, False)):
        b = np.concatenate([first, encode_subframe(2, count, SF2)])
        assert (header_pair(b, 0) is not None) == verified, count
    # the count wraps at the end of the week
    last = WEEK_S // 6 - 1
    b = np.concatenate([encode_subframe(3, last, SF3), encode_subframe(1, 0, SF1)])
    assert header_pair(b, 0) == (0, 0, last, 3)
    # the parity of the first word chains from the two bits before it, which stand for zeros
    # where the stream does not hold them
    assert header_pair(np.concatenate([[1], pair]), 1) == (0, 0, 5044, 1)
    assert header_pair(np.concatenate([[0, 0, 0], pair]), 3) == (0, 0, 5044, 1)
    assert header_pair(np.concatenate([[0, 1, 0], pair]), 3) is None
    chained = np.concatenate([[1, 0], _frame_bits(n_sf=2, d29=1)])
    assert header_pair(chained, 2) == (1, 0, 5044, 1)
    # nothing verifies where the stream does not hold the second header in full
    assert header_pair(pair[:359], 0) is None and header_pair(pair[:360], 0) is not None
    assert header_pair(pair, 1) is None and header_pair(pair, -1) is None


def test_a_header_pair_is_what_frame_sync_starts_from():
    # the frame's first word is encoded for two zeros before it
    noise = rng.integers(0, 2, 75).astype(np.uint8)
    bits = np.concatenate([noise, [0, 0], _frame_bits()])
    stream = BitStream(bits, np.arange(len(bits)) * 20, 0, 1.0)
    sfs = frame_sync(stream, prn=4)
    starts = [p for p in range(len(bits)) if header_pair(bits, p) is not None]
    assert starts == [77, 377] and sfs[0].epoch == 77 * 20
    assert header_pair(bits, 77) == (0, 0, 5044, 1) and header_pair(bits, 377)[2:] == (5045, 2)


def test_a_block_with_another_count_is_dropped():
    b = _frame_bits()
    sf = decode_block(b, 0, 0, 0, 4, 5044)
    assert (sf.prn, sf.sf_id, sf.tow_s, sf.epoch) == (4, 1, 5044 * 6 - 6, -1)
    np.testing.assert_array_equal(sf.bits, b[:300])
    # parity is a weak code: a block is taken only with the count its place requires
    assert decode_block(b, 0, 0, 0, 4, 5045) is None and decode_block(b, 0, 0, 0, 4, 5043) is None
    assert decode_block(b, 300, 0, 0, 4, 5045).sf_id == 2
    assert decode_block(b, 300, 0, 0, 4, 5044) is None
    # a block that fails parity is none either, and a block the stream does not hold in full
    bad = b.copy()
    bad[100] ^= 1
    assert decode_block(bad, 0, 0, 0, 4, 5044) is None
    assert decode_block(b, 601, 0, 0, 4, 5046) is None and decode_block(b[:899], 600, 0, 0, 4, 5046) is None
    # the count 0 is the subframe that ends the week
    week_end = encode_subframe(3, 0, SF3)
    assert decode_block(week_end, 0, 0, 0, 4, 0).tow_s == WEEK_S - 6
    assert decode_block(week_end, 0, 0, 0, 4, 1) is None


def _chained(frames):
    """The bits of (ID, TOW count, fields) subframes, each one's parity chained from the last."""
    out, d29, d30 = [], 0, 0
    for sf_id, count, fields in frames:
        out.append(encode_subframe(sf_id, count, fields, d29, d30))
        d29, d30 = int(out[-1][298]), int(out[-1][299])
    return np.concatenate(out)


def test_a_count_past_the_week_s_last_is_no_count():
    # a HOW has room for counts to 131,071 and a week has 100,800 of them: one past the
    # week's last names the time of the count a week of counts lower, and is none
    counts = WEEK_S // 6
    assert counts == 100_800
    b = _chained([(1, 5044, SF1), (2, 5045, SF2), (3, 5046 + counts, SF3), (1, 5047, SF1)])
    assert decode_block(b, 600, int(b[598]), int(b[599]), 4, 5046) is None
    assert decode_block(b, 300, int(b[298]), int(b[299]), 4, 5045).sf_id == 2
    stream = bit_sync(_prompts(b, phase=0, tail=40), 0)
    assert [(s.sf_id, s.tow_s) for s in frame_sync(stream, prn=4)] == [
        (1, 30258), (2, 30264), (1, 30276)
    ]  # fmt: skip
    # nor does it begin a frame: 100,800 and 1 are no week's end, 100,799 and 0 are one
    for count, verified in ((counts, False), (counts - 1, True)):
        b = _chained([(3, count, SF3), (1, (count + 1) % counts, SF1)])
        assert (header_pair(b, 0) is not None) == verified, count
    b = _chained([(2, 5045 + counts, SF2), (3, 5046 + counts, SF3)])
    assert header_pair(b, 0) is None


def test_a_header_pair_needs_one_of_the_five_subframe_ids():
    # the ID is three bits of the HOW; a header that passes parity with 0, 6 or 7 there is
    # not a subframe's
    pair = _frame_bits(n_sf=2)
    for sf_id, verified in ((0, False), (1, True), (5, True), (6, False), (7, False)):
        b = pair.copy()
        how = data_bits(b[30:60], int(b[29]))
        how[19:22] = [sf_id >> 2 & 1, sf_id >> 1 & 1, sf_id & 1]
        b[30:60] = encode_word(how, int(b[28]), int(b[29]))
        pair_at_0 = header_pair(b, 0)
        assert (pair_at_0 is not None) == verified, sf_id
        assert pair_at_0 is None or pair_at_0 == (0, 0, 5044, sf_id)


def test_a_position_before_the_stream_is_not_counted_from_its_end():
    b = _frame_bits()
    assert header_pair(b, 0) is not None and decode_block(b, 0, 0, 0, 4, 5044) is not None
    for p in (-len(b), -1, -300):
        assert header_pair(b, p) is None and decode_block(b, p, 0, 0, 4, 5044) is None
