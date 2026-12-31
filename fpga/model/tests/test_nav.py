"""The navigation data decode of a receiver that runs (`fpgamodel.nav`): on prompts made by
hand, where every decision's dump is known, and on the reference tracks' prompts, where
pyrx's decode of the whole track says what the bits, the subframes and the time are."""

from dataclasses import replace

import baseline
import freeze_set
import handmade
import numpy as np
import pytest
from conftest import capture_file
from pyrx.bitsync import SYNC_WINDOW, TOW_COUNTS
from pyrx.gpstime import WEEK_S
from pyrx.lnav import decode_subframe, encode_subframe, encode_word
from pyrx.navdecode import decode_lnav
from pyrx.observables import transmit_times

from fpgamodel import nav
from fpgamodel.loop import GAP_LIMIT
from fpgamodel.nav import (
    BIT_START,
    NAV_EV_BLOCK,
    NAV_EV_PHASE,
    NAV_EV_RESTART,
    NAV_EV_TAG,
    NAV_EV_TAG_DROPPED,
    SUBFRAME_DUMPS,
    WEEK_MS,
    Decoder,
)

FROZEN = "loops/frozen"
PHASE = 7
START = 4007  # the first dump of the first subframe of most cases: 0.5 s after the commit
COMMIT = BIT_START + SYNC_WINDOW - 1  # the dump that closes the first window
PAIR = 7200  # dumps from a subframe's first to the last of the next one's HOW


def run(prompts, prn=4, first=0):
    """A decoder fed `prompts` as dumps `first` on: (the decoder, its step after each)."""
    dec = Decoder(prn)
    return dec, [dec.dump(first + n, int(p)) for n, p in enumerate(prompts)]


def at(steps, bit):
    """The dumps at which the event `bit` came."""
    return [n for n, s in enumerate(steps) if s.events & bit]


def test_the_bit_phase_is_committed_at_the_close_of_the_first_clear_window():
    prompts = handmade.lnav_prompts(handmade.subframes(5044, 1), PHASE, START)
    _, steps = run(prompts)
    assert at(steps, NAV_EV_PHASE) == [COMMIT]
    assert all(s.phase is None for s in steps[:COMMIT])
    assert all(s.phase == PHASE for s in steps[COMMIT:])


def test_a_window_that_is_not_clear_commits_nothing():
    prompts = handmade.lnav_prompts(handmade.subframes(5044, 1), PHASE, START)
    prompts[BIT_START : BIT_START + SYNC_WINDOW] = 1000  # one sign: no edge in the first window
    _, steps = run(prompts)
    assert at(steps, NAV_EV_PHASE) == [COMMIT + SYNC_WINDOW]
    assert steps[-1].phase == PHASE


def test_the_count_begins_at_the_start_dump():
    # five edges at one phase make a window clear. An edge at the start dump itself would
    # need the prompt before it: it is not counted, so four more at its phase are not enough
    prompts = np.full(BIT_START + SYNC_WINDOW, 1000)
    for k in range(3):
        prompts[BIT_START + 40 * k : BIT_START + 20 + 40 * k] = -1000  # edges at 0, 20, ... 100
    _, steps = run(prompts)
    assert at(steps, NAV_EV_PHASE) == [COMMIT] and steps[-1].phase == BIT_START % 20
    prompts[BIT_START + 100 :] = prompts[BIT_START + 99]  # the edge at 100 is gone: 20 to 80
    _, steps = run(prompts)
    assert at(steps, NAV_EV_PHASE) == []


@pytest.mark.parametrize("sign", [1, -1])
def test_the_first_window_is_the_dumps_1500_to_3499(sign):
    # the prompt of dump 1,500 is the first one taken and has none before it, whatever its
    # sign: the edge at dump 1,501 is the first that counts, and with four more it makes
    # the window clear
    prompts = np.full(3500, 1000 * sign)
    for a in (1501, 1541):
        prompts[a : a + 20] *= -1
    prompts[1581:] *= -1  # edges at 1501, 1521, 1541, 1561 and 1581
    _, steps = run(prompts)
    assert at(steps, NAV_EV_PHASE) == [3499] and steps[-1].phase == 1
    # the same prompts a dump sooner: the edge at dump 1,500 is not counted, and four remain
    _, steps = run(np.append(prompts[1:], prompts[-1]))
    assert at(steps, NAV_EV_PHASE) == []


def test_every_window_is_counted_from_nothing():
    # no edge in the first window. Five in the second make it clear, four do not
    second = BIT_START + SYNC_WINDOW
    prompts = np.full(second + SYNC_WINDOW, 1000)
    for a in (10, 50):
        prompts[second + a : second + a + 20] = -1000  # edges at 10, 30, 50 and 70
    _, steps = run(prompts)
    assert at(steps, NAV_EV_PHASE) == []
    prompts[second + 90 :] = -1000  # and at 90
    _, steps = run(prompts)
    assert at(steps, NAV_EV_PHASE) == [COMMIT + SYNC_WINDOW]
    assert steps[-1].phase == (second + 10) % 20


def test_a_prompt_of_zero_has_no_sign():
    # five edges at one phase and, at another, six zeros among positive prompts and six
    # among negative ones: a zero is no edge and the prompt after it is none, whether the
    # zero was received or stands for a lost dump
    prompts = np.full(BIT_START + SYNC_WINDOW, 1000)
    for a in (100, 200):
        prompts[BIT_START + a : BIT_START + a + 20] = -1000
    prompts[BIT_START + 1000 :] = -1000  # edges at 100, 120, 200, 220 and 1000
    zeros = [BIT_START + a + 20 * k for a in (310, 1310) for k in range(6)]
    received = prompts.copy()
    received[zeros] = 0
    _, steps = run(received)
    assert at(steps, NAV_EV_PHASE) == [COMMIT] and steps[-1].phase == BIT_START % 20
    dec = Decoder(4)
    steps = [dec.dump(n, int(p)) for n, p in enumerate(prompts) if n not in zeros]
    assert steps[-1].events == NAV_EV_PHASE and steps[-1].phase == BIT_START % 20


def test_a_count_past_the_week_s_last_is_no_count():
    # the third subframe's HOW says 105,846 where 5,046 is due: the time of 5,046, and no
    # count of a week. Its block is dropped on its own, and the pair of headers it makes
    # with the next subframe names nothing, so the frame and the tag stay
    frames = handmade.subframes(5044, 6)
    frames[2] = (frames[2][0], 5046 + TOW_COUNTS, frames[2][2])
    _, steps = run(handmade.lnav_prompts(frames, PHASE, START))
    blocks = [s.block for s in steps if s.block is not None]
    assert [b.tow_count for b in blocks] == [5044, 5045, 5047, 5048, 5049]
    assert at(steps, NAV_EV_TAG_DROPPED) == [] and len(at(steps, NAV_EV_TAG)) == 1
    assert steps[-1].tagged
    # and such a count names no frame: the pair after it does, a subframe later. The
    # first count past the week's last, where a week's last count is followed by 0,
    # is one of them
    for count in (5044, 0):
        frames = handmade.subframes(count, 5)
        frames[0] = (frames[0][0], count + TOW_COUNTS, frames[0][2])
        _, steps = run(handmade.lnav_prompts(frames, PHASE, START))
        blocks = [s.block for s in steps if s.block is not None]
        assert [b.tow_count for b in blocks] == [count + i for i in (1, 2, 3, 4)]
        assert at(steps, NAV_EV_TAG) == [handmade.first_dump(START, 1) + PAIR - 1]


def test_prompts_of_one_count_carry_the_data():
    frames = handmade.subframes(5044, 3)
    _, steps = run(handmade.lnav_prompts(frames, PHASE, START, amplitude=1))
    assert at(steps, NAV_EV_PHASE) == [COMMIT]
    assert [s.block.first_dump for s in steps if s.block] == [
        handmade.first_dump(START, i) for i in range(3)
    ]


@pytest.mark.parametrize("inverted", [False, True])
def test_a_bit_is_1_where_its_prompts_sum_below_zero(inverted):
    # three bits of the first preamble, the stream's first bit among them, stand on the
    # limit: a 0 is received as 20 prompts that sum to nothing, a 1 as 20 that sum to -1.
    # Received inverted, the 1s and the 0s change places
    start = BIT_START + 7
    frames = handmade.subframes(5044, 3)
    bits = handmade.lnav_bits(frames) ^ int(inverted)
    prompts = handmade.bit_prompts(bits, start)
    for k in (0, 4, 5):
        prompts[start + 20 * k : start + 20 * k + 20] = 0
        prompts[start + 20 * k + 19] = -int(bits[k])
    _, steps = run(prompts)
    blocks = [s.block for s in steps if s.block is not None]
    assert [b.first_dump for b in blocks] == [handmade.first_dump(start, i) for i in range(3)]
    assert steps[-1].inverted == inverted


@pytest.mark.parametrize("start", [BIT_START + 7, BIT_START + 1987, COMMIT + 8])
def test_a_subframe_that_begins_inside_the_window_is_decoded(start):
    # the window's prompts are kept, so the bits begin at the first edge inside it
    frames = handmade.subframes(5044, 3)
    prompts = handmade.lnav_prompts(frames, start % 20, start)
    dec, steps = run(prompts)
    blocks = [s.block for s in steps if s.block is not None]
    assert [b.first_dump for b in blocks] == [handmade.first_dump(start, i) for i in range(3)]
    assert [(b.sf_id, b.tow_count) for b in blocks] == [(f[0], f[1]) for f in frames]
    assert len(dec.kept) == SYNC_WINDOW


def test_the_tag_comes_with_the_second_header_when_the_first_block_decodes():
    frames = handmade.subframes(5044, 3)
    dec, steps = run(handmade.lnav_prompts(frames, PHASE, START))
    tag = START + PAIR - 1
    assert at(steps, NAV_EV_TAG) == [tag]
    assert not steps[tag - 1].tagged and steps[tag].tagged and not steps[tag].inverted
    # until then a step names no dump and no time
    assert all((s.tag_dump, s.tag_ms) == (0, 0) for s in steps[:tag])
    assert (steps[tag].tag_dump, steps[tag].tag_ms) == (START, 1000 * (5044 * 6 - 6))
    assert steps[tag].block.first_dump == START  # the first block, decoded with the pair
    assert at(steps, NAV_EV_BLOCK) == [
        tag,
        START + 2 * SUBFRAME_DUMPS - 1,
        START + 3 * SUBFRAME_DUMPS - 1,
    ]
    assert dec.transmit_ms(START) == 1000 * (5044 * 6 - 6)
    assert dec.transmit_ms(START + 12345) == 1000 * (5044 * 6 - 6) + 12345
    assert dec.transmit_ms(0) == 1000 * (5044 * 6 - 6) - START


def test_the_tag_waits_for_a_block_that_decodes():
    # the block between the two headers is spoiled: the pair verifies and names no time
    # until the next block has decoded
    frames = handmade.subframes(5044, 4)
    dec, steps = run(handmade.lnav_prompts(frames, PHASE, START, spoil=(0,)))
    tag = START + 2 * SUBFRAME_DUMPS - 1
    assert at(steps, NAV_EV_TAG) == [tag]
    assert steps[tag].block.first_dump == START + SUBFRAME_DUMPS
    assert dec.transmit_ms(START) == 1000 * (5044 * 6 - 6)


def test_no_block_decodes_no_tag():
    frames = handmade.subframes(5044, 5)
    _, steps = run(handmade.lnav_prompts(frames, PHASE, START, spoil=range(5)))
    assert at(steps, NAV_EV_TAG) == [] and at(steps, NAV_EV_BLOCK) == []
    assert not steps[-1].tagged


def test_a_block_is_what_pyrx_decodes():
    frames = handmade.subframes(5044, 3)
    _, steps = run(handmade.lnav_prompts(frames, PHASE, START), prn=9)
    for step, (sf_id, count, _) in zip([s for s in steps if s.block], frames):
        b = step.block
        sf = decode_subframe(b.bits, b.d29, b.d30, b.prn)
        want = decode_subframe(
            handmade.lnav_bits([(sf_id, count, handmade.FIELDS[sf_id])]), 0, 0, 9
        )
        assert sf.fields == want.fields and sf.tow_s == want.tow_s and sf.prn == 9
        assert sf.tow_s == (b.tow_count * 6 - 6) % WEEK_S


@pytest.mark.parametrize("bit", [298, 299])
def test_a_block_chains_from_the_two_bits_received_before_it(bit):
    # one of the last two bits of the third subframe is received wrong: that block fails,
    # and so does the fourth, whose first word is checked against the two bits before it
    # as they were received
    frames = handmade.subframes(5044, 5)
    bits = handmade.lnav_bits(frames)
    bits[2 * 300 + bit] ^= 1
    _, steps = run(handmade.bit_prompts(bits, START))
    assert [s.block.first_dump for s in steps if s.block] == [
        handmade.first_dump(START, i) for i in (0, 1, 4)
    ]
    assert at(steps, NAV_EV_TAG_DROPPED) == [] and steps[-1].tagged


@pytest.mark.parametrize("sign", [1, -1], ids=["as sent", "inverted"])
@pytest.mark.parametrize("before, chained", [((1,), (0, 0)), ((1, 0), (1, 0))])
def test_the_first_block_chains_from_the_bits_the_stream_holds_before_it(before, chained, sign):
    # the frame begins at the second or the third bit of the stream. Two bits before it
    # are the two its first word is checked against; one bit is not two, and zeros stand
    # in their place whatever that bit is. Received inverted, they are zeros in the
    # polarity the frame is found in
    start = BIT_START + 7 + 20 * len(before)
    first = encode_subframe(1, 5044, handmade.FIELDS[1], *chained)
    rest = handmade.lnav_bits(handmade.subframes(5045, 2, sf_id=2))
    bits = np.concatenate([np.array(before, dtype=np.uint8), first, rest])
    _, steps = run(sign * handmade.bit_prompts(bits, BIT_START + 7))
    blocks = [s.block for s in steps if s.block is not None]
    assert [b.first_dump for b in blocks] == [handmade.first_dump(start, i) for i in range(3)]
    assert (blocks[0].d29, blocks[0].d30) == chained
    assert decode_subframe(blocks[0].bits, *chained).tow_s == 5044 * 6 - 6


@pytest.mark.parametrize("before", [(0, 1), (1, 0), (1, 1)])
def test_a_first_word_that_does_not_chain_from_the_two_bits_before_it_is_no_header(before):
    # the frame begins at the third bit of the stream and its first word was made to follow
    # two zeros; the stream holds other bits there, either of them or both. That word
    # fails against them, so the first pair of headers names no frame: the second one
    # does, and the first block is not among the decoded ones
    start = BIT_START + 7 + 20 * 2
    frames = handmade.lnav_bits(handmade.subframes(5044, 4))
    bits = np.concatenate([np.array(before, dtype=np.uint8), frames])
    _, steps = run(handmade.bit_prompts(bits, BIT_START + 7))
    named = handmade.first_dump(start, 1) + PAIR - 1
    assert all(s.chain_end == -1 for s in steps[:named]) and steps[named].chain_end == named
    assert at(steps, NAV_EV_TAG) == [named]
    assert [s.block.first_dump for s in steps if s.block] == [
        handmade.first_dump(start, i) for i in (1, 2, 3)
    ]


def test_the_time_goes_on_across_the_end_of_the_week():
    frames = handmade.subframes(0, 3)  # the count 0: the subframe before the week's end
    dec, steps = run(handmade.lnav_prompts(frames, PHASE, START))
    assert steps[-1].tagged
    assert dec.transmit_ms(START) == WEEK_MS - 6000
    assert dec.transmit_ms(START + 5999) == WEEK_MS - 1
    assert dec.transmit_ms(START + 6000) == 0
    blocks = [s.block for s in steps if s.block is not None]
    assert [b.tow_count for b in blocks] == [0, 1, 2]


def test_the_count_wraps_at_the_end_of_the_week():
    frames = handmade.subframes(TOW_COUNTS - 1, 3)
    dec, steps = run(handmade.lnav_prompts(frames, PHASE, START))
    assert [s.block.tow_count for s in steps if s.block] == [TOW_COUNTS - 1, 0, 1]
    assert dec.transmit_ms(START + 6000) == WEEK_MS - 6000


def test_a_turn_of_polarity_keeps_the_tag():
    frames = handmade.subframes(5044, 6)
    turn = handmade.first_dump(START, 3) + 2000  # inside the fourth block, which it spoils
    _, steps = run(handmade.lnav_prompts(frames, PHASE, START, invert_from=turn))
    decoded = {s.block.first_dump: s.inverted for s in steps if s.block}
    assert decoded == {handmade.first_dump(START, i): i > 3 for i in (0, 1, 2, 4, 5)}
    assert at(steps, NAV_EV_TAG_DROPPED) == [] and len(at(steps, NAV_EV_TAG)) == 1
    assert steps[-1].tagged and steps[-1].inverted
    # the block's bits are given with the data polarity applied, and the two bits before
    # it with them
    for b in (s.block for s in steps if s.block):
        assert b.bits[0] == 1 and (b.d29, b.d30) == (0, 0)
        assert decode_subframe(b.bits, b.d29, b.d30).tow_s == (b.tow_count * 6 - 6) % WEEK_S


def test_a_channel_received_inverted_from_the_start():
    frames = handmade.subframes(5044, 3)
    dec, steps = run(-handmade.lnav_prompts(frames, PHASE, START))
    assert steps[-1].tagged and steps[-1].inverted
    assert all(s.inverted and s.block.bits[0] == 1 for s in steps if s.block)
    assert dec.transmit_ms(START) == 1000 * (5044 * 6 - 6)


WORD = 600  # dumps of a word of 30 bits


def test_the_chain_of_words_stands_from_the_frame_s_naming():
    # until a frame is named no word is known; the pair of headers names one, and the
    # twelve words behind it all pass: the chain stands to that dump, and from there on
    # to the last dump of each word as it ends
    frames = handmade.subframes(5044, 3)
    _, steps = run(handmade.lnav_prompts(frames, PHASE, START))
    tag = START + PAIR - 1
    assert all(s.chain_end == -1 for s in steps[:tag])
    for n in range(tag, len(steps)):
        assert steps[n].chain_end == START + (n - START + 1) // WORD * WORD - 1, n


def test_a_word_that_fails_parity_breaks_the_chain_to_the_next_first_word():
    # the fourth word of the third subframe fails. The six words after it pass, and do
    # not stand: what the loop did inside the failed word is not known until a first
    # word, with its preamble, says which way the data lies
    frames = handmade.subframes(5044, 5)
    _, steps = run(handmade.lnav_prompts(frames, PHASE, START, spoil=(2,)))
    third, fourth = handmade.first_dump(START, 2), handmade.first_dump(START, 3)
    held = third + 3 * WORD - 1  # the last dump of the third word
    assert steps[held].chain_end == held
    assert all(s.chain_end == held for s in steps[held : fourth + WORD - 1])
    assert steps[fourth + WORD - 1].chain_end == fourth + WORD - 1
    assert steps[-1].chain_end == len(steps) - 1


def test_a_first_word_that_fails_leaves_the_words_after_it_out_of_the_chain():
    frames = handmade.subframes(5044, 5)
    prompts = handmade.lnav_prompts(frames, PHASE, START)
    third, fourth = handmade.first_dump(START, 2), handmade.first_dump(START, 3)
    prompts[third + 60 : third + 80] *= -1  # one bit of the preamble
    _, steps = run(prompts)
    assert steps[third - 1].chain_end == third - 1
    assert all(s.chain_end == third - 1 for s in steps[third : fourth + WORD - 1])
    assert steps[fourth + WORD - 1].chain_end == fourth + WORD - 1


def test_a_first_word_needs_its_parity_and_the_preamble():
    frames = handmade.subframes(5044, 5)
    third, fourth = handmade.first_dump(START, 2), handmade.first_dump(START, 3)
    # the preamble whole, a data bit after it turned: the parity fails
    bits = handmade.lnav_bits(frames)
    bits[600 + 10] ^= 1
    _, steps = run(handmade.bit_prompts(bits, START))
    assert all(s.chain_end == third - 1 for s in steps[third : fourth + WORD - 1])
    # a bit of the preamble turned and the word encoded anew: the parity passes
    bits = handmade.lnav_bits(frames)
    d29, d30 = int(bits[598]), int(bits[599])
    data = bits[600:624] ^ d30
    data[3] ^= 1
    bits[600:630] = encode_word(data, d29, d30)
    _, steps = run(handmade.bit_prompts(bits, START))
    assert all(s.chain_end == third - 1 for s in steps[third : fourth + WORD - 1])
    assert steps[fourth + WORD - 1].chain_end == fourth + WORD - 1


@pytest.mark.parametrize("bit", range(30))
def test_a_turn_of_half_a_cycle_at_any_bit_of_a_word_breaks_the_chain(bit):
    # the turn begins at bit `bit` of the fifth word of the third subframe: that word
    # fails parity, or the next one where the turn falls between two words (the two bits
    # before a word are in its check). No word that ends after the turn stands until the
    # next subframe's first word, which reads the other polarity
    frames = handmade.subframes(5044, 5)
    third, fourth = handmade.first_dump(START, 2), handmade.first_dump(START, 3)
    turn = third + 4 * WORD + 20 * bit
    _, steps = run(handmade.lnav_prompts(frames, PHASE, START, invert_from=turn))
    read = fourth + WORD - 1
    assert all(s.chain_end < turn for s in steps[:read])
    assert steps[turn].chain_end == third + 4 * WORD - 1
    assert not any(s.inverted for s in steps[:read])
    assert steps[read].chain_end == read and all(s.inverted for s in steps[read:])


def test_a_turn_inside_a_bit_breaks_the_chain():
    frames = handmade.subframes(5044, 5)
    third, fourth = handmade.first_dump(START, 2), handmade.first_dump(START, 3)
    for inside in (1, 9, 10, 11, 19):
        turn = third + 4 * WORD + 20 * 12 + inside
        _, steps = run(handmade.lnav_prompts(frames, PHASE, START, invert_from=turn))
        read = fourth + WORD - 1
        assert all(s.chain_end < turn for s in steps[:read]), inside
        assert steps[read].chain_end == read and steps[read].inverted, inside


def test_a_turn_late_in_a_word_s_last_bit_shows_in_the_next_word():
    # fifteen prompts of the fifth word's last bit come before the turn: the bit reads as
    # sent, the word passes and is taken into the chain, and the sixth word fails
    frames = handmade.subframes(5044, 5)
    third, fourth = handmade.first_dump(START, 2), handmade.first_dump(START, 3)
    turn = third + 4 * WORD + 20 * 29 + 15
    _, steps = run(handmade.lnav_prompts(frames, PHASE, START, invert_from=turn))
    fifth, read = third + 5 * WORD - 1, fourth + WORD - 1
    assert all(s.chain_end == fifth for s in steps[fifth:read])
    assert steps[read].chain_end == read and steps[read].inverted


def test_the_polarity_is_read_at_a_subframe_s_first_word():
    # a turn inside the fourth block: the fifth block's first word reads the polarity,
    # nine words before that block has decoded
    frames = handmade.subframes(5044, 6)
    turn = handmade.first_dump(START, 3) + 2000
    _, steps = run(handmade.lnav_prompts(frames, PHASE, START, invert_from=turn))
    read = handmade.first_dump(START, 4) + WORD - 1
    assert [s.inverted for s in steps[read - 1 : read + 1]] == [False, True]
    assert at(steps, NAV_EV_BLOCK)[-2] == read + 9 * WORD


@pytest.mark.parametrize("sign", [1, -1], ids=["as sent", "inverted"])
def test_a_header_pair_that_contradicts_the_tag_drops_it(sign):
    # after three subframes the count jumps by one: the next pair of headers names another
    # time for the frame and the tag goes; the pair after it names a frame again
    frames = handmade.subframes(5044, 3) + handmade.subframes(5048, 4, sf_id=4)
    dec, steps = run(sign * handmade.lnav_prompts(frames, PHASE, START))
    dropped = handmade.first_dump(START, 3) + PAIR - 1
    again = handmade.first_dump(START, 4) + PAIR - 1
    assert at(steps, NAV_EV_TAG_DROPPED) == [dropped]
    assert at(steps, NAV_EV_TAG) == [START + PAIR - 1, again]
    assert not any(s.tagged for s in steps[dropped:again]) and steps[again].tagged
    # the data polarity goes with the tag and is read again with the next one
    assert all(s.inverted == (sign < 0) for s in steps[START + PAIR - 1 : dropped])
    assert not any(s.inverted for s in steps[dropped:again])
    assert steps[again].inverted == (sign < 0)
    # the chain of words goes with the frame and stands again with the next one
    assert steps[dropped - 1].chain_end == dropped - 1 - (dropped - START) % WORD
    assert all(s.chain_end == -1 for s in steps[dropped:again])
    assert steps[again].chain_end == again
    # the block with the count its place did not require was dropped alone
    assert handmade.first_dump(START, 3) not in [s.block.first_dump for s in steps if s.block]
    assert dec.transmit_ms(handmade.first_dump(START, 4)) == 1000 * (5049 * 6 - 6)


def test_a_header_pair_off_the_frame_drops_the_tag():
    # two frames whose subframes do not begin a whole number of subframes apart; the
    # second carries the counts the first would have gone on with
    first = handmade.lnav_bits(handmade.subframes(5044, 3))
    second = handmade.lnav_bits(handmade.subframes(5047, 3, sf_id=4))
    bits = np.concatenate([first, np.zeros(7, dtype=np.uint8), second])
    _, steps = run(handmade.bit_prompts(bits, START))
    second_at = START + 20 * (len(first) + 7)
    assert at(steps, NAV_EV_TAG_DROPPED) == [second_at + PAIR - 1]
    assert at(steps, NAV_EV_TAG) == [START + PAIR - 1, second_at + SUBFRAME_DUMPS + PAIR - 1]


def shifted(windows: str, back: int = 0) -> np.ndarray:
    """Prompts with the bit edges at PHASE in the first window and then, a window a letter:
    `o` at another phase, `c` at PHASE again, `.` without an edge."""
    rng = np.random.default_rng(3)
    n = BIT_START + SYNC_WINDOW * (1 + len(windows))
    here = handmade.bit_prompts(rng.integers(0, 2, n // 20), PHASE)[:n]
    other = handmade.bit_prompts(rng.integers(0, 2, n // 20), PHASE + 9)[:n]
    out = here.copy()
    for w, kind in enumerate(windows, start=1):
        a = BIT_START + w * SYNC_WINDOW
        out[a : a + SYNC_WINDOW] = {"o": other, "c": here, ".": np.full(n, 1000)}[kind][
            a : a + SYNC_WINDOW
        ]
    return out


def test_three_clear_windows_naming_another_phase_start_the_decoder_over():
    _, steps = run(shifted("oo.oooo"))
    third = BIT_START + 5 * SYNC_WINDOW - 1  # the window that is not clear does not break the row
    assert at(steps, NAV_EV_RESTART) == [third]
    assert steps[third].phase is None and not steps[third].tagged
    # the count starts over at the next dump, and the next clear window commits
    assert at(steps, NAV_EV_PHASE) == [COMMIT, third + SYNC_WINDOW]
    assert steps[-1].phase == (PHASE + 9) % 20


def test_two_such_windows_do_not():
    _, steps = run(shifted("oocooc.oo"))
    assert at(steps, NAV_EV_RESTART) == []
    assert steps[-1].phase == PHASE


def test_a_restart_drops_the_frame_and_the_tag():
    frames = handmade.subframes(5044, 3)
    prompts = handmade.lnav_prompts(frames, PHASE, START)
    tail = shifted("ooo")[BIT_START + SYNC_WINDOW :]
    whole = (len(prompts) - BIT_START) // SYNC_WINDOW * SYNC_WINDOW + BIT_START
    dec, steps = run(np.concatenate([prompts[:whole], tail]))
    restart = at(steps, NAV_EV_RESTART)
    assert len(restart) == 1 and steps[restart[0] - 1].tagged and not steps[restart[0]].tagged
    assert steps[restart[0] - 1].chain_end > 0 and steps[restart[0]].chain_end == -1
    with pytest.raises(ValueError, match="no time tag"):
        dec.transmit_ms(restart[0])


def test_a_block_that_ends_with_the_dump_of_a_restart_is_given():
    # the bits begin where the windows do, so a block's last bit ends at a window's close.
    # From the second block's end on every prompt comes one dump late: the edges name
    # another phase in three windows, and every bit is still read
    start = BIT_START + 2 * SYNC_WINDOW
    prompts = handmade.lnav_prompts(handmade.subframes(5044, 4), start % 20, start)
    late = start + 2 * SUBFRAME_DUMPS
    prompts[late + 1 :] = prompts[late:-1].copy()
    _, steps = run(prompts)
    third = late + 3 * SYNC_WINDOW - 1
    assert at(steps, NAV_EV_RESTART) == [third] and third == late + SUBFRAME_DUMPS - 1
    assert steps[third].events == NAV_EV_BLOCK | NAV_EV_RESTART
    assert steps[third].block.first_dump == late and steps[third].block.tow_count == 5046
    assert steps[third].phase is None and not steps[third].tagged


def test_lost_dumps_count_as_prompts_of_zero():
    frames = handmade.subframes(5044, 4)
    prompts = handmade.lnav_prompts(frames, PHASE, START)
    lost = set(range(9000, 9000 + GAP_LIMIT)) | {COMMIT, 20000, 20001}
    zeroed = prompts.copy()
    zeroed[sorted(lost)] = 0
    _, want = run(zeroed)
    dec = Decoder(4)
    got = {n: dec.dump(n, int(p)) for n, p in enumerate(prompts) if n not in lost}
    for n, step in got.items():
        assert (step.phase, step.tagged, step.tag_dump, step.tag_ms) == (
            want[n].phase, want[n].tagged, want[n].tag_dump, want[n].tag_ms
        ), n  # fmt: skip
    assert got[COMMIT + 1].events & NAV_EV_PHASE
    assert [s.block.first_dump for s in got.values() if s.block] == [
        s.block.first_dump for s in want if s.block
    ]


# No loop gives a decoder a gap past the limit: a loop ends on it, and the record that
# says so is not fed. The three cases below hold the decoder's own bound, for a caller
# that feeds it such a gap all the same.


@pytest.mark.parametrize("start", [START, START - PHASE])
def test_a_longer_gap_starts_the_decoder_over(start):
    # with the bit edges at phase 7 and on the windows' own count, where the committed
    # phase is the first of the twenty
    frames = handmade.subframes(5044, 4)
    prompts = handmade.lnav_prompts(frames, start % 20, start)
    dec = Decoder(4)
    for n in range(15000):
        step = dec.dump(n, int(prompts[n]))
    assert step.tagged
    step = dec.dump(15000 + GAP_LIMIT + 1, 1000)
    assert step.events == NAV_EV_RESTART and step.phase is None and not step.tagged
    assert dec.start == 15000 + GAP_LIMIT + 1


@pytest.mark.parametrize("left", ["an edge counted", "the other sign"])
def test_a_longer_gap_leaves_nothing_of_the_window_under_way(left):
    # the gap comes 30 dumps into the first window, before any bit phase: the decoder
    # starts over without an event. Its new window counts from nothing: an edge counted
    # before the gap is not in it, and the first prompt after the gap has none before it
    # to differ from. So four edges at the window's first phase are four, and not clear;
    # a fifth makes the window clear
    before = np.full(BIT_START + 30, 1000)
    if left == "an edge counted":
        before[BIT_START + 20 :] = -1000  # at the first phase of the window under way
    again = len(before) + GAP_LIMIT + 1
    after = np.full(SYNC_WINDOW, -1000)
    for a in (20, 60):
        after[a : a + 20] = 1000  # edges 20, 40, 60 and 80 dumps after the gap
    for fifth in (False, True):
        if fifth:
            after[100:] = 1000
        dec = Decoder(4)
        steps = [dec.dump(n, int(p)) for n, p in enumerate(before)]
        steps += [dec.dump(again + n, int(p)) for n, p in enumerate(after)]
        assert dec.start == again and steps[len(before)].events == 0
        assert [s.events for s in steps[:-1]] == [0] * (len(steps) - 1)
        assert steps[-1].events == (NAV_EV_PHASE if fifth else 0)
        assert steps[-1].phase == (again % 20 if fifth else None)


@pytest.mark.parametrize("inverted", [False, True])
def test_a_longer_gap_leaves_nothing_of_the_bit_under_way(inverted):
    # the gap comes ten prompts into a bit. After it the first bit of the first preamble
    # stands on the limit, as 20 prompts that sum to -1 for a 1 and to nothing for a 0
    # (received inverted, it is the 0), and the ten prompts before the gap pull the other
    # way: the bit reads as it was sent only if it is summed from nothing
    frames = handmade.subframes(5044, 3)
    bits = handmade.lnav_bits(frames) ^ int(inverted)
    first = handmade.lnav_prompts(frames, PHASE, START)[: COMMIT + 18]
    first[COMMIT + 8 :] = 1000 if bits[0] else -1000
    start = BIT_START + 7
    prompts = handmade.bit_prompts(bits, start)
    prompts[start : start + 20] = 0
    prompts[start + 19] = -int(bits[0])
    dec = Decoder(4)
    steps = [dec.dump(n, int(p)) for n, p in enumerate(first)]
    assert steps[-1].phase == PHASE
    again = len(first) + GAP_LIMIT + 1
    steps = [dec.dump(again + n, int(p)) for n, p in enumerate(prompts[BIT_START:])]
    assert steps[0].events == NAV_EV_RESTART and dec.start == again
    blocks = [s.block for s in steps if s.block is not None]
    assert [b.first_dump for b in blocks] == [
        handmade.first_dump(again + 7, i) for i in range(3)
    ]
    assert steps[-1].inverted == inverted


def test_dumps_are_taken_in_order():
    dec = Decoder(4)
    dec.dump(5, 1)
    with pytest.raises(ValueError, match="in order"):
        dec.dump(3, 1)


def test_the_last_dump_again_is_not_taken():
    # a loop that has ended gives its last result again: the decoder says what it holds
    prompts = handmade.lnav_prompts(handmade.subframes(4801, 3), 7, 4007).tolist()
    plain, again = Decoder(4), Decoder(4)
    blocks = 0
    for n, p in enumerate(prompts):
        want, got = plain.dump(n, p), again.dump(n, p)
        assert replace(got, block=None) == replace(want, block=None)
        assert (got.block is None) == (want.block is None)
        assert again.dump(n, -p) == replace(want, events=0, block=None)
        blocks += want.block is not None
    assert blocks == 3 and want.tagged


def walking() -> np.ndarray:
    """Data bits whose edges move by one dump every 300 dumps."""
    bits = np.random.default_rng(5).integers(0, 2, 600_000 // 19)
    prompts = np.repeat(1000 * (1 - 2 * bits), 20)
    keep = np.ones(len(prompts), dtype=bool)
    keep[::300] = False  # a dump dropped: the edges come a dump sooner from there on
    return prompts[keep][:600_000]


@pytest.mark.parametrize(
    "prompts",
    [
        lambda: np.zeros(600_000, dtype=np.int64),
        lambda: np.full(600_000, 1000),
        lambda: np.random.default_rng(4).choice([-1000, 1000], 600_000),
        walking,
    ],
    ids=["zeros", "one sign", "random signs", "a walking edge"],
)
def test_a_prompt_without_data_gives_nothing(prompts):
    dec = Decoder(4)
    tagged = blocks = 0
    for n, p in enumerate(prompts().tolist()):
        step = dec.dump(n, p)
        tagged += step.tagged
        blocks += step.block is not None
    assert tagged == 0 and blocks == 0
    # the state does not grow with the run
    assert len(dec.kept) == SYNC_WINDOW and len(dec.counts) == 20
    assert len(dec.hist) <= nav.HISTORY_BITS
    assert dec.frame is None


def test_a_walking_edge_does_not_keep_a_bit_phase():
    dec = Decoder(4)
    events = 0
    for n, p in enumerate(walking()[:100_000].tolist()):
        events |= dec.dump(n, p).events
    assert events & NAV_EV_PHASE and events & NAV_EV_RESTART


# The reference tracks


def l1_tracks():
    return [
        freeze_set.track_name(set_name, "L1CA", prn)
        for set_name, prns in (
            ("parked", (4, 16, 18, 26, 27, 29, 31)),
            ("drive", (6, 11, 12, 13, 19, 22, 24)),
        )
        for prn in prns
    ]


def decoded(captures, name):
    """(pyrx's track, its decode of the whole track, the running decode's step per dump)."""
    path = capture_file(captures, f"{FROZEN}/tracks/{name}.track")
    track = baseline.to_track(baseline.read(path))
    dec = Decoder(track.prn)
    steps = [dec.dump(n, p) for n, p in enumerate(track.corr[:, 0].real.tolist())]
    return track, decode_lnav(track), dec, steps


@pytest.mark.needs_captures(FROZEN)
def test_the_tracks_are_the_sets(captures):
    for set_name in freeze_set.SETS:
        acq = baseline.read(capture_file(captures, f"{FROZEN}/acq/{set_name}.acq"))
        names = [n for n in freeze_set.tracks(set_name, acq) if "-L1CA-" in n]
        assert names == [n for n in l1_tracks() if n.startswith(set_name)]


@pytest.mark.needs_captures(FROZEN)
@pytest.mark.parametrize("name", l1_tracks())
def test_the_bits_the_blocks_and_the_time_are_pyrx_s(name, captures):
    track, ln, dec, steps = decoded(captures, name)
    # the bit phase of the first clear window is the one pyrx takes from all of them
    assert ln.stream is not None
    assert steps[-1].phase == int(ln.stream.epoch[0]) % 20
    assert at(steps, NAV_EV_PHASE) == [COMMIT] and at(steps, NAV_EV_RESTART) == []
    # every block is one of pyrx's subframes, none more and none fewer
    blocks = [(s.block, s.inverted) for s in steps if s.block is not None]
    assert [b.first_dump for b, _ in blocks] == [sf.epoch for sf in ln.subframes]
    for (b, inverted), sf in zip(blocks, ln.subframes):
        received = sf.bits ^ int(ln.stream.inverted)
        assert np.array_equal(b.bits ^ int(inverted), received)
        again = decode_subframe(b.bits, b.d29, b.d30, b.prn)
        assert (again.sf_id, again.tow_s, again.fields) == (sf.sf_id, sf.tow_s, sf.fields)
    # a block that decodes ends a standing chain of words, and reads the polarity the
    # chain read at its first word
    tag = at(steps, NAV_EV_TAG)
    for n in at(steps, NAV_EV_BLOCK):
        if [n] != tag:
            assert steps[n].chain_end == n
            # (the first words of the first two blocks were read at the frame's naming)
            assert n - 9 * WORD < tag[0] or steps[n].inverted == steps[n - 9 * WORD].inverted
    assert all(s.chain_end <= n for n, s in enumerate(steps))
    # the tag names pyrx's time for every dump
    assert steps[-1].tagged == bool(ln.subframes)
    assert at(steps, NAV_EV_TAG_DROPPED) == []
    if ln.subframes:
        tt = transmit_times(track, ln)
        for n in (0, 1, len(tt) // 2, len(tt) - 1):
            assert dec.transmit_ms(n) == round(tt[n] * 1000) % WEEK_MS


# the dump with which the tag comes to exist: the second header's last bit on the parked
# set, 7.2 s after the first subframe's first bit; in the drive an obstruction spoils the
# block between the first two headers of PRN 11 and 22, whose tag waits for the next block
TAGS = {
    "parked-L1CA-04": 11693, "parked-L1CA-16": 11687, "parked-L1CA-18": 11694,
    "parked-L1CA-26": 11687, "parked-L1CA-27": 11689, "parked-L1CA-29": 11702,
    "parked-L1CA-31": 11690, "drive-L1CA-11": 19158, "drive-L1CA-22": 19167,
}  # fmt: skip


@pytest.mark.needs_captures(FROZEN)
@pytest.mark.parametrize("name", l1_tracks())
def test_the_tag_comes_when_a_block_stands_behind_the_headers(name, captures):
    _, ln, _, steps = decoded(captures, name)
    tags = at(steps, NAV_EV_TAG)
    if name in TAGS:
        assert tags == [TAGS[name]]
    else:
        assert len(tags) == (1 if ln.subframes else 0)
