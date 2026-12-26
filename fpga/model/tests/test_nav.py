"""The navigation data decode of a receiver that runs (`fpgamodel.nav`): on prompts made by
hand, where every decision's dump is known, and on the reference tracks' prompts, where
pyrx's decode of the whole track says what the bits, the subframes and the time are."""

import baseline
import freeze_set
import handmade
import numpy as np
import pytest
from conftest import capture_file
from pyrx.bitsync import SYNC_WINDOW, TOW_COUNTS
from pyrx.gpstime import WEEK_S
from pyrx.lnav import decode_subframe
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


def test_a_header_pair_that_contradicts_the_tag_drops_it():
    # after three subframes the count jumps by one: the next pair of headers names another
    # time for the frame and the tag goes; the pair after it names a frame again
    frames = handmade.subframes(5044, 3) + handmade.subframes(5048, 4, sf_id=4)
    dec, steps = run(handmade.lnav_prompts(frames, PHASE, START))
    dropped = handmade.first_dump(START, 3) + PAIR - 1
    again = handmade.first_dump(START, 4) + PAIR - 1
    assert at(steps, NAV_EV_TAG_DROPPED) == [dropped]
    assert at(steps, NAV_EV_TAG) == [START + PAIR - 1, again]
    assert not any(s.tagged for s in steps[dropped:again]) and steps[again].tagged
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
    with pytest.raises(ValueError, match="no time tag"):
        dec.transmit_ms(restart[0])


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


def test_a_longer_gap_starts_the_decoder_over():
    frames = handmade.subframes(5044, 4)
    prompts = handmade.lnav_prompts(frames, PHASE, START)
    dec = Decoder(4)
    for n in range(15000):
        step = dec.dump(n, int(prompts[n]))
    assert step.tagged
    step = dec.dump(15000 + GAP_LIMIT + 1, 1000)
    assert step.events == NAV_EV_RESTART and step.phase is None and not step.tagged
    assert dec.start == 15000 + GAP_LIMIT + 1


def test_dumps_are_taken_in_order():
    dec = Decoder(4)
    dec.dump(5, 1)
    with pytest.raises(ValueError, match="in order"):
        dec.dump(5, 1)
    with pytest.raises(ValueError, match="in order"):
        dec.dump(3, 1)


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
