import pytest

from tb.conftest import RTL, build, needs_captures, run_cocotb

CASES = [
    "read_id_and_version",
    "lanes_are_high_impedance_when_idle",
    "write_then_read_register",
    "burst_auto_increment_write_and_read",
    "fixed_address_mode",
    "quad_read_and_write_bursts",
    "single_and_quad_frames_interleave",
    "bad_signature_frame_is_ignored_and_counted",
    "sck_at_1_to_4_and_1_to_1_of_the_fabric_clock",
    "sck_at_the_rated_rate_against_the_slow_fabric",
    "first_read_word_is_in_time_at_any_phase_up_to_the_fabric_rate",
    "sck_headroom_at_40_mhz",
    "cs_rise_mid_word_drops_it_and_clears",
    "write_overrun_is_counted_not_corrupted",
    "write_overrun_drops_the_rest_of_the_frame",
    "frame_whose_header_finds_the_queue_full_is_dropped_whole",
    "second_frame_in_a_fabric_stall_is_refused_as_words_of_the_first",
    "valid_write_in_a_fabric_stall_becomes_a_word_of_the_frame_before",
    "frames_during_a_fabric_stall_run_together",
    "read_underrun_is_counted_and_realigns",
    "read_cut_short_after_the_header_leaves_the_next_read_clean",
    "cs_glitch_right_after_the_frame_start_does_not_end_it",
    "cs_glitches_inside_a_frame_do_not_end_it",
    "cs_glitches_on_consecutive_fabric_edges_do_not_end_a_frame",
    "five_fabric_clocks_of_cs_high_separate_frames",
    "write_after_a_cs_gap_of_up_to_six_fabric_clocks",
    "read_after_a_cs_gap_of_up_to_six_fabric_clocks",
    "clocks_after_a_read_s_last_word_change_nothing",
    "reads_fetch_ahead_without_side_effects",
    "soft_reset_clears_link_status",
    "hard_reset_of_one_fabric_clock_clears_link_status",
    "aborted_header_and_read_leave_no_trace",
    "cs_glitch_restarts_the_framing",
    "sample_count_words_are_live",
    "board_sequence_over_spi",
    "board_sequence_over_spi_quad",
    pytest.param("board_sequence_over_spi_recording", marks=needs_captures),
]


SOURCES = ("channel.v", "ch_slot.v", "playback.v", "event_stamp.v", "rx_core.v", "cdc_fifo.v", "spi_slave.v", "rx_spi.v")


@pytest.fixture(scope="module")
def spi_build():
    return build(
        "rx_spi",
        [RTL / name for name in SOURCES],
        {"N_CHANNELS": 1},
    )


@pytest.mark.parametrize("case", CASES)
def test_spi(spi_build, case):
    run_cocotb(spi_build, "rx_spi", "tb.cocotb_spi", case)


def test_spi_pilot_build():
    runner = build(
        "rx_spi",
        [RTL / name for name in SOURCES],
        {"N_CHANNELS": 1, "CODE_LEN": 10230, "DATA_CODE": 1},
    )
    run_cocotb(runner, "rx_spi", "tb.cocotb_spi", "pilot_dump_read_on_four_lanes_and_on_one")
