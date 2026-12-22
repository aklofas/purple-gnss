import pytest

from tb.conftest import SMALL, needs_captures, run_scheduled, schedule

# the board guide's C/A sequence, which every build runs
BOARD_SEQUENCES = [
    "board_sequence_over_spi",
    "board_sequence_over_spi_quad",
    pytest.param("board_sequence_over_spi_recording", marks=needs_captures),
    "board_sequence_on_a_damaged_link_loses_no_dump",
    "board_sequence_on_a_damaged_link_loses_no_dump_quad",
]

CASES = [
    "read_id_and_version",
    "lanes_are_high_impedance_when_idle",
    "write_then_read_register",
    "burst_auto_increment_write_and_read",
    "fixed_address_mode",
    "quad_read_and_write_bursts",
    "single_and_quad_frames_interleave",
    "bad_signature_frame_is_ignored_and_counted",
    "header_single_bit_errors_are_rejected_and_counted",
    "old_format_frames_are_rejected",
    "wrong_signature_under_a_right_check_byte_is_rejected",
    "frames_slipped_by_one_and_two_clocks_are_rejected",
    "count_of_zero_is_256_words",
    "sck_at_1_to_4_and_1_to_1_of_the_fabric_clock",
    "sck_at_the_rated_rate_against_the_slow_fabric",
    "first_read_word_is_in_time_at_any_phase_up_to_the_fabric_rate",
    "sck_headroom_at_40_mhz",
    "cs_rise_mid_word_drops_it_and_clears",
    "write_overrun_is_counted_not_corrupted",
    "write_overrun_drops_the_rest_of_the_frame",
    "frame_whose_header_finds_the_queue_full_is_dropped_whole",
    "second_frame_in_a_fabric_stall_is_ignored",
    "valid_write_in_a_fabric_stall_is_ignored",
    "frames_during_a_fabric_stall_after_the_first_are_ignored",
    "write_single_bit_errors_leave_the_last_word_unlanded",
    "write_ended_inside_its_data_or_crc_counts_once",
    "write_cut_short_is_counted_at_the_next_header_too",
    "step_update_lands_whole_or_not_at_all",
    "good_write_is_never_counted_at_any_phase",
    "write_with_one_clock_more_or_fewer_does_what_its_clocks_say",
    "slipped_write_whose_checks_still_pass_is_written",
    "burst_that_gained_a_clock_is_repaired_from_its_index",
    "read_with_one_clock_more_or_fewer_is_never_taken_wrong",
    "readiness_reads_through_a_hard_reset_are_answered_right_or_not_at_all",
    "long_frames_are_counted_and_addressed_to_their_end",
    "write_ended_inside_its_header_moves_no_counter",
    "clocks_after_a_write_change_nothing",
    "read_crc_and_closing_byte",
    "underrun_returns_the_complemented_crc",
    "underrun_inside_a_burst_complements_the_crc",
    "read_against_silent_lanes_fails_the_check",
    "read_underrun_is_counted_and_realigns",
    "read_cut_short_after_the_header_leaves_the_next_read_clean",
    "read_cut_short_anywhere_leaves_the_next_read_clean",
    "read_in_a_fabric_stall_at_a_frame_end_is_marked",
    "cs_glitch_right_after_the_frame_start_does_not_end_it",
    "cs_glitches_inside_a_frame_do_not_end_it",
    "read_symbols_under_a_cs_pulse_are_lost_and_the_check_says_so",
    "cs_glitches_on_consecutive_fabric_edges_do_not_end_a_frame",
    "five_fabric_clocks_of_cs_high_separate_frames",
    "write_after_a_cs_gap_of_up_to_six_fabric_clocks",
    "read_after_a_cs_gap_of_up_to_six_fabric_clocks",
    "clocks_after_a_read_change_nothing",
    "reads_fetch_exactly_their_words",
    "soft_reset_clears_link_status",
    "link_counters_wrap_and_go_on",
    "hard_reset_of_one_fabric_clock_clears_link_status",
    "aborted_header_and_read_leave_no_trace",
    "cs_glitch_restarts_the_framing",
    "sample_count_words_are_live",
    *BOARD_SEQUENCES,
    "pilot_dump_read_on_four_lanes_and_on_one",
]

# build name: (top level, parameters, cases)
BUILDS = {
    "n1": ("rx_spi", {"N_CHANNELS": 1}, CASES),
    "small": ("rx_spi", {"N_CHANNELS": 1, **SMALL}, BOARD_SEQUENCES),
}


@pytest.mark.parametrize(("build", "case"), schedule(BUILDS))
def test_spi(build, case):
    run_scheduled(BUILDS, "tb.cocotb_spi", build, case)
