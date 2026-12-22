import pytest

from tb.conftest import SMALL, needs_captures, needs_pilot_captures, run_scheduled, schedule

# the code's length per channel
LENGTH_CASES = [
    "ch_code_len_resets_to_the_memory_size_and_reads_back",
    "ch_code_len_refused_while_enabled_out_of_range_and_below_the_minimum",
    "ch_code_len_taken_zeroes_the_stored_code_phase",
    "code_chip_is_bounded_by_the_channel_s_length",
    "length_then_phase_words_on_consecutive_clocks",
    "soft_reset_returns_ch_code_len_to_the_memory_size",
]

# two sample inputs, a format bit each, a playback memory each
INPUT_CASES = [
    "input_words_read_back_and_reset",
    "input_select_is_taken_only_from_a_write_that_finds_the_channel_disabled",
    "input_select_out_of_range_keeps_the_input_and_takes_the_enable",
    "two_inputs_two_formats_one_start",
    "the_same_with_the_inputs_exchanged",
    "a_channel_moves_to_the_other_input_between_two_runs",
    "playback_rams_have_their_own_cursors",
    "pin_samples_are_registered_once",
]

# the dump service: acknowledgment by count, the tail that names the slot
ACK_CASES = [
    "ack_with_the_right_count_clears_and_a_stale_count_does_not",
    "a_dump_between_the_burst_and_the_ack_stays_pending_and_is_read_next",
    "ack_of_the_last_dump_around_the_landing_of_the_next_leaves_it_pending",
    "a_dump_on_the_clock_of_an_ack_wins",
    "dump_cnt_restarts_at_0_with_a_soft_reset_and_the_first_dump_is_1",
    "dump_tail_follows_the_count_past_255",
    "dump_clear_is_gone",
]
# the integration restart, CH_CTRL bit 1
RESTART_CASES = [
    "integ_restart_bit_reads_0_and_keeps_enable_and_input",
    "restart_written_with_a_disable_and_with_an_enable",
    "length_change_after_a_run_then_restart_gives_whole_dumps",
    "long_integration_starts_on_a_chosen_period_by_restart",
]
ALL_SLOTS = ["last_channel_tracks_like_the_first", "dump_tail_names_its_slot_in_every_slot"]

CASES = [
    "id_version_and_constants",
    "unmapped_reads_zero_writes_ignored",
    "soft_reset_mid_run_keeps_only_the_rams",
    "playback_dumps_match_model",
    "playback_length_clamped_and_zero_is_done",
    "playback_write_past_the_end_is_dropped",
    "playback_end_freezes_channels",
    "pin_source_dumps_match_model",
    "dump_missed_counts_and_values_replace",
    "sample_count_stops_with_global_enable",
    "two_channels_track_two_prns",
    "phase_registers_only_while_disabled",
    "step_pair_commits_on_the_code_step_write",
    "code_chip_out_of_range_is_ignored",
    "code_write_while_enabled_is_ignored",
    "measurement_trigger_captures_all_channels_on_one_sample",
    "measurement_trigger_on_a_periodic_strobe_gets_its_own_strobe",
    "measurement_periodic",
    "meas_period_written_mid_run_counts_from_the_write",
    "meas_seq_counts_strobes_and_guards_the_latch_read",
    "code_write_past_the_code_is_dropped",
    "code_write_address_past_the_end_drops_and_stays",
    "dump_burst_is_head_sums_tail",
    "integ_register_reads_back_and_clamps",
    "meas_dump_cnt_counts_dumps_at_integ_20",
    "sums_at_integ_20_are_sign_extended_from_25_bits",
    "steps_written_inside_a_long_dump_apply_at_the_next_code_period",
    "reads_stay_whole_when_a_dump_a_strobe_or_an_event_lands_in_them",
    "ch_start_sample_is_the_first_accepted_sample",
    "ch_start_sample_relatches_on_each_enable",
    "code_step_hi_commits_with_the_code_step_write",
    "collectors_return_the_dump_and_the_latch_of_the_last_sample",
    "channels_started_apart_on_one_signal_latch_one_carrier_phase",
    "restart_leaves_an_unread_dump_and_its_pending_bit",
    "a_code_step_of_0_at_the_enable_is_left_only_through_a_disable",
    "restart_with_the_enable_after_a_phase_load_inside_the_code",
    "restart_two_clocks_before_a_periods_last_sample_still_ends_that_period",
    "dumps_lost_between_two_read_are_the_step_of_the_count_less_one",
    "spacing_q_written_over_the_bus_moves_the_early_and_late_taps",
    "read_only_words_take_no_write",
    "soft_reset_clears_integ_evt_ctrl_and_the_staged_step",
    "event_stamp_latches_sample_count",
    "event_stamp_counts_close_events_as_missed",
    "event_stamp_falling_edge_and_disable",
    "event_stamp_counts_samples_not_clocks",
    "link_status_reads_the_slave_counters",
    "link_status2_reads_the_slave_s_count",
    "version_and_build_words",
    "build_id_reads_what_the_build_was_given",
    "dump_block_unused_offsets_read_the_tail",
    "measurement_block_at_0x30",
    *LENGTH_CASES,
    # whole 10,230-chip codes with a data code
    "pilot_dump_burst_matches_model",
    "both_code_memories_load_over_the_bus",
    "code_write_cursor_stops_one_past_the_last_word_in_both_memories",
    "soft_reset_in_a_pilot_build",
    "ca_channel_in_the_long_memory_over_the_bus",
    *INPUT_CASES,
    *ACK_CASES,
    *RESTART_CASES,
]

# with 1,023-chip memories and no data code
SMALL_CASES = [
    "version_and_build_words",
    "playback_dumps_match_model",
    "two_channels_track_two_prns",
    "dump_block_unused_offsets_read_the_tail",
    "code_write_past_the_code_is_dropped",
    "code_write_address_past_the_end_drops_and_stays",
    "measurement_block_at_0x30",
    "code_write_to_the_absent_data_memory_is_dropped_and_stays",
    *LENGTH_CASES,
]

# the L1 recording on one input and the L5 band recording on the other, three channels
both_recordings = [needs_captures, needs_pilot_captures]
RECORDING_CASES = [
    pytest.param("e1_code_period_through_the_core", marks=needs_captures),
    pytest.param("recording_l1_on_input_0_l5_and_e5a_on_input_1", marks=both_recordings),
    pytest.param("recording_inputs_exchanged", marks=both_recordings),
]

N3_CASES = [
    "pilot_channels_share_the_code_write_path",
    "ack_burst_serves_many_slots_and_spares_the_ones_not_read",
    "dump_tail_names_its_slot_in_every_slot",
    *RECORDING_CASES,
]

# build name: (top level, parameters, cases)
BUILDS = {
    "n2": ("rx_core", {"N_CHANNELS": 2}, CASES),  # the board's playback RAM depth
    "small": ("rx_core", {"N_CHANNELS": 2, **SMALL}, SMALL_CASES),
    "n3": ("rx_core", {"N_CHANNELS": 3}, N3_CASES),
    # a build that was given its identity word
    "id": (
        "rx_core",
        {"N_CHANNELS": 1, **SMALL, "BUILD_ID": 0x1234_5671},
        ["build_id_reads_what_the_build_was_given"],
    ),
    "n12": ("rx_core", {"N_CHANNELS": 12}, ["last_channel_tracks_like_the_first"]),
    # the last slot of the map's first half: channel 15 is decoded and read back
    "n16": ("rx_core", {"N_CHANNELS": 16}, ALL_SLOTS),
    # two slots of the second half, at 0x2000 and 0x2100
    "n18": (
        "rx_core",
        {"N_CHANNELS": 18, **SMALL},
        ["slots_16_and_17_are_decoded_and_track"],
    ),
    # a memory of exactly 2^CODE_AW chips: its size does not fit the chip index
    "len1024": (
        "rx_core",
        {"N_CHANNELS": 1, "CODE_LEN": 1024, "DATA_CODE": 0},
        ["ch_code_len_resets_to_the_memory_size_and_reads_back"],
    ),
}


@pytest.mark.parametrize(("build", "case"), schedule(BUILDS))
def test_core(build, case):
    run_scheduled(BUILDS, "tb.cocotb_core", build, case)
