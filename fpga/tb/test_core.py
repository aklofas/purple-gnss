import pytest

from tb.conftest import RTL, build, run_cocotb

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
    "dump_burst_brackets_epoch",
    "integ_register_reads_back_and_clamps",
    "meas_epoch_counts_dumps_at_integ_20",
    "sums_at_integ_20_are_sign_extended_from_25_bits",
    "steps_written_inside_a_long_dump_apply_at_the_next_code_period",
    "reads_stay_whole_when_a_dump_a_strobe_or_an_event_lands_in_them",
    "ch_start_sample_is_the_first_accepted_sample",
    "ch_start_sample_relatches_on_each_enable",
    "code_step_hi_commits_with_the_code_step_write",
    "soft_reset_clears_integ_evt_ctrl_and_the_staged_step",
    "event_stamp_latches_sample_count",
    "event_stamp_counts_close_events_as_missed",
    "event_stamp_falling_edge_and_disable",
    "event_stamp_counts_samples_not_clocks",
    "link_status_reads_the_slave_counters",
    "version_and_build_words",
    "sample_iq_bit_reads_back_and_resets_to_0",
    "dump_block_unused_offsets_read_epoch",
    "measurement_block_at_0x30",
]

# in a build with 10,230-chip codes and the data code, one channel
PILOT_CASES = [
    "version_and_build_words",
    "sample_iq_bit_reads_back_and_resets_to_0",
    "dump_block_unused_offsets_read_epoch",
    "measurement_block_at_0x30",
    "code_write_past_the_code_is_dropped",
    "pilot_dump_burst_matches_model",
    "both_code_memories_load_over_the_bus",
    "soft_reset_in_a_pilot_build",
]


SOURCES = [RTL / "channel.v", RTL / "ch_slot.v", RTL / "playback.v", RTL / "event_stamp.v", RTL / "rx_core.v"]  # fmt: skip


@pytest.fixture(scope="module")
def core_build():
    return build("rx_core", SOURCES, {"N_CHANNELS": 2})  # the board's playback RAM depth


@pytest.fixture(scope="module")
def pilot_core_build():
    return build("rx_core", SOURCES, {"N_CHANNELS": 1, "CODE_LEN": 10230, "DATA_CODE": 1})


@pytest.mark.parametrize("case", CASES)
def test_core(core_build, case):
    run_cocotb(core_build, "rx_core", "tb.cocotb_core", case)


@pytest.mark.parametrize("case", PILOT_CASES)
def test_pilot_core(pilot_core_build, case):
    run_cocotb(pilot_core_build, "rx_core", "tb.cocotb_core", case)


def test_pilot_core_3_channels():
    runner = build("rx_core", SOURCES, {"N_CHANNELS": 3, "CODE_LEN": 10230, "DATA_CODE": 1})
    run_cocotb(runner, "rx_core", "tb.cocotb_core", "pilot_channels_share_the_code_write_path")


def test_core_12_channels():
    runner = build("rx_core", SOURCES, {"N_CHANNELS": 12})
    run_cocotb(runner, "rx_core", "tb.cocotb_core", "last_channel_tracks_like_the_first")


def test_core_16_channels():
    # the map's ceiling, four channel-index bits: channel 15 is decoded and read back
    runner = build("rx_core", SOURCES, {"N_CHANNELS": 16})
    run_cocotb(runner, "rx_core", "tb.cocotb_core", "last_channel_tracks_like_the_first")
