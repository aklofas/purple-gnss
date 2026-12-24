import pytest

from tb.conftest import SMALL, TB, needs_captures, needs_pilot_captures, run_scheduled, schedule

HIGH_CODE_RATE = [
    "code_step_just_under_one_chip_per_sample",
    "l5_ratio_at_38_4_msps",
    "l5_ratio_at_24_msps",
    "enable_right_after_phase_load_at_high_code_rates",
]

RESTART_CASES = [
    "restart_on_a_running_channel_dumps_at_the_period_end",
    "restart_with_the_sample_that_ends_a_dump_comes_after_the_dump",
    "restart_while_disabled_zeroes_sums_and_period_count",
    "restart_within_two_clocks_of_a_disable_waits_for_the_pipeline",
    "restart_in_the_clocks_after_an_enable_is_at_once",
    "restart_at_integ_1_changes_nothing",
    "restart_twice_in_a_period_is_once",
    "pending_restart_survives_a_disable_and_an_at_once_restart_drops_it",
]

CASES = [
    "aligned_clean",
    "doppler_and_noise",
    "valid_gaps_do_not_change_dumps",
    "stream_in_slices_equals_one_stream",
    "step_update_one_sample_before_dump",
    "integ_20_dumps_match_model",
    "integ_0_acts_as_1_and_above_20_as_20",
    "integ_change_applies_at_next_dump",
    "started_flags_the_first_accepted_sample_of_each_enable",
    "disable_mid_period_then_resume",
    "load_phase_ignored_while_enabled",
    "spacing_q_half_chip",
    pytest.param("recording_200ms", marks=needs_captures),
    pytest.param("recording_200ms_integ_20", marks=needs_captures),
    "enable_right_after_phase_load",
    "disable_for_one_and_two_clocks",
    "measurement_latch_at_load_guard_and_wrap",
    "random_code_high_rate_half_chip",
    "l5_ratio_with_valid_gaps",
    "measurement_latch_at_l5_ratio",
    *HIGH_CODE_RATE,
    *RESTART_CASES,
]

# with 1,023-chip memories and no data code
SMALL_CASES = [
    "aligned_clean",
    "random_code_high_rate_half_chip",
    "enable_right_after_phase_load",
    "code_step_just_under_one_chip_per_sample",
    "iq_samples_in_an_l1_build",
    *RESTART_CASES,
]

# whole 10,230-chip codes with a data code, and codes shorter than the memory
PILOT_CASES = [
    "pilot_and_data_dumps_match_model",
    "data_chip_at_one_chip_per_sample_across_the_wrap",
    "enable_right_after_phase_load_with_data_code",
    "real_samples_in_a_pilot_build",
    "pilot_gaps_two_periods_per_dump_and_a_disable",
    pytest.param("recording_l5_100ms", marks=needs_pilot_captures),
    pytest.param("recording_e5a_100ms", marks=needs_pilot_captures),
    pytest.param("recording_e1_one_code_period", marks=needs_captures),
    # a code shorter than the memory
    "ca_length_in_the_long_memory",
    "length_1000_not_a_multiple_of_32",
    "length_1024_a_multiple_of_32",
    "length_8184_random_code",
    "minimum_length",
    "length_changed_between_two_runs",
    "measurement_latch_at_the_wrap_of_a_short_code",
]


# build name: (top level, parameters, cases)
BUILDS = {
    "ref": ("tb_channel", {}, [*CASES, *PILOT_CASES]),
    "small": ("tb_channel", SMALL, SMALL_CASES),
    "acc20": ("tb_channel", {"ACC_W": 20}, ["accumulator_wrap"]),
    # a memory of exactly 2^CODE_AW chips
    "len1024": (
        "tb_channel",
        {"CODE_LEN": 1024, "DATA_CODE": 0},
        ["code_len_1024_dumps", "random_code_high_rate_half_chip_1024", *HIGH_CODE_RATE],
    ),
}


@pytest.mark.parametrize(("build", "case"), schedule(BUILDS))
def test_channel(build, case):
    run_scheduled(BUILDS, "tb.cocotb_channel", build, case, (TB / "tb_channel.v",))
