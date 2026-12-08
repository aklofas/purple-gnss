import pytest

from tb.conftest import RTL, TB, build, needs_captures, needs_pilot_captures, run_cocotb

HIGH_CODE_RATE = [
    "code_step_just_under_one_chip_per_sample",
    "l5_ratio_at_38_4_msps",
    "l5_ratio_at_24_msps",
    "enable_right_after_phase_load_at_high_code_rates",
]

CASES = [
    "aligned_clean",
    "doppler_and_noise",
    "valid_gaps_do_not_change_dumps",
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
    "iq_samples_in_an_l1_build",
    *HIGH_CODE_RATE,
]

# in a build with 10,230-chip codes and the data code
PILOT_CASES = [
    "pilot_and_data_dumps_match_model",
    "data_chip_at_one_chip_per_sample_across_the_wrap",
    "enable_right_after_phase_load_with_data_code",
    "real_samples_in_a_pilot_build",
    "pilot_gaps_two_periods_per_dump_and_a_disable",
    pytest.param("recording_l5_100ms", marks=needs_pilot_captures),
    pytest.param("recording_e5a_100ms", marks=needs_pilot_captures),
]


@pytest.fixture(scope="module")
def channel_build():
    return build("tb_channel", [RTL / "channel.v", TB / "tb_channel.v"])


@pytest.fixture(scope="module")
def pilot_channel_build():
    parameters = {"CODE_LEN": 10230, "DATA_CODE": 1}
    return build("tb_channel", [RTL / "channel.v", TB / "tb_channel.v"], parameters)


@pytest.mark.parametrize("case", CASES)
def test_channel(channel_build, case):
    run_cocotb(channel_build, "tb_channel", "tb.cocotb_channel", case)


@pytest.mark.parametrize("case", PILOT_CASES)
def test_pilot_channel(pilot_channel_build, case):
    run_cocotb(pilot_channel_build, "tb_channel", "tb.cocotb_channel", case)


def test_channel_20_bit_accumulators_wrap():
    runner = build("tb_channel", [RTL / "channel.v", TB / "tb_channel.v"], {"ACC_W": 20})
    run_cocotb(runner, "tb_channel", "tb.cocotb_channel", "accumulator_wrap")


@pytest.mark.parametrize(
    "case", ["code_len_1024_dumps", "random_code_high_rate_half_chip_1024", *HIGH_CODE_RATE]
)
def test_channel_code_len_1024(case):
    runner = build("tb_channel", [RTL / "channel.v", TB / "tb_channel.v"], {"CODE_LEN": 1024})
    run_cocotb(runner, "tb_channel", "tb.cocotb_channel", case)
