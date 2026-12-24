import numpy as np
import pytest
from pyrx.codes import CA_CHIP_RATE, L5_CHIP_RATE, gps_ca, gps_l5i, gps_l5q
from pyrx.signals import L1_FREQ
from pyrx.signalspec import L5

from fpgamodel.channel import (
    LO_TABLE,
    MASK32,
    Channel,
    Dump,
    Measurement,
    code_step,
    nco_step,
    synthetic_codes,
    synthetic_pilot_codes,
)
from fpgamodel.quantize import code_bits, to_iq_sign, to_sign_mag

FS, F_IF = 24e6, 6.0e6
# at exactly fs/4 with no Doppler the carrier is sampled at four phases only and the
# 3-level LO's quadrature error never averages out, so the default stimulus has Doppler
DOPPLER = 1000.0
PHASE_ALIGNED = 0  # the synthetic carrier is a cosine with phase 0 at sample 0


def _steps(doppler):
    return nco_step(F_IF + doppler, FS), code_step(CA_CHIP_RATE * (1 + doppler / L1_FREQ), FS)


def _channel(prn=7, doppler=DOPPLER, spacing_q=1):
    ch = Channel(code_bits(gps_ca(prn)))
    ch.spacing_q = spacing_q
    ch.set_steps(*_steps(doppler))
    ch.set_phase(PHASE_ALIGNED, 0, 0)
    ch.enabled = True
    return ch


def _aligned(prn=7, doppler=DOPPLER, n=24_000 * 3, cn0=200.0):  # cn0 200: effectively no noise
    codes = synthetic_codes(prn, FS, F_IF, doppler, 0, n, cn0)
    return _channel(prn, doppler), codes


def test_nco_step():
    assert nco_step(FS / 4, FS) == 1 << 30
    assert nco_step(-FS / 4, FS) == 3 << 30
    assert nco_step(6.0e6, 24e6) == 1 << 30


def test_nco_step_rejects_a_full_turn_per_sample():
    with pytest.raises(ValueError):
        nco_step(4e6, 4e6)
    with pytest.raises(ValueError):
        nco_step(-4e6, 4e6)


def test_code_step_is_the_quarter_chip_word_for_l1():
    # chips per sample x 2^34 is quarter chips per sample x 2^32: the L1 words do not change
    for doppler in (0.0, 4321.0, -5000.0):
        rate = CA_CHIP_RATE * (1 + doppler / L1_FREQ)
        assert code_step(rate, FS) == nco_step(4 * rate, FS)


def test_code_step_reaches_l5_and_stops_at_the_sample_rate():
    w = code_step(10.23e6, 38.4e6)
    assert w == round(10.23 / 38.4 * 2**34) and w >> 32 == 1
    with pytest.raises(ValueError):
        code_step(38.4e6, 38.4e6)  # the chip index advances at most once per sample
    with pytest.raises(ValueError):
        code_step(-1.0, 38.4e6)


L5_AT_38_4, L5_AT_24 = round(10.23 / 38.4 * 2**34), round(10.23 / 24 * 2**34)
PILOT_CN0 = 60.0  # dB-Hz: 28 dB in a 1 ms sum, so single dumps can be compared


def _random_code_channel(seed, code_len=1023):
    words = np.random.default_rng(seed).integers(0, 2**32, size=32, dtype=np.uint64)
    return Channel(words, code_len=code_len)


@pytest.mark.parametrize("step", [2**34 - 1, L5_AT_38_4, L5_AT_24, 2**32, 2**32 - 1])
def test_code_phase_follows_the_closed_form(step):
    # chip index and 34-bit fraction after n samples are phase0 + n * step, modulo the code
    # length, and the dumps so far are the code periods completed
    ch = _random_code_channel(seed=1)
    ch.set_steps(0, step)
    ch.set_phase(0, 0x9ABCDEF0, 5)
    ch.enabled = True
    phase0, period, dumps = (5 << 32) | 0x9ABCDEF0, 1023 << 34, 0
    for n in range(1, 5000):
        dumps += ch.step(1) is not None
        total = phase0 + n * step
        assert (ch.chip_q << 32) | ch.code_acc == total % period
        assert dumps == total // period == ch.epoch


def test_set_steps_keeps_34_bits_of_the_code_step():
    ch = _random_code_channel(seed=2)
    ch.set_steps(2**32 + 5, 2**35 + 2**33 + 7)
    assert (ch.carr_step, ch.code_step) == (5, 2**33 + 7)


@pytest.mark.parametrize("step", [2**34 - 1, L5_AT_38_4])
@pytest.mark.parametrize("spacing_q", [1, 2])
def test_taps_at_a_high_code_rate_are_the_chips_a_quarter_or_half_chip_away(step, spacing_q):
    # with a constant sample and a still LO each sum counts chip signs: early and late are
    # the code at the phase plus and minus the spacing
    ch = _random_code_channel(seed=3)
    ch.spacing_q = spacing_q
    ch.set_steps(0, step)
    ch.enabled = True
    n = 1000  # under one code period at either rate
    for _ in range(n):
        assert ch.step(0) is None
    quarters = (np.arange(n) * step) >> 32
    sign = 1 - 2 * ch.code
    for i, d in enumerate((spacing_q, 0, -spacing_q)):
        chips = ((quarters + d) % 4092) >> 2
        assert ch._acc[2 * i] == 2 * int(sign[chips].sum())  # sample +1, LO cos = 2


def test_lo_table_is_a_3_level_circle():
    assert len(LO_TABLE) == 8
    assert LO_TABLE[0] == (2, 1) and LO_TABLE[2] == (-1, 2) and LO_TABLE[6] == (1, -2)
    assert all(c * c + s * s == 5 for c, s in LO_TABLE)


def test_aligned_prompt_peaks_and_early_late_balance():
    ch, codes = _aligned()
    dumps = ch.run(codes)
    assert [d.epoch for d in dumps] == list(range(1, len(dumps) + 1))
    assert len(dumps) in (2, 3)  # 3 ms; the third dump lands on sample 72000 or just after
    d = dumps[1]
    assert d.ip > 2 * 24_000  # hard-limited cosine x 3-level LO: about 3 per sample
    assert abs(d.ie - d.il) < 0.05 * d.ip  # symmetric taps
    assert 0.65 * d.ip < d.ie < 0.85 * d.ip  # 0.25 chip off: about 0.75
    assert abs(d.qp) < 0.1 * d.ip
    assert 23_999 <= d.sample - dumps[0].sample <= 24_001


def test_prompt_angle_is_minus_the_carrier_phase():
    # the replica is exp(-j phase), as in pyrx.correlator: advancing the NCO by an eighth
    # of a cycle turns the prompt by -45 degrees
    _, codes = _aligned()
    for eighths in (1, -1, 2):
        ch = Channel(code_bits(gps_ca(7)))
        ch.set_steps(*_steps(DOPPLER))
        ch.set_phase(eighths * (1 << 29), 0, 0)
        ch.enabled = True
        d = ch.run(codes)[1]
        angle = np.degrees(np.arctan2(d.qp, d.ip))
        assert abs(angle + 45.0 * eighths) < 2.0


def test_wrong_code_correlates_to_nothing():
    ch, codes = _aligned(prn=7)
    other = _channel(prn=9)
    d = other.run(codes)[1]
    assert abs(d.ip) < 0.05 * ch.run(codes)[1].ip


def test_run_matches_step_sample_by_sample():
    ch_a, codes = _aligned(doppler=1234.5, n=50_000, cn0=40.0)
    ch_b = _channel(doppler=1234.5)
    assert ch_a.run(codes) == [d for c in codes if (d := ch_b.step(int(c))) is not None]
    assert (ch_a.carr_acc, ch_a.code_acc, ch_a.chip_q) == (ch_b.carr_acc, ch_b.code_acc, ch_b.chip_q)
    assert ch_a.sample_count == ch_b.sample_count == 50_000


def test_run_in_blocks_matches_run_whole():
    ch_a, codes = _aligned(doppler=-800.0, n=50_000, cn0=45.0)
    whole = ch_a.run(codes)
    first_dump = whole[0].sample
    for split in (first_dump - 1, first_dump, first_dump + 1, 7):
        ch_b = _channel(doppler=-800.0)
        assert ch_b.run(codes[:split]) + ch_b.run(codes[split:]) == whole


def test_shadow_steps_apply_at_dump():
    _, codes = _aligned(n=72_000)
    steady = _channel()
    ref = steady.run(codes)
    changed = _channel()
    early = changed.run(codes[:30_000])
    changed.set_steps(*_steps(3000.0))  # mid period 2: applies at dump 2, used from period 3
    late = changed.run(codes[30_000:])
    assert early + late[:1] == ref[:2]
    at_dump = _channel()  # written one sample before the wrap: still applied at dump 2
    exact = at_dump.run(codes[: ref[1].sample - 1])
    at_dump.set_steps(*_steps(3000.0))
    assert exact + at_dump.run(codes[ref[1].sample - 1 :]) == early + late
    assert (early + late)[2] != ref[2]


def test_default_accumulator_width_is_25():
    assert _channel().acc_w == 25


def test_integ_n_dumps_every_n_periods():
    one, codes = _aligned(n=24_000 * 45)
    twenty = _channel()
    twenty.enabled = False  # written while disabled, so the first dump already has it
    twenty.set_integ(20)
    twenty.enabled = True
    d1, d20 = one.run(codes), twenty.run(codes)
    assert len(d20) == len(d1) // 20 == 2
    assert [d.epoch for d in d20] == [1, 2]
    for name in ("ie", "qe", "ip", "qp", "il", "ql"):
        assert getattr(d20[1], name) == sum(getattr(d, name) for d in d1[20:40])
    assert d20[0].sample == d1[19].sample and d20[1].sample == d1[39].sample
    assert twenty.epoch == 2


def test_integ_change_while_enabled_applies_at_next_dump():
    ch, codes = _aligned(n=24_000 * 10)
    first = ch.run(codes, max_dumps=1)[0]
    ch.set_integ(3)
    assert ch.integ == 1
    second = ch.run(codes[ch.sample_count :], max_dumps=1)[0]
    assert ch.integ == 3
    assert 23_990 < second.sample - first.sample < 24_010  # still one period
    third = ch.run(codes[ch.sample_count :], max_dumps=1)[0]
    assert 3 * 23_990 < third.sample - second.sample < 3 * 24_010


def test_integ_written_while_disabled_applies_at_once():
    ch = _channel()
    ch.enabled = False
    ch.set_integ(5)
    assert ch.integ == 5


def test_disabling_promotes_an_integ_written_while_enabled():
    ch, codes = _aligned()
    ch.run(codes[:1000])
    ch.set_integ(4)
    ch.enabled = False
    assert ch.integ == 4


def test_integ_clamps_to_1_and_20():
    ch = _channel()
    ch.set_integ(0)
    ch.enabled = False
    assert ch.integ == 1
    ch.set_integ(99)
    assert ch.integ == 20


def test_accumulator_wraps_mod_2_20():
    ch = Channel(np.zeros(32, dtype=np.uint32), acc_w=20)  # all chips +1
    ch.set_steps(0, code_step(1023 / 100_000 * FS, FS))  # one period per 100 000 samples
    ch.enabled = True
    dumps = ch.run(np.full(120_000, 0b01, dtype=np.uint8))  # constant +3, LO cos = 2: +6 each
    assert len(dumps) == 1
    d = dumps[0]
    assert d.sample > 87_382  # 6 * 87_382 overflows 20 bits
    assert d.ip == 6 * d.sample - 2**20
    assert d.ie == d.il == d.ip
    assert d.qp == (-3 * d.sample + 2**19) % 2**20 - 2**19  # sin = 1: -3 each, wrapped


def test_disabled_channel_ignores_samples():
    ch, codes = _aligned()
    ch.enabled = False
    before = ch.measurement()
    assert ch.run(codes) == []
    assert ch.step(1) is None
    assert ch.measurement() == before


def test_set_phase_requires_disabled():
    ch, _ = _aligned()
    with pytest.raises(ValueError):
        ch.set_phase(0, 0, 0)


def test_steps_written_while_disabled_take_effect_at_once():
    ch, codes = _aligned()
    ch.enabled = False
    ch.set_steps(*_steps(500.0))
    ch.enabled = True
    ref = _channel(doppler=500.0)
    assert ch.run(codes[:30_000]) == ref.run(codes[:30_000])


def test_spacing_q_0_and_3_behave_as_1():
    _, codes = _aligned()
    ref = _channel(spacing_q=1).run(codes)
    assert _channel(spacing_q=0).run(codes) == ref
    assert _channel(spacing_q=3).run(codes) == ref
    assert _channel(spacing_q=2).run(codes) != ref


def test_half_chip_spacing_lowers_early_and_late():
    _, codes = _aligned()
    quarter = _channel(spacing_q=1).run(codes)[1]
    half = _channel(spacing_q=2).run(codes)[1]
    assert half.ip == quarter.ip
    assert 0.4 * half.ip < half.ie < 0.6 * half.ip


def test_measurement_is_state_before_next_sample():
    ch_a, codes = _aligned(doppler=250.0, n=30_000)
    ch_a.run(codes[:12_345])
    ch_b = _channel(doppler=250.0)
    for c in codes[:12_345]:
        ch_b.step(int(c))
    m = ch_a.measurement()
    assert m == ch_b.measurement()
    assert m == Measurement(ch_b.carr_acc, ch_b.code_acc, ch_b.chip_q, 0, 12_345)
    ch_a.run(codes[12_345:])
    assert ch_a.measurement().epoch == 1


def test_dump_fields():
    d = Dump(1, 2, 3, 4, 5, 6, 7, 8)
    assert (d.epoch, d.ie, d.qe, d.ip, d.qp, d.il, d.ql, d.sample) == (1, 2, 3, 4, 5, 6, 7, 8)


def test_dump_code_frac_is_the_fraction_right_after_the_wrap():
    ch_a, codes = _aligned(doppler=333.0, n=30_000)
    ch_a.run(codes)
    ch_b = _channel(doppler=333.0)
    frac = None
    for c in codes:
        if ch_b.step(int(c)) is not None:
            frac = ch_b.code_acc
    assert frac is not None
    assert ch_a.dump_code_frac == frac == ch_b.dump_code_frac
    assert ch_a.dump_code_frac != ch_a.code_acc  # the block ran on past the dump


def test_run_can_stop_at_the_first_dump():
    ch_a, codes = _aligned(n=72_000)
    ref = _channel().run(codes)
    first = ch_a.run(codes, max_dumps=1)
    assert first == ref[:1]
    assert ch_a.sample_count == ref[0].sample
    rest = ch_a.run(codes[ch_a.sample_count :])
    assert first + rest == ref


def test_disabling_promotes_steps_written_while_enabled():
    # the RTL copies the step inputs into the active NCO steps while disabled; steps written
    # while enabled and then a disable before the next dump must do the same in the model
    _, codes = _aligned(n=72_000)
    ch = _channel()
    ch.run(codes[:10_000])
    ch.set_steps(*_steps(3000.0))  # pending until the next dump
    ch.enabled = False
    ch.enabled = True
    ref = _channel()
    ref.run(codes[:10_000])
    ref.enabled = False
    ref.set_steps(*_steps(3000.0))  # written while disabled: active at once
    ref.enabled = True
    assert ch.run(codes[10_000:]) == ref.run(codes[10_000:])


def test_set_phase_rejects_a_quarter_chip_index_past_the_code():
    ch = Channel(code_bits(gps_ca(7)))
    ch.set_phase(0, 0, 4091)
    with pytest.raises(ValueError):
        ch.set_phase(0, 0, 4092)
    with pytest.raises(ValueError):
        ch.set_phase(0, 0, -1)


def _state(ch: Channel) -> tuple:
    return (
        ch.carr_acc, ch.code_acc, ch.chip_q, ch.epoch, ch.sample_count, ch.carr_step,
        ch.code_step, ch.dump_code_frac, ch.measurement(), tuple(ch._acc), ch._shadow,
        ch.integ, ch._integ_shadow, ch._periods, ch.dump_chip_q, ch._restart,
    )  # fmt: skip


@pytest.mark.parametrize("pilot", [False, True])
@pytest.mark.parametrize("seed", range(8))
def test_run_matches_step_under_random_schedules(seed, pilot):
    # `run` must equal `step` sample for sample whatever the code length, spacing, phase,
    # step words (including a code step of 0), block boundaries, mid-run step and
    # integration-length writes, restarts (running and disabled), disable/phase/enable
    # sequences and `max_dumps` stops:
    # dumps and the whole state. On real samples with one code, and on I/Q samples with a
    # data code beside the pilot's
    rng = np.random.default_rng(seed)
    if pilot:
        code_len = int(rng.choice([10230, 1023, 37]))
        words, data = rng.integers(0, 2**32, size=(2, (code_len + 31) // 32), dtype=np.uint64)
    else:
        code_len = int(rng.choice([1023, 1024, 37]))
        words, data = rng.integers(0, 2**32, size=32, dtype=np.uint64), None
    codes = rng.integers(0, 4, size=40_000, dtype=np.uint8)
    n_q = 4 * code_len

    def random_steps():
        code_step = 0 if rng.random() < 0.1 else int(rng.integers(1, 2 ** int(rng.choice([32, 34]))))
        return int(rng.integers(0, 2**32)), code_step

    def random_phase():
        return int(rng.integers(0, 2**32)), int(rng.integers(0, 2**32)), int(rng.integers(0, n_q))

    a, b = (Channel(words, code_len=code_len, data_bits=data) for _ in range(2))
    spacing, steps, phase = int(rng.integers(0, 4)), random_steps(), random_phase()
    data_sums = False
    for ch in (a, b):
        ch.sample_iq = pilot
        ch.spacing_q = spacing
        ch.set_steps(*steps)
        ch.set_phase(*phase)
        ch.enabled = True
    i = 0
    while i < len(codes):
        block = codes[i : i + int(rng.integers(1, 3000))]
        max_dumps = int(rng.integers(1, 3)) if rng.random() < 0.3 else None
        got = a.run(block, max_dumps=max_dumps)
        assert max_dumps is None or len(got) <= max_dumps
        if got and len(got) == max_dumps:
            assert got[-1].sample == a.sample_count  # stopped right after the dump
        consumed = a.sample_count - b.sample_count
        # and nowhere else: short of the dumps asked for, the whole block was run
        assert consumed == len(block) or len(got) == max_dumps
        expected = [d for c in block[:consumed] if (d := b.step(int(c))) is not None]
        assert got == expected
        assert _state(a) == _state(b)
        data_sums |= any((d.ipd, d.qpd) != (0, 0) for d in got)
        i += consumed
        action = rng.integers(0, 6)
        if action == 4:
            n = int(rng.integers(0, 4))
            a.set_integ(n)
            b.set_integ(n)
        elif action == 0:
            steps = random_steps()
            a.set_steps(*steps)
            b.set_steps(*steps)
        elif action == 1:
            phase = random_phase()
            at_once = rng.random() < 0.5
            for ch in (a, b):
                ch.enabled = False
                if at_once:
                    ch.restart()
                ch.set_phase(*phase)
                ch.enabled = True
        elif action == 5:
            a.restart()
            b.restart()
        assert _state(a) == _state(b)
    assert a.sample_count == len(codes) and data_sums == pilot


def test_numpy_integer_inputs_are_taken_as_python_ints():
    # step words and phases often arrive as numpy integers from acquisition arithmetic; the
    # model must not carry their fixed width into its 32-bit wrap-around sums
    ch_a, codes = _aligned(doppler=1234.5, n=30_000)
    ch_b = Channel(code_bits(gps_ca(7)))
    steps = np.array(_steps(1234.5), dtype=np.uint32)
    ch_b.set_steps(steps[0], steps[1])
    ch_b.set_phase(np.uint32(PHASE_ALIGNED), np.int64(0), np.uint16(0))
    ch_b.enabled = True
    assert ch_b.run(codes) == ch_a.run(codes)
    assert type(ch_b.carr_step) is int and type(ch_b.carr_acc) is int


# ---- 1-bit I/Q samples and the data code ---------------------------------------------


def _pilot_channel(prn=18, data_prn=None, doppler=1500.0, fs=FS):
    data = gps_l5i(prn if data_prn is None else data_prn)
    ch = Channel(code_bits(gps_l5q(prn)), code_len=10230, data_bits=code_bits(data))
    ch.sample_iq = True
    ch.set_steps(nco_step(doppler, fs), code_step(L5_CHIP_RATE * (1 + doppler / L5.carrier), fs))
    ch.set_phase(0, 0, 0)
    ch.enabled = True
    return ch


def _random_pilot_channel(seed):
    rng = np.random.default_rng(seed)
    words = rng.integers(0, 2**32, size=(2, 320), dtype=np.uint64)
    return Channel(words[0], code_len=10230, data_bits=words[1])


def test_iq_mixer_is_the_complex_product_with_the_replica():
    # one sample at each LO phase and each of the four I/Q codes: the sums of a one-sample
    # run are (I + jQ) * (cos - j sin) * chip, with LO_TABLE's cos and sin
    pilot = np.zeros(320, dtype=np.uint32)
    pilot[0] = 1  # chip 0 is -1 (early and prompt at phase 0), the last chip +1 (late)
    data = np.zeros(320, dtype=np.uint32)
    for phase, (cos, sin) in enumerate(LO_TABLE):
        for code in range(4):
            ch = Channel(pilot, code_len=10230, data_bits=data)
            ch.sample_iq = True
            ch.set_phase(phase << 29, 0, 0)
            ch.enabled = True
            assert ch.step(code) is None
            i, q = (-1 if code & 2 else 1), (-1 if code & 1 else 1)
            product = complex(i, q) * complex(cos, -sin)
            mix = (i * cos + q * sin, q * cos - i * sin)
            assert mix == (product.real, product.imag)
            ie, qe, ip, qp, il, ql, ipd, qpd = ch._acc
            assert (il, ql) == (ipd, qpd) == mix
            assert (ie, qe) == (ip, qp) == (-mix[0], -mix[1])


def test_real_mode_is_unchanged_by_the_data_code():
    ch, codes = _aligned(doppler=1234.5, n=72_000, cn0=40.0)
    with_data = Channel(code_bits(gps_ca(7)), data_bits=code_bits(gps_ca(9)))
    with_data.set_steps(*_steps(1234.5))
    with_data.set_phase(PHASE_ALIGNED, 0, 0)
    with_data.enabled = True
    assert (ch.n_sums, with_data.n_sums) == (6, 8)
    plain, both = ch.run(codes), with_data.run(codes)
    assert len(plain) == len(both) >= 2
    for a, b in zip(plain, both, strict=True):
        assert (a.epoch, a.ie, a.qe, a.ip, a.qp, a.il, a.ql, a.sample) == (
            b.epoch, b.ie, b.qe, b.ip, b.qp, b.il, b.ql, b.sample,
        )  # fmt: skip
    assert any((d.ipd, d.qpd) != (0, 0) for d in both)


def test_data_prompt_correlates_with_the_data_code():
    # both components of the synthetic signal have the same amplitude: the data prompt is
    # as large as the pilot's, and another satellite's data code correlates to nothing
    codes = synthetic_pilot_codes(L5, 18, FS, 1500.0, 0, 24_000 * 20 + 100, PILOT_CN0)
    dumps = _pilot_channel().run(codes)
    other = _pilot_channel(data_prn=4).run(codes)
    assert len(dumps) == len(other) == 20
    for d, o in zip(dumps, other, strict=True):
        pilot, data = abs(complex(d.ip, d.qp)), abs(complex(d.ipd, d.qpd))
        assert 10 ** (-3 / 20) < data / pilot < 10 ** (3 / 20)
        assert (o.ip, o.qp) == (d.ip, d.qp)
        assert abs(complex(o.ipd, o.qpd)) < pilot / 5


def test_dump_without_a_data_code_has_zero_data_sums():
    ch, codes = _aligned()
    d = ch.run(codes)[1]
    assert (d.ipd, d.qpd) == (0, 0) and ch.n_sums == 6
    assert Dump(1, 2, 3, 4, 5, 6, 7, 8, 9, 10).qpd == 10


@pytest.mark.parametrize("step", [L5_AT_24, L5_AT_38_4])
def test_run_matches_step_on_iq_samples_with_a_data_code(step):
    n = round(3e-3 * 10.23e6 * 2**34 / step)  # 3 ms
    codes = np.random.default_rng(5).integers(0, 4, size=n, dtype=np.uint8)
    a, b = _random_pilot_channel(seed=6), _random_pilot_channel(seed=6)
    for ch in (a, b):
        ch.sample_iq = True
        ch.set_steps(0x1234_5678, step)
        ch.set_phase(0x9000_0000, 0x4000_0000, 4 * 10_000 + 1)
        ch.enabled = True
    dumps = a.run(codes)
    assert dumps == [d for c in codes if (d := b.step(int(c))) is not None]
    assert len(dumps) == 3 and any((d.ipd, d.qpd) != (0, 0) for d in dumps)
    assert _state(a) == _state(b)


@pytest.mark.parametrize("step", [L5_AT_38_4, L5_AT_24])
@pytest.mark.parametrize("iq", [False, True])
def test_data_chip_follows_the_closed_form(step, iq):
    # with a constant sample and a still LO each sample adds the data chip's sign times a
    # constant to the data sum: the chip used on sample n is the one at the chip index
    ch = _random_pilot_channel(seed=7)
    ch.sample_iq = iq
    ch.set_steps(0, step)
    phase0 = ((4 * 10_100 + 3) << 32) | 0x9ABC_DEF0  # the code ends within the run
    ch.set_phase(0, phase0 & MASK32, phase0 >> 32)
    ch.enabled = True
    mix_i = 3 if iq else 2  # sample +1 (+1 +1j) times the LO's cos 2 (and sin 1)
    data_sign = 1 - 2 * ch.data
    wraps = 0
    for n in range(2000):
        before = ch._acc[6]
        d = ch.step(0)
        after = ch._acc[6] if d is None else d.ipd
        wraps += d is not None
        chip = ((phase0 + n * step) >> 34) % 10230
        assert after - before == mix_i * data_sign[chip], n
    assert wraps == 1


# ---- a code shorter than its memory, and the integration restart ------------------------
PERIOD = 2000  # samples per code period of the channels below
SUMS = ("ie", "qe", "ip", "qp", "il", "ql")


def _fast_channel(integ=1, seed=72):
    ch = _random_code_channel(seed)
    ch.set_steps(round(0.3 * 2**32), round(1023 / PERIOD * 2**34))
    ch.set_phase(0, 0, 0)
    ch.set_integ(integ)
    ch.enabled = True
    return ch


def _samples(n, seed=73):
    return np.random.default_rng(seed).integers(0, 4, size=n, dtype=np.uint8)


def _sums(dumps):
    return [sum(getattr(d, name) for d in dumps) for name in SUMS]


def test_a_code_shorter_than_its_memory_is_the_channel_of_that_length():
    # memories of 320 words holding a 1,023-chip code in their first 32: whatever the rest
    # holds, bit 1,023 of the 32nd word included, the dumps are those of the 32 words alone
    rng = np.random.default_rng(71)
    words = rng.integers(0, 2**32, size=(2, 320), dtype=np.uint64)
    other = words.copy()
    other[:, 32:] = rng.integers(0, 2**32, size=(2, 288), dtype=np.uint64)
    other[:, 31] ^= np.uint64(1 << 31)
    codes = _samples(60_000)
    dumps = []
    for memory in (words, other, words[:, :32]):
        ch = Channel(memory[0], code_len=1023, data_bits=memory[1])
        ch.set_steps(*_steps(DOPPLER))
        ch.set_phase(0, 0, 0)
        ch.enabled = True
        dumps.append(ch.run(codes))
    assert dumps[0] == dumps[1] == dumps[2] and len(dumps[0]) == 2
    assert all((d.ipd, d.qpd) != (0, 0) for d in dumps[0])


def test_restart_on_a_running_channel_ends_the_integration_with_the_period_under_way():
    codes = _samples(30 * PERIOD)
    ones = _fast_channel().run(codes)  # a dump at every period's end
    ch = _fast_channel(integ=20)
    assert ch.run(codes[: 3 * PERIOD + PERIOD // 2]) == []
    ch.restart()
    first, second = ch.run(codes[ch.sample_count :])
    # the fourth period, under way at the restart, ends the integration: four periods
    assert (first.epoch, first.sample) == (1, ones[3].sample)
    assert _sums([first]) == _sums(ones[:4])
    # and the next one is twenty whole periods
    assert (second.epoch, second.sample) == (2, ones[23].sample)
    assert _sums([second]) == _sums(ones[4:24])


def test_restart_takes_a_new_integ_at_its_dump():
    codes = _samples(15 * PERIOD)
    ones = _fast_channel().run(codes)
    ch = _fast_channel(integ=20)
    ch.run(codes[: PERIOD + PERIOD // 2])
    ch.set_integ(5)
    ch.restart()
    dumps = ch.run(codes[ch.sample_count :])
    assert [d.sample for d in dumps] == [ones[i].sample for i in (1, 6, 11)]
    assert _sums(dumps[1:2]) == _sums(ones[2:7])


def test_restart_on_a_disabled_channel_zeroes_the_sums_and_the_period_count():
    codes = _samples(12 * PERIOD)
    ran = 2 * PERIOD + PERIOD // 2
    rest = codes[ran:]
    fresh = _fast_channel(integ=4).run(rest)

    def again(restart: bool):
        ch = _fast_channel(integ=4)
        assert ch.run(codes[:ran]) == []
        ch.enabled = False
        if restart:
            ch.restart()
        ch.set_phase(0, 0, 0)
        ch.enabled = True
        return ch.run(rest)

    dumps = again(restart=True)
    assert len(dumps) == len(fresh) == 2
    # four whole periods from the enable, as a channel that never ran
    assert [(d.epoch, d.sample - ran, _sums([d])) for d in dumps] == [
        (d.epoch, d.sample, _sums([d])) for d in fresh
    ]
    # without it the two and a half periods before are still counted and summed
    carried = again(restart=False)
    assert carried[0].sample - ran < fresh[0].sample and _sums(carried[:1]) != _sums(fresh[:1])


def test_restart_on_a_disabled_channel_zeroes_the_data_code_s_sums_too():
    words, data = np.random.default_rng(74).integers(0, 2**32, size=(2, 32), dtype=np.uint64)
    codes = _samples(6 * PERIOD)
    ran = PERIOD + PERIOD // 2

    def channel():
        ch = Channel(words, code_len=1023, data_bits=data)
        ch.set_steps(round(0.3 * 2**32), round(1023 / PERIOD * 2**34))
        ch.set_integ(2)
        ch.enabled = True
        return ch

    fresh = channel().run(codes[ran:])
    ch = channel()
    assert ch.run(codes[:ran]) == [] and 0 not in ch._acc[6:]  # the data sums are under way
    ch.enabled = False
    ch.restart()
    ch.set_phase(0, 0, 0)
    ch.enabled = True
    dumps = ch.run(codes[ran:])
    assert len(dumps) == len(fresh) == 2 and all(d.ipd and d.qpd for d in fresh)
    assert [(d.ipd, d.qpd) for d in dumps] == [(d.ipd, d.qpd) for d in fresh]


@pytest.mark.parametrize("integ", [1, 20])
def test_restart_twice_in_a_period_is_once_and_at_integ_1_changes_nothing(integ):
    codes = _samples(25 * PERIOD)
    once, twice = _fast_channel(integ), _fast_channel(integ)
    once.run(codes[: PERIOD // 4])
    twice.run(codes[: PERIOD // 4])
    once.restart()
    twice.restart()
    twice.run(codes[PERIOD // 4 : PERIOD // 2])
    twice.restart()
    once.run(codes[PERIOD // 4 : PERIOD // 2])
    dumps = once.run(codes[PERIOD // 2 :])
    assert dumps == twice.run(codes[PERIOD // 2 :])
    plain = _fast_channel(integ).run(codes)
    if integ == 1:
        assert dumps == plain  # every period ends an integration anyway
    else:
        assert dumps[0].sample < plain[0].sample and len(dumps) == 2


def test_a_pending_restart_survives_a_disable_and_an_at_once_restart_clears_it():
    codes = _samples(24 * PERIOD)
    ones = _fast_channel().run(codes)
    ran = PERIOD + PERIOD // 2

    def resume(at_once: bool):
        ch = _fast_channel(integ=20)
        ch.run(codes[:ran])
        ch.restart()  # waits for the end of the second period
        ch.enabled = False
        if at_once:
            ch.restart()  # disabled: zeroes now, and nothing is left waiting
        ch.enabled = True
        return ch.run(codes[ran:])

    assert resume(at_once=False)[0].sample == ones[1].sample
    # zeroed in the second period, so twenty period ends from there: the 21st of the run
    (dump,) = resume(at_once=True)
    assert (dump.epoch, dump.sample) == (1, ones[20].sample)


@pytest.mark.parametrize("doppler", [0.0, 1234.5])
def test_the_opposite_step_gives_the_conjugate_sums_from_the_complemented_phase(doppler):
    # a real input holds both signs of a frequency. A channel at the opposite carrier step
    # sums the conjugate exactly when its phase word starts as the complement of the
    # other's: the two phases then stay complements, and the oscillator's eight steps are
    # mirror images. From the negated phase, which is one count of the word away, the two
    # differ at the samples whose phase is exactly on a boundary between two steps: from
    # phase 0 that is sample 0 and few others with a Doppler, and every sample at a quarter
    # of the sample rate
    codes = np.random.default_rng(5).integers(0, 4, size=5 * 24_000, dtype=np.uint8)
    carrier, code = _steps(doppler)

    def dumps(carr_step, carr_phase):
        ch = Channel(code_bits(gps_ca(7)))
        ch.set_steps(carr_step, code)
        ch.set_phase(carr_phase, 0, 0)
        ch.enabled = True
        return ch.run(codes)

    def apart(a, b):
        return max(
            abs(x - y) for one, two in zip(a, b, strict=True)
            for x, y in zip((one.ie, one.ip, one.il, -one.qe, -one.qp, -one.ql),
                            (two.ie, two.ip, two.il, two.qe, two.qp, two.ql), strict=True)
        )  # fmt: skip

    for phase in (0, 0x1234_5678):
        signal = dumps(carrier, phase)
        assert len(signal) >= 4
        assert apart(signal, dumps(-carrier & MASK32, ~phase & MASK32)) == 0
    negated = apart(dumps(carrier, 0), dumps(-carrier & MASK32, 0))
    assert negated > 200 if doppler == 0.0 else 0 < negated <= 6


def test_steps_written_a_sample_after_the_wrap_wait_a_period_and_the_last_written_count():
    # a code of four chips: a period is 16 samples at the code step 2^32, 8 at 2^33 and 32
    # at 2^31. Three unequal pairs of step words: the first written one sample before the
    # first period's last, the second one sample after the second period's last and
    # replaced by the third before that period ends
    first, second, third = (0x1000_0000, 1 << 33), (0x2000_0000, 1 << 31), (0x3000_0000, 1 << 32)
    ch = Channel(np.array([0]), code_len=4)
    ch.set_steps(0x0100_0000, 1 << 32)
    ch.enabled = True
    zeros = np.zeros(64, dtype=np.uint8)
    dumps, phases = [], []

    def run(n):
        for _ in range(n):
            dumps.extend(ch.run(zeros[:1]))
            phases.append(ch.carr_acc)

    run(15)
    ch.set_steps(*first)  # in time for the dump at sample 16: in force from there
    run(1 + 8 + 1)
    ch.set_steps(*second)  # one sample after the dump at sample 24: waits for the next
    run(3)
    ch.set_steps(*third)  # and never comes into force
    run(20)
    assert [d.sample for d in dumps] == [16, 24, 32, 48]
    # the carrier phase after each sample, from the steps in force piece by piece
    phase, expected = 0, []
    for samples, step in ((16, 0x0100_0000), (16, first[0]), (16, third[0])):
        for _ in range(samples):
            phase = (phase + step) & MASK32
            expected.append(phase)
    assert phases == expected and phases[33] == 0x7000_0000


BOARD_FS = 38.4e6
TONE_PERIOD = 4096  # samples of the four-chip code at the code step 2^24
TONE_OFFSET = 10 * BOARD_FS / TONE_PERIOD  # ten whole turns in a period


def _tone_prompt(codes, freq, iq=False) -> float:
    """The size of the first prompt sum of a channel at the carrier `freq` on `codes`."""
    ch = Channel(np.array([0]), code_len=4)
    ch.sample_iq = iq
    ch.set_steps(nco_step(freq, BOARD_FS), 1 << 24)
    ch.enabled = True
    d = ch.run(codes)[0]
    assert d.sample == TONE_PERIOD
    return abs(complex(d.ip, d.qp))


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("f_if", [5.25e6, -6.75e6])
@pytest.mark.parametrize("threshold", [None, 0.5])
def test_a_real_tone_through_the_quantizer_is_found_at_its_own_offset(f_if, sign, threshold):
    # the board's two real formats, the second with the spectrum inverted: a tone at the
    # intermediate frequency plus an offset of either sign, through the 2-bit quantizer
    k = np.arange(TONE_PERIOD)
    tone = f_if + sign * TONE_OFFSET
    codes = to_sign_mag(np.cos(2 * np.pi * tone * k / BOARD_FS + 0.3), threshold)
    found = _tone_prompt(codes, tone)
    assert found > 13_000
    # the offset of the other sign finds nothing; the tone's own negative is the same real
    # signal and finds the same
    assert _tone_prompt(codes, f_if - sign * TONE_OFFSET) < 0.005 * found
    assert abs(_tone_prompt(codes, -tone) - found) < 0.001 * found


@pytest.mark.parametrize("sign", [1, -1])
def test_a_complex_tone_through_the_quantizer_is_found_at_its_own_sign(sign):
    # one bit a part: the sign of the frequency is in the samples, and exchanging the two
    # parts turns it
    k = np.arange(TONE_PERIOD)
    x = np.exp(2j * np.pi * sign * TONE_OFFSET * k / BOARD_FS + 0.3j)
    codes = to_iq_sign(x)
    found = _tone_prompt(codes, sign * TONE_OFFSET, iq=True)
    assert found > 11_000 and _tone_prompt(codes, -sign * TONE_OFFSET, iq=True) < 0.001 * found
    exchanged = to_iq_sign(x.imag + 1j * x.real)
    assert _tone_prompt(exchanged, sign * TONE_OFFSET, iq=True) < 0.001 * found
    assert _tone_prompt(exchanged, -sign * TONE_OFFSET, iq=True) > 11_000


def test_a_step_in_amplitude_under_a_threshold_of_the_whole_array_and_a_fixed_one():
    # a real tone four times larger in its second period. The threshold of the whole array
    # (its standard deviation, 2.06) is above every sample of the first period: all of them
    # are of size 1 there. A threshold fixed at the first period's deviation gives that
    # period its two sizes, as an array of the first period alone would
    k = np.arange(2 * TONE_PERIOD)
    tone = 5.25e6 + TONE_OFFSET
    x = np.cos(2 * np.pi * tone * k / BOARD_FS + 0.3) * np.where(k < TONE_PERIOD, 1.0, 4.0)
    whole, fixed = to_sign_mag(x), to_sign_mag(x, float(np.std(x[:TONE_PERIOD])))
    assert set(whole[:TONE_PERIOD].tolist()) == {0, 2} and set(fixed[:TONE_PERIOD].tolist()) == {0, 1, 2, 3}
    assert fixed[:TONE_PERIOD].tolist() == to_sign_mag(x[:TONE_PERIOD]).tolist()
    small, large = _tone_prompt(whole, tone), _tone_prompt(fixed, tone)
    assert 5_500 < small < 5_700 and 13_000 < large < 13_700
