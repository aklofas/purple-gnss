from math import pi

import numpy as np
import pytest

from pyrx.ephemeris import Ephemeris
from pyrx.lnav import (
    PREAMBLE,
    assemble_ephemeris,
    data_bits,
    decode_how,
    decode_subframe,
    encode_subframe,
    encode_word,
    parity_ok,
)
from pyrx.synth import SF1, SF2, SF3

# exact multiples of the LSBs (12*2^-30, -1*2^-27, -1*2^-24, 2*2^-24; 56*2^11, -10*2^14,
# -3*2^16, 14*2^16), which is what the broadcast values of 2022-01-14 round to in RINEX
IONO = {
    "alpha0": 12 * 2**-30,
    "alpha1": -(2**-27),
    "alpha2": -(2**-24),
    "alpha3": 2 * 2**-24,
    "beta0": 114688.0,
    "beta1": -163840.0,
    "beta2": -196608.0,
    "beta3": 917504.0,
}


# LSB of every scaled field in the decoded units (IS-GPS-200 Tables 20-I, 20-III and
# 20-X; angles in semicircles become radians); fields not listed are integers
SC = 2**-31 * pi
LSB = {
    "tgd": 2**-31, "toc": 2**4, "af2": 2**-55, "af1": 2**-43, "af0": 2**-31,
    "crs": 2**-5, "delta_n": 2**-43 * pi, "m0": SC, "cuc": 2**-29, "e": 2**-33,
    "cus": 2**-29, "sqrt_a": 2**-19, "toe": 2**4,
    "cic": 2**-29, "omega0": SC, "cis": 2**-29, "i0": SC, "crc": 2**-5, "omega": SC,
    "omega_dot": 2**-43 * pi, "idot": 2**-43 * pi,
    "aodo": 900,
    "alpha0": 2**-30, "alpha1": 2**-27, "alpha2": 2**-24, "alpha3": 2**-24,
    "beta0": 2**11, "beta1": 2**14, "beta2": 2**16, "beta3": 2**16,
}  # fmt: skip


def _quantised(fields, decoded):
    # the encoder rounds to the field's LSB, so a decoded value is within half an LSB of
    # the value given; integer fields are exact
    for k, v in fields.items():
        if k in LSB:
            assert abs(decoded[k] - v) <= 0.5 * LSB[k] * (1 + 1e-12), (k, decoded[k], v)
        else:
            assert decoded[k] == v, k


def test_encode_word_roundtrip_and_parity():
    rng = np.random.default_rng(0)
    d29 = d30 = 0
    for _ in range(50):
        data = rng.integers(0, 2, 24).astype(np.uint8)
        word = encode_word(data, d29, d30)
        assert word.shape == (30,)
        assert parity_ok(word, d29, d30)
        np.testing.assert_array_equal(data_bits(word, d30), data)
        d29, d30 = int(word[28]), int(word[29])


def test_parity_detects_single_bit_error():
    data = np.ones(24, dtype=np.uint8)
    word = encode_word(data, 1, 0)
    for i in range(30):
        bad = word.copy()
        bad[i] ^= 1
        assert not parity_ok(bad, 1, 0), i


@pytest.mark.parametrize("sf_id,fields", [(1, SF1), (2, SF2), (3, SF3)])
def test_subframe_roundtrip(sf_id, fields):
    bits = encode_subframe(sf_id, tow_count=5044, fields=fields)
    assert bits.shape == (300,)
    np.testing.assert_array_equal(bits[:8], PREAMBLE)
    assert int(bits[298]) == 0 and int(bits[299]) == 0
    sf = decode_subframe(bits, 0, 0, prn=4)
    assert sf is not None and sf.sf_id == sf_id and sf.prn == 4
    assert sf.tow_s == 5044 * 6 - 6
    _quantised(fields, sf.fields)


def test_subframe4_page18_roundtrip():
    bits = encode_subframe(4, 5045, dict(page_sv_id=56, **IONO))
    sf = decode_subframe(bits, 0, 0)
    assert sf.sf_id == 4 and sf.fields["page_sv_id"] == 56
    _quantised(IONO, sf.fields)


def _tc(value, nbits):
    return f"{value & ((1 << nbits) - 1):0{nbits}b}"


def _subframe_bits(words):
    """300 transmitted bits from ten 24-character strings of data bits, parity chained."""
    d29 = d30 = 0
    bits = []
    for w in words:
        word = encode_word(np.array([int(c) for c in w], dtype=np.uint8), d29, d30)
        bits.extend(word)
        d29, d30 = int(word[28]), int(word[29])
    return np.array(bits, dtype=np.uint8)


def _page18_words(data_id="01"):
    alpha, beta = (12, -1, -1, 2), (56, -10, -3, 14)
    return [
        "".join(str(b) for b in PREAMBLE) + "0" * 16,  # TLM: preamble, message, reserved
        _tc(5045, 17) + "00" + _tc(4, 3) + "00",  # HOW: TOW count, flags, ID 4, free bits
        data_id + _tc(56, 6) + _tc(alpha[0], 8) + _tc(alpha[1], 8),
        _tc(alpha[2], 8) + _tc(alpha[3], 8) + _tc(beta[0], 8),
        _tc(beta[1], 8) + _tc(beta[2], 8) + _tc(beta[3], 8),
    ] + ["0" * 24] * 5


def test_subframe4_page18_decodes_the_broadcast_layout():
    # Subframe 4 page 18 laid out word by word from IS-GPS-200 Figure 20-1 (sheet 8) and
    # Table 20-X, without the decoder's field table: word 3 carries data ID, SV ID 56,
    # alpha0 and alpha1; word 4 alpha2, alpha3, beta0; word 5 beta1, beta2, beta3; each an
    # 8-bit two's complement. The integers are the GPSA/GPSB values broadcast on
    # 2022-01-14 (12, -1, -1, 2 and 56, -10, -3, 14 in units of the LSB).
    sf = decode_subframe(_subframe_bits(_page18_words()), 0, 0, prn=10)
    assert sf is not None and sf.sf_id == 4 and sf.tow_s == 5045 * 6 - 6
    assert sf.fields["page_sv_id"] == 56
    expect = {
        "alpha0": 12 * 2**-30, "alpha1": -(2**-27), "alpha2": -(2**-24), "alpha3": 2 * 2**-24,
        "beta0": 56 * 2**11, "beta1": -10 * 2**14, "beta2": -3 * 2**16, "beta3": 14 * 2**16,
    }  # fmt: skip
    assert {k: sf.fields[k] for k in expect} == expect


TLM = "".join(str(b) for b in PREAMBLE) + "0" * 16  # preamble, message, reserved


def _how(count, sf_id):
    return _tc(count, 17) + "00" + _tc(sf_id, 3) + "00"  # TOW count, flags, ID, free bits


def test_subframes_1_to_3_decode_the_broadcast_layout():
    # Subframes 1 to 3 laid out word by word from IS-GPS-200 Figure 20-1 (sheets 1 to 3)
    # and Tables 20-I and 20-III, without the decoder's field table, which the round trips
    # share with the encoder. The integers are arbitrary; every field has its own.
    m0, e, root_a = -843906123, 13767345, 2702006490  # 32 bits over two words
    omega0, i0, omega = 1435519021, 656238203, -341782641
    words1 = [
        TLM,
        _how(5044, 1),
        # week, code on L2, URA index, health, the two high bits of the IODC
        _tc(142, 10) + _tc(2, 2) + _tc(5, 4) + _tc(0b100101, 6) + _tc(917 >> 8, 2),
        "1" + "0" * 23,  # L2 P data flag, reserved
        "0" * 24,
        "0" * 24,
        "0" * 16 + _tc(-9, 8),  # reserved, TGD
        _tc(917 & 0xFF, 8) + _tc(1800, 16),  # IODC low bits, toc
        _tc(-3, 8) + _tc(-1234, 16),  # af2, af1
        _tc(-424242, 22) + "00",  # af0, free bits
    ]
    words2 = [
        TLM,
        _how(5045, 2),
        _tc(149, 8) + _tc(-1202, 16),  # IODE, Crs
        _tc(13087, 16) + _tc(m0 >> 24, 8),  # delta n, M0
        _tc(m0, 24),
        _tc(-1074, 16) + _tc(e >> 24, 8),  # Cuc, e
        _tc(e, 24),
        _tc(3114, 16) + _tc(root_a >> 24, 8),  # Cus, square root of A
        _tc(root_a, 24),
        _tc(1800, 16) + "1" + _tc(13, 5) + "00",  # toe, fit interval flag, AODO, free bits
    ]
    words3 = [
        TLM,
        _how(5046, 3),
        _tc(64, 16) + _tc(omega0 >> 24, 8),  # Cic, OMEGA0
        _tc(omega0, 24),
        _tc(-50, 16) + _tc(i0 >> 24, 8),  # Cis, i0
        _tc(i0, 24),
        _tc(8000, 16) + _tc(omega >> 24, 8),  # Crc, omega
        _tc(omega, 24),
        _tc(-22696, 24),  # rate of OMEGA
        _tc(149, 8) + _tc(-420, 14) + "00",  # IODE, IDOT, free bits
    ]
    semi = 2**-31 * pi  # 32-bit angles, semicircles to radians
    expect = [
        {
            "wn": 142, "code_l2": 2, "ura": 5, "health": 37, "iodc": 917, "l2p": 1,
            "tgd": -9 * 2**-31, "toc": 28800, "af2": -3 * 2**-55, "af1": -1234 * 2**-43,
            "af0": -424242 * 2**-31,
        },
        {
            "iode": 149, "crs": -1202 * 2**-5, "delta_n": 13087 * 2**-43 * pi, "m0": m0 * semi,
            "cuc": -1074 * 2**-29, "e": e * 2**-33, "cus": 3114 * 2**-29,
            "sqrt_a": root_a * 2**-19, "toe": 28800, "fit": 1, "aodo": 13 * 900,
        },
        {
            "cic": 64 * 2**-29, "omega0": omega0 * semi, "cis": -50 * 2**-29, "i0": i0 * semi,
            "crc": 250.0, "omega": omega * semi, "omega_dot": -22696 * 2**-43 * pi, "iode": 149,
            "idot": -420 * 2**-43 * pi,
        },
    ]  # fmt: skip
    sfs = []
    for sf_id, (words, fields) in enumerate(zip((words1, words2, words3), expect), start=1):
        sf = decode_subframe(_subframe_bits(words), 0, 0, prn=4)
        assert sf is not None and sf.sf_id == sf_id and sf.tow_s == (5043 + sf_id) * 6 - 6
        assert sorted(sf.fields) == sorted(fields)
        for name, value in fields.items():
            assert sf.fields[name] == pytest.approx(value, rel=1e-15, abs=0), (sf_id, name)
        sfs.append(sf)
    # and the fields no broadcast file is compared in reach the ephemeris under their names
    eph = assemble_ephemeris(sfs)
    assert (eph.code_l2, eph.ura, eph.health, eph.l2p) == (2, 5, 37, 1)
    assert (eph.fit, eph.aodo, eph.wn, eph.iodc, eph.iode) == (1, 11700, 142, 917, 149)


def test_decode_rejects_a_page_whose_data_id_is_not_01():
    # subframes 4 and 5 carry data ID 01 (IS-GPS-200 20.3.3.5.1.1); another value does
    # not describe a page this decoder knows
    assert decode_subframe(_subframe_bits(_page18_words("00")), 0, 0) is None
    assert decode_subframe(_subframe_bits(_page18_words("10")), 0, 0) is None


def test_decode_rejects_bad_parity_and_bad_id():
    bits = encode_subframe(2, 5044, SF2)
    bad = bits.copy()
    bad[100] ^= 1
    assert decode_subframe(bad, 0, 0) is None
    assert decode_subframe(bits, 1, 0) is None  # wrong D29* changes the parity
    assert decode_subframe(encode_subframe(6, 5044, SF2), 0, 0) is None


def test_assemble_ephemeris_requires_matching_iode():
    sfs = [
        decode_subframe(encode_subframe(i, 5044 + i, f), 0, 0, prn=4)
        for i, f in ((1, SF1), (2, SF2), (3, SF3))
    ]
    eph = assemble_ephemeris(sfs)
    assert isinstance(eph, Ephemeris) and eph.prn == 4 and eph.iode == 149
    assert eph.sqrt_a == pytest.approx(SF2["sqrt_a"], rel=1e-9)
    stale = dict(SF3, iode=148)
    sfs[2] = decode_subframe(encode_subframe(3, 5047, stale), 0, 0, prn=4)
    assert assemble_ephemeris(sfs) is None


def test_assemble_ephemeris_keeps_the_last_complete_set():
    sfs = [
        decode_subframe(encode_subframe(i, 5044 + i, f), 0, 0, prn=4)
        for i, f in ((1, SF1), (2, SF2), (3, SF3))
    ]
    # a new data set begins with its subframe 1 at the end of the data: the complete old set stands
    newer = decode_subframe(encode_subframe(1, 5054, dict(SF1, iodc=150)), 0, 0, prn=4)
    assert assemble_ephemeris(sfs + [newer]).iode == 149
    assert assemble_ephemeris([newer] + sfs).iode == 149


def test_decode_how_reads_tow_and_id():
    bits = encode_subframe(2, 5044, SF2)
    assert decode_how(bits[:30], bits[30:60], 0, 0) == (5044, 2)
    assert decode_how(bits[:30], bits[30:60], 1, 0) is None
    bad = bits.copy()
    bad[40] ^= 1
    assert decode_how(bad[:30], bad[30:60], 0, 0) is None


@pytest.mark.parametrize("sf_id, fields", [(1, SF1), (2, SF2), (3, SF3)])
def test_decode_refuses_constant_words_3_to_10(sf_id, fields):
    # an alarm indication of the signal (IS-GPS-200 6.4.6.2.2 c). All zeros pass parity:
    # the HOW ends in two zero bits, and a zero word after them has zero parity
    block = encode_subframe(sf_id, 5045, fields)
    assert decode_subframe(block, 0, 0) is not None
    for value in (0, 1):
        alarm = block.copy()
        alarm[60:] = value
        assert decode_subframe(alarm, 0, 0) is None
        assert decode_subframe(alarm ^ 1, 1, 1) is None  # received inverted
    zeros = block.copy()
    zeros[60:] = 0
    assert all(parity_ok(zeros[30 * w : 30 * w + 30], 0, 0) for w in range(2, 10))


def test_a_zero_third_subframe_gives_no_ephemeris():
    # IODE 0 in all three and zero angles in the third: a usable record before
    first = decode_subframe(encode_subframe(1, 5045, {**SF1, "iodc": 0}), 0, 0, 4)
    second = decode_subframe(encode_subframe(2, 5046, {**SF2, "iode": 0}), 0, 0, 4)
    third = encode_subframe(3, 5047, {**SF3, "iode": 0})
    assert assemble_ephemeris([first, second, decode_subframe(third, 0, 0, 4)]) is not None
    third[60:] = 0
    assert decode_subframe(third, 0, 0, 4) is None


def _with_tlm(block, first8):
    """`block` with its TLM word's first eight data bits replaced, every word's parity good."""
    out = block.copy()
    tlm = np.array(first8 + [0] * 16, dtype=np.uint8)
    out[:30] = encode_word(tlm, 0, 0)
    d29, d30 = int(out[28]), int(out[29])
    how = data_bits(block[30:60], int(block[29])).copy()
    for free in range(4):  # the HOW's two free bits: it must end in two zeros again
        how[22], how[23] = free >> 1, free & 1
        word = encode_word(how, d29, d30)
        if word[28] == 0 and word[29] == 0:
            out[30:60] = word
            return out
    raise AssertionError("no HOW ends in two zeros")


def test_decode_requires_the_preamble():
    block = encode_subframe(3, 5047, SF3)
    same = _with_tlm(block, [1, 0, 0, 0, 1, 0, 1, 1])
    assert decode_subframe(same, 0, 0).fields == decode_subframe(block, 0, 0).fields
    wrong = _with_tlm(block, [0, 1, 0, 0, 1, 0, 1, 1])
    assert parity_ok(wrong[:30], 0, 0) and parity_ok(wrong[30:60], *wrong[28:30])
    assert decode_subframe(wrong, 0, 0) is None
    # four bit errors that pass the parity of the word
    damaged = block.copy()
    damaged[[0, 2, 3, 7]] ^= 1
    assert parity_ok(damaged[:30], 0, 0) and decode_subframe(damaged, 0, 0) is None
    # a block received inverted has the preamble's complement on the wire: it is read
    inverted = decode_subframe(block ^ 1, 1, 1)
    assert inverted is not None and inverted.fields == decode_subframe(block, 0, 0).fields
    assert inverted.bits[:8].tolist() == [0, 1, 1, 1, 0, 1, 0, 0]
