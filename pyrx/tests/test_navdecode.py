import numpy as np
import pytest
from test_lnav import TLM, _how, _page18_words, _tc

from pyrx.ephemeris import Ionosphere
from pyrx.lnav import decode_subframe, encode_subframe, encode_word
from pyrx.navdecode import (
    LnavResult,
    decode_lnav,
    ephemerides_by_prn,
    ephemerides_with_tow,
    ionosphere_of,
    tow1_by_prn,
)
from pyrx.samples import ArraySamples
from pyrx.synth import SF1, SF2, SF3, frame, synth_l1ca
from pyrx.tracking import track_l1ca

FS = 2.5e6


@pytest.mark.parametrize("invert", [False, True])
def test_decode_synthetic_frame(invert):
    bits = frame()
    lead = np.zeros(100, dtype=np.uint8)  # 2 s of zeros covers pull-in before the frame
    seq = np.concatenate([lead, bits])
    n = int(FS * (len(seq) * 0.020 + 0.1))
    x = synth_l1ca(4, FS, 0.0, 800.0, 500, n, 45.0, True, bits=seq)
    if invert:
        x = -x
    r = track_l1ca(ArraySamples(x, FS), 0.0, 4, 500 / FS, 800.0, 45.0)
    res = decode_lnav(r)
    assert [s.sf_id for s in res.subframes] == [1, 2, 3]
    assert res.ephemeris is not None and res.ephemeris.iode == 149
    assert res.ephemeris.af0 == pytest.approx(SF1["af0"], rel=1e-6)
    # first bit of subframe 1 starts 100 bits after the code offset: epoch index 2000
    assert abs(res.subframes[0].epoch - 2000) <= 1
    assert res.subframes[0].tow_s == 5044 * 6 - 6


def _stream_bits(words):
    """The transmitted bits of whole subframes, ten 24-character words of data bits each,
    parity chained. Bits 23 and 24 of words 2 and 10 are found by trial so that the word's
    parity ends in 00, as they are broadcast (IS-GPS-200 20.3.3.2): the next word, and
    with it the next preamble, is then sent as it stands."""
    d29 = d30 = 0
    bits = []
    for k, w in enumerate(words):
        tails = ("00", "01", "10", "11") if k % 10 in (1, 9) else (w[22:],)
        for tail in tails:
            data = np.array([int(c) for c in w[:22] + tail], dtype=np.uint8)
            word = encode_word(data, d29, d30)
            if len(tails) == 1 or not (word[28] or word[29]):
                break
        else:
            raise AssertionError(f"word {k}: no pair of free bits closes the parity")
        bits.extend(word)
        d29, d30 = int(word[28]), int(word[29])
    return np.array(bits, dtype=np.uint8)


@pytest.mark.parametrize("page_sv_id", [56, 57])
def test_decode_lnav_gives_the_ionosphere_of_page_18_alone(page_sv_id):
    # the page laid out by hand (test_lnav), then a page of subframe 5, as a signal: the
    # tracker, the bit and frame sync and the decode. With another page number in the same
    # words (57, a page of other content) there is no ionosphere. No recording here holds
    # page 18, so this is the one place the parameters come out of the decode
    page = _page18_words()
    page[2] = "01" + _tc(page_sv_id, 6) + page[2][8:]
    after = [TLM, _how(5046, 5), "01" + _tc(51, 6) + "0" * 16] + ["0" * 24] * 7
    seq = np.concatenate([np.zeros(100, dtype=np.uint8), _stream_bits(page + after)])
    n = int(FS * (len(seq) * 0.020 + 0.1))
    x = synth_l1ca(4, FS, 0.0, 800.0, 500, n, 45.0, True, bits=seq)
    res = decode_lnav(track_l1ca(ArraySamples(x, FS), 0.0, 4, 500 / FS, 800.0, 45.0))
    assert [(s.sf_id, s.fields["page_sv_id"]) for s in res.subframes] == [(4, page_sv_id), (5, 51)]
    assert res.subframes[0].tow_s == 5045 * 6 - 6 and res.ephemeris is None
    if page_sv_id != 56:
        assert res.ionosphere is None
        return
    assert res.ionosphere == Ionosphere(
        (12 * 2**-30, -(2**-27), -(2**-24), 2 * 2**-24),
        (56 * 2**11, -10 * 2**14, -3 * 2**16, 14 * 2**16),
    )


def test_decode_too_short_returns_nothing():
    bits = frame()[:250]  # less than one subframe after pull-in
    seq = np.concatenate([np.zeros(100, dtype=np.uint8), bits])
    n = int(FS * (len(seq) * 0.020 + 0.1))
    x = synth_l1ca(4, FS, 0.0, 800.0, 500, n, 45.0, True, bits=seq)
    r = track_l1ca(ArraySamples(x, FS), 0.0, 4, 500 / FS, 800.0, 45.0)
    res = decode_lnav(r)
    assert res.subframes == [] and res.ephemeris is None


def _sf(sf_id, tow_count, fields, prn=4):
    return decode_subframe(encode_subframe(sf_id, tow_count, fields), 0, 0, prn=prn)


def _lnav(prn, subframes):
    return LnavResult(prn, None, subframes, None, None)


def test_ephemerides_by_prn_unites_segments():
    a = _lnav(4, [_sf(1, 5045, SF1), _sf(2, 5046, SF2)])
    b = _lnav(4, [_sf(3, 5047, SF3)])
    assert ephemerides_by_prn([a, b])[4].iode == SF2["iode"]
    assert 4 not in ephemerides_by_prn([a])
    assert 4 not in ephemerides_by_prn([b])


def test_ephemerides_by_prn_keeps_the_last_complete_set():
    a = _lnav(4, [_sf(1, 5045, SF1), _sf(2, 5046, SF2), _sf(3, 5047, SF3)])
    other = SF2["iode"] + 1
    b = _lnav(4, [_sf(2, 5056, dict(SF2, iode=other)), _sf(3, 5057, dict(SF3, iode=other))])
    assert ephemerides_by_prn([a, b])[4].iode == SF2["iode"]  # b's set is not complete yet
    c = _lnav(4, [_sf(1, 5065, dict(SF1, iodc=other))])
    assert ephemerides_by_prn([a, b, c])[4].iode == other
    assert ephemerides_by_prn([a])[4].iode == SF2["iode"]


def test_ephemerides_by_prn_keeps_prns_apart():
    a = _lnav(4, [_sf(1, 5045, SF1), _sf(2, 5046, SF2)])
    b = _lnav(7, [_sf(3, 5047, SF3, prn=7)])
    assert ephemerides_by_prn([a, b]) == {}


def test_tow1_by_prn_is_the_subframe_1_of_the_selected_ephemeris():
    a = _lnav(4, [_sf(1, 5045, SF1), _sf(2, 5046, SF2), _sf(3, 5047, SF3)])
    b = _lnav(4, [_sf(1, 5065, dict(SF1, iodc=SF2["iode"] + 1))])  # a new set, incomplete
    c = _lnav(7, [_sf(2, 5046, SF2, prn=7)])
    assert tow1_by_prn([a, b, c]) == {4: 5045 * 6 - 6}
    assert tow1_by_prn([a, a]) == {4: 5045 * 6 - 6} and tow1_by_prn([b]) == {}


def test_ionosphere_of_takes_the_first_present_in_list_order():
    iono = Ionosphere((1.0, 2.0, 3.0, 4.0), (5.0, 6.0, 7.0, 8.0))
    other = Ionosphere((1.5, 2.0, 3.0, 4.0), (5.0, 6.0, 7.0, 8.0))
    assert ionosphere_of([_lnav(4, []), LnavResult(7, None, [], None, iono)]) is iono
    # two segments with a set: the first in list order wins, whatever their times
    assert ionosphere_of([LnavResult(7, None, [], None, iono), LnavResult(4, None, [], None, other)]) is iono
    assert ionosphere_of([LnavResult(4, None, [], None, other), LnavResult(7, None, [], None, iono)]) is other
    assert ionosphere_of([_lnav(4, [])]) is None


def _data_set(issue, toe, tow, fit=0, prn=4):
    """Subframes 1 to 3 of one data set, the first at time of week `tow`."""
    fields = (
        {**SF1, "iodc": issue, "toc": toe},
        {**SF2, "iode": issue & 0xFF, "toe": toe, "fit": fit},
        {**SF3, "iode": issue & 0xFF},
    )
    return [_sf(i + 1, tow // 6 + 1 + i, f, prn=prn) for i, f in enumerate(fields)]


def test_ephemerides_with_tow_keeps_every_data_set_of_a_satellite():
    # the set in force at the start, its repeat 30 s on, then the next one
    old, new = _data_set(10, 28800, 28740), _data_set(11, 36000, 28800)
    other = _data_set(20, 28800, 28740, prn=7)
    lnavs = [_lnav(4, old + _data_set(10, 28800, 28770)), _lnav(7, other), _lnav(4, new)]
    sets = ephemerides_with_tow(lnavs)
    assert [(e.prn, e.iodc, e.toe, tow) for e, tow in sets] == [
        (4, 10, 28800, 28770), (4, 11, 36000, 28800), (7, 20, 28800, 28740),
    ]  # fmt: skip
    assert ephemerides_by_prn(lnavs)[4] == sets[1][0] and tow1_by_prn(lnavs)[4] == 28800
