"""The model's loops against their streams of record.

A stream of record is the dump stream of the model's loop on one track of the sets, from
the acquisition (`record_streams.py`): what the channel gave at every dump and the result
of the loop's update, field for field. The streams are kept beside the recordings, under
`loops/record/` of the captures directory, and `streams_of_record.sha256` lists their
digests. A loop in another language is held to them, and so is the model's: a loop fed a
stream's sums must give the stream's results in every field, and the model closed on its
channel must give the stream from the samples. The L1 streams hold the words and the
decisions of the frozen ones, which were made before the loops were restated.
"""

import hashlib
from dataclasses import replace
from pathlib import Path

import baseline
import freeze_set
import numpy as np
import pytest
import record_streams
from conftest import capture_file, env_switch
from freeze_set import BAND, FS
from pyrx.samples import SampleFile

from fpgamodel import stream
from fpgamodel.loop import ENDED_NO, EV_COAST
from fpgamodel.quantize import to_iq_sign, to_sign_mag

RECORD = "loops/record"
FROZEN = "loops/frozen"
DIGESTS = Path(__file__).parent / "streams_of_record.sha256"
LISTED = dict(reversed(line.split()) for line in DIGESTS.read_text().splitlines())
STREAMS = [Path(name).stem for name in LISTED]
L1 = [n for n in STREAMS if "-L1CA-" in n]
HEADS = ["parked-L1CA-29", "parked-L5-18", "parked-E5A-11", "drive-E5A-13"]
HEAD_SECONDS = 3.0

pytestmark = pytest.mark.needs_captures(RECORD)


def _stream(captures, name: str):
    return stream.read(capture_file(captures, f"{RECORD}/{name}.stream"))


def test_the_streams_of_record_are_the_ones_listed(captures):
    assert len(STREAMS) == 37 and len(L1) == 14
    for name, digest in LISTED.items():
        path = capture_file(captures, f"{RECORD}/{name}")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, name
    kept = {p.name for p in (captures / RECORD).iterdir() if p.is_file()}
    assert kept == set(LISTED)  # no file beside the listed ones


@pytest.mark.parametrize("name", STREAMS)
def test_a_stream_of_record_is_whole(name, captures):
    header, records = _stream(captures, name)
    assert header.version == 2 and header.skip_first and header.fs == FS
    assert (header.signal, header.prn) == freeze_set.parse(name)[1:]
    # every dump of the channel in its order, none lost, no commit late; the first is the
    # partial dump the loop skips, and only the last can be the end of a track
    assert (records["count"] == np.arange(1, len(records) + 1)).all()
    assert not records["lost"].any() and not records["late"].any() and not records["gap"].any()
    assert records["epoch"][0] == 0 and (records["epoch"][1:] == records["count"][1:] - 1).all()
    assert not records["ended"][:-1].any()


@pytest.mark.parametrize("name", STREAMS)
def test_the_model_gives_its_stream(name, captures):
    header, records = _stream(captures, name)
    assert stream.first_difference(stream.replay(record_streams.loop_of(header), records), records) is None


@pytest.mark.parametrize("name", L1)
def test_the_l1_streams_equal_the_frozen_ones(name, captures):
    _, records = _stream(captures, name)
    header, frozen = stream.read(capture_file(captures, f"{FROZEN}/streams/{name}.stream"))
    assert header.version == 1 and len(records) == len(frozen)
    # what the channel gave, the words, the Doppler they are of, and the decisions
    for field in ("count", "sample", "chip_q", "code_frac", "sums", "carr_step", "code_lo", "code_hi"):
        assert (records[field] == frozen[field]).all(), field
    assert (records["doppler"] == frozen["doppler"]).all()
    assert ((records["ended"] == ENDED_NO) == (frozen["locked"] != 0)).all()
    assert (records["fading"] == frozen["fading"]).all()
    assert not frozen["coasting"].any() and not (records["events"] & EV_COAST).any()


@pytest.mark.parametrize("name", HEADS)
def test_a_stream_s_head_comes_from_the_samples(name, captures):
    # the model closed on the model channel over the first seconds of the samples: the
    # stream's first records, byte for byte
    header, records = _stream(captures, name)
    set_name, signal, _ = freeze_set.parse(name)
    rec = freeze_set.source(set_name, BAND[signal])
    samples = SampleFile(capture_file(captures, rec.name), FS, rec.iq)
    x = samples.read(freeze_set.first_sample(set_name), round(HEAD_SECONDS * FS))
    codes = to_iq_sign(x) if rec.iq else to_sign_mag(x.real)
    acq = baseline.read(capture_file(captures, f"{FROZEN}/acq/{set_name}.acq"))
    made_header, made = record_streams.record(name, acq, codes)
    assert (made_header.f_if, made_header.doppler0, made_header.cn0_0) == (
        header.f_if, header.doppler0, header.cn0_0
    )  # fmt: skip
    assert 2990 < len(made) < 3010
    assert made.tobytes() == records[: len(made)].tobytes()


@pytest.mark.skipif(not env_switch("FPGA_SLOW"), reason="set FPGA_SLOW=1 for the whole streams")
def test_the_generator_gives_the_streams_of_record(captures, tmp_path):
    # all of them, whole, from the samples: a minute and a half on 16 processes, and 4 GB
    # of quantized samples in the temporary directory while it runs
    record_streams.main([str(tmp_path)])
    for name in LISTED:
        made = stream.read(tmp_path / name)
        kept = stream.read(capture_file(captures, f"{RECORD}/{name}"))
        assert made[1].tobytes() == kept[1].tobytes(), name
        # the headers differ at most in the sources and the tools that made them
        assert replace(made[0], sources=kept[0].sources, tools=kept[0].tools) == kept[0], name


def test_one_changed_field_is_found(captures):
    header, records = _stream(captures, "parked-L5-18")
    for field, index in (
        ("carr_step", 4321), ("code_lo", 77), ("events", 1999), ("doppler", 10), ("cn0", 3000),
        ("phase_error", 2519), ("symbol", 2509), ("sync_origin", 2000), ("no_power", 5),
    ):  # fmt: skip
        changed = records.copy()
        changed[field][index] = records[field][index] + 1
        got = stream.replay(record_streams.loop_of(header), changed)
        assert stream.first_difference(got, changed) == (index, field)


def test_one_input_sign_is_found(captures):
    # an in-phase prompt sum with its sign turned moves the loop at that dump
    header, records = _stream(captures, "parked-L1CA-29")
    for index in (250, 5000):
        changed = records.copy()
        assert changed["sums"][index, 2] != 0
        changed["sums"][index, 2] = -changed["sums"][index, 2]
        got = stream.replay(record_streams.loop_of(header), changed)
        assert stream.first_difference(got, changed)[0] == index
