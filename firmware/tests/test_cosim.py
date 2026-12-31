"""The board-test programs, built for the host, run one pass each against the simulated
receiver behind its SPI slave, every frame clocked through the slave's pins, and the checkers
that read the Nucleo console on the bench judge the pass. The service program runs the same
way with the simulation's time as its clock: its dumps are compared with the model's one by
one, and its commits are judged in time or not against the simulated core's own periods."""

import functools
import itertools
import json
import os
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import BUILD, FIRMWARE, make, needs_captures, needs_record

from tb.conftest import RTL_SOURCES, SMALL, build, run_cocotb
from tb.support import CLK_NS

COSIM = FIRMWARE / "tests" / "cosim"
TARGET = FIRMWARE / "targets" / "nucleo-h723zg"
OUT = BUILD / "cosim"
sys.path[:0] = [str(FIRMWARE / "tools"), str(COSIM)]  # the simulator's Python gets this path

import check
import check_l5
import check_obs
import check_service
import console as identity
import gen_excerpt
import gen_service
import gen_session
import schedule
from fpgamodel import frame, obslog
from fpgamodel import regmap as R
from hostcc import host_cc


def corrupt_passes(lines: list[str], expected: dict, n_channels: int, build_id: int, options: str) -> bool:
    """corrupt.c judges itself: its last line of a run, no check that failed, and the
    eight-word read passed (the co-simulation's clock is a rated one). The row is the one
    asked for; the program has its expectations with it, so `expected` is empty."""
    print("\n".join(lines))
    row = [options, f"N_CHANNELS 0x{n_channels:08X}", f"BUILD_ID 0x{build_id:08X}"]
    return ("corrupt: PASS" in lines and "a read of eight words: passed" in lines
            and not any("FAIL" in line for line in lines) and not expected
            and all(lines.count(line) == 1 for line in row))  # fmt: skip


def read_frames(path) -> list[SimpleNamespace]:
    """The frames the simulation clocked, as it logged them: W or R, the address, the words,
    the lanes, when the frame began and ended in nanoseconds, a write's bytes, the five
    bytes of the header, and when a write's last SCK edge fell."""
    out = []
    for line in path.read_text().splitlines():
        f = line.split()
        if f[0] in "WR":
            out.append(SimpleNamespace(write=f[0] == "W", addr=int(f[1], 16), n=int(f[2]), quad=f[3] == "4",
                                       start=int(f[4]), end=int(f[5]), data=bytes.fromhex(f[6].strip("-")),
                                       head=bytes.fromhex(f[7]), last=int(f[8].replace("-", "0"))))  # fmt: skip
    return out


def read_counters(path) -> list[int]:
    """The slave's own counters at the run's end: rejected frames, overruns, underruns and
    write frames that failed."""
    last = path.read_text().splitlines()[-1].split()
    assert last[0] == "S" and len(last) == 5, last
    return [int(x) for x in last[1:]]


def read_dumps(path, k: int) -> list[int]:
    """When slot k's dumps landed in the core, in nanoseconds."""
    return [int(f[2]) for f in map(str.split, path.read_text().splitlines()) if f[0] == "D" and int(f[1]) == k]


def damaged(frames: list[SimpleNamespace]) -> dict[str, list[SimpleNamespace]]:
    """The frames a healthy master does not send, by what is wrong with each: held to the
    reference frame code, not to the program that sent them."""
    out = {"check byte": [], "signature": [], "crc-16": [], "cut": []}
    for f in frames:
        if f.head[0] & R.CMD_SIGNATURE_MASK != R.CMD_SIGNATURE:
            out["signature"].append(f)
        elif frame.crc8(f.head[:4]) != f.head[4]:
            out["check byte"].append(f)
        elif f.write and len(f.data) != 4 * (f.head[3] or 256) + 2:
            out["cut"].append(f)
        elif f.write and frame.crc16(f.head + f.data[:-2]) != int.from_bytes(f.data[-2:], "big"):
            out["crc-16"].append(f)
    return out


RUNS = [
    # program, data lanes, the checker's function, its expected file, the core's parameters
    ("playback", 1, check.check, "expected.json", {"N_CHANNELS": 2}),
    ("playback", 4, check.check, "expected.json", {"N_CHANNELS": 2}),
    ("playback", 1, check.check, "expected.json", {"N_CHANNELS": 2, **SMALL}),  # an image built ca
    ("playback", 1, check.check, "expected.json", {"N_CHANNELS": 1}),
    ("playback_l5", 1, check_l5.check_pass, "expected_l5.json", {"N_CHANNELS": 2}),
    ("playback_l5", 4, check_l5.check_pass, "expected_l5.json", {"N_CHANNELS": 2}),
    ("playback_l5", 1, check_l5.check_pass, "expected_l5.json", {"N_CHANNELS": 1}),
    ("playback_l5", 4, check_l5.check_pass, "expected_l5.json", {"N_CHANNELS": 17}),  # a slot past 15
    ("corrupt", 1, corrupt_passes, None, {"N_CHANNELS": 1}),
    ("corrupt", 4, corrupt_passes, None, {"N_CHANNELS": 1}),
]


@pytest.fixture(scope="module")
def data():
    """The headers the playback programs are built with, and the model's dumps beside them."""
    needs_captures()
    run = make("data", "PILOT=l5")
    assert run.returncode == 0, run.stdout + run.stderr


@pytest.mark.parametrize(
    ("program", "lanes", "judge", "expected", "parameters"),
    RUNS,
    ids=[f"{r[0]}-{r[1]}-{'-'.join(f'{k}{v}' for k, v in r[4].items())}" for r in RUNS],
)
def test_a_pass_against_the_simulated_core(program, lanes, judge, expected, parameters, data, capsys):
    OUT.mkdir(parents=True, exist_ok=True)
    exe = OUT / f"{program}-{lanes}"
    host_cc(
        f"-DLINK_QUAD={int(lanes == 4)}", f"-I{TARGET}", f"-I{FIRMWARE / 'link'}", f"-I{BUILD}", "-o", exe,
        TARGET / f"{program}.c", TARGET / "report.c", COSIM / "board_cosim.c", *sorted((FIRMWARE / "link").glob("*.c")),
        sanitize=True,
    )  # fmt: skip
    console = OUT / f"{program}-{lanes}-{'-'.join(str(v) for v in parameters.values())}.console"
    console.unlink(missing_ok=True)
    frames = console.with_suffix(".frames")
    os.environ |= {"COSIM_PROGRAM": str(exe), "COSIM_CONSOLE": str(console), "COSIM_FRAMES": str(frames),
                   "COSIM_HOLD": "", "COSIM_DAMAGE": "", "COSIM_CUT": ""}  # fmt: skip
    run_cocotb(build("rx_spi", RTL_SOURCES, parameters), "rx_spi", "cocotb_cosim", "program_runs_a_pass")
    # the lanes the program was built for: the identity reads that open a session go on one
    # lane whatever the build, every other frame of a four-lane build on four
    sent = read_frames(frames)
    assert len(sent) > 20
    if lanes == 1:
        assert not any(f.quad for f in sent)
    elif program != "corrupt":  # which sends frames of the other lane count on purpose
        assert all(f.quad or (not f.write and f.addr in (R.ID, R.VERSION)) for f in sent)
        assert sum(f.quad for f in sent) > len(sent) // 2
    # what went over the wire, held to the reference frame code, and what the slave counted
    # of it: neither passes through the program
    bad = damaged(sent)
    if program == "corrupt":
        target = R.PLAYBACK_LEN
        assert [(f.write, f.addr) for f in bad["check byte"]] == [(True, target), (False, R.ID)]
        assert [(f.write, f.addr, f.head[0] & ~R.CMD_QUAD) for f in bad["signature"]] == [(True, target, 0x96)]
        assert [(f.addr, len(f.data)) for f in bad["crc-16"]] == [(target, 6)]
        assert [(f.addr, len(f.data)) for f in bad["cut"]] == [(target, 5)]
        # three frames rejected by their header, two writes whose last word did not land
        assert read_counters(frames) == [3, 0, 0, 2]
        good = [f.data[:4] for f in sent if f.write and f.addr == target and not any(f in v for v in bad.values())]
        assert good[-2:] == [bytes.fromhex("600D0001"), bytes.fromhex("600D0002")]
        assert not any(word[:2] == b"\xba\xd0" for word in good)
    else:
        assert not any(bad.values()) and read_counters(frames) == [0, 0, 0, 0]
    passes = check.log_passes(console.read_text())
    assert len(passes) == 1, console.read_text()
    # the row asked for: the core's channel count, the simulation's BUILD_ID of 0 and the
    # line the host's board prints for the program
    row = (
        json.loads((BUILD / expected).read_text()) if expected else {},
        parameters["N_CHANNELS"],
        0,
        f"OPTIONS nucleo-evn-{program.replace('_', '-')} host simulation",
    )
    good = judge(passes[0], *row)
    assert good, capsys.readouterr().out
    # and no other row: another channel count, another build, another options line
    assert not judge(passes[0], row[0], row[1] + 1, row[2], row[3])
    assert not judge(passes[0], row[0], row[1], row[2] + 1, row[3])
    assert not judge(passes[0], row[0], row[1], row[2], row[3] + " x")


@pytest.mark.parametrize(("damage", "failed"), [("", 0), (f"{R.N_CHANNELS:X} 1 1 0", 1)],
                         ids=["clean", "a-read-of-the-open-damaged"])  # fmt: skip
def test_an_identity_pass_against_the_simulated_core(damage, failed, monkeypatch):
    OUT.mkdir(parents=True, exist_ok=True)
    exe = OUT / "id-1"
    host_cc(
        "-DLINK_QUAD=0", f"-I{TARGET}", f"-I{FIRMWARE / 'link'}", f"-I{BUILD}", "-o", exe,
        TARGET / "id.c", TARGET / "report.c", COSIM / "board_cosim.c", *sorted((FIRMWARE / "link").glob("*.c")),
        sanitize=True,
    )  # fmt: skip
    record = OUT / f"id-1-{failed}.console"
    record.unlink(missing_ok=True)
    for name, value in {"COSIM_PROGRAM": exe, "COSIM_CONSOLE": record, "COSIM_FRAMES": record.with_suffix(".frames"),
                        "COSIM_HOLD": "", "COSIM_DAMAGE": "", "COSIM_CUT": "",
                        "COSIM_DAMAGE_READ": damage}.items():  # fmt: skip
        monkeypatch.setenv(name, str(value))
    run_cocotb(build("rx_spi", RTL_SOURCES, {"N_CHANNELS": 2}), "rx_spi", "cocotb_cosim", "program_runs_a_pass")
    lines = record.read_text().splitlines()
    assert lines[:2] == ["nucleo-evn-id: host simulation", "pass 0x00000000"]
    # the pass is held to the row as on the bench: the host board's options line, the core's
    # two channels and the simulation's BUILD_ID of 0
    row = ("OPTIONS nucleo-evn-id host simulation", 2, 0)
    assert identity.clean(lines[2:], row) == (not failed), lines
    assert not identity.clean(lines[2:], (row[0], 1, 0)) and not identity.clean(lines[2:], (row[0], 2, 1))
    # a read of the open whose answer failed its check and was made again is one of the
    # pass's failed reads: the session opened all the same, and every other report is ok
    reads = [f for f in read_frames(record.with_suffix(".frames")) if not f.write and f.addr == R.N_CHANNELS]
    assert len(reads) == 1 + failed
    assert lines[-1] == (f"READ_FAILURES = 0x{failed:08X}  " + ("MISMATCH, expected 0x00000000" if failed else "ok"))
    assert all(line.endswith("  ok") for line in lines[-7:-1]) and "N_CHANNELS 0x00000002" in lines


# ---- the service program ----

SERVICE_LINE = "OPTIONS nucleo-evn-service host simulation KERNEL 0x00000000"
EXCERPT_DUMPS = 16
PERIOD4, PERIOD1 = 4000, 8000  # samples of a code period on four lanes and on one
# the co-simulation's short codes: two slots of 64 chips on input 0, two of 128 on input 1
SHORT = ("--short", "2", "--long", "2", "--short-len", "64", "--long-len", "128")
# name: data lanes, the code period, the generator's slots, the program's options, the
# core's channels, what the simulation does to one frame
EDGE_NS = "20000"
OBS_DUMPS_A_SECOND = 60
MEASURED = {"SERVICE_RATIO_Q32": None}  # the program measures the ratio it is otherwise given
SET_READ = {"SERVICE_SET_READ": 1, "SERVICE_MEAS_SAMPLES": 3 * PERIOD4 + 123, "SERVICE_SET_US": 60}
SERVICE = {
    # served on the line's rises, as under the kernel, with the clocks' ratio measured from
    # event stamps: an edge every 2,000 samples
    "service-4-holds": (4, PERIOD4, SHORT, {"SERVICE_IRQ": 1} | MEASURED, 4, {"COSIM_EDGE": EDGE_NS}),
    # the event input is never driven
    "service-no-edges": (4, PERIOD4, SHORT, MEASURED, 4, {"COSIM_EDGE": EDGE_NS, "COSIM_EDGES_OFF": "1"}),
    "service-1-holds": (1, PERIOD1, SHORT, {}, 4, {}),
    # the step pair after slot 1's fifth dump goes out a period late: the sixth write to
    # its step words, the slot's programming being the first
    "service-late-commit": (4, PERIOD4, SHORT, {}, 4, {"COSIM_HOLD": f"{R.ch(1, R.CARR_STEP):X} 6 {PERIOD4 * 10}"}),
    "service-set-read": (4, PERIOD4, SHORT, SET_READ, 4, {}),
    # a bit flipped in the second word of slot 1's code as it is written
    "service-slot-damaged": (4, PERIOD4, SHORT, {}, 4, {"COSIM_DAMAGE": f"{R.ch(1, R.CODE_WR_DATA):X} 2 3 0"}),
    # the frame of slot 1's code length cut inside its header: no counter moves for it
    "service-slot-cut": (4, PERIOD4, SHORT, {}, 4, {"COSIM_CUT": f"{R.ch(1, R.CH_CODE_LEN):X} 1"}),
    # and in the first of slot 1's phase words, none of which reads back
    "service-slot-damaged-phase": (4, PERIOD4, SHORT, {}, 4, {"COSIM_DAMAGE": f"{R.ch(1, R.CARR_PHASE):X} 1 3 0"}),
    # input 0's playback memory written in blocks of 256 words beside the set reads
    "service-bulk": (4, PERIOD4, SHORT, SET_READ | {"SERVICE_BULK": 1}, 4, {}),
    # a bit of the frame's last data byte flipped: the acknowledgment of slot 2's seventh
    # dump, the step pair after it
    "service-damaged-ack": (4, PERIOD4, SHORT, {}, 4, {"COSIM_DAMAGE": f"{R.dump_ack(2):X} 7 3 0"}),
    "service-damaged-pair": (4, PERIOD4, SHORT, {}, 4, {"COSIM_DAMAGE": f"{R.ch(2, R.CARR_STEP):X} 8 7 0"}),
    # codes long enough that programming the last slot outlasts a code period of the others
    "service-slot-by-request": (4, PERIOD4, ("--short", "2", "--long", "2", "--long-len", "3600"), {}, 4, {}),
    "service-n1-refused": (4, PERIOD4, SHORT, {}, 1, {}),
    # a code period a quarter of the one four slots can be served at: two slots' dumps
    # take all the time there is, and the third is never programmed
    "service-overloaded": (4, PERIOD4 // 4, SHORT, {"SERVICE_SETUP_US": 600, "SERVICE_PASS_US": 100}, 4, {}),
    # a tracking loop of the core on every slot, one of each signal, each on an excerpt of
    # EXCERPT_DUMPS dumps that ends and starts over twice inside the run
    "service-loops": (4, PERIOD4, ("--short", "2", "--long", "1", "--short-len", "64", "--long-len", "128"),
                      {"SERVICE_LOOPS": 1, "EXCERPT_DUMPS": EXCERPT_DUMPS}, 4, {}),
    # the observation chain beside the loops and the set reads, slots 0 and 1 on a session
    # excerpt of two tracks cut after its first latch set, a hundred dumps in: a second of
    # sixty code periods, so that the excerpt ends and starts over twice inside the run
    "service-obs": (4, PERIOD4, ("--short", "2", "--long", "1", "--short-len", "64", "--long-len", "128"),
                    SET_READ | {"SERVICE_LOOPS": 1, "EXCERPT_DUMPS": EXCERPT_DUMPS, "SERVICE_OBS": 1,
                                "SERVICE_SECOND_US": PERIOD4 * OBS_DUMPS_A_SECOND // 100}, 4, {}),
}
OBS_TRACKS, OBS_CUT, OBS_HZ = ("parked-L1CA-26", "parked-L5-26"), 101, 10
SECONDS, DUMPS_A_SECOND = 4, 10
LINK_MOVED = 8  # a link counter moved while a job ran
LINK_STATE = 11  # a register did not read back as written


@functools.cache
def service(name: str) -> SimpleNamespace:
    return run_service(name, *SERVICE[name])


def run_service(name: str, lanes, period, slots, options, channels, damage) -> SimpleNamespace:
    """Run the service program against the simulated core: its console's lines, the frames
    it sent, when each slot's dumps landed, its slots and the checker's verdict."""
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    gen_service.BUILD = out
    gen_service.main([str(period), *slots])
    # a "second" of DUMPS_A_SECOND code periods, a check of the counters every two and a
    # half; one tick is a nanosecond and a sample ten
    options = {"LINK_QUAD": int(lanes == 4), "SERVICE_SECONDS": SECONDS,
               "SERVICE_SECOND_US": period * DUMPS_A_SECOND // 100, "SERVICE_CHECK_US": period // 40,
               "SERVICE_RATIO_Q32": "0xA00000000ull", "SERVICE_IRQ": 0,
               "SERVICE_SAMPLE_HZ": "100000000u", "SERVICE_SETUP_US": 100000} | options  # fmt: skip
    options = {k: v for k, v in options.items() if v is not None}
    loops, sources = options.get("SERVICE_LOOPS", 0), []
    if loops:
        needs_record()
        gen_excerpt.BUILD = out
        gen_excerpt.main([str(options.pop("EXCERPT_DUMPS"))])
        sources = [TARGET / "service_loops.c", FIRMWARE / "core" / "loop.c"]
    if options.get("SERVICE_OBS"):
        gen_session.BUILD = out
        session = Path(os.environ["PYRX_CAPTURES"]) / "loops" / "record" / "sessions" / "parked-100ms.session"
        gen_session.generate(session, OBS_HZ, OBS_CUT, OBS_TRACKS)
        core = sorted((FIRMWARE / "core").glob("*.c"))
        sources += [TARGET / "service_obs.c", *(c for c in core if c not in sources)]
    exe = out / "service"
    host_cc(
        *(f"-D{k}={v}" for k, v in options.items()),
        f"-I{TARGET}", f"-I{FIRMWARE / 'link'}", f"-I{FIRMWARE / 'core'}", f"-I{out}", "-o", exe,
        TARGET / "service.c", TARGET / "service_bare.c", COSIM / "board_cosim.c", *sources,
        *sorted((FIRMWARE / "link").glob("*.c")), "-lm",
        sanitize=True,
    )  # fmt: skip
    console, frames = out / "console", out / "frames"
    console.unlink(missing_ok=True)
    os.environ |= {"COSIM_PROGRAM": str(exe), "COSIM_CONSOLE": str(console), "COSIM_FRAMES": str(frames),
                   "COSIM_HOLD": "", "COSIM_DAMAGE": "", "COSIM_CUT": "", "COSIM_EDGE": "",
                   "COSIM_EDGES_OFF": ""} | damage  # fmt: skip
    run_cocotb(build("rx_spi", RTL_SOURCES, {"N_CHANNELS": channels}), "rx_spi", "cocotb_cosim",
               "program_runs_the_service")  # fmt: skip
    period, slots = check_service.read_slots(out / "service_slots.json")
    raw = console.read_bytes()
    text = obslog.split(raw)[1].decode()  # the chain's records are taken out of the lines
    row = check_service.Row(SERVICE_LINE, options["SERVICE_SECONDS"], options.get("SERVICE_SET_READ", 0),
                            options.get("SERVICE_BULK", 0), int(not loops), 0, channels, loops)  # fmt: skip
    lines = {}
    for line in text.splitlines():
        if line.split()[0] in check_service.FORMS:
            kind, values = check_service.fields(line)
            lines.setdefault(kind, []).append(values)
    return SimpleNamespace(text=text, lines=lines, frames=read_frames(frames), period=period, slots=slots, raw=raw,
                           landed=[read_dumps(frames, k) for k in range(channels)],
                           verdict=check_service.judge(raw, period, slots, row, jobs=1))  # fmt: skip


@pytest.mark.parametrize("name", ["service-4-holds", "service-1-holds"])
def test_the_service_holds_dump_for_dump(name):
    run = service(name)
    assert run.verdict.line() == "HOLDS", run.text
    last = {v[1]: v for v in run.lines["S"] if v[0] == SECONDS}
    assert sorted(last) == [0, 1, 2, 3]
    # forty dumps of every slot and those of the time the later slots took to program,
    # each second's CRC the model's
    assert all(SECONDS * DUMPS_A_SECOND <= v[2] <= SECONDS * DUMPS_A_SECOND + 6 for v in last.values()), last
    assert len(run.lines["S"]) == 4 * SECONDS and len(run.lines["C"]) == 4 and "K" not in run.lines
    # every commit's frame ended inside the period after its evidence
    for v in run.lines["T"]:
        lat_min, lat_med, lat_p99, lat_max, tpms = *v[1:5], v[10]
        assert 0 < lat_min <= lat_med <= lat_p99 <= lat_max < run.period * 10 and tpms == 1_000_000, v
    captures = run.lines["L"][-1][7]
    # on the line's rises the capture is the evidence; a polled program has none
    assert captures > SECONDS * DUMPS_A_SECOND if name == "service-4-holds" else captures == 0
    assert all(f.quad == (name == "service-4-holds") for f in run.frames if f.addr not in (R.ID, R.VERSION))
    # ten ticks a sample: given to the one-lane program, measured by the other from the
    # stamps of the event input, first before any slot is programmed and then every second
    assert all(v[8:10] == [10, 0] for v in run.lines["L"])
    stamps = [f for f in run.frames if not f.write and f.addr == R.EVT_SEQ]
    enables = [f for f in run.frames if f.write and f.addr == R.EVT_CTRL]
    if name == "service-4-holds":
        assert len(stamps) >= 2 * (SECONDS + 2) and {f.n for f in stamps} == {1, 3}
        assert [f.data[:4] for f in enables] == [R.EVT_ENABLE.to_bytes(4, "big")]
        first_slot = next(i for i, f in enumerate(run.frames) if f.write and f.addr >= R.CH_BASE)
        assert sum(f in stamps for f in run.frames[:first_slot]) >= 4
    else:
        assert not stamps and not enables
    # each slot started apart from the others, after the global enable
    starts = [v[2] << 32 | v[1] for v in run.lines["C"]]
    assert starts == sorted(starts) and len(set(starts)) == 4 and starts[0] > 0
    assert [(v[3], v[4]) for v in run.lines["C"]] == [(64, 0), (64, 0), (128, 1), (128, 1)]


def test_the_loops_run_in_the_service_against_the_simulated_core():
    run = service("service-loops")
    # the step words committed are the schedule's with the loops too: the dumps are the model's
    assert run.verdict.line() == "HOLDS", run.text
    assert " standin 0x00000000 loops 0x00000001 slots 0x00000003 " in run.text
    last = {v[1]: v[2] for v in run.lines["S"] if v[0] == SECONDS}
    assert sorted(last) == [0, 1, 2] and all(n >= SECONDS * DUMPS_A_SECOND for n in last.values()), last
    assert [(v[3], v[4]) for v in run.lines["C"]] == [(64, 0), (64, 0), (128, 1)]
    # a line of the loops every second: each dump handed out went to its slot's loop, and
    # every update's words were the excerpt's
    x = run.lines["X"]
    assert [v[0] for v in x] == list(range(1, SECONDS + 1)) and "W" not in run.lines
    checked, differences, restarts, no_power, events = x[-1][4:]
    assert sum(v[3] for v in x) == checked == sum(last.values()) and differences == 0
    assert all(v[3] >= 3 * (DUMPS_A_SECOND - 1) for v in x)
    # each excerpt ended and started over, twice for every slot
    assert restarts == sum(n // EXCERPT_DUMPS for n in last.values()) and min(last.values()) >= 2 * EXCERPT_DUMPS
    assert (no_power, events) == (0, 0)


def test_the_observation_chain_runs_in_the_service_against_the_simulated_core():
    run = service("service-obs")
    # the dumps are the model's and every set that was read is the model's, as without the
    # chain: its work is done between two passes
    assert run.verdict.line() == "HOLDS", run.text
    assert len(run.lines["M"]) >= 3 * SECONDS and "W" not in run.lines
    last = {v[1]: v[2] for v in run.lines["S"] if v[0] == SECONDS}
    assert sorted(last) == [0, 1, 2] and min(last.values()) >= SECONDS * OBS_DUMPS_A_SECOND
    # the chain's records are the model's log of the excerpt, which no epoch is inside of:
    # its header at the setup and once more each time the excerpt started over. They are
    # compared, and without an epoch the checker gives no verdict on them
    reference = (OUT / "service-obs" / f"session_{OBS_HZ}.olog").read_bytes()
    status, said = check_obs.judge(run.raw, reference)
    assert (status, said[-1]) == (2, "NOTHING TO COMPARE (none of the run's 3 records is an epoch)"), said
    frames = obslog.split(run.raw)[0]
    assert len(frames) == 3 and {kind for _, kind, _ in frames} == {obslog.REC_HEADER}
    assert said[0] == "3 records of the run are the log's, which has 1; the log began 3 times"
    names = ("sec", "dumps", "sets", "epochs", "fixes", "records", "dropped", "restarts", "lost", "late")
    o = [dict(zip(names, v, strict=True)) for v in run.lines["O"]]
    assert [v["sec"] for v in o] == list(range(1, SECONDS + 1)) and len(run.lines["OT"]) == SECONDS
    # a set at a strobe once both slots have had their hundredth dump: two in the run
    assert o[-1] | {"dumps": 0} == {"sec": SECONDS, "dumps": 0, "sets": 2, "epochs": 0, "fixes": 0, "records": 3,
                                    "dropped": 0, "restarts": 2, "lost": 0, "late": 0}  # fmt: skip
    assert 2 * 2 * 100 < o[-1]["dumps"] <= last[0] + last[1]
    # the decode ran on slot 0's dumps, the slot rules on both slots'
    t = run.lines["OT"][-1]
    assert t[2] < t[5] == o[-1]["dumps"] and t[2] > 200 and (t[8], t[11]) == (0, 0)


def test_without_edges_on_the_event_input_no_slot_is_programmed():
    run = service("service-no-edges")
    # twenty edge periods without a second stamp: the program says so and ends the run
    assert "\nRATIO_FAILED 0x00000000\n" in run.text
    assert "END" not in run.text and "S" not in run.lines and "C" not in run.lines
    assert run.verdict.no_verdict
    assert not [f for f in run.frames if f.write and f.addr >= R.CH_BASE]
    stamps = [f for f in run.frames if not f.write and f.addr == R.EVT_SEQ]
    assert len(stamps) >= 2 * 15


def test_a_commit_held_past_the_wrap_marks_its_slot():
    run = service("service-late-commit")
    v = run.verdict
    assert (v.holds, v.unmarked_mismatch, v.no_verdict) == (False, False, False), run.text
    assert "slot 1: marked at dump 5" in v.reasons
    marks = {k[0]: k for k in run.lines["K"]}
    stream = check_service.model_stream(run.slots[1], 60)
    assert marks[1] == [1, 5, stream[4]]
    # the pair took effect a period late, and every dump from the seventh on shows it
    last = next(s for s in run.lines["S"] if s[0] == SECONDS and s[1] == 1)
    assert last[2] >= 30 and last[4] == 0 and last[5] >= 1
    assert last[3] != stream[last[2] - 1]
    first = next(s for s in run.lines["S"] if s[1] == 1 and s[2] >= 7)
    assert first[3] != stream[first[2] - 1]
    # the bus stood still for a period, so the other slots are late as well, or lose a
    # dump: each is marked, and what it returned up to its mark is the model's
    assert all(any(x in r for x in ("marked at dump", "dumps lost", "overloads")) for r in v.reasons)


def held_pair(hold: int) -> SimpleNamespace:
    """service-late-commit for one second and served on the line's rises, whose captures
    are the rule's evidence, the pair held back `hold` nanoseconds. The bench starts every
    frame at a random phase of the fabric clock: these runs share one seed, so that they
    are one run up to the held frame."""
    seed = os.environ.get("COCOTB_RANDOM_SEED")
    os.environ["COCOTB_RANDOM_SEED"] = seed or "1"
    try:
        return run_service(f"service-wrap-{hold}", 4, PERIOD4, SHORT, {"SERVICE_SECONDS": 1, "SERVICE_IRQ": 1}, 4,
                           {"COSIM_HOLD": f"{R.ch(1, R.CARR_STEP):X} 6 {hold}"})  # fmt: skip
    finally:
        if seed is None:
            del os.environ["COCOTB_RANDOM_SEED"]


@functools.cache
def near_the_wrap(before: int | None) -> SimpleNamespace:
    """The run with the last SCK edge of the held pair's frame `before` nanoseconds ahead of
    the strobe of the dump it is for (behind it, when negative); None: held a whole period."""
    whole = PERIOD4 * CLK_NS
    if before is None:
        return held_pair(whole)
    base, addr = near_the_wrap(None), R.ch(1, R.CARR_STEP)
    held = [f for f in base.frames if f.write and f.addr == addr][5]
    # the runs are one up to that frame, and when the dump lands was settled by the pair
    # before it: the run with a whole period tells where the frame has to end
    dump = base.landed[1][5]
    assert held.start < dump < held.end
    run = held_pair(dump - before - (held.last - whole))
    pair = [f for f in run.frames if f.write and f.addr == addr][5]
    assert (pair.start, pair.last, run.landed[1][5]) == (held.start, dump - before, dump)
    return run


# the margin service.c gives the rule, at ten ticks a sample: 12 samples and the rule's
# own one, 4 ticks, and 2,000 parts per million of a period of 40,000 ticks
SERVICE_MARGIN_NS = 13 * 10 + 4 + 80
# nanoseconds from the last SCK edge of the held pair's frame to the strobe of its dump
# (the points from 340 to 220 lie where a margin taken with the wrong sign moves the rule's turn)
AROUND_THE_WRAP = (30_000, 500, 400, 340, 300, 260, 220, 160, 70, 58, 56, 54, 52, 50, 0, -20)


def test_a_pair_the_core_took_late_is_never_shown_in_time():
    took, shown = {}, []
    for before in AROUND_THE_WRAP:
        run = near_the_wrap(before)
        v = run.verdict
        # what the rule left unmarked is the model's, wherever the pair fell
        assert not v.unmarked_mismatch and not v.no_verdict, (before, run.text)
        stream = check_service.model_stream(run.slots[1], 20)
        after = next(s for s in run.lines["S"] if s[1] == 1 and s[2] >= 7)
        took[before] = after[3] == stream[after[2] - 1]
        marks = {k[0]: k[1] for k in run.lines.get("K", [])}
        assert took[before] or marks.get(1) == 5, (before, run.text)
        # and a pair the rule showed in time ended its margin before the line rose, by
        # the simulation's own instants: the line rises a clock after the strobe
        pair = [f for f in run.frames if f.write and f.addr == R.ch(1, R.CARR_STEP)][5]
        if marks.get(1) != 5:
            assert run.landed[1][5] + CLK_NS - pair.end >= SERVICE_MARGIN_NS, (before, run.text)
            shown.append(before)
    assert shown and min(shown) > 7 * CLK_NS, shown
    # The core takes a pair that ends seven fabric clocks before the strobe or more: the
    # floor of the rule's margin counts on that. It takes none that ends at the strobe or
    # after it, and in between there is one instant from which it takes none.
    assert all(took[t] for t in AROUND_THE_WRAP if t >= 7 * CLK_NS), took
    assert not any(took[t] for t in AROUND_THE_WRAP if t <= 0), took
    assert all(took[t] == (t >= min(t for t in took if took[t])) for t in AROUND_THE_WRAP), took
    # a pair early by far is shown in time, and the run holds
    assert near_the_wrap(AROUND_THE_WRAP[0]).verdict.line() == "HOLDS"


def test_a_set_read_beside_the_service_gives_the_model_s_latches():
    run = service("service-set-read")
    assert run.verdict.line() == "HOLDS", run.text
    sets = sorted({m[1] for m in run.lines["M"]})
    assert len(sets) >= 5 and len(run.lines["M"]) == 4 * len(sets)
    # the strobe comes every 12,123 samples, counted from the write of MEAS_PERIOD
    samples = sorted({m[8] << 32 | m[7] for m in run.lines["M"]})
    assert {b - a for a, b in itertools.pairwise(samples)} <= {k * (3 * PERIOD4 + 123) for k in range(1, 4)}
    assert run.lines["Q"][-1][1] >= len(sets) and run.lines["Q"][-1][2:] == [0, 0]


@pytest.mark.parametrize(
    ("name", "status"),
    [
        # the slave keeps a damaged frame's last word back: the write address stands a
        # word short of the block, and the job's read of it says so
        ("service-slot-damaged", LINK_STATE),
        # a frame cut in its header is none to the slave, and the length does not read back
        ("service-slot-cut", LINK_STATE),
        # the slave counted the frame, so the slot's job reports that a counter moved
        ("service-slot-damaged-phase", LINK_MOVED),
    ],
)
def test_a_slot_whose_programming_met_a_damaged_write_ends_the_run(name, status):
    run = service(name)
    # the program names the slot and what the job returned, and the run has no seconds
    assert f"\nSLOT_FAILED 0x00000001 0x{status:08X}\n" in run.text
    assert "END" not in run.text and "S" not in run.lines
    assert run.verdict.no_verdict and run.verdict.status == 2
    # slot 0 was served to the end; no step of slots 2 and 3 was ever written
    assert [f for f in run.frames if f.write and f.addr == R.dump_ack(0)]
    assert not [f for f in run.frames if f.write and f.addr >= R.ch(2, 0)]


def test_a_setup_that_does_not_finish_ends_the_run_with_a_line():
    run = service("service-overloaded")
    # where the setup was (1: programming a slot) and the slot it had come to
    line = next(s for s in run.text.splitlines() if s.startswith("SETUP_FAILED"))
    assert line.split()[1] == "0x00000001" and int(line.split()[2], 16) in (1, 2, 3)
    assert "END" not in run.text and "S" not in run.lines
    assert run.verdict.no_verdict and run.verdict.status == 2
    # the slots that ran were served to the end
    assert len([f for f in run.frames if f.write and f.addr == R.dump_ack(0)]) > 20


def test_bulk_writes_go_between_the_dumps():
    run = service("service-bulk")
    v = run.verdict
    # a block is four frames of 64 words, each longer than a slot's whole service: a dump
    # that lands behind one may be marked, and none may differ unmarked
    assert not v.unmarked_mismatch and not v.no_verdict, run.text
    marks = {k[0]: k[1] for k in run.lines.get("K", [])}
    assert all("marked at dump" in r for r in v.reasons) and len(v.reasons) == len(marks), v.reasons
    # and the blocks are sized to fit: no slot is marked in its first ten dumps, and no more
    # than two of the four are marked at all
    assert all(dump > 10 for dump in marks.values()) and len(marks) <= 2, marks
    blocks = [f for f in run.frames if f.write and f.addr == R.PB_DATA0]
    # between two frames of the blocks the pass looked at the pending dumps
    at = [i for i, f in enumerate(run.frames) if f.write and f.addr == R.PB_DATA0]
    assert all(any(not f.write and f.addr == R.DUMP_PENDING for f in run.frames[a:b]) for a, b in itertools.pairwise(at))
    assert len(blocks) >= 8 and {f.n for f in blocks} == {64}
    assert len([f for f in run.frames if f.write and f.addr == R.PB_ADDR0]) >= 2
    # every request was finished, none failed, none met a moved counter
    done, failed, moved = run.lines["Q"][-1][1:]
    assert done >= 2 + len(blocks) // 4 and (failed, moved) == (0, 0)
    assert len({m[1] for m in run.lines["M"]}) >= 3
    assert run.lines["L"][-1][1:4] == [0, 0, 0]


@pytest.mark.parametrize("what", ["ack", "pair"])
def test_a_damaged_write_is_found_and_sent_again(what):
    run = service(f"service-damaged-{what}")
    v = run.verdict
    assert (v.holds, v.unmarked_mismatch, v.no_verdict) == (False, False, False), run.text
    # the slave counted the frame whose last word did not land
    assert any(r.endswith("LINK_STATUS2 0x00000001") for r in v.reasons), v.reasons
    assert run.lines["L"][-1][1:3] == [0, 1]
    addr = R.dump_ack(2) if what == "ack" else R.ch(2, R.CARR_STEP)
    sent = [f.data[: 4 * f.n] for f in run.frames if f.write and f.addr == addr]
    damaged = sent[6 if what == "ack" else 7]  # the slot's programming wrote its steps once
    meant = damaged[:-1] + bytes([damaged[-1] ^ 1])
    repeats, seen = run.lines["L"][-1][4], run.lines["L"][-1][6]
    marks = {k[0]: k[1] for k in run.lines.get("K", [])}
    if what == "ack":
        # the dump stayed pending and came again, or the check sent the acknowledgment again
        assert meant == (7).to_bytes(4, "big") and meant in sent[7:]
        assert seen <= 1
    else:
        s = run.slots[2]
        assert meant == struct.pack(">II", *schedule.step_pair(2, 7, s.carr0, s.code0 & 0xFFFFFFFF))
        # the first check of the counters after the damaged frame sent the slot's newest
        # pair again: the lost one as it was meant, or a later one a second time
        pairs = [i for i, f in enumerate(run.frames) if f.write and f.addr == addr]
        checks = [i for i, f in enumerate(run.frames) if not f.write and f.addr == R.LINK_STATUS]
        check = next(i for i in checks if i > pairs[7])
        newest = max(i for i in pairs if i < check)
        again = next(run.frames[i].data[:8] for i in pairs if i > check)
        assert repeats >= 1 and again == (meant if newest == pairs[7] else run.frames[newest].data[:8])
        # Of the pairs that waited for that check only the newest was sent again: the slot
        # is marked at the first of the others, or, the lost pair alone having waited, at
        # its dump when the repeat was late.
        waited = [n for n, i in enumerate(pairs) if max(i for i in checks if i < pairs[7]) < i < check]
        assert waited[-1] >= 7 and 7 in waited
        assert marks[2] == waited[0] if len(waited) > 1 else marks.get(2, 7) == 7, (marks, waited)


def test_a_slot_is_programmed_while_the_others_are_served():
    run = service("service-slot-by-request")
    assert run.verdict.line() == "HOLDS", run.text
    base = R.ch(3, 0)
    first = next(i for i, f in enumerate(run.frames) if f.write and f.addr == base + R.CH_CODE_LEN)
    enable = next(i for i, f in enumerate(run.frames) if f.write and f.addr == base + R.CH_CTRL)
    between = run.frames[first:enable]
    # the code went in frames of 64 words at most, with dumps of the slots already running
    # taken between them
    assert max(f.n for f in between) == 64
    assert run.frames[enable].start - run.frames[first].start > PERIOD4 * 10
    served = {(f.addr - R.ch(0, 0)) // (R.ch(1, 0) - R.ch(0, 0)) for f in between if not f.write and f.n == 10}
    assert served == {0, 1, 2}
    assert [(v[3], v[4]) for v in run.lines["C"]] == [(1023, 0), (1023, 0), (3600, 1), (3600, 1)]


def test_an_image_of_one_channel_is_refused_before_any_write_to_a_slot():
    run = service("service-n1-refused")
    assert run.verdict.no_verdict
    assert "REFUSED N_CHANNELS 0x00000001" in run.text.splitlines()
    assert not any(line.split()[0] in ("C", "S", "END") for line in run.text.splitlines())
    # the session's own frames, and nothing after them
    assert not any(f.write and f.addr not in (R.CTRL, R.PLAYBACK_LEN) for f in run.frames)
    assert not any(f.addr >= R.ch(0, 0) for f in run.frames)
