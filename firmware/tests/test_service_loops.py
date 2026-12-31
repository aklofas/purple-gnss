"""The tracking loops in the service program, on the host without a link: the program is
handed its dumps and verdicts as the pass hands them, and what it gives back and prints is
read. Each slot runs a loop of the core on an excerpt of a stream of record, dump for dump,
and compares the loop's step words with the excerpt's; the step words the program commits
stay its schedule's."""

import ctypes
import random
import re
import sys

import pytest
from conftest import FIRMWARE, needs_record

sys.path.insert(0, str(FIRMWARE / "tools"))

import check_service
import schedule
from fpgamodel import regmap as R
from fpgamodel.loop import EV_GAP, EV_LATE
from linklib import OK, TIMEOUT, Session
from servicelib import REQ_SET, REQ_WRITE, SECOND, SECONDS, Program, Request

EXCERPT = 40  # dumps of an excerpt here: each ends inside a test
STEP = 3
X = ("sec", "ticks", "longest", "updates", "checked", "differences", "restarts", "no_power", "events")


@pytest.fixture(scope="session")
def builds(tmp_path_factory):
    return tmp_path_factory.mktemp("service")


@pytest.fixture
def program(builds):
    """A program built once for each name, with the name's options, and set up afresh for
    each test."""
    needs_record()
    return lambda name="loops", **options: Program(builds / name, step=STEP, **options)


def _lines(lines: list[str]) -> dict[str, list[list[int]]]:
    """The lines of a second by their first field, each one the program's by the checker."""
    out = {}
    for line in lines:
        kind, values = check_service.fields(line)
        out.setdefault(kind, []).append(values)
    return out


def _x(lines: list[str]) -> dict[str, int]:
    (values,) = _lines(lines)["X"]
    return dict(zip(X, values, strict=True))


def _run(p, counts, slots=(0, 1, 2)):
    for count in counts:
        for k in slots:
            p.dump(k, count)


def _slots(p):
    return check_service.read_slots(p.directory / "service_slots.json")[1]


@pytest.mark.parametrize("loops", [0, 1])
def test_the_words_returned_are_the_schedule_s(loops, program):
    p = program("loops" if loops else "default", loops=loops)
    for count in range(1, 2 * EXCERPT + 10):
        for s in _slots(p):
            carr, code, period = p.dump(s.k, count)
            assert (carr, code) == schedule.step_pair(s.k, count, s.carr0, s.code0 & schedule.M32), (s.k, count)
            assert period == schedule.period_samples(s.code_len, (s.code0 & ~schedule.M32) | code)


def test_the_loop_s_words_are_checked_against_the_excerpt(program):
    p = program()
    assert "standin 0x00000000 loops 0x00000001 slots 0x00000003" in p.first[0]
    _run(p, range(1, EXCERPT))
    lines = p.second()
    # every update's words compared, none differs; the time is the clock's, one step an update
    n = 3 * (EXCERPT - 1)
    assert _x(lines) == {"sec": 1, "ticks": STEP * n, "longest": STEP, "updates": n, "checked": n,
                         "differences": 0, "restarts": 0, "no_power": 0, "events": 0}  # fmt: skip
    assert "W" not in _lines(lines)
    # a second without a dump
    assert _x(p.second()) == {"sec": 2, "ticks": 0, "longest": 0, "updates": 0, "checked": n,
                              "differences": 0, "restarts": 0, "no_power": 0, "events": 0}  # fmt: skip


def _damaged(excerpt: int, index: int, field: int):
    """A change of the generated excerpts: one bit of a word of one dump (field 0 the
    carrier word, 1 the code word's low part)."""

    def damage(text: str) -> str:
        head, body = text.split(f"excerpt_{excerpt}[EXCERPT_DUMPS] = {{\n", 1)
        rows = body.split("\n")
        words = re.findall(r"0x[0-9A-F]{8}u", rows[index])
        assert len(words) == 2, rows[index]
        rows[index] = rows[index].replace(words[field], f"0x{int(words[field][:-1], 16) ^ 0x100:08X}u")
        return head + f"excerpt_{excerpt}[EXCERPT_DUMPS] = {{\n" + "\n".join(rows)

    return damage


@pytest.mark.parametrize("field", [0, 1])
def test_a_word_that_is_not_the_excerpt_s_is_counted_and_printed(field, program):
    damage = _damaged(1, 17, field)
    p = program(f"damaged-{field}", damage=damage)
    good = program()
    _run(p, range(1, EXCERPT))
    _run(good, range(1, 18))
    lines = p.second()
    x, (w,) = _x(lines), _lines(lines)["W"]
    assert (x["differences"], x["checked"], x["restarts"]) == (1, 3 * (EXCERPT - 1), 0)
    # the slot, its dump's count, the excerpt's dump, the loop's two words and the excerpt's
    assert w[:3] == [1, 18, 17] and w[3 + field] == w[5 + field] ^ 0x100 and w[4 - field] == w[6 - field]
    # the loop's words are those of the program built on the whole excerpt
    carr, code = re.findall(r"0x[0-9A-F]{8}u", _excerpt_rows(good, 1)[17])
    assert w[3:5] == [int(carr[:-1], 16), int(code[:-1], 16)]
    # the excerpt comes round again: the difference is counted again, and printed once
    _run(p, range(EXCERPT, 2 * EXCERPT))
    lines = p.second()
    assert _x(lines)["differences"] == 2 and "W" not in _lines(lines)
    # a run of the program begins afresh: the difference is counted from none and printed again
    p = program(f"damaged-{field}", damage=damage)
    _run(p, range(1, EXCERPT))
    lines = p.second()
    assert _x(lines)["differences"] == 1 and _lines(lines)["W"] == [w]


def test_a_name_is_one_build(program):
    # a program asked for by a name that another build has is refused, not answered with
    # that build
    first = program("one-build", seconds=4)
    assert program("one-build", seconds=4).lib._name == first.lib._name
    for other in ({}, {"seconds": 5}, {"seconds": 4, "damage": lambda text: text}):
        with pytest.raises(ValueError, match="one-build is a program built with other options"):
            program("one-build", **other)


def test_the_high_part_of_the_code_word_is_compared(program):
    hi = ".code_step_hi = 0x00000001u, .dumps = excerpt_1"
    p = program("damaged-hi", damage=lambda text: text.replace(hi, hi.replace("1u", "0u")))
    _run(p, range(1, 8))
    lines = p.second()
    x, (w,) = _x(lines), _lines(lines)["W"]
    # the L5 excerpt's loop gives a code word above 32 bits at every dump; the low words agree
    assert (x["differences"], x["checked"]) == (7, 21) and w[:3] == [1, 1, 0] and w[3:5] == w[5:7]


def _excerpt_rows(p, excerpt: int) -> list[str]:
    text = (p.directory / "excerpt.h").read_text()
    return text.split(f"excerpt_{excerpt}[EXCERPT_DUMPS] = {{\n", 1)[1].split("\n")


def test_the_excerpt_starts_over(program):
    p = program()
    # the loop is set up anew at the excerpt's end: the words of the second and third time
    # round are the excerpt's again, which a loop that ran on would not give
    _run(p, range(1, 2 * EXCERPT + 6))
    x = _x(p.second())
    n = 3 * (2 * EXCERPT + 5)
    assert (x["restarts"], x["updates"], x["checked"], x["differences"]) == (6, n, n, 0)
    _run(p, range(2 * EXCERPT + 6, 3 * EXCERPT + 1), slots=(2,))
    assert _x(p.second())["restarts"] == 7


def test_a_lost_dump_goes_to_the_loop_and_stops_the_check_until_the_restart(program):
    p = program()
    _run(p, range(1, 11), slots=(1,))
    p.dump(1, 13, lost=2)
    x = _x(p.second())
    # the loop was told (it says so in its result), and its words are not compared
    assert (x["events"], x["updates"], x["checked"], x["differences"]) == (EV_GAP, 11, 10, 0)
    _run(p, range(14, 14 + EXCERPT - 11), slots=(1,))  # to the excerpt's end
    x = _x(p.second())
    assert (x["events"], x["checked"], x["differences"], x["restarts"]) == (0, 10, 0, 1)
    _run(p, range(14 + EXCERPT - 11, 14 + EXCERPT - 11 + 7), slots=(1,))
    x = _x(p.second())
    assert (x["checked"], x["differences"], x["restarts"]) == (17, 0, 1)
    # the other slots' checks were never stopped
    _run(p, range(1, 6), slots=(0, 2))
    assert _x(p.second())["checked"] == 27


def test_the_service_line_names_the_excerpt_s_length(program):
    for name, loops, length in (("loops", 1, EXCERPT), ("default", 0, 0)):
        kind, values = check_service.fields(program(name, loops=loops).first[0])
        assert kind == "SERVICE" and values[-1] == length


def _one_slot(p, seconds, rng) -> tuple[list[tuple[int, int]], int]:
    """Slot 1 alone through seconds of made-up dumps with losses drawn by `rng`: its count
    and lost dumps at each second's end as the S lines give them, and the updates the
    program compared."""
    count, points, checked = 0, [], 0
    for _ in range(seconds):
        for _ in range(rng.randrange(1, EXCERPT + 12)):
            lost = rng.choice((0,) * 150 + (1, 1, 2, 5))
            # the program counts the dumps gone before a slot's first one itself
            p.dump(1, count + lost + 1, lost=lost if count else 0)
            count += lost + 1
        lines = _lines(p.second())
        (s,) = (v for v in lines["S"] if v[1] == 1)
        points.append((s[2], s[4]))
        checked = dict(zip(X, lines["X"][0], strict=True))["checked"]
    return points, checked


def test_the_program_compares_no_fewer_updates_than_the_checker_s_bound(program):
    rng = random.Random(7)
    slack, lossy = [], 0
    for _ in range(150):
        points, checked = _one_slot(program(), rng.randrange(1, SECONDS + 1), rng)
        slack.append(checked - check_service.fewest_compared(points, EXCERPT))
        lossy += points[-1][1] > 0
        assert points[-1][1] or slack[-1] == 0  # without a lost dump every update is compared
    # never under the bound, in runs that lost dumps and in runs that lost none
    assert min(slack) == 0 and max(slack) > 0 and 50 < lossy < 140, (sorted(slack), lossy)
    # the bound is reached with the dumps lost where they cost the most: a second's first
    # update, and with it the first of each excerpt begun in the second
    p = program()
    _run(p, range(1, 8), slots=(1,))
    p.second()
    p.dump(1, 9, lost=1)
    _run(p, range(10, EXCERPT + 2), slots=(1,))
    p.dump(1, EXCERPT + 4, lost=2)
    _run(p, range(EXCERPT + 5, EXCERPT + 20), slots=(1,))
    lines = _lines(p.second())
    points = [(7, 0), (EXCERPT + 19, 3)]
    assert [(v[2], v[4]) for v in lines["S"] if v[1] == 1] == points[1:]
    assert dict(zip(X, lines["X"][0], strict=True))["checked"] == 7
    assert check_service.fewest_compared(points, EXCERPT) == 7


def test_dumps_gone_before_a_slot_s_first_are_lost_dumps_to_its_loop(program):
    p = program()
    p.dump(0, 3)  # the slot's first two dumps were never read
    _run(p, range(4, 9), slots=(0,))
    x = _x(p.second())
    assert (x["events"], x["updates"], x["checked"], x["differences"]) == (EV_GAP, 6, 0, 0)


def test_the_windows_without_power_are_reported(program):
    # a lock window is a thousand dumps: the L1 C/A excerpt with every sum zero
    def dead(text: str) -> str:
        head, body = text.split("excerpt_0[EXCERPT_DUMPS] = {\n", 1)
        rows, rest = body.split("\n};\n", 1)
        rows = re.sub(r"\{\{[-0-9, ]+\}", "{{0, 0, 0, 0, 0, 0, 0, 0}", rows)
        return head + "excerpt_0[EXCERPT_DUMPS] = {\n" + rows + "\n};\n" + rest

    p = program("dead", excerpt_dumps=1100, damage=dead)
    _run(p, range(1, 900), slots=(0, 1))
    assert _x(p.second())["no_power"] == 0
    _run(p, range(900, 1099), slots=(0, 1))
    x = _x(p.second())
    assert (x["no_power"], x["restarts"]) == (1, 0)
    # a window that closed is no word of the link: only a gap and a late commit are told
    assert x["events"] == 0
    # the largest count since the setup: it stands when the excerpt has started over
    _run(p, range(1099, 1200), slots=(0, 1))
    x = _x(p.second())
    assert (x["no_power"], x["restarts"]) == (1, 2)


def test_a_late_verdict_reaches_the_loop(program):
    p = program()
    _run(p, range(1, 6), slots=(2,))
    p.verdict(2, 4, in_time=True)
    p.dump(2, 6)
    assert _x(p.second())["events"] == 0
    p.verdict(2, 5, in_time=False)
    p.dump(2, 7)
    x = _x(p.second())
    # the loop says in its next result that it was told; its words stay the excerpt's
    assert (x["events"], x["checked"], x["differences"]) == (EV_LATE, 7, 0)
    p.dump(2, 8)
    assert _x(p.second())["events"] == 0


def test_a_start_the_loop_refuses_is_a_difference_at_every_dump(program):
    # the E5a excerpt with a PRN that has no secondary code: its loop cannot start
    start = ".signal = LOOP_E5A, .prn = "
    p = program("refused", damage=lambda text: text.replace(start, start + "99"))
    _run(p, range(1, 8))
    lines = p.second()
    x, (w,) = _x(lines), _lines(lines)["W"]
    assert (x["differences"], x["checked"], x["updates"]) == (7, 21, 21)
    assert w[:5] == [2, 1, 0, 0, 0]
    # and no update of it is run: the time is the other two slots'
    assert (x["ticks"], x["longest"]) == (STEP * 14, STEP)
    # A lost dump rests the comparison of a loop that runs, whose words are then not the
    # excerpt's. This one has none: every dump goes on differing, over the lost ones, the
    # excerpt's end and the first dump of the excerpt begun anew.
    p.dump(2, 10, lost=2)
    for count in range(11, 11 + EXCERPT):
        p.dump(2, count)
    x = _x(p.second())
    assert (x["differences"], x["checked"], x["restarts"]) == (7 + 1 + EXCERPT, 21 + 1 + EXCERPT, 1)


def test_the_default_build_prints_no_loops_line(program):
    p = program("default", loops=0)
    assert "standin 0x00000001 loops 0x00000000 slots 0x00000003" in p.first[0]
    _run(p, range(1, 30))
    for _ in range(3):
        lines = _lines(p.second())
        assert set(lines) <= {"C", "S", "T", "L", "Q"} and len(lines["S"]) == 3
    # and a build with the loops prints its line every second, the last before the END
    p = program()
    for sec in range(1, SECONDS + 1):
        last = sec == SECONDS
        assert [line.split()[0] for line in p.second()][-3 - last :] == ["L", "Q", "X", *(["END"] * last)]


def test_a_setup_s_failure_is_printed_after_the_second_that_is_being_printed(program):
    # Under a kernel the seconds are printed by another task than the one that prints a
    # setup's failure, and text has one writer at a time: the failure's line waits for the
    # second that is being printed. With the sets the run's seconds begin before the setup's
    # last request, the sets' period, has its answer: here it never gets one.
    p = program("sets", loops=0, set_read=1)
    lib, cfg = p.lib, p.cfg
    session = Session(number=2, n_channels=10, n_sums=8, n_inputs=2, code_len_max=10230, build_id=0x1234)
    assert lib.service_setup(ctypes.byref(session), None, None, 0) == 0
    while request := cfg.next_request(cfg.request_ctx):
        r = ctypes.cast(request, ctypes.POINTER(Request)).contents
        if r.kind == REQ_WRITE and r.addr == R.MEAS_PERIOD:
            break
        cfg.request_done(cfg.request_ctx, request, OK)
    assert p.console()[0].startswith("SERVICE period ") and not lib.service_reporting()
    lib.service_host_advance(SECOND)
    assert lib.service_second() == 1 and lib.service_reporting() == 1
    lib.service_host_advance(5 * SECOND)
    assert lib.service_second() == 0 and p.console() == [] and not lib.service_done()
    lib.service_print()
    printed = p.console()
    assert printed and not lib.service_reporting() and not any("FAILED" in line for line in printed)
    assert lib.service_second() == 0 and lib.service_done()
    (line,) = p.console()
    assert line.startswith("SETUP_FAILED 0x00000003 ")  # where the setup was: the sets' period


MS = SECOND // 1000  # ticks of the host's clock in a millisecond
T = ("sec", "lat_min", "lat_half", "lat_99", "lat_max", "pass", "link", "busy", "standin", "over", "tpms", "unprinted")


def _sets(program):
    """A program that reads the measurement set, its clock still between the test's steps
    and its next set due (the setup answered the run's first), and a function that answers
    its next request for a set (None when none is due)."""
    p = program("sets", loops=0, set_read=1)
    p.lib.service_host_clock(0)
    p.lib.service_traffic_wait_ms.restype = ctypes.c_uint32
    assert p.cfg.next_request(p.cfg.request_ctx) is None and p.lib.service_traffic_wait_ms(1000) == 100
    p.lib.service_host_advance(100 * MS)
    cfg = p.cfg

    def read(seq: int | None = None, status: int = OK):
        request = cfg.next_request(cfg.request_ctx)
        if request is None:
            return None
        r = Request.from_address(request)
        assert r.kind == REQ_SET
        if seq is not None:
            r.set.seq = seq
            cfg.request_done(cfg.request_ctx, request, status)
        return request

    return p, read


def _t(lines: list[str]) -> dict[str, int]:
    (values,) = _lines(lines)["T"]
    return dict(zip(T, values, strict=True))


def test_a_set_is_due_a_period_after_the_one_before_was_asked_for(program):
    # the period here is the build's 100 ms; the read itself takes 30 of them
    p, read = _sets(program)
    lib, cfg = p.lib, p.cfg
    request = read()
    assert request is not None and read() is None  # one request at a time
    lib.service_host_advance(30 * MS)
    cfg.request_done(cfg.request_ctx, request, OK)
    lib.service_host_advance(70 * MS - 1)
    assert read() is None
    lib.service_host_advance(1)
    assert read(1) is not None


def test_the_traffic_s_task_is_told_how_long_it_may_sleep(program):
    p, read = _sets(program)
    lib = p.lib
    wait = lib.service_traffic_wait_ms
    assert wait(10) == 0  # a set is due
    assert read(1) is not None
    # then for a period: the longest sleep the task allows itself, and near the due time
    # the milliseconds left, rounded up, so that the task wakes after it and not before
    assert wait(10) == 10 and wait(250) == 100
    lib.service_host_advance(95 * MS)
    assert wait(10) == 5
    lib.service_host_advance(4 * MS + 1)
    assert wait(10) == 1
    lib.service_host_advance(MS - 2)
    assert wait(10) == 1
    lib.service_host_advance(1)
    assert wait(10) == 0 and read(2) is not None
    # past the due time the answer stays 0, half the clock's turn and more
    lib.service_host_advance(500 * MS)
    assert wait(10) == 0


def test_a_program_without_the_set_read_has_no_due_time(program):
    p = program("default", loops=0)
    p.lib.service_traffic_wait_ms.restype = ctypes.c_uint32
    assert p.lib.service_traffic_wait_ms(10) == 10
    p.lib.service_host_advance(SECOND)
    assert p.lib.service_traffic_wait_ms(7) == 7


def test_the_sets_read_past_the_eight_a_second_prints_are_counted(program):
    p, read = _sets(program)
    lib = p.lib
    for seq in range(1, 11):  # ten sets in the first second
        assert read(seq) is not None
        lib.service_host_advance(100 * MS)
    assert lib.service_second() == 1
    lib.service_print()
    lines = p.console()
    printed = _lines(lines)["M"]
    assert sorted({m[1] for m in printed}) == list(range(1, 9)) and len(printed) == 8 * 3
    assert _t(lines)["unprinted"] == 2
    # A set that was passed over is not the next second's first: it was counted. A read
    # that failed, the latches before the first strobe and a set read again are no sets.
    for seq, status in ((10, OK), (11, TIMEOUT), (0, OK), (11, OK), (11, OK)):
        assert read(seq, status) is not None
        lib.service_host_advance(100 * MS)
    lines = p.second()
    assert {m[1] for m in _lines(lines)["M"]} == {11} and _t(lines)["unprinted"] == 0
    # and past the eight a set read again is counted once
    for seq in (*range(12, 21), 20, 20, 21):
        assert read(seq) is not None
        lib.service_host_advance(50 * MS)
        assert read() is None
        lib.service_host_advance(50 * MS)
    lib.service_host_advance(SECOND)
    assert lib.service_second() == 1
    lib.service_print()
    assert _t(p.console())["unprinted"] == 2


def _pass(p, take: int = 0, frames: int = 0, ticks: int = 0, dump: int = 0) -> int:
    """One pass of the program that does as told: 1 when the program calls it idle."""
    p.lib.service_host_pass(take, frames, ticks, dump)
    assert p.lib.service_pass() == OK
    return p.lib.service_idle()


def test_a_pass_is_at_work_when_it_takes_a_dump_or_sends_a_request_s_frame(program):
    # the bare loop's share is the time of those passes, and a shell waits after the others
    p, _ = _sets(program)
    p.lib.service_host_taken.restype = ctypes.c_void_p
    # a request taken whose first frame the pass holds back: nothing went out
    assert _pass(p, take=1, ticks=5 * MS) == 1
    request = p.lib.service_host_taken()
    assert Request.from_address(request).kind == REQ_SET
    # its frames go out in the passes after it, which take no request
    assert _pass(p, frames=1, ticks=7 * MS) == 0
    assert _pass(p, frames=2, ticks=1 * MS) == 0
    assert _pass(p, ticks=20 * MS) == 1
    assert _pass(p, dump=1, ticks=2 * MS) == 0
    assert _pass(p, ticks=30 * MS) == 1
    p.cfg.request_done(p.cfg.request_ctx, request, OK)
    assert _t(p.second())["link"] == 7 + 1 + 2  # thousandths of the second


def test_the_first_second_s_share_is_without_the_setup_s_work(program):
    p = program("default", loops=0)
    lib = p.lib
    lib.service_host_taken.restype = ctypes.c_void_p
    lib.service_host_clock(0)
    assert _setup(p) == 0
    assert _pass(p, take=1, frames=1, ticks=50 * MS) == 0  # a frame that programs a slot
    p.cfg.request_done(p.cfg.request_ctx, lib.service_host_taken(), OK)
    p.stamps()
    assert _pass(p, dump=1, ticks=4 * MS) == 0
    lib.service_host_advance(SECOND - 4 * MS)
    assert lib.service_second() == 1
    lib.service_print()
    assert _t(p.console())["link"] == 4


@pytest.mark.parametrize(
    "latencies, figures",
    [
        # a bin is 3 ticks here and the last one begins at 765: what is longer is in it,
        # and the longest of the second is all that is known of it
        ([900], (900, 900, 900, 900)),
        ([800, 900, 1000], (800, 1000, 1000, 1000)),
        ([766], (766, 766, 766, 766)),
        ([10] * 99 + [2000], (10, 12, 12, 2000)),
        ([10] * 98 + [2000] * 2, (10, 12, 2000, 2000)),
        ([10, 20, 30], (10, 21, 30, 30)),
        ([763, 2000], (763, 765, 2000, 2000)),  # the bin before the last has its edge
    ],
)
def test_a_latency_past_the_last_bin_keeps_the_second_s_figures_in_order(program, latencies, figures):
    p = program("default", loops=0)
    _run(p, range(1, 30))
    for count, latency in enumerate(latencies):
        p.verdict(0, count + 1, True, latency)
    t = _t(p.second())
    assert (t["lat_min"], t["lat_half"], t["lat_99"], t["lat_max"]) == figures


def test_a_latency_bin_that_is_full_stays_full(program):
    # 16 bits a bin: one more verdict must not empty it, or the second's median comes out
    # as its longest latency
    p = program("default", loops=0)
    _run(p, range(1, 30))
    verdict = p.cfg.handler.verdict
    for count in range(1, 0x10000 + 1):
        verdict(None, 0, count, 1, 1)
    for count in range(3):
        verdict(None, 1, count + 1, 1, 700)
    t = _t(p.second())
    assert (t["lat_min"], t["lat_half"], t["lat_max"]) == (1, 3, 700)


def test_a_report_less_than_two_seconds_late_is_followed_by_the_next_at_once(program):
    p = program("default", loops=0)
    lib = p.lib
    lib.service_host_clock(0)
    _run(p, range(1, 30))
    lib.service_host_advance(2 * SECOND + 999 * MS)
    assert lib.service_second() == 1
    lib.service_print()
    assert _t(p.console())["sec"] == 1
    assert lib.service_second() == 1  # the second second ended meanwhile
    lib.service_print()
    assert _t(p.console())["sec"] == 2 and lib.service_second() == 0


def test_a_report_two_seconds_late_takes_the_number_of_the_second_it_ends_in(program):
    # Its figures are of every second since the last, the numbers between are not printed,
    # and the next second is due at its own time: the lag does not add up toward half
    # the timer's turn, where a second that is due would read as not due for as long.
    p = program("default", loops=0)
    lib = p.lib
    lib.service_host_clock(0)
    _run(p, range(1, 30))
    lib.service_host_advance(3 * SECOND + 500 * MS)
    assert lib.service_second() == 1
    lib.service_print()
    assert _t(p.console())["sec"] == 3 and lib.service_second() == 0
    lib.service_host_advance(500 * MS - 1)
    assert lib.service_second() == 0
    lib.service_host_advance(1)
    assert lib.service_second() == 1
    lib.service_print()
    assert _t(p.console())["sec"] == 4
    # a report that comes after the run's last second is the last
    lib.service_host_advance(20 * SECOND)
    assert lib.service_second() == 1
    lib.service_print()
    lines = p.console()
    assert _t(lines)["sec"] == SECONDS and lines[-1] == f"END 0x{SECONDS:08X}" and lib.service_done()


def test_the_stacks_a_shell_names_are_printed_once_before_the_end(program):
    p = program("default", loops=0)
    _run(p, range(1, 30))
    marks = (ctypes.c_uint32 * 4)(700, 180, 0, 333)
    for sec in range(1, SECONDS + 1):
        if sec >= SECONDS - 1:
            p.lib.service_stacks(marks)  # a shell with tasks names them before each print
        lines = p.second()
        kinds = [line.split()[0] for line in lines]
        assert kinds.count("H") == (sec == SECONDS)
    assert lines[-2:] == ["H 0x000002BC 0x000000B4 0x00000000 0x0000014D", f"END 0x{SECONDS:08X}"]
    assert check_service.fields(lines[-2]) == ("H", [700, 180, 0, 333])


def test_a_shell_without_tasks_prints_no_stack_line(program):
    # nor does a run whose shell named them in the run before and not in this one
    p = program("default", loops=0)
    _run(p, range(1, 30))
    printed = [line.split()[0] for _ in range(SECONDS) for line in p.second()]
    assert printed[-1] == "END" and "H" not in printed


EDGE = 100_000  # ticks of the host's clock between two edges of the event input
FOUR = 4 << 32  # the ratio the stamps give: 250,000 samples a second of a million ticks


def _setup(p, edge: int = 0) -> int:
    """Set the program up anew, as a shell does for its next run: the setup's status."""
    session = Session(number=2, n_channels=10, n_sums=8, n_inputs=2, code_len_max=10230, build_id=0x1234)
    return p.lib.service_setup(ctypes.byref(session), None, None, edge)


@pytest.fixture
def levels(program):
    """A program with the event input and the far end's answer to the setup's level writes
    and reads: of one address a status for its write and one for its read, and whether the
    write is taken."""
    p = program("ratio", loops=0, edge=EDGE, sample_hz=250_000)
    p.lib.service_host_level.argtypes = [ctypes.c_uint16, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    p.console()
    yield p, p.lib.service_host_level
    p.lib.service_host_level(0, OK, OK, 1)


@pytest.mark.parametrize("addr", [R.INPUT_FMT, R.CTRL, R.EVT_CTRL])
def test_a_level_write_that_fails_refuses_the_setup(levels, addr):
    p, level = levels
    level(addr, TIMEOUT, OK, 1)
    assert _setup(p, EDGE) == -1
    assert p.console()[-1] == f"REFUSED WRITE 0x{TIMEOUT:08X}"
    level(0, OK, OK, 1)
    assert _setup(p, EDGE) == 0


def test_an_input_format_the_core_did_not_take_refuses_the_setup(levels):
    # The frame goes out and the mover is content: the slots of input 1 would run on
    # samples read as real, with every frame in order and no slot marked.
    p, level = levels
    level(R.INPUT_FMT, OK, OK, 0)
    assert _setup(p, EDGE) == -1
    assert p.console()[-1] == "REFUSED INPUT_FMT 0x00000000"
    # and a read back that fails is no confirmation
    level(R.INPUT_FMT, OK, TIMEOUT, 1)
    assert _setup(p, EDGE) == -1
    assert p.console()[-1] == f"REFUSED WRITE 0x{TIMEOUT:08X}"
    level(0, OK, OK, 1)
    assert _setup(p, EDGE) == 0 and not any("REFUSED" in line for line in p.console())


def test_the_strobe_s_period_is_written_again_until_it_lands(program):
    # without it no strobe comes: a run that went on would read no set and say why nowhere
    p = program("sets", loops=0, set_read=1)
    cfg = p.cfg
    assert _setup(p) == 0

    def period(status: int) -> None:
        while True:
            request = cfg.next_request(cfg.request_ctx)
            r = Request.from_address(request)
            if r.kind == REQ_WRITE and r.addr == R.MEAS_PERIOD:
                cfg.request_done(cfg.request_ctx, request, status)
                return
            assert r.kind != REQ_SET  # no set is asked for before the period is written
            cfg.request_done(cfg.request_ctx, request, OK)

    period(TIMEOUT)
    period(TIMEOUT)
    period(OK)
    assert Request.from_address(cfg.next_request(cfg.request_ctx)).kind == REQ_SET


def test_a_ratio_s_failure_names_an_event_of_its_own_run(program):
    p = program("ratio", loops=0, edge=EDGE, sample_hz=250_000)
    lib = p.lib
    assert p.stamp[0] >= 3  # the run before read its events
    p.stamp_status = TIMEOUT  # and in this one no read of the event's words succeeds
    p.console()
    assert _setup(p, EDGE) == 0
    for _ in range(40):
        p.stamps()
        lib.service_host_advance(EDGE)
        lib.service_second()
        if lib.service_done():
            break
    assert p.console()[-1] == "RATIO_FAILED 0x00000000"
    # two stamps read, one measurement and no ratio yet, and then none: the second's number
    p.stamp_status = OK
    assert _setup(p, EDGE) == 0
    p.stamps()
    lib.service_host_advance(EDGE)
    p.stamps()
    read, p.stamp_status = p.stamp[0], TIMEOUT
    for _ in range(40):
        lib.service_host_advance(EDGE)
        p.stamps()
        lib.service_second()
        if lib.service_done():
            break
    assert p.console()[-1] == f"RATIO_FAILED 0x{read:08X}" and p.stamp[0] > read


def test_a_run_counts_its_own_failed_reads(program):
    # the link's count runs on from run to run
    p = program("failures", loops=0)
    lib = p.lib

    def failures(count: int) -> int:
        lib.service_host_read_failures(count)
        (line,) = _lines(p.second())["L"]
        return line[3]

    _run(p, range(1, 30))
    assert [failures(0), failures(3), failures(3)] == [0, 3, 3]
    # the next run: none of its own, then two, one of them in its open
    lib.service_host_read_failures(4)
    assert _setup(p) == 0
    p.stamps()
    _run(p, range(1, 30))
    assert [failures(4), failures(5), failures(5)] == [1, 2, 2]
    # and a run cut before a second of it was printed hands its failures to the next
    lib.service_host_read_failures(9)
    assert _setup(p) == 0
    assert _setup(p) == 0
    p.stamps()
    _run(p, range(1, 30))
    assert failures(9) == 4


@pytest.mark.parametrize("stamps", ["failed", "not read"])
def test_a_ratio_that_no_stamp_renews_is_given_up_by_the_clock(program, stamps):
    p = program("ratio", loops=0, edge=EDGE, sample_hz=250_000)
    lib = p.lib

    def second(read: bool = True) -> int:
        lib.service_host_advance(SECOND)
        if read:
            p.stamps()
        lib.service_pass()
        return lib.service_host_ratio()

    assert lib.service_host_ratio() == FOUR
    assert [second() for _ in range(6)] == [FOUR] * 6
    # a stamp whose read fails gives the ratio code nothing to count, and one that finds no
    # room is not read at all: the ratio in use grows old all the same
    p.stamp_status = TIMEOUT
    assert [second(stamps == "failed") for _ in range(5)] == [FOUR] * 4 + [0]
    # it is given up for the ratio code too: a measurement far from the rated ratio is
    # refused there, and brings none back
    p.stamp_status, p.stamp[2] = OK, 4 * p.stamp[2]
    lib.service_host_advance(SECOND)
    assert p.stamps() == 2 and lib.service_host_ratio() == 0
    # two measurements that agree give one again
    p.stamp[2] //= 4
    assert [second(), second()] == [0, FOUR]


def test_the_last_second_is_reported_after_a_check_of_the_commits_that_wait(program):
    p = program()
    _run(p, range(1, 7), slots=(2,))
    # dump 6's pair finished late, after the run's last check of the link counters
    p.lib.service_host_waits(2, 6)
    for _ in range(SECONDS - 1):
        assert "K" not in _lines(p.second())
    lines = _lines(p.second())
    sec, k, count, crc, gaps, marks = lines["S"][2]
    assert (sec, k, count, gaps, marks) == (SECONDS, 2, 6, 0, 1)
    assert lines["K"] == [[2, 6, crc]] and "END" in lines
