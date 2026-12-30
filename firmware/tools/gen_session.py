"""Host side of the service program with the observation chain: the session excerpt its
chain runs on, and the log the model writes of it.

    gen_session.py SESSION [--hz N] [--dumps D]

SESSION is a session of record with latch sets every 100 ms. Ten of its tracks make the
excerpt's slots: five GPS L1 C/A tracks, then five pilots, of which each GPS L5 one has its
satellite's L1 track among the five. The chain forms N observations a second (1, 2, 5 or
10) of every latch set. With --dumps only the sets whose dumps under way are before dump D
are kept, and of each track the dumps those sets need.

build/session.h holds what the chain is given in place of a loop's results and of the
core's latches. Per L1 slot and dump: the in-phase prompt, which the decode takes, and the
change of the carrier's step word, each in 16 bits. Per pilot: the dumps at which the step
word changes, with the change. A change that does not fit 16 bits is SESSION_ESCAPE, and
the word itself is the next of the slot's list. Per slot the dumps at which something else
happened that the slot rules take, as SESSION_ bits: a lock window closed (and locked), a
coherent sum was completed (coasted on, or taken near the wrap), the secondary code was
found (its polarity negative) or dropped, the hold of the integrator began or ended. Per
latch set and slot: the four latched words, and the Doppler and the C/N0 of the result of
the dump under way, which the observation carries. Nothing else of a result reaches an
observation.

build/session_<N>.olog is the model's log of the same tracks and sets (`fpgamodel.session`'s
`run`): what the chain must log. Run with PYRX_CAPTURES set: the tracks' streams are read
from its loops/record, and the session and each stream must be the ones the repository
lists by their digests.
"""

import argparse
import hashlib
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import numpy as np
from pyrx.tracking import PLI_LOCKED

import paths
from fpgamodel import regmap, session, stream
from fpgamodel.channel import nco_step
from fpgamodel.loop import (
    EV_COAST,
    EV_GAP,
    EV_LATE,
    EV_SUM,
    EV_SYNC,
    EV_SYNC_DROPPED,
    EV_WINDOW,
)
from fpgamodel.obs import NEAR_WRAP

BUILD = paths.BUILD
TRACKS = (
    "parked-L1CA-04", "parked-L1CA-18", "parked-L1CA-26", "parked-L1CA-27", "parked-L1CA-31",
    "parked-L5-04", "parked-L5-18", "parked-L5-26", "parked-L5-27", "parked-E5A-02",
)  # fmt: skip
RATES = (1, 2, 5, 10)
SIGNALS = {"L1CA": "LOOP_L1CA", "L5": "LOOP_L5", "E5A": "LOOP_E5A"}
ESCAPE = -32768
WINDOW, LOCKED, SUM, COAST, WRAP, SYNC, NEGATIVE, DROPPED, FADE = (1 << i for i in range(9))
TESTS = Path(__file__).resolve().parents[2] / "fpga" / "model" / "tests"


def of_record(path: Path, listed_in: str) -> Path:
    """The path of a file of record, its bytes the ones the list of digests names for it.
    ValueError for another file under its name."""
    listed = dict(reversed(line.split()) for line in (TESTS / listed_in).read_text().splitlines())
    if hashlib.sha256(path.read_bytes()).hexdigest() != listed.get(path.name):
        raise ValueError(f"{path}: not the file of record that {listed_in} lists")
    return path


def excerpt(header: session.Header, sets, hz: int, dumps: int | None = None, tracks=TRACKS):
    """The session of the excerpt: `tracks` of the session as its slots, in that order,
    `hz` epochs a second, and the latch sets, of which with `dumps` only those are kept
    whose dumps under way are all before that dump. ValueError for what the session does
    not have."""
    if hz not in RATES or header.grid_ms != 100:
        raise ValueError(
            f"{hz} observations a second of a session with a set every {header.grid_ms} ms"
        )
    names = [name for name, _ in header.tracks]
    missing = [name for name in tracks if name not in names]
    if missing:
        raise ValueError(f"the session has no track {', '.join(missing)}")
    slot_of = {names.index(name): slot for slot, name in enumerate(tracks)}
    kept = []
    for s in sets:
        held = {slot_of[k]: m for k, m in s.slots.items() if k in slot_of}
        if dumps is None or all(m.epoch < dumps for m in held.values()):
            kept.append(session.LatchSet(s.seq, s.sample, held))
    cut = replace(
        header,
        grid_ms=1000 // hz,
        tracks=tuple(header.tracks[names.index(name)] for name in tracks),
    )
    return cut, kept


def slot_parts(h: stream.Header, records: np.ndarray, n_dumps: int) -> dict:
    """What a slot's part of the header is made of, from the first `n_dumps` whole dumps of
    its stream: the prompts, the word changes as (dump, change) pairs, the escaped words,
    the marks as (dump, bits) pairs, the sync's origin. ValueError for what an excerpt
    cannot hold."""
    skip = int(h.skip_first)
    r = records[skip : skip + n_dumps]
    if len(r) != n_dumps or n_dumps > 65536:
        raise ValueError(
            f"{n_dumps} dumps of a stream of {len(records) - skip}, or more than 16 bits count"
        )
    if (r["epoch"] != np.arange(1, n_dumps + 1)).any():
        raise ValueError("the stream's dumps are not counted one by one from its first whole one")
    if (
        r["lost"].any()
        or r["late"].any()
        or r["ended"].any()
        or (r["events"] & (EV_GAP | EV_LATE)).any()
    ):
        raise ValueError("a lost dump, a late commit or the loop's end inside the excerpt")
    pilot = h.signal != "L1CA"
    prompts = r["sums"][:, 2]
    if not pilot and ((prompts < -32768).any() or (prompts > 32767).any()):
        raise ValueError("a prompt that does not fit 16 bits")
    word0 = nco_step(h.f_if + h.doppler0, h.fs)
    words = np.concatenate(([word0], r["carr_step"].astype(np.int64)))
    change = (np.diff(words) + 2**31) % 2**32 - 2**31
    far = (change <= ESCAPE) | (change > 32767)
    escapes = r["carr_step"][far].tolist()
    change = np.where(far, ESCAPE, change)
    events = r["events"]
    bits = np.zeros(n_dumps, dtype=np.int64)
    window = (events & EV_WINDOW) != 0
    bits |= np.where(window, WINDOW, 0)
    bits |= np.where(window & (r["lock_valid"] != 0) & (r["phase_lock"] >= PLI_LOCKED), LOCKED, 0)
    origins = set()
    if pilot:
        summed = (events & EV_SUM) != 0
        bits |= np.where(summed, SUM, 0)
        bits |= np.where(summed & ((events & EV_COAST) != 0), COAST, 0)
        bits |= np.where(
            summed & (r["phase_valid"] != 0) & (np.abs(r["phase_error"]) >= NEAR_WRAP), WRAP, 0
        )
        synced = (events & EV_SYNC) != 0
        bits |= np.where(synced, SYNC, 0) | np.where(synced & (r["sync_polarity"] < 0), NEGATIVE, 0)
        bits |= np.where((events & EV_SYNC_DROPPED) != 0, DROPPED, 0)
        origins = set(r["sync_origin"][synced].tolist())
        if len(origins) > 1:
            raise ValueError("the secondary code found at two origins inside the excerpt")
    else:
        fading = np.concatenate(([0], r["fading"].astype(np.int64)))
        bits |= np.where(np.diff(fading) != 0, FADE, 0)
    at = np.flatnonzero(bits)
    changed = np.flatnonzero(change)
    return {
        "pilot": pilot,
        "word0": word0,
        "prompts": prompts.tolist(),
        "changes": change.tolist(),
        "words": list(zip(changed.tolist(), change[changed].tolist(), strict=True)),
        "escapes": escapes,
        "marks": list(zip(at.tolist(), bits[at].tolist(), strict=True)),
        "origin": origins.pop() if origins else 0,
    }


def _array(kind: str, name: str, rows: list[str], per_line: int) -> str:
    rows = rows or ["0"]  # an array has an element
    lines = [", ".join(rows[i : i + per_line]) for i in range(0, len(rows), per_line)]
    return f"static const {kind} {name}[{len(rows)}] = {{\n    " + ",\n    ".join(lines) + ",\n};\n"


def header_text(header: session.Header, sets, streams) -> tuple[str, dict[str, int]]:
    """The text of session.h for an excerpt's session and its tracks' streams, and the
    bytes of flash its parts take: the L1 slots' dumps, the pilots' words, the marks, the
    sets."""
    by_slot, partners = session.slots(header)
    if len(header.tracks) > 32 or len(sets) == 0:
        raise ValueError("an excerpt has a latch set, and at most 32 slots")
    n_l1 = sum(signal == "L1CA" for signal, _ in by_slot.values())
    if [signal == "L1CA" for signal, _ in by_slot.values()] != [True] * n_l1 + [False] * (
        len(by_slot) - n_l1
    ):
        raise ValueError("the L1 C/A slots are an excerpt's first")
    arrays, slot_rows, sizes = [], [], dict.fromkeys(("l1", "words", "marks", "sets"), 0)
    skips = []
    for slot, (name, _) in enumerate(header.tracks):
        h, records = streams[name]
        skip = int(h.skip_first)
        skips.append(skip)
        n_dumps = max((s.slots[slot].epoch - skip + 1 for s in sets if slot in s.slots), default=0)
        p = slot_parts(h, records, max(n_dumps, 0))
        ratio = Fraction(h.f_if) / Fraction(h.fs)
        if p["pilot"]:
            arrays.append(_array("struct session_word", f"session_words_{slot}",
                                 [f"{{{d}, {c}}}" for d, c in p["words"]], 8))  # fmt: skip
            sizes["words"] += 4 * len(p["words"])
        else:
            arrays.append(_array("struct session_l1", f"session_l1_{slot}",
                                 [f"{{{a}, {c}}}" for a, c in zip(p["prompts"], p["changes"], strict=True)], 8))  # fmt: skip
            sizes["l1"] += 4 * len(p["prompts"])
        arrays.append(
            _array(
                "struct session_mark",
                f"session_marks_{slot}",
                [f"{{{d}, {b}}}" for d, b in p["marks"]],
                8,
            )
        )
        arrays.append(
            _array("uint32_t", f"session_escapes_{slot}", [f"0x{w:08X}u" for w in p["escapes"]], 8)
        )
        sizes["marks"] += 4 * len(p["marks"])
        sizes["words"] += 4 * len(p["escapes"])
        slot_rows.append(
            f"    {{.start = {{.signal = {SIGNALS[h.signal]}, .prn = {h.prn}u, .partner = {partners.get(slot, -1)}, "
            f".carr_step0 = 0x{p['word0']:08X}u, .if_num = {ratio.numerator}u, .if_den = {ratio.denominator}u, "
            f".skip_first = {'true' if skip else 'false'}}},\n"
            f"     .dumps = {max(n_dumps, 0)}u, .sync_origin = {p['origin']}u, "
            f".l1 = {'0' if p['pilot'] else f'session_l1_{slot}'}, "
            f".words = {f'session_words_{slot}' if p['pilot'] else '0'}, .n_words = {len(p['words']) if p['pilot'] else 0}u,\n"
            f"     .marks = session_marks_{slot}, .n_marks = {len(p['marks'])}u, .escapes = session_escapes_{slot}}},"
        )
    set_rows = []
    for s in sets:
        cells = []
        for slot, (name, _) in enumerate(header.tracks):
            m = s.slots.get(slot)
            if m is None:
                cells.append("{0}")
                continue
            if not 0 <= m.epoch < 2**31:
                raise ValueError("a count of dumps past 31 bits")
            _, records = streams[name]
            x = (
                records[m.epoch] if m.epoch < len(records) else None
            )  # the record of the dump under way
            if m.epoch - skips[slot] >= 0 and (
                x is None or int(x["epoch"]) != m.epoch - skips[slot] + 1
            ):
                raise ValueError(f"set {s.seq}: {name} has no record of the dump under way")
            doppler, cn0 = (
                (float(x["doppler"]), float(x["cn0"])) if m.epoch - skips[slot] >= 0 else (0.0, 0.0)
            )
            cells.append(f"{{0x{m.code_frac:08X}u, {m.chip_q}u, 0x{m.carr_phase:08X}u, {m.epoch}u, "
                         f"{doppler.hex()}, {cn0.hex()}}}")  # fmt: skip
        mask = sum(1 << slot for slot in s.slots)
        set_rows.append(f"    {{0x{s.sample:012X}ull, {s.seq}u, 0x{mask:08X}u, {{\n        "
                        + ",\n        ".join(cells) + "}},")  # fmt: skip
    sizes["sets"] = len(sets) * (16 + 32 * len(header.tracks))
    text = (
        f"/* Generated by gen_session.py: {len(sets)} latch sets of {', '.join(n for n, _ in header.tracks)}. */\n"
        f"#define SESSION_SLOTS {len(header.tracks)}\n"
        f"#define SESSION_L1 {n_l1}                  /* the first slots are the L1 C/A ones */\n"
        f"#define SESSION_SETS {len(sets)}u\n"
        f"#define SESSION_INTERVAL_MS {header.grid_ms}u\n"
        f"#define SESSION_FS_NUM {header.fs_num}u\n"
        f"#define SESSION_FS_DEN {header.fs_den}u\n"
        f"#define SESSION_ESCAPE ({ESCAPE})         /* a word change that is the next escaped word */\n"
        "enum {\n"
        f"    SESSION_WINDOW = {WINDOW}, SESSION_LOCKED = {LOCKED}, SESSION_SUM = {SUM}, SESSION_COAST = {COAST},\n"
        f"    SESSION_WRAP = {WRAP}, SESSION_SYNC = {SYNC}, SESSION_NEGATIVE = {NEGATIVE}, SESSION_DROPPED = {DROPPED},\n"
        f"    SESSION_FADE = {FADE},\n"
        "};\n"
        "struct session_l1 {\n"
        "    int16_t prompt, word;            /* a dump's in-phase prompt; the change of the carrier word */\n"
        "};\n"
        "struct session_word {\n"
        "    uint16_t dump;                   /* the dump whose result changed the carrier word */\n"
        "    int16_t change;\n"
        "};\n"
        "struct session_mark {\n"
        "    uint16_t dump, bits;             /* SESSION_ bits of that dump */\n"
        "};\n"
        "struct session_cell {\n"
        "    uint32_t code_frac, code_chip, carr_phase, dump_cnt;\n"
        "    double doppler, cn0;             /* of the result of the dump under way */\n"
        "};\n"
        "struct session_set {\n"
        "    uint64_t sample;\n"
        "    uint32_t seq, mask;\n"
        "    struct session_cell cell[SESSION_SLOTS];\n"
        "};\n"
        "struct session_slot {\n"
        "    struct obs_slot_config start;\n"
        "    uint32_t dumps;                  /* of the slot in the excerpt */\n"
        "    uint32_t sync_origin;            /* of a pilot's secondary code, where it is found */\n"
        "    const struct session_l1 *l1;     /* an L1 slot: every dump */\n"
        "    const struct session_word *words; /* a pilot */\n"
        "    uint32_t n_words;\n"
        "    const struct session_mark *marks;\n"
        "    uint32_t n_marks;\n"
        "    const uint32_t *escapes;\n"
        "};\n"
        + "".join(arrays)
        + "static const struct session_slot session_slots[SESSION_SLOTS] = {\n"
        + "\n".join(slot_rows)
        + "\n};\n"
        + "static const struct session_set session_sets[SESSION_SETS] = {\n"
        + "\n".join(set_rows)
        + "\n};\n"
    )
    return text, sizes


def generate(path: Path, hz: int, dumps: int | None = None, tracks=TRACKS) -> dict[str, int]:
    """Write build/session.h and build/session_<hz>.olog for the session of record at
    `path`: the bytes of flash the header's parts take. The header's first line names the
    log by its digest, and build/session keeps the arguments of this run: make's stamp of
    the rate it asked for, so that make makes again what was made for another rate or cut
    at `dumps`. ValueError for a file that is not of record and for what an excerpt cannot
    hold, OSError for one that cannot be read."""
    record = paths.captures() / "loops" / "record"
    header, sets = session.read(of_record(path, "sessions_of_record.sha256"))
    header, sets = excerpt(header, sets, hz, dumps, tracks)
    streams = {
        name: stream.read(of_record(record / f"{name}.stream", "streams_of_record.sha256"))
        for name, _ in header.tracks
    }
    text, sizes = header_text(header, sets, streams)
    log = session.log(header, session.run(header, sets, streams), regmap.VERSION_ALL)
    text = f"/* Held to session_{hz}.olog, sha256 {hashlib.sha256(log).hexdigest()}. */\n" + text
    BUILD.mkdir(exist_ok=True)
    stamp, asked = BUILD / "session", f"{hz}\n" if dumps is None else f"{hz} --dumps {dumps}\n"
    if not stamp.exists() or stamp.read_text() != asked:
        stamp.write_text(asked)
    paths.write_all({BUILD / f"session_{hz}.olog": log, BUILD / "session.h": text})
    return sizes | {
        "sets": sizes["sets"],
        "log": len(log),
        "n_sets": len(sets),
        "slots": len(header.tracks),
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("session", type=Path, metavar="SESSION")
    p.add_argument("--hz", type=int, default=10, help="observations a second: 1, 2, 5 or 10")
    p.add_argument("--dumps", type=int, help="keep the latch sets before this dump")
    args = p.parse_args(argv)
    try:
        made = generate(args.session, args.hz, args.dumps)
    except (ValueError, OSError) as e:
        p.error(str(e))
    parts = ", ".join(f"{name} {made[name]} bytes" for name in ("l1", "words", "marks", "sets"))
    print(f"{BUILD / 'session.h'}: {made['n_sets']} latch sets of {made['slots']} slots; {parts}")
    print(f"{BUILD / f'session_{args.hz}.olog'}: {made['log']} bytes")


if __name__ == "__main__":
    main()
