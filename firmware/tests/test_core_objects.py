"""The objects of the tracking loops' core for the Cortex-M7: no fused multiply-add in
them (a product and a sum round as the host's do, each once), and the replay program links
the very object files a board's program links. The objects are read, never a linked image:
the C library's own `atan` and `log` hold fused multiply-adds, and are not held to the
host's doubles."""

import re
import subprocess
from pathlib import Path

from conftest import BUILD, FIRMWARE, make, needs_cross, needs_record, needs_submodules

FUSED = re.compile(r"\bvfn?m[as](\.f(32|64))?\b")
ARCH = ["-mcpu=cortex-m7", "-mthumb", "-mfpu=fpv5-d16", "-mfloat-abi=hard"]


def _disassembly(obj) -> str:
    return subprocess.run(
        ["arm-none-eabi-objdump", "-d", str(obj)], capture_output=True, text=True, check=True
    ).stdout


def _core_objects():
    needs_cross()
    run = make("core-objects")
    assert run.returncode == 0, run.stdout + run.stderr
    return sorted((BUILD / "core").glob("*.o"))


def test_no_fused_multiply_add_in_the_core_s_objects():
    objects = _core_objects()
    assert {o.stem for o in objects} == {c.stem for c in (FIRMWARE / "core").glob("*.c")} and objects
    for obj in objects:
        text = _disassembly(obj)
        # the arithmetic is there to be read: double products and sums (the decode has one
        # comparison in doubles, a product and a quotient; the log has none: it writes a
        # double's bits)
        if obj.stem != "olog":
            assert "vmul.f64" in text and ("vadd.f64" in text or obj.stem == "nav"), obj.name
        assert FUSED.search(text) is None, f"{obj.name}: {FUSED.search(text)[0]}"


def test_an_update_moves_no_structure_through_the_c_library():
    # the C library the programs link is its small one, whose memset and memcpy move a byte
    # at a time: a result cleared and copied through them cost more than a dump's
    # arithmetic. Only a loop's start, once a track, clears its state that way; so do a
    # decoder's and the store's, and a decoder that starts over clears its twenty counts;
    # a data set from outside is copied in, once a satellite. The observations take a
    # result and a carrier word, at every dump, without one; a set clears what it works
    # with and an epoch is copied out, at most once a strobe. The log writes its bytes
    # one by one
    moves = {
        "loop": {(".text.loop_init", "memset")},
        "eph": {(".text.eph_init", "memset"), (".text.eph_load", "memcpy")},
        "olog": set(),
    }
    per_dump = (".text.obs_dump", ".text.obs_turns_word", ".text.hold", ".text.pilot", ".text.until")
    for obj in _core_objects():
        text = subprocess.run(
            ["arm-none-eabi-objdump", "-dr", str(obj)], capture_output=True, text=True, check=True
        ).stdout
        sections = re.split(r"^Disassembly of section (\S+):$", text, flags=re.MULTILINE)
        calls = {
            (section, m[1])
            for section, body in zip(sections[1::2], sections[2::2])
            for m in re.finditer(r"R_ARM_THM_(?:CALL|JUMP24)\s+(mem\w+)", body)
        }
        if obj.stem in ("nav", "fix"):
            # where the compiler places the start over, or the fix's clearing of a matrix,
            # is its choice: no copy anywhere
            assert (f".text.{obj.stem}_init", "memset") in calls
            assert {name for _, name in calls} == {"memset"}, calls
        elif obj.stem == "obs":
            assert ".text.obs_dump" in sections and ".text.obs_turns_word" in sections
            assert (".text.obs_init", "memset") in calls
            assert not [call for call in calls if call[0].startswith(per_dump)], calls
        else:
            assert calls == moves[obj.stem], (obj.name, calls)
        entry = {"loop": "update", "olog": "epoch"}.get(obj.stem, "init")
        assert f".text.{obj.stem}_{entry}" in sections


def test_the_detector_sees_one(tmp_path):
    needs_cross()
    source = tmp_path / "fused.c"
    source.write_text("double f(double a, double b, double c) { return a * b + c; }\n"
                      "double g(double a, double b, double c) { return c - a * b; }\n")  # fmt: skip
    seen = {}
    for contract in ("fast", "off"):
        obj = tmp_path / f"{contract}.o"
        subprocess.run(
            ["arm-none-eabi-gcc", *ARCH, "-O2", "-std=c11", f"-ffp-contract={contract}", "-c",
             str(source), "-o", str(obj)], check=True, capture_output=True,
        )  # fmt: skip
        seen[contract] = {m[0] for m in FUSED.finditer(_disassembly(obj))}
    assert seen["fast"] == {"vfma.f64", "vfms.f64"} and seen["off"] == set()


def _linked(name: str) -> set[str]:
    """The object files a program's link map places a section of, by their paths."""
    text = (BUILD / f"{name}.map").read_text()
    placed = re.findall(r"^\s+(?:\.\S+\s+)?0x[0-9a-f]+\s+0x[0-9a-f]+\s+(\S+\.o)$", text, re.MULTILINE)
    return {str((FIRMWARE / o).resolve()) for o in placed}


def test_the_replay_links_the_objects_the_board_links():
    objects = {str(o) for o in _core_objects()}
    run = make("replay-m7")
    assert run.returncode == 0, run.stdout + run.stderr
    linked = _linked("replay_m7")
    assert any(o.endswith("/qemu/replay.o") for o in linked)
    # the core's code in the program is these files' and no other build of its sources
    sources = {c.stem for c in (FIRMWARE / "core").glob("*.c")}
    assert {o for o in linked if Path(o).parent.name == "core" or Path(o).stem in sources} == objects
    # built once, with no option of a board or of the link: a change of an option leaves them
    before = {o: (BUILD / "core" / o).stat().st_mtime_ns for o in ("loop.o", "nav.o", "eph.o")}
    run = make("core-objects", "QUAD=1", "CLOCK=pll", "KERNEL=1")
    assert run.returncode == 0, run.stdout + run.stderr
    assert before == {o: (BUILD / "core" / o).stat().st_mtime_ns for o in before}


def test_the_service_with_the_loops_links_the_objects_the_replay_ran():
    needs_submodules()
    needs_record()
    objects = {str(o) for o in _core_objects()}
    before = {o: Path(o).stat().st_mtime_ns for o in objects}
    for kernel in (0, 1):
        run = make("build/service.elf", "LOOPS=1", f"KERNEL={kernel}", "QUAD=1", "CLOCK=pll")
        assert run.returncode == 0, run.stdout + run.stderr
        linked = _linked("service")
        assert any(o.endswith("/obj/service_loops.o") for o in linked)
        sources = {c.stem for c in (FIRMWARE / "core").glob("*.c")}
        assert {o for o in linked if Path(o).parent.name == "core" or Path(o).stem in sources} == objects
    # the very files: the service's options built none of them again
    assert before == {o: Path(o).stat().st_mtime_ns for o in objects}
