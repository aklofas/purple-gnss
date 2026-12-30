"""The ctypes mirrors of the tests are the C structures: every field at the C's offset with
the C's size, nested structures followed, so that a field moved, added or widened on one
side alone stops here and not as a wrong value in another test."""

import ctypes
import subprocess

import pytest
import test_ratio
from conftest import FIRMWARE

import corelib
import linklib
import obslib
import servicelib
from hostcc import host_cc

HEADERS = ("fpga_service.h", "clock_ratio.h", "loop.h", "nav.h", "eph.h", "obs.h", "fix.h", "olog.h")
EPOCH, LATCH_SET = obslib._per_slot(32)
MIRRORS = {
    "link_transport": linklib.Transport, "link_config": linklib.Config, "link_counters": linklib.Counters,
    "link_session": linklib.Session, "link_dump": linklib.Dump, "link_meas": linklib.Meas,
    "link_set_job": linklib.SetJob, "link_slot_cfg": linklib.SlotCfg, "link_slot_job": linklib.SlotJob,
    "link_handler": servicelib.Handler, "link_request": servicelib.Request,
    "link_service_cfg": servicelib.ServiceCfg, "link_service_counts": servicelib.Counts,
    "link_ratio": test_ratio.Ratio,
    "loop_config": corelib.Config, "loop_result": corelib.Result,
    **{name: mirror for name, mirror in obslib.MIRRORS.items() if name != "session_track"},
    "obs_epoch": EPOCH, "obs_latch_set": LATCH_SET,
}  # fmt: skip


def leaves(mirror, prefix: str = "", base: int = 0):
    """(The C expression of a member, its offset, its size) for every field of a mirror;
    a nested structure's fields follow it, and the first element's of an array of them."""
    for name, kind in mirror._fields_:
        field = getattr(mirror, name)
        yield prefix + name, base + field.offset, field.size
        element = kind._type_ if issubclass(kind, ctypes.Array) else None
        if issubclass(kind, ctypes.Structure):
            yield from leaves(kind, f"{prefix}{name}.", base + field.offset)
        elif element is not None and issubclass(element, ctypes.Structure):
            yield from leaves(element, f"{prefix}{name}[0].", base + field.offset)


def in_c(tmp_path, mirrors: dict) -> list[tuple[str, str, int, int]]:
    """What the host compiler gives for every line of `leaves`, and each structure's size."""
    lines = []
    for struct, mirror in mirrors.items():
        lines.append(f'    printf("{struct} . 0 %zu\\n", sizeof(struct {struct}));')
        lines += [
            f'    printf("{struct} {member} %zu %zu\\n", offsetof(struct {struct}, {member}), '
            f"sizeof(((struct {struct} *)0)->{member}));"
            for member, _, _ in leaves(mirror)
        ]
    source = tmp_path / "offsets.c"
    source.write_text(
        "#include <stddef.h>\n#include <stdio.h>\n"
        + "".join(f'#include "{header}"\n' for header in HEADERS)
        + "int main(void)\n{\n" + "\n".join(lines) + "\n    return 0;\n}\n"
    )  # fmt: skip
    host_cc(f"-I{FIRMWARE / 'link'}", f"-I{FIRMWARE / 'core'}", "-o", tmp_path / "offsets", source)
    said = subprocess.run([str(tmp_path / "offsets")], capture_output=True, text=True, check=True).stdout
    return [(s, m, int(o), int(z)) for s, m, o, z in map(str.split, said.splitlines())]


def of_mirrors(mirrors: dict) -> list[tuple[str, str, int, int]]:
    return [
        row
        for struct, mirror in mirrors.items()
        for row in ((struct, ".", 0, ctypes.sizeof(mirror)), *((struct, *leaf) for leaf in leaves(mirror)))
    ]


def test_every_mirror_has_the_c_structure_s_fields_where_c_has_them(tmp_path):
    here, there = of_mirrors(MIRRORS), in_c(tmp_path, MIRRORS)
    assert len(MIRRORS) == 30 and len(here) > 300
    assert [(a, b) for a, b in zip(here, there, strict=True) if a != b] == []
    # the per-slot mirrors were made for the slots of the headers' own build
    assert ctypes.sizeof(obslib.LatchC) * 32 == LATCH_SET.slot.size


def test_a_field_out_of_place_is_found(tmp_path):
    # two fields of one size that changed places: the structure's size is the same
    class Swapped(ctypes.Structure):
        _fields_ = [(name, kind) for name, kind in linklib.Session._fields_]

    names = [name for name, _ in Swapped._fields_]
    assert names[1:3] == ["n_channels", "n_sums"] and ctypes.sizeof(Swapped) == ctypes.sizeof(linklib.Session)

    class Moved(ctypes.Structure):
        _fields_ = [linklib.Session._fields_[i] for i in (0, 2, 1, *range(3, len(names)))]

    here, there = of_mirrors({"link_session": Moved}), in_c(tmp_path, {"link_session": Moved})
    assert here[0] == there[0]  # the sizes agree
    assert [(a[1], a[2], b[2]) for a, b in zip(sorted(here), sorted(there), strict=True) if a != b] == [
        ("n_channels", 8, 4), ("n_sums", 4, 8)
    ]  # fmt: skip
    # and a field the C structure does not have does not compile

    class Renamed(ctypes.Structure):
        _fields_ = [("rejects", ctypes.c_uint16), *linklib.Counters._fields_[1:]]

    with pytest.raises(subprocess.CalledProcessError):
        in_c(tmp_path, {"link_counters": Renamed})
