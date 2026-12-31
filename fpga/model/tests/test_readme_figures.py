"""What `fpga/README.md` and the EVN target's README say of the kept files and of the
comparison with `pyrx`, held to the lists and to the test that measures it: the counts of
tracks and streams, the scripts that make the kept files, the pseudorange's roundings, and
the links of both pages."""

import re
from pathlib import Path

import pytest
import record_sessions
import test_rules_against_pyrx as against

REPO = Path(__file__).resolve().parents[3]
HERE = Path(__file__).parent
README = " ".join((REPO / "fpga" / "README.md").read_text().split())
RULES = " ".join((REPO / "docs" / "receiver-rules.md").read_text().split())


def _anchor(title: str) -> str:
    return re.sub(r"[^\w -]", "", title).lower().replace(" ", "-")


def test_the_counts_of_tracks_and_streams_are_the_lists():
    listed = (REPO / "pyrx" / "tests" / "golden" / "track_baselines.sha256").read_text().split()
    tracks = [name for name in listed if name.startswith("tracks/")]
    streams = (HERE / "streams_of_record.sha256").read_text().splitlines()
    galileo_e1 = [name for name in tracks if name.startswith("tracks/parked-E1-")]
    assert (len(tracks), len(galileo_e1), len(streams)) == (42, 5, 37)
    assert not [name for name in tracks if "-E1-" in name and name not in galileo_e1]
    assert f"{len(tracks)} tracks under `loops/frozen/`" in README
    assert "five are the parked set's Galileo E1 tracks" in README
    assert f"the model's {len(streams)} streams of record" in README and f": {len(streams)} streams," in README
    # a loop's track for every stream, and for nothing else but those five
    names = {name.split()[-1].removesuffix(".stream") for name in streams}
    assert names == {name.removeprefix("tracks/").removesuffix(".track") for name in tracks} - {
        name.removeprefix("tracks/").removesuffix(".track") for name in galileo_e1
    }


def test_the_scripts_that_make_the_kept_files_are_there_and_named_with_their_folders():
    paragraph = README.split("also read files kept under", 1)[1].split("That check comes first", 1)[0]
    scripts = re.findall(r"`python ([\w/.]+\.py) OUT`", paragraph)
    assert len(scripts) == 5 and all((REPO / script).is_file() for script in scripts)
    for folder in ("loops/frozen/", "loops/frozen/streams/", "loops/record/", "loops/record/sessions/",
                   "loops/record/logs/"):  # fmt: skip
        assert f"`{folder}`" in paragraph
    assert (record_sessions.RECORD, record_sessions.FROZEN) == ("loops/record", "loops/frozen")
    assert "is not distributed" in paragraph and "of both sets" in paragraph


@pytest.mark.needs_captures
def test_the_roundings_of_the_pseudorange_are_the_ones_measured(captures):
    worst = max(against.compared(name)[2] for name in record_sessions.NAMES)
    assert 1.0 < worst <= 3.0  # the comparison's own limit
    said = f"{worst:.1f} at most on"
    assert "within three roundings of `pyrx`'s time of the week" in README and said in README
    assert "within three roundings of `pyrx`'s time of the week" in RULES and said in RULES


@pytest.mark.parametrize(("page", "least"), [("fpga/README.md", 30), ("fpga/targets/evn/README.md", 10)])
def test_the_links_lead_to_sections_that_are_there(page, least):
    path = REPO / page
    text = path.read_text()
    links = re.findall(r"\]\(([^)#\s]*)(?:#([\w-]+))?\)", text)
    assert len(links) > least
    for target, anchor in links:
        if target.startswith("http"):
            continue
        there = (path.parent / target).resolve() if target else path
        assert there.exists(), target
        if anchor:
            titles = re.findall(r"^#+ (.+)$", there.read_text(), re.MULTILINE)
            assert anchor in {_anchor(title) for title in titles}, f"{target}#{anchor}"
