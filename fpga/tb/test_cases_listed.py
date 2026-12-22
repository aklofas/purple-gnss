"""Every cocotb case of a bench is scheduled in one of its builds, the builds are the ones
listed here, and the RTL source list names every RTL file: a case nobody runs, a build that
lost a parameter, or a file one list forgot, fails here."""

import ast
import importlib

import pytest

from tb.conftest import RTL, RTL_SOURCES, SMALL, TB, case_name

# bench: build name: (top level, parameters). The parameters are what a build is for: the
# small ones are the six-sum channel with the 1,023-chip code memory
BUILDS = {
    "channel": {
        "ref": ("tb_channel", {}),
        "small": ("tb_channel", SMALL),
        "acc20": ("tb_channel", {"ACC_W": 20}),
        "len1024": ("tb_channel", {"CODE_LEN": 1024, "DATA_CODE": 0}),
    },
    "core": {
        "n2": ("rx_core", {"N_CHANNELS": 2}),
        "small": ("rx_core", {"N_CHANNELS": 2, **SMALL}),
        "n3": ("rx_core", {"N_CHANNELS": 3}),
        "id": ("rx_core", {"N_CHANNELS": 1, **SMALL, "BUILD_ID": 0x1234_5671}),
        "n12": ("rx_core", {"N_CHANNELS": 12}),
        "n16": ("rx_core", {"N_CHANNELS": 16}),
        "n18": ("rx_core", {"N_CHANNELS": 18, **SMALL}),
        "len1024": ("rx_core", {"N_CHANNELS": 1, "CODE_LEN": 1024, "DATA_CODE": 0}),
    },
    "spi": {
        "n1": ("rx_spi", {"N_CHANNELS": 1}),
        "small": ("rx_spi", {"N_CHANNELS": 1, **SMALL}),
    },
    "loop": {
        "n1": ("tb_rx_spi", {"N_CHANNELS": 1}),
        "n2": ("tb_rx_spi", {"N_CHANNELS": 2, "MAX_WORDS": 7_200_000}),
    },
}


def cocotb_cases(path) -> list[str]:
    """The names of the functions under a `@cocotb.test(...)` decorator in a bench module."""
    names = []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.AsyncFunctionDef):
            for decorator in node.decorator_list:
                call = decorator.func if isinstance(decorator, ast.Call) else decorator
                if ast.unparse(call) == "cocotb.test":
                    names.append(node.name)
    return names


def scheduled_builds(bench: str) -> dict:
    return importlib.import_module(f"tb.test_{bench}").BUILDS


@pytest.mark.parametrize("bench", list(BUILDS))
def test_every_cocotb_case_is_scheduled(bench):
    decorated = cocotb_cases(TB / f"cocotb_{bench}.py")
    assert len(decorated) == len(set(decorated))  # a second case of one name replaces the first
    builds = scheduled_builds(bench)
    scheduled = [case_name(case) for _, _, cases in builds.values() for case in cases]
    assert set(scheduled) == set(decorated)
    for name, (_, _, cases) in builds.items():
        names = [case_name(case) for case in cases]
        assert names, name
        assert len(names) == len(set(names)), name  # no case twice in one build


@pytest.mark.parametrize("bench", list(BUILDS))
def test_the_builds_and_their_parameters_are_the_listed_ones(bench):
    builds = {name: (top, parameters) for name, (top, parameters, _) in scheduled_builds(bench).items()}
    assert builds == BUILDS[bench]


def test_the_board_sequences_run_on_the_six_sum_build_too():
    # the board guide's C/A sequence, on one lane, on four and on the recording, and on a
    # link that damages frames, on one lane and on four
    sequences = {name for name in cocotb_cases(TB / "cocotb_spi.py") if name.startswith("board_sequence")}
    assert len(sequences) == 5
    for build in ("n1", "small"):
        cases = {case_name(case) for case in scheduled_builds("spi")[build][2]}
        assert sequences <= cases, build


def test_sources_txt_lists_every_rtl_file():
    assert sorted(RTL_SOURCES) == sorted(RTL.glob("*.v"))
