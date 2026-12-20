"""Every cocotb case of a bench is scheduled in one of its builds, and the RTL source list
names every RTL file: a case nobody runs, or a file one list forgot, fails here."""

import ast
import importlib

import pytest

from tb.conftest import RTL, RTL_SOURCES, TB, case_name


def cocotb_cases(path) -> set[str]:
    """The names of the functions under a `@cocotb.test(...)` decorator in a bench module."""
    names = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.AsyncFunctionDef):
            for decorator in node.decorator_list:
                call = decorator.func if isinstance(decorator, ast.Call) else decorator
                if ast.unparse(call) == "cocotb.test":
                    names.add(node.name)
    return names


@pytest.mark.parametrize("bench", ["channel", "core", "spi", "loop"])
def test_every_cocotb_case_is_scheduled(bench):
    decorated = cocotb_cases(TB / f"cocotb_{bench}.py")
    builds = importlib.import_module(f"tb.test_{bench}").BUILDS
    scheduled = [case_name(case) for _, _, cases in builds.values() for case in cases]
    assert set(scheduled) == decorated
    for name, (_, _, cases) in builds.items():
        names = [case_name(case) for case in cases]
        assert len(names) == len(set(names)), name  # no case twice in one build


def test_sources_txt_lists_every_rtl_file():
    assert sorted(RTL_SOURCES) == sorted(RTL.glob("*.v"))
