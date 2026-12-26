"""The model's loops on their limits: each case of `limit_cases` says what its loop makes of
dumps that stand on a limit or a count off it."""

import limit_cases
import pytest

from fpgamodel import stream


@pytest.mark.parametrize("name", sorted(limit_cases.CASES))
def test_the_loop_on_a_limit(name):
    header, sums, lost, shows = limit_cases.CASES[name]()
    shows(stream.replay(limit_cases.loop(header), limit_cases.told(sums, lost)))


def test_there_are_the_cases():
    assert len(limit_cases.CASES) == 26
