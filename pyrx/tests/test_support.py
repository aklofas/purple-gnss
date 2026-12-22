"""The switches of the test helpers: a value of 0 or an empty one is off."""

import pytest
import rtklib
import support


@pytest.mark.parametrize("off", [None, "", "0"])
def test_goldens_are_rewritten_only_when_the_switch_is_on(monkeypatch, tmp_path, off):
    monkeypatch.setattr(support, "GOLDEN_DIR", tmp_path)
    golden = tmp_path / "text.txt"
    golden.write_text("old\n")
    if off is None:
        monkeypatch.delenv("PYRX_UPDATE_GOLDENS", raising=False)
    else:
        monkeypatch.setenv("PYRX_UPDATE_GOLDENS", off)
    with pytest.raises(AssertionError, match="differs"):
        support.check_golden("text.txt", "new\n")
    assert golden.read_text() == "old\n"
    monkeypatch.setenv("PYRX_UPDATE_GOLDENS", "1")
    support.check_golden("text.txt", "new\n")
    assert golden.read_text() == "new\n"


def _stat(rows):
    # RTKLIB's line: $SAT, week, time of week, satellite, frequency, azimuth, elevation,
    # pseudorange residual, phase residual, then flags and counts
    return "".join(
        f"$SAT,2190,{tow:.3f},{sat},{frq},120.0,45.0,{res:.4f},0.0000,1,45,0,0,0,0,0,0\n"
        for tow, sat, frq, res in rows
    )


def test_residuals_are_compared_at_the_epochs_both_solutions_have(tmp_path):
    ours, theirs = tmp_path / "ours.stat", tmp_path / "theirs.stat"
    # ours lacks 30284.001 of G04 and runs two epochs longer; a second frequency, another
    # system and a position line are not residuals of GPS L1
    ours.write_text(
        "$POS,2190,30283.001,5,1.0,2.0,3.0,0.0,0.0,0.0\n"
        + _stat([(30283.001, "G04", 1, 1.0), (30285.001, "G04", 1, 3.0)])
        + _stat([(30286.001, "G04", 1, 4.0), (30287.001, "G04", 1, 50.0)])
        + _stat([(30283.001, "G04", 2, 9.0), (30283.001, "E04", 1, 9.0)])
    )
    theirs.write_text(
        _stat([(30283.001 + k, "G04", 1, 10.0 * (k + 1)) for k in range(4)])
        + _stat([(30283.001, "G16", 1, 7.0)])
    )
    a, b = rtklib.parse_stat_residuals(ours), rtklib.parse_stat_residuals(theirs)
    assert a == {4: {(2190, 30283.001): 1.0, (2190, 30285.001): 3.0, (2190, 30286.001): 4.0,
                     (2190, 30287.001): 50.0}}  # fmt: skip
    assert sorted(b) == [4, 16] and len(b[4]) == 4
    del b[16]
    # the last two both have: not our last two, and not their last two taken by position
    assert rtklib.paired_residuals(a, b, 2) == ([3.0, 4.0], [30.0, 40.0])
    assert rtklib.paired_residuals(a, b, 3) == ([1.0, 3.0, 4.0], [10.0, 30.0, 40.0])
    with pytest.raises(ValueError, match="G04: 3 epochs in common, 4 wanted"):
        rtklib.paired_residuals(a, b, 4)
    with pytest.raises(ValueError, match="G16: 0 epochs in common, 1 wanted"):
        rtklib.paired_residuals(a, {16: {(2190, 30283.001): 7.0}}, 1)
