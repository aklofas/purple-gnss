"""The switches of the test helpers: a value of 0 or an empty one is off."""

import pytest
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
