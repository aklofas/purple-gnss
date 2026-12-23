"""The register layer's C test, plain and under the address and undefined-behavior
sanitizers."""

import pytest
from conftest import make


@pytest.mark.parametrize("target", ["test", "test-sanitize"])
def test_the_register_layer_passes_its_c_test(target):
    run = make(target)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "fpga_link_test: all passed" in run.stdout
