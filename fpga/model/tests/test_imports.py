"""What a bare import of the channel and of the loops loads: a host replay of the integer
channel must not pull in the signal synthesizer, which brings the position solver with it."""

import ast
import subprocess
import sys

import fpgamodel.channel
import fpgamodel.compare


def _loaded(module: str) -> list[str]:
    """The `pyrx` and `fpgamodel` modules a fresh interpreter holds after importing `module`."""
    code = (
        "import sys\n"
        f"import {module}\n"
        "print(sorted(m for m in sys.modules if m.split('.')[0] in ('pyrx', 'fpgamodel')))\n"
    )
    run = subprocess.run(
        [sys.executable, "-B", "-c", code], capture_output=True, text=True, check=True
    )
    return ast.literal_eval(run.stdout)


def test_a_bare_import_of_the_channel_loads_no_synthesizer():
    assert _loaded("fpgamodel.channel") == [
        "fpgamodel",
        "fpgamodel.channel",
        "fpgamodel.quantize",
        "pyrx",
        "pyrx.codes",
        "pyrx.gpstime",
        "pyrx.signals",
        "pyrx.signalspec",
    ]


def test_a_bare_import_of_the_loop_loads_no_synthesizer_and_no_comparison():
    # the loops share pyrx.tracking's arithmetic, and that module is the offline tracker's
    # too: its correlator and sample reader come with it. Neither the synthesizer, nor the
    # position solver behind it, nor the model's own float comparison is loaded.
    loaded = _loaded("fpgamodel.loop")
    assert loaded == [
        "fpgamodel",
        "fpgamodel.channel",
        "fpgamodel.loop",
        "fpgamodel.quantize",
        "pyrx",
        "pyrx.codes",
        "pyrx.correlator",
        "pyrx.gpstime",
        "pyrx.samples",
        "pyrx.signals",
        "pyrx.signalspec",
        "pyrx.tracking",
    ]
    assert not {"pyrx.synth", "pyrx.pvt", "pyrx.orbits", "fpgamodel.compare"} & set(loaded)


def test_a_bare_import_of_the_decode_loads_no_solver():
    # the running decode shares pyrx.bitsync's tests of a window, of a pair of headers and
    # of a block, and the loop's limit on lost dumps; nothing of the observations of a
    # recording or of the position solver comes with them
    loaded = _loaded("fpgamodel.nav")
    assert loaded == [
        "fpgamodel",
        "fpgamodel.channel",
        "fpgamodel.loop",
        "fpgamodel.nav",
        "fpgamodel.quantize",
        "pyrx",
        "pyrx.bitsync",
        "pyrx.codes",
        "pyrx.correlator",
        "pyrx.ephemeris",
        "pyrx.gpstime",
        "pyrx.lnav",
        "pyrx.samples",
        "pyrx.signals",
        "pyrx.signalspec",
        "pyrx.tracking",
    ]


def test_the_synthetic_stimuli_still_come_from_the_channel_module():
    # the import is made where it is used: a broken path would show only on the first call
    codes = fpgamodel.channel.synthetic_codes(7, 24e6, 6e6, 1000.0, 0, 2400, 45.0)
    assert codes.shape == (2400,) and set(codes.tolist()) <= {0, 1, 2, 3}
    from pyrx.signalspec import L5

    pilot = fpgamodel.channel.synthetic_pilot_codes(L5, 18, 24e6, 1500.0, 0, 2400, 45.0)
    assert pilot.shape == (2400,) and set(pilot.tolist()) <= {0, 1, 2, 3}


def test_start_phase_is_one_function_under_both_names():
    assert fpgamodel.compare.start_phase is fpgamodel.channel.start_phase
    assert fpgamodel.channel.start_phase.__module__ == "fpgamodel.channel"
