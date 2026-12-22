"""The EVN build's report refuses a run whose pins, I/O standards or clock constraints are
not the ones asked for, one that misses its timing and one without its resource figures; and
the build script leaves no bitstream when a step at or after packing fails."""

import hashlib
import importlib.util
import json
import re
import shutil
import subprocess

import pytest

from tb.conftest import RTL

EVN = RTL.parent / "targets" / "evn"
spec = importlib.util.spec_from_file_location("evn_report", EVN / "report.py")
evn_report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evn_report)

PDC = (EVN / "evn.pdc").read_text()
SITES = re.findall(r"-site \{(\w+)\}", PDC)


UTILIZATION = {
    "OXIDE_COMB": {"used": 3270, "available": 32256},
    "OXIDE_FF": {"used": 2240, "available": 32256},
    "OXIDE_EBR": {"used": 38, "available": 84},
}


def run(sites=SITES, sck_mhz=25.0, clk_mhz=40.125, standards=None, utilization=UTILIZATION):
    """A run's timing report and log as nextpnr writes them, for these pins, these
    constraints on the two clocks and these standards (site to name, LVCMOS33 otherwise)."""
    fmax = {
        "clk$glb_clk": {"achieved": 141.6, "constraint": clk_mhz},
        "rx.spi.sck$glb_clk": {"achieved": 228.5, "constraint": sck_mhz},
    }
    log = "".join(
        f"Info: Constraining {(standards or {}).get(site, 'LVCMOS33')} IO 'io_{i}' to pin {site} "
        f"(bel X0/Y{i}/PIOA)\n"
        for i, site in enumerate(sites)
    )
    return {"fmax": fmax, "utilization": dict(utilization)}, log


def test_a_run_with_the_files_pins_and_clock_passes():
    assert len(SITES) == 18
    report, log = run()
    assert evn_report.problems(report, log, PDC) == []
    # the device's size beside the count: a percentage needs no figure from elsewhere
    assert evn_report.line(report, "1", "").startswith(
        "N_CHANNELS=1: LUT4 3270 of 32256  FF 2240  EBR 38 of 84"
    )


def test_a_clock_constraint_that_did_not_bind_is_refused():
    # nextpnr's default when create_clock named no net
    found = evn_report.problems(*run(sck_mhz=12.0), PDC)
    assert len(found) == 1 and "SCK is timed against 12.0 MHz" in found[0]
    no_clock = "\n".join(ln for ln in PDC.splitlines() if not ln.startswith("create_clock"))
    assert len(evn_report.problems(*run(), no_clock)) == 1


def test_a_pin_on_another_site_or_a_missing_one_is_refused():
    for sites in (SITES[:-1], [*SITES[:-1], "A1"], [*SITES, "A1"]):
        found = evn_report.problems(*run(sites=sites), PDC)
        assert len(found) == 1 and found[0].startswith("evn.pdc names the sites"), sites


def test_a_pin_with_another_standard_is_refused():
    # the site is right, the electrical standard is not
    found = evn_report.problems(*run(standards={"K5": "LVTTL33"}), PDC)
    assert len(found) == 1 and "('K5', 'LVTTL33')" in found[0]
    # and a port whose standard evn.pdc leaves out is not taken for the default
    no_standard = "\n".join(
        ln for ln in PDC.splitlines() if not ln.startswith("ldc_set_port") or "dump_irq" not in ln
    )
    assert len(evn_report.problems(*run(), no_standard)) == 1


@pytest.mark.parametrize("clk_mhz", [12.0, 25.0, 37.5, 45.0])
def test_a_fabric_clock_timed_against_another_rate_is_refused(clk_mhz):
    # the constraint nextpnr derives is the oscillator at the top of its range; against a
    # slower one any result reads as margin
    found = evn_report.problems(*run(clk_mhz=clk_mhz), PDC)
    assert len(found) == 1 and f"the fabric clock is timed against {clk_mhz} MHz" in found[0]


@pytest.mark.parametrize("clock", ["clk$glb_clk", "rx.spi.sck$glb_clk"])
def test_a_clock_slower_than_its_constraint_is_refused(clock):
    report, log = run()
    report["fmax"][clock]["achieved"] = report["fmax"][clock]["constraint"] - 0.5
    found = evn_report.problems(report, log, PDC)
    assert len(found) == 1 and "misses its constraint" in found[0] and clock in found[0]


@pytest.mark.parametrize("missing", ["OXIDE_COMB", "OXIDE_FF", "OXIDE_EBR"])
def test_a_run_without_a_resource_figure_is_refused(missing):
    # an absent figure must not print as zero
    utilization = {k: v for k, v in UTILIZATION.items() if k != missing}
    found = evn_report.problems(*run(utilization=utilization), PDC)
    assert len(found) == 1 and missing in found[0]
    found = evn_report.problems(*run(utilization=UTILIZATION | {missing: {"available": 84}}), PDC)
    assert len(found) == 1 and missing in found[0]


def test_the_line_gives_each_clock_s_margin_over_its_constraint():
    report, _ = run()
    line = evn_report.line(report, "1", "")
    assert "fmax 141.6 MHz on clk (constraint 40.1 MHz, +253 %)" in line
    assert "228.5 MHz on spi_sck (constraint 25.0 MHz, +814 %)" in line
    # a clock that misses its constraint shows by how much
    report["fmax"]["clk$glb_clk"]["achieved"] = 38.0
    assert "38.0 MHz on clk (constraint 40.1 MHz, -5 %)" in evn_report.line(report, "1", "")


# the build script, run on a copy of its directory with stand-ins for the tools on the path

STUBS = {
    "yosys": '''[ "$1" = -V ] && echo "Yosys 0.99 (stand-in)"; exit 0''',
    "nextpnr-nexus": '''if [ "$1" = --version ]; then
    echo '"nextpnr-nexus" -- Next Generation Place and Route (Version stand-in-1)' >&2; exit 0
fi
while [ $# -gt 0 ]; do
    case "$1" in
        --fasm) cp "$RUN/top.fasm" "$2" ;;
        --report) cp "$RUN/report.json" "$2" ;;
        -l) cp "$RUN/nextpnr.log" "$2" ;;
    esac
    shift
done''',
    "prjoxide": '''if [ "$1" = --version ]; then echo "prjoxide 0.1"; exit 0; fi
printf bitstream > "$4"''',
}


@pytest.fixture
def evn_copy(tmp_path):
    """A copy of the build directory beside stand-in tools whose place-and-route "run" is a
    good one; returns a function that runs build.sh there, after replacing some stand-ins."""
    target = tmp_path / "targets" / "evn"
    target.mkdir(parents=True)
    for name in ("build.sh", "report.py", "evn.pdc", "top.v"):
        shutil.copy(EVN / name, target / name)
    (tmp_path / "rtl").mkdir()
    shutil.copy(RTL / "sources.txt", tmp_path / "rtl" / "sources.txt")
    report, log = run()
    produced = tmp_path / "run"
    produced.mkdir()
    (produced / "report.json").write_text(json.dumps(report))
    (produced / "nextpnr.log").write_text(log + "Info: Program finished normally.\n")
    pulls = {pull: len(re.findall(rf"^ldc_set_port.*PULLMODE={pull}", PDC, re.MULTILINE)) for pull in ("UP", "DOWN")}
    (produced / "top.fasm").write_text(
        "".join(f"IP_PLL_{i}\n" for i in range(100))
        + "OSC_CORE.HF_OSC_EN.ENABLED\n"
        + "".join(f"PIO{i}.PULLMODE.{pull}\n" for pull, n in pulls.items() for i in range(n))
    )
    tools = tmp_path / "bin"
    tools.mkdir()

    def build(**replaced):
        for name, body in (STUBS | replaced).items():
            (tools / name).write_text(f"#!/bin/sh\n{body}\n")
            (tools / name).chmod(0o755)
        env = {"PATH": f"{tools}:/usr/bin:/bin", "RUN": str(produced)}
        done = subprocess.run(
            ["bash", str(target / "build.sh")], env=env, capture_output=True, text=True, check=False
        )
        return done, target / "build" / "n1"

    return build


def test_a_good_build_leaves_the_bitstream_and_its_digest(evn_copy):
    done, out = evn_copy()
    assert done.returncode == 0, done.stderr
    assert sorted(p.name for p in out.glob("top.bit*")) == ["top.bit"]
    digest = hashlib.sha256((out / "top.bit").read_bytes()).hexdigest()
    report = (out / "report.txt").read_text()
    assert f"top.bit sha256 {digest}\n" in report
    assert "tools Yosys 0.99, stand-in-1, prjoxide 0.1\n" in report


@pytest.mark.parametrize(
    "replaced",
    [
        {"sha256sum": "exit 1"},
        {"sha256sum": "exit 0"},
        {"sha256sum": "echo not-a-digest"},
        {"prjoxide": 'if [ "$1" = --version ]; then exit 0; fi; printf bitstream > "$4"'},
        {"prjoxide": 'if [ "$1" = --version ]; then exit 1; fi; printf bitstream > "$4"'},
        {"nextpnr-nexus": STUBS["nextpnr-nexus"].replace("(Version stand-in-1)", "")},
        {"yosys": '[ "$1" = -V ] && exit 1; exit 0'},
        {"prjoxide": 'printf bit > "$4"; exit 1'},
    ],
    ids=["no-digest", "empty-digest", "bad-digest", "empty-version", "failed-version",
         "no-nextpnr-version", "no-yosys-version", "failed-pack"],
)  # fmt: skip
def test_a_build_without_a_digest_or_a_tool_version_fails_and_leaves_no_bitstream(evn_copy, replaced):
    done, out = evn_copy(**replaced)
    assert done.returncode != 0
    assert not (out / "top.bit").exists()
