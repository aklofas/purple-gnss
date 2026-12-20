"""The EVN build's report refuses a run whose pins or SPI clock constraint are not evn.pdc's."""

import importlib.util
import re

from tb.conftest import RTL

EVN = RTL.parent / "targets" / "evn"
spec = importlib.util.spec_from_file_location("evn_report", EVN / "report.py")
evn_report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evn_report)

PDC = (EVN / "evn.pdc").read_text()
SITES = re.findall(r"-site \{(\w+)\}", PDC)


def run(sites=SITES, sck_mhz=25.0):
    """A run's timing report and log as nextpnr writes them, for these pins and this
    constraint on SCK."""
    fmax = {
        "clk$glb_clk": {"achieved": 141.6, "constraint": 40.1},
        "rx.spi.sck$glb_clk": {"achieved": 228.5, "constraint": sck_mhz},
    }
    log = "".join(
        f"Info: Constraining LVCMOS33 IO 'io_{i}' to pin {site} (bel X0/Y{i}/PIOA)\n"
        for i, site in enumerate(sites)
    )
    return {"fmax": fmax, "utilization": {"OXIDE_COMB": {"used": 3270, "available": 32256}}}, log


def test_a_run_with_the_files_pins_and_clock_passes():
    assert len(SITES) == 18
    report, log = run()
    assert evn_report.problems(report, log, PDC) == []
    # the device's size beside the count: a percentage needs no figure from elsewhere
    assert evn_report.line(report, "1", "").startswith("N_CHANNELS=1: LUT4 3270 of 32256  FF 0")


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


def test_the_line_gives_each_clock_s_margin_over_its_constraint():
    report, _ = run()
    line = evn_report.line(report, "1", "")
    assert "fmax 141.6 MHz on clk (constraint 40.1 MHz, +253 %)" in line
    assert "228.5 MHz on spi_sck (constraint 25.0 MHz, +814 %)" in line
    # a clock that misses its constraint shows by how much
    report["fmax"]["clk$glb_clk"]["achieved"] = 38.0
    assert "38.0 MHz on clk (constraint 40.1 MHz, -5 %)" in evn_report.line(report, "1", "")
