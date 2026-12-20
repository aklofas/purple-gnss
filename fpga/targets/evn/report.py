"""Check a place-and-route run against evn.pdc, then print its utilization and the fmax of the
fabric clock and of the SPI clock domain: report.py BUILD_DIR N_CHANNELS [KIND]. A pin or the
SPI clock constraint that did not reach the run is an error (status 1, no report line)."""

import json
import re
import sys
from pathlib import Path

CLK = "clk$glb_clk"  # the fabric clock; the PLL output only toggles a counter
SCK = "rx.spi.sck$glb_clk"  # the SPI slave's frame logic, clocked by SCK


def problems(report: dict, log: str, pdc: str) -> list[str]:
    """What of evn.pdc the run did not apply. nextpnr only warns when `create_clock` names no
    net and then times SCK against its 12 MHz default; the pins it constrained are compared
    with the sites the file names, as two lists of sites: a site dropped or moved shows, two
    ports that exchanged their sites would not."""
    found = []
    asked = sorted(re.findall(r"^ldc_set_location -site \{(\w+)\}", pdc, re.MULTILINE))
    placed = sorted(re.findall(r"^Info: Constraining .* to pin (\w+)", log, re.MULTILINE))
    if asked != placed:
        found.append(f"evn.pdc names the sites {asked}, nextpnr constrained pins to {placed}")
    period = re.search(r"^create_clock -period (\S+) -name spi_sck", pdc, re.MULTILINE)
    want = 1000.0 / float(period.group(1)) if period else None
    got = report["fmax"].get(SCK, {}).get("constraint")
    if want is None or got is None or abs(got - want) > 0.01:
        found.append(f"SCK is timed against {got} MHz, evn.pdc's create_clock asks for {want} MHz")
    if CLK not in report["fmax"]:
        found.append(f"the timing report has no fabric clock {CLK}")
    return found


def line(report: dict, n_channels: str, kind: str) -> str:
    used = {k: v.get("used", 0) for k, v in report["utilization"].items()}
    of = {k: v.get("available", 0) for k, v in report["utilization"].items()}
    dsp = sum(used.get(k, 0) for k in ("MULT18_CORE", "MULT18X36_CORE", "MULT36_CORE"))
    clk, sck = report["fmax"][CLK], report["fmax"][SCK]

    def timing(c: dict) -> str:  # with the margin over the constraint
        margin = (c["achieved"] / c["constraint"] - 1.0) * 100.0
        return f"(constraint {c['constraint']:.1f} MHz, {margin:+.0f} %)"

    return (
        f"N_CHANNELS={n_channels}{kind}: LUT4 {used.get('OXIDE_COMB', 0)} of "
        f"{of.get('OXIDE_COMB', 0)}  FF {used.get('OXIDE_FF', 0)}  "
        f"EBR {used.get('OXIDE_EBR', 0)} of {of.get('OXIDE_EBR', 0)}  DSP {dsp}  "
        f"fmax {clk['achieved']:.1f} MHz on clk {timing(clk)}, "
        f"{sck['achieved']:.1f} MHz on spi_sck {timing(sck)}"
    )


if __name__ == "__main__":
    out = Path(sys.argv[1])
    report = json.loads((out / "report.json").read_text())
    pdc = (Path(__file__).parent / "evn.pdc").read_text()
    found = problems(report, (out / "nextpnr.log").read_text(), pdc)
    if found:
        sys.exit("\n".join(found))
    print(line(report, sys.argv[2], f" ({sys.argv[3]})" if len(sys.argv) > 3 else ""))
