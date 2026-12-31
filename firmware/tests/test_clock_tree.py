"""The board's two clock trees, counted from the numbers board.c writes into the clock
registers and held to the limits of the microcontroller's documents: the data sheet
DS13313 (Table 12, the operating conditions; Table 36, the HSI; Table 39, the PLLs) and the
reference manual RM0468 (8.5.5 on the PLLs' reference and their unused outputs; Table 53,
a timer's clock; Table 56, the peripherals' kernel clocks)."""

import re

import pytest
from conftest import FIRMWARE
from test_sources import TARGET, body, code

# DS13313 Table 36: 63.7 to 64.3 MHz at 3.3 V and 30 C, a further 1 % to either side from
# -20 to 105 C, and -0.12 to +0.03 % over the supply
HSI = {"low": 63.7 * 0.99 * (1 - 0.0012), "nominal": 64.0, "high": 64.3 * 1.01 * 1.0003}
# MHz at the regulator's scales 0 and 3. DS13313 Table 12: the core, the AHB clock, an APB
# clock with a peripheral on it. RM0468 Table 56: the kernel clocks of USART3, of the timers
# and of the OCTOSPI
LIMITS = {
    0: {"core": 520, "ahb": 275, "apb": 137.5, "usart3": 137.5, "timers": 275, "octospi": 333},
    3: {"core": 170, "ahb": 85, "apb": 42.5, "usart3": 43, "timers": 85, "octospi": 100},
}
# DS13313 Table 39, the wide oscillator: the reference and the oscillator's output; RM0468
# 8.5.5 wants the wide oscillator from a reference of 2 MHz on. The codes of PLLxRGE are
# for 1 to 2, 2 to 4, 4 to 8 and 8 to 16 MHz
PLL_REFERENCE, PLL_VCO = (2, 16), (192, 836)
RANGES = {0: (1, 2), 1: (2, 4), 2: (4, 8), 3: (8, 16)}


def write(text: str, register: str) -> tuple[set[str], dict[str, int], set[str]]:
    """The one write of a register in `text`: the fields it clears, the fields it gives a
    number, and the names it sets."""
    (value,) = re.findall(rf"{re.escape(register)} = (.*?);", text, flags=re.DOTALL)
    cleared = re.search(r"~\(?([\w\s|]+)\)?", value)
    numbers = {name: int(n) for n, name in re.findall(r"\((\d+)u << (\w+)_Pos\)", value)}
    rest = re.sub(r"~\(?[\w\s|]+\)?|\(\d+u << \w+_Pos\)", "", value)
    return set(re.findall(r"\w+", cleared.group(1))) if cleared else set(), numbers, set(re.findall(r"RCC_\w+", rest))


def divider(text: str, register: str, field: str) -> int:
    """What a bus divider's field is written to: cleared for 1, or the name of its value.
    A register that is not written divides by 1: the device's start code zeroes the three."""
    if f"RCC->{register} = " not in text:
        return 1
    cleared, _, names = write(text, f"RCC->{register}")
    assert f"RCC_{register}_{field}" in cleared, field
    values = [int(n) for n in re.findall(rf"RCC_{register}_{field}_DIV(\d+)\b", " ".join(names))]
    assert len(values) <= 1
    return values[0] if values else 1


def tree(pll: bool) -> dict:
    """The dividers and multipliers a build writes, as the registers' fields hold them."""
    text = code(TARGET / "board.c")
    setup, buses = text.split("#if BOARD_CLOCK_PLL\n#define READINGS")[1].split("\n#else\n")[:2]
    if pll:
        buses = setup
    elif "hsi_buses();" in buses.split("\n#endif\n")[0]:  # the other tree's clock_init
        buses = body(text, "hsi_buses")
    else:
        buses = ""
    out = {name: divider(buses, register, name)
           for register, name in (("D1CFGR", "D1CPRE"), ("D1CFGR", "HPRE"), ("D1CFGR", "D1PPRE"),
                                  ("D2CFGR", "D2PPRE1"), ("D2CFGR", "D2PPRE2"), ("D3CFGR", "D3PPRE"))}  # fmt: skip
    # the regulator's scale: 3 after reset, 0 once the field is cleared and found ready
    out["scale"] = 0 if pll and "PWR->D3CR &= ~PWR_D3CR_VOS;" in setup else 3
    if pll:
        out["select"], out["m"], _ = write(setup, "RCC->PLLCKSELR")
        out["cleared"], _, out["set"] = write(setup, "RCC->PLLCFGR")
        out["n"] = write(setup, "RCC->PLL1DIVR")[1] | write(setup, "RCC->PLL2DIVR")[1]
        assert "RCC_CFGR_SW_PLL1" in write(setup, "RCC->CFGR")[2]
    return out


def rates(t: dict, hsi: float) -> dict[str, float]:
    """The clocks in MHz with the HSI at `hsi`."""
    out = {}
    if "m" in t:
        out["ref1"], out["ref2"] = hsi / t["m"]["RCC_PLLCKSELR_DIVM1"], hsi / t["m"]["RCC_PLLCKSELR_DIVM2"]
        out["vco1"] = out["ref1"] * (t["n"]["RCC_PLL1DIVR_N1"] + 1)
        out["vco2"] = out["ref2"] * (t["n"]["RCC_PLL2DIVR_N2"] + 1)
        system = out["vco1"] / (t["n"]["RCC_PLL1DIVR_P1"] + 1)
        out["octospi"] = out["vco2"] / (t["n"]["RCC_PLL2DIVR_R2"] + 1)
    else:
        system = hsi
    out["core"] = system / t["D1CPRE"]
    out["ahb"] = out["core"] / t["HPRE"]
    out["octospi"] = out.get("octospi", out["ahb"])  # rcc_hclk3 unless ospi.c chooses PLL2's R
    out["apb"] = out["ahb"] / min(t["D1PPRE"], t["D2PPRE1"], t["D2PPRE2"], t["D3PPRE"])
    out["usart3"] = out["ahb"] / t["D2PPRE1"]  # pclk1, the selection at reset
    # RM0468 Table 53, with TIMPRE at its reset value: a timer on an APB clock divided by
    # one or two counts the AHB clock, on any other twice the APB clock
    out["timers"] = max(out["ahb"] / d * (1 if d == 1 else 2) for d in (t["D2PPRE1"], t["D2PPRE2"]))
    return out


@pytest.mark.parametrize("pll", [False, True], ids=["hsi", "pll"])
def test_every_clock_is_inside_its_limit_over_the_hsi_s_tolerance(pll):
    t = tree(pll)
    for name, hsi in HSI.items():
        r = rates(t, hsi)
        for clock, limit in LIMITS[t["scale"]].items():
            if (pll, clock, name) == (True, "core", "high"):
                continue  # the one excess, stated: see the test of it below
            assert r[clock] <= limit, (name, clock, r[clock])
    # every APB clock is the same, and the four are written
    assert len({t["D1PPRE"], t["D2PPRE1"], t["D2PPRE2"], t["D3PPRE"]}) == 1


def test_the_plls_references_and_oscillators_are_inside_their_ranges():
    t = tree(True)
    assert "RCC_PLLCKSELR_PLLSRC" in t["select"]  # cleared: the HSI
    # the wide oscillators, and no fractional part
    assert {"RCC_PLLCFGR_PLL1VCOSEL", "RCC_PLLCFGR_PLL2VCOSEL",
            "RCC_PLLCFGR_PLL1FRACEN", "RCC_PLLCFGR_PLL2FRACEN"} <= t["cleared"]  # fmt: skip
    assert not [name for name in t["set"] if "VCOSEL" in name or "FRACEN" in name]  # and not set again
    codes = {int(n): int(code_) for n, code_ in re.findall(r"RCC_PLLCFGR_PLL(\d)RGE_(\d)", " ".join(t["set"]))}
    assert sorted(codes) == [1, 2] and {"RCC_PLLCFGR_PLL1RGE", "RCC_PLLCFGR_PLL2RGE"} <= t["cleared"]
    for name, hsi in HSI.items():
        r = rates(t, hsi)
        for n in (1, 2):
            low, high = RANGES[codes[n]]
            # inside the wide oscillator's range and inside the range the code names, the
            # edges themselves left out: the HSI is not exact
            assert max(PLL_REFERENCE[0], low) < r[f"ref{n}"] < min(PLL_REFERENCE[1], high), (name, n, r)
            assert PLL_VCO[0] <= r[f"vco{n}"] <= PLL_VCO[1], (name, n, r)


def test_an_output_of_a_pll_that_is_not_used_has_its_enable_and_its_divider_at_zero():
    # RM0468 8.5.5: otherwise "the PLL output frequency is not guaranteed"
    t = tree(True)
    used = {"RCC_PLLCFGR_DIVP1EN": "RCC_PLL1DIVR_P1", "RCC_PLLCFGR_DIVR2EN": "RCC_PLL2DIVR_R2"}
    unused = {"RCC_PLLCFGR_DIVQ1EN": "RCC_PLL1DIVR_Q1", "RCC_PLLCFGR_DIVR1EN": "RCC_PLL1DIVR_R1",
              "RCC_PLLCFGR_DIVP2EN": "RCC_PLL2DIVR_P2", "RCC_PLLCFGR_DIVQ2EN": "RCC_PLL2DIVR_Q2"}  # fmt: skip
    assert {name for name in t["set"] if name.endswith("EN")} == set(used)
    assert set(unused) <= t["cleared"]
    assert {field: t["n"][field] for field in unused.values()} == dict.fromkeys(unused.values(), 0)


@pytest.mark.parametrize("pll", [False, True], ids=["hsi", "pll"])
def test_the_rates_the_programs_are_told_are_the_tree_s(pll):
    r = rates(tree(pll), HSI["nominal"])

    def told(path, name: str) -> float:
        (both,) = re.findall(rf"#define {name} \(BOARD_CLOCK_PLL \? (\d+)u : (\d+)u\)", code(path))
        return int(both[not pll]) / 1e6

    assert told(TARGET / "board.c", "CORE_HZ") == r["core"]
    assert told(TARGET / "board.c", "APB_HZ") == r["apb"] == r["usart3"]
    assert told(TARGET / "timebase.h", "TIMEBASE_HZ") == r["timers"]
    kernel = re.findall(r"#define OSPI_KERNEL_MHZ (\d+)u", code(TARGET / "ospi.h"))
    assert int(kernel[not pll]) == r["octospi"] and len(kernel) == 2
    # the OCTOSPI takes PLL2's R output in the PLL's tree and the AHB clock otherwise
    assert re.search(r"#if BOARD_CLOCK_PLL\n[^#]*OCTOSPISEL_1;\n#endif", code(TARGET / "ospi.c"))


def test_the_core_s_excess_over_the_hsi_s_tolerance_is_the_one_stated():
    # At the HSI's nominal rate the core runs at the data sheet's limit for scale 0, so an
    # HSI above nominal takes it past: board.c and the README say by how much
    t = tree(True)
    worst = {name: rates(t, hsi)["core"] for name, hsi in HSI.items()}
    assert worst["nominal"] == LIMITS[0]["core"] and worst["low"] < LIMITS[0]["core"]
    figure = f"{worst['high']:.1f} MHz"
    assert figure == "527.8 MHz"
    assert figure in (TARGET / "board.c").read_text() and figure in (FIRMWARE / "README.md").read_text()


def test_a_setup_that_failed_talks_on_the_hsi_s_buses():
    text = code(TARGET / "board.c")
    init = body(text, "board_init")
    # the HSI's buses are set before the console is opened for their rate
    assert init.index("hsi_buses();") < init.index("console_init(failed == 6 ? APB_HZ : HSI_APB_HZ);")
    # after every step but 6, where the clock is not known
    assert re.search(r"if \(failed != 6\) \{\s+hsi_buses\(\);\s+\}", init)
    # and the divider is of the rate the console is opened for
    assert "USART3->BRR = (hz + CONSOLE_BAUD / 2u) / CONSOLE_BAUD;" in body(text, "console_init")
    (hz,) = re.findall(r"#define HSI_APB_HZ (\d+)u", text)
    assert int(hz) / 1e6 == rates(tree(False), HSI["nominal"])["apb"]
    # a switch that did not come is taken back, and the step is 5 only with the HSI as the
    # clock again
    setup = text.split("#if BOARD_CLOCK_PLL\n#define READINGS")[1].split("\n#else\n")[0]
    taken_back = setup.index("RCC->CFGR &= ~RCC_CFGR_SW;")
    assert taken_back < setup.index("return reached(&RCC->CFGR, RCC_CFGR_SWS, RCC_CFGR_SWS_HSI) ? 5 : 6;")
