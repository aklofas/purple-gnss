"""The dump line's captured rise as a program with a kernel reads it (timebase.c): TIM2's
handler keeps the instant of the newest rise and a flag, and the program takes the pair and
clears the flag. Nothing runs the timer off the board, so the read is run here on a model
of the interrupt's latch, with a rise at every place in it; the source is held to the
statements the model ran."""

import re

from test_sources import TARGET, body, code

RISE = 1234  # the instant of the one rise

# The read as it is: interrupts off around the three statements
BY_MASK = ("__disable_irq();", "have = have_;", "*t = captured_;", "have_ = 0;", "__set_PRIMASK(primask);")
# and as it was: the capture's interrupt enable cleared around them
BY_ENABLE_BIT = ("TIM2->DIER &= ~TIM_DIER_CC1IE;", "have = have_;", "*t = captured_;", "have_ = 0;",
                 "TIM2->DIER |= TIM_DIER_CC1IE;")  # fmt: skip


def reads(statements: tuple[str, ...], rise_before: int, latency: int) -> list[int]:
    """Two reads one after the other, with a rise before statement `rise_before` of the
    first: the instants the two report.

    A rise sets the timer's flag and, while the capture's interrupt is enabled, pends the
    interrupt. A pended interrupt is taken `latency` statements later, or once interrupts
    are on again, and it stays pended when the enable bit is cleared meanwhile: the
    interrupt controller latches it. The handler is timebase.c's: with the flag up it
    keeps the instant, which clears the flag, and sets have_."""
    s = {"enabled": True, "on": True, "flag": False, "pended": None, "have_": 0, "captured_": 0}

    def boundary():
        if s["pended"] == 0 and s["on"]:
            s["pended"] = None
            if s["flag"]:
                s["captured_"], s["flag"], s["have_"] = RISE, False, 1
        elif s["pended"]:
            s["pended"] -= 1

    reported = []
    for call in range(2):
        have = t = None
        for k, statement in enumerate(statements):
            if (call, k) == (0, rise_before):
                s["flag"] = True
                if s["enabled"]:
                    s["pended"] = latency
            boundary()
            if statement == "__disable_irq();":
                s["on"] = False
            elif statement == "__set_PRIMASK(primask);":
                s["on"] = True
            elif statement == "TIM2->DIER &= ~TIM_DIER_CC1IE;":
                s["enabled"] = False
            elif statement == "TIM2->DIER |= TIM_DIER_CC1IE;":
                s["enabled"] = True
                if s["flag"] and s["pended"] is None:
                    s["pended"] = 0
            elif statement == "have = have_;":
                have = s["have_"]
            elif statement == "*t = captured_;":
                t = s["captured_"]
            else:
                assert statement == "have_ = 0;"
                s["have_"] = 0
        if (call, len(statements)) == (0, rise_before):
            s["flag"], s["pended"] = True, latency
        while s["pended"] is not None:  # the program goes on: whatever is pended is taken
            boundary()
        if have:
            reported.append(t)
    return reported


def lost(statements: tuple[str, ...]) -> list[tuple[int, int]]:
    """The places and latencies at which a rise is not reported once, by the read it fell
    into or by the next."""
    return [(k, latency) for k in range(len(statements) + 1) for latency in range(4)
            if reads(statements, k, latency) != [RISE]]  # fmt: skip


def test_a_rise_at_any_place_in_the_read_is_reported_once():
    assert lost(BY_MASK) == []


def test_clearing_the_enable_bit_did_not_hold_a_pended_capture_off():
    # the hazard the mask is there for: a rise just before the read, whose interrupt is
    # taken two statements on or later, has its handler run between the read of the flag
    # and its clearing, and is gone
    assert lost(BY_ENABLE_BIT) == [(0, 2), (0, 3)]


def test_the_read_in_the_source_is_the_one_the_model_ran():
    capture = body(code(TARGET / "timebase.c"), "timebase_capture")
    branch = capture[capture.index("if (by_irq_) {") : capture.index("return have;")]
    statements = tuple(line.strip() for line in branch.splitlines()[1:] if line.strip())
    assert statements == ("const uint32_t primask = __get_PRIMASK();", "int have;", *BY_MASK)
    assert "DIER" not in capture


def test_the_capture_s_interrupt_is_enabled_on_a_cleared_flag_and_for_a_function():
    # a rise captured before the program asked is not one of its dumps
    enable = body(code(TARGET / "timebase.c"), "timebase_capture_irq")
    assert enable.index("TIM2->SR = ~TIM_SR_CC1IF;") < enable.index("NVIC_EnableIRQ(TIM2_IRQn);")
    assert enable.index("rise_ = rise_from_isr;") < enable.index("NVIC_EnableIRQ(TIM2_IRQn);")
    # the handler calls the function without a test: there is no way back to none
    text = code(TARGET / "timebase.c")
    assert "NVIC_DisableIRQ" not in text and not re.search(r"rise_from_isr\s*(!=|==)", text)
    assert "rise_();" in body(text, "TIM2_IRQHandler")


def test_the_event_output_is_started_and_never_stopped():
    text = code(TARGET / "timebase.c")
    assert "void timebase_event_edges(void)\n" in text and "TIM1->CR1 = 0" not in text
    assert "timebase_event_edges();" in code(TARGET / "board.c")
