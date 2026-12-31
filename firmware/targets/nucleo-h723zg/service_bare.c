/*
 * The service program without a kernel: one loop that runs the pass without pause, so
 * DUMP_PENDING is read as often as the link allows. The console's text is set aside and
 * sent between passes, as much as the port takes at once.
 *
 * With the observation chain a second's lines and records are more than the port carries
 * at the default rate, and text that finds no room waits for the port: here that wait
 * would be inside the loop that serves the dumps. On a board whose console waits, the
 * chain runs under the kernel, and this shell refuses it; the host simulation, whose
 * console takes everything at once, runs it.
 *
 * Built with SERVICE_IRQ=1 the loop sleeps on the dump line instead, as a kernel's link
 * task does, and the line's captured rises are the pass's evidence: the form the host
 * simulation runs beside the polled one.
 */
#include "board.h"
#include "service.h"
#include "service_obs.h"

#ifndef SERVICE_IRQ
#define SERVICE_IRQ 0
#endif
#ifndef SERVICE_CHECK_US
#define SERVICE_CHECK_US 1000u
#endif
#ifndef SERVICE_OBS
#define SERVICE_OBS 0
#endif
#define OPTIONS " KERNEL 0x00000000"

int main(void)
{
    uint32_t edge_ticks = 0;

    board_init();
    link_init(&board_transport, board_frame(), LINK_QUAD, &LINK_CONFIG_DEFAULT);
    board_banner(SERVICE_PROGRAM, OPTIONS);
#ifndef SERVICE_RATIO_Q32
    edge_ticks = board_event_edges();
#endif
    while (SERVICE_OBS && console_waits()) {
        board_options(SERVICE_PROGRAM, OPTIONS);
        console_puts("REFUSED KERNEL 0x00000000\n");
        led_toggle();
        board_delay_ms(1000);
    }

    for (;;) {
        struct link_session session;
        int status;

        console_defer(1);
        board_options(SERVICE_PROGRAM, OPTIONS);
        status = link_open(&session);
        if (status != LINK_OK) {
            console_puts("OPEN_FAILED ");
            console_hex((uint32_t)status);
            console_puts("\n");
        } else if (service_setup(&session, SERVICE_IRQ ? board_irq_level : 0,
                                 SERVICE_IRQ ? board_irq_capture : 0, edge_ticks) == 0) {
#ifdef SERVICE_RATIO_Q32
            service_ratio(SERVICE_RATIO_Q32);   /* a board whose two clocks are one */
#endif
            while (!service_done() && status != LINK_SESSION_OVER) {
                if (SERVICE_IRQ && !service_traffic_waiting()) {
                    /* until the line is high, or a check of the counters is due */
                    board_irq_wait((link_ticks)((uint64_t)SERVICE_CHECK_US * board_transport.ticks_per_ms / 1000u));
                }
                status = service_pass();
#if SERVICE_OBS
                (void)obsx_work();      /* a set's epoch and fix, between two passes */
#endif
                if (service_second()) {
                    service_print();
                }
                console_drain();
            }
            link_service_stop();
            if (status == LINK_SESSION_OVER) {
                console_puts("SESSION_OVER ");      /* the run has no END: its line */
                console_hex(session.number);
                console_puts("\n");
            }
        }
        console_defer(0);       /* what is left goes out before the pause */
        board_delay_ms(1000);
    }
}
