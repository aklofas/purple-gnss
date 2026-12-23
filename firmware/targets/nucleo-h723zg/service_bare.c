/*
 * The service program without a kernel: one loop that runs the pass without pause, so
 * DUMP_PENDING is read as often as the link allows.
 *
 * Built with SERVICE_IRQ=1 the loop sleeps on the dump line instead, as a kernel's link
 * task does, and the line's captured rises are the pass's evidence: the form the host
 * simulation runs beside the polled one.
 */
#include "board.h"
#include "service.h"

#ifndef SERVICE_IRQ
#define SERVICE_IRQ 0
#endif
#ifndef SERVICE_CHECK_US
#define SERVICE_CHECK_US 1000u
#endif

int main(void)
{
    board_init();
    link_init(&board_transport, board_frame(), LINK_QUAD, &LINK_CONFIG_DEFAULT);
    board_banner(SERVICE_PROGRAM);

    for (;;) {
        struct link_session session;
        int status;

        board_options(SERVICE_PROGRAM);
        status = link_open(&session);
        if (status != LINK_OK) {
            console_puts("OPEN_FAILED ");
            console_hex((uint32_t)status);
            console_puts("\n");
        } else if (service_setup(&session, SERVICE_IRQ ? board_irq_level : 0,
                                 SERVICE_IRQ ? board_irq_capture : 0) == 0) {
#ifdef SERVICE_RATIO_Q32
            service_ratio(SERVICE_RATIO_Q32);   /* a board whose two clocks are one */
#endif
            while (!service_done() && status != LINK_SESSION_OVER) {
                if (SERVICE_IRQ && !service_traffic_waiting()) {
                    /* until the line is high, or a check of the counters is due */
                    board_irq_wait((link_ticks)((uint64_t)SERVICE_CHECK_US * board_transport.ticks_per_ms / 1000u));
                }
                status = service_pass();
                if (service_second()) {
                    service_print();
                }
            }
        }
        board_delay_ms(1000);
    }
}
