/*
 * The console of a board whose port sends bytes: text and frames set aside in one queue
 * and sent as the port takes them. Nothing here knows a register: the board gives the
 * port and a lock (console.h).
 *
 * What the queue holds, and its two counts, change under the lock alone: any context may
 * send from it and may hand it a frame, beside the one that writes text. The line under
 * way has no lock: text has one writer at a time, and the program sees to that.
 */
#include <string.h>
#include "board.h"
#include "console.h"

/* Text set aside by console_defer. A second's report of the service program on ten slots
   with eight measurement sets is about 9,600 characters: the queue holds one such second
   and most of another, and the chain's records share it. A line is put together apart and
   set aside whole at its end, so that a frame goes between two lines. */
#define KEPT 16384u
#define LINE 256u
static char kept_[KEPT], line_[LINE];
static uint32_t kept_in_, kept_out_, n_line_;
static int defer_;

/* Set n bytes aside, all or none: 1, or 0 while there is no room for all of them. */
static int keep(const char *bytes, uint32_t n)
{
    const uint32_t was = console_lock();
    const int fits = n <= KEPT - (kept_in_ - kept_out_);

    if (fits) {
        const uint32_t at = kept_in_ % KEPT;
        const uint32_t first = n < KEPT - at ? n : KEPT - at;

        memcpy(kept_ + at, bytes, first);
        memcpy(kept_, bytes + first, n - first);
        kept_in_ += n;
    }
    console_unlock(was);
    return fits;
}

/* The line under way is set aside as far as it is: nothing is dropped, and with no room
   left the port is waited for. */
static void keep_line(void)
{
    while (!keep(line_, n_line_)) {
        console_drain();
    }
    n_line_ = 0;
}

static void send(uint8_t byte)
{
    while (!console_port_room()) {
    }
    console_port_send(byte);
}

int console_waits(void)
{
    return 1;
}

/* A byte is taken from the queue and given to the port under one hold of the lock: two
   contexts that send at once each send bytes of their own, in the queue's order. */
int console_drain(void)
{
    for (;;) {
        const uint32_t was = console_lock();
        const int sent = kept_out_ != kept_in_ && console_port_room();
        int left;

        if (sent) {
            console_port_send((uint8_t)kept_[kept_out_++ % KEPT]);
        }
        left = kept_out_ != kept_in_;
        console_unlock(was);
        if (!sent) {
            return left;
        }
    }
}

void console_defer(int on)
{
    keep_line();
    while (console_drain()) {
    }
    defer_ = on;
}

void console_putc(char c)
{
    if (defer_) {
        line_[n_line_++] = c;
        if (c == '\n' || n_line_ == LINE) {
            keep_line();
        }
        return;
    }
    send((uint8_t)c);
}

int console_frame(const uint8_t *frame, size_t n)
{
    if (defer_) {
        return n <= KEPT && keep((const char *)frame, (uint32_t)n);
    }
    for (size_t i = 0; i < n; i++) {
        send(frame[i]);
    }
    return 1;
}

void console_puts(const char *s)
{
    while (*s) {
        if (*s == '\n') {
            console_putc('\r');
        }
        console_putc(*s++);
    }
}

void console_hex(uint32_t v)
{
    static const char digits[] = "0123456789ABCDEF";
    console_puts("0x");
    for (int i = 28; i >= 0; i -= 4) {
        console_putc(digits[(v >> i) & 0xFu]);
    }
}
