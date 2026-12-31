/*
 * The console's queue on the host: a port that takes the bytes it has room for, a lock
 * that knows whether it is held, and, at every call the queue makes with the lock free,
 * the chance for another context of the program to run there, as a handler or a task of
 * higher urgency would on the board.
 */
#include "board.h"
#include "console.h"

static uint8_t sent_[1u << 20];
static uint32_t n_sent_, room_, pace_, asked_, lost_;
static int held_, inside_;
static void (*other_)(void);

static void chance(void)
{
    if (!held_ && !inside_ && other_) {
        inside_ = 1;
        other_();
        inside_ = 0;
    }
}

int console_port_room(void)
{
    chance();
    if (pace_ && ++asked_ % pace_ == 0) {
        room_++;
    }
    return room_ != 0;
}

/* A byte given to a port without room is lost, and counted. */
void console_port_send(uint8_t byte)
{
    chance();
    if (!room_) {
        lost_++;
        return;
    }
    room_--;
    sent_[n_sent_++ % sizeof sent_] = byte;
}

uint32_t console_lock(void)
{
    chance();
    return (uint32_t)held_++;
}

void console_unlock(uint32_t was)
{
    held_ = (int)was;
    chance();
}

/* Room for n bytes more, and one more at every `pace`-th question for room (0: none). */
void console_host_room(uint32_t n, uint32_t pace)
{
    room_ += n;
    pace_ = pace;
}

/* The context that runs at every chance, or none. */
void console_host_other(void (*other)(void))
{
    other_ = other;
}

/* The bytes the port took since the last call. */
const uint8_t *console_host_sent(uint32_t *n)
{
    *n = n_sent_;
    n_sent_ = 0;
    return sent_;
}

uint32_t console_host_lost(void)
{
    return lost_;
}
