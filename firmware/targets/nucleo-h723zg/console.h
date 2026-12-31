/*
 * What the console's queue (console.c) asks of a board whose port sends bytes: the port,
 * and a lock.
 */
#ifndef CONSOLE_H
#define CONSOLE_H

#include <stdint.h>

/* 1 while the port takes a byte at once; and the byte. */
int console_port_room(void);
void console_port_send(uint8_t byte);
/* No other context of the program runs between the two: what the first returns goes to
   the second, so that a pair inside a pair leaves the outer one standing. The queue holds
   it over the copy of one line or record at most, never over a wait. */
uint32_t console_lock(void);
void console_unlock(uint32_t was);

#endif
