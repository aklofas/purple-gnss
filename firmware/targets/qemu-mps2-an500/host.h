/* What a program on QEMU's mps2-an500 has of its host: files of the directory QEMU runs
   in, through semihosting, and the processor's timer. */
#ifndef HOST_H
#define HOST_H

#include <stdint.h>

/* Open a file to read, or to write anew; the run ends with an error if it cannot be. */
int host_open(const char *name, int write);
/* The bytes read, fewer than n at the file's end. */
uint32_t host_read(int file, void *to, uint32_t n);
/* Write n bytes; the run ends with an error if they cannot all be written. */
void host_write(int file, const void *from, uint32_t n);
void host_close(int file);
/* End the run: QEMU exits with 0 for a status of 0 and with 1 for any other. */
_Noreturn void host_exit(int status);

/* The timer counts the processor's clock down through 24 bits. Under QEMU's instruction
   counter (-icount shift=0, a nanosecond an instruction) one count of the 25 MHz clock is
   40 instructions. */
#define TIMER_MASK 0xFFFFFFu
void timer_start(void);
uint32_t timer_now(void);

#endif
