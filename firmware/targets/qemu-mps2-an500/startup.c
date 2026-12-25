/* The vector table, the reset handler, the semihosting calls and the timer for QEMU's
   mps2-an500. A fault ends the run with an error. */
#include "host.h"

extern uint32_t _estack, _sbss, _ebss;
int main(void);
void Reset_Handler(void);

enum { SYS_OPEN = 0x01, SYS_CLOSE = 0x02, SYS_WRITE = 0x05, SYS_READ = 0x06, SYS_EXIT = 0x18 };
#define APPLICATION_EXIT 0x20026u /* the one reason QEMU exits with 0 for */
#define RUN_TIME_ERROR 0x20023u

static int semihost(int operation, void *argument)
{
    register int r0 __asm__("r0") = operation;
    register void *r1 __asm__("r1") = argument;

    __asm__ volatile("bkpt 0xab" : "+r"(r0) : "r"(r1) : "memory");
    return r0;
}

_Noreturn void host_exit(int status)
{
    semihost(SYS_EXIT, (void *)(status == 0 ? APPLICATION_EXIT : RUN_TIME_ERROR));
    for (;;) {
    }
}

int host_open(const char *name, int write)
{
    uint32_t length = 0, block[3];
    int file;

    while (name[length])
        length++;
    block[0] = (uint32_t)name;
    block[1] = write ? 5u : 1u; /* "wb", "rb" */
    block[2] = length;
    file = semihost(SYS_OPEN, block);
    if (file < 0)
        host_exit(1);
    return file;
}

uint32_t host_read(int file, void *to, uint32_t n)
{
    uint32_t block[3] = {(uint32_t)file, (uint32_t)to, n};

    return n - (uint32_t)semihost(SYS_READ, block); /* the call gives the bytes not read */
}

void host_write(int file, const void *from, uint32_t n)
{
    uint32_t block[3] = {(uint32_t)file, (uint32_t)from, n};

    if (n && semihost(SYS_WRITE, block) != 0)
        host_exit(1);
}

void host_close(int file)
{
    uint32_t block[1] = {(uint32_t)file};

    semihost(SYS_CLOSE, block);
}

#define SYST_CSR (*(volatile uint32_t *)0xE000E010u)
#define SYST_RVR (*(volatile uint32_t *)0xE000E014u)
#define SYST_CVR (*(volatile uint32_t *)0xE000E018u)
#define CPACR (*(volatile uint32_t *)0xE000ED88u)

void timer_start(void)
{
    SYST_RVR = TIMER_MASK;
    SYST_CVR = 0;
    SYST_CSR = 5; /* on, the processor's clock, no interrupt */
}

uint32_t timer_now(void)
{
    return SYST_CVR;
}

static void fault(void)
{
    host_exit(1);
}

__attribute__((section(".vectors"), used)) static void *const vectors[16] = {
    &_estack, Reset_Handler, fault, fault, fault, fault, fault,
};

void Reset_Handler(void)
{
    CPACR |= 0xFu << 20; /* the floating-point unit: full access */
    __asm__ volatile("dsb\n isb");
    for (uint32_t *p = &_sbss; p < &_ebss; p++)
        *p = 0;
    host_exit(main());
}
