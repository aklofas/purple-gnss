/*
 * Console, the OCTOSPI1 transfer function and LD1 for the NUCLEO-H723ZG programs that talk to
 * the LIFCL-40-EVN. Included by one source file per program; the register layer is fpga_link.c.
 */
#include <stdint.h>
#include "stm32h7xx.h"
#include "fpga_link.h"

/* OCTOSPI kernel clock is rcc_hclk3 = 64 MHz at reset; CLK = 64 / (PRESCALER + 1):
   14 gives 4.27 MHz, 3 gives 16 MHz, 2 gives 21.3 MHz, 1 gives 32 MHz. Set from the make
   command line, with the data lanes (LINK_QUAD) and the sample shift (OSPI_SSHIFT: sample
   read data half a CLK cycle later). */
#ifndef OSPI_PRESCALER
#define OSPI_PRESCALER 14u
#endif
#ifndef LINK_QUAD
#define LINK_QUAD 0
#endif
#ifndef OSPI_SSHIFT
#define OSPI_SSHIFT 0
#endif
/* How the header's count and check byte go out. 0: as the low half of a 32-bit address
   phase, whose bytes are sent high byte first. 1: as two alternate bytes behind a 16-bit
   address (the repository's README describes the address form); the reference manual does not say
   which of ABR's bytes goes first, and this build takes it to be the high one (as for the
   address): one row of the bench matrix with HEADER_ALT=1 settles it. The bytes on the wire
   are meant to be the same either way. */
#ifndef OSPI_HEADER_ALT
#define OSPI_HEADER_ALT 0
#endif
/* Drive strength of the data lanes, the GPIO speed setting 0 (slowest edges) to 3 (fastest). */
#ifndef LINK_IO_SPEED
#define LINK_IO_SPEED 1
#endif
#define IO_SPEED(pos) ((uint32_t)LINK_IO_SPEED << (pos))

/* ---- timing ---- */

static void delay_ms(uint32_t ms)
{
    SysTick->LOAD = 64000u - 1u;               /* 1 ms at 64 MHz */
    SysTick->VAL = 0;
    SysTick->CTRL = SysTick_CTRL_CLKSOURCE_Msk | SysTick_CTRL_ENABLE_Msk;
    while (ms--) {
        while (!(SysTick->CTRL & SysTick_CTRL_COUNTFLAG_Msk)) {
        }
    }
    SysTick->CTRL = 0;
}

/* ---- console on USART3 (PD8 TX, PD9 RX, AF7), the ST-LINK VCP ---- */

static void uart_init(void)
{
    RCC->AHB4ENR |= RCC_AHB4ENR_GPIODEN;
    RCC->APB1LENR |= RCC_APB1LENR_USART3EN;
    (void)RCC->APB1LENR;
    GPIOD->MODER = (GPIOD->MODER & ~(GPIO_MODER_MODE8 | GPIO_MODER_MODE9))
                 | GPIO_MODER_MODE8_1 | GPIO_MODER_MODE9_1;
    GPIOD->AFR[1] = (GPIOD->AFR[1] & ~(GPIO_AFRH_AFSEL8 | GPIO_AFRH_AFSEL9))
                  | (7u << GPIO_AFRH_AFSEL8_Pos) | (7u << GPIO_AFRH_AFSEL9_Pos);
    USART3->BRR = (64000000u + 57600u) / 115200u;   /* kernel clock pclk1 = 64 MHz */
    USART3->CR1 = USART_CR1_TE | USART_CR1_RE | USART_CR1_UE;
}

static void putc_(char c)
{
    while (!(USART3->ISR & USART_ISR_TXE_TXFNF)) {
    }
    USART3->TDR = (uint8_t)c;
}

static void puts_(const char *s)
{
    while (*s) {
        if (*s == '\n') {
            putc_('\r');
        }
        putc_(*s++);
    }
}

static void puthex(uint32_t v)
{
    static const char digits[] = "0123456789ABCDEF";
    puts_("0x");
    for (int i = 28; i >= 0; i -= 4) {
        putc_(digits[(v >> i) & 0xFu]);
    }
}

/* ---- OCTOSPI1, indirect mode; data on one line or four ---- */

static void ospi_init(void)
{
    RCC->AHB4ENR |= RCC_AHB4ENR_GPIOBEN | RCC_AHB4ENR_GPIODEN | RCC_AHB4ENR_GPIOGEN;
    RCC->AHB3ENR |= RCC_AHB3ENR_OSPI1EN | RCC_AHB3ENR_IOMNGREN;
    (void)RCC->AHB3ENR;

    /* PB2 CLK AF9, PD11 IO0 AF9, PD12 IO1 AF9, PG6 NCS AF10; very high speed, no pulls
       (the FPGA pulls SCK and the data lanes down and CS up). */
    GPIOB->MODER = (GPIOB->MODER & ~GPIO_MODER_MODE2) | GPIO_MODER_MODE2_1;
    GPIOB->OSPEEDR |= GPIO_OSPEEDR_OSPEED2;
    GPIOB->AFR[0] = (GPIOB->AFR[0] & ~GPIO_AFRL_AFSEL2) | (9u << GPIO_AFRL_AFSEL2_Pos);

    GPIOD->MODER = (GPIOD->MODER & ~(GPIO_MODER_MODE11 | GPIO_MODER_MODE12))
                 | GPIO_MODER_MODE11_1 | GPIO_MODER_MODE12_1;
    GPIOD->OSPEEDR = (GPIOD->OSPEEDR & ~(GPIO_OSPEEDR_OSPEED11 | GPIO_OSPEEDR_OSPEED12))
                   | IO_SPEED(GPIO_OSPEEDR_OSPEED11_Pos) | IO_SPEED(GPIO_OSPEEDR_OSPEED12_Pos);
    GPIOD->AFR[1] = (GPIOD->AFR[1] & ~(GPIO_AFRH_AFSEL11 | GPIO_AFRH_AFSEL12))
                  | (9u << GPIO_AFRH_AFSEL11_Pos) | (9u << GPIO_AFRH_AFSEL12_Pos);

    GPIOG->MODER = (GPIOG->MODER & ~GPIO_MODER_MODE6) | GPIO_MODER_MODE6_1;
    GPIOG->OSPEEDR |= GPIO_OSPEEDR_OSPEED6;
    GPIOG->AFR[0] = (GPIOG->AFR[0] & ~GPIO_AFRL_AFSEL6) | (10u << GPIO_AFRL_AFSEL6_Pos);

#if LINK_QUAD
    /* PE2 IO2 AF9 (CN10-25), PD13 IO3 AF9 (CN10-19): only taken over in a quad build, so a
       single-lane build runs with those two wires absent. */
    RCC->AHB4ENR |= RCC_AHB4ENR_GPIOEEN;
    (void)RCC->AHB4ENR;
    GPIOE->MODER = (GPIOE->MODER & ~GPIO_MODER_MODE2) | GPIO_MODER_MODE2_1;
    GPIOE->OSPEEDR = (GPIOE->OSPEEDR & ~GPIO_OSPEEDR_OSPEED2) | IO_SPEED(GPIO_OSPEEDR_OSPEED2_Pos);
    GPIOE->AFR[0] = (GPIOE->AFR[0] & ~GPIO_AFRL_AFSEL2) | (9u << GPIO_AFRL_AFSEL2_Pos);
    GPIOD->MODER = (GPIOD->MODER & ~GPIO_MODER_MODE13) | GPIO_MODER_MODE13_1;
    GPIOD->OSPEEDR = (GPIOD->OSPEEDR & ~GPIO_OSPEEDR_OSPEED13) | IO_SPEED(GPIO_OSPEEDR_OSPEED13_Pos);
    GPIOD->AFR[1] = (GPIOD->AFR[1] & ~GPIO_AFRH_AFSEL13) | (9u << GPIO_AFRH_AFSEL13_Pos);
#endif

    /* I/O manager: port 1 carries OCTOSPI1's clock, chip select and IO[3:0]. */
    OCTOSPIM->PCR[0] = OCTOSPIM_PCR_CLKEN | OCTOSPIM_PCR_NCSEN | OCTOSPIM_PCR_IOLEN;
    OCTOSPIM->PCR[1] = 0;

    OCTOSPI1->CR = 0;
    /* Clock idle low (mode 0), delay block bypassed, 8 CLK of NCS high between commands (the
       slave wants five fabric clocks, 143 ns at the slowest: 250 ns at 32 MHz), device size
       2^32 so the byte-based address check never binds on a word index. */
    OCTOSPI1->DCR1 = (31u << OCTOSPI_DCR1_DEVSIZE_Pos) | (7u << OCTOSPI_DCR1_CSHT_Pos)
                   | OCTOSPI_DCR1_DLYBYP;
    OCTOSPI1->DCR2 = (uint32_t)OSPI_PRESCALER << OCTOSPI_DCR2_PRESCALER_Pos;
    OCTOSPI1->TCR = 0;                          /* dummy cycles and sample shift set per command */
    OCTOSPI1->CR = OCTOSPI_CR_EN;               /* FIFO threshold 1 byte */
}

static void ospi_wait_idle(void)
{
    while (OCTOSPI1->SR & OCTOSPI_SR_BUSY) {
    }
}

/* One frame, the fpga_link transfer function: the five header bytes on one line (the
   command as the instruction, the rest as the address, or as address and alternate bytes),
   then `n_bytes` of data on one line or, with the command's quad bit, on four; 8 dummy
   cycles before read data. The data is the frame's words with what closes it: DLR counts
   the CRC-16 and a read's closing byte with them. */
static void ospi_xfer(const uint8_t head[5], uint8_t *data, uint32_t n_bytes, int write)
{
    uint32_t dmode = (head[0] & FPGA_CMD_QUAD) ? (OCTOSPI_CCR_DMODE_0 | OCTOSPI_CCR_DMODE_1)
                                               : OCTOSPI_CCR_DMODE_0;
#if OSPI_HEADER_ALT
    uint32_t addr = ((uint32_t)head[1] << 8) | head[2];
    uint32_t header = OCTOSPI_CCR_ADMODE_0 | OCTOSPI_CCR_ADSIZE_0    /* 16-bit address, one line */
                    | OCTOSPI_CCR_ABMODE_0 | OCTOSPI_CCR_ABSIZE_0;   /* two alternate bytes, one line */
#else
    uint32_t addr = ((uint32_t)head[1] << 24) | ((uint32_t)head[2] << 16)
                  | ((uint32_t)head[3] << 8) | head[4];
    uint32_t header = OCTOSPI_CCR_ADMODE_0 | OCTOSPI_CCR_ADSIZE_0 | OCTOSPI_CCR_ADSIZE_1;  /* 32 bits, one line */
#endif

    ospi_wait_idle();
    OCTOSPI1->FCR = OCTOSPI_FCR_CTEF | OCTOSPI_FCR_CTCF;
    OCTOSPI1->CR &= ~OCTOSPI_CR_FMODE;          /* indirect write while configuring */
    OCTOSPI1->TCR = ((write ? 0u : 8u) << OCTOSPI_TCR_DCYC_Pos)
                  | (OSPI_SSHIFT ? OCTOSPI_TCR_SSHIFT : 0u);
    OCTOSPI1->DLR = n_bytes - 1u;
    OCTOSPI1->CCR = OCTOSPI_CCR_IMODE_0 | header | dmode;     /* 8-bit instruction, one line */
#if OSPI_HEADER_ALT
    OCTOSPI1->ABR = ((uint32_t)head[3] << 8) | head[4];
#endif
    OCTOSPI1->IR = head[0];
    OCTOSPI1->AR = addr;
    if (write) {
        uint32_t i = 0;

        /* Four bytes at a time while four are left, so that the FIFO stays ahead of the
           lanes. Fed a byte at a time, the loop runs about as fast as four lanes at 16 or
           21.3 MHz empty the FIFO, a byte arrives just as it is wanted, and at some of those
           byte boundaries the slave gets one clock edge too many (seen on the jumper-wire
           bench). */
        for (; i + 4u <= n_bytes; i += 4u) {
            while (((OCTOSPI1->SR & OCTOSPI_SR_FLEVEL) >> OCTOSPI_SR_FLEVEL_Pos) > 28u) {
            }
            OCTOSPI1->DR = (uint32_t)data[i] | ((uint32_t)data[i + 1u] << 8)
                         | ((uint32_t)data[i + 2u] << 16) | ((uint32_t)data[i + 3u] << 24);
        }
        for (; i < n_bytes; i++) {
            while (!(OCTOSPI1->SR & OCTOSPI_SR_FTF)) {
            }
            *(volatile uint8_t *)&OCTOSPI1->DR = data[i];
        }
    } else {
        OCTOSPI1->CR |= OCTOSPI_CR_FMODE_0;     /* indirect read */
        OCTOSPI1->AR = addr;                    /* rewriting AR starts the transfer */
        for (uint32_t i = 0; i < n_bytes; i++) {
            while (!(OCTOSPI1->SR & (OCTOSPI_SR_FTF | OCTOSPI_SR_TCF))) {
            }
            data[i] = *(volatile uint8_t *)&OCTOSPI1->DR;
        }
    }
    while (!(OCTOSPI1->SR & OCTOSPI_SR_TCF)) {
    }
    OCTOSPI1->FCR = OCTOSPI_FCR_CTCF;
}

/* The program and the five make options it was built with, in one line: the banner's second
   line, which a playback program prints again in every pass for the checker to compare with
   the row asked for (the banner is gone from the console before a row's first check). */
static void link_options(const char *program)
{
    static const struct { const char *name; uint32_t value; } options[5] = {
        {" QUAD ", LINK_QUAD}, {" PRESCALER ", OSPI_PRESCALER}, {" SSHIFT ", OSPI_SSHIFT},
        {" IOSPEED ", LINK_IO_SPEED}, {" HEADER_ALT ", OSPI_HEADER_ALT},
    };

    puts_("OPTIONS ");
    puts_(program);
    for (uint32_t i = 0; i < 5u; i++) {
        puts_(options[i].name);
        puthex(options[i].value);
    }
    puts_("\n");
}

/* The lines every program prints first: lanes and clock, then every option, so a console log
   says what ran. */
static void link_banner(const char *program)
{
    puts_("\n");
    puts_(program);
    puts_(LINK_QUAD ? ": OCTOSPI1 four data lanes, CLK 64 MHz / " : ": OCTOSPI1 single line, CLK 64 MHz / ");
    puthex(OSPI_PRESCALER + 1u);
    puts_(OSPI_SSHIFT ? ", sample shift on" : "");
    puts_(OSPI_HEADER_ALT ? ", count and check byte as alternate bytes\n"
                          : ", count and check byte in the address\n");
    link_options(program);
}

/* ---- LD1 (green) on PB0 ---- */

static void led_init(void)
{
    RCC->AHB4ENR |= RCC_AHB4ENR_GPIOBEN;
    GPIOB->MODER = (GPIOB->MODER & ~GPIO_MODER_MODE0) | GPIO_MODER_MODE0_0;
}
