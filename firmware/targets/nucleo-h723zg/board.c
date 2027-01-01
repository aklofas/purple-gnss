/*
 * The NUCLEO-H723ZG as the programs see it. Console on USART3 (PD8 TX, PD9 RX), the
 * ST-LINK's virtual COM port, 8N1 at CONSOLE_BAUD (115200 when the build names no rate);
 * LD1 (green) on PB0; time from the timer base.
 *
 * Two clock trees, by BOARD_CLOCK_PLL. 0: the microcontroller stays on the 64 MHz HSI it
 * boots with and at the regulator's scale 3, the core, the AHB and the timers at that rate,
 * the APB clocks at 32 MHz (with a peripheral on it an APB clock may be 42.5 MHz at that
 * scale), the caches off. 1: PLL1 makes 520 MHz for the core from the HSI (64 MHz / 24 x
 * 195), the highest rate that needs no option byte, at the regulator's scale 0; the buses
 * run at 260 MHz (AHB) and 130 MHz (APB, so the timers count 260 MHz), the flash with
 * three wait states, both caches on; PLL2 makes 200 MHz for the OCTOSPI (64 MHz / 24 x
 * 150 / 2), which divides to 25 MHz.
 *
 * The rates are the HSI's nominal ones. The data sheet has the HSI between 63.7 and
 * 64.3 MHz at 30 C, 1 % further to either side from -20 to 105 C and 0.03 % further up
 * over the supply. The PLL tree's
 * 520 MHz is the core's limit at scale 0, so on a part whose HSI is above 64 MHz the
 * core runs over it: up to 522.4 MHz at 30 C and 527.8 MHz hot. The same tolerance has the
 * OCTOSPI's clock at up to 203.0 MHz and the link's 25 MHz at up to 25.4 MHz. Every other
 * rate of either tree stays inside its limit. A board whose PLLs take a crystal has none
 * of this.
 */
#include "stm32h7xx.h"
#include "board.h"
#include "console.h"
#include "ospi.h"
#include "timebase.h"

#define CORE_HZ (BOARD_CLOCK_PLL ? 520000000u : 64000000u)
#define APB_HZ (BOARD_CLOCK_PLL ? 130000000u : 32000000u)
#define HSI_APB_HZ 32000000u   /* with the HSI's buses, whichever tree was built */
#ifndef CONSOLE_BAUD
#define CONSOLE_BAUD 115200u
#endif

static uint8_t frame_[LINK_FRAME_BYTES];

const struct link_transport board_transport = {
    .start = ospi_start,
    .finish = ospi_finish,
    .now = board_now,
    .ticks_per_ms = TIMEBASE_HZ / 1000u,
};

uint8_t *board_frame(void)
{
    return frame_;
}

void board_link_wait(void (*wait)(link_ticks timeout), void (*wake_from_isr)(void))
{
    ospi_wait_hook(wait, wake_from_isr);
}

int board_link_rated(void)
{
    return OSPI_KERNEL_MHZ <= 25u * (OSPI_PRESCALER + 1u);
}

/* ---- clocks ---- */

/* The buses on the HSI, for the tree that stays on it and for a PLL tree that failed: the
   core's clock and the AHB's undivided, every APB clock halved. A timer on an APB clock
   divided by two counts the AHB clock, so the timers stay at 64 MHz. */
static void hsi_buses(void)
{
    RCC->D1CFGR = (RCC->D1CFGR & ~(RCC_D1CFGR_D1CPRE | RCC_D1CFGR_HPRE | RCC_D1CFGR_D1PPRE))
                | RCC_D1CFGR_D1PPRE_DIV2;
    RCC->D2CFGR = (RCC->D2CFGR & ~(RCC_D2CFGR_D2PPRE1 | RCC_D2CFGR_D2PPRE2))
                | RCC_D2CFGR_D2PPRE1_DIV2 | RCC_D2CFGR_D2PPRE2_DIV2;
    RCC->D3CFGR = (RCC->D3CFGR & ~RCC_D3CFGR_D3PPRE) | RCC_D3CFGR_D3PPRE_DIV2;
}

#if BOARD_CLOCK_PLL
#define READINGS 4000000u   /* of a status bit, a count and not a time: a fifth of a second
                               or more on the HSI by the loop's instructions, not measured */

/* 1 once the register's masked bits read `want`, 0 when they never did. */
static int reached(const volatile uint32_t *reg, uint32_t mask, uint32_t want)
{
    for (uint32_t i = 0; i < READINGS; i++) {
        if ((*reg & mask) == want) {
            return 1;
        }
    }
    return 0;
}

/* 0, or the number of the step that did not come about. After steps 1 to 4 the clocks are
   as the step found them, the HSI's with every bus undivided. After step 5 the request
   for the switch is taken back and the HSI is the clock, with the buses halved for the
   PLL; 6 says that not even that came about, and which clock runs is then not known. */
static int clock_init(void)
{
    const uint32_t flash = FLASH_ACR_LATENCY_3WS | FLASH_ACR_WRHIGHFREQ_0 | FLASH_ACR_WRHIGHFREQ_1;

    /* The regulator's scale 0 before the frequency rises: its output must be in use and
       ready (the supply itself is chosen by the device's start code). */
    PWR->D3CR &= ~PWR_D3CR_VOS;
    if (!reached(&PWR->D3CR, PWR_D3CR_VOSRDY, PWR_D3CR_VOSRDY)
        || !reached(&PWR->CSR1, PWR_CSR1_ACTVOS | PWR_CSR1_ACTVOSRDY, PWR_CSR1_ACTVOSRDY)) {
        return 1;
    }

    /* Both PLLs from the HSI, 2.667 MHz at their inputs (inside the range of 2 to 4 MHz
       the code names, and of the wide oscillators' 2 to 16 MHz, over the HSI's
       tolerance), wide-range oscillators: 520 MHz undivided on PLL1's P output, 400 MHz
       halved on PLL2's R output. An output that is not used has its enable and its
       divider at zero, as the reference manual asks. */
    RCC->CR &= ~(RCC_CR_PLL1ON | RCC_CR_PLL2ON);
    if (!reached(&RCC->CR, RCC_CR_PLL1RDY | RCC_CR_PLL2RDY, 0)) {
        return 2;
    }
    RCC->PLLCKSELR = (RCC->PLLCKSELR & ~(RCC_PLLCKSELR_PLLSRC | RCC_PLLCKSELR_DIVM1 | RCC_PLLCKSELR_DIVM2))
                   | (24u << RCC_PLLCKSELR_DIVM1_Pos) | (24u << RCC_PLLCKSELR_DIVM2_Pos);
    RCC->PLLCFGR = (RCC->PLLCFGR
                    & ~(RCC_PLLCFGR_PLL1RGE | RCC_PLLCFGR_PLL1VCOSEL | RCC_PLLCFGR_PLL1FRACEN
                        | RCC_PLLCFGR_PLL2RGE | RCC_PLLCFGR_PLL2VCOSEL | RCC_PLLCFGR_PLL2FRACEN
                        | RCC_PLLCFGR_DIVQ1EN | RCC_PLLCFGR_DIVR1EN
                        | RCC_PLLCFGR_DIVP2EN | RCC_PLLCFGR_DIVQ2EN))
                 | RCC_PLLCFGR_PLL1RGE_1 | RCC_PLLCFGR_PLL2RGE_1
                 | RCC_PLLCFGR_DIVP1EN | RCC_PLLCFGR_DIVR2EN;
    RCC->PLL1DIVR = (194u << RCC_PLL1DIVR_N1_Pos) | (0u << RCC_PLL1DIVR_P1_Pos)
                  | (0u << RCC_PLL1DIVR_Q1_Pos) | (0u << RCC_PLL1DIVR_R1_Pos);
    RCC->PLL2DIVR = (149u << RCC_PLL2DIVR_N2_Pos) | (0u << RCC_PLL2DIVR_P2_Pos)
                  | (0u << RCC_PLL2DIVR_Q2_Pos) | (1u << RCC_PLL2DIVR_R2_Pos);
    RCC->CR |= RCC_CR_PLL1ON | RCC_CR_PLL2ON;
    if (!reached(&RCC->CR, RCC_CR_PLL1RDY | RCC_CR_PLL2RDY, RCC_CR_PLL1RDY | RCC_CR_PLL2RDY)) {
        return 3;
    }

    /* The flash's wait states for a 260 MHz bus at scale 0, read back, and the buses'
       dividers, before the switch: the core's clock undivided, AHB and every APB halved. */
    FLASH->ACR = (FLASH->ACR & ~(FLASH_ACR_LATENCY | FLASH_ACR_WRHIGHFREQ)) | flash;
    if (!reached(&FLASH->ACR, FLASH_ACR_LATENCY | FLASH_ACR_WRHIGHFREQ, flash)) {
        return 4;
    }
    RCC->D1CFGR = (RCC->D1CFGR & ~(RCC_D1CFGR_D1CPRE | RCC_D1CFGR_HPRE | RCC_D1CFGR_D1PPRE))
                | RCC_D1CFGR_HPRE_DIV2 | RCC_D1CFGR_D1PPRE_DIV2;
    RCC->D2CFGR = (RCC->D2CFGR & ~(RCC_D2CFGR_D2PPRE1 | RCC_D2CFGR_D2PPRE2))
                | RCC_D2CFGR_D2PPRE1_DIV2 | RCC_D2CFGR_D2PPRE2_DIV2;
    RCC->D3CFGR = (RCC->D3CFGR & ~RCC_D3CFGR_D3PPRE) | RCC_D3CFGR_D3PPRE_DIV2;
    RCC->CFGR = (RCC->CFGR & ~RCC_CFGR_SW) | RCC_CFGR_SW_PLL1;
    if (!reached(&RCC->CFGR, RCC_CFGR_SWS, RCC_CFGR_SWS_PLL1)) {
        /* Left standing, the request would switch the clock whenever PLL1 let it, under
           a program that has said the switch failed. */
        RCC->CFGR &= ~RCC_CFGR_SW;
        return reached(&RCC->CFGR, RCC_CFGR_SWS, RCC_CFGR_SWS_HSI) ? 5 : 6;
    }

    /* The caches, and with them a region that forbids the addresses of external memory,
       0x60000000 to 0xDFFFFFFF, where nothing answers: the core may read ahead of a branch
       it has guessed, and a read there would wait on a memory controller that is off. The
       region covers the whole map with the eighths that hold flash, RAM, peripherals and
       the core's own registers left to the default map. */
    MPU->CTRL = 0;
    MPU->RNR = 0;
    MPU->RBAR = 0;
    MPU->RASR = MPU_RASR_XN_Msk | (0x87u << MPU_RASR_SRD_Pos) | (31u << MPU_RASR_SIZE_Pos)
              | MPU_RASR_ENABLE_Msk;
    MPU->CTRL = MPU_CTRL_PRIVDEFENA_Msk | MPU_CTRL_ENABLE_Msk;
    __DSB();
    __ISB();
    SCB_EnableICache();
    SCB_EnableDCache();
    return 0;
}
#else
static int clock_init(void)
{
    hsi_buses();
    return 0;
}
#endif

/* ---- time ---- */

link_ticks board_now(void)
{
    return timebase_now();
}

void board_delay_ms(uint32_t ms)
{
    SysTick->LOAD = CORE_HZ / 1000u - 1u;
    SysTick->VAL = 0;
    SysTick->CTRL = SysTick_CTRL_CLKSOURCE_Msk | SysTick_CTRL_ENABLE_Msk;
    while (ms--) {
        while (!(SysTick->CTRL & SysTick_CTRL_COUNTFLAG_Msk)) {
        }
    }
    SysTick->CTRL = 0;
}

/* ---- the dump line and the event output ---- */

int board_irq_level(void)
{
    return timebase_irq_level();
}

int board_irq_capture(link_ticks *t)
{
    return timebase_capture(t);
}

void board_irq_notify(void (*rise_from_isr)(void))
{
    timebase_capture_irq(rise_from_isr);
}

void board_irq_wait(link_ticks timeout)
{
    const link_ticks began = timebase_now();

    while (!timebase_irq_level() && (link_ticks)(timebase_now() - began) < timeout) {
    }
}

uint32_t board_event_edges(void)
{
    timebase_event_edges();
    return TIMEBASE_EDGE_TICKS;
}

/* ---- console ---- */

/* `hz` is the port's clock, pclk1: the tree's, or that of the HSI's buses when the PLL's
   tree did not come about. */
static void console_init(uint32_t hz)
{
    RCC->AHB4ENR |= RCC_AHB4ENR_GPIODEN;
    RCC->APB1LENR |= RCC_APB1LENR_USART3EN;
    (void)RCC->APB1LENR;
    GPIOD->MODER = (GPIOD->MODER & ~(GPIO_MODER_MODE8 | GPIO_MODER_MODE9))
                 | GPIO_MODER_MODE8_1 | GPIO_MODER_MODE9_1;
    GPIOD->AFR[1] = (GPIOD->AFR[1] & ~(GPIO_AFRH_AFSEL8 | GPIO_AFRH_AFSEL9))
                  | (7u << GPIO_AFRH_AFSEL8_Pos) | (7u << GPIO_AFRH_AFSEL9_Pos);
    USART3->BRR = (hz + CONSOLE_BAUD / 2u) / CONSOLE_BAUD;
    /* with the port's FIFO, so that one drain takes several characters; the FIFO is
       chosen while the port is off */
    USART3->CR1 = USART_CR1_FIFOEN | USART_CR1_TE | USART_CR1_RE;
    USART3->CR1 |= USART_CR1_UE;
}

int console_port_room(void)
{
    return (USART3->ISR & USART_ISR_TXE_TXFNF) != 0;
}

void console_port_send(uint8_t byte)
{
    USART3->TDR = byte;
}

/* Interrupts off: no handler and no task of a kernel comes between the two. */
uint32_t console_lock(void)
{
    const uint32_t primask = __get_PRIMASK();

    __disable_irq();
    return primask;
}

void console_unlock(uint32_t was)
{
    __set_PRIMASK(was);
}

/* ---- faults ---- */

void fault_report(const uint32_t *frame);
void HardFault_Handler(void);

/* A fault of the processor, in any program: its line, for ever, where the device's start
   file would loop in silence. The words: the address of the instruction that faulted and
   the return address it had (from the frame the processor stacked), the fault status
   registers CFSR and HFSR, and the fault addresses MMFAR and BFAR. */
void fault_report(const uint32_t *frame)
{
    const uint32_t words[6] = {frame[6], frame[5], SCB->CFSR, SCB->HFSR, SCB->MMFAR, SCB->BFAR};

    __disable_irq();
    console_defer(0);                           /* what was set aside goes out first */
    for (;;) {
        console_puts("FAULT");
        for (uint32_t i = 0; i < 6u; i++) {
            console_putc(' ');
            console_hex(words[i]);
        }
        console_puts("\n");
        led_toggle();
        board_delay_ms(1000);
    }
}

/* The frame is on the stack that was in use: the main stack, or a task's. No other fault
   handler is enabled, so every fault comes here. */
__attribute__((naked)) void HardFault_Handler(void)
{
    __asm volatile(
        "tst lr, #4\n"
        "ite eq\n"
        "mrseq r0, msp\n"
        "mrsne r0, psp\n"
        "b fault_report\n");
}

void board_options(const char *program, const char *more)
{
    static const struct { const char *name; uint32_t value; } options[8] = {
        {" QUAD ", LINK_QUAD}, {" PRESCALER ", OSPI_PRESCALER}, {" SSHIFT ", OSPI_SSHIFT},
        {" IOSPEED ", LINK_IO_SPEED}, {" HEADER_ALT ", OSPI_HEADER_ALT},
        {" CLOCK ", BOARD_CLOCK_PLL}, {" MOVER ", OSPI_MOVER_DMA}, {" BAUD ", CONSOLE_BAUD},
    };

    console_puts("OPTIONS ");
    console_puts(program);
    for (uint32_t i = 0; i < 8u; i++) {
        console_puts(options[i].name);
        console_hex(options[i].value);
    }
    console_puts(more);
    console_puts("\n");
}

void board_banner(const char *program, const char *more)
{
    console_puts("\n");
    console_puts(program);
    console_puts(LINK_QUAD ? ": OCTOSPI1 four data lanes, CLK " OSPI_KERNEL_TEXT " MHz / "
                           : ": OCTOSPI1 single line, CLK " OSPI_KERNEL_TEXT " MHz / ");
    console_hex(OSPI_PRESCALER + 1u);
    console_puts(OSPI_SSHIFT ? ", sample shift on" : "");
    console_puts(BOARD_CLOCK_PLL ? ", core 520 MHz" : "");
    console_puts(OSPI_HEADER_ALT ? ", count and check byte as alternate bytes\n"
                                 : ", count and check byte in the address\n");
    board_options(program, more);
}

/* ---- LD1 ---- */

static void led_init(void)
{
    RCC->AHB4ENR |= RCC_AHB4ENR_GPIOBEN;
    (void)RCC->AHB4ENR;
    GPIOB->MODER = (GPIOB->MODER & ~GPIO_MODER_MODE0) | GPIO_MODER_MODE0_0;
}

void led_toggle(void)
{
    GPIOB->ODR ^= GPIO_ODR_OD0;
}

void board_init(void)
{
    const int failed = clock_init();

    led_init();
    if (failed) {
        /* Say so and stop: a program's times and its link clock would not be the ones it
           names. The HSI is the clock, and its buses are set for the console; after a
           step 6 the clock is not known, and the console is opened for the PLL's with
           the buses as step 5 left them. */
        if (failed != 6) {
            hsi_buses();
        }
        console_init(failed == 6 ? APB_HZ : HSI_APB_HZ);
        for (;;) {
            console_puts("CLOCK_FAILED ");
            console_hex((uint32_t)failed);
            console_puts("\n");
            led_toggle();
            for (volatile uint32_t i = 0; i < 20000000u; i++) {
            }
        }
    }
    SystemCoreClock = CORE_HZ;      /* a kernel's tick is counted from it */
    console_init(APB_HZ);
    timebase_init();
    ospi_init(LINK_QUAD);
}
