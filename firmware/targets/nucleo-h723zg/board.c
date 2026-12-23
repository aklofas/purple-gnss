/*
 * The NUCLEO-H723ZG as the programs see it. The microcontroller stays on the 64 MHz HSI it
 * boots with, every bus and timer clock at that rate. Console on USART3 (PD8 TX, PD9 RX),
 * the ST-LINK's virtual COM port, 115200 8N1; LD1 (green) on PB0; time from TIM2.
 */
#include "stm32h7xx.h"
#include "board.h"
#include "ospi.h"

#define CLOCK_HZ 64000000u

static uint8_t frame_[LINK_FRAME_BYTES];

const struct link_transport board_transport = {
    .start = ospi_start,
    .finish = ospi_finish,
    .now = board_now,
    .ticks_per_ms = CLOCK_HZ / 1000u,
};

uint8_t *board_frame(void)
{
    return frame_;
}

int board_link_rated(void)
{
    return OSPI_KERNEL_MHZ <= 25u * (OSPI_PRESCALER + 1u);
}

/* ---- time: TIM2, 32 bits, free-running at the timer clock ---- */

static void time_init(void)
{
    RCC->APB1LENR |= RCC_APB1LENR_TIM2EN;
    (void)RCC->APB1LENR;
    TIM2->PSC = 0;
    TIM2->ARR = 0xFFFFFFFFu;
    TIM2->EGR = TIM_EGR_UG;
    TIM2->CR1 = TIM_CR1_CEN;
}

link_ticks board_now(void)
{
    return TIM2->CNT;
}

void board_delay_ms(uint32_t ms)
{
    SysTick->LOAD = CLOCK_HZ / 1000u - 1u;
    SysTick->VAL = 0;
    SysTick->CTRL = SysTick_CTRL_CLKSOURCE_Msk | SysTick_CTRL_ENABLE_Msk;
    while (ms--) {
        while (!(SysTick->CTRL & SysTick_CTRL_COUNTFLAG_Msk)) {
        }
    }
    SysTick->CTRL = 0;
}

/* ---- console ---- */

static void console_init(void)
{
    RCC->AHB4ENR |= RCC_AHB4ENR_GPIODEN;
    RCC->APB1LENR |= RCC_APB1LENR_USART3EN;
    (void)RCC->APB1LENR;
    GPIOD->MODER = (GPIOD->MODER & ~(GPIO_MODER_MODE8 | GPIO_MODER_MODE9))
                 | GPIO_MODER_MODE8_1 | GPIO_MODER_MODE9_1;
    GPIOD->AFR[1] = (GPIOD->AFR[1] & ~(GPIO_AFRH_AFSEL8 | GPIO_AFRH_AFSEL9))
                  | (7u << GPIO_AFRH_AFSEL8_Pos) | (7u << GPIO_AFRH_AFSEL9_Pos);
    USART3->BRR = (CLOCK_HZ + 57600u) / 115200u;   /* kernel clock pclk1 */
    USART3->CR1 = USART_CR1_TE | USART_CR1_RE | USART_CR1_UE;
}

void console_putc(char c)
{
    while (!(USART3->ISR & USART_ISR_TXE_TXFNF)) {
    }
    USART3->TDR = (uint8_t)c;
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

void board_options(const char *program)
{
    static const struct { const char *name; uint32_t value; } options[5] = {
        {" QUAD ", LINK_QUAD}, {" PRESCALER ", OSPI_PRESCALER}, {" SSHIFT ", OSPI_SSHIFT},
        {" IOSPEED ", LINK_IO_SPEED}, {" HEADER_ALT ", OSPI_HEADER_ALT},
    };

    console_puts("OPTIONS ");
    console_puts(program);
    for (uint32_t i = 0; i < 5u; i++) {
        console_puts(options[i].name);
        console_hex(options[i].value);
    }
    console_puts("\n");
}

void board_banner(const char *program)
{
    console_puts("\n");
    console_puts(program);
    console_puts(LINK_QUAD ? ": OCTOSPI1 four data lanes, CLK 64 MHz / "
                           : ": OCTOSPI1 single line, CLK 64 MHz / ");
    console_hex(OSPI_PRESCALER + 1u);
    console_puts(OSPI_SSHIFT ? ", sample shift on" : "");
    console_puts(OSPI_HEADER_ALT ? ", count and check byte as alternate bytes\n"
                                 : ", count and check byte in the address\n");
    board_options(program);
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
    console_init();
    led_init();
    time_init();
    ospi_init(LINK_QUAD);
}
