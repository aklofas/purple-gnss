#include "stm32h7xx.h"
#include "timebase.h"

static volatile link_ticks captured_;
static volatile int have_, by_irq_;
static void (*rise_)(void);

void timebase_init(void)
{
    RCC->AHB4ENR |= RCC_AHB4ENR_GPIOAEN;
    RCC->APB1LENR |= RCC_APB1LENR_TIM2EN;
    (void)RCC->APB1LENR;
    /* PA0 as TIM2 channel 1 (AF1), pulled down: the FPGA's driver overrides the pull,
       and a line that is not wired reads low and has no edges */
    GPIOA->PUPDR = (GPIOA->PUPDR & ~GPIO_PUPDR_PUPD0) | GPIO_PUPDR_PUPD0_1;
    GPIOA->MODER = (GPIOA->MODER & ~GPIO_MODER_MODE0) | GPIO_MODER_MODE0_1;
    GPIOA->AFR[0] = (GPIOA->AFR[0] & ~GPIO_AFRL_AFSEL0) | (1u << GPIO_AFRL_AFSEL0_Pos);

    TIM2->PSC = 0;
    TIM2->ARR = 0xFFFFFFFFu;
    TIM2->CCMR1 = TIM_CCMR1_CC1S_0;             /* channel 1 is an input on TI1, unfiltered */
    TIM2->CCER = TIM_CCER_CC1E;                 /* capture on the rising edge */
    TIM2->EGR = TIM_EGR_UG;
    TIM2->SR = 0;
    TIM2->CR1 = TIM_CR1_CEN;
}

link_ticks timebase_now(void)
{
    return TIM2->CNT;
}

int timebase_irq_level(void)
{
    return (GPIOA->IDR & GPIO_IDR_ID0) != 0u;
}

int timebase_capture(link_ticks *t)
{
    if (by_irq_) {
        int have;

        /* the handler's pair, taken with the handler held off */
        TIM2->DIER &= ~TIM_DIER_CC1IE;
        have = have_;
        *t = captured_;
        have_ = 0;
        TIM2->DIER |= TIM_DIER_CC1IE;
        return have;
    }
    if (!(TIM2->SR & TIM_SR_CC1IF)) {
        return 0;
    }
    *t = TIM2->CCR1;                            /* the newest edge; reading it clears the flag */
    return 1;
}

void timebase_capture_irq(void (*rise_from_isr)(void))
{
    TIM2->DIER &= ~TIM_DIER_CC1IE;
    rise_ = rise_from_isr;
    by_irq_ = rise_from_isr != 0;
    have_ = 0;
    if (by_irq_) {
        NVIC_SetPriority(TIM2_IRQn, TIMEBASE_CAPTURE_PRIORITY);
        NVIC_EnableIRQ(TIM2_IRQn);
        TIM2->DIER |= TIM_DIER_CC1IE;
    } else {
        NVIC_DisableIRQ(TIM2_IRQn);
    }
}

void TIM2_IRQHandler(void);

void TIM2_IRQHandler(void)
{
    if (TIM2->SR & TIM_SR_CC1IF) {
        captured_ = TIM2->CCR1;
        have_ = 1;
        rise_();
    }
}

void timebase_event_edges(int on)
{
    RCC->AHB4ENR |= RCC_AHB4ENR_GPIOEEN;
    RCC->APB2ENR |= RCC_APB2ENR_TIM1EN;
    (void)RCC->APB2ENR;
    if (!on) {
        TIM1->CR1 = 0;
        TIM1->BDTR = 0;
        return;
    }
    /* PE10 as TIM1 channel 2's complementary output (AF1) */
    GPIOE->MODER = (GPIOE->MODER & ~GPIO_MODER_MODE10) | GPIO_MODER_MODE10_1;
    GPIOE->AFR[1] = (GPIOE->AFR[1] & ~GPIO_AFRH_AFSEL10) | (1u << GPIO_AFRH_AFSEL10_Pos);

    /* 16 bits: the edge period as 500 counts of the prescaler times the reload, which
       divides both timer clocks without a remainder; the output rises once a period,
       where the counter passes the compare value */
    TIM1->PSC = 499;
    TIM1->ARR = TIMEBASE_EDGE_TICKS / 500u - 1u;
    TIM1->CCR2 = TIMEBASE_EDGE_TICKS / 1000u;
    TIM1->CCMR1 = (6u << TIM_CCMR1_OC2M_Pos) | TIM_CCMR1_OC2PE;    /* PWM mode 1 */
    TIM1->CCER = TIM_CCER_CC2NE;
    TIM1->BDTR = TIM_BDTR_MOE;
    TIM1->EGR = TIM_EGR_UG;
    TIM1->CR1 = TIM_CR1_CEN;
}
