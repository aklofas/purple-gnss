/*
 * OCTOSPI1 in indirect mode: PB2 CLK, PG6 NCS, PD11 IO0, PD12 IO1 and, with four lanes,
 * PE2 IO2 and PD13 IO3. The bytes are moved by this loop, a FIFO word at a time, or by
 * channel 0 of the MDMA, four bytes at each request of the FIFO; every wait ends at the
 * frame's deadline, where the frame is aborted.
 */
#include "stm32h7xx.h"
#include "board.h"
#include "ospi.h"

#define IO_SPEED(pos) ((uint32_t)LINK_IO_SPEED << (pos))
/* Each option fills a register field whole: a larger value would be cut there, or reach
   the field beside it. */
_Static_assert(OSPI_PRESCALER <= 255u, "OSPI_PRESCALER is the divider less one in eight bits");
_Static_assert(LINK_IO_SPEED >= 0 && LINK_IO_SPEED <= 3, "LINK_IO_SPEED is a GPIO speed setting, 0 to 3");

void ospi_init(int quad)
{
    RCC->AHB4ENR |= RCC_AHB4ENR_GPIOBEN | RCC_AHB4ENR_GPIODEN | RCC_AHB4ENR_GPIOGEN;
#if BOARD_CLOCK_PLL
    /* the kernel clock from PLL2's R output, chosen before the peripheral is clocked */
    RCC->D1CCIPR = (RCC->D1CCIPR & ~RCC_D1CCIPR_OCTOSPISEL) | RCC_D1CCIPR_OCTOSPISEL_1;
#endif
    RCC->AHB3ENR |= RCC_AHB3ENR_OSPI1EN | RCC_AHB3ENR_IOMNGREN;
    (void)RCC->AHB3ENR;

    /* PB2 CLK AF9, PD11 IO0 AF9, PD12 IO1 AF9, PG6 NCS AF10; CLK and NCS at very high
       speed, the data lanes at LINK_IO_SPEED; no pulls (the FPGA pulls SCK and the data
       lanes down and CS up). */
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

    if (quad) {
        /* PE2 IO2 AF9 (CN10-25), PD13 IO3 AF9 (CN10-19): only taken over in a quad build, so
           a single-lane build runs with those two wires absent. */
        RCC->AHB4ENR |= RCC_AHB4ENR_GPIOEEN;
        (void)RCC->AHB4ENR;
        GPIOE->MODER = (GPIOE->MODER & ~GPIO_MODER_MODE2) | GPIO_MODER_MODE2_1;
        GPIOE->OSPEEDR = (GPIOE->OSPEEDR & ~GPIO_OSPEEDR_OSPEED2) | IO_SPEED(GPIO_OSPEEDR_OSPEED2_Pos);
        GPIOE->AFR[0] = (GPIOE->AFR[0] & ~GPIO_AFRL_AFSEL2) | (9u << GPIO_AFRL_AFSEL2_Pos);
        GPIOD->MODER = (GPIOD->MODER & ~GPIO_MODER_MODE13) | GPIO_MODER_MODE13_1;
        GPIOD->OSPEEDR = (GPIOD->OSPEEDR & ~GPIO_OSPEEDR_OSPEED13) | IO_SPEED(GPIO_OSPEEDR_OSPEED13_Pos);
        GPIOD->AFR[1] = (GPIOD->AFR[1] & ~GPIO_AFRH_AFSEL13) | (9u << GPIO_AFRH_AFSEL13_Pos);
    }

    /* I/O manager: port 1 carries OCTOSPI1's clock, chip select and IO[3:0]. */
    OCTOSPIM->PCR[0] = OCTOSPIM_PCR_CLKEN | OCTOSPIM_PCR_NCSEN | OCTOSPIM_PCR_IOLEN;
    OCTOSPIM->PCR[1] = 0;

    OCTOSPI1->CR = 0;
    /* Clock idle low (mode 0), delay block bypassed, 8 CLK of NCS high between commands (the
       slave wants five fabric clocks, 143 ns at the slowest: 250 ns at 32 MHz, 320 ns at
       25 MHz), device size 2^32 so the byte-based address check does not bind on a word
       index. One case is left: the address and the data length together past 2^32,
       which a frame's last header bytes as the low half of the address can reach from
       register 0xFFFF; ospi_finish refuses it. */
    OCTOSPI1->DCR1 = (31u << OCTOSPI_DCR1_DEVSIZE_Pos) | (7u << OCTOSPI_DCR1_CSHT_Pos)
                   | OCTOSPI_DCR1_DLYBYP;
    OCTOSPI1->DCR2 = (uint32_t)OSPI_PRESCALER << OCTOSPI_DCR2_PRESCALER_Pos;
    OCTOSPI1->TCR = 0;                          /* dummy cycles and sample shift set per command */
#if OSPI_MOVER_DMA
    /* The FIFO asks for the channel where four bytes are free (a write) or wait (a read),
       and at a read's end for what is left. */
    RCC->AHB3ENR |= RCC_AHB3ENR_MDMAEN;
    (void)RCC->AHB3ENR;
    OCTOSPI1->CR = (3u << OCTOSPI_CR_FTHRES_Pos) | OCTOSPI_CR_EN;
    NVIC_SetPriority(MDMA_IRQn, OSPI_IRQ_PRIORITY);
    NVIC_SetPriority(OCTOSPI1_IRQn, OSPI_IRQ_PRIORITY);
    NVIC_EnableIRQ(MDMA_IRQn);
    NVIC_EnableIRQ(OCTOSPI1_IRQn);
#else
    OCTOSPI1->CR = OCTOSPI_CR_EN;               /* FIFO threshold 1 byte */
#endif
}

/* the frame begun last */
static const uint8_t *head_;
static uint8_t *data_;
static uint32_t n_bytes_;
static int write_;
static link_ticks deadline_;

static int expired(void)
{
    return !ospi_ticks_left(deadline_, board_now());
}

#if OSPI_MOVER_DMA
#define CHANNEL_FLAGS (MDMA_CIFCR_CTEIF | MDMA_CIFCR_CCTCIF | MDMA_CIFCR_CBRTIF | MDMA_CIFCR_CBTIF \
                       | MDMA_CIFCR_CLTCIF)

/* how the frame's end is waited for; what the handlers saw */
static void (*wait_)(link_ticks timeout);
static void (*wake_)(void);
static volatile int done_, failed_;

static void end_from_isr(void)
{
    done_ = 1;
    if (wake_) {
        wake_();
    }
}

void MDMA_IRQHandler(void);
void OCTOSPI1_IRQHandler(void);

/* The channel has moved the frame's last byte, or a bus refused it. A read's bytes are
   then all in the buffer; a write's last are still in the FIFO, and the frame ends with
   the peripheral's interrupt, which comes at once when the transfer is complete already. */
void MDMA_IRQHandler(void)
{
    const uint32_t flags = MDMA_Channel0->CISR;

    MDMA_Channel0->CIFCR = CHANNEL_FLAGS;
    if (flags & MDMA_CISR_TEIF) {
        failed_ = 1;
        end_from_isr();
    } else if (flags & MDMA_CISR_CTCIF) {
        OCTOSPI1->CR |= OCTOSPI_CR_TCIE;
    }
}

void OCTOSPI1_IRQHandler(void)
{
    OCTOSPI1->CR &= ~OCTOSPI_CR_TCIE;           /* the flag stays for the frame's end */
    end_from_isr();
}
#endif

void ospi_wait_hook(void (*wait)(link_ticks timeout), void (*wake_from_isr)(void))
{
#if OSPI_MOVER_DMA
    wait_ = wait;
    wake_ = wake_from_isr;
#else
    (void)wait;
    (void)wake_from_isr;
#endif
}

/* Give the frame up: stop the channel, then the peripheral's command sequence, which
   empties its FIFO and lowers BUSY, and leave no flag behind for the next frame. */
static int give_up(void)
{
    deadline_ = board_now() + board_transport.ticks_per_ms;
#if OSPI_MOVER_DMA
    NVIC_DisableIRQ(MDMA_IRQn);
    NVIC_DisableIRQ(OCTOSPI1_IRQn);
    OCTOSPI1->CR &= ~(OCTOSPI_CR_DMAEN | OCTOSPI_CR_TCIE);
    MDMA_Channel0->CCR &= ~MDMA_CCR_EN;         /* the buffer transfer under way is finished */
    while (MDMA_Channel0->CCR & MDMA_CCR_EN) {
        if (expired()) {
            break;
        }
    }
    MDMA_Channel0->CCR = 0;
    MDMA_Channel0->CIFCR = CHANNEL_FLAGS;
#endif
    /* the reference manual asks for a barrier here: what was written to the peripheral
       before is finished when the abort is set */
    __DSB();
    OCTOSPI1->CR |= OCTOSPI_CR_ABORT;
    while (OCTOSPI1->SR & OCTOSPI_SR_BUSY) {
        if (expired()) {
            break;
        }
    }
    OCTOSPI1->FCR = OCTOSPI_FCR_CTEF | OCTOSPI_FCR_CTCF;
#if OSPI_MOVER_DMA
    /* an interrupt raised before the stop is not the next frame's */
    NVIC_ClearPendingIRQ(MDMA_IRQn);
    NVIC_ClearPendingIRQ(OCTOSPI1_IRQn);
    NVIC_EnableIRQ(MDMA_IRQn);
    NVIC_EnableIRQ(OCTOSPI1_IRQn);
#endif
    return LINK_TIMEOUT;
}

#if OSPI_MOVER_DMA
/* The frame's data by the channel: memory to the data register or back, a byte at each
   access, four bytes at each request while four are left. The data must lie in the DTCM,
   as the link's frame buffer does (h723zg.ld): the channel is set to reach it through the
   TCM bus, and what a program keeps in the AXI SRAM is not to be handed to this mover.
   The frame is set up; a write begins with the channel's first bytes, a read with its
   address. */
static int move_by_dma(uint8_t *data, uint32_t n_bytes, uint32_t addr)
{
    MDMA_Channel_TypeDef *const ch = MDMA_Channel0;
    uint32_t primask;

    done_ = failed_ = 0;
    ch->CIFCR = CHANNEL_FLAGS;
    ch->CTCR = (3u << MDMA_CTCR_TLEN_Pos) | (write_ ? MDMA_CTCR_SINC_1 : MDMA_CTCR_DINC_1);
    ch->CBNDTR = n_bytes;
    ch->CSAR = write_ ? (uint32_t)data : (uint32_t)&OCTOSPI1->DR;
    ch->CDAR = write_ ? (uint32_t)&OCTOSPI1->DR : (uint32_t)data;
    ch->CBRUR = 0;
    ch->CLAR = 0;
    ch->CMAR = 0;
    /* request 22 is OCTOSPI1's FIFO threshold */
    ch->CTBR = (22u << MDMA_CTBR_TSEL_Pos) | (write_ ? MDMA_CTBR_SBUS : MDMA_CTBR_DBUS);
    ch->CCR = MDMA_CCR_CTCIE | MDMA_CCR_TEIE;
    if (!write_) {
        /* As seen on the board, and not from the manual: the channel's request is the
           FIFO's threshold flag itself, whatever DMAEN says, and in write mode an empty
           FIFO raises it. A channel enabled then moves at once, which is how a write
           begins. A read is put in read mode first, where the flag is down until data has
           come, or the channel would take the read's first bytes from a FIFO that has
           none. */
        OCTOSPI1->CR |= OCTOSPI_CR_FMODE_0;     /* indirect read */
        while (OCTOSPI1->SR & OCTOSPI_SR_FTF) {
            if (expired()) {
                return give_up();
            }
        }
    }
    ch->CCR |= MDMA_CCR_EN;
    if (!write_) {
        OCTOSPI1->AR = addr;                    /* rewriting AR starts the transfer */
    }
    /* A short write is all in the FIFO a few cycles from here (seen on the board), and
       the channel's handler then sets a bit of this register: the update below must not
       write an old value over it, or the frame's end never comes. */
    primask = __get_PRIMASK();
    __disable_irq();
    OCTOSPI1->CR |= OCTOSPI_CR_DMAEN;
    __set_PRIMASK(primask);
    while (!done_) {
        const link_ticks left = ospi_ticks_left(deadline_, board_now());

        if (!left) {
            return give_up();
        }
        if (wait_) {
            wait_(left);
        }
    }
    OCTOSPI1->CR &= ~OCTOSPI_CR_DMAEN;          /* the channel is at rest */
    /* complete, and without the peripheral's error flag */
    if (failed_ || (OCTOSPI1->SR & (OCTOSPI_SR_TCF | OCTOSPI_SR_TEF)) != OCTOSPI_SR_TCF) {
        return give_up();
    }
    OCTOSPI1->FCR = OCTOSPI_FCR_CTCF;
    return LINK_OK;
}
#endif

void ospi_start(const uint8_t head[5], uint8_t *data, uint32_t n_bytes, int write)
{
    head_ = head;
    data_ = data;
    n_bytes_ = n_bytes;
    write_ = write;
}

/* One frame: the five header bytes on one line (the command as the instruction, the rest
   as the address, or as address and alternate bytes), then the data on one line or, with
   the command's quad bit, on four; 8 dummy cycles before read data. The data is the frame's
   words with what closes it: DLR counts the CRC-16 and a read's closing byte with them.
   The frame runs here, from its first clock to its last. */
int ospi_finish(link_ticks timeout)
{
    const uint8_t *head = head_;
    uint8_t *data = data_;
    uint32_t n_bytes = n_bytes_;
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

    if (!ospi_frame_fits(addr, n_bytes)) {
        return LINK_BAD_ARG;                    /* the peripheral would raise its error flag */
    }
    deadline_ = board_now() + timeout;
    while (OCTOSPI1->SR & OCTOSPI_SR_BUSY) {
        if (expired()) {
            return give_up();
        }
    }
    OCTOSPI1->FCR = OCTOSPI_FCR_CTEF | OCTOSPI_FCR_CTCF;
    OCTOSPI1->CR &= ~OCTOSPI_CR_FMODE;          /* indirect write while configuring */
    OCTOSPI1->TCR = ((write_ ? 0u : 8u) << OCTOSPI_TCR_DCYC_Pos)
                  | (OSPI_SSHIFT ? OCTOSPI_TCR_SSHIFT : 0u);
    OCTOSPI1->DLR = n_bytes - 1u;
    OCTOSPI1->CCR = OCTOSPI_CCR_IMODE_0 | header | dmode;     /* 8-bit instruction, one line */
#if OSPI_HEADER_ALT
    OCTOSPI1->ABR = ((uint32_t)head[3] << 8) | head[4];
#endif
    OCTOSPI1->IR = head[0];
    OCTOSPI1->AR = addr;
#if OSPI_MOVER_DMA
    return move_by_dma(data, n_bytes, addr);
#else
    if (write_) {
        uint32_t i = 0;

        /* Four bytes at a time while four are left, so that the FIFO stays ahead of the
           lanes. Fed a byte at a time, the loop runs about as fast as four lanes at 16 or
           21.3 MHz empty the FIFO, a byte arrives just as it is wanted, and at some of those
           byte boundaries the slave gets one clock edge too many (seen on a bench of
           jumper wires). */
        for (; i + 4u <= n_bytes; i += 4u) {
            while (((OCTOSPI1->SR & OCTOSPI_SR_FLEVEL) >> OCTOSPI_SR_FLEVEL_Pos) > 28u) {
                if (expired()) {
                    return give_up();
                }
            }
            OCTOSPI1->DR = (uint32_t)data[i] | ((uint32_t)data[i + 1u] << 8)
                         | ((uint32_t)data[i + 2u] << 16) | ((uint32_t)data[i + 3u] << 24);
        }
        for (; i < n_bytes; i++) {
            while (!(OCTOSPI1->SR & OCTOSPI_SR_FTF)) {
                if (expired()) {
                    return give_up();
                }
            }
            *(volatile uint8_t *)&OCTOSPI1->DR = data[i];
        }
    } else {
        OCTOSPI1->CR |= OCTOSPI_CR_FMODE_0;     /* indirect read */
        OCTOSPI1->AR = addr;                    /* rewriting AR starts the transfer */
        for (uint32_t i = 0; i < n_bytes; i++) {
            while (!(OCTOSPI1->SR & (OCTOSPI_SR_FTF | OCTOSPI_SR_TCF))) {
                if (expired()) {
                    return give_up();
                }
            }
            data[i] = *(volatile uint8_t *)&OCTOSPI1->DR;
        }
    }
    while (!(OCTOSPI1->SR & OCTOSPI_SR_TCF)) {
        if (expired()) {
            return give_up();
        }
    }
    if (OCTOSPI1->SR & OCTOSPI_SR_TEF) {
        return give_up();
    }
    OCTOSPI1->FCR = OCTOSPI_FCR_CTCF;
    return LINK_OK;
#endif
}
