/* Register map of the FPGA receiver core: addresses, offsets, masks and values.
   Written by tools/gen_regmap.py from the model's map (fpgamodel.regmap), which the
   FPGA's own tests hold to the RTL. Do not edit: change the map and generate again. */
#ifndef FPGA_REGS_H
#define FPGA_REGS_H

#include <stdint.h>

#define FPGA_ID_VALUE                   0x50474E53u
#define FPGA_VERSION_BASE               0x00000500u
#define FPGA_VERSION_LATCH              0x00010000u
#define FPGA_VERSION_START_SAMPLE       0x00020000u
#define FPGA_VERSION_QUAD_LINK          0x00040000u
#define FPGA_VERSION_EVENT_STAMP        0x00080000u
#define FPGA_VERSION_CHECKED_FRAMES     0x00100000u
#define FPGA_VERSION_ALL                0x001F0500u
#define FPGA_ID                         0x00000000u
#define FPGA_VERSION                    0x00000001u
#define FPGA_CTRL                       0x00000002u
#define FPGA_STATUS                     0x00000003u
#define FPGA_SAMPLE_CNT_LO              0x00000004u
#define FPGA_SAMPLE_CNT_HI              0x00000005u
#define FPGA_DUMP_PENDING               0x00000006u
#define FPGA_MEAS_TRIG                  0x00000008u
#define FPGA_MEAS_PERIOD                0x00000009u
#define FPGA_N_CHANNELS                 0x0000000Au
#define FPGA_PLAYBACK_CTRL              0x0000000Bu
#define FPGA_PLAYBACK_LEN               0x0000000Cu
#define FPGA_PB_DEPTH                   0x0000000Du
#define FPGA_MEAS_SEQ                   0x0000000Eu
#define FPGA_LINK_STATUS                0x0000000Fu
#define FPGA_LINK_STATUS_REJECTED_MASK  0x0000FFFFu
#define FPGA_LINK_STATUS_OVERRUN_SHIFT  0x00000010u
#define FPGA_LINK_STATUS_UNDERRUN_SHIFT 0x00000018u
#define FPGA_CODE_LEN_MAX               0x00000010u
#define FPGA_N_SUMS                     0x00000011u
#define FPGA_CODE_EPOCHS                0x00000012u
#define FPGA_BUILD_ID                   0x00000013u
#define FPGA_N_INPUTS                   0x00000014u
#define FPGA_INPUT_FMT                  0x00000015u
#define FPGA_LINK_STATUS2               0x00000016u
#define FPGA_LINK_STATUS2_LOST_MASK     0x0000FFFFu
#define FPGA_DUMP_ACK                   0x00000040u
#define FPGA_PB_ADDR0                   0x00000100u
#define FPGA_PB_DATA0                   0x00000101u
#define FPGA_PB_ADDR1                   0x00000110u
#define FPGA_PB_DATA1                   0x00000111u
#define FPGA_EVT_CTRL                   0x00000200u
#define FPGA_EVT_SEQ                    0x00000201u
#define FPGA_EVT_SAMPLE_LO              0x00000202u
#define FPGA_EVT_SAMPLE_HI              0x00000203u
#define FPGA_EVT_MISSED                 0x00000204u
#define FPGA_CTRL_ENABLE                0x00000001u
#define FPGA_CTRL_RESET                 0x00000002u
#define FPGA_CTRL_SOURCE_PLAYBACK       0x00000004u
#define FPGA_STATUS_PLL_LOCK            0x00000001u
#define FPGA_STATUS_PB_RUNNING          0x00000002u
#define FPGA_STATUS_PB_DONE             0x00000004u
#define FPGA_EVT_ENABLE                 0x00000001u
#define FPGA_EVT_FALLING                0x00000002u
#define FPGA_CH_BASE                    0x00001000u
#define FPGA_CH_STRIDE                  0x00000100u
#define FPGA_N_SLOTS                    0x00000020u
#define FPGA_CH_CTRL                    0x00000000u
#define FPGA_CH_START_SAMPLE_LO         0x00000001u
#define FPGA_CH_START_SAMPLE_HI         0x00000002u
#define FPGA_CARR_STEP                  0x00000003u
#define FPGA_CODE_STEP                  0x00000004u
#define FPGA_CARR_PHASE                 0x00000005u
#define FPGA_CODE_PHASE_FRAC            0x00000006u
#define FPGA_CODE_CHIP                  0x00000007u
#define FPGA_SPACING_Q                  0x00000008u
#define FPGA_CODE_WR_ADDR               0x00000009u
#define FPGA_CODE_WR_DATA               0x0000000Au
#define FPGA_DUMP_CNT                   0x0000000Bu
#define FPGA_DUMP_MISSED                0x0000000Cu
#define FPGA_CH_INTEG                   0x0000000Du
#define FPGA_CODE_STEP_HI               0x0000000Eu
#define FPGA_DUMP_HEAD                  0x0000000Fu
#define FPGA_IE                         0x00000010u
#define FPGA_QE                         0x00000011u
#define FPGA_IP                         0x00000012u
#define FPGA_QP                         0x00000013u
#define FPGA_IL                         0x00000014u
#define FPGA_QL                         0x00000015u
#define FPGA_IPD                        0x00000016u
#define FPGA_QPD                        0x00000017u
#define FPGA_DUMP_BLOCK_END             0x0000002Fu
#define FPGA_DUMP_BURST                 0x0000000Fu
#define FPGA_DUMP_TAIL_SLOT_SHIFT       0x00000018u
#define FPGA_MEAS_CODE_PHASE_FRAC       0x00000030u
#define FPGA_MEAS_CODE_CHIP             0x00000031u
#define FPGA_MEAS_CARR_PHASE            0x00000032u
#define FPGA_MEAS_DUMP_CNT              0x00000033u
#define FPGA_MEAS_SAMPLE_LO             0x00000034u
#define FPGA_MEAS_SAMPLE_HI             0x00000035u
#define FPGA_MEAS_BURST                 0x00000030u
#define FPGA_MEAS_BURST_WORDS           0x00000006u
#define FPGA_CH_CODE_LEN                0x00000036u
#define FPGA_CH_CODE_LEN_MIN            0x00000004u
#define FPGA_CODE_WR_DATA_CODE          0x00000200u
#define FPGA_CH_CTRL_ENABLE             0x00000001u
#define FPGA_CH_CTRL_INTEG_RESTART      0x00000002u
#define FPGA_CH_CTRL_INPUT_SHIFT        0x00000002u
#define FPGA_CMD_SIGNATURE              0x00000001u
#define FPGA_CMD_SIGNATURE_MASK         0x0000001Fu
#define FPGA_CMD_READ                   0x00000001u
#define FPGA_CMD_WRITE                  0x00000081u
#define FPGA_CMD_INCR                   0x00000040u
#define FPGA_CMD_QUAD                   0x00000020u
#define FPGA_CMD_WRITE_FLAG             0x00000080u
#define FPGA_CMD_INCR_FLAG              0x00000040u
#define FPGA_CMD_QUAD_FLAG              0x00000020u
#define FPGA_CMD_DUMMY_CLOCKS           0x00000008u
#define FPGA_CMD_MAX_WORDS              0x00000100u

/* address of register `off` of channel k */
#define FPGA_CH(k, off) \
    ((uint16_t)(FPGA_CH_BASE + (uint32_t)(k) * FPGA_CH_STRIDE + (off)))
/* address of slot k's acknowledgment word, written with the dump's count */
#define FPGA_DUMP_ACK_ADDR(k) \
    ((uint16_t)(FPGA_DUMP_ACK + (uint32_t)(k)))
/* address of the word index of input i's playback memory */
#define FPGA_PB_ADDR(i) \
    ((uint16_t)(FPGA_PB_ADDR0 + (uint32_t)(i) * (FPGA_PB_ADDR1 - FPGA_PB_ADDR0)))
/* address of the data word of input i's playback memory */
#define FPGA_PB_DATA(i) \
    ((uint16_t)(FPGA_PB_DATA0 + (uint32_t)(i) * (FPGA_PB_DATA1 - FPGA_PB_DATA0)))
/* the CH_CTRL word for an enable bit, a sample input and the integration restart */
#define FPGA_CH_CTRL_WORD(enable, input, restart) \
    ((uint32_t)((enable) ? FPGA_CH_CTRL_ENABLE : 0u) | ((restart) ? FPGA_CH_CTRL_INTEG_RESTART : 0u) \
     | ((uint32_t)(input) << FPGA_CH_CTRL_INPUT_SHIFT))
/* words of a dump burst from DUMP_BURST: DUMP_HEAD, the build's sums, DUMP_TAIL */
#define FPGA_DUMP_BURST_WORDS(n_sums) \
    ((uint32_t)(n_sums) + 2u)
/* the DUMP_TAIL word of slot k at a dump count */
#define FPGA_DUMP_TAIL_WORD(k, count) \
    (((uint32_t)(k) << FPGA_DUMP_TAIL_SLOT_SHIFT) | ((uint32_t)(count) & 0xFFFFu))

#endif
