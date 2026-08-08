#ifndef CNN_H
#define CNN_H

#include <stdint.h>

#define CNN_CTRL_ADDR       0x64003000u
#define CNN_REG_COMMAND     0x00u
#define CNN_REG_STATUS      0x04u
#define CNN_REG_WEIGHT      0x08u
#define CNN_REG_SAMPLE      0x0cu
#define CNN_REG_RESULT      0x10u
#define CNN_REG_WEIGHT_CNT  0x14u
#define CNN_REG_SAMPLE_CNT  0x18u
#define CNN_REG_CYCLE_CNT   0x1cu

#define CNN_CMD_CLEAR       0x1u
#define CNN_CMD_RUN         0x2u
#define CNN_CMD_CLEAR_SAMPLE 0x4u

#define CNN_STATUS_BUSY     (1u << 0)
#define CNN_STATUS_DONE     (1u << 1)
#define CNN_STATUS_ERROR    (1u << 3)

static inline void cnn_write(uint32_t offset, uint32_t value) {
  *(volatile uint32_t *)(CNN_CTRL_ADDR + offset) = value;
}

static inline uint32_t cnn_read(uint32_t offset) {
  return *(volatile uint32_t *)(CNN_CTRL_ADDR + offset);
}

#endif
