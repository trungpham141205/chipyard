#include <stdint.h>
#include "platform.h"
#include "kprintf.h"
#include "cnn.h"
#ifdef CNN_SD_DATA
#include "cnn_sd.h"
#else
#include "cnn_embedded_data.h"
#endif

#define REG32(p, i) ((p)[(i) >> 2])

extern char _ram;
extern char _firmware_load_end;
extern char _end;

static const char *class_name(uint32_t value) {
  static const char *const names[6] = {
    "Paced", "Atrial premature", "Left bundle branch block",
    "Normal", "Right bundle branch block", "PVC"
  };
  return value < 6 ? names[value] : "Unknown";
}

static int run_cnn(uint32_t *predicted, uint32_t *cycles) {
  uint32_t timeout = 5000000u;
  uint32_t status;
  cnn_write(CNN_REG_COMMAND, CNN_CMD_RUN);
  do {
    status = cnn_read(CNN_REG_STATUS);
  } while (!(status & (CNN_STATUS_DONE | CNN_STATUS_ERROR)) && --timeout);
  if (!timeout) return -1;
  if (status & CNN_STATUS_ERROR) return -2;
  *predicted = cnn_read(CNN_REG_RESULT) & 7u;
  *cycles = cnn_read(CNN_REG_CYCLE_CNT);
  return 0;
}

#ifdef CNN_SD_DATA
static uint32_t confusion[6][6];

static void run_sd_batch(void) {
  uint32_t total_samples;
  uint32_t correct = 0;
  uint32_t total_cycles = 0;
  int rc;

  kprintf("[SD] Reading partition table\r\n");
  kprintf("[WEIGHT] Loading parameters from SD partition 2\r\n");
  rc = cnn_sd_begin(&total_samples);
  if (rc) {
    kprintf("[WEIGHT] FAIL code=%l\r\n", (unsigned long)(-rc));
    return;
  }

  kprintf("[WEIGHT] PASS count=%l\r\n",
          (unsigned long)cnn_read(CNN_REG_WEIGHT_CNT));
  kprintf("[SAMPLE] Header PASS count=%l bytes_per_sample=200\r\n",
          (unsigned long)total_samples);
  for (uint32_t index = 0; index < total_samples; ++index) {
    uint32_t expected;
    uint32_t predicted = 0xffffffffu;
    uint32_t cycles;

    rc = cnn_sd_next_sample(&expected);
    if (rc) {
      kprintf("[SAMPLE] LOAD FAIL index=%l code=%l\r\n",
              (unsigned long)index, (unsigned long)(-rc));
      return;
    }
    if (cnn_read(CNN_REG_SAMPLE_CNT) != 200) {
      kprintf("[SAMPLE] COUNT FAIL index=%l count=%l\r\n",
              (unsigned long)index,
              (unsigned long)cnn_read(CNN_REG_SAMPLE_CNT));
      return;
    }
    rc = run_cnn(&predicted, &cycles);
    if (rc || predicted >= 6) {
      kprintf("[SAMPLE] RUN FAIL index=%l code=%l result=%l\r\n",
              (unsigned long)index, (unsigned long)(-rc),
              (unsigned long)predicted);
      return;
    }
    if (index < 3)
      kprintf("[SAMPLE] CHECK index=%l expected=%l predicted=%l %s cycles=%l\r\n",
              (unsigned long)index, (unsigned long)expected,
              (unsigned long)predicted,
              predicted == expected ? "PASS" : "FAIL",
              (unsigned long)cycles);

    ++confusion[expected][predicted];
    if (predicted == expected) ++correct;
    total_cycles += cycles;
    if (((index + 1) % 100) == 0)
      kprintf("[SAMPLE] Progress=%l/%l correct=%l\r\n",
              (unsigned long)(index + 1), (unsigned long)total_samples,
              (unsigned long)correct);
  }

  rc = cnn_sd_finish();
  if (rc) {
    kprintf("[SAMPLE] CRC32 FAIL code=%l\r\n", (unsigned long)(-rc));
    return;
  }
  kprintf("[SAMPLE] CRC32 PASS checked=%l\r\n",
          (unsigned long)total_samples);

  uint32_t accuracy_x100 = (correct * 10000u) / total_samples;
  kprintf("[SUMMARY] correct=%l total=%l accuracy=%l.",
          (unsigned long)correct, (unsigned long)total_samples,
          (unsigned long)(accuracy_x100 / 100));
  if ((accuracy_x100 % 100) < 10) kputc('0');
  kprintf("%l", (unsigned long)(accuracy_x100 % 100));
  kputc('%');
  kprintf(" total_cnn_cycles=%l\r\n", (unsigned long)total_cycles);

  kprintf("[SUMMARY] confusion rows=expected cols=predicted [0..5]\r\n");
  for (uint32_t row = 0; row < 6; ++row) {
    kprintf("E%l %s:", (unsigned long)row, class_name(row));
    for (uint32_t column = 0; column < 6; ++column)
      kprintf(" %l", (unsigned long)confusion[row][column]);
    kprintf("\r\n");
  }
  kprintf("[SUMMARY] CNN BATCH TEST COMPLETE\r\n");
}
#endif

int main(int hartid, char **argv) {
  (void)hartid;
  (void)argv;
  REG32(uart, UART_REG_TXCTRL) = UART_TXEN;

#ifdef CNN_SD_DATA
  kprintf("\r\n[BOOT] CNN firmware started\r\n");
  kprintf("[BOOT] firmware_bytes=%l sram_used_bytes=%l\r\n",
          (unsigned long)(&_firmware_load_end - &_ram),
          (unsigned long)(&_end - &_ram));
  kprintf("[MEMORY] SD -> 512-byte DTIM SRAM buffer -> CNN MMIO; DDR unused\r\n");
  run_sd_batch();
#else
  uint32_t predicted;
  uint32_t cycles;
  kprintf("\r\nCNN Chipyard demo: embedded-memory case\r\n");
  cnn_write(CNN_REG_COMMAND, CNN_CMD_CLEAR);
  for (uint32_t i = 0; i < CNN_WEIGHT_COUNT; ++i)
    cnn_write(CNN_REG_WEIGHT, cnn_weights[i]);
  for (uint32_t i = 0; i < CNN_SAMPLE_COUNT; ++i)
    cnn_write(CNN_REG_SAMPLE, cnn_sample[i]);
  kprintf("Loaded weights=%l samples=%l\r\n",
          (unsigned long)cnn_read(CNN_REG_WEIGHT_CNT),
          (unsigned long)cnn_read(CNN_REG_SAMPLE_CNT));
  int rc = run_cnn(&predicted, &cycles);
  if (rc) {
    kprintf("CNN ERROR code=%l\r\n", (unsigned long)(-rc));
  } else {
    kprintf("CNN RESULT class=%l (%s), expected=%l (%s), cycles=%l\r\n",
            (unsigned long)predicted, class_name(predicted),
            (unsigned long)CNN_EXPECTED_CLASS, class_name(CNN_EXPECTED_CLASS),
            (unsigned long)cycles);
    kprintf("CNN TEST %s\r\n",
            predicted == CNN_EXPECTED_CLASS ? "PASS" : "FAIL");
  }
#endif

  while (1) { }
  return 0;
}
