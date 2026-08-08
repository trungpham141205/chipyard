#ifndef CNN_SD_H
#define CNN_SD_H

#include <stdint.h>

int cnn_sd_begin(uint32_t *sample_count);

int cnn_sd_next_sample(uint32_t *expected_class);

int cnn_sd_finish(void);

#endif
