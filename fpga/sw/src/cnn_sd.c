#include <stdint.h>
#include "platform.h"
#include "common.h"
#include "cnn.h"
#include "cnn_sd.h"

#define CNN_PARAM_MAGIC  0x504e4e43u
#define CNN_SAMPLE_MAGIC 0x534e4e43u
#define SD_SECTOR_BYTES  512u

static volatile uint32_t *const spi = (void *)SPI_CTRL_ADDR;
static uint8_t sram_sector_buffer[SD_SECTOR_BYTES];
#define SPI32(offset) (spi[(offset) >> 2])

static uint32_t samples_base_lba;
static uint32_t samples_byte_offset;
static uint32_t samples_total;
static uint32_t samples_index;
static uint32_t samples_crc;
static uint32_t samples_expected_crc;
static uint32_t cached_lba = 0xffffffffu;
static uint32_t legacy_expected_class;
static uint8_t samples_version;

static uint8_t spi_xfer(uint8_t value) {
  int32_t result;
  SPI32(SPI_REG_TXFIFO) = value;
  do {
    result = SPI32(SPI_REG_RXFIFO);
  } while (result < 0);
  return (uint8_t)result;
}

static void sd_end_command(void) {
  SPI32(SPI_REG_CSMODE) = SPI_CSMODE_OFF;
  spi_xfer(0xff);
  SPI32(SPI_REG_CSMODE) = SPI_CSMODE_AUTO;
}

static int sd_read_sector(uint32_t lba, uint8_t *destination) {
  uint32_t timeout;
  uint16_t crc = 0;
  uint16_t expected_crc;
  uint8_t response;

  SPI32(SPI_REG_SCKDIV) = 10;
  SPI32(SPI_REG_CSMODE) = SPI_CSMODE_OFF;
  spi_xfer(0xff);
  SPI32(SPI_REG_CSMODE) = SPI_CSMODE_HOLD;
  spi_xfer(0x51);
  spi_xfer((uint8_t)(lba >> 24));
  spi_xfer((uint8_t)(lba >> 16));
  spi_xfer((uint8_t)(lba >> 8));
  spi_xfer((uint8_t)lba);
  spi_xfer(0x01);

  timeout = 10000;
  do {
    response = spi_xfer(0xff);
  } while ((response & 0x80) && --timeout);
  if (!timeout || response != 0x00) {
    sd_end_command();
    return -1;
  }

  timeout = 100000;
  do {
    response = spi_xfer(0xff);
  } while (response == 0xff && --timeout);
  if (!timeout || response != 0xfe) {
    sd_end_command();
    return -2;
  }

  for (uint32_t i = 0; i < SD_SECTOR_BYTES; ++i) {
    uint8_t data = spi_xfer(0xff);
    destination[i] = data;
    crc = (uint16_t)((crc >> 8) | (crc << 8));
    crc ^= data;
    crc ^= (uint8_t)(crc >> 4) & 0x0f;
    crc ^= (uint16_t)(crc << 12);
    crc ^= (uint16_t)((crc & 0xff) << 5);
  }
  expected_crc = (uint16_t)spi_xfer(0xff) << 8;
  expected_crc |= spi_xfer(0xff);
  sd_end_command();
  return crc == expected_crc ? 0 : -3;
}

static uint32_t get_le32(const uint8_t *data) {
  return (uint32_t)data[0] | ((uint32_t)data[1] << 8) |
         ((uint32_t)data[2] << 16) | ((uint32_t)data[3] << 24);
}

static int is_gpt_header(const uint8_t *data) {
  static const uint8_t signature[8] = {'E', 'F', 'I', ' ', 'P', 'A', 'R', 'T'};
  for (unsigned i = 0; i < 8; ++i)
    if (data[i] != signature[i]) return 0;
  return 1;
}

static uint32_t crc32_byte(uint32_t crc, uint8_t data) {
  crc ^= data;
  for (unsigned bit = 0; bit < 8; ++bit)
    crc = (crc >> 1) ^ (0xedb88320u & (0u - (crc & 1u)));
  return crc;
}

static int sample_stream_byte(uint8_t *data) {
  uint32_t lba = samples_base_lba + samples_byte_offset / SD_SECTOR_BYTES;
  uint32_t offset = samples_byte_offset % SD_SECTOR_BYTES;
  if (cached_lba != lba) {
    int rc = sd_read_sector(lba, sram_sector_buffer);
    if (rc) return rc;
    cached_lba = lba;
  }
  *data = sram_sector_buffer[offset];
  samples_crc = crc32_byte(samples_crc, *data);
  ++samples_byte_offset;
  return 0;
}

static int load_parameters(uint32_t base_lba) {
  uint32_t crc = 0xffffffffu;
  uint32_t word = 0;
  unsigned word_bytes = 0;
  unsigned weight_index = 0;

  for (uint32_t sector = 0; sector < 4; ++sector) {
    int rc = sd_read_sector(base_lba + sector, sram_sector_buffer);
    if (rc) return -10 + rc;
    if (sector == 0) {
      if (get_le32(sram_sector_buffer) != CNN_PARAM_MAGIC ||
          get_le32(sram_sector_buffer + 4) != 1 ||
          get_le32(sram_sector_buffer + 8) != 458 ||
          get_le32(sram_sector_buffer + 12) != 20 ||
          get_le32(sram_sector_buffer + 16) != 458u * 4u)
        return -20;
    }
    for (unsigned offset = sector ? 0 : 32; offset < SD_SECTOR_BYTES; ++offset) {
      if (weight_index == 458) break;
      uint8_t data = sram_sector_buffer[offset];
      crc = crc32_byte(crc, data);
      word |= (uint32_t)data << (8 * word_bytes++);
      if (word_bytes == 4) {
        cnn_write(CNN_REG_WEIGHT, word);
        word = 0;
        word_bytes = 0;
        ++weight_index;
      }
    }
  }
  crc ^= 0xffffffffu;
  if (weight_index != 458) return -21;
  if (sd_read_sector(base_lba, sram_sector_buffer)) return -22;
  if (crc != get_le32(sram_sector_buffer + 20)) return -23;
  return 0;
}

int cnn_sd_begin(uint32_t *sample_count) {
  uint32_t parameter_lba;
  uint32_t sample_lba;
  uint32_t version;
  int rc = sd_read_sector(0, sram_sector_buffer);
  if (rc) return -50 + rc;
  if (sram_sector_buffer[510] != 0x55 || sram_sector_buffer[511] != 0xaa)
    return -60;

  parameter_lba = get_le32(sram_sector_buffer + 446 + 16 + 8);
  sample_lba = get_le32(sram_sector_buffer + 446 + 32 + 8);

  if ((!parameter_lba || !sample_lba) && sram_sector_buffer[446 + 4] == 0xee) {
    uint32_t entries_lba;
    if (sd_read_sector(1, sram_sector_buffer)) return -62;
    if (!is_gpt_header(sram_sector_buffer) || get_le32(sram_sector_buffer + 76) != 0 ||
        get_le32(sram_sector_buffer + 84) != 128)
      return -63;
    entries_lba = get_le32(sram_sector_buffer + 72);
    if (sd_read_sector(entries_lba, sram_sector_buffer)) return -64;
    if (get_le32(sram_sector_buffer + 128 + 36) != 0 ||
        get_le32(sram_sector_buffer + 256 + 36) != 0)
      return -65;
    parameter_lba = get_le32(sram_sector_buffer + 128 + 32);
    sample_lba = get_le32(sram_sector_buffer + 256 + 32);
  }
  if (!parameter_lba || !sample_lba) return -61;

  cnn_write(CNN_REG_COMMAND, CNN_CMD_CLEAR);
  rc = load_parameters(parameter_lba);
  if (rc) return rc;

  rc = sd_read_sector(sample_lba, sram_sector_buffer);
  if (rc) return -70 + rc;
  if (get_le32(sram_sector_buffer) != CNN_SAMPLE_MAGIC) return -74;
  version = get_le32(sram_sector_buffer + 4);
  if (version == 1) {
    if (get_le32(sram_sector_buffer + 8) != 1 ||
        get_le32(sram_sector_buffer + 12) != 200 ||
        get_le32(sram_sector_buffer + 24) != 200)
      return -75;
    samples_total = 1;
    legacy_expected_class = get_le32(sram_sector_buffer + 16);
  } else if (version == 2) {
    samples_total = get_le32(sram_sector_buffer + 8);
    if (!samples_total || get_le32(sram_sector_buffer + 12) != 200 ||
        get_le32(sram_sector_buffer + 16) != 6 ||
        get_le32(sram_sector_buffer + 20) != 204 ||
        get_le32(sram_sector_buffer + 24) != samples_total * 204u)
      return -76;
  } else {
    return -77;
  }

  samples_version = (uint8_t)version;
  samples_expected_crc = get_le32(sram_sector_buffer + 28);
  samples_base_lba = sample_lba;
  samples_byte_offset = 32;
  samples_index = 0;
  samples_crc = 0xffffffffu;
  cached_lba = sample_lba;
  *sample_count = samples_total;
  return 0;
}

int cnn_sd_next_sample(uint32_t *expected_class) {
  uint8_t data;
  uint32_t label = 0;
  int rc;
  if (samples_index >= samples_total) return -80;

  cnn_write(CNN_REG_COMMAND, CNN_CMD_CLEAR_SAMPLE);
  if (samples_version == 2) {
    for (unsigned byte = 0; byte < 4; ++byte) {
      rc = sample_stream_byte(&data);
      if (rc) return -81 + rc;
      label |= (uint32_t)data << (8 * byte);
    }
    if (label >= 6) return -85;
    *expected_class = label;
  } else {
    *expected_class = legacy_expected_class;
  }

  for (unsigned i = 0; i < 200; ++i) {
    rc = sample_stream_byte(&data);
    if (rc) return -86 + rc;
    cnn_write(CNN_REG_SAMPLE, data);
  }
  ++samples_index;
  return 0;
}

int cnn_sd_finish(void) {
  if (samples_index != samples_total) return -90;
  return (samples_crc ^ 0xffffffffu) == samples_expected_crc ? 0 : -91;
}
