ROOT_DIR := $(abspath ../../..)
RISCV ?= $(ROOT_DIR)/.conda-env/riscv-tools
CC := $(RISCV)/bin/riscv64-unknown-elf-gcc
OBJCOPY := $(RISCV)/bin/riscv64-unknown-elf-objcopy
OBJDUMP := $(RISCV)/bin/riscv64-unknown-elf-objdump
BUILD := $(CURDIR)/build

CFLAGS := -march=rv32imac -mabi=ilp32 -mcmodel=medany -Os -std=gnu11
CFLAGS += -Wall -nostartfiles -nostdlib -fno-common -fno-builtin
CFLAGS += -I$(ROOT_DIR)/fpga/sw/include
LDFLAGS := -static -nostdlib -T $(CURDIR)/linker.lds

.PHONY: all clean
all: $(BUILD)/cnnrom.bin $(BUILD)/cnnrom.dump

$(BUILD)/cnnrom.elf: head.S $(ROOT_DIR)/fpga/sw/src/main.c $(ROOT_DIR)/fpga/sw/src/kprintf.c linker.lds
	mkdir -p $(BUILD)
	$(CC) $(CFLAGS) $(LDFLAGS) head.S \
		$(ROOT_DIR)/fpga/sw/src/main.c $(ROOT_DIR)/fpga/sw/src/kprintf.c -o $@

$(BUILD)/cnnrom.bin: $(BUILD)/cnnrom.elf
	$(OBJCOPY) -O binary --change-addresses=-0x10000 $< $@

$(BUILD)/cnnrom.dump: $(BUILD)/cnnrom.elf
	$(OBJDUMP) -D -S $< > $@

clean:
	rm -rf $(BUILD)
