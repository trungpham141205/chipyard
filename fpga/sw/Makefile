ROOT_DIR := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))

INCLUDEDIR = $(ROOT_DIR)include
SRCDIR = $(ROOT_DIR)src
OBJDIR = $(ROOT_DIR)obj
BINDIR = $(ROOT_DIR)build
LINKDIR = $(ROOT_DIR)linker

CC=$(RISCV)/bin/riscv64-unknown-elf-gcc
OBJCOPY=$(RISCV)/bin/riscv64-unknown-elf-objcopy
OBJDUMP=$(RISCV)/bin/riscv64-unknown-elf-objdump
CFLAGS=-march=rv32imac -mcmodel=medany -O0 -std=gnu11 -Wall -nostartfiles
CFLAGS+= -fno-common -g -mabi=ilp32
CFLAGS+= -DCNN_SD_DATA
CFLAGS+= -I $(ROOT_DIR)include
LFLAGS=-static -L $(ROOT_DIR)linker -T main.lds

default : elf bin dump

CSOURCES = $(wildcard $(SRCDIR)/*.c)
SSOURCES = $(wildcard $(SRCDIR)/*.S)

COBJECTS = $(patsubst $(SRCDIR)/%.c, $(OBJDIR)/%.o, $(CSOURCES))
SOBJECTS = $(patsubst $(SRCDIR)/%.S, $(OBJDIR)/%.o, $(SSOURCES))

$(OBJDIR)/%.o: $(SRCDIR)/%.c
	mkdir -p $(OBJDIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJDIR)/%.o: $(SRCDIR)/%.S
	mkdir -p $(OBJDIR)
	$(CC) $(CFLAGS) -c $< -o $@

elf := $(BINDIR)/main.elf
$(elf): $(SOBJECTS) $(COBJECTS) 
	mkdir -p $(BINDIR)
	$(CC) $(CFLAGS) $(LFLAGS) $^ -o $@
	rm -rf $(OBJDIR)

.PHONY: elf
elf: $(elf)

bin := $(BINDIR)/main.bin
$(bin): $(elf)
	mkdir -p $(BINDIR)
	$(OBJCOPY) -O binary $< $@

.PHONY: bin
bin: $(bin)

sd_image := $(BINDIR)/main.sd.img
$(sd_image): $(bin)
	@test $$(stat -c%s $<) -le 8192 || \
		(echo "ERROR: $< is larger than the 8 KiB SD boot window"; exit 1)
	cp $< $@
	truncate -s 8192 $@

.PHONY: sd-image
sd-image: $(sd_image)

dump := $(BINDIR)/main.dump
$(dump): $(elf)
	$(OBJDUMP) -D -S $< > $@

.PHONY: dump
dump: $(dump)

.PHONY: clean
clean::
	rm -rf $(BINDIR)
