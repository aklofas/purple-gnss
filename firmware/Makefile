# Firmware for the NUCLEO-H723ZG. Needs arm-none-eabi-gcc and the three third-party trees
# (git submodule update --init), each replaceable by another checkout:
#
#     make CMSIS_CORE=<dir> CMSIS_DEVICE=<dir> FREERTOS_KERNEL=<dir>
#
# CMSIS_CORE holds Include/core_cm7.h, CMSIS_DEVICE holds Include/stm32h7xx.h and
# Source/Templates, FREERTOS_KERNEL holds tasks.c. Every build prints the three it used.
CMSIS_CORE ?= third_party/cmsis-core
CMSIS_DEVICE ?= third_party/cmsis-device-h7
FREERTOS_KERNEL ?= third_party/freertos-kernel
override CMSIS_CORE := $(abspath $(CMSIS_CORE))
override CMSIS_DEVICE := $(abspath $(CMSIS_DEVICE))
override FREERTOS_KERNEL := $(abspath $(FREERTOS_KERNEL))

BUILD ?= build
TARGET = targets/nucleo-h723zg
KERNEL_PORT = ARM_CM7/r0p1

CC = arm-none-eabi-gcc
SIZE = arm-none-eabi-size

# No fused multiply-add: a product and a sum round as the host's do.
ARCH = -mcpu=cortex-m7 -mthumb -mfpu=fpv5-d16 -mfloat-abi=hard
CFLAGS = $(ARCH) -O2 -g -std=c11 -Wall -Wextra -Werror -ffp-contract=off \
         -ffunction-sections -fdata-sections -MMD -MP \
         -DSTM32H723xx -DUSE_PWR_LDO_SUPPLY \
         -I$(CMSIS_CORE)/Include -I$(CMSIS_DEVICE)/Include -I$(TARGET)
KERNEL_CFLAGS = -I$(FREERTOS_KERNEL)/include -I$(FREERTOS_KERNEL)/portable/GCC/$(KERNEL_PORT)
# Without the compiler's start files: their _start would pull in exit and the C library's
# streams. A linker warning fails the build.
LDFLAGS = $(ARCH) -T $(TARGET)/h723zg.ld -nostartfiles --specs=nano.specs \
          -Wl,--gc-sections -Wl,--fatal-warnings

DEVICE_SOURCES = $(CMSIS_DEVICE)/Source/Templates/system_stm32h7xx.c \
                 $(CMSIS_DEVICE)/Source/Templates/gcc/startup_stm32h723xx.s \
                 $(TARGET)/crt.c
KERNEL_SOURCES = $(FREERTOS_KERNEL)/tasks.c $(FREERTOS_KERNEL)/queue.c $(FREERTOS_KERNEL)/list.c \
                 $(FREERTOS_KERNEL)/portable/GCC/$(KERNEL_PORT)/port.c

OPTIONS = $(CMSIS_CORE) $(CMSIS_DEVICE) $(FREERTOS_KERNEL)

all: third-party-check

paths:
	@echo "CMSIS_CORE=$(CMSIS_CORE)"
	@echo "CMSIS_DEVICE=$(CMSIS_DEVICE)"
	@echo "FREERTOS_KERNEL=$(FREERTOS_KERNEL)"

# Rebuild when an option or a path changes.
$(BUILD)/options: FORCE | $(BUILD)/obj
	@echo "$(OPTIONS)" | cmp -s - $@ || echo "$(OPTIONS)" > $@
FORCE:

$(BUILD)/obj:
	mkdir -p $@

# objects(sources): the object files of a list of sources, one directory for all.
objects = $(addprefix $(BUILD)/obj/,$(addsuffix .o,$(basename $(notdir $(1)))))

# compile(source, extra flags): the rule for one object.
define compile
$(call objects,$(1)): $(1) $(BUILD)/options | $(BUILD)/obj paths
	$$(CC) $$(CFLAGS) $(2) -c $$< -o $$@
endef
$(foreach source,$(DEVICE_SOURCES),$(eval $(call compile,$(source),)))
$(foreach source,$(KERNEL_SOURCES) $(TARGET)/kernel_check.c,$(eval $(call compile,$(source),$$(KERNEL_CFLAGS))))

# link(program, sources): the rule for one program.
define link
$(BUILD)/$(1).elf: $(call objects,$(2)) $(TARGET)/h723zg.ld
	$$(CC) $(call objects,$(2)) $$(LDFLAGS) -Wl,-Map=$(BUILD)/$(1).map -o $$@
	$$(SIZE) $$@
endef
$(eval $(call link,kernel_check,$(TARGET)/kernel_check.c $(KERNEL_SOURCES) $(DEVICE_SOURCES)))

# The three third-party trees compile and link together under the firmware's own flags.
third-party-check: $(BUILD)/kernel_check.elf

clean:
	rm -rf $(BUILD)

-include $(wildcard $(BUILD)/obj/*.d)

.PHONY: all paths third-party-check clean FORCE
