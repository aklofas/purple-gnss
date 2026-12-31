# Firmware for the NUCLEO-H723ZG. Needs arm-none-eabi-gcc and the three third-party trees
# (git submodule update --init), each replaceable by another checkout:
#
#     make CMSIS_CORE=<dir> CMSIS_DEVICE=<dir> FREERTOS_KERNEL=<dir>
#
# CMSIS_CORE holds Include/core_cm7.h, CMSIS_DEVICE holds Include/stm32h7xx.h and
# Source/Templates, FREERTOS_KERNEL holds tasks.c. Every build prints the three it used.
#
# The playback programs are built with samples of the recordings: PYRX_CAPTURES names their
# directory, and PYTHON an interpreter that has pyrx and fpgamodel.
CMSIS_CORE ?= third_party/cmsis-core
CMSIS_DEVICE ?= third_party/cmsis-device-h7
FREERTOS_KERNEL ?= third_party/freertos-kernel
override CMSIS_CORE := $(abspath $(CMSIS_CORE))
override CMSIS_DEVICE := $(abspath $(CMSIS_DEVICE))
override FREERTOS_KERNEL := $(abspath $(FREERTOS_KERNEL))

BUILD ?= build
TARGET = targets/nucleo-h723zg
# The kernel's port for the Cortex-M7 that carries the workaround for revision r0p1 of the
# core. The H723's core is r1p2, for which the kernel's read-me recommends the ARM_CM4F
# port and allows this one ("can be used with all core revisions"). Every run on the
# board was with this one, so it stays. Where it raises the kernel's mask it turns every
# interrupt off for three instructions and then on again: the program makes no call of the
# kernel while it holds PRIMASK.
KERNEL_PORT = ARM_CM7/r0p1
PYTHON ?= python3
FLASH_TOOL ?= STM32_Programmer_CLI
export FIRMWARE_BUILD := $(abspath $(BUILD))

# one_of(option, its values, the values in words): stop on a value that is none of them.
one_of = $(if $(and $(filter 1,$(words $($(1)))),$(filter $(2),$($(1)))),,$(error $(1) is $(3), not '$($(1))'))
# counts(option): stop unless the value is a whole number of at least 1, without a sign.
no_digits = $(subst 0,,$(subst 1,,$(subst 2,,$(subst 3,,$(subst 4,,$(subst 5,,$(subst 6,,$(subst 7,,$(subst 8,,$(subst 9,,$(1)))))))))))
counts = $(if $(and $(filter 1,$(words $($(1)))),$(filter-out 0%,$($(1))),$(if $(call no_digits,$($(1))),,1)),,$(error $(1) is $(2), a whole number of at least 1, not '$($(1))'))

# Link options, e.g. make flash-playback QUAD=1 PRESCALER=2 (four data lanes, 64 MHz / 3).
# PRESCALER is the divider less one, a field of eight bits; IOSPEED the lanes' drive speed,
# a field of two.
QUAD ?= 0
$(call one_of,QUAD,0 1,0 or 1)
PRESCALER ?= 14
$(call one_of,PRESCALER,$(shell seq 0 255),0 to 255)
SSHIFT ?= 0
$(call one_of,SSHIFT,0 1,0 or 1)
IOSPEED ?= 1
$(call one_of,IOSPEED,0 1 2 3,0 to 3)
# HEADER_ALT=1 sends the header's count and check byte as two alternate bytes; the default
# sends them as the low half of a 32-bit address (see ospi.h).
HEADER_ALT ?= 0
$(call one_of,HEADER_ALT,0 1,0 or 1)
# The pilot signal of the two-band playback program, l5 or e5a: each has its own data files.
PILOT ?= l5
$(call one_of,PILOT,l5 e5a,l5 or e5a)
# The clock tree: hsi, the 64 MHz the microcontroller boots with, or pll, a 520 MHz core
# with the OCTOSPI on a 200 MHz clock of its own (make flash-service CLOCK=pll QUAD=1
# PRESCALER=7 is a 25 MHz link). See targets/nucleo-h723zg/board.c.
CLOCK ?= hsi
ifeq ($(filter hsi pll,$(CLOCK)),)
$(error CLOCK is hsi or pll, not '$(CLOCK)')
endif
# What moves a frame's bytes: blocking, the processor's loop, or dma, a channel of the MDMA
# while the processor waits for the frame's end (see targets/nucleo-h723zg/ospi.c).
MOVER ?= blocking
ifeq ($(filter blocking dma,$(MOVER)),)
$(error MOVER is blocking or dma, not '$(MOVER)')
endif
# The console's rate in baud. The bench tools open the port at the BAUD of their
# environment, so a rate given there reaches both.
BAUD ?= 115200
$(call counts,BAUD,the console's rate in baud)
# The service program: KERNEL 0 is one loop without a kernel, KERNEL 1 three tasks under
# FreeRTOS, four with OBS=1; PERIOD_SAMPLES is the code period of its slots in samples;
# a run lasts SECONDS; SET_READ=1 reads a measurement set at each strobe and BULK=1 writes
# a playback memory beside the service; STANDIN=0 leaves out the stand-in for a loop's arithmetic. LOOPS=1
# runs the core's tracking loops in the stand-in's place (STANDIN is then 0, and 0 when
# left out), every slot's on an excerpt of
# EXCERPT_DUMPS dumps of a stream of record, kept in flash. OBS=1 runs the core's
# observation chain beside them on a session of record, kept in flash too, with OBS_HZ
# observations a second (1, 2, 5 or 10): it needs LOOPS=1 and SET_READ=1, the strobe then
# comes every hundred code periods as the session's does, and the loops' excerpts are
# shorter by default so that both fit. On the board the chain runs under the kernel:
# OBS=1 with KERNEL=0 is the form the host simulation runs, it builds here, and on the
# board it prints REFUSED KERNEL and serves nothing (the bare loop would wait for the
# console's port between two dumps).
KERNEL ?= 0
ifeq ($(filter 0 1,$(KERNEL)),)
$(error KERNEL is 0 or 1, not '$(KERNEL)')
endif
PERIOD_SAMPLES ?= 37500
SECONDS ?= 60
$(call counts,SECONDS,the run's length in seconds)
SET_READ ?= 0
$(call one_of,SET_READ,0 1,0 or 1)
BULK ?= 0
$(call one_of,BULK,0 1,0 or 1)
STANDIN ?= 1
LOOPS ?= 0
ifeq ($(filter 0 1,$(LOOPS)),)
$(error LOOPS is 0 or 1, not '$(LOOPS)')
endif
ifeq ($(LOOPS) $(origin STANDIN),1 file)
STANDIN = 0
endif
$(call one_of,STANDIN,0 1,0 or 1)
ifeq ($(LOOPS) $(STANDIN),1 1)
$(error with LOOPS=1 the loops run in the stand-in's place: STANDIN is 0, not '1')
endif
OBS ?= 0
ifeq ($(filter 0 1,$(OBS)),)
$(error OBS is 0 or 1, not '$(OBS)')
endif
OBS_HZ ?= 10
ifeq ($(filter 1 2 5 10,$(OBS_HZ)),)
$(error OBS_HZ is 1, 2, 5 or 10, not '$(OBS_HZ)')
endif
ifeq ($(OBS),1)
ifneq ($(LOOPS) $(SET_READ),1 1)
$(error OBS=1 needs LOOPS=1 and SET_READ=1)
endif
endif
EXCERPT_DUMPS ?= 6900
ifeq ($(OBS) $(origin EXCERPT_DUMPS),1 file)
EXCERPT_DUMPS = 1000
endif

CC = arm-none-eabi-gcc
SIZE = arm-none-eabi-size
HOST_CC ?= cc

# No fused multiply-add: a product and a sum round as the host's do.
ARCH = -mcpu=cortex-m7 -mthumb -mfpu=fpv5-d16 -mfloat-abi=hard
CFLAGS = $(ARCH) -O2 -g -std=c11 -Wall -Wextra -Werror -ffp-contract=off \
         -ffunction-sections -fdata-sections -MMD -MP \
         -DSTM32H723xx -DUSE_PWR_LDO_SUPPLY \
         -I$(CMSIS_CORE)/Include -I$(CMSIS_DEVICE)/Include -I$(TARGET) -Ilink -I$(BUILD) \
         -DLINK_QUAD=$(QUAD) -DOSPI_PRESCALER=$(PRESCALER)u -DOSPI_SSHIFT=$(SSHIFT) \
         -DLINK_IO_SPEED=$(IOSPEED) -DOSPI_HEADER_ALT=$(HEADER_ALT) \
         -DBOARD_CLOCK_PLL=$(if $(filter pll,$(CLOCK)),1,0) \
         -DOSPI_MOVER_DMA=$(if $(filter dma,$(MOVER)),1,0) -DCONSOLE_BAUD=$(BAUD)u
SERVICE_CFLAGS = -DSERVICE_SECONDS=$(SECONDS) -DSERVICE_SET_READ=$(SET_READ) \
                 -DSERVICE_BULK=$(BULK) -DSERVICE_STANDIN=$(STANDIN) -DSERVICE_LOOPS=$(LOOPS) \
                 -DSERVICE_OBS=$(OBS) $(SERVICE_STROBE_$(OBS))
# with the chain: a strobe every hundred code periods, its set asked for every 5 ms, so
# that it is in hand within the dumps the chain keeps a slot's state for
SERVICE_STROBE_1 = -DSERVICE_MEAS_SAMPLES=$(PERIOD_SAMPLES)00u -DSERVICE_SET_US=5000u
KERNEL_CFLAGS = -I$(FREERTOS_KERNEL)/include -I$(FREERTOS_KERNEL)/portable/GCC/$(KERNEL_PORT)
# Without the compiler's start files: their _start would pull in exit and the C library's
# streams. A linker warning fails the build, and so does an input section the linker
# script does not name: the linker would place it by its flags, initialized data outside
# what the start code copies.
LDFLAGS = $(ARCH) -T $(TARGET)/h723zg.ld -nostartfiles --specs=nano.specs \
          -Wl,--gc-sections -Wl,--fatal-warnings -Wl,--orphan-handling=error

DEVICE_SOURCES = $(CMSIS_DEVICE)/Source/Templates/system_stm32h7xx.c \
                 $(CMSIS_DEVICE)/Source/Templates/gcc/startup_stm32h723xx.s \
                 $(TARGET)/crt.c
KERNEL_SOURCES = $(FREERTOS_KERNEL)/tasks.c $(FREERTOS_KERNEL)/queue.c $(FREERTOS_KERNEL)/list.c \
                 $(FREERTOS_KERNEL)/portable/GCC/$(KERNEL_PORT)/port.c

PROGRAMS = id playback playback_l5 corrupt

all: $(PROGRAMS:%=$(BUILD)/%.elf) $(BUILD)/service.elf

paths:
	@echo "CMSIS_CORE=$(CMSIS_CORE)"
	@echo "CMSIS_DEVICE=$(CMSIS_DEVICE)"
	@echo "FREERTOS_KERNEL=$(FREERTOS_KERNEL)"

# Rebuild when an option, a path, a flag or a compiler changes: a stamp file holds a text,
# and its rule, which runs in every make that needs the stamp (a dry run too, so that it
# names what a build would do), writes the file only when the text is no longer the one
# asked for. What depends on the stamp is then older than it.
cc_id = $(shell $(1) --version 2> /dev/null | head -n 1)
options_STAMP = $(CMSIS_CORE) $(CMSIS_DEVICE) $(FREERTOS_KERNEL) \
    QUAD=$(QUAD) PRESCALER=$(PRESCALER) SSHIFT=$(SSHIFT) IOSPEED=$(IOSPEED) \
    HEADER_ALT=$(HEADER_ALT) PILOT=$(PILOT) CLOCK=$(CLOCK) MOVER=$(MOVER) KERNEL=$(KERNEL) SECONDS=$(SECONDS) \
    SET_READ=$(SET_READ) BULK=$(BULK) STANDIN=$(STANDIN) LOOPS=$(LOOPS) OBS=$(OBS) BAUD=$(BAUD) \
    PERIOD_SAMPLES=$(PERIOD_SAMPLES) .
flags_STAMP = $(call cc_id,$(CC)) | $(CFLAGS) | $(SERVICE_CFLAGS) | $(KERNEL_CFLAGS) | $(LDFLAGS)
core-flags_STAMP = $(call cc_id,$(CC)) | $(CORE_CFLAGS)
host-flags_STAMP = $(call cc_id,$(HOST_CC)) | $(HOST_CFLAGS) | $(SANITIZE)
captures_STAMP = $(PYRX_CAPTURES)
slots_STAMP = $(PERIOD_SAMPLES)
excerpt_STAMP = $(EXCERPT_DUMPS)
# gen_session.py writes this stamp too, with the arguments it was run with: a header made
# by hand for another rate or a shorter excerpt is made again by the next make
session_STAMP = $(OBS_HZ)
STAMPS = options flags core-flags host-flags captures slots excerpt session
quoted = '$(subst ','\'',$(1))'
$(STAMPS:%=$(BUILD)/%): FORCE
	+@mkdir -p $(@D) && printf '%s\n' $(call quoted,$($(@F)_STAMP)) | cmp -s - $@ \
	    || printf '%s\n' $(call quoted,$($(@F)_STAMP)) > $@
FORCE:

# objects(sources): the object files of a list of sources, one directory for all.
objects = $(addprefix $(BUILD)/obj/,$(addsuffix .o,$(basename $(notdir $(1)))))

# compile(source, extra flags): the rule for one object.
define compile
$(call objects,$(1)): $(1) $(BUILD)/options $(BUILD)/flags Makefile | paths
	@mkdir -p $$(@D)
	$$(CC) $$(CFLAGS) $(2) -c $$< -o $$@
endef
BOARD_SOURCES = $(TARGET)/board.c $(TARGET)/console.c $(TARGET)/ospi.c $(TARGET)/timebase.c \
                $(TARGET)/report.c $(wildcard link/*.c)
SERVICE_SHELL_0 = $(TARGET)/service_bare.c
SERVICE_SHELL_1 = $(TARGET)/service_rtos.c $(KERNEL_SOURCES)
# With the loops: the glue, and the core's objects, which are built further down with flags
# of their own and are the ones the replay program links.
SERVICE_LOOPS_1 = $(TARGET)/service_loops.c
SERVICE_OBS_1 = $(TARGET)/service_obs.c
CORE_SOURCES = $(wildcard core/*.c)
CORE_OBJECTS = $(CORE_SOURCES:core/%.c=$(BUILD)/core/%.o)
SERVICE_CORE_1 = $(CORE_OBJECTS)
service_sources = $(TARGET)/service.c $(SERVICE_LOOPS_$(LOOPS)) $(SERVICE_OBS_$(OBS)) $(SERVICE_SHELL_$(1)) \
                  $(BOARD_SOURCES) $(DEVICE_SOURCES)
$(foreach source,$(DEVICE_SOURCES) $(BOARD_SOURCES),$(eval $(call compile,$(source),)))
$(foreach program,id playback corrupt,$(eval $(call compile,$(TARGET)/$(program).c,)))
$(eval $(call compile,$(TARGET)/playback_l5.c,'-DPILOT_DATA_H="data_$(PILOT).h"'))
$(foreach source,$(TARGET)/service.c $(TARGET)/service_bare.c,$(eval $(call compile,$(source),$$(SERVICE_CFLAGS))))
$(eval $(call compile,$(TARGET)/service_loops.c,-Icore))
$(eval $(call compile,$(TARGET)/service_obs.c,-Icore))
$(eval $(call compile,$(TARGET)/service_rtos.c,$$(SERVICE_CFLAGS) $$(KERNEL_CFLAGS)))
$(foreach source,$(KERNEL_SOURCES),$(eval $(call compile,$(source),$$(KERNEL_CFLAGS))))

# link(program, sources, objects built elsewhere): the rule for one program.
define link
$(BUILD)/$(1).elf: $(call objects,$(2)) $(3) $(TARGET)/h723zg.ld
	$$(CC) $(call objects,$(2)) $(3) $$(LDFLAGS) -Wl,-Map=$(BUILD)/$(1).map -lm -o $$@
	$$(SIZE) $$@
endef
$(foreach program,$(PROGRAMS),$(eval $(call link,$(program),$(TARGET)/$(program).c $(BOARD_SOURCES) $(DEVICE_SOURCES))))
$(eval $(call link,service,$(call service_sources,$(KERNEL)),$(SERVICE_CORE_$(LOOPS))))
# the service under the kernel, whatever KERNEL says: every third-party tree is in it
$(eval $(call link,third_party_check,$(call service_sources,1),$(SERVICE_CORE_$(LOOPS))))

# The playback programs are built with the samples they play and the words they load: a
# header is made again when its generator, the model, pyrx, the recordings' directory or a
# recorded file it reads changes. Each generator writes, beside its header, what the board's
# output is judged by: the two are one rule's targets, made together, and the program's
# object asks for both, so that a build makes again a header whose other file is gone.
MODEL = $(wildcard ../fpga/model/src/fpgamodel/*.py)
PYRX = $(wildcard ../pyrx/src/pyrx/*.py)
# The first line of a generator's recipe: one line, not a traceback, when PYTHON is not an
# interpreter that has the two packages. A generator that reads the recordings says so
# itself when PYRX_CAPTURES names no directory.
define with_packages
	@$(PYTHON) -c 'import pyrx, fpgamodel' 2> /dev/null \
	    || { echo "PYTHON is an interpreter that has pyrx and fpgamodel, not '$(PYTHON)': make PYTHON=<interpreter>"; exit 1; }
endef
GENERATED_FROM = tools/paths.py $(MODEL) $(PYRX)
ifneq ($(PYRX_CAPTURES),)
L1_SAMPLES = $(PYRX_CAPTURES)/L1_20211226_082401_24MHz_I.bin
L5_SAMPLES = $(PYRX_CAPTURES)/L5_20211226_082401_24MHz_IQ.bin
STREAMS = $(wildcard $(PYRX_CAPTURES)/loops/record/*.stream) ../fpga/model/tests/streams_of_record.sha256
SESSION = $(PYRX_CAPTURES)/loops/record/sessions/parked-100ms.session
endif
$(BUILD)/data.h $(BUILD)/expected.json &: tools/gen_data.py $(GENERATED_FROM) $(BUILD)/captures $(L1_SAMPLES)
	$(with_packages)
	$(PYTHON) tools/gen_data.py
$(BUILD)/data_l5.h $(BUILD)/expected_l5.json &: tools/gen_data_l5.py $(GENERATED_FROM) $(BUILD)/captures $(L1_SAMPLES) $(L5_SAMPLES)
	$(with_packages)
	$(PYTHON) tools/gen_data_l5.py L5
$(BUILD)/data_e5a.h $(BUILD)/expected_e5a.json &: tools/gen_data_l5.py $(GENERATED_FROM) $(BUILD)/captures $(L1_SAMPLES) $(L5_SAMPLES)
	$(with_packages)
	$(PYTHON) tools/gen_data_l5.py E5A
$(call objects,$(TARGET)/playback.c): $(BUILD)/data.h $(BUILD)/expected.json
$(call objects,$(TARGET)/playback_l5.c): $(BUILD)/data_$(PILOT).h $(BUILD)/expected_$(PILOT).json
data: $(BUILD)/data.h $(BUILD)/expected.json $(BUILD)/data_$(PILOT).h $(BUILD)/expected_$(PILOT).json

# The service program is built with its slots: their codes and first steps, and beside the
# header the same slots for the checker (build/service_slots.json).
$(BUILD)/service_data.h $(BUILD)/service_slots.json &: tools/gen_service.py tools/schedule.py $(GENERATED_FROM) $(BUILD)/slots
	$(with_packages)
	$(PYTHON) tools/gen_service.py $(PERIOD_SAMPLES)
$(call objects,$(TARGET)/service.c): $(BUILD)/service_data.h $(BUILD)/service_slots.json

# With the loops it is also built with the excerpts they run on: the first dumps of three
# streams of record, read from the recordings' directory.
$(BUILD)/excerpt.h: tools/gen_excerpt.py $(GENERATED_FROM) $(BUILD)/captures $(BUILD)/excerpt $(STREAMS)
	$(with_packages)
	$(PYTHON) tools/gen_excerpt.py $(EXCERPT_DUMPS)
$(call objects,$(TARGET)/service_loops.c): $(BUILD)/excerpt.h

# With the observation chain it is built with the session excerpt the chain runs on, and
# beside the header the model's log of that excerpt, which the chain's records are held to
# (build/session_$(OBS_HZ).olog); the header names that log by its digest.
$(BUILD)/session.h $(BUILD)/session_$(OBS_HZ).olog &: tools/gen_session.py $(GENERATED_FROM) $(BUILD)/captures \
    $(BUILD)/session $(SESSION) $(STREAMS) ../fpga/model/tests/sessions_of_record.sha256
	$(with_packages)
	$(PYTHON) tools/gen_session.py $(SESSION) --hz $(OBS_HZ)
$(call objects,$(TARGET)/service_obs.c): $(BUILD)/session.h $(BUILD)/session_$(OBS_HZ).olog

# The register header is committed; this writes it again from the model's map.
regs:
	$(PYTHON) tools/gen_regmap.py

# The portable link code as a shared library for the host tests, which drive it from Python
# through a scripted transport; a debug build, so that it checks its one-owner rule. The
# second library is built under the address and undefined-behavior sanitizers, where an
# out-of-bounds access stops the run (a double converted to an integer that cannot hold
# it is not in the compiler's `undefined` and is named beside it). The third is the link
# as a program for the processor has it: optimized, without the debug build's check.
HOST_FLAGS = -std=c11 -Wall -Wextra -Werror -ffp-contract=off
HOST_CFLAGS = $(HOST_FLAGS) -Ilink -DLINK_DEBUG -fPIC -shared
SANITIZE = -g -fsanitize=address,undefined,float-cast-overflow -fno-sanitize-recover=all
HOST_LIB_SOURCES = $(wildcard link/*.c) tests/host/debug_host.c
$(BUILD)/liblink.so: $(HOST_LIB_SOURCES) $(wildcard link/*.h) $(BUILD)/host-flags Makefile
	$(HOST_CC) $(HOST_CFLAGS) -o $@ $(HOST_LIB_SOURCES)
$(BUILD)/liblink_san.so: $(HOST_LIB_SOURCES) $(wildcard link/*.h) $(BUILD)/host-flags Makefile
	$(HOST_CC) $(HOST_CFLAGS) $(SANITIZE) -o $@ $(HOST_LIB_SOURCES)
$(BUILD)/liblink_o2.so: $(HOST_LIB_SOURCES) $(wildcard link/*.h) $(BUILD)/host-flags Makefile
	$(HOST_CC) $(filter-out -DLINK_DEBUG,$(HOST_CFLAGS)) -O2 -o $@ $(HOST_LIB_SOURCES)
host-lib: $(BUILD)/liblink.so
host-lib-sanitize: $(BUILD)/liblink_san.so
host-lib-release: $(BUILD)/liblink_o2.so

# The host compiler with the flags of every host build, and the sanitizers' flags: what a
# test that builds a program of its own compiles with.
host-cc:
	@echo '$(HOST_CC) $(HOST_FLAGS)'
	@echo '$(SANITIZE)'

# The tracking loops' core as a shared library for the host tests, which hold it to the
# model's loops field for field: built with the flags of the link's host library, which
# do not optimize, once more with -O2 added, and under the sanitizers.
CORE_HOST_SOURCES = $(CORE_SOURCES) tests/host/replay_host.c tests/host/obs_host.c \
	tests/host/session_host.c
$(BUILD)/libcore.so $(BUILD)/libcore_o2.so $(BUILD)/libcore_san.so: $(CORE_HOST_SOURCES) $(wildcard core/*.h) \
    $(BUILD)/host-flags Makefile
	$(HOST_CC) $(HOST_CFLAGS) $(CORE_FLAGS) -Icore -o $@ $(CORE_HOST_SOURCES) -lm
$(BUILD)/libcore_o2.so: CORE_FLAGS = -O2
$(BUILD)/libcore_san.so: CORE_FLAGS = $(SANITIZE)
core-lib: $(BUILD)/libcore.so $(BUILD)/libcore_o2.so
core-lib-sanitize: $(BUILD)/libcore_san.so

# The core for the Cortex-M7: objects of a directory of their own, built with the
# processor's flags and no option of a board or of the link, so that every program that
# runs the loops links the same files. They are built again when a flag or the compiler
# changes.
CORE_CFLAGS = $(ARCH) -O2 -g -std=c11 -Wall -Wextra -Werror -ffp-contract=off \
              -ffunction-sections -fdata-sections -MMD -MP -Icore
$(BUILD)/core/%.o: core/%.c $(BUILD)/core-flags Makefile
	@mkdir -p $(dir $@)
	$(CC) $(CORE_CFLAGS) -c $< -o $@
core-objects: $(CORE_OBJECTS)

# The replay program: those objects on QEMU's mps2-an500, a Cortex-M7, where the tests run
# the streams through them (qemu-system-arm -machine mps2-an500 -semihosting -kernel ...).
QEMU_TARGET = targets/qemu-mps2-an500
QEMU_OBJECTS = $(BUILD)/qemu/replay.o $(BUILD)/qemu/startup.o
$(BUILD)/qemu/%.o: $(QEMU_TARGET)/%.c $(BUILD)/core-flags Makefile
	@mkdir -p $(dir $@)
	$(CC) $(CORE_CFLAGS) -c $< -o $@
$(BUILD)/replay_m7.elf: $(QEMU_OBJECTS) $(CORE_OBJECTS) $(QEMU_TARGET)/an500.ld
	$(CC) $(QEMU_OBJECTS) $(CORE_OBJECTS) $(ARCH) -T $(QEMU_TARGET)/an500.ld -nostartfiles \
	    --specs=nano.specs -Wl,--gc-sections -Wl,--fatal-warnings \
	    -Wl,-Map=$(BUILD)/replay_m7.map -lm -o $@
replay-m7: $(BUILD)/replay_m7.elf

# The session program: a whole session through the core on the same machine, its log
# written out for the comparison with the model's.
SESSION_OBJECTS = $(BUILD)/qemu/session.o $(BUILD)/qemu/startup.o
$(BUILD)/session_m7.elf: $(SESSION_OBJECTS) $(CORE_OBJECTS) $(QEMU_TARGET)/an500.ld
	$(CC) $(SESSION_OBJECTS) $(CORE_OBJECTS) $(ARCH) -T $(QEMU_TARGET)/an500.ld -nostartfiles \
	    --specs=nano.specs -Wl,--gc-sections -Wl,--fatal-warnings \
	    -Wl,-Map=$(BUILD)/session_m7.map -lm -o $@
session-m7: $(BUILD)/session_m7.elf

# The header of the signals' constants and secondary codes is committed; this writes it
# again from pyrx's signal specifications.
secondary:
	$(PYTHON) tools/gen_loop_codes.py

# Flash over the on-board ST-LINK.
flash-id: $(BUILD)/id.elf
flash-playback: $(BUILD)/playback.elf
flash-playback-l5: $(BUILD)/playback_l5.elf
flash-corrupt: $(BUILD)/corrupt.elf
flash-service: $(BUILD)/service.elf
# One recipe for the five, written out: make looks for no pattern rule for a phony target.
flash-id flash-playback flash-playback-l5 flash-corrupt flash-service:
	$(FLASH_TOOL) -c port=SWD -w $< -v -rst
# Start the program on the board again.
reset:
	$(FLASH_TOOL) -c port=SWD -rst

# The three third-party trees compile and link together under the firmware's own flags.
third-party-check: $(BUILD)/third_party_check.elf

clean:
	rm -rf $(BUILD)

# A recipe that fails leaves no target behind.
.DELETE_ON_ERROR:

-include $(wildcard $(BUILD)/obj/*.d $(BUILD)/core/*.d $(BUILD)/qemu/*.d)

.PHONY: FORCE all paths third-party-check data regs host-lib host-lib-sanitize host-lib-release host-cc core-lib core-lib-sanitize core-objects replay-m7 session-m7 secondary clean \
        flash-id flash-playback flash-playback-l5 flash-corrupt flash-service reset
