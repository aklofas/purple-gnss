/* STM32H723ZG. The program runs from flash; data, zeroed data and the stack are in the DTCM,
   which the data cache does not cover and the MDMA reaches through the core's own port, so a
   buffer handed to it needs no cache maintenance. The AXI SRAM holds the state of the
   service program's observation chain and nothing else; its 320 KiB are the part's with
   the option TCM_AXI_SHARED as the factory leaves it (a part set otherwise has as little
   as 128 KiB, less than the chain's state: the programs write no option byte).

   Every input section a program has is named here, and the programs are linked with
   --orphan-handling=error: a section without a rule would be placed by its flags,
   initialized data outside what the start code copies. A new kind of section needs a
   rule, or a reason not to exist. */
ENTRY(Reset_Handler)

MEMORY
{
    FLASH (rx) : ORIGIN = 0x08000000, LENGTH = 1024K
    DTCM  (rw) : ORIGIN = 0x20000000, LENGTH = 128K
    AXI   (rw) : ORIGIN = 0x24000000, LENGTH = 320K
}

_estack = ORIGIN(DTCM) + LENGTH(DTCM);

SECTIONS
{
    .isr_vector : { KEEP(*(.isr_vector)) } > FLASH

    .text :
    {
        *(.text*)
        *(.rodata*)
        /* the linker's own, empty in these programs: glue between instruction sets and
           the stubs of indirect functions */
        *(.glue_7) *(.glue_7t) *(.vfp11_veneer) *(.v4_bx) *(.iplt)
        . = ALIGN(4);
    } > FLASH

    .rel.iplt : { *(.rel.iplt) } > FLASH

    .ARM.exidx : { *(.ARM.exidx*) } > FLASH

    .init_array :
    {
        __preinit_array_start = .;
        KEEP(*(.preinit_array*))
        __preinit_array_end = .;
        __init_array_start = .;
        KEEP(*(SORT(.init_array.*)))
        KEEP(*(.init_array*))
        __init_array_end = .;
    } > FLASH

    _sidata = LOADADDR(.data);

    .data :
    {
        . = ALIGN(4);
        _sdata = .;
        *(.data*)
        *(.igot.plt)                            /* the linker's own, empty */
        . = ALIGN(4);
        _edata = .;
    } > DTCM AT > FLASH

    /* The observation chain's state is larger than what the DTCM has left. Only the
       processor reads and writes it, and the chain clears it at its setup: the start code
       clears .bss alone. */
    .axi (NOLOAD) :
    {
        *service_obs.o(.bss*)
    } > AXI

    .bss (NOLOAD) :
    {
        . = ALIGN(4);
        _sbss = .;
        *(.bss*)
        *(COMMON)
        . = ALIGN(4);
        _ebss = .;
    } > DTCM

    /* what is left of the DTCM is the main stack */
    ASSERT(_estack - _ebss >= 0x1000, "less than 4 KiB left for the main stack")

    /* What the tools and a debugger read; none of it is loaded. */
    .comment 0 : { *(.comment) }
    .ARM.attributes 0 : { *(.ARM.attributes) }
    .debug_abbrev 0 : { *(.debug_abbrev) }
    .debug_addr 0 : { *(.debug_addr) }
    .debug_aranges 0 : { *(.debug_aranges) }
    .debug_frame 0 : { *(.debug_frame) }
    .debug_info 0 : { *(.debug_info) }
    .debug_line 0 : { *(.debug_line) }
    .debug_line_str 0 : { *(.debug_line_str) }
    .debug_loc 0 : { *(.debug_loc) }
    .debug_loclists 0 : { *(.debug_loclists) }
    .debug_macro 0 : { *(.debug_macro) }
    .debug_ranges 0 : { *(.debug_ranges) }
    .debug_rnglists 0 : { *(.debug_rnglists) }
    .debug_str 0 : { *(.debug_str) }
    .debug_str_offsets 0 : { *(.debug_str_offsets) }
}
