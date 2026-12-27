/* STM32H723ZG. The program runs from flash; data, zeroed data and the stack are in the DTCM,
   which the data cache does not cover and the MDMA reaches through the core's own port, so a
   buffer handed to it needs no cache maintenance. The AXI SRAM holds the state of the
   service program's observation chain and nothing else. */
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
        . = ALIGN(4);
    } > FLASH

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
}
