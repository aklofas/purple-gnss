/* QEMU's mps2-an500, a Cortex-M7: 4 MB of memory at 0, where the vector table is read
   and the program runs, and 4 MB at 0x20000000 for the data and the stack. QEMU loads the
   image where it runs, so the data need no copy at reset. */
ENTRY(Reset_Handler)

MEMORY
{
    CODE (rx) : ORIGIN = 0x00000000, LENGTH = 4M
    DATA (rw) : ORIGIN = 0x20000000, LENGTH = 4M
}

_estack = ORIGIN(DATA) + LENGTH(DATA);

SECTIONS
{
    .text :
    {
        KEEP(*(.vectors))
        *(.text*)
        *(.rodata*)
        . = ALIGN(4);
    } > CODE

    .ARM.exidx : { *(.ARM.exidx*) } > CODE

    .data :
    {
        *(.data*)
        . = ALIGN(4);
    } > DATA

    .bss (NOLOAD) :
    {
        _sbss = .;
        *(.bss*)
        *(COMMON)
        . = ALIGN(4);
        _ebss = .;
    } > DATA
}
