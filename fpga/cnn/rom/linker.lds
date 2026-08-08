OUTPUT_ARCH("riscv")
ENTRY(_prog_start)

MEMORY {
  rom (rx) : ORIGIN = 0x10000, LENGTH = 0x10000
}

SECTIONS {
  .text : {
    *(.text.init)
    *(.text .text.*)
  } > rom
  .rodata : {
    *(.srodata .srodata.*)
    *(.rodata .rodata.*)
  } > rom
  .data : {
    PROVIDE(__global_pointer$ = . + 0x800);
    *(.sdata .sdata.*)
    *(.data .data.*)
  } > rom
  /DISCARD/ : { *(.comment) *(.eh_frame) }
}
