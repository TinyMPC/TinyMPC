/* QEMU mps2-an500: 4 MB at 0 for code and constants, 4 MB at 0x20000000 */
MEMORY { ROM (rx) : ORIGIN = 0, LENGTH = 4M  RAM (rwx) : ORIGIN = 0x20000000, LENGTH = 4M }
ENTRY(Reset_Handler)
SECTIONS {
  .text : { KEEP(*(.vectors)) *(.text*) *(.rodata*) KEEP(*(.init)) KEEP(*(.fini)) *(.eh_frame*) *(.gcc_except_table*) } > ROM
  .exidx : { __exidx_start = .; *(.ARM.exidx* .ARM.extab*) __exidx_end = .; } > ROM
  .init_array : { __preinit_array_start = .; KEEP(*(.preinit_array*)) __preinit_array_end = .;
                  __init_array_start = .; KEEP(*(SORT(.init_array.*))) KEEP(*(.init_array)) __init_array_end = .;
                  __fini_array_start = .; KEEP(*(.fini_array*)) __fini_array_end = .; } > ROM
  .data : { *(.data*) . = ALIGN(8); } > RAM
  .bss (NOLOAD) : { __bss_start__ = .; *(.bss*) *(COMMON) . = ALIGN(8); __bss_end__ = .; } > RAM
  end = .; _heap_start = ALIGN(8);
  _heap_end = ORIGIN(RAM) + LENGTH(RAM) - 256K;
  _stack_top = ORIGIN(RAM) + LENGTH(RAM);
}
