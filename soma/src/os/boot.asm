; The many-agent system's entry after the Multiboot and x86 setup in src/boot.asm.
; Assemble and run with make os-boot-test.

%include "src/os/runner.asm"
%include "src/os/genes.asm"
%include "src/os/trace.asm"
%include "src/os/system.asm"

section .text

main:
    call serial_init
    jmp os_main
