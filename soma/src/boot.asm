; The fixed layer, part one: from the boot loader's hand-off to a machine that can run a
; transformer.
;
;     nasm -f bin -DMAIN='"src/speak.asm"' … -o build/soma.bin src/boot.asm
;
; There is no linker and no object format. This file is assembled straight to the bytes
; that are loaded at 1 MiB; the Multiboot header below tells the loader where they go,
; how much memory after them to clear, and where to jump.
;
; The loader hands over a 32-bit processor with paging off and interrupts off. Three
; things are missing before `main` can run:
;
;   64-bit mode    needs paging: the first GiB of memory is mapped onto itself;
;   arithmetic     the SSE registers must be switched on before the first double;
;   a stack.
;
; Then the interrupt table (idt.asm), so that a fault is reported before the machine stops.
;
; Nothing here decides anything. It is the physics the cells will live in.

LOAD        equ 0x100000                ; 1 MiB
MB_MAGIC    equ 0x1BADB002
MB_FLAGS    equ 0x00010000              ; "use the addresses in this header"

            org LOAD

section .text align=16
section .data align=16
section .bss  align=4096

section .text
bits 32

header:
    dd MB_MAGIC, MB_FLAGS, -(MB_MAGIC + MB_FLAGS)
    dd header                           ; where this header is loaded
    dd header                           ; where the image is loaded
    dd load_end                         ; where its bytes end
    dd bss_end                          ; where its cleared memory ends
    dd start                            ; where to jump

start:
    mov esp, stack_top

    ; Page tables. One entry of the top table points at one entry of the second, which
    ; points at a third whose 512 entries each map 2 MiB onto itself: 1 GiB in all.
    mov edi, page_tables
    mov ecx, 3 * 4096 / 4
    xor eax, eax
    rep stosd
    mov dword [page_tables], page_tables + 4096 + 3         ; present, writable
    mov dword [page_tables + 4096], page_tables + 8192 + 3
    xor ecx, ecx
.map:
    mov eax, ecx
    shl eax, 21
    or eax, 0x83                        ; present, writable, 2 MiB
    mov [page_tables + 8192 + ecx*8], eax
    inc ecx
    cmp ecx, 512
    jb .map
    mov eax, page_tables
    mov cr3, eax

    mov eax, cr4
    or eax, (1 << 5) | (1 << 9) | (1 << 10)     ; long page tables; SSE and its exceptions
    mov cr4, eax
    mov ecx, 0xC0000080                 ; the register that enables 64-bit mode
    rdmsr
    or eax, 1 << 8
    wrmsr
    mov eax, cr0
    and eax, ~(1 << 2)                  ; no emulated arithmetic
    or eax, (1 << 31) | (1 << 1)        ; paging on; arithmetic present
    mov cr0, eax

    lgdt [gdt_pointer]
    jmp 0x08:start64

bits 64
default rel

start64:
    mov ax, 0x10
    mov ds, ax
    mov es, ax
    mov ss, ax
    mov fs, ax
    mov gs, ax
    mov rsp, stack_top
    call idt_init                       ; from here on a fault is reported (idt.asm)
    call main
    ; fall through

; power_off: leave the emulator (through QEMU's exit device), or halt a real machine.
; power_off_code: the same, writing eax to the device; QEMU leaves with status 2·eax + 1.
power_off:
    xor eax, eax
power_off_code:
    mov dx, 0xF4
    out dx, eax
.halt:
    hlt
    jmp .halt

section .data

align 16
gdt:
    dq 0
    dq 0x00209A0000000000               ; code: present, executable, 64-bit
    dq 0x0000920000000000               ; data: present, writable
gdt_pointer:
    dw gdt_pointer - gdt - 1
    dd gdt

section .bss

alignb 4096
page_tables:    resb 3 * 4096
stack:          resb 64 << 10
stack_top:
workspace:      resb 16 << 20

%include "src/serial.asm"
%include "src/idt.asm"
%include "src/exp.asm"
%include "src/gpt.asm"
%include "src/sample.asm"
%include MAIN

section .data
load_end:

section .bss
bss_end:
