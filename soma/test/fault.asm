; A machine that faults on purpose, to test the interrupt table (src/idt.asm).
;
; Assemble with -DFAULT=n for one of the faults below. Before faulting it writes what the
; report must say,
;
;     expect: vector <vv> error <code or -> rip <16 hex> [cr2 <16 hex>]
;
; and test/fault.jl checks that the report that follows says exactly that.
;
;   0  ud2                          #UD, vector 6, no error code
;   1  divide by zero               #DE, vector 0, no error code
;   2  read above the mapped GiB    #PF, vector 14, error 0 (not present, read), cr2
;   3  read a non-canonical address #GP, vector 13, error 0

bits 64
default rel

section .text

main:
    call serial_init
    lea rsi, [s_expect]
    call puts
%if FAULT == 0
    mov al, '0'
    call putc
    mov al, '6'
    call putc
    lea rsi, [s_none]
    call puts
    lea rax, [here]
    call puthex
    mov al, 10
    call putc
here:
    ud2
%elif FAULT == 1
    mov al, '0'
    call putc
    mov al, '0'
    call putc
    lea rsi, [s_none]
    call puts
    lea rax, [here]
    call puthex
    mov al, 10
    call putc
    xor ecx, ecx
    mov eax, 1
    xor edx, edx
here:
    div ecx
%elif FAULT == 2
    mov al, '0'
    call putc
    mov al, 'e'
    call putc
    lea rsi, [s_zero]
    call puts
    lea rax, [here]
    call puthex
    lea rsi, [s_want_cr2]
    call puts
    mov rax, 0x40000000
    call puthex
    mov al, 10
    call putc
    mov rbx, 0x40000000                 ; the first byte the page tables do not map
here:
    mov rax, [rbx]
%elif FAULT == 3
    mov al, '0'
    call putc
    mov al, 'd'
    call putc
    lea rsi, [s_zero]
    call puts
    lea rax, [here]
    call puthex
    mov al, 10
    call putc
    mov rbx, 0x8000000000000000         ; not canonical
here:
    mov rax, [rbx]
%endif
    lea rsi, [s_survived]               ; never reached
    call puts
    ret

section .data

s_expect:   db "expect: vector ", 0
s_none:     db " error - rip ", 0
s_zero:     db " error 0000000000000000 rip ", 0
s_want_cr2: db " cr2 ", 0
s_survived: db "no fault", 10, 0
