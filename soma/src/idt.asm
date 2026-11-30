; The interrupt table: a fault is reported, not a reset.
;
; Without a table, any exception the processor raises finds no handler, becomes a double
; fault, then a triple fault, and the machine resets without a word. Here each of the 32
; exception vectors has a handler that writes, on the serial port,
;
;     fault: vector <vv> <name> error <code or -> rip <16 hex> [cr2 <16 hex>]
;
; and powers off through the exit device with the value 1, so QEMU leaves with status 3
; (a clean power-off leaves with 1). The error code is printed only for the vectors where
; the processor pushes one; cr2, the address a page fault touched, only for vector 14.
;
; The handlers run on the stack in use when the fault came (there is no TSS and no IST),
; so a fault caused by overflowing the stack is not reported. Interrupts stay disabled:
; this is for exceptions, not devices. Needs serial.asm and power_off_code (boot.asm).

bits 64
default rel

; Vectors with an error code: #DF 8, #TS 10, #NP 11, #SS 12, #GP 13, #PF 14, #AC 17,
; #CP 21, #VC 29, #SX 30.
%define ERROR_CODES ((1 << 8) | (1 << 10) | (1 << 11) | (1 << 12) | (1 << 13) | (1 << 14) | (1 << 17) | (1 << 21) | (1 << 29) | (1 << 30))

section .text

; idt_init: fill in the 32 gates and load the table. Changes rax, rcx, rdx, rdi.
idt_init:
    lea rdi, [idt]
    xor ecx, ecx
.gate:
    mov rax, [fault_stubs + rcx*8]
    mov [rdi], ax                       ; offset 0…15
    mov word [rdi + 2], 0x08            ; the code segment
    mov word [rdi + 4], 0x8E00          ; present, ring 0, interrupt gate, no IST
    shr rax, 16
    mov [rdi + 6], ax                   ; offset 16…31
    shr rax, 16
    mov [rdi + 8], eax                  ; offset 32…63
    mov dword [rdi + 12], 0
    add rdi, 16
    inc ecx
    cmp ecx, 32
    jb .gate
    lidt [idt_pointer]
    ret

; One stub per vector. Each leaves the stack the same way: the vector, the error code (0
; where the processor pushes none), then the processor's frame (rip, cs, rflags, rsp, ss).
%assign v 0
%rep 32
fault_stub_ %+ v:
%if (ERROR_CODES >> v) & 1 == 0
    push 0
%endif
    push v
    jmp fault
%assign v v + 1
%endrep

fault:
    cld
    call serial_init
    lea rsi, [s_fault]
    call puts
    mov rbx, [rsp]                      ; the vector
    mov eax, ebx
    shr eax, 4
    call .digit
    mov eax, ebx
    call .digit
    mov al, ' '
    call putc
    lea rsi, [fault_names + rbx*8]
    call puts
    lea rsi, [s_error]
    call puts
    mov eax, ERROR_CODES
    bt eax, ebx
    jc .code
    mov al, '-'
    call putc
    jmp .rip
.code:
    mov rax, [rsp + 8]
    call puthex
.rip:
    lea rsi, [s_rip]
    call puts
    mov rax, [rsp + 16]
    call puthex
    cmp ebx, 14
    jne .end
    lea rsi, [s_cr2]
    call puts
    mov rax, cr2
    call puthex
.end:
    mov al, 10
    call putc
    mov eax, 1
    jmp power_off_code

.digit:                                 ; the low hex digit of al
    and al, 15
    add al, '0'
    cmp al, '9'
    jbe .send
    add al, 'a' - '9' - 1
.send:
    jmp putc

section .data

align 8
fault_stubs:
%assign v 0
%rep 32
    dq fault_stub_ %+ v
%assign v v + 1
%endrep

fault_names:                            ; eight bytes each
    db "#DE", 0, 0, 0, 0, 0
    db "#DB", 0, 0, 0, 0, 0
    db "NMI", 0, 0, 0, 0, 0
    db "#BP", 0, 0, 0, 0, 0
    db "#OF", 0, 0, 0, 0, 0
    db "#BR", 0, 0, 0, 0, 0
    db "#UD", 0, 0, 0, 0, 0
    db "#NM", 0, 0, 0, 0, 0
    db "#DF", 0, 0, 0, 0, 0
    db "#CSO", 0, 0, 0, 0
    db "#TS", 0, 0, 0, 0, 0
    db "#NP", 0, 0, 0, 0, 0
    db "#SS", 0, 0, 0, 0, 0
    db "#GP", 0, 0, 0, 0, 0
    db "#PF", 0, 0, 0, 0, 0
    db "-", 0, 0, 0, 0, 0, 0, 0
    db "#MF", 0, 0, 0, 0, 0
    db "#AC", 0, 0, 0, 0, 0
    db "#MC", 0, 0, 0, 0, 0
    db "#XM", 0, 0, 0, 0, 0
    db "#VE", 0, 0, 0, 0, 0
    db "#CP", 0, 0, 0, 0, 0
%rep 6
    db "-", 0, 0, 0, 0, 0, 0, 0
%endrep
    db "#HV", 0, 0, 0, 0, 0
    db "#VC", 0, 0, 0, 0, 0
    db "#SX", 0, 0, 0, 0, 0
    db "-", 0, 0, 0, 0, 0, 0, 0

s_fault:    db "fault: vector ", 0
s_error:    db " error ", 0
s_rip:      db " rip ", 0
s_cr2:      db " cr2 ", 0

align 16
idt_pointer:
    dw 32 * 16 - 1
    dq idt

section .bss

alignb 16
idt:        resb 32 * 16
