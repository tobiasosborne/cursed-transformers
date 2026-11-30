; The filesystem agent at work: a trained transformer serves a scripted workload through
; the runner, and everything it does is written out, so that it can be compared token for
; token with the Julia model (test/workload.jl, test/transcripts.jl).
;
; The workload (-DWORK) is "SOMAWORK", the number of requests N (64-bit), the filesystem
; (MEMORY_BYTES), then N records of eight bytes: the request's length, then its tokens
; counted from 0. The requests are served one after the other on the same memory, each
; with a fresh context. The output, one line per request and then the memory:
;
;     R <k> <outcome> | <tokens>          k from 1; outcome 2 hex digits, fail, malformed
;                                         or overrun; tokens as 0…f and words
;     memory <FNV-1a 64 of the 4096 bytes, 16 hex digits>
;     m <address> <64 bytes in hex>       64 lines
;     end <N>
;
; Assemble with -DGENE and -DWORK (see the Makefile). Booted, this file is MAIN and writes
; to the serial port; test/runner-host.asm includes it with -DHOST and writes to stdout.
; Either way, `putc` sends al and changes nothing.

bits 64
default rel

%include "src/runner.asm"

section .text

%ifndef HOST
main:
    call serial_init
    lea rsi, [banner]
    call puts
    call serve
    ret
%endif

; serve: the whole workload. Changes every register but rbx, rbp, r12–r15.
serve:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    lea rsi, [work + 16]                ; the filesystem
    lea rdi, [fs_memory]
    mov ecx, MEMORY_BYTES
    rep movsb
    mov r13, [work + 8]                 ; N
    lea r14, [work + 16 + MEMORY_BYTES] ; the first request
    xor r12d, r12d                      ; k − 1
.request:
    movzx ecx, byte [r14]               ; its length
    xor eax, eax
.copy:                                  ; its tokens into the transcript
    movzx edx, byte [r14 + 1 + rax]
    mov [transcript + rax*4], edx
    inc eax
    cmp eax, ecx
    jb .copy
    lea rdi, [gene]
    lea rsi, [fs_memory]
    lea rdx, [transcript]
    lea r8, [workspace]
    call run_request
    mov rbx, rax                        ; the outcome
    mov rbp, rdx                        ; the transcript's length

    mov al, 'R'
    call putc
    mov al, ' '
    call putc
    lea rax, [r12 + 1]
    call putdec
    mov al, ' '
    call putc
    test rbx, rbx
    js .word
    mov rax, rbx
    call puthex2
    jmp .tokens
.word:
    lea rsi, [s_fail]
    cmp rbx, OUT_FAIL
    je .say
    lea rsi, [s_malformed]
    cmp rbx, OUT_MALFORMED
    je .say
    lea rsi, [s_overrun]
.say:
    call puts
.tokens:
    mov al, ' '
    call putc
    mov al, '|'
    call putc
    xor r15d, r15d
.token:
    mov al, ' '
    call putc
    mov eax, [transcript + r15*4]
    lea rsi, [names]
    lea rsi, [rsi + rax*8]
    call puts
    inc r15
    cmp r15, rbp
    jb .token
    mov al, 10
    call putc

    add r14, 8
    inc r12
    cmp r12, r13
    jb .request

    lea rsi, [s_memory]                 ; the memory: its checksum, then every byte
    call puts
    mov rax, 0xCBF29CE484222325         ; FNV-1a, 64 bits
    mov rcx, 0x100000001B3
    xor edx, edx
.hash:
    movzx esi, byte [fs_memory + rdx]
    xor rax, rsi
    imul rax, rcx
    inc rdx
    cmp rdx, MEMORY_BYTES
    jb .hash
    call puthex
    mov al, 10
    call putc
    xor ebx, ebx                        ; the address
.line:
    mov al, 'm'
    call putc
    mov al, ' '
    call putc
    mov eax, ebx
    shr eax, 8
    call puthex1
    mov eax, ebx
    call puthex2
    mov al, ' '
    call putc
.byte:
    movzx eax, byte [fs_memory + rbx]
    call puthex2
    inc ebx
    test ebx, 63
    jnz .byte
    mov al, 10
    call putc
    cmp ebx, MEMORY_BYTES
    jb .line
    lea rsi, [s_end]
    call puts
    mov rax, r13
    call putdec
    mov al, 10
    call putc
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; puthex2: send al as two hexadecimal digits; puthex1: its low digit alone. Change rax.
puthex2:
    push rax
    shr al, 4
    call puthex1
    pop rax
puthex1:
    and al, 15
    add al, '0'
    cmp al, '9'
    jbe .send
    add al, 'a' - '9' - 1
.send:
    jmp putc

; putdec: send rax in decimal. Changes rax, rcx, rdx.
putdec:
    xor ecx, ecx
.divide:
    xor edx, edx
    push rcx
    mov ecx, 10
    div rcx
    pop rcx
    push rdx                            ; the digits, lowest first
    inc ecx
    test rax, rax
    jnz .divide
.send:
    pop rax
    add al, '0'
    call putc
    dec ecx
    jnz .send
    ret

section .data

banner:     db "soma: the filesystem agent serves a workload", 10, 0
s_fail:     db "fail", 0
s_malformed: db "malformed", 0
s_overrun:  db "overrun", 0
s_memory:   db "memory ", 0
s_end:      db "end ", 0
align 8
names:                                  ; the tokens' names, eight bytes each
%assign d 0
%rep 16
%if d < 10
    db '0' + d, 0, 0, 0, 0, 0, 0, 0
%else
    db 'a' + d - 10, 0, 0, 0, 0, 0, 0, 0
%endif
%assign d d + 1
%endrep
    db "OPEN", 0, 0, 0, 0
    db "READ", 0, 0, 0, 0
    db "CLOSE", 0, 0, 0
    db "LOAD", 0, 0, 0, 0
    db "STORE", 0, 0, 0
    db "REPLY", 0, 0, 0
    db "FAIL", 0, 0, 0, 0
    db "PAD", 0, 0, 0, 0, 0

align 8
gene:       incbin GENE
align 8
work:       incbin WORK

section .bss

alignb 8
transcript: resd LIMIT + 3
fs_memory:  resb MEMORY_BYTES
