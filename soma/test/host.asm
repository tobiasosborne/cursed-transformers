; The forward pass as an ordinary Linux process, so that its numbers can be compared with
; PicoGPT's. For every test case it writes the logits Z (V×n doubles) to standard output.
;
;     nasm -f elf64 -DGENE='"build/x.gene"' -DCASES='"build/x.cases"' test/host.asm

bits 64
default rel
global _start

%include "src/exp.asm"
%include "src/gpt.asm"

section .text

_start:
    mov r12, [cases]                    ; the number of cases
    mov r13, [cases + 8]                ; n, the tokens in each
    lea r14, [cases + 16]
.case:
    lea rdi, [gene]
    mov rsi, r14
    mov rdx, r13
    lea rcx, [workspace]
    call gpt_forward
    mov rsi, rax                        ; write(1, Z, 8·V·n)
    mov rdx, [gene + G_V]
    imul rdx, r13
    shl rdx, 3
    mov edi, 1
    mov eax, 1
    syscall
    lea r14, [r14 + r13*4]
    dec r12
    jnz .case
    xor edi, edi                        ; exit(0)
    mov eax, 60
    syscall

section .data

align 8
gene:   incbin GENE
align 8
cases:  incbin CASES

section .bss

alignb 16
workspace:  resb 16 << 20
