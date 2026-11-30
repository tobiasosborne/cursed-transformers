; The forward pass on the booted machine, for comparison with PicoGPT's. For every test case
; the logits Z (V×n doubles) go out of the serial port, one per line, as sixteen
; hexadecimal digits.
;
; Assemble with -DGENE and -DCASES naming the gene and its test cases (see the Makefile).

bits 64
default rel

section .text

main:
    call serial_init
    mov r12, [cases]                    ; the number of cases
    mov r13, [cases + 8]                ; n, the tokens in each
    lea r14, [cases + 16]
.case:
    lea rdi, [gene]
    mov rsi, r14
    mov rdx, r13
    lea rcx, [workspace]
    call gpt_forward
    mov rbx, rax
    mov r15, [gene + G_V]
    imul r15, r13                       ; V·n numbers
.number:
    mov rax, [rbx]
    call puthex
    mov al, 10
    call putc
    add rbx, 8
    dec r15
    jnz .number
    lea r14, [r14 + r13*4]
    dec r12
    jnz .case
    ret

section .data

align 8
gene:   incbin GENE
align 8
cases:  incbin CASES
