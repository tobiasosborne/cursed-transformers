; The first thing the machine does: speak.
;
; The specimen, a transformer with 1,007 parameters trained on `to be or not to be`, is the
; only program on this machine. It writes the text from its first letter, always taking
; the likeliest next character. Then it starts six times from "o", drawing each character
; from its prediction. The text does not say whether "o" is followed by " " or by "r", so
; each line goes one way or the other, and a second boot gives different lines.
;
; Assemble with -DGENE and -DABC naming the gene and its alphabet (see the Makefile).

bits 64
default rel

section .text

main:
    call serial_init
    call rng_seed
    lea rsi, [greeting]
    call puts

    mov al, 't'
    mov esi, 17
    xorpd xmm0, xmm0                    ; temperature 0
    call speak

    mov ebx, 6
.again:
    mov al, 'o'
    mov esi, 11
    movsd xmm0, [one]                   ; temperature 1
    call speak
    dec ebx
    jnz .again
    ret

; speak: write a character and `count` more, each drawn at temperature τ from the model's
; prediction after the last T characters at most.
;   al the first character   rsi count (below 63)   xmm0 τ
speak:
    push rbx
    push r12
    push r13
    push r14
    movsd [temperature], xmm0
    mov r12, rsi                        ; characters still to come
    lea r13, [said]                     ; the tokens so far
    lea rdi, [alphabet]
    xor ebx, ebx
.find:                                  ; the token of the first character
    cmp al, [rdi + rbx]
    je .found
    inc ebx
    jmp .find
.found:
    mov [r13], ebx
    call putc
    mov ebx, 1                          ; the length so far
.next:
    mov r14, [gene + G_T]
    cmp r14, rbx
    cmova r14, rbx                      ; n = min(length, T)
    mov rsi, rbx
    sub rsi, r14
    lea rsi, [r13 + rsi*4]              ; the last n tokens
    lea rdi, [gene]
    mov rdx, r14
    lea rcx, [workspace]
    call gpt_forward
    mov rsi, [gene + G_V]
    lea rcx, [r14 - 1]
    imul rcx, rsi
    lea rdi, [rax + rcx*8]              ; the last column of Z
    lea rdx, [weights]
    movsd xmm0, [temperature]
    call sample
    mov [r13 + rbx*4], eax
    inc rbx
    lea rdi, [alphabet]
    mov al, [rdi + rax]
    call putc
    dec r12
    jnz .next
    mov al, 10
    call putc
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

section .data

greeting:   db "soma: one transformer, no operating system", 10, 0
alphabet:   incbin ABC
align 8
gene:       incbin GENE

section .bss

alignb 8
temperature:    resq 1
said:           resd 64
weights:        resq 256
