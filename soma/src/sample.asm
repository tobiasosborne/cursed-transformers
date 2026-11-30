; Speaking: drawing the next token.
;
; The logits z are negative energies, and the model's prediction is the Gibbs distribution
; softmax(z/τ) at temperature τ. A token is drawn from it by inverting the distribution
; function: the first a whose cumulative weight exceeds u·Σ, for u uniform on [0, 1).
; At τ = 0 the distribution is frozen onto its largest entry.
;
; This is where the machine stops being deterministic. The random numbers come from a
; xorshift generator, seeded from the processor's cycle counter at the moment of booting.
; Needs exp (exp.asm) and argmax (gpt.asm).

bits 64
default rel

section .text

; rng_seed: start the generator from the cycle counter. Changes rax, rcx, rdx.
rng_seed:
    rdtsc
    shl rdx, 32
    or rax, rdx
    mov rcx, 0x9E3779B97F4A7C15
    imul rax, rcx                       ; spread the count over all 64 bits
    or rax, 1                           ; the state must not be zero
    mov [rng_state], rax
    mov edx, 8
.warm:
    call uniform
    dec edx
    jnz .warm
    ret

; uniform: xmm0 ← a number in [0, 1). Changes rax, rcx.
uniform:
    mov rax, [rng_state]
    mov rcx, rax
    shl rcx, 13
    xor rax, rcx
    mov rcx, rax
    shr rcx, 7
    xor rax, rcx
    mov rcx, rax
    shl rcx, 17
    xor rax, rcx
    mov [rng_state], rax
    shr rax, 11                         ; the top 53 bits, as a fraction
    cvtsi2sd xmm0, rax
    mulsd xmm0, [two_to_minus_53]
    ret

; sample: rax ← an index drawn from softmax(z/τ).
;   rdi z   rsi V   rdx room for V doubles   xmm0 τ ≥ 0
; Changes rcx, xmm0–xmm7.
sample:
    xorpd xmm1, xmm1
    ucomisd xmm0, xmm1
    je argmax                           ; τ = 0: the largest
    push rbx
    movsd xmm6, xmm0                    ; τ
    movsd xmm7, [rdi]
    mov ecx, 1
.max:
    cmp rcx, rsi
    jae .weights
    maxsd xmm7, [rdi + rcx*8]
    inc rcx
    jmp .max
.weights:
    xorpd xmm5, xmm5
    xor ebx, ebx
.weigh:                                 ; cumulative sums of exp((zₐ − max z)/τ)
    movsd xmm0, [rdi + rbx*8]
    subsd xmm0, xmm7
    divsd xmm0, xmm6
    call exp
    addsd xmm5, xmm0
    movsd [rdx + rbx*8], xmm5
    inc rbx
    cmp rbx, rsi
    jb .weigh
    call uniform
    mulsd xmm0, xmm5                    ; u·Σ
    xor eax, eax
.find:
    comisd xmm0, [rdx + rax*8]
    jb .found
    inc rax
    cmp rax, rsi
    jb .find
    dec rax                             ; rounding left nothing above u·Σ: the last
.found:
    pop rbx
    ret

section .data

align 8
two_to_minus_53:    dq 0x3CA0000000000000
rng_state:          dq 1
