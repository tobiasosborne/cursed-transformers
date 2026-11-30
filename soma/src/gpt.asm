; The transformer: the forward pass of PicoGPT, in x86-64 assembly.
;
;   tokens ─embed→ X ─block→ ⋯ ─block→ X ─LayerNorm→ ─affine→ Z
;
; A block makes two residual updates of the stream X ∈ ℝ^{D×n}, one column per token:
;
;   Â = LN₁(X),   Q, K, V = Wq Â + bq, Wk Â + bk, Wv Â + bv,
;   X ← X + Wo mix(attention(Q, K), V) + bo                      tokens talk
;   F̂ = LN₂(X),   X ← X + W2 relu(W1 F̂ + b1) + b2                each token thinks
;
; A model is a "gene": a header of eight 64-bit integers, then every parameter as one
; vector θ of doubles, then the positional code P (D×T):
;
;   magic  V  D  H  F  L  T  p   |   θ[p]   |   P[D·T]
;
; θ is in PicoGPT's order, every matrix column-major:
;
;   E;   per block: γ1 β1 Wq bq Wk bk Wv bv Wo bo γ2 β2 W1 b1 W2 b2;   γf βf Wout bout.
;
; The forward pass walks a cursor through θ in exactly this order and never looks back.
;
; Arithmetic is scalar SSE2 in double precision. Arrays are column-major. Token ids are
; 32-bit and count from 0. Needs exp (exp.asm).

bits 64
default rel

%define G_V     8                       ; offsets into the gene's header
%define G_D     16
%define G_H     24
%define G_F     32
%define G_L     40
%define G_T     48
%define G_P     56
%define G_THETA 64

section .text

; ─────────────────────────────────────────────────────────────────────────────────────────
; affine: Y = W X + b 1ᵀ, the same affine map on every column.
;   rdi Y (m×n)   rsi W (m×k)   rdx b (m)   rcx X (k×n)   r8 m   r9 k   r10 n
; Changes rax, rcx, rdi, r10, r11, xmm0, xmm1.
affine:
    push rbx
.column:
    xor eax, eax
.bias:                                  ; y = b
    movsd xmm0, [rdx + rax*8]
    movsd [rdi + rax*8], xmm0
    inc rax
    cmp rax, r8
    jb .bias
    mov r11, rsi                        ; column j of W
    xor ebx, ebx                        ; j
.term:                                  ; y += W[:, j] x_j
    movsd xmm1, [rcx + rbx*8]
    xor eax, eax
.row:
    movsd xmm0, [r11 + rax*8]
    mulsd xmm0, xmm1
    addsd xmm0, [rdi + rax*8]
    movsd [rdi + rax*8], xmm0
    inc rax
    cmp rax, r8
    jb .row
    lea r11, [r11 + r8*8]
    inc rbx
    cmp rbx, r9
    jb .term
    lea rdi, [rdi + r8*8]               ; the next column of Y
    lea rcx, [rcx + r9*8]               ; the next column of X
    dec r10
    jnz .column
    pop rbx
    ret

; ─────────────────────────────────────────────────────────────────────────────────────────
; layernorm: column by column, y = γ ⊙ x̃/σ + β, where x̃ = x − mean(x) is the projection
; of x orthogonal to 1 and σ² = |x̃|²/D + ε, so x̃/σ lies just inside the sphere of radius √D.
;   rdi Y   rsi X   rdx γ   rcx β   r8 D   r9 n
; Changes rax, rsi, rdi, r9, xmm0–xmm2, xmm5.
layernorm:
    cvtsi2sd xmm5, r8                   ; D
.column:
    xorpd xmm0, xmm0
    xor eax, eax
.sum:
    addsd xmm0, [rsi + rax*8]
    inc rax
    cmp rax, r8
    jb .sum
    divsd xmm0, xmm5                    ; mean(x)
    xorpd xmm1, xmm1
    xor eax, eax
.centre:
    movsd xmm2, [rsi + rax*8]
    subsd xmm2, xmm0
    movsd [rdi + rax*8], xmm2           ; x̃, kept in Y for the moment
    mulsd xmm2, xmm2
    addsd xmm1, xmm2
    inc rax
    cmp rax, r8
    jb .centre
    divsd xmm1, xmm5
    addsd xmm1, [ln_eps]
    sqrtsd xmm1, xmm1                   ; σ
    xor eax, eax
.scale:
    movsd xmm2, [rdi + rax*8]
    divsd xmm2, xmm1
    mulsd xmm2, [rdx + rax*8]
    addsd xmm2, [rcx + rax*8]
    movsd [rdi + rax*8], xmm2
    inc rax
    cmp rax, r8
    jb .scale
    lea rsi, [rsi + r8*8]
    lea rdi, [rdi + r8*8]
    dec r9
    jnz .column
    ret

; ─────────────────────────────────────────────────────────────────────────────────────────
; attention_mix: O = mix(attention(Q, K), V), the one place where tokens meet.
;
; The D rows split into H heads of d = D/H rows. Within a head, token i reads from the
; tokens j ≤ i of its past:
;
;   sⱼ = qᵢ⋅kⱼ / √d,     aⱼ = exp(sⱼ − max s) / Σ,     oᵢ = Σⱼ aⱼ vⱼ.
;
; The causal mask is the range of the loop: j never exceeds i.
;   rdi O   rsi Q   rdx K   rcx V   r8 D   r9 n   r10 H   r11 s (room for n doubles)
; Changes rax, rcx, rdx, rsi, rdi, r8, r10, xmm0–xmm7.
attention_mix:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    push rdx
    mov rax, r8
    xor edx, edx
    div r10
    mov rbx, rax                        ; d = D/H
    pop rdx
    cvtsi2sd xmm0, rbx
    sqrtsd xmm0, xmm0
    movsd xmm6, [one]
    divsd xmm6, xmm0                    ; 1/√d
    shl r8, 3                           ; 8D: the bytes from one column to the next
.head:                                  ; rdi, rsi, rdx, rcx point at this head's rows
    xor r12d, r12d                      ; i
    mov r14, rsi                        ; qᵢ
    mov rbp, rdi                        ; oᵢ
.query:
    mov r15, rdx                        ; kⱼ
    xor r13d, r13d                      ; j
.score:                                 ; sⱼ = qᵢ⋅kⱼ/√d for j ≤ i, and their maximum
    xorpd xmm0, xmm0
    xor eax, eax
.dot:
    movsd xmm1, [r14 + rax*8]
    mulsd xmm1, [r15 + rax*8]
    addsd xmm0, xmm1
    inc rax
    cmp rax, rbx
    jb .dot
    mulsd xmm0, xmm6
    movsd [r11 + r13*8], xmm0
    test r13, r13
    jnz .larger
    movsd xmm7, xmm0
.larger:
    maxsd xmm7, xmm0
    add r15, r8
    inc r13
    cmp r13, r12
    jbe .score
    xorpd xmm5, xmm5
    xor r13d, r13d
.weigh:                                 ; exp(sⱼ − max s), and their sum
    movsd xmm0, [r11 + r13*8]
    subsd xmm0, xmm7
    call exp
    movsd [r11 + r13*8], xmm0
    addsd xmm5, xmm0
    inc r13
    cmp r13, r12
    jbe .weigh
    xor eax, eax
.clear:                                 ; oᵢ = 0
    mov qword [rbp + rax*8], 0
    inc rax
    cmp rax, rbx
    jb .clear
    mov r15, rcx                        ; vⱼ
    xor r13d, r13d
.mix:                                   ; oᵢ += aⱼ vⱼ
    movsd xmm1, [r11 + r13*8]
    divsd xmm1, xmm5                    ; aⱼ
    xor eax, eax
.axpy:
    movsd xmm0, [r15 + rax*8]
    mulsd xmm0, xmm1
    addsd xmm0, [rbp + rax*8]
    movsd [rbp + rax*8], xmm0
    inc rax
    cmp rax, rbx
    jb .axpy
    add r15, r8
    inc r13
    cmp r13, r12
    jbe .mix
    add r14, r8                         ; the next query
    add rbp, r8
    inc r12
    cmp r12, r9
    jb .query
    lea rdi, [rdi + rbx*8]              ; the next head: d rows further down
    lea rsi, [rsi + rbx*8]
    lea rdx, [rdx + rbx*8]
    lea rcx, [rcx + rbx*8]
    dec r10
    jnz .head
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ─────────────────────────────────────────────────────────────────────────────────────────
; gpt_forward: token ids to logits.
;   rdi the gene   rsi tokens (n dwords, counted from 0)   rdx n, 1 ≤ n ≤ T
;   rcx workspace of at least gpt_workspace bytes
; Returns rax → Z (V×n): column t scores the candidates for the token after token t.
; Keeps rbx, rbp, r12–r15; changes every other register.
;
; The workspace is cut into seven D×n arrays, then U (F×n), Z (V×n) and s (n).

%define L_V     qword [rbp - 8]         ; the shape
%define L_D     qword [rbp - 16]
%define L_H     qword [rbp - 24]
%define L_F     qword [rbp - 32]
%define L_L     qword [rbp - 40]
%define L_X     qword [rbp - 48]        ; the stream
%define L_N     qword [rbp - 56]        ; its normalised copy (Â, F̂)
%define L_Q     qword [rbp - 64]
%define L_K     qword [rbp - 72]
%define L_VAL   qword [rbp - 80]        ; the values V
%define L_O     qword [rbp - 88]
%define L_Y     qword [rbp - 96]        ; the update a branch proposes
%define L_U     qword [rbp - 104]       ; the hidden layer
%define L_Z     qword [rbp - 112]
%define L_S     qword [rbp - 120]
%define L_D8    qword [rbp - 128]       ; sizes in bytes: a column of the stream,
%define L_DD8   qword [rbp - 136]       ; a D×D matrix,
%define L_DF8   qword [rbp - 144]       ; a D×F matrix
%define L_FRAME 144

gpt_forward:
    push rbp
    mov rbp, rsp
    sub rsp, L_FRAME
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12, rdi                        ; the gene
    mov r14, rdx                        ; n
    mov rbx, rsi                        ; the tokens

    mov rax, [r12 + G_V]
    mov L_V, rax
    mov rax, [r12 + G_H]
    mov L_H, rax
    mov rax, [r12 + G_F]
    mov L_F, rax
    mov rax, [r12 + G_L]
    mov L_L, rax
    mov rax, [r12 + G_D]
    mov L_D, rax
    shl rax, 3
    mov L_D8, rax
    mov rdx, rax
    imul rdx, L_D
    mov L_DD8, rdx
    mov rdx, rax
    imul rdx, L_F
    mov L_DF8, rdx

    imul rax, r14                       ; the bytes of a D×n array
    mov L_X, rcx
    add rcx, rax
    mov L_N, rcx
    add rcx, rax
    mov L_Q, rcx
    add rcx, rax
    mov L_K, rcx
    add rcx, rax
    mov L_VAL, rcx
    add rcx, rax
    mov L_O, rcx
    add rcx, rax
    mov L_Y, rcx
    add rcx, rax
    mov L_U, rcx
    mov rax, L_F
    imul rax, r14
    lea rcx, [rcx + rax*8]
    mov L_Z, rcx
    mov rax, L_V
    imul rax, r14
    lea rcx, [rcx + rax*8]
    mov L_S, rcx

    lea r13, [r12 + G_THETA]            ; the cursor into θ, now at E
    mov rax, [r12 + G_P]
    lea r8, [r13 + rax*8]               ; P[:, t]

    ; embed: X[:, t] = E[:, xₜ] + P[:, t]
    mov rdi, L_X
    mov r9, L_D
    mov rcx, r14
.embed:
    mov eax, [rbx]
    imul rax, L_D8
    lea rsi, [r13 + rax]                ; E[:, xₜ]
    xor eax, eax
.embed_row:
    movsd xmm0, [rsi + rax*8]
    addsd xmm0, [r8 + rax*8]
    movsd [rdi + rax*8], xmm0
    inc rax
    cmp rax, r9
    jb .embed_row
    add rbx, 4
    lea rdi, [rdi + r9*8]
    lea r8, [r8 + r9*8]
    dec rcx
    jnz .embed
    mov rax, L_D8
    imul rax, L_V
    add r13, rax                        ; past E

    mov rbx, L_L                        ; blocks still to run
    test rbx, rbx
    jz .readout
.block:
    call .normalise                     ; Â = LN₁(X)
    mov rdi, L_Q
    call .project                       ; Q = Wq Â + bq
    mov rdi, L_K
    call .project                       ; K = Wk Â + bk
    mov rdi, L_VAL
    call .project                       ; V = Wv Â + bv
    mov rdi, L_O
    mov rsi, L_Q
    mov rdx, L_K
    mov rcx, L_VAL
    mov r8, L_D
    mov r9, r14
    mov r10, L_H
    mov r11, L_S
    call attention_mix                  ; O = mix(attention(Q, K), V)
    mov rdi, L_Y
    mov rcx, L_O
    call .square                        ; Y = Wo O + bo
    call .add                           ; X ← X + Y

    call .normalise                     ; F̂ = LN₂(X)
    mov rdi, L_U
    mov rsi, r13
    mov rdx, r13
    add rdx, L_DF8
    mov rcx, L_N
    mov r8, L_F
    mov r9, L_D
    mov r10, r14
    call affine                         ; U = W1 F̂ + b1
    add r13, L_DF8
    mov rax, L_F
    lea r13, [r13 + rax*8]
    mov rdi, L_U
    mov rcx, L_F
    imul rcx, r14
    xorpd xmm1, xmm1
.relu:                                  ; R = max(U, 0), in place
    movsd xmm0, [rdi]
    maxsd xmm0, xmm1
    movsd [rdi], xmm0
    add rdi, 8
    dec rcx
    jnz .relu
    mov rdi, L_Y
    mov rsi, r13
    mov rdx, r13
    add rdx, L_DF8
    mov rcx, L_U
    mov r8, L_D
    mov r9, L_F
    mov r10, r14
    call affine                         ; Y = W2 R + b2
    add r13, L_DF8
    add r13, L_D8
    call .add                           ; X ← X + Y
    dec rbx
    jnz .block

.readout:
    call .normalise                     ; LN_f(X)
    mov rdi, L_Z
    mov rsi, r13
    mov rax, L_V
    imul rax, L_D8
    lea rdx, [r13 + rax]
    mov rcx, L_N
    mov r8, L_V
    mov r9, L_D
    mov r10, r14
    call affine                         ; Z = Wout LN_f(X) + bout
    mov rax, L_Z
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    leave
    ret

; The steps a block repeats. They use the frame of gpt_forward and move the cursor on.

.normalise:                             ; the normalised copy of X, with the next γ, β of θ
    mov rdi, L_N
    mov rsi, L_X
    mov rdx, r13
    mov rcx, r13
    add rcx, L_D8
    mov r8, L_D
    mov r9, r14
    call layernorm
    mov rax, L_D8
    lea r13, [r13 + rax*2]
    ret

.project:                               ; rdi ← W Â + b, with the next D×D W and b of θ
    mov rcx, L_N
.square:                                ; the same, of the array at rcx
    mov rsi, r13
    mov rdx, r13
    add rdx, L_DD8
    mov r8, L_D
    mov r9, L_D
    mov r10, r14
    call affine
    add r13, L_DD8
    add r13, L_D8
    ret

.add:                                   ; X ← X + Y
    mov rdi, L_X
    mov rsi, L_Y
    mov rcx, L_D
    imul rcx, r14
.add_entry:
    movsd xmm0, [rdi]
    addsd xmm0, [rsi]
    movsd [rdi], xmm0
    add rdi, 8
    add rsi, 8
    dec rcx
    jnz .add_entry
    ret

; ─────────────────────────────────────────────────────────────────────────────────────────
; gpt_workspace: rax ← the bytes gpt_forward needs for n tokens, 8n(7D + F + V + 1).
;   rdi the gene   rsi n
gpt_workspace:
    mov rax, [rdi + G_D]
    imul rax, 7
    add rax, [rdi + G_F]
    add rax, [rdi + G_V]
    inc rax
    imul rax, rsi
    shl rax, 3
    ret

; ─────────────────────────────────────────────────────────────────────────────────────────
; argmax: rax ← the index of the largest of n doubles (the first, among equals).
;   rdi z   rsi n
; Changes rcx, xmm0.
argmax:
    xor eax, eax
    movsd xmm0, [rdi]
    mov ecx, 1
.next:
    cmp rcx, rsi
    jae .done
    comisd xmm0, [rdi + rcx*8]
    jae .keep
    movsd xmm0, [rdi + rcx*8]
    mov rax, rcx
.keep:
    inc rcx
    jmp .next
.done:
    ret

section .data

align 8
one:        dq 0x3FF0000000000000       ; 1
ln_eps:     dq 0x3EE4F8B588E368F1       ; ε = 1e-5, as in PicoGPT
