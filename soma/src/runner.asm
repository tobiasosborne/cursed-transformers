; The runner: the part of the fixed layer that lets a transformer act.
;
; A request starts the context. The model writes the next token, always its likeliest
; (temperature 0); the runner checks the grammar and carries out what the tokens spell:
;
;     LOAD a b c          the runner appends the two digits of memory[abc]
;     STORE a b c v w     memory[abc] ← vw
;     REPLY v w           done, with the outcome vw
;     FAIL                done, with no result
;
; A non-digit where a digit is due, or a digit (or PAD) where an operation is due, is the
; fault "malformed". A context that would grow past LIMIT tokens is the fault "overrun":
; it is checked before the model is asked for each token, and before a LOAD's two answer
; tokens are appended. This is `run!` in ref/machine.jl, exactly.
;
; Token ids here count from 0, as everywhere in the assembly: hexadecimal digit d is
; token d, and the words follow (ref/machine.jl counts from 1).
;
; The whole context is recomputed for every token (there is no cache). The model sees at
; most LIMIT − 1 tokens, so its context length T must be at least that.
; Needs gpt_forward and argmax (gpt.asm).

bits 64
default rel

LIMIT           equ 97                  ; the longest transcript, in tokens
MEMORY_BYTES    equ 4096

TOK_OPEN        equ 16
TOK_READ        equ 17
TOK_CLOSE       equ 18
TOK_LOAD        equ 19
TOK_STORE       equ 20
TOK_REPLY       equ 21
TOK_FAIL        equ 22
TOK_PAD         equ 23

OUT_FAIL        equ -1                  ; outcomes that are not a reply 0…255
OUT_MALFORMED   equ -2
OUT_OVERRUN     equ -3

section .text

; run_request: the model serves one request.
;   rdi the gene   rsi memory (MEMORY_BYTES)   rdx the transcript: room for LIMIT dwords,
;   holding the request   rcx the request's length   r8 workspace for gpt_forward (LIMIT − 1 tokens)
; Returns rax the outcome (0…255, OUT_FAIL, OUT_MALFORMED or OUT_OVERRUN), rdx the length
; of the transcript. Keeps rbx, rbp, r12–r15; changes every other register.
run_request:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r15, rdi                        ; the gene
    mov r14, rsi                        ; memory
    mov r12, rdx                        ; the transcript
    mov r13, rcx                        ; its length
    mov rbx, r8                         ; the workspace
    mov rbp, rsp                        ; a fault unwinds to here from any depth

.serve:
    call .ask                           ; an operation
    cmp eax, TOK_LOAD
    je .load
    cmp eax, TOK_STORE
    je .store
    cmp eax, TOK_REPLY
    je .reply
    cmp eax, TOK_FAIL
    je .fail
    jmp .malformed

.load:
    mov ecx, 3
    call .number                        ; the address
    lea rcx, [r13 + 2]
    cmp rcx, LIMIT
    ja .overrun                         ; no room for the answer
    movzx eax, byte [r14 + rax]
    mov ecx, eax
    shr ecx, 4
    mov [r12 + r13*4], ecx              ; the high digit
    and eax, 15
    mov [r12 + r13*4 + 4], eax          ; the low digit
    add r13, 2
    jmp .serve

.store:
    mov ecx, 3
    call .number                        ; the address
    push rax
    mov ecx, 2
    call .number                        ; the value
    pop rcx
    mov [r14 + rcx], al
    jmp .serve

.reply:
    mov ecx, 2
    call .number                        ; the outcome
    jmp .exit

.fail:
    mov rax, OUT_FAIL
    jmp .exit
.malformed:
    mov rax, OUT_MALFORMED
    jmp .exit
.overrun:
    mov rax, OUT_OVERRUN
.exit:
    mov rsp, rbp
    mov rdx, r13
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; .number: rax ← a number of ecx digits written by the model; a fault if one is not a digit.
.number:
    push rcx                            ; the digits still to come
    push 0                              ; the number so far
.digit:
    call .ask
    cmp eax, 15
    ja .malformed
    mov rcx, [rsp]
    shl rcx, 4
    or rcx, rax
    mov [rsp], rcx
    dec qword [rsp + 8]
    jnz .digit
    pop rax
    pop rcx
    ret

; .ask: eax ← the model's likeliest next token, appended to the transcript.
.ask:
    cmp r13, LIMIT
    jae .overrun                        ; no room for it
    mov rdi, r15
    mov rsi, r12
    mov rdx, r13
    mov rcx, rbx
    call gpt_forward
    mov rsi, [r15 + G_V]
    lea rcx, [r13 - 1]
    imul rcx, rsi
    lea rdi, [rax + rcx*8]              ; the logits after the last token
    call argmax
    mov [r12 + r13*4], eax
    inc r13
    ret
