; The runner for the many-agent machine. Included by the host and boot programs
; for make os-host-test and make os-boot-test. Tokens count from zero here.

bits 64
default rel

OS_PAGE     equ 4096
OS_BYTES    equ 10 * OS_PAGE
OS_STEPS    equ 256
OS_PIDS     equ 8
SCHEDULER   equ 1 * OS_PAGE
PROCESS     equ 2 * OS_PAGE
MEMORY      equ 3 * OS_PAGE
CACHE       equ 4 * OS_PAGE
DRIVER      equ 6 * OS_PAGE
FRAMES      equ 8 * OS_PAGE

T_OPEN      equ 16
T_READ      equ 17
T_CLOSE     equ 18
T_LOAD      equ 19
T_STORE     equ 20
T_REPLY     equ 21
T_FAIL      equ 22
T_COPY      equ 24
T_SEND      equ 25
T_TRAP      equ 26
T_PICK      equ 27
T_SPAWN     equ 28
T_EXIT      equ 29
T_EXEC      equ 30
T_FAULT     equ 31
T_BACK      equ 32
T_FREE      equ 33
T_FRAME     equ 34
T_EVICT     equ 35
T_DISK      equ 36
T_PUT       equ 37

O_FAIL      equ -1
O_MALFORMED equ -2
O_OVERRUN   equ -3
O_FORBIDDEN equ -4

A_DISPATCH  equ 0
A_SCHEDULER equ 1
A_PROCESS   equ 2
A_MEMORY    equ 3
A_CACHE     equ 4
A_FS        equ 5
A_DRIVER    equ 6
A_LOADER    equ 7
A_FRAME     equ 8

; A record is reserved at request entry, so the parent is printed before its children.
; The allowed SEND graph has at most three edges: process -> loader -> memory -> leaf.
; At the limits below a node can start at most 24, 10 and 28 children, respectively:
; each SEND consumes at least 3, 6 and 2 tokens, plus at least one answer token
; except on the last SEND. The whole tree fits in 8192 records.
R_DEPTH     equ 0
R_AGENT     equ 4
R_OUTCOME   equ 8
R_LENGTH    equ 12
R_TOKENS    equ 16
R_SIZE      equ R_TOKENS + 97 * 4
R_COUNT     equ 8192

section .text

; os_request: serve a top-level service and print its tree of requests.
; rdi points to the service and its sent digits as dwords. The first word must be
; a service. Returns the signed outcome in rax (a zero-based token for TRAP).
os_request:
    push rbx
    push r12
    mov dword [os_records_used], 0
    xor esi, esi
    call os_run
    mov r12, rax
    lea rbx, [os_records]
.trace:
    mov rdi, rbx
    call os_trace_request
    add rbx, R_SIZE
    mov eax, [os_records_used]
    imul eax, R_SIZE
    lea rcx, [os_records]
    add rcx, rax
    cmp rbx, rcx
    jb .trace
    mov rax, r12
    pop r12
    pop rbx
    ret

; os_run: serve a request at depth esi. A nested request copies its input into
; a fresh record. It can reuse the GPT workspace after the forward pass finishes.
os_run:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov rbp, rsp
    sub rsp, 16                         ; limit and allowed SEND mask
    mov eax, [os_records_used]
    inc dword [os_records_used]
    inc dword [os_request_count]
    imul eax, R_SIZE
    lea r12, [os_records + R_TOKENS]
    add r12, rax
    mov [r12 + R_DEPTH - R_TOKENS], esi

    mov eax, [rdi]
    lea rdx, [os_services - T_OPEN*2]
    lea rdx, [rdx + rax*2]
    movzx ebx, byte [rdx]
    mov [r12 + R_AGENT - R_TOKENS], ebx
    movzx r13d, byte [rdx + 1]
    inc r13d
    mov rcx, r13
    mov rsi, rdi
    mov rdi, r12
    rep movsd

    lea rcx, [os_models]
    mov r15, [rcx + rbx*8]
    lea rcx, [os_limits]
    movzx ecx, byte [rcx + rbx]
    mov rax, [r15 + G_T]
    inc rax
    cmp rcx, rax
    cmova rcx, rax                      ; older genes may have less context
    mov [rbp - 8], rcx
    lea rcx, [os_send_masks]
    mov rcx, [rcx + rbx*8]
    mov [rbp - 16], rcx
    mov r14d, ebx
    shl r14d, 12
    lea rcx, [os_memory]
    add r14, rcx

    cmp ebx, A_DISPATCH
    je .decision
    cmp ebx, A_SCHEDULER
    je .decision
    cmp ebx, A_CACHE
    je .decision
    cmp ebx, A_FRAME
    je .decision

.serve:
    call .ask
    cmp eax, T_LOAD
    je .load
    cmp eax, T_STORE
    je .store
    cmp eax, T_COPY
    je .copy
    cmp eax, T_SEND
    je .send
    cmp eax, T_REPLY
    je .reply
    cmp eax, T_FAIL
    je .fail
    jmp .malformed

.load:
    mov ecx, 3
    call .number
    movzx eax, byte [r14 + rax]
    call .append_byte
    jmp .serve

.store:
    mov ecx, 3
    call .number
    push rax
    mov ecx, 2
    call .number
    pop rsi
    mov [r14 + rsi], al
    mov edi, ebx
    call os_after_store
    jmp .serve

.copy:
    mov ecx, 3
    call .number
    push rax
    mov ecx, 3
    call .number
    pop rdx
    cmp ebx, A_DRIVER
    jne .forbidden
    cmp edx, 0x900
    jb .forbidden
    cmp edx, 0x9ff
    ja .forbidden
    cmp eax, 0x800
    jb .forbidden
    cmp eax, 0x8ff
    ja .forbidden
    shl edx, 4
    shl eax, 4
    lea rcx, [os_memory]
    movdqu xmm0, [rcx + rdx]
    movdqu [rcx + rax], xmm0
    jmp .serve

.send:
    call .ask
    cmp eax, T_PUT
    ja .forbidden
    bt qword [rbp - 16], rax
    jnc .forbidden
    lea rdx, [os_services - T_OPEN*2]
    movzx ecx, byte [rdx + rax*2 + 1]
    lea rdx, [r12 + r13*4 - 4]           ; first word of the nested request
    push rdx
    push rcx                            ; digit count for validation
    push rcx                            ; digits still to ask for
    test ecx, ecx
    jz .post
.send_digit:
    call .ask                           ; collect every digit before checking the grammar
    dec qword [rsp]
    jnz .send_digit
.post:
    add rsp, 8
    pop rdx
    pop rdi
.check_digits:
    test edx, edx
    jz .post_checked
    cmp dword [rdi + rdx*4], 15
    ja .malformed
    dec edx
    jmp .check_digits
.post_checked:
    mov esi, [r12 + R_DEPTH - R_TOKENS]
    inc esi
    call os_run                         ; serve it even if the answer will not fit
    test rax, rax
    js .post_failure
    call .append_byte
    jmp .serve
.post_failure:
    cmp r13, [rbp - 8]
    jae .overrun
    mov dword [r12 + r13*4], T_FAIL
    inc r13
    jmp .serve

.reply:
    mov ecx, 2
    call .number
    jmp .done
.fail:
    mov rax, O_FAIL
    jmp .done
.malformed:
    mov rax, O_MALFORMED
    jmp .done
.overrun:
    mov rax, O_OVERRUN
    jmp .done
.forbidden:
    mov rax, O_FORBIDDEN
.done:
    mov [r12 + R_OUTCOME - R_TOKENS], eax
    mov [r12 + R_LENGTH - R_TOKENS], r13d
    mov rsp, rbp
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

.append_byte:
    lea rcx, [r13 + 2]
    cmp rcx, [rbp - 8]
    ja .overrun
    mov ecx, eax
    shr ecx, 4
    and eax, 15
    mov [r12 + r13*4], ecx
    mov [r12 + r13*4 + 4], eax
    add r13, 2
    ret

.number:
    push rcx
    push 0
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

.ask:
    cmp r13, [rbp - 8]
    jae .overrun
    call .logits
    call argmax
    mov [r12 + r13*4], eax
    inc r13
    ret

.logits:
    mov rdi, r15
    mov rsi, r12
    mov rdx, r13
    lea rcx, [workspace]
    call gpt_forward
    mov rsi, [r15 + G_V]
    lea rcx, [r13 - 1]
    imul rcx, rsi
    lea rdi, [rax + rcx*8]
    ret

.decision:
    cmp ebx, A_DISPATCH
    jne .present
    lea r8, [os_trap_options]
    mov edx, 0xff
    call .choose
    jmp .done

.present:
    ; Build the request and a mask over the eight pids or frames from the
    ; same digits. A set bit names an entry in the ordered options table.
    cmp ebx, A_FRAME
    je .rows
    movzx eax, byte [r14]
    and eax, 15
    mov [r12 + r13*4], eax
    inc r13
.rows:
    xor ecx, ecx
    xor edx, edx
    lea r8, [os_memory + MEMORY + 0x202]
    cmp ebx, A_SCHEDULER
    jne .row
    lea r8, [os_memory + PROCESS]
.row:
    cmp ebx, A_FRAME
    je .frame
    cmp ebx, A_CACHE
    je .cache
    movzx eax, byte [r8]
    and eax, 15
    jmp .ready
.cache:
    xor eax, eax
    cmp byte [r8 + 1], 1
    jne .ready
    cmp byte [r8], 0
    setne al
.ready:
    cmp eax, 1
    jmp .mask
.frame:
    movzx eax, byte [r8 + 1]
    and eax, 15
.mask:
    jne .row_done
    bts edx, ecx
.row_done:
    mov [r12 + r13*4], eax
    inc r13
    add r8, 16
    inc ecx
    cmp ecx, 8
    jb .row
    test edx, edx
    jz .fail
    lea r8, [os_digits]
    call .choose
    cmp ebx, A_CACHE
    je .remember_cache
    cmp ebx, A_SCHEDULER
    jne .done
    push rax
    lea r8, [os_digits]
    mov edx, 0xfffe                     ; slice 1…15
    call .choose
    pop rcx
    mov [r14], cl
    mov [r14 + 1], al
    shl ecx, 4
    or eax, ecx
    jmp .done
.remember_cache:
    mov [r14], al
    jmp .done

; r8 is the ordered options table, edx a nonempty mask of table entries.
; The table is sorted by token, so equal scores keep the lower token id.
.choose:
    push r8
    push rdx
    call .logits
    pop rdx
    pop r8
    bsf ecx, edx
    btr edx, ecx
    movzx eax, byte [r8 + rcx]
    movsd xmm0, [rdi + rax*8]
.candidate:
    test edx, edx
    jz .chosen
    bsf ecx, edx
    btr edx, ecx
    movzx ecx, byte [r8 + rcx]
    comisd xmm0, [rdi + rcx*8]
    jae .candidate
    movsd xmm0, [rdi + rcx*8]
    mov eax, ecx
    jmp .candidate
.chosen:
    mov [r12 + r13*4], eax
    inc r13
    ret

section .data

; The entries are agent and number of sent digits, in service token order.
os_services:
    db A_FS, 3, A_FS, 2, A_FS, 2        ; OPEN, READ, CLOSE
    times 7 dw 0                        ; unused token slots, LOAD through SEND
    db A_DISPATCH, 1, A_SCHEDULER, 0   ; TRAP, PICK
    db A_PROCESS, 1, A_PROCESS, 3      ; SPAWN, EXIT
    db A_LOADER, 2, A_MEMORY, 2        ; EXEC, FAULT
    db A_MEMORY, 4, A_MEMORY, 1        ; BACK, FREE
    db A_FRAME, 0, A_CACHE, 0          ; FRAME, EVICT
    db A_DRIVER, 3, A_DRIVER, 2        ; DISK, PUT
os_limits:
    db 3, 12, 71, 84, 11, 97, 18, 62, 10
os_send_masks:
    dq 0, 0, (1 << T_EXEC) | (1 << T_FREE), (1 << T_FRAME) | (1 << T_EVICT) | (1 << T_DISK)
    dq 0, 0, 0, (1 << T_BACK), 0
os_trap_options:
    db T_OPEN, T_READ, T_CLOSE, T_PICK, T_SPAWN, T_EXIT, T_FAULT, T_PUT
os_digits:
    db 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15

section .bss

alignb 16
os_memory:       resb OS_BYTES
os_records:      resb R_SIZE * R_COUNT
os_records_used: resd 1
os_request_count: resd 1
