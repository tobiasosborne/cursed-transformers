; The fixed layer around the agents: boot, the small processor, traps and the
; console. Build with make os-smoke-host-test or make os-boot-test.

%ifndef OS_BOOT_IMAGE
    %define OS_BOOT_IMAGE "build/m2/boot.img"
%endif

OP_SYS  equ 0
OP_LDI  equ 1
OP_LD   equ 2
OP_ST   equ 3
OP_ADD  equ 4
OP_ADDI equ 5
OP_JMP  equ 6
OP_JF   equ 7
OP_JNZ  equ 8

CTX_PC   equ 0
CTX_ACC  equ 1
CTX_FAIL equ 2
CTX_SIZE equ 4

section .text

os_main:
    cld
    lea rsi, [os_image]
    lea rdi, [os_memory]
    mov ecx, OS_BYTES / 8
    rep movsq
    xor edi, edi
    call os_spawn
    call os_pick
.step:
    cmp dword [os_current], 0
    jl .done
    cmp dword [os_steps], OS_STEPS
    jae .done
    inc dword [os_steps]
    cmp dword [os_slice], 0
    je .timer
    call os_instruction
    jmp .step
.timer:
    mov edi, 'T'
    mov esi, -1
    mov edx, -1
    call os_trace_step
    mov edi, 8
    xor edx, edx                        ; page for a trap other than a fault
    call os_trap
    jmp .step
.done:
    lea rdi, [trace_finished]
    lea rax, [trace_budget]
    cmp dword [os_current], 0
    cmovge rdi, rax
    mov esi, [os_steps]
    jmp os_trace_end

; A STORE to the driver doorbell of exactly 01 writes the data byte to the
; current process's output. With no process running, the doorbell still clears.
; edi is the agent's space, esi the address within it.
os_after_store:
    cmp edi, A_DRIVER
    jne .done
    cmp esi, 1
    jne .done
    cmp byte [os_memory + DRIVER + 1], 1
    jne .done
    mov byte [os_memory + DRIVER + 1], 0
    mov eax, [os_current]
    test eax, eax
    js .done
    shl eax, 8
    mov al, [os_memory + DRIVER]
    mov ecx, [os_console_count]
    lea rdx, [os_console_events]
    mov [rdx + rcx*2], ax
    inc dword [os_console_count]
.done:
    ret

os_pick:
    push T_PICK
    mov rdi, rsp
    call os_request
    add rsp, 8
    test rax, rax
    js .finished
    mov ecx, eax
    shr ecx, 4
    and eax, 15
    mov [os_current], ecx
    mov [os_slice], eax
    ret
.finished:
    mov dword [os_current], -1
    mov dword [os_slice], 0
    ret

; edi is the program. Return the new pid, or FAIL.
os_spawn:
    and edi, 15
    sub rsp, 8
    mov dword [rsp], T_SPAWN
    mov [rsp + 4], edi
    mov rdi, rsp
    call os_request
    add rsp, 8
    cmp rax, OS_PIDS
    jae .failed
    lea rcx, [os_contexts]
    mov dword [rcx + rax*CTX_SIZE], 0
    ret
.failed:
    mov rax, O_FAIL
    ret

; edi is the pid, esi its exit code. Choose the next process after EXIT.
os_exit_process:
    sub rsp, 16
    mov dword [rsp], T_EXIT
    mov [rsp + 4], edi
    mov eax, esi
    shr eax, 4
    and esi, 15
    mov [rsp + 8], eax
    mov [rsp + 12], esi
    mov rdi, rsp
    call os_request
    add rsp, 16
    jmp os_pick

; edi is the trap number, edx the page (zero except for a page fault).
os_trap:
    push rbx
    push r12
    push r13
    push r14
    sub rsp, 16
    mov ebx, [os_current]
    lea r12, [os_contexts]
    lea r12, [r12 + rbx*CTX_SIZE]
    movzx r13d, byte [r12 + CTX_ACC]
    mov r14d, edx
    mov dword [rsp], T_TRAP
    mov [rsp + 4], edi
    mov rdi, rsp
    call os_request
    cmp eax, T_PICK
    je .pick
    cmp eax, T_EXIT
    je .exit
    cmp eax, T_FAULT
    je .fault
    cmp eax, T_SPAWN
    je .spawn

    mov [rsp], eax
    mov ecx, r13d
    shr ecx, 4
    and r13d, 15
    mov [rsp + 4], ebx                  ; READ and CLOSE share this layout
    mov [rsp + 8], r13d
    cmp eax, T_OPEN
    je .open
    cmp eax, T_PUT
    je .put
    cmp eax, T_READ
    je .request
    cmp eax, T_CLOSE
    je .request
    mov rax, O_FAIL
    jmp .byte_result
.open:
    mov [rsp + 8], ecx
    mov [rsp + 12], r13d
    jmp .request
.put:
    mov [rsp + 4], ecx
.request:
    mov rdi, rsp
    call os_request
.byte_result:
    test rax, rax
    sets byte [r12 + CTX_FAIL]
    js .done
    mov [r12 + CTX_ACC], al
    jmp .done
.spawn:
    mov edi, r13d
    call os_spawn
    ; A bad model may return the caller's own pid. In that case the reference
    ; replaced the caller's context, and writes the result to the old one.
    cmp eax, ebx
    je .done
    jmp .byte_result
.pick:
    call os_pick
    jmp .done
.fault:
    mov edi, ebx
    mov esi, r14d
    shl esi, 4
    call os_address
    test rax, rax
    jnz .present
    mov dword [rsp], T_FAULT
    mov [rsp + 4], ebx
    mov [rsp + 8], r14d
    mov rdi, rsp
    call os_request
    test rax, rax
    jns .done
    mov r13d, 0xff
    jmp .exit
.present:
    cmp dword [rsp + 4], 8
    je .pick
    cmp dword [rsp + 4], 7
    je .done
    mov byte [r12 + CTX_FAIL], 1
    jmp .done
.exit:
    mov edi, ebx
    mov esi, r13d
    call os_exit_process
.done:
    add rsp, 16
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Translate a valid virtual byte address esi for pid edi.
; Return its physical address in rax, or zero to raise a page fault.
os_address:
    mov ecx, edi
    shl ecx, 4
    mov edx, esi
    shr edx, 4
    or ecx, edx
    lea rdx, [os_memory + MEMORY]
    movzx eax, byte [rdx + rcx]
    sub eax, 0x10
    cmp eax, 8
    jae .absent
    shl eax, 4
    mov ecx, esi
    and ecx, 15
    or eax, ecx
    lea rdx, [os_memory + FRAMES]
    add rax, rdx
    ret
.absent:
    xor eax, eax
    ret

os_instruction:
    push rbx
    push r12
    push r13
    push r14
    mov r13d, -1                        ; opcode and argument before a successful fetch
    mov r14d, -1
    mov ebx, [os_current]
    lea r12, [os_contexts]
    lea r12, [r12 + rbx*CTX_SIZE]
    movzx esi, byte [r12 + CTX_PC]
    cmp esi, 64
    jae .illegal
    test esi, 1
    jnz .illegal
    mov edi, ebx
    call os_address
    test rax, rax
    jz .page_fault
    movzx r13d, byte [rax]
    movzx r14d, byte [rax + 1]
    cmp r13d, OP_JNZ
    ja .illegal
    cmp r13d, OP_JMP
    jae .branch
    cmp r13d, OP_SYS
    je .check_sys
    cmp r13d, OP_LD
    jb .execute
    cmp r13d, OP_ADD
    ja .execute
    cmp r14d, 64
    jae .illegal
    mov edi, ebx
    mov esi, r14d
    call os_address
    test rax, rax
    jz .page_fault
    cmp r13d, OP_ST
    jne .execute
    mov ecx, ebx
    shl ecx, 4
    mov edx, r14d
    shr edx, 4
    or ecx, edx
    lea rdx, [os_memory + MEMORY + 0x100]
    cmp byte [rdx + rcx], 0
    jne .illegal
    jmp .execute
.check_sys:
    cmp r14d, 6
    ja .illegal
.execute:
    call .trace
    add byte [r12 + CTX_PC], 2
    dec dword [os_slice]
    cmp r13d, OP_SYS
    je .sys
    cmp r13d, OP_LDI
    je .load_imm
    cmp r13d, OP_LD
    je .load
    cmp r13d, OP_ST
    je .store
    cmp r13d, OP_ADD
    je .add
    cmp r13d, OP_ADDI
    je .add_imm
    jmp .done                          ; a branch whose condition was false
.sys:
    mov edi, r14d
    xor edx, edx
    call os_trap
    jmp .done
.load_imm:
    mov [r12 + CTX_ACC], r14b
    jmp .done
.load:
    mov al, [rax]
    mov [r12 + CTX_ACC], al
    jmp .done
.store:
    mov dl, [r12 + CTX_ACC]
    mov [rax], dl
    jmp .done
.add:
    mov r14b, [rax]
.add_imm:
    add [r12 + CTX_ACC], r14b
    jmp .done
.branch:
    cmp r13d, OP_JMP
    je .taken
    cmp r13d, OP_JF
    je .on_fail
    cmp byte [r12 + CTX_ACC], 0
    je .execute
    jmp .taken
.on_fail:
    cmp byte [r12 + CTX_FAIL], 0
    je .execute
.taken:
    cmp r14d, 64
    jae .illegal
    test r14d, 1
    jnz .illegal
    call .trace
    mov [r12 + CTX_PC], r14b
    dec dword [os_slice]
    jmp .done
.page_fault:
    mov r14d, esi
    shr r14d, 4
    lea edx, [r14 + 0x100]
    mov edi, 'I'
    mov esi, r13d
    call os_trace_step
    mov edx, r14d
    mov edi, 7
    call os_trap
    jmp .done
.illegal:
    call .trace
    mov edi, ebx
    mov esi, 0xff
    call os_exit_process
.done:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

.trace:
    push rax                            ; the data address for a successful walk
    mov edi, 'I'
    mov esi, r13d
    mov edx, r14d
    call os_trace_step
    pop rax
    ret

; edi is the event letter, esi the opcode, edx the operand. A negative field
; is unavailable, and 0x100 plus a page number denotes a page fault.
os_trace_step:
    push rbx
    push r12
    push r13
    push r14
    mov r13d, esi
    mov r14d, edx
    mov ebx, [os_current]
    lea r12, [os_contexts]
    lea r12, [r12 + rbx*CTX_SIZE]
    mov eax, edi
    call putc
    mov al, ' '
    call putc
    mov eax, ebx
    call os_decimal
    movzx eax, byte [r12 + CTX_PC]
    call .field
    mov eax, r13d
    call .field
    mov eax, r14d
    call .field
    movzx eax, byte [r12 + CTX_ACC]
    call .field
    mov al, ' '
    call putc
    movzx eax, byte [r12 + CTX_FAIL]
    call os_decimal
    mov al, ' '
    call putc
    mov eax, [os_slice]
    call os_decimal
    mov al, 10
    call putc
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.field:
    push rax
    mov al, ' '
    call putc
    pop rax
    test eax, eax
    js .unavailable
    cmp eax, 0x100
    jb os_hexbyte
    push rax
    mov al, '@'
    call putc
    pop rax
    jmp os_hexbyte
.unavailable:
    mov al, '-'
    jmp putc

section .data
align 8
os_image:   incbin OS_BOOT_IMAGE
os_image_end:
%if os_image_end - os_image != OS_BYTES
    %error "the boot image must contain ten spaces of 4096 bytes"
%endif
os_current: dd -1
trace_finished: db "finished", 0
trace_budget:   db "step_budget", 0

section .bss
alignb 4
os_contexts: resb OS_PIDS * CTX_SIZE
os_slice:    resd 1
os_steps:    resd 1
