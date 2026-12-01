; Write the machine's request and final state trace. Included by make os-host-test
; and make os-boot-test. putc and puts come from the host or serial driver.

section .text

os_trace_request:
    push rbx
    push r12
    mov rbx, rdi
    lea rsi, [trace_request]
    call puts
    mov eax, [rbx + R_DEPTH]
    call os_decimal
    mov al, ' '
    call putc
    mov edx, [rbx + R_AGENT]
    lea rcx, [trace_names]
    mov rsi, [rcx + rdx*8]
    call puts
    mov al, ' '
    call putc
    mov eax, [rbx + R_OUTCOME]
    test eax, eax
    js .fault
    cmp dword [rbx + R_AGENT], A_DISPATCH
    jne .outcome
    inc eax                            ; TRAP returns a token, numbered from one in Julia
.outcome:
    call os_hexbyte
    jmp .words
.fault:
    neg eax
    lea rcx, [trace_faults]
    mov rsi, [rcx + rax*8 - 8]
    call puts
.words:
    lea rsi, [trace_separator]
    call puts
    xor r12d, r12d
.word:
    mov eax, [rbx + R_TOKENS + r12*4]
    inc eax
    call os_decimal
    inc r12d
    cmp r12d, [rbx + R_LENGTH]
    jae .done
    mov al, ' '
    call putc
    jmp .word
.done:
    mov al, 10
    call putc
    pop r12
    pop rbx
    ret

; rdi is the stop reason string, esi the step count.
os_trace_end:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r14, rdi
    mov r15d, esi
    xor ebx, ebx
.process:
    lea rsi, [trace_process]
    call puts
    mov eax, ebx
    call os_decimal
    mov al, ' '
    call putc
    mov edx, ebx
    shl edx, 4
    lea rcx, [os_memory + PROCESS]
    cmp byte [rcx + rdx], 2
    jne .no_code
    mov al, [rcx + rdx + 2]
    call os_hexbyte
    jmp .output
.no_code:
    mov al, '-'
    call putc
.output:
    mov al, ' '
    call putc
    xor r13d, r13d
    xor r12d, r12d
    lea rcx, [os_console_events]
.event:
    cmp r12d, [os_console_count]
    jae .events_done
    movzx eax, word [rcx + r12*2]
    inc r12d
    cmp ah, bl
    jne .event
    call os_hexbyte
    inc r13d
    jmp .event
.events_done:
    test r13d, r13d
    jnz .line_done
    mov al, '-'
    call putc
.line_done:
    mov al, 10
    call putc
    inc ebx
    cmp ebx, OS_PIDS
    jb .process
    call os_trace_memory
    lea rsi, [trace_end]
    call puts
    mov eax, [os_request_count]
    call os_decimal
    mov al, ' '
    call putc
    mov rsi, r14
    call puts
    mov al, ' '
    call putc
    mov eax, r15d
    call os_decimal
    mov al, 10
    call putc
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

os_trace_memory:
    push rbx
    push r12
    lea rdx, [os_memory]
    mov r8, 0xcbf29ce484222325
    mov r9, 0x100000001b3
    xor ecx, ecx
.hash:
    movzx eax, byte [rdx + rcx]
    xor r8, rax
    imul r8, r9
    inc ecx
    cmp ecx, OS_BYTES
    jb .hash
    lea rsi, [trace_memory]
    call puts
    mov ecx, 8
.hash_byte:
    rol r8, 8
    mov eax, r8d
    call os_hexbyte
    dec ecx
    jnz .hash_byte
    mov al, 10
    call putc
    lea r12, [os_memory]
    xor ebx, ebx
.row:
    lea rsi, [trace_row]
    call puts
    mov eax, ebx
    shr eax, 8
    call os_hexbyte
    mov eax, ebx
    call os_hexbyte
    mov al, ' '
    call putc
    mov ecx, 64
.byte:
    mov al, [r12 + rbx]
    call os_hexbyte
    inc rbx
    dec ecx
    jnz .byte
    mov al, 10
    call putc
    cmp ebx, OS_BYTES
    jb .row
    pop r12
    pop rbx
    ret

; Write eax as an unsigned decimal number.
os_decimal:
    sub rsp, 16
    lea r8, [rsp + 16]
    mov ecx, 10
.digit:
    xor edx, edx
    div ecx
    add dl, '0'
    dec r8
    mov [r8], dl
    test eax, eax
    jnz .digit
.write:
    mov al, [r8]
    call putc
    inc r8
    lea rdx, [rsp + 16]
    cmp r8, rdx
    jb .write
    add rsp, 16
    ret

; Write al as two hexadecimal digits.
os_hexbyte:
    push rax
    shr al, 4
    call .digit
    pop rax
    and al, 15
.digit:
    add al, '0'
    cmp al, '9'
    jbe .write
    add al, 'a' - '9' - 1
.write:
    jmp putc

section .data

trace_request:   db "R ", 0
trace_separator: db " | ", 0
trace_process:   db "p ", 0
trace_memory:    db "memory ", 0
trace_row:       db "m ", 0
trace_end:       db "end ", 0
trace_names:
    dq .dispatcher, .scheduler, .process, .memory, .cache, .filesystem, .driver, .loader, .frame
.dispatcher: db "dispatcher", 0
.scheduler:  db "scheduler", 0
.process:    db "process", 0
.memory:     db "memory", 0
.cache:      db "cache", 0
.filesystem: db "filesystem", 0
.driver:     db "driver", 0
.loader:     db "loader", 0
.frame:      db "frame", 0
trace_faults:
    dq .fail, .malformed, .overrun, .forbidden
.fail:      db "fail", 0
.malformed: db "malformed", 0
.overrun:   db "overrun", 0
.forbidden: db "forbidden", 0

section .bss

; A step can make at most two non-decision kernel requests, and a driver
; request can ring the bell at most twice. Each event holds a pid and a byte.
alignb 4
os_console_count:  resd 1
os_console_events: resw OS_STEPS * 2 * R_COUNT * 2
