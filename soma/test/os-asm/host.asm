; Run the assembly as a Linux program with stdout in place of serial.
; Build with make os-host-test or make os-smoke-host-test.

bits 64
default rel
global _start

%include "src/exp.asm"
%include "src/gpt.asm"
%include "src/os/runner.asm"
%include "src/os/genes.asm"
%include "src/os/trace.asm"

%ifdef OS_RUNNER_FIXTURE
    %include "test/os-asm/requests.asm"
%else
    %include "src/os/system.asm"
%endif

section .text

_start:
    cld
    call os_main
    call flush
    xor edi, edi
    jmp exit

; Buffer output until full or until the program exits. putc keeps registers.
putc:
    push rcx
    push rdx
    mov ecx, [out_used]
    lea rdx, [out_buffer]
    mov [rdx + rcx], al
    inc ecx
    mov [out_used], ecx
    cmp ecx, 4096
    jb .done
    call flush
.done:
    pop rdx
    pop rcx
    ret

flush:
    push rax
    push rcx
    push rdx
    push rsi
    push rdi
    push r11
    mov edx, [out_used]
    lea rsi, [out_buffer]
.write:
    test edx, edx
    jz .done
    mov eax, 1
    mov edi, 1
    syscall
    cmp rax, -4                        ; interrupted before writing any bytes
    je .write
    test rax, rax
    jle .failed
    add rsi, rax
    sub rdx, rax
    jmp .write
.done:
    mov dword [out_used], 0
    pop r11
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rax
    ret
.failed:
    mov edi, 1
exit:
    mov eax, 60
    syscall

puts:
    mov al, [rsi]
    test al, al
    jz .done
    call putc
    inc rsi
    jmp puts
.done:
    ret

section .bss

alignb 16
workspace:  resb 16 << 20
out_used:   resd 1
out_buffer: resb 4096
