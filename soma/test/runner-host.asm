; The runner as an ordinary Linux process: src/serve.asm, writing to standard output
; instead of the serial port, for fast iteration and for long workloads.
;
;     nasm -f elf64 -DHOST -DGENE='"…gene"' -DWORK='"…work"' test/runner-host.asm && ld …

bits 64
default rel
global _start

%include "src/exp.asm"
%include "src/gpt.asm"
%include "src/serve.asm"

section .text

_start:
    call serve
    call flush
    xor edi, edi                        ; exit(0)
    mov eax, 60
    syscall

; putc: buffer the byte in al; written out at every newline. Changes nothing.
putc:
    push rcx
    mov rcx, [out_used]
    mov [out_buffer + rcx], al
    inc rcx
    mov [out_used], rcx
    cmp al, 10
    je .line
    cmp rcx, 4096
    jb .done
.line:
    call flush
.done:
    pop rcx
    ret

; flush: write the buffer. Changes nothing.
flush:
    push rax
    push rcx
    push rdx
    push rsi
    push rdi
    push r11
    mov eax, 1                          ; write(1, buffer, used)
    mov edi, 1
    lea rsi, [out_buffer]
    mov rdx, [out_used]
    syscall
    mov qword [out_used], 0
    pop r11
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rax
    ret

; puts and puthex, as in src/serial.asm.
puts:
    mov al, [rsi]
    test al, al
    jz .done
    call putc
    inc rsi
    jmp puts
.done:
    ret

puthex:
    push rbx
    push rcx
    mov rbx, rax
    mov ecx, 16
.digit:
    rol rbx, 4
    mov eax, ebx
    and eax, 15
    add al, '0'
    cmp al, '9'
    jbe .send
    add al, 'a' - '9' - 1
.send:
    call putc
    dec ecx
    jnz .digit
    pop rcx
    pop rbx
    ret

section .bss

alignb 16
workspace:  resb 16 << 20
out_used:   resq 1
out_buffer: resb 4096 + 16
