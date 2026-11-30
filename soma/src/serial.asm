; The serial port: for now, the machine's only voice.
;
; COM1 at 115200 baud, eight data bits, no parity, one stop bit.

bits 64
default rel

COM1 equ 0x3F8

section .text

; serial_init: set up the port. Changes rax, rdx.
serial_init:
    mov dx, COM1 + 1
    xor eax, eax
    out dx, al                          ; no interrupts
    mov dx, COM1 + 3
    mov al, 0x80
    out dx, al                          ; open the divisor
    mov dx, COM1
    mov al, 1
    out dx, al                          ; divisor 1: 115200 baud
    mov dx, COM1 + 1
    xor eax, eax
    out dx, al
    mov dx, COM1 + 3
    mov al, 0x03
    out dx, al                          ; eight bits, no parity, one stop bit
    mov dx, COM1 + 2
    mov al, 0xC7
    out dx, al                          ; buffers on, and emptied
    mov dx, COM1 + 4
    mov al, 0x03
    out dx, al                          ; ready
    ret

; putc: send the byte in al. Changes nothing.
putc:
    push rdx
    push rax
    mov dx, COM1 + 5
.wait:
    in al, dx
    test al, 0x20                       ; room in the transmitter?
    jz .wait
    pop rax
    mov dx, COM1
    out dx, al
    pop rdx
    ret

; puts: send the bytes at rsi, up to a zero. Changes rax, rsi.
puts:
    mov al, [rsi]
    test al, al
    jz .done
    call putc
    inc rsi
    jmp puts
.done:
    ret

; puthex: send rax as sixteen hexadecimal digits. Changes rax.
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
