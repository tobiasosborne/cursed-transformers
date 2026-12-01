; Run the small requests from fixtures.jl against the assembly runner.
; Included by host.asm when running make os-host-test.

section .text

os_main:
    lea rsi, [fixture_memory]
    lea rdi, [os_memory]
    mov ecx, OS_BYTES / 8
    rep movsq
    lea rbx, [fixture_requests]
.request:
    mov rdi, rbx
    call os_request
    add rbx, 5*4
    lea rax, [fixture_end]
    cmp rbx, rax
    jb .request
    lea rdi, [fixture_stopped]
    xor esi, esi
    jmp os_trace_end

os_after_store:
    ret

section .data

fixture_memory:   incbin "build/os-asm/runner.img"
fixture_requests: incbin "build/os-asm/runner.requests"
fixture_end:
fixture_stopped: db "requests_only", 0
