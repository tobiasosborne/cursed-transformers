default rel
section .data
align 64
buf:    times 4096 db 1
bmask:
%assign q 0
%rep 8
    times 16 db 2*q, 2*q+1
%assign q q+1
%endrep
c0fff:  times 16 dw 0x0fff
c0080:  times 16 dw 0x0080
zeros:  times 32 db 0
lut:    db 63, 45, 32, 22, 16, 11, 8, 6, 4, 3, 2, 1, 1, 1, 0, 0
recip:  dd 65280.0
section .text
%macro TEST 1
global %1
align 64
%1:
    lea rsi, [buf]
    vpxor xmm0, xmm0, xmm0
    vpxor xmm1, xmm1, xmm1
    vpxor xmm4, xmm4, xmm4
    vpxor xmm5, xmm5, xmm5
    vpxor xmm6, xmm6, xmm6
    vpxor xmm7, xmm7, xmm7
    vpxor xmm14, xmm14, xmm14
    vpxor xmm15, xmm15, xmm15
align 64
.l:
%endmacro
%macro ENDT 0
    dec rdi
    jnz .l
    vzeroupper
    ret
%endmacro
; MV accs, pairs: the kernel's matvec, as it is
%macro MV 2
%assign %%p 0
%rep %2
  %if (%%p % 16) < 8
    vpshufb ymm12, ymm14, [bmask + 32*(%%p % 8)]
  %else
    vpshufb ymm12, ymm15, [bmask + 32*(%%p % 8)]
  %endif
  %assign %%k 0
  %rep %1
    %assign %%r 4 + %%k
    vpmaddubsw ymm13, ymm12, [rsi + (%%p*%1 + %%k)*32]
    vpaddw ymm %+ %%r, ymm %+ %%r, ymm13
    %assign %%k %%k+1
  %endrep
  %assign %%p %%p+1
%endrep
%endmacro
TEST t_add
    add rax, 1
    add rax, 1
    add rax, 1
    add rax, 1
ENDT
; one accumulator, a shuffle for every multiply (the mix)
TEST t_mix
%assign i 0
%rep 64
    vpshufb ymm12, ymm14, [bmask + 32*(i % 8)]
    vpmaddubsw ymm12, ymm12, [rsi + 32*i]
    vpaddw ymm0, ymm0, ymm12
%assign i i+1
%endrep
ENDT
; the same with two sums in turn
TEST t_mix2
%assign i 0
%rep 64
    vpshufb ymm12, ymm14, [bmask + 32*(i % 8)]
    vpmaddubsw ymm12, ymm12, [rsi + 32*i]
  %if i % 2
    vpaddw ymm0, ymm0, ymm12
  %else
    vpaddw ymm1, ymm1, ymm12
  %endif
%assign i i+1
%endrep
ENDT
; one accumulator, a shuffle for every multiply, shuffles first (in batches of 8)
TEST t_mixb
%assign i 0
%rep 8
    vpshufb ymm4, ymm14, [bmask]
    vpshufb ymm5, ymm14, [bmask+32]
    vpshufb ymm6, ymm14, [bmask+64]
    vpshufb ymm7, ymm14, [bmask+96]
    vpshufb ymm8, ymm15, [bmask]
    vpshufb ymm9, ymm15, [bmask+32]
    vpshufb ymm10, ymm15, [bmask+64]
    vpshufb ymm11, ymm15, [bmask+96]
  %assign j 4
  %rep 8
    vpmaddubsw ymm12, ymm %+ j, [rsi + 32*(8*i + j)]
    vpaddw ymm0, ymm0, ymm12
  %assign j j+1
  %endrep
%assign i i+1
%endrep
ENDT
; round by round, two sums: one shuffle for two multiplies
TEST t_rm2
    MV 2, 32
ENDT
TEST t_rm4
    MV 4, 16
ENDT
TEST t_rm6
    MV 6, 16
ENDT
; scores: broadcast from memory, four multiplies, subtract
TEST t_sc
%assign i 0
%rep 16
    vpbroadcastw ymm12, [rsi + 2*i]
  %assign j 0
  %rep 4
    vpmaddubsw ymm13, ymm12, [rsi + 64 + 32*(4*i + j)]
    vpsubw ymm %+ j, ymm %+ j, ymm13
  %assign j j+1
  %endrep
%assign i i+1
%endrep
ENDT
; multiplies alone, nothing else
TEST t_madd
%assign i 0
%rep 64
    vpmaddubsw ymm12, ymm14, [rsi + 32*i]
%assign i i+1
%endrep
ENDT
; multiplies and adds, no shuffles, one sum
TEST t_ma1
%assign i 0
%rep 64
    vpmaddubsw ymm12, ymm14, [rsi + 32*i]
    vpaddw ymm0, ymm0, ymm12
%assign i i+1
%endrep
ENDT
; shuffles alone
TEST t_shuf
%assign i 0
%rep 64
    vpshufb ymm12, ymm14, [bmask + 32*(i % 8)]
%assign i i+1
%endrep
ENDT
; shuffles and adds
TEST t_sa
%assign i 0
%rep 64
    vpshufb ymm12, ymm14, [bmask + 32*(i % 8)]
    vpaddw ymm0, ymm0, ymm12
%assign i i+1
%endrep
ENDT
