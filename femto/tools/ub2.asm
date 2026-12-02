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
TEST t_mv2          ; 16 pairs x 2 accs = 32 madds, no dependence between iterations except accs
    MV 2, 16
ENDT
TEST t_mv1
    MV 1, 16
ENDT
TEST t_mv4
    MV 4, 16
ENDT
TEST t_mv2x64       ; 64 madds
    MV 2, 32
ENDT
; variant: madd with memory operand into distinct temps, adds later
%macro MVB 2
%assign %%p 0
%rep %2
  %if (%%p % 16) < 8
    vpshufb ymm12, ymm14, [bmask + 32*(%%p % 8)]
  %else
    vpshufb ymm12, ymm15, [bmask + 32*(%%p % 8)]
  %endif
    vpmaddubsw ymm13, ymm12, [rsi + (%%p*2)*32]
    vpmaddubsw ymm12, ymm12, [rsi + (%%p*2+1)*32]
    vpaddw ymm4, ymm4, ymm13
    vpaddw ymm5, ymm5, ymm12
  %assign %%p %%p+1
%endrep
%endmacro
TEST t_mvb2
    MVB 2, 16
ENDT
; variant: broadcast from memory instead of shufb
%macro MVC 2
%assign %%p 0
%rep %2
    vpbroadcastw ymm12, [rsi + 2048 + 2*%%p]
    vpmaddubsw ymm13, ymm12, [rsi + (%%p*2)*32]
    vpmaddubsw ymm12, ymm12, [rsi + (%%p*2+1)*32]
    vpaddw ymm4, ymm4, ymm13
    vpaddw ymm5, ymm5, ymm12
  %assign %%p %%p+1
%endrep
%endmacro
TEST t_mvc2
    MVC 2, 16
ENDT
; variant: saturating adds (only two pipes can do them, and not the multiplier's?)
%macro MVD 2
%assign %%p 0
%rep %2
    vpbroadcastw ymm12, [rsi + 2048 + 2*%%p]
    vpmaddubsw ymm13, ymm12, [rsi + (%%p*2)*32]
    vpmaddubsw ymm12, ymm12, [rsi + (%%p*2+1)*32]
    vpaddsw ymm4, ymm4, ymm13
    vpaddsw ymm5, ymm5, ymm12
  %assign %%p %%p+1
%endrep
%endmacro
TEST t_mvd2
    MVD 2, 16
ENDT
; the chain of one stage boundary: accs -> shift, pack, min -> halves -> shufb -> madd -> add -> (loop)
TEST t_boundary
    vpsraw ymm4, ymm4, 2
    vpsraw ymm5, ymm5, 2
    vpackuswb ymm4, ymm4, ymm5
    vpminub ymm4, ymm4, [c0fff]
    vperm2i128 ymm14, ymm4, ymm4, 0x00
    vperm2i128 ymm15, ymm4, ymm4, 0x11
    vpshufb ymm12, ymm14, [bmask]
    vpmaddubsw ymm13, ymm12, [rsi]
    vpshufb ymm12, ymm15, [bmask]
    vpmaddubsw ymm12, ymm12, [rsi+32]
    vpaddw ymm4, ymm13, ymm13
    vpaddw ymm5, ymm12, ymm12
ENDT
; the weights of one head from its scores (ymm8..11 <- chain through ymm8)
TEST t_softmax
    vmovdqa ymm9, ymm8
    vmovdqa ymm10, ymm8
    vmovdqa ymm11, ymm8
    vpminuw ymm12, ymm8, ymm9
    vpminuw ymm13, ymm10, ymm11
    vpminuw ymm12, ymm12, ymm13
    vextracti128 xmm13, ymm12, 1
    vpminuw xmm12, xmm12, xmm13
    vphminposuw xmm12, xmm12
    vpbroadcastw ymm13, xmm12
    vbroadcasti128 ymm12, [lut]
%assign m 0
%rep 4
    %assign r 8 + m
    vpsubw ymm %+ r, ymm %+ r, ymm13
    vpminuw ymm %+ r, ymm %+ r, [c0fff]
    vpor ymm %+ r, ymm %+ r, [c0080]
    vpshufb ymm %+ r, ymm12, ymm %+ r
    %assign m m+1
%endrep
    vpaddw ymm12, ymm8, ymm9
    vpsadbw ymm12, ymm12, [zeros]
    vpaddw ymm13, ymm10, ymm11
    vpsadbw ymm13, ymm13, [zeros]
    vpaddq ymm12, ymm12, ymm13
    vextracti128 xmm13, ymm12, 1
    vpaddq xmm12, xmm12, xmm13
    vpshufd xmm13, xmm12, 0x4e
    vpaddq xmm12, xmm12, xmm13
    vcvtdq2ps xmm12, xmm12
    vmovss xmm13, [recip]
    vdivss xmm12, xmm13, xmm12
    vcvttps2dq xmm12, xmm12
    vpbroadcastw ymm12, xmm12
%assign m 0
%rep 4
    %assign r 8 + m
    vpmulhuw ymm %+ r, ymm %+ r, ymm12
    %assign m m+1
%endrep
    vpackuswb ymm8, ymm8, ymm9
ENDT
TEST t_perm2    ; vperm2i128 latency
    vperm2i128 ymm0, ymm0, ymm0, 0x11
ENDT
TEST t_extract  ; vextracti128 + vinserti128 latency
    vextracti128 xmm1, ymm0, 1
    vinserti128 ymm0, ymm0, xmm1, 0
ENDT
TEST t_movd     ; xmm -> gpr -> xmm
    vmovd eax, xmm0
    vmovd xmm0, eax
ENDT
TEST t_argmin   ; hminpos -> movd -> load (the token's way back into the stream)
    vphminposuw xmm0, xmm0
    vmovd eax, xmm0
    and eax, 7
    shl eax, 6
    vmovdqa ymm0, [rsi + rax]
ENDT
