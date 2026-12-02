; femto: one token of a transformer made of bytes, for x86-64 with AVX2.
;
;     next = femto_step(cell, token)              rdi, esi -> eax
;     last = femto_run(cell, token, n, out)       feeds every answer back; out gets n bytes
;
; The definition is femto.jl (step!), and this file must give the same bytes. The cell is
; all the memory there is: no stack is used, and the code keeps nothing between calls.
; build/<shape>/shape.inc, written by femto.jl, gives the shape and the offsets in the
; cell; the code is unrolled for that shape, so every address is a constant and nothing
; branches.
;
; The one instruction that multiplies is vpmaddubsw: 32 unsigned bytes by 32 signed bytes,
; summed in pairs to 16 words. Only one of the four vector pipes of a Zen 2 core runs it,
; one per cycle, so a token cannot take fewer cycles than it has such instructions. What
; is left to do is to keep that pipe from waiting:
;
;   * between two matrices nothing crosses the halves of a register on the way to the
;     first multiply: sixteen sums are shifted, clamped and spread within their half;
;   * a matrix's sums are finished one register at a time (STAGGER), so the next matrix
;     starts on the first sixteen while the last sixteen are still being added up;
;   * the four heads are scored one after the other, and the weights of one are made
;     while the next is being multiplied; the values of heads 0 and 1 are mixed while the
;     weights of 2 and 3 are made.

%include "shape.inc"

default rel
bits 64

%ifndef ABL
%define ABL 0                   ; for measurements only: bits leave the multiplies of a stage out
%endif
%ifndef STAGGER
%define STAGGER 1
%endif
%assign NT T/16                 ; registers of scores per head
%assign NF F/16                 ; registers of hidden sums
%assign NV V/16                 ; registers of logits

section .rodata
align 64
pairs:                          ; a group of sixteen words as bytes: each pair of bytes twice
    times 2 db 0, 2, 0, 2, 4, 6, 4, 6, 8, 10, 8, 10, 12, 14, 12, 14
keepmask:                       ; + 32·(slot odd): the bytes of a line of values that stay
    times 16 db 0, 0x80
    times 16 db 0x80, 0
c_u:    times 16 dw 64 + 32640  ; CLAMP: saturate at 32767 from above, then take 32640 off
c_s:    times 16 dw 32640
c64w:   times 16 dw 64
c15b:   times 32 db 15
c31b:   times 32 db 31
zeros:  times 32 db 0
lut:    db LUT
norms:  db NORMS

section .text

; ymm%1 = sixteen words (ymm%2 >> %3) + %4, clamped to 0…127
%macro CLAMP 4
    vpsraw ymm%1, ymm%2, %3
  %if %4 == 64
    vpaddsw ymm%1, ymm%1, [c_u]
  %else
    vpaddsw ymm%1, ymm%1, [c_s]
  %endif
    vpsubusw ymm%1, ymm%1, [c_s]
%endmacro

; ROUND group register, swapped register, m: ymm14 = the pair of bytes of round m, spread.
; The registers hold every pair twice (PAIRS), so that one shuffle of doublewords with no
; mask from memory spreads it: a core reads memory twice a cycle, and a multiply is one.
%macro ROUND 3
  %if %3 < 4
    vpshufd ymm14, ymm%1, 0x55*%3
  %else
    vpshufd ymm14, ymm%2, 0x55*(%3-4)
  %endif
%endmacro

; GROUP register, offset of its weights, K, first sum, vpaddw | vpsubw, ABL bit, last
; One group of sixteen bytes (words of ymm%1, which is used up) times its 8·K registers of weights, added
; to the sums ymm%4…. If it is the last group of the matrix, the sums are finished one
; after the other; otherwise all at once, round by round. Uses ymm12-15.
;
; A sum that took every product in turn would be a chain of adds with no slack at all,
; and costs half a cycle a product (measured). So wherever one register would take two
; products running, every other product goes to ymm12, which is added at the end.
%macro GROUP 7
    vpshufb ymm%1, ymm%1, [pairs]
    vperm2i128 ymm15, ymm%1, ymm%1, 0x01
%if ((STAGGER && %7) || %3 == 1)
  %assign %%k 0
  %rep %3
    %assign %%r %4 + %%k
    vpxor xmm12, xmm12, xmm12
    %assign %%m 0
    %rep 8
      ROUND %1, 15, %%m
%if (ABL & %6) == 0
      vpmaddubsw ymm13, ymm14, [rdi + %2 + (%%m*%3 + %%k)*32]
      %if %%m % 2
        vpaddw ymm12, ymm12, ymm13
      %else
        %5 ymm %+ %%r, ymm %+ %%r, ymm13
      %endif
%endif
      %assign %%m %%m+1
    %endrep
    %5 ymm %+ %%r, ymm %+ %%r, ymm12
    %assign %%k %%k+1
  %endrep
%else
  %assign %%m 0
  %rep 8
    ROUND %1, 15, %%m
    %assign %%k 0
    %rep %3
      %assign %%r %4 + %%k
%if (ABL & %6) == 0
      vpmaddubsw ymm13, ymm14, [rdi + %2 + (%%m*%3 + %%k)*32]
      %5 ymm %+ %%r, ymm %+ %%r, ymm13
%endif
      %assign %%k %%k+1
    %endrep
    %assign %%m %%m+1
  %endrep
%endif
%endmacro

; LOADS offset, registers, first register
%macro LOADS 3
%assign %%k 0
%rep %2
    %assign %%r %3 + %%k
    vmovdqa ymm %+ %%r, [rdi + %1 + 32*%%k]
    %assign %%k %%k+1
%endrep
%endmacro

; Where pair w of a key or a query is: in a token's row as it comes, in the code's own
; line as vpackuswb leaves it.
%define PPOSC(w) (2*((w)&3) + 16*(((w)>>2)&1) + 8*((w)>>3))

; HEAD h, first register of its weights
; Scores of the T slots in ymm0…, then the weights as bytes.
%macro HEAD 2
%assign %%h %1
%assign %%j 0
%rep NT
    vmovdqu ymm %+ %%j, [r9 + LTB + %%h*4*T + 2*T + 32*%%j]
    %assign %%j %%j+1
%endrep
%assign %%g 0
%rep 4
  %assign %%w 4*%%h + %%g
  %if FOLD
    vpbroadcastw ymm4, [rsi + R_Q + 2*%%w]
  %else
    vpbroadcastw ymm4, [rdi + O_Q + PPOSC(%%w)]
  %endif
  %assign %%j 0
  %rep NT
%if (ABL & 4) == 0
    vpmaddubsw ymm5, ymm4, [rdi + LKS + %%w*2*T + 32*%%j]
    vpaddw ymm %+ %%j, ymm %+ %%j, ymm5
%endif
    %assign %%j %%j+1
  %endrep
  %assign %%g %%g+1
%endrep
    ; the scores have 32768 added; turned over, the best is the least: in every word of ymm4
    vpcmpeqd ymm4, ymm4, ymm4
%assign %%j 0
%rep NT
    vpxor ymm %+ %%j, ymm %+ %%j, ymm4
    %assign %%j %%j+1
%endrep
    vpminuw ymm4, ymm0, ymm1
%if NT == 4
    vpminuw ymm5, ymm2, ymm3
    vpminuw ymm4, ymm4, ymm5
%endif
    vextracti128 xmm5, ymm4, 1
    vpminuw xmm4, xmm4, xmm5
    vphminposuw xmm4, xmm4
    vpbroadcastw ymm4, xmm4
    ; how far above the least, in steps of 256, at most 15
%assign %%j 0
%rep NT
    vpsubw ymm %+ %%j, ymm %+ %%j, ymm4
    vpsrlw ymm %+ %%j, ymm %+ %%j, S_E
    %assign %%j %%j+1
%endrep
    vpackuswb ymm0, ymm0, ymm1
    vpminub ymm0, ymm0, [c15b]
    vpshufb ymm4, ymm6, ymm0
%if NT == 4
    vpackuswb ymm2, ymm2, ymm3
    vpminub ymm2, ymm2, [c15b]
    vpshufb ymm5, ymm6, ymm2
    vpaddb ymm4, ymm4, ymm5
%endif
    ; the sum Z of the table's entries; the weights are the entries of the table for
    ; the number of binary digits of Z
    vpsadbw ymm4, ymm4, [zeros]
    vextracti128 xmm5, ymm4, 1
    vpaddq xmm4, xmm4, xmm5
    vpshufd xmm5, xmm4, 0x4e
    vpaddq xmm4, xmm4, xmm5
    vmovd eax, xmm4
    lzcnt eax, eax
    shl eax, 4
    vbroadcasti128 ymm4, [r10 + rax]        ; r10 = norms - 16·20
    %assign %%a %2
    vpshufb ymm %+ %%a, ymm4, ymm0
%if NT == 4
    %assign %%a %2 + 1
    vpshufb ymm %+ %%a, ymm4, ymm2
%endif
%endmacro

; HEADS first head, first register: two heads, and their weights side by side: in
; ymm(R + b + 2·half) the low half has sixteen slots' weights of the first head and the
; high half the same slots' of the second.
%macro HEADS 2
    %assign %%A %2
    %assign %%B %2 + 1
    %assign %%C %2 + 2
    %assign %%D %2 + 3
    HEAD %1, %%A
    HEAD %1 + 1, %%C
    vperm2i128 ymm5, ymm %+ %%A, ymm %+ %%C, 0x20
    vperm2i128 ymm %+ %%C, ymm %+ %%A, ymm %+ %%C, 0x31
    vmovdqa ymm %+ %%A, ymm5
%if NT == 4
    vperm2i128 ymm5, ymm %+ %%B, ymm %+ %%D, 0x20
    vperm2i128 ymm %+ %%D, ymm %+ %%B, ymm %+ %%D, 0x31
    vmovdqa ymm %+ %%B, ymm5
%endif
%endmacro

; MIX k, first register of the weights: sixteen bytes of every value (heads 2k, 2k+1),
; weighed and summed into ymm(k), by way of two sums (ymm(k), ymm(k+2)) taken in turn
%macro MIX 2
    %assign %%o %1 + 2
    vpxor xmm%1, xmm%1, xmm%1
    vpxor xmm %+ %%o, xmm %+ %%o, xmm %+ %%o
%assign %%b 0
%rep NT/2
  %assign %%half 0
  %rep 2
    %assign %%s %2 + %%b + 2*%%half
    vpunpcklwd ymm5, ymm %+ %%s, ymm %+ %%s          ; every pair of weights twice
    vpunpckhwd ymm6, ymm %+ %%s, ymm %+ %%s
    %assign %%r 0
    %rep 8
      %if %%r < 4
        %assign %%P 16*%%b + 4*%%half + %%r
      %else
        %assign %%P 16*%%b + 4*%%half + %%r + 4
      %endif
      %if %%r < 4
      vpshufd ymm4, ymm5, 0x55*%%r
      %else
      vpshufd ymm4, ymm6, 0x55*(%%r-4)
      %endif
%if (ABL & 16) == 0
      vpmaddubsw ymm4, ymm4, [rdi + LVS + 64*%%P + 32*%1]
      %if %%r % 2
        vpaddw ymm %+ %%o, ymm %+ %%o, ymm4
      %else
        vpaddw ymm%1, ymm%1, ymm4
      %endif
%endif
      %assign %%r %%r+1
    %endrep
    %assign %%half %%half+1
  %endrep
  %assign %%b %%b+1
%endrep
    vpaddw ymm%1, ymm%1, ymm %+ %%o
%endmacro

; One block. The stream comes in ymm0, ymm1 (and, FOLD, in the token's row) and leaves in
; ymm0, ymm1. rcx = the slot, rsi = the token's row, r8-r11 as STEP sets them.
%macro BLOCK 1
%xdefine LKS   O_KS %+ %1
%xdefine LVS   O_VS %+ %1
%xdefine LBQKV O_BQKV %+ %1
%xdefine LWQKV O_WQKV %+ %1
%xdefine LTB   O_TB %+ %1
%xdefine LBO   O_BO %+ %1
%xdefine LWO   O_WO %+ %1
%xdefine LB1   O_B1 %+ %1
%xdefine LW1   O_W1 %+ %1
%xdefine LB2   O_B2 %+ %1
%xdefine LW2   O_W2 %+ %1
%if %1 == 0 && WINDOW == 0
  %assign FOLD 1
%else
  %assign FOLD 0
%endif
    vmovdqa ymm10, [rdx]                    ; the bytes of the value's line that stay
%if FOLD
    ; ── key, query and value are in the token's row
    vmovdqa ymm8, [rsi + R_V]
    vmovdqa ymm9, [rsi + R_V + 32]
%else
    ; ── query, key and value: one matrix of six registers
    vmovdqa [rdi + O_X], ymm0
    vmovdqa [rdi + O_X + 32], ymm1
    CLAMP 2, 0, S_U, 64
    CLAMP 3, 1, S_U, 64
    LOADS LBQKV, 6, 4
    GROUP 2, LWQKV, 6, 4, vpaddw, 1, 0
    GROUP 3, LWQKV + 8*6*32, 6, 4, vpaddw, 1, 0
    vpsraw ymm4, ymm4, S_Q
    vpsraw ymm5, ymm5, S_Q
    vpackuswb ymm4, ymm4, ymm5
    vpminub ymm4, ymm4, [c31b]
    vmovdqa [rdi + O_Q], ymm4
    vpsraw ymm6, ymm6, S_K
    vpsraw ymm11, ymm7, S_K
    vpacksswb ymm6, ymm6, ymm11
    vmovdqa [rdi + O_Q + 32], ymm6
    vpsraw ymm8, ymm8, S_V
    vpsraw ymm9, ymm9, S_V
    vpacksswb ymm8, ymm8, ymm8
    vpacksswb ymm9, ymm9, ymm9
    vpunpcklbw ymm8, ymm8, ymm8             ; every byte twice
    vpunpcklbw ymm9, ymm9, ymm9
%endif
    ; ── the value into the ring: two slots share a line, byte about
    vpblendvb ymm8, ymm8, [r11 + LVS], ymm10
    vpblendvb ymm9, ymm9, [r11 + LVS + 32], ymm10
    vmovdqa [r11 + LVS], ymm8
    vmovdqa [r11 + LVS + 32], ymm9
    ; ── the key into the ring: row w has pair w of every slot's key. Sixteen words go
    ;    by the integer side, which has nothing else to do; the scores read whole registers
    ;    of the rows and so wait until these stores have left the core, but they are the
    ;    first thing a token does and the scores wait for the query anyway.
%assign %%w 0
%rep 16
  %if FOLD
    movzx eax, word [rsi + R_K + 2*%%w]
  %else
    movzx eax, word [rdi + O_Q + 32 + PPOSC(%%w)]
  %endif
    mov [r8 + LKS + %%w*2*T], ax
  %assign %%w %%w+1
%endrep
    ; ── scores and weights, then the mix
    vbroadcasti128 ymm6, [lut]
    HEADS 0, 8
    HEADS 2, 12
    MIX 0, 8
    MIX 1, 12
    vpsraw ymm2, ymm0, S_M
    vpsraw ymm3, ymm1, S_M
    vpaddw ymm2, ymm2, [c64w]
    vpaddw ymm3, ymm3, [c64w]
    ; ── the output matrix, into the stream
    LOADS LBO, 2, 4
    GROUP 2, LWO, 2, 4, vpaddw, 32, 0
    GROUP 3, LWO + 8*2*32, 2, 4, vpaddw, 32, 1
    vpsraw ymm4, ymm4, S_O
    vpsraw ymm5, ymm5, S_O
%if FOLD
    vpaddsw ymm0, ymm4, [rsi + R_E]
    vpaddsw ymm1, ymm5, [rsi + R_E + 32]
%else
    vpaddsw ymm0, ymm4, [rdi + O_X]
    vpaddsw ymm1, ymm5, [rdi + O_X + 32]
%endif
    ; ── think
    CLAMP 2, 0, S_U, 64
    CLAMP 3, 1, S_U, 64
    LOADS LB1, NF, 4
    GROUP 2, LW1, NF, 4, vpaddw, 64, 0
    GROUP 3, LW1 + 8*NF*32, NF, 4, vpaddw, 64, 1
%assign %%k 0
%rep NF
    %assign %%r 4 + %%k
    CLAMP %%r, %%r, S_H, 0
    %assign %%k %%k+1
%endrep
    LOADS LB2, 2, 2
%assign %%k 0
%rep NF
    %assign %%r 4 + %%k
  %if %%k == NF - 1
    GROUP %%r, LW2 + %%k*8*2*32, 2, 2, vpaddw, 128, 1
  %else
    GROUP %%r, LW2 + %%k*8*2*32, 2, 2, vpaddw, 128, 0
  %endif
    %assign %%k %%k+1
%endrep
    vpsraw ymm2, ymm2, S_O
    vpsraw ymm3, ymm3, S_O
    vpaddsw ymm0, ymm0, ymm2
    vpaddsw ymm1, ymm1, ymm3
%endmacro

; The whole step: esi = the token -> eax = the next. Uses rcx, rdx, rsi, r8-r11, ymm0-15.
%macro STEP 0
    mov ecx, [rdi + O_SLOT]
    shl esi, ROWBITS
    lea rsi, [rdi + rsi + O_TOK]            ; the token's row
    vmovdqa ymm0, [rsi + R_E]
    vmovdqa ymm1, [rsi + R_E + 32]
%if WINDOW
    mov eax, ecx
    shl eax, 6
    vpaddw ymm0, ymm0, [rdi + rax + O_POS]
    vpaddw ymm1, ymm1, [rdi + rax + O_POS + 32]
%endif
    lea r8, [rdi + 2*rcx]                   ; where the slot is in a row of keys
    lea r9, [rcx + rcx]
    neg r9
    add r9, rdi                             ; biases by age are read from here
    lea r10, [norms - 16*20]
    mov eax, ecx
    shr eax, 1
    shl eax, 6
    lea r11, [rdi + rax]                    ; the line of values that holds the slot
    mov eax, ecx
    and eax, 1
    shl eax, 5
    lea rdx, [keepmask]
    add rdx, rax                            ; the bytes of that line that stay
%assign l 0
%rep L
    BLOCK l
%assign l l+1
%endrep
    ; ── readout: 32767 - logit, and where the least is (the first, if several)
    CLAMP 2, 0, S_U, 64
    CLAMP 3, 1, S_U, 64
    LOADS O_BOUT, NV, 4
    GROUP 2, O_WOUT, NV, 4, vpsubw, 256, 0
    GROUP 3, O_WOUT + 8*NV*32, NV, 4, vpsubw, 256, 0
%assign k 0
%rep NV
    %assign r 4 + k
    %assign s 8 + k
    vextracti128 xmm %+ s, ymm %+ r, 1
    vphminposuw xmm %+ r, xmm %+ r
    vphminposuw xmm %+ s, xmm %+ s
%assign k k+1
%endrep
    vmovd eax, xmm4                         ; the least of the first eight in ax, its place above
    movzx edx, ax
    shr eax, 16
%assign k 1
%rep 2*NV - 1
  %if k % 2 == 1
    %assign r 8 + k/2
  %else
    %assign r 4 + k/2
  %endif
    vmovd r10d, xmm %+ r
    movzx r11d, r10w
    shr r10d, 16
    add r10d, 8*k
    cmp r11d, edx
    cmovb eax, r10d
    cmovb edx, r11d
%assign k k+1
%endrep
    mov edx, [rdi + O_SLOT]
    inc edx
    and edx, T - 1
    mov [rdi + O_SLOT], edx
%endmacro

global femto_step
align 64
femto_step:
    STEP
    vzeroupper
    ret

global femto_run
align 64
femto_run:                      ; rdi = cell, esi = token, rdx = n, rcx = out
    push rbx
    push r12
    mov rbx, rdx
    mov r12, rcx
    test rbx, rbx
    jz .done
align 64
.next:
    STEP
    mov [r12], al
    mov esi, eax
    inc r12
    dec rbx
    jnz .next
.done:
    mov eax, esi
    vzeroupper
    pop r12
    pop rbx
    ret
