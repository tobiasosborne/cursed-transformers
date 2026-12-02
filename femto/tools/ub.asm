; microbenchmarks: each test(rdi = iterations) runs a loop whose loop-carried chain goes through the thing measured
default rel
section .data
align 64
buf:    times 256 db 1
mask:   times 32 db 0,1
section .text
%macro TEST 1
global %1
align 64
%1:
    lea rsi, [buf]
    vpxor xmm0, xmm0, xmm0
    vpxor xmm1, xmm1, xmm1
.l:
%endmacro
%macro ENDT 0
    dec rdi
    jnz .l
    vzeroupper
    ret
%endmacro

TEST t_add                      ; calibration: 1 cycle per iteration
    add rax, 1
    add rax, 1
    add rax, 1
    add rax, 1
ENDT

TEST t_sf_bw                    ; store ymm, broadcast a word out of it (store forwarding of a contained load)
    vmovdqa [rsi], ymm0
    vpbroadcastw ymm0, [rsi+6]
ENDT
TEST t_sf_bw_hi                 ; same from the upper half of the store
    vmovdqa [rsi], ymm0
    vpbroadcastw ymm0, [rsi+22]
ENDT
TEST t_sf_bq                    ; broadcast a qword out of a ymm store
    vmovdqa [rsi], ymm0
    vpbroadcastq ymm0, [rsi+8]
ENDT
TEST t_sf_bq_hi
    vmovdqa [rsi], ymm0
    vpbroadcastq ymm0, [rsi+24]
ENDT
TEST t_sf_same                  ; store ymm, load ymm, same address
    vmovdqa [rsi], ymm0
    vmovdqa ymm0, [rsi]
ENDT
TEST t_sf_words                 ; a word store, then a ymm load that covers it (forwarding must fail)
    vpextrw [rsi+6], xmm0, 0
    vmovdqa ymm0, [rsi]
ENDT
TEST t_bw_reg                   ; vpbroadcastw ymm, xmm latency
    vpbroadcastw ymm0, xmm0
ENDT
TEST t_shufb_mem                ; vpshufb ymm, ymm, m256 latency
    vpshufb ymm0, ymm0, [mask]
ENDT
TEST t_permq                    ; vpermq latency
    vpermq ymm0, ymm0, 0x44
ENDT
TEST t_hminpos
    vphminposuw xmm0, xmm0
ENDT
TEST t_bw_tp                    ; throughput of vpbroadcastw ymm, m16: 8 independent per iteration
    vpbroadcastw ymm2, [rsi]
    vpbroadcastw ymm3, [rsi+2]
    vpbroadcastw ymm4, [rsi+4]
    vpbroadcastw ymm5, [rsi+6]
    vpbroadcastw ymm6, [rsi+8]
    vpbroadcastw ymm7, [rsi+10]
    vpbroadcastw ymm8, [rsi+12]
    vpbroadcastw ymm9, [rsi+14]
ENDT
TEST t_bq_tp                    ; vpbroadcastq ymm, m64
    vpbroadcastq ymm2, [rsi]
    vpbroadcastq ymm3, [rsi+8]
    vpbroadcastq ymm4, [rsi+16]
    vpbroadcastq ymm5, [rsi+24]
    vpbroadcastq ymm6, [rsi+32]
    vpbroadcastq ymm7, [rsi+40]
    vpbroadcastq ymm8, [rsi+48]
    vpbroadcastq ymm9, [rsi+56]
ENDT
TEST t_madd_bw                  ; the inner step: broadcast + 2 maddubs(mem) + 2 add, 4 pairs per iteration
%assign p 0
%rep 4
    vpbroadcastw ymm2, [rsi+2*p]
    vpmaddubsw ymm3, ymm2, [rsi+64]
    vpmaddubsw ymm4, ymm2, [rsi+96]
    vpaddw ymm0, ymm0, ymm3
    vpaddw ymm1, ymm1, ymm4
%assign p p+1
%endrep
ENDT
TEST t_madd6                    ; broadcast + 6 maddubs + 6 add, per pair (the stacked QKV matvec), 2 pairs per iteration
    vpxor xmm10, xmm10, xmm10
    vpxor xmm11, xmm11, xmm11
    vpxor xmm12, xmm12, xmm12
    vpxor xmm13, xmm13, xmm13
%assign p 0
%rep 2
    vpbroadcastw ymm2, [rsi+2*p]
    vpmaddubsw ymm3, ymm2, [rsi+64]
    vpmaddubsw ymm4, ymm2, [rsi+96]
    vpmaddubsw ymm5, ymm2, [rsi+128]
    vpmaddubsw ymm6, ymm2, [rsi+160]
    vpmaddubsw ymm7, ymm2, [rsi+192]
    vpmaddubsw ymm8, ymm2, [rsi+224]
    vpaddw ymm0, ymm0, ymm3
    vpaddw ymm1, ymm1, ymm4
    vpaddw ymm10, ymm10, ymm5
    vpaddw ymm11, ymm11, ymm6
    vpaddw ymm12, ymm12, ymm7
    vpaddw ymm13, ymm13, ymm8
%assign p p+1
%endrep
ENDT
TEST t_divss
    vcvtdq2ps xmm0, xmm0
    vdivss xmm0, xmm1, xmm0
    vcvttps2dq xmm0, xmm0
ENDT
TEST t_div32
    mov eax, 65280
    xor edx, edx
    or ecx, 100
    div ecx
    mov ecx, eax
ENDT
TEST t_blendvb
    vpblendvb ymm0, ymm0, ymm1, ymm0
ENDT
TEST t_sad_tp
    vpsadbw ymm2, ymm0, ymm1
    vpsadbw ymm3, ymm0, ymm1
    vpsadbw ymm4, ymm0, ymm1
    vpsadbw ymm5, ymm0, ymm1
ENDT
TEST t_madd_sad                 ; do psadbw and pmaddubsw share a pipe? 2 of each per iteration
    vpsadbw ymm2, ymm0, ymm1
    vpmaddubsw ymm3, ymm0, ymm1
    vpsadbw ymm4, ymm0, ymm1
    vpmaddubsw ymm5, ymm0, ymm1
ENDT
TEST t_madd_mulhuw
    vpmulhuw ymm2, ymm0, ymm1
    vpmaddubsw ymm3, ymm0, ymm1
    vpmulhuw ymm4, ymm0, ymm1
    vpmaddubsw ymm5, ymm0, ymm1
ENDT
TEST t_madd_fma                 ; do pmaddubsw and fma compete? 2 madd + 2 fma per iteration
    vfmadd231ps ymm2, ymm0, ymm1
    vpmaddubsw ymm3, ymm0, ymm1
    vfmadd231ps ymm4, ymm0, ymm1
    vpmaddubsw ymm5, ymm0, ymm1
ENDT
