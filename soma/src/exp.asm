; The exponential function.
;
; There is no library on this machine, so e^x is computed here. Write
;
;     x = k ln 2 + r,   k an integer,   |r| ≤ (ln 2)/2,
;
; so that e^x = 2^k e^r. The factor e^r is the Taylor polynomial of degree 13, whose
; remainder is below |r|^14/14! < 5e-18. The factor 2^k is built by writing k into the
; exponent field of a double. ln 2 is split into a high part with trailing zero bits, so
; that k·ln2_hi is exact, and a small correction.

bits 64
default rel

section .text

; exp: xmm0 ← e^xmm0, for −708 ≤ x ≤ 709; 0 below, +∞ above, NaN for NaN.
; Changes rax and xmm0–xmm4, and nothing else.
exp:
    ucomisd xmm0, xmm0
    jp .done                            ; NaN stays NaN
    comisd xmm0, [exp_lo]
    jb .zero
    comisd xmm0, [exp_hi]
    ja .inf
    movsd xmm1, xmm0
    mulsd xmm1, [inv_ln2]
    cvtsd2si rax, xmm1                  ; k = x/ln 2, rounded to nearest
    cvtsi2sd xmm1, rax
    movsd xmm2, xmm1
    mulsd xmm2, [ln2_hi]
    subsd xmm0, xmm2
    mulsd xmm1, [ln2_lo]
    subsd xmm0, xmm1                    ; r = x − k ln 2
    movsd xmm1, [inv_factorial + 13*8]  ; Horner: ((r/13! + 1/12!) r + ⋯) r + 1
%assign i 12
%rep 13
    mulsd xmm1, xmm0
    addsd xmm1, [inv_factorial + i*8]
%assign i i-1
%endrep
    add rax, 1023                       ; 2^k: k goes into the exponent field
    shl rax, 52
    movq xmm0, rax
    mulsd xmm0, xmm1
.done:
    ret
.zero:
    xorpd xmm0, xmm0
    ret
.inf:
    movsd xmm0, [exp_inf]
    ret

section .data

align 8
inv_ln2:    dq 0x3FF71547652B82FE       ; 1/ln 2
ln2_hi:     dq 0x3FE62E42FEE00000       ; ln 2 = ln2_hi + ln2_lo
ln2_lo:     dq 0x3DEA39EF35793C76
exp_lo:     dq 0xC086200000000000       ; −708
exp_hi:     dq 0x4086280000000000       ;  709
exp_inf:    dq 0x7FF0000000000000
inv_factorial:
    dq 0x3FF0000000000000               ; 1/0!
    dq 0x3FF0000000000000               ; 1/1!
    dq 0x3FE0000000000000               ; 1/2!
    dq 0x3FC5555555555555               ; 1/3!
    dq 0x3FA5555555555555               ; 1/4!
    dq 0x3F81111111111111               ; 1/5!
    dq 0x3F56C16C16C16C17               ; 1/6!
    dq 0x3F2A01A01A01A01A               ; 1/7!
    dq 0x3EFA01A01A01A01A               ; 1/8!
    dq 0x3EC71DE3A556C734               ; 1/9!
    dq 0x3E927E4FB7789F5C               ; 1/10!
    dq 0x3E5AE64567F544E4               ; 1/11!
    dq 0x3E21EED8EFF8D898               ; 1/12!
    dq 0x3DE6124613A86D09               ; 1/13!
