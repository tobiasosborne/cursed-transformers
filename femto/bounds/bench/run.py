#!/usr/bin/env python3
"""Generate transparent NASM instruction loops, pin, bracket each sample with ADD calibrations."""
import argparse
import os
from pathlib import Path
import platform
import statistics
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
REPS = 256
# Each template is the instruction being timed. {y}/{x} alias the destination.
# {a} varies across independent instructions in memory streams.
three = ('vfmadd231ps vmulps vaddps vmaxps vdivps vpmaddubsw vpmaddwd vpmullw '
         'vpmulhw vpmulhrsw vpmulld vpaddw vpaddd vpaddsw vpsadbw vpshufb vpsignb '
         'vpackssdw vpacksswb vpermd vphaddd vpsubb vpand vpxor vsubps')
templates = {op: op + ' {y},{y},ymm14' for op in three.split()}
templates.update({op: op + ' {y},{y}' for op in
                  'vsqrtps vrsqrtps vrcpps vcvtdq2ps vcvtps2dq'.split()})
templates.update({op: op + ' {y},{x}' for op in
                  'vbroadcastss vcvtph2ps vpmovsxbw vpmovzxbw'.split()})
templates.update({op: op + ' {y},{y},1' for op in 'vpsrad vpsraw vpsrlw'.split()})
templates.update({
    'vpshufd': 'vpshufd {y},{y},0xb1',
    'vextracti128': 'vextracti128 {x},{y},1',
    'vextractf128': 'vextractf128 {x},{y},1',
    'popcnt': 'popcnt {r},{r}', 'pext': 'pext {r},{r},r15', 'pdep': 'pdep {r},{r},r15',
    'mulx_lo': 'mulx r11,{r},{r}',
    'load32': 'vmovdqa {y},[rsi+{a}]', 'store32': 'vmovdqa [rsi+{a}],{y}',
    'forward32_pair': 'vmovdqa [rsi],{y}\n vmovdqa {y},[rsi]',
    'pointer_load8': 'mov rax,[rax]',
    'pointer_load32_extract': 'vmovdqa ymm0,[rax]\n vmovq rax,xmm0',
    'two_load_one_store': 'vmovdqa ymm1,[rsi+{a}]\n vmovdqa ymm2,[rsi+2048+{a}]\n vmovdqa [rsi+4096+{a}],ymm14',
    'vfmadd231ps_mem': 'vfmadd231ps {y},ymm14,[rsi+{a}]',
    'vpmaddubsw_mem': 'vpmaddubsw {y},{y},[rsi+{a}]',
    'vpmaddwd_mem': 'vpmaddwd {y},{y},[rsi+{a}]',
    'vcvtph2ps_mem': 'vcvtph2ps {y},[rsi+{a}]',
    'vbroadcastss_mem': 'vbroadcastss {y},[rsi+{a}]',
    'vpermd_mem': 'vpermd {y},ymm14,[rsi+{a}]',
    'add_cal': 'add r8,1',
})
templates['vfmadd231ps'] = 'vfmadd231ps {y},ymm14,ymm15'
templates['madd_pair'] = 'vpmaddubsw {y},{y},ymm14\n vpmaddwd {y},{y},ymm15'
only_chain = {'pointer_load8', 'pointer_load32_extract', 'forward32_pair', 'add_cal'}
only_stream = {'load32', 'store32', 'two_load_one_store'} | {k for k in templates if k.endswith('_mem')}
extra_cases = {
    # Sixteen independent output lanes per pair, RHS in a YMM memory operand.
    'paired16_group': 'vpmaddubsw ymm13,ymm14,[rsi+{a}]\n vpaddw {y},{y},ymm13',
    'paired16_group_bcast': 'vpbroadcastw ymm12,[rsi+2048+{a}]\n vpmaddubsw ymm13,ymm12,[rsi+{a}]\n vpaddw {y},{y},ymm13',
    'i16_group': 'vpmaddwd ymm13,ymm14,[rsi+{a}]\n vpaddd {y},{y},ymm13',
    'pop_xor_group': 'xor {r},r15\n popcnt {r},{r}',
    'vpgatherdd_plus_mask': 'vpcmpeqd ymm12,ymm12,ymm12\n vpgatherdd {y},[rsi+ymm13*4],ymm12',
}
only_stream.update(extra_cases)
GPRS = ['r8','r9','r10','rbx','rcx','rbp','r12','r13']
def generate(extra):
    blocks, names = ['section .text','default rel'], []
    for op, fmt in (dict(add_cal=templates['add_cal'], **extra_cases) if extra else templates).items():
        modes = ['lat'] if op in only_chain else ['tp'] if op in only_stream else ['lat','tp']
        for mode in modes:
            name = op + '_' + mode
            names.append(name)
            blocks += [f'global {name}', f'{name}:', 'push rbx','push rbp','push r12','push r13','push r15',
                       'mov r15,0x5555555555555555','mov edx,3','mov rax,[rsi]']
            for r in GPRS:
                blocks.append(f'mov {r},42')
            blocks += ['vbroadcastss ymm14,[rel one]','vmovaps ymm15,ymm14']
            for j in range(14):
                blocks.append(f'vmovaps ymm{j},ymm14')
            blocks += ['vpxor ymm13,ymm13,ymm13','align 64','.again:']
            for i in range(REPS):
                j = i % 12 if mode == 'tp' else 0
                blocks.append(fmt.format(y=f'ymm{j}', x=f'xmm{j}', r=GPRS[i%8 if mode=='tp' else 0], a=(i%64)*32))
            blocks += ['dec edi','jnz .again','vzeroupper','pop r15','pop r13','pop r12','pop rbp','pop rbx','ret']
    blocks += ['section .rodata','one: dd 0x3f800000','section .note.GNU-stack noalloc noexec nowrite progbits']
    return names, '\n'.join(blocks)

HARNESS = r'''
#define _GNU_SOURCE
#include <x86intrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sched.h>
typedef void (*fun)(int,void *);
DECLS
static unsigned char buf[8192] __attribute__((aligned(4096)));
static double timeit(fun f, int n) {
    unsigned aux1,aux2;
    _mm_lfence();
    uint64_t a=__rdtscp(&aux1);
    _mm_lfence();
    f(n,buf);
    _mm_mfence();
    uint64_t b=__rdtscp(&aux2);
    _mm_lfence();
    if(aux1!=aux2) return -1;
    return (double)(b-a)/(n*256.);
}
int main(void) {
    for(int i=0;i<8192;i+=32) *(uintptr_t*)(buf+i)=(uintptr_t)(buf+((i+32)%8192));
    fun fs[]={FUNCS};
    const char *names[]={NAMES};
    for(size_t k=0;k<sizeof(fs)/sizeof(*fs);k++){
        for(int i=0;i<8192;i+=32) *(uintptr_t*)(buf+i)=(uintptr_t)(buf+((i+32)%8192));
        if(!strstr(names[k],"pointer_")) {
            for(int i=0;i<8192;i+=4){ uint32_t v=0x3f800000; memcpy(buf+i,&v,4); }
        }
        fs[k](128,buf);
        for(int j=0;j<13;j++){
            double a=timeit(add_cal_lat,1024), t=timeit(fs[k],1024), b=timeit(add_cal_lat,1024);
            if(a>0 && b>0 && t>0) printf("%s %.7f %.7f %.7f\n",names[k],a,t,b);
        }
    }
}
'''
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu', type=int, default=48, choices=range(48,56))
    parser.add_argument('--extra', action='store_true')
    args = parser.parse_args()
    names, asm = generate(args.extra)
    src = HARNESS.replace('DECLS','\n'.join(f'extern void {n}(int,void*);' for n in names))
    src = src.replace('FUNCS',','.join(names)).replace('NAMES',','.join('"'+n+'"' for n in names))
    print('#',platform.platform(),subprocess.check_output(['gcc','-dumpfullversion'],text=True).strip(),
          subprocess.check_output(['nasm','-v'],text=True).strip(),'cpu',args.cpu)
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        tmp=Path(folder)
        (tmp/'bench.asm').write_text(asm)
        (tmp/'main.c').write_text(src)
        env=dict(os.environ,TMPDIR=folder)
        for cmd in [['nasm','-f','elf64','bench.asm','-o','bench.o'],
                    ['gcc','-O2','-fno-strict-aliasing','main.c','bench.o','-o','bench']]:
            subprocess.run(cmd,cwd=tmp,check=True,env=env)
        rows=subprocess.check_output(['taskset','-c',str(args.cpu),'./bench'],cwd=tmp,text=True)
    (ROOT/('extra_samples.tsv' if args.extra else 'samples.tsv')).write_text('# case  TSC/add_before  TSC/op  TSC/add_after\n'+rows)
    print('# case   calibrated_cyc_min  median  max   TSC/op_min median  ref_TSC/add   samples')
    for name in names:
        sample=[list(map(float,row.split()[1:])) for row in rows.splitlines() if row.split()[0]==name]
        reference=min(min(a,b) for a,t,b in sample)
        # A descheduled ADD calibration inflates the denominator and creates spurious speedups.
        # Use the fastest adjacent calibration across the case (peak-frequency reference).
        cyc=[t/reference for a,t,b in sample]
        ticks=[t for a,t,b in sample]
        print(f'{name:28s} {min(cyc):8.3f} {statistics.median(cyc):8.3f} {max(cyc):8.3f}'
              f' {min(ticks):8.3f} {statistics.median(ticks):8.3f}'
              f' {reference:8.4f} {len(cyc):3d}')
if __name__ == '__main__':
    main()
