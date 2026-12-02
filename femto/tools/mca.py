#!/usr/bin/env python3
"""mca.py femto.o [iterations]: the kernel's loop through llvm-mca's model of a Zen 2 core.
Prints the predicted cycles per token, the load on each vector pipe, and where the
multiplier pipe stands idle (gaps between multiplies of one token, in steady state)."""
import subprocess, sys, re, os
obj = sys.argv[1]; iters = int(sys.argv[2]) if len(sys.argv) > 2 else 12
dis = subprocess.run(['objdump', '-d', '-M', 'intel', '--no-show-raw-insn', obj], capture_output=True, text=True).stdout
body, on = [], False
for line in dis.splitlines():
    if '<femto_run.next>:' in line: on = True; continue
    if on and re.match(r'^[0-9a-f]+ <', line): break
    if not on: continue
    m = re.match(r'^\s*[0-9a-f]+:\s+(.*)$', line)
    if not m: continue
    ins = re.sub(r'\s*#.*$', '', m.group(1))
    ins = re.sub(r'\[rip\+0x[0-9a-f]+\]', '[rip+0x100]', ins)
    if ins.split()[0] in ('nop', 'cs', 'data16', 'xchg', 'jne', 'jnz'): continue
    body.append(ins)
src = os.path.join(os.path.dirname(os.path.abspath(obj)), 'mca_in.s')
open(src, 'w').write('.intel_syntax noprefix\n' + '\n'.join(body) + '\n')
n = len(body)
out = subprocess.run(['llvm-mca-23', '-mcpu=znver2', f'-iterations={iters}', '-instruction-info=0', '-timeline',
                      f'-timeline-max-iterations={iters}', '-timeline-max-cycles=100000', src], capture_output=True, text=True).stdout
tot = int(re.search(r'Total Cycles:\s+(\d+)', out).group(1))
press = re.search(r'Resource pressure per iteration:\n.*\n(.*)\n', out).group(1).split()
print(f'{n} instructions; pipes FP0 {press[8]} FP1 {press[9]} FP2 {press[10]} FP3 {press[11]}; loads+stores {sum(float(x) for x in press[:3]):.0f}')
# timeline rows: "[iter,idx]" then one character per cycle from column 10
start = {}
for line in out.splitlines():
    m = re.match(r'^\[(\d+),(\d+)\]', line)
    if not m: continue
    t = line[10:]
    e = t.find('e'); E = t.find('E')
    start[(int(m.group(1)), int(m.group(2)))] = e if 0 <= e < E else E
it = iters - 3
per = (start[(iters - 2, 0)] - start[(2, 0)]) / (iters - 4)
print(f'predicted cycles per token: {per:.1f}  (total/iterations {tot/iters:.1f})')
mul = sorted((start[(it, k)], k) for k in range(n) if body[k].startswith('vpmaddubsw'))
nxt = min(start[(it + 1, k)] for k in range(n) if body[k].startswith('vpmaddubsw'))
print(f'multiplies {len(mul)}; first at +{mul[0][0]-start[(it,0)]}, last at +{mul[-1][0]-start[(it,0)]}; idle gaps of the multiplier pipe (cycles, before instruction):')
prev = None; idle = 0
for t, k in mul + [(nxt, mul[0][1])]:
    if prev is not None and t - prev > 2:
        idle += t - prev - 1
        print(f'  {t-prev-1:4d} before #{k:4d} {body[k][:70]}')
    prev = t
print(f'idle in gaps: {idle}')
if len(sys.argv) > 4:
    a, b = int(sys.argv[3]), int(sys.argv[4]); base = start[(it, 0)]
    for kk in range(a, b): print(f'  +{start[(it, kk)]-base:4d}  #{kk:4d} {body[kk][:80]}')
