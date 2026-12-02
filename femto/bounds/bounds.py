#!/usr/bin/env python3
"""Warm Zen 2 single-stream decoder models. See BOUNDS.md for model contracts."""
import argparse
import math
from dataclasses import dataclass

FORMATS = {
    # coefficient bits, KV bytes, paired products per 32-bit accumulator lane
    "float32": (32, 4, 1), "float16": (16, 2, 1), "int16": (16, 2, 2),
    "int8": (8, 1, 4), "4-bit": (4, 1, 4), "ternary": (2, 1, 0), "1-bit": (1, 1, 0),
}

def divup(n, d):
    return (n+d-1)//d

def up(n, d):
    return d*divup(n,d)

def levels(n):
    return (n-1).bit_length()

@dataclass(frozen=True)
class Shape:
    V: int
    D: int
    H: int
    L: int
    F: int
    T: int
    fmt: str

    def matrices(self):
        # (input width, output width, repetitions)
        return [(self.D,self.D,4*self.L), (self.D,self.F,self.L),
                (self.F,self.D,self.L), (self.D,self.V,1)]

    def rowbytes(self, n):
        if self.fmt == "ternary":
            return 2*divup(n,8)
        return divup(n*FORMATS[self.fmt][0],8)

    def space(self, reserve=2048):
        bits, kb, _ = FORMATS[self.fmt]
        mats = self.matrices()+[(self.D,self.V,1)]
        p = sum(n*m*r for n,m,r in mats)
        weights = sum(self.rowbytes(n)*m*r for n,m,r in mats)
        entropy = math.ceil(p*math.log2(3)) if self.fmt=="ternary" else p*bits
        # A single arena. Scratch slices reuse across layers, FP32 accumulator vectors,
        # one head score vector, encoded activation staging. Readout streams argmax.
        scratch = 4*(6*self.D+self.F+self.T)+up(max(self.D,self.F)*4,32)
        kv = 2*self.L*self.T*self.D*kb
        sections = [weights,kv,scratch,64,512]
        resident = sum(up(x,64) for x in sections)
        return dict(P=p, info_bits=entropy, packed_joint=divup(p*bits,8),
                    byte_items=p*max(1,divup(bits,8)), word_items=8*p, weights=weights,
                    KV=kv, scratch=scratch, constants_metadata=64, stack=512,
                    layout_padding=resident-sum(sections), resident=resident,
                    reserve=reserve, budget=resident+reserve, pages=divup(resident,4096))

def model(s, n):
    """Two contracts: fresh streamed dense products; explicit unfused row-stage DAG."""
    V,D,H,L,F = s.V,s.D,s.H,s.L,s.F
    d = D//H
    f = s.fmt
    bits,kb,pair = FORMATS[f]
    binary = not pair
    floating = f in ("float32","float16")
    matrix_bytes = sum(s.rowbytes(k)*m*r for k,m,r in s.matrices())
    reads = matrix_bytes+s.rowbytes(D)+2*L*(n-1)*D*kb
    writes = 2*L*D*kb+4
    mac = sum(k*m*r for k,m,r in s.matrices())
    # General streamed dense resource rungs; assume the named dot primitive.
    scalar_chunks = sum(divup(k,64)*m*r for k,m,r in s.matrices())
    projection = (scalar_chunks*(2 if f=='ternary' else 1)/4 if binary else
                  mac/16)
    # FP16 converts every eight streamed distinct coefficients via F16C on FP3.
    convert = (mac+2*L*(n-1)*D)/8 if f=='float16' else 0
    attention = 2*L*n*D/16  # direct FP32 mul or FMA: at most 16 products/cycle
    dense_rungs = {'L1 loads': reads/64, 'L1 stores': writes/32,
                   'projection arithmetic': projection, 'FP16 convert': convert,
                   'attention products': attention}
    # Both use FP0/1 when float. The integer dot multipliers occupy FP0 only.
    if floating:
        dense_rungs['projection + attention FP0/1'] = projection+attention
    elif not binary:
        dense_rungs['joint FP0/1 demand'] = (projection+2*attention)/2

    proj_instructions = (scalar_chunks*(2 if f=='ternary' else 1) if binary else
                         mac/(8 if floating else 16))
    dense_rungs['dispatch count/6'] = (proj_instructions+convert+2*attention+divup(V-1,8))/6
    dense_rungs['argmax comparator depth'] = levels(V)
    if binary:
        # A scalar POPCNT kernel fetches one word for every row and bit plane.
        dense_rungs['scalar mask loads/2'] = scalar_chunks*(2 if f=='ternary' else 1)/2
    paired={}
    if f=='int8':
        # Conditional third contract. Each SIMD tile produces 16 outputs, two
        # input columns per broadcast. Allow scalar tail loads and inactive lanes.
        groups=sum(divup(k,2)*divup(m,16)*r for k,m,r in s.matrices())
        tiles=sum(divup(m,16)*r for k,m,r in s.matrices())
        paired={'L1 loads': reads/64, 'L1 stores': writes/32,
                'paired multiply FP0': groups, 'attention FP0/1':attention,
                'joint FP0/1 demand':(groups+2*attention)/2,
                'dispatch count/6':(2*groups-tiles+2*attention+divup(V-1,8))/6,
                'argmax comparator depth':levels(V)}
    # Row dots. Count only necessary operations of this specified evaluation tree.
    # For 4-bit expand 16 packed bytes to 32 offset-binary bytes by widening,
    # mask/shift/mask/OR/subtract. Six vector instructions per chunk.
    vec = fp01 = fp23 = fp0 = fp3 = extract = scalar = loads = 0
    depth_by_k = {}
    chunks = hsumops = 0
    phase_costs = {}
    for k,m,r in s.matrices():
        rows=m*r
        if binary:
            g=divup(k,64)
            # XOR, POPCNT (and AND/live POPCNT for ternary); each mask is a scalar load.
            pc = 2 if f=='ternary' else 1
            loads += rows*g*pc
            scalar += rows*(g*(4 if f=='ternary' else 2)+(g-1)+1)
            depth_by_k[k] = (3 if f=='ternary' else 2)+levels(g)+1
            chunks += rows*g
            phase_costs[k,m]=max(depth_by_k[k],m*g*pc/2,m*(g*(4 if f=='ternary' else 2)+(g-1)+1)/6)
            continue
        g=divup(k,8*pair)
        a=rows*g
        chunks += a
        loads += a
        # Full eight-lane reduction, even for an underfilled final group.
        hsumops += rows*6
        vec += rows*6
        extract += rows
        if floating:
            fp01 += a
            fp23 += 3*rows
            vec += a
            if f=='float16':
                fp3 += a
                vec += a
            depth_by_k[k] = 5*g+3+2+3*3
        else:
            mult = 1 if f=='int16' else 2
            vec += mult*a+rows*(g-1)
            fp0 += mult*a
            if f=='4-bit':
                vec += 6*a
            depth_by_k[k] = (3 if mult==1 else 7)+(g-1)+3+2+3
        rowops = (6+g*(1+(f=='float16')) if floating else
                  6+g*(mult+6*(f=='4-bit'))+g-1)
        phase_costs[k,m]=max(depth_by_k[k],m*g/2,m,m*rowops/4,
                             m*g*(1 if f=='float16' else .5) if floating else m*g*mult)
    # Fixed positive weighting: rectified biased score + epsilon, reciprocal of sum.
    # Vector counts below are optimistic, ceil only within independent stages.
    def vmops(count):
        return divup(count,8)
    norms=2*L+1
    norm_vec=norms*(2*vmops(D)+vmops(D-1)+3)
    # count scalar arithmetic operations first for ragged heads; vectorization may mix heads.
    score_products=L*vmops(n*D)
    value_products=score_products
    products=score_products+value_products
    add_score=L*vmops(n*H*(d-1))
    add_value=L*vmops(D*(n-1))
    # Per score add position, max, add epsilon, multiply by reciprocal; per head reduce and invert.
    score_ops=L*(4*vmops(n*H)+vmops(H*(n-1))+vmops(H))
    residual_relu=L*(2*vmops(D)+vmops(F))
    argops=vmops(V-1)
    vec += norm_vec + products + add_score + add_value + score_ops + residual_relu+argops
    fp01 += products + norms*(2*vmops(D))+L*vmops(F)
    fp23 += add_score+add_value+2*L*vmops(D)
    # Keep FPU dispatch separate from integer/scalar macro-op dispatch. Folded memory
    # operands already count toward instructions; do not add loads again to dispatch.
    ops=vec+scalar
    row_rungs=dict(dense_rungs)
    row_rungs.update({'row weight load instructions': loads/2, 'row FP0':fp0,
                      'row FP3':fp3, 'row FP0/1':(fp01+fp0)/2,
                      'row FP2/3':(fp23+fp3)/2, 'row extract pipe':extract,
                      'vector issue/4':vec/4, 'dispatch/6':ops/6})
    norm = 3+3*levels(D)+3+3+5+3
    score=3+3*levels(d)
    weighting=3+1+3+3*levels(n)+5+3
    values=3+3*levels(n)
    # Score and value matvec explicitly use separate products and balanced sums.
    # Argmax comparison-only depth: optimistically one cycle per pairwise SIMD max.
    block=(2*norm+3*depth_by_k[D]+depth_by_k[F]+score+weighting+values+2*3+1)
    depth=L*block+norm+depth_by_k[D]+levels(V)
    row_rungs['stage DAG latency']=depth
    # Only for the expressly barriered DAG. Three simultaneously eligible QKV
    # maps share resources. Their depths overlap, their necessary pipe work adds.
    def map_cost(k,m,copies=1):
        if copies==1:
            return phase_costs[k,m]
        g=divup(k,64 if binary else 8*pair)
        if binary:
            pc=2 if f=='ternary' else 1
            return max(depth_by_k[k],copies*m*g*pc/2,
                       copies*m*(g*(4 if f=='ternary' else 2)+(g-1)+1)/6)
        mult=1 if f=='int16' else 2
        ops=6+(g*(1+(f=='float16')) if floating else g*(mult+6*(f=='4-bit'))+g-1)
        peak=(1 if f=='float16' else .5) if floating else mult
        return max(depth_by_k[k],copies*m*g*peak,copies*m,copies*m*ops/4)
    one_norm=max(norm,norm_vec/norms/4)
    score_cost=max(score,score_products/L/2,add_score/L/2)
    weight_cost=max(weighting,score_ops/L/4)
    value_cost=max(values,value_products/L/2,add_value/L/2)
    res=max(3,vmops(D)/2)
    relu=max(1,vmops(F)/2)
    block_cost=(2*one_norm+map_cost(D,D,3)+score_cost+weight_cost+value_cost+
                map_cost(D,D)+2*res+map_cost(D,F)+relu+map_cost(F,D))
    row_rungs['sum of disjoint stage floors']=L*block_cost+one_norm+map_cost(D,V)+max(levels(V),argops/2)
    return dict(n=n,reads=reads,writes=writes,mac=mac,attmac=2*L*n*D,
                chunks=chunks,hsumops=hsumops,ops=ops,vec=vec,norm=norm,score=score,
                weighting=weighting,values=values,block=block,projdepth=depth_by_k,
                dense=dense_rungs,row=row_rungs,paired=paired)

def show_rungs(name,rungs):
    print(name)
    peak=max(rungs.values())
    for k,v in rungs.items():
        print(f'  {k:32s} {v:10.2f} core cycles'+('  * binding' if v==peak else ''))
    print(f'  rate ceilings at 3.7 / 4.3 GHz: {3.7e9/peak:,.0f} / {4.3e9/peak:,.0f} tokens/s')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('V','D','H','L','F','T'):
        parser.add_argument('--'+key,type=int,required=True)
    parser.add_argument('--format',choices=FORMATS,required=True)
    parser.add_argument('--context',choices=['standard','ring'],required=True)
    parser.add_argument('--position',type=int,help='zero-based standard-window position, default T-1')
    parser.add_argument('--reserve',type=int,default=2048)
    args=parser.parse_args()
    s=Shape(*(getattr(args,k) for k in ('V','D','H','L','F','T')),args.format)
    if min(s.V,s.D,s.H,s.L,s.F,s.T)<1 or s.D%s.H or args.reserve<0:
        parser.error('positive dimensions, H divides D, reserve >= 0 required')
    if args.position is not None and (args.context!='standard' or not 0<=args.position<s.T):
        parser.error('--position is for standard windows and must lie in [0,T)')
    space=s.space(args.reserve)
    print('Storage tiers (bytes unless labelled); independent coefficients, untied readout.')
    for k,v in space.items():
        print(f'  {k:24s} {v:10d}')
    for cap in (32768,49152):
        print(f'  {cap//1024} KiB: '+('fits' if space['budget']<=cap else 'exceeds budget')+
              f', {cap-space["budget"]:+d} bytes after reserve')
    n=(args.position+1 if args.position is not None else s.T)
    z=model(s,n)
    print(f'Active keys {n}; PROVED comparison-only argmax >= {s.V-1} scalar comparisons,'
          f' >= {levels(s.V)} binary levels.')
    print(f'Direct projection / attention MAC-equivalents {z["mac"]} / {z["attmac"]};'
          f' mandatory streamed reads / writes {z["reads"]} / {z["writes"]} B.')
    print(f'Row projection chunks {z["chunks"]}, horizontal reduction instructions {z["hsumops"]};'
          f' counted macro-op lower bound {z["ops"]}, vector instructions >= {z["vec"]}.')
    print(f'Row DAG depths: norm {z["norm"]}, projections by input {z["projdepth"]},'
          f' score {z["score"]}, weighting {z["weighting"]}, value {z["values"]}, block {z["block"]}.')
    show_rungs('MODEL A: direct streamed named products, optimistic layout',z['dense'])
    show_rungs('MODEL B: additional restrictions of full-row DAG in BOUNDS.md',z['row'])
    if z['paired']:
        show_rungs('MODEL C: paired int8 columns, bounded exact int16 sums only',z['paired'])
    if args.context=='standard':
        for key in (('dense','row','paired') if z['paired'] else ('dense','row')):
            total=sum(max(model(s,j)[key].values()) for j in range(1,s.T+1))
            print(f'  MODEL {key}: fill {total:.1f} cyc, mean {total/s.T:.2f} cyc/token')
if __name__=='__main__':
    main()
