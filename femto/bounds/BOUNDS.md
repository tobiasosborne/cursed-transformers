# One greedy decoder stream on a Zen 2 core

## Results to use when judging a kernel

- **Measured calibration.** On logical CPU 48 of this 3970X, the dependent one-cycle integer ADD reference took **0.8710 TSC ticks/core cycle**, or **4.240 GHz** given the guest's 3.693075 GHz TSC. The eight full-decoder runs had individual reference factors **0.8556–0.8811** (4.19–4.32 GHz). These are estimates of active frequency near the benchmark. The rate columns hold core frequency fixed at the requested 3.7 and 4.3 GHz.
- **MODEL, widened int8.** One 256-bit VPMADDUBSW and one VPMADDWD both need FP0. They take at least **2 cycles per 32 useful MACs**, or **1/16 cycle/MAC**. The mixed-instruction benchmark measured **2.086 cycles** minimum and median. Signed int16 with VPMADDWD alone also has a **1/16 cycle/MAC** projection floor.
- **MODEL, bounded int8.** Interleaving two weight columns for 16 outputs, broadcasting two input bytes, and accumulating signed words lowers the projection floor to **1/32 cycle/MAC**. The group including the broadcast measured **1.001 / 1.003 cycles** minimum/median. The range proof below is part of this result.
- **MODEL, requested int8 example.** For V=64, D=32, H=4, L=1, F=T=64, the dense widened arithmetic floor is **640 cycles/token**. The separate row-dot, full-stage-barrier model gives **1,048.25 cycles**. The bounded paired-column contract gives **416 cycles** including shared FP0/1 demand. Compare a kernel only with contracts it satisfies.
- **BEST-KNOWN measured here.** An independent full-token decoder using int32 accumulation and interleaving four input bytes measured **3,732 / 3,794 estimated core cycles** minimum/median on that shape. At the observed TSC rate, 3,193.27 minimum ticks corresponds to **1.157 million tokens/s**. The 640-cycle floor gives a ceiling, not a prediction of attainable speed.
- The example needs **12,288 B** of weights, **4,096 B** of KV, and **20,544 B** total under the stated scratch, stack and reserve policy. With V=T=64, H=4, L=1, F=2D, widths in multiples of eight, the 32 KiB maximum widths range from **16 (FP32)** to **96 (binary)**. With 48 KiB these become **24** and **136**.
- A full ring and the last step of an absolute window perform the same dense attention products. A fill averages **(T+1)/2** keys per step. Re-indexing learned absolute positions normally invalidates the historical K/V. Even a relative-position multilayer ring can retain information older than T via cached states.
- The projection instruction, KV precision, accuracy contract and materialization policy matter as much as the coefficient bit count. The report supplies measured kernel costs for all seven formats. No positive, shape-proportional cycle floor is established for arbitrary preprocessed fixed weights and unrestricted output approximations.

## Problem and comparison contracts

One batch-one step consumes the preceding token ID, generates the next ID, and persists the new K/V. Assume one hot physical core, finite operands, fixed tie break (first maximum), no speculative token branches, aligned L1 hits, private working data, dense independent weights, and no biases, learned norm parameters, or tied weights. Positions come from a computed absolute feature in the window or an age bias in the ring. A learned position matrix is a separately priced option. The calculations cover the steady-state recurrent operation, excluding prompt ingestion and model loading.

**PROVED, representation.** An arbitrary choice among M distinguishable objects requires at least ceil(log2 M) bits in the worst case. The weight counts below describe all coefficient bit patterns (and all independent ternary symbols). A fixed particular model may compress much more. The KV array size is a chosen cache representation. Reachable hidden states of a particular decoder need not fill its Cartesian product of bit patterns.

**PROVED, selection.** For V unrestricted logits under pairwise comparisons, at least V−1 losers must be eliminated, and a fan-in-two comparison tree has depth at least ceil(log2 V). SIMD compares several pairs at once. A comparison can propagate both the value and the winning index. The arithmetic cost of deriving those logits does not follow from the selection theorem.

**MODEL A** streams fresh weight operands from L1 each step, reads every old K/V once, retains the new slot in registers if useful, and writes four bytes of token output. Every dense product is evaluated by the named primitive. Direct scores and weighted values use FP32 MUL or FMA regardless of projection format. FP16 storage requires F16C conversion. The binary and ternary cases use scalar 64-bit POPCNT on row chunks, with one and two streamed weight masks respectively. Arbitrary fusion of independent operations and ideal lane packing are allowed except for these primitive restrictions. A lookup-specialized kernel, an integer-attention kernel, a permanently register-resident matrix, or cached ternary row population counts can require a different model. Moving the token result entirely into a register removes four store bytes.

**MODEL B** uses an explicit implementation-independent *reference algorithm* with full row reductions, separate soft-weight stages, RMSNorm and barriers between complete stages. This model is for testing the price of that computation graph. It does not impose that graph on the assembly implementation. **MODEL C** instead allows bounded int8 pairwise columns with 16-bit accumulators and the same FP32 attention as A. Model C replaces A's int8 widening premise. Do not maximize over A, B and C to judge an arbitrary program. Within any one compatible contract take the maximum of its valid rungs.

**BEST-KNOWN cost** here means the fastest observed cost of the supplied complete independent reference kernel for each listed shape during this study. It is an empirical, feasible cost estimate for that arithmetic, without a claim about a global record or the performance of another implementation. Different precisions and activation functions compute different models. None of the speed comparisons establishes equal task quality or bit-identical logits.

## Capacity

Let W = L(4D²+2DF)+VD be the projected coefficients consumed each step, and P = W+VD the stored parameters including the untied embedding. An embedding lookup touches one D-vector. For B-bit coefficients the information floor is BP bits, or ceil(P log2 3) bits for ternary. The concrete program uses 2 bits/ternary weight in separate occupied and sign planes. A base-3 packed stream can use five trits per byte and requires more decoding. Float16 coefficients are computed in FP32. Integer projections accumulate in int32 except under contract C. The low-bit models below keep int8 K/V, FP32 residual state and scores. Binary and ternary projections quantize the input to signs. The quantization happens again at each projection, including the readout.

| format | bytes per weight row with k inputs | K/V bytes per value | projection inputs |
|---|---|---|---|
| FP32 / FP16 | 4k / 2k | 4 / 2 | FP32 |
| int16 / int8 | 2k / k | 2 / 1 | signed words / unsigned bytes |
| signed 4-bit | ceil(k/2) | 1 | unsigned bytes |
| ternary | 2 ceil(k/8) | 1 | binary signs |
| binary | ceil(k/8) | 1 | binary signs |

**Space tiers.** The calculator prints the PROVED weight information floor in bits, a contiguous fixed-code stream in bytes, individual byte- and 64-bit-word-aligned coefficient alternatives, the actual row-packed layout, and the complete resident arena. For ternary the fixed code costs two bits before rounding. For int8 D=32, P=12,288, the weight tiers are 98,304 bits, 12,288 packed bytes, 12,288 individually byte-aligned bytes, and 98,304 individually word-aligned bytes. There are no per-tensor heap headers or pointers in the design budget. The weight matrices share one region. Grouped SIMD tiles can be stored densely when the dimensions divide the tile sizes. An implementation which pads every row or plane to a vector or line must charge its actual strides.

Budget 2LTD·bKV for the cache, 4(6D+F+T) bytes for reusable FP32 vectors and one head of scores, plus round32(4 max(D,F)) staging. Q/K/V, the residual, normalized state and block temporary can reuse these slots by liveness. Stream the readout for large V. Allocate 64 B for constants and counters, 512 B of hot stack, and **2,048 B reserve**. Align the five sections individually to 64 B and add the reserve after rounding. Pages occupied are ceil(resident/4096) for a page-aligned arena. Partial end pages consume only their touched lines in L1. Extra lookup tables, per-channel scales, allocator metadata, token history and the actual compiler spill footprint must be charged if used. The C++ timing witness has its own compiler stack layout and a temporary V-logit array. The budget describes a feasible hand-managed arena, not a measurement of that stack.

All example rows have V=T=64, H=4, L=1 and F=2D. Max D holds these choices fixed, searching multiples of eight. Each of the last three maxima varies **one** dimension with the other dimensions fixed to the row values. There is no single largest tuple under the componentwise order.

| format | D | F | P | weights B | KV B | scratch B | total incl. reserve B | max D at 32 / 48 KiB | max L / T / V separately at this D, 32 KiB |
|---|---|---|---|---|---|---|---|---|---|
| float32 | 16 | 32 | 4096 | 16384 | 8192 | 896 | 28096 | 16 / 24 | 1 / 99 / 100 |
| float16 | 24 | 48 | 7680 | 15360 | 6144 | 1216 | 25344 | 24 / 32 | 1 / 138 / 141 |
| int16 | 24 | 48 | 7680 | 15360 | 6144 | 1216 | 25344 | 24 / 32 | 1 / 138 / 141 |
| int8 | 40 | 80 | 17920 | 17920 | 5120 | 1856 | 27520 | 40 / 56 | 1 / 126 / 129 |
| int8 | 32 | 64 | 12288 | 12288 | 4096 | 1536 | 20544 | 40 / 56 | 1 / 243 / 255 |
| 4-bit | 56 | 112 | 32256 | 16128 | 7168 | 2496 | 28416 | 56 / 80 | 1 / 101 / 141 |
| ternary | 80 | 160 | 61440 | 15360 | 10240 | 3456 | 31680 | 80 / 104 | 1 / 70 / 91 |
| 1-bit | 96 | 192 | 86016 | 10752 | 12288 | 4096 | 29760 | 96 / 136 | 1 / 79 / 189 |

Learned absolute embeddings add TD coefficients and one row read. Tying the embedding and readout saves VD stored weights, with the readout still consuming VD products. Learned RMS scales add (2L+1)D coefficients. LayerNorm with learned shift and scale doubles that count. Q/K/V/output/MLP affine biases add L(5D+F) and an optional classifier bias adds V. A learned per-head age-bias table adds HT values if shared across blocks, LHT otherwise. A ring needs a cursor, and an exact sliding-window rebuild needs T token IDs (ceil(log2 V) bits each, or practical byte/word IDs). These options are absent from the sample table.

**Associativity.** AMD gives 32 KiB, eight ways, 64-byte lines. This gives 64 sets, selected in the usual L1 layout by page-offset bits 6…11. Nine live lines at the same offset in nine 4 KiB pages contend for eight ways despite a total useful footprint of only 576 B. A single contiguous, line-aligned arena spaced across sets minimizes this issue. Skew starts of separately allocated matrices, KV, scores and stack. Avoid a 4 KiB stride among frequently revisited rows. Four KiB of a contiguous arena contributes one line to each set. SMT siblings spend the same way budget. At 48 KiB rerun the capacity inequality with 16,384 more bytes. The time constants in this report apply only to Zen 2. A target with a different set count or associativity needs its own mapping check. [AMD guide §§2.6, 2.12 and 2.14](https://docs.amd.com/v/u/en-US/56305)

Golden Cove P-cores and the documented Zen 5 EPYC core have 48 KiB L1d. With 12 ways and 64-byte lines, this still gives 64 sets, now with twelve resident lines per set. [Intel Alder Lake datasheet](https://edc.intel.com/content/www/us/en/design/ipla/software-development-platforms/client/platforms/alder-lake-desktop/12th-generation-intel-core-processors-datasheet-volume-1-of-2/009/ia-cores-level-1-and-level-2-caches/), [AMD Zen 5 core diagram, p. 8](https://www.amd.com/content/dam/amd/en/documents/epyc-business-docs/white-papers/amd-epyc-smt-technology-brief.pdf)

## Zen 2 hardware used in the models

The local probe on 2026-12-02 found Family 17h model 31h, 32 physical cores, 64 logical CPUs, Microsoft hypervisor, 32 KiB L1d and L1i and 512 KiB L2 per core, 64-byte lines and 4 KiB pages. Linux reports CPU 48 paired with 49. The chip supports AVX2, FMA3, F16C, BMI2 and POPCNT. Its ISA has neither byte dot-product VNNI nor vector POPCNT. Hardware counter values were unavailable in this WSL environment. Instruction-specific lookup and local timings are in the appendix.

| resource | looked up, unless explicitly measured | source |
|---|---|---|
| front end | 32 instruction bytes/cycle fetch, traditional decode up to 4 instructions/cycle, op-cache delivery up to 8, dispatch up to 6 macro-ops/cycle, commit up to 8 | [AMD 56305 §§2.6.1, 2.9–2.10](https://docs.amd.com/v/u/en-US/56305) |
| op cache | 64 sets × 8 ways × up to 8 instructions = 4,096 peak slots. Entry constraints include a single aligned 64-byte region and immediate/displacement limits. Fog found a little over half the nominal capacity effective in his single-thread test | [AMD §2.9.1](https://docs.amd.com/v/u/en-US/56305), [Fog §22.5](https://agner.org/optimize/microarchitecture.pdf) |
| out of order | 224 macro-ops in retire queue, 112 per active SMT thread. Four 16-entry integer ALU schedulers, one 28-entry AGU scheduler, FP scheduler 36 µops with another 64 non-scheduling entries. Up to 4 FP µops dispatched/issued per cycle | [AMD §§2.10–2.11](https://docs.amd.com/v/u/en-US/56305) |
| L1d bandwidth | two 256-bit reads plus one 256-bit write/cycle simultaneously when addressing, alignment and access mix permit. Load queue 44, store queue 48 | [AMD §2.12](https://docs.amd.com/v/u/en-US/56305) |
| load-to-use | base+disp integer 4 cycles, FP/vector consumer 7. Complex addressing can add 1. A measured aligned pointer chain gave 3.999 / 4.129 cycles; loading a YMM and returning its low qword to the address dependency gave 9.160 / 9.232 cycles for the **composite**. Fog lists 4 for VMOVDQA itself under his timing convention | [AMD §2.12](https://docs.amd.com/v/u/en-US/56305), [Fog Zen 2 tables](https://agner.org/optimize/instruction_tables.pdf) |
| store forwarding | an older store must cover all the load bytes with its data ready. Measured same-address aligned 32-byte store → 32-byte load → next store-data chain **9.295 / 9.369 cycles** per pair. Fog reports an additional 6–7 cycles for partial overlap, and special mirroring for certain scalar stores/loads | [AMD §2.12](https://docs.amd.com/v/u/en-US/56305), [Fog §§22.17–18](https://agner.org/optimize/microarchitecture.pdf) |
| misprediction | 12–18 cycles depending on branch and instruction source. No fixed per-token misprediction charge | [AMD §2.8](https://docs.amd.com/v/u/en-US/56305) |

AMD's macro-op front end and FP execution µops are different accounting domains. The calculator charges a conservative one dispatched macro-op per counted ordinary instruction, even where an instruction may decompose into several. It charges one FP issue slot per counted ordinary vector arithmetic instruction, as a lower bound. Memory-source instructions can fold their operand, while the actual load still consumes an L1 load opportunity. An isolated instruction reciprocal throughput can include front-end or divider limits; it is unsafe to add individual throughputs for instructions that use different pipes.

## Time ladder

Let n=t+1 for the standard window and n=T for a full ring. Direct evaluation uses W projection MAC-equivalents and 2LnD attention MAC-equivalents. H changes the sizes of reductions but cancels in Hnd=nD. A MAC-equivalent means one scalar weight/input product and its contribution to the dot. It can correspond to one FMA, a fraction of a SIMD instruction, or a bit operation amortized over many products.

**Input/output MODEL.** For row storage size R(k), sum mR(k) over projection matrices (including multiplicity); then add R(D)+2L(n−1)DbKV. Those are mandatory **read bytes for this streaming contract**. Store 2LDbKV+4 bytes. The bandwidth rung is max(read/64, write/32). This omits scratch traffic, reloading the new K/V and access-granularity losses. For example, 10,240+32+2·63·32 = 14,304 B read, 68 B written, giving 223.50 and 2.125 cycles. One scalar load can consume a whole load slot; the scalar binary mask rung counts the actual number of word loads divided by two. With invariant weights specialized into code, there is no theorem requiring every weight to cross the L1d interface on every step.

**Arithmetic MODEL.** Let A=2LnD/16 cycles for FP32 attention products and J the projection issue cycles. FP32 uses J=W/16, with two eight-lane FMAs/cycle. Both consume FP0/1 so the joint bound is J+A. For stored half precision the same FMA issue applies, plus (W+2L(n−1)D)/8 cycles for FP3 conversions of weights and old K/V. Embedding and current-slot conversions are omitted to allow bypass. Native FP16 FMA would change this. For int16 and widened int8, J=W/16 all on FP0, and the shared two-pipe bound is (J+2A)/2. Take its maximum with J, A, and the other rungs. For low-bit weight masks, scalar POPCNT and floating attention use separate arithmetic pipes. The front-end rung sums a lower bound on dispatched instructions divided by six. A also includes ceil(log2 V) cycles for the comparator tree under a one-cycle-minimum compare assumption. The calculator prints every rung and flags ties.

### What three integer matvecs actually buy

| organization | useful full-width work | MODEL product-pipe floor | local minimum / median, core cycles per group | extra work |
|---|---|---|---|---|
| (a) int8 row dot, widened | 32 unsigned-byte × signed-byte products. VPMADDUBSW → 16 pair sums, VPMADDWD with ones → 8 dwords | 2/32 = **0.06250 cyc/MAC** | 2.086 / 2.086 for the independent two-instruction group (×1.043 / ×1.043 of 2); dependent chain 6.996 / 7.200 vs 7 | add across vectors in dwords, then horizontally sum eight lanes per output |
| (b) int8 paired columns, bounded | 2 input bytes broadcast as one word, 16 interleaved weight pairs → 16 separate output words; VPADDW with each output's accumulator | 1/32 = **0.03125 cyc/MAC** | 1.001 / 1.003 including memory broadcast, weight load and word add (×1.001 / ×1.003 of 1) | no horizontal sum; handle tails and final scale. FP0 handles the multiply and another eligible pipe can handle the add |
| (c) int16 paired columns | 2 input words broadcast as one dword × 8 interleaved weight pairs → 8 signed dword updates | 1/16 = **0.06250 cyc/MAC** | 1.000 / 1.000 for VPMADDWD with memory weights plus VPADDD, prebroadcast input (×1.000 / ×1.000 of 1) | no horizontal sum for paired columns. A row layout has an eight-lane reduction |

**Exactness for (b).** For output i, pair j gives pⱼ=u₂ⱼwᵢ,₂ⱼ+u₂ⱼ₊₁wᵢ,₂ⱼ₊₁, with u∈[0,255] and w∈[−128,127]. Every pⱼ must be in [−32768,32767], because VPMADDUBSW saturates before accumulation. Every signed accumulator value required as an exact intermediate (including any bias, partial tile sums and recombination) must also fit that interval. VPADDW wraps on overflow. A simple sufficient certificate for every input in 0…U is U·Σ|wᵢⱼ|+|biasᵢ| ≤ 32767 per row. A sharper certificate bounds the positive and negative weight sums separately: UΣmax(w,0)+max(bias,0) ≤ 32767 and UΣmin(w,0)+min(bias,0) ≥ −32768. Uniform |w|≤B gives kUB+|bias|≤32767. For k=32, U=31 and B=31 give 30,752. For k=64 those same bounds already allow 61,504. Certify the readout and both MLP widths, or accumulate bounded tiles and sign-extend each tile to int32. If only the final modular sum is observed, some wrapped intermediates can cancel; that is a different proof from maintaining exact word sums at every step. Signed activations offset into unsigned bytes need a row-sum correction or a different kernel. Charge its metadata and arithmetic.

For (a) the **pair saturation condition still applies**. U≤127 with full signed-byte weights suffices for pairs; a 255×127 pair can already overflow. The complete widened sum and any intermediate must fit the int32 contract. For (c) signed words have an extreme case: (−32768)²+(−32768)² = 2³¹, which does not fit a signed dword. Prove a safe range, choose wider intermediate precision, or specify modulo arithmetic. None of these three instruction rates establishes equivalent arithmetic over unrestricted inputs.

For the requested int8 shape, model C requires Σ ceil(k/2)ceil(m/16) = 320 VPMADDUBSW groups. FP0/1 must also deliver 512 eight-lane FP attention multiplications, so the joint floor is (320+512)/2 = **416 cycles** (8.89 / 10.34 Mtok/s). This is why halving the dense product floor from 640 to 320 does not halve the whole-token floor. The full-token witness uses (a)'s widening scheme arranged as **four-column** tiles, with no row horizontal sum. Its measurements cannot certify (b)'s narrower numeric range.

### Matrix layout, widening and reductions

For an m-by-k projection, write g=ceil(k/q). Count each matrix independently; Q/K/V each require work, although their latency can overlap. Full rows of FP32 and FP16 take q=8, int16 q=16, widened int8 and unpacked 4-bit q=32.

| restricted organization | arithmetic and data movement counted |
|---|---|
| FP32 row dot | mg FMAs, m reductions of eight dwords. With one accumulator per row the dot chain is 5g cycles before the horizontal reduction. Multiple row chunks can use independent accumulators at the price of a final merge. |
| FP32 broadcast-column | k ceil(m/8) FMAs and at least k broadcasts for the version broadcasting each input once. One accumulator per eight outputs has 5k dependent cycles. Split into r independent chains for about 5 ceil(k/r)+3 ceil(log2 r) arithmetic depth. No horizontal reduction. Zen 2 needs about ten independent FMA accumulators to cover 5 cycles at two FMAs/cycle. x86-64 AVX2 has 16 architectural YMM registers, including operands. |
| widened integer row dot | int16 uses mg VPMADDWD. Int8 uses mg VPMADDUBSW **and** mg VPMADDWD. Add m(g−1) dword vectors, then reduce eight dwords per row. Widening a pair before saturating it is necessary for unrestricted byte data; splitting values or using signed-word products changes the count. |
| widened four-column int8 | ceil(k/4)ceil(m/8) groups, two FP0 multiply-add instructions/group, dword accumulation, and one input-dword broadcast per input group when reused across output tiles. Same 1/16 product rate as widened rows with full tiles; no horizontal reduction. |
| paired columns | int8 bounded: ceil(k/2)ceil(m/16) word-dot groups and a word add per group after the first. Int16: ceil(k/2)ceil(m/8) dword-dot groups. A scalar-column integer multiply layout that widens bytes to words and uses one lane per output per column loses the packed adjacent-pair advantage. |
| 4-bit | The budget packs offset-binary nibbles (stored value minus eight). One implementation expands 16 packed bytes to 16 words, masks low nibble, shifts high nibble into the second byte, masks, ORs and subtracts eight from both bytes. Six vector instructions per 32 weights before the widened byte dot. A two-column-plane packing or a small shuffle LUT changes the unpack graph. |
| binary signs | For k valid bits, dot = k−2 popcnt(x XOR w). Use ceil(k/64) word chunks per row, one xor and one scalar POPCNT per chunk, then combine. Clear tail padding. The CPU has no AVX2 vector POPCNT. For many rows one can use low/high nibble lookup via VPSHUFB, add byte counts, reduce with VPSADBW, and amortize horizontal sums. |
| ternary weights, sign inputs | Store sign and live masks. Dot = popcnt(live)−2 popcnt((x XOR sign) AND live), summed over chunks. Row nnz can be precomputed once with additional storage, eliminating one population count per chunk at run time. For b-bit activations one alternative is to repeat masked population counts for each of b bitplanes and combine them with place weights (negative high plane for two’s complement). The one-plane timing applies only to sign inputs. |

A concrete eight-lane horizontal tree uses VEXTRACTI128/VEXTRACTF128, one add of high/low halves, then two shuffles and two adds. That is **six instructions per output row**. For integers their modeled serial latency is 3+1+1+1+1+1 = 8 cycles, and for floats it is 3+3+1+3+1+3 = 14 cycles. These are arithmetic-path models with free operand availability and optimistic domain bypasses. VPHADDD is a lane-local operation, and does not by itself bridge the 128-bit halves. VPSHUFB has separate 16-byte tables in each half. VPERMD can cross halves but its data-operand latency is eight cycles versus three for the index. Memory VBROADCASTSS has a different cost from broadcasting an XMM register. [Instruction appendix below](#instruction-lookup)

### Latency of the reference graph

Let ℓ(x)=ceil(log2 x), ℓ(1)=0. Assume balanced binary trees, FP add/mul latency 3, FMA 5, max 1, approximate reciprocal and reciprocal square root 5. These are **MODEL** stage latencies; lookup upper bounds by themselves cannot prove minima. We used AMD's register-operation documentation and local dependent chains for these constants. Every quantity below is in core cycles; data are assumed ready at issue. The scope of the summed depth is the specified stage barriers. A kernel can stream partial scores and use online normalization, overlap readiness across projections, delay a common divisor or use a different reduction tree.

| stage | restricted latency arithmetic |
|---|---|
| RMSNorm N(D) | square 3; sum 3ℓ(D); multiply by 1/D, add epsilon, VRSQRTPS and rescale vector: 3+3+5+3. Total 17+3ℓ(D). Omits reduction shuffles. |
| projection P(k) | float 5g+14. Signed words 3+(g−1)+8. Widened bytes 4+3+(g−1)+8. Ignore conversion/unpacking on the activation path when weights might be prepared early. Scalar binary ≥2+ℓ(g)+1 and ternary ≥3+ℓ(g)+1 for the chosen word-mask reduction with g=ceil(k/64). |
| Q/K/V | one P(D) on the critical path, three times the projection work. Value map can proceed while computing scores. |
| score per slot | separate dot products, 3+3ℓ(d). Position bias is counted in the following stage. |
| weighting n slots | add positional bias 3, max(score,0) 1, add positive epsilon 3, sum 3ℓ(n), reciprocal 5, scale weights 3. Total 15+3ℓ(n). |
| weighted value per dimension | 3+3ℓ(n), with all weights available first. A streaming unnormalized numerator/denominator can remove this barrier under a compatible numeric contract. |
| attention out, MLP | P(D), add residual 3, norm, P(D), ReLU 1, P(F), residual 3. |
| readout and selection | final N(D)+P(D)+ℓ(V). Index tie handling, scalar extraction and next embedding-address latency can add time. |

Thus a block's depth is 2N+3P(D)+P(F)+score+weighting+value+7. Multiply by L, then add final norm, readout and argmax. For the D=32 int8 reference, N=32, P(32)=15, P(64)=16, score=12, weighting=33, value=21, block=198, and full depth **251 cycles**. With V=D=F=8, H=L=1 and T=4, the FP32 stage path is **225 cycles**, versus only **108.75** for vector issue and **32** for streamed direct product throughput. At this scale assuming enough independent FMAs is particularly misleading.

If the norm requires a true square root followed by a division, substitute the chosen VSQRTPS and VDIVPS operand-path timings, approximately 14 and 10 cycles for the tested normal values. For example, compute sqrt(mean+epsilon), then divide each x by it: this replaces the 5+3 rsqrt-and-rescale tail with approximately 14+10. Division and square root have separate *throughput* constraints too. A Newton refinement after rsqrt adds its multiply/FMA chain. A two-pass LayerNorm additionally needs a mean reduction and centering before reducing squared deviations. A one-pass E[x²]−E[x]² graph allows overlapping reductions at the cost of different rounding and possible cancellation. Affine scale and bias can often be folded into subsequent weights and biases; sample-dependent normalization generally cannot.

For max-subtracted softmax, the materialized path is max over n (at least ℓ(n) one-cycle comparisons), subtract (3), exponential cost E, sum (3ℓ(n)), reciprocal (5) and multiply (3), before the value reduction. Include position bias first if required. There is no AVX2 packed-exp instruction. E depends on range, accuracy, rounding and function library. For example a chosen degree-p Horner polynomial contributes p dependent FMAs (5p) after range reduction; interval reduction, scale reconstruction and any exp special cases cost extra. Degree alone gives no error guarantee. Base-two weights with a fractional polynomial, an integer shift for integral exponents, or a quantized 16-entry shuffle LUT each define a specific approximation. A rectified score plus epsilon is the positive normalized weighting timed here. A positive epsilon also makes its normalizing sum nonzero. Bitwise reference softmax and any of these alternatives can select different tokens at small logit margins.

### Numerical ladders

Each entry here is a **MODEL floor** (or rate ceiling derived from it). Mtok/s is million tokens per second. These are sustained single-stream ceilings at fixed core frequency, f/C, with f in cycles/s. The benchmark measurements appear in the next section. A floor that is flat over part of the window can conceal increasing work below another bottleneck.

| format | D | projection MAC | attention MAC | read / store cyc | projection / F16C cyc | attention cyc | dispatch cyc | A max cyc | A ceiling Mtok/s 3.7 / 4.3 |
|---|---|---|---|---|---|---|---|---|---|
| float32 | 16 | 3072 | 2048 | 319.0 / 4.1 | 192.0 / 0.0 | 128.0 | 108.0 | 320.0 | 11.56 / 13.44 |
| float16 | 24 | 6144 | 3072 | 287.2 / 3.1 | 384.0 / 1146.0 | 192.0 | 384.3 | 1146.0 | 3.23 / 3.75 |
| int16 | 24 | 6144 | 3072 | 287.2 / 3.1 | 384.0 / 0.0 | 192.0 | 129.3 | 384.0 | 9.64 / 11.20 |
| int8 | 40 | 15360 | 5120 | 319.4 / 2.6 | 960.0 / 0.0 | 320.0 | 268.0 | 960.0 | 3.85 / 4.48 |
| int8 | 32 | 10240 | 4096 | 223.5 / 2.1 | 640.0 / 0.0 | 256.0 | 193.3 | 640.0 | 5.78 / 6.72 |
| 4-bit | 56 | 28672 | 7168 | 334.7 / 3.6 | 1792.0 / 0.0 | 448.0 | 449.3 | 1792.0 | 2.06 / 2.40 |
| ternary | 80 | 56320 | 10240 | 377.8 / 5.1 | 664.0 / 0.0 | 640.0 | 657.3 | 1328.0 | 2.79 / 3.24 |
| 1-bit | 96 | 79872 | 12288 | 345.2 / 6.1 | 392.0 / 0.0 | 768.0 | 518.7 | 784.0 | 4.72 / 5.48 |

For model B, add the row instruction counts above and lower bounds on vector ops for norm, attention, residual and argmax (optimistic eight-lane packing). A separate mul-and-sum score graph requires LnD products and LnH(d−1) adds; the value stage requires LnD products and LD(n−1) adds. RMSNorm performs D squares, D−1 sum adds, mean scale, epsilon add, reciprocal square root and D final scales. Weighting performs nH adds of position, maxima, epsilon additions and final multiplies per layer, plus H(n−1) sum adds and H reciprocals. Two residual additions need 2LD scalar adds; ReLU needs LF maxima. Compute whole-graph bounds using required FP0-only, FP3-only, shared FP0/1 and FP2/3 resources, FP2 extracts, total FP instructions/4, total macro-ops/6, memory and maximum dependency depth. For the sequential stage version, one can also **sum** per-stage maxima because the stage barriers explicitly prevent overlap. The three Q/K/V maps share one stage. The last column maximizes over all compatible rungs; the calculator shows the intermediate port counts.

| format | D | horizontal ops | counted ops | vector/4 cyc | dispatch/6 cyc | critical path cyc | disjoint stages cyc | B max cyc | B ceiling Mtok/s 3.7 / 4.3 |
|---|---|---|---|---|---|---|---|---|---|
| float32 | 16 | 1056 | 2122 | 530.5 | 353.7 | 293 | 629.2 | 629.2 | 5.88 / 6.83 |
| float16 | 24 | 1392 | 3878 | 969.5 | 646.3 | 335 | 1111.2 | 1146.0 | 3.23 / 3.75 |
| int16 | 24 | 1392 | 3086 | 771.5 | 514.3 | 236 | 883.2 | 883.2 | 4.19 / 4.87 |
| int8 | 40 | 2064 | 5390 | 1347.5 | 898.3 | 268 | 1938.2 | 1938.2 | 1.91 / 2.22 |
| int8 | 32 | 1728 | 3618 | 904.5 | 603.0 | 251 | 1048.2 | 1048.2 | 3.53 / 4.10 |
| 4-bit | 56 | 2736 | 13518 | 3379.5 | 2253.0 | 269 | 3487.2 | 3487.2 | 1.06 / 1.23 |
| ternary | 80 | 0 | 9466 | 706.5 | 1577.7 | 225 | 2148.2 | 2148.2 | 1.72 / 2.00 |
| 1-bit | 96 | 0 | 8066 | 840.5 | 1344.3 | 220 | 1736.2 | 1736.2 | 2.13 / 2.48 |

As an example of front-end residency, model B counts at least 3,618 dynamic ordinary instructions in the int8 D=32 step and 5,390 in the D=40 step. A fully unrolled, single-copy straight-line implementation of the latter cannot fit the 4,096-slot op cache. The former may exceed the *effective* capacity after address displacements, immediate limits, constants, index operations and branches. The 32 KiB L1i is an independent byte budget. Static code size can be far smaller than dynamic work when looping over a microkernel. Partial unrolling exposes independent accumulators with limited code growth. No cycles are charged just for crossing a nominal capacity threshold; a dispatch bound or an instruction-cache miss count needs an actual instruction stream.

## Achieved full-token costs

These independent C++/AVX2 timing witnesses perform the complete recurrence, including quantization, ring update, positional bias, RMS normalization, positive normalized attention, MLP, readout and first-index argmax. They do not use or inspect the other implementation. Full-ring states are warmed for 512 steps, followed by 15 batches of 2,048 **dependent** tokens. The final token and an externally visible token store keep the chain live. K/V layout streams across eight physical positions at a time; per-slot age is (cursor−slot) mod T. The integer models use grouped column weights with four partial dword accumulators; the floating models use rows. The int8/4-bit witness truncates clamped 32x to [0,127]; int16 to [−127,127]; packed binary inputs use a sign comparison. Integer cache values use a fixed scale. Projection scales are fixed constants, without per-row table cost. Finite synthetic weights and a cheap approximate norm/attention were used. This is a timing witness, not a trained quality evaluation.

| object | operation | D | floor kind | floor cyc | BEST-KNOWN measured min / median cyc | ratio min / median | min-cost rate Mtok/s 3.7 / 4.3 |
|---|---|---|---|---|---|---|---|
| float32 | greedy ring | 16 | MODEL A | 320.0 | 2580 / 2646 | 8.06 / 8.27 | 1.434 / 1.667 |
| float16 | greedy ring | 24 | MODEL A | 1146.0 | 3755 / 3797 | 3.28 / 3.31 | 0.985 / 1.145 |
| int16 | greedy ring | 24 | MODEL A | 384.0 | 3178 / 3247 | 8.28 / 8.46 | 1.164 / 1.353 |
| int8 | greedy ring | 40 | MODEL A | 960.0 | 4493 / 4565 | 4.68 / 4.76 | 0.823 / 0.957 |
| int8 | greedy ring | 32 | MODEL A | 640.0 | 3732 / 3794 | 5.83 / 5.93 | 0.991 / 1.152 |
| 4-bit | greedy ring | 56 | MODEL A | 1792.0 | 7835 / 7875 | 4.37 / 4.39 | 0.472 / 0.549 |
| ternary | greedy ring | 80 | MODEL A | 1328.0 | 12247 / 12809 | 9.22 / 9.65 | 0.302 / 0.351 |
| 1-bit | greedy ring | 96 | MODEL A | 784.0 | 12814 / 13198 | 16.34 / 16.83 | 0.289 / 0.336 |

All rows share the assumptions of model A and the dimensions in the capacity table. The practical floor moves with accuracy, primitive, data layout and the possibility of hoisting data out of the measured interface. The residual ratio includes norm/attention conversions, reduction instructions, incomplete tiles, load granularity, serialization, argmax, spills, branches and compiler scheduling. It does not imply the entire ratio can be recovered. The witnessed rates give my practical starting estimates for carefully written kernels in each arithmetic. There is no defensible measurement-derived factor for extrapolating them to a globally optimal hand-assembly kernel. No counters established that every individual access hit L1 under WSL. The working-set calculation and warm runs establish plausibility; actual register spills, set conflicts and interrupts are still possible.

## Standard window, rebuild and indefinitely running ring

At position t=0…T−1 use n=t+1. Direct MAC work is W+2LDn; the fill total is TW+LD·T(T+1), the mean W+LD(T+1). Mandatory streamed read bytes are B₀+2LDbKV(n−1), where B₀ covers the selected embedding and the layer/readout matrices. The mean is B₀+LDbKV(T−1). For cycle floors the correct mean is **Σₙ maxᵣ Cᵣ(n)/T**. The max of mean rungs can be weaker, and a logarithmic depth or a lane ceiling cannot be evaluated simply at the mean n.

| format | D | MODEL A first / mean / full cyc | MODEL B first / mean / full cyc |
|---|---|---|---|
| float32 | 16 | 194.0 / 257.0 / 320.0 | 488.0 / 558.3 / 629.2 |
| float16 | 24 | 768.0 / 957.0 / 1146.0 | 909.0 / 1012.5 / 1146.0 |
| int16 | 24 | 384.0 / 384.0 / 384.0 | 681.0 / 780.3 / 883.2 |
| int8 | 40 | 960.0 / 960.0 / 960.0 | 1611.0 / 1771.9 / 1938.2 |
| int8 | 32 | 640.0 / 640.0 / 640.0 | 782.0 / 913.4 / 1048.2 |
| 4-bit | 56 | 1792.0 / 1792.0 / 1792.0 | 3032.5 / 3257.7 / 3487.2 |
| ternary | 80 | 1328.0 / 1328.0 / 1328.0 | 1506.0 / 1824.2 / 2148.2 |
| 1-bit | 96 | 784.0 / 784.0 / 784.0 | 967.0 / 1349.1 / 1736.2 |

For the requested int8 example a 64-step fill has 788,480 projection-plus-attention MAC-equivalents (64·10,240+32·64·65), averages 12,320 per token and ends at 14,336. The floor totals are 40,960 cycles in A, 58,458 in B and 21,680 in C. C has first/mean/full **320 / 338.75 / 416** cycles. Stopping at T has no rebuild cost. Rebuilding for each next token with absolute indices 0…T−1 can discard the oldest ID and replay the retained prefix plus new input. A naive complete serial replay costs the entire fill for each emitted token; the known prefix only needs its state, so omit the first T−1 readouts. Direct one-column replay then needs T·L(4D²+2DF)+LD·T(T+1)+VD MAC-equivalents, plus state, normalization and nonlinearities. This is an algorithmic cost, not a lower bound for sliding. Additional pruning is possible (e.g. earlier tokens in the last block only need K/V); prompt-style batched GEMM changes the time model, and reusing multiple windows per rebuild gives another tradeoff. An absolute-position shortcut that merely moves the old cache bytes generally fails to compute fresh retained-prefix hidden states.

The ring allocates the same 2LTD KV values as a preallocated standard cache. Overwrite one K/V slot per block per token. Attend in physical order; paired keys, values and age bias move together conceptually. No copy, wraparound gather, or causal mask is needed in a full ring. Modular ages or a rotated bias schedule still cost instructions. A power-of-two T permits a mask on **age/cursor arithmetic**; this is distinct from masking invalid attention slots. The sum is permutation invariant in real arithmetic; floating addition order can affect bitwise results or break a close argmax tie. Every step has the same trip counts and work once initialized. For a literally constant cost starting at token zero, prefill all T slots with valid agreed initial state, or pay for a full masked calculation until populated. A growing empty ring has the window's warm-up profile. A fixed-length ring removes the variable-length loop condition/tail, but a normal loop still has a branch; a ragged T may still need a SIMD tail. Exact equivalence to a newly restarted T-token transformer is not guaranteed by relative ages: retained upper-layer keys already encode lower-layer history. The ring defines its own useful indefinitely recurrent operation.

## One core, its SMT sibling, and the package

A token-dependent embedding row cannot be selected until the preceding argmax. Consequently two full token evaluations of the **same stream** cannot be issued as independent work. Independent bookkeeping, early loads of invariant weights and speculation could still overlap a boundary. The recurrence constrains latency; pure steady-state arithmetic throughput of unrelated matvecs does not establish tokens/s. Two independent organelles can hide each other's dependency bubbles under SMT. They share L1i/L1d, op cache, execution ports, load/store bandwidth, front end and core frequency. Some queues are partitioned (e.g. retire entries), others shared. Their joint hot data, including two KV sets, must fit in **one** 32 KiB L1d subject to sets; shared read-only weights need only one physical copy if both use the same model. Two private 20,544 B budgets do not satisfy that test. Even then aggregate MAC throughput remains bounded by one core's units. With identical independent streams a useful optimistic aggregate bound is min(2f/dependency-depth, f/resource-floor) before SMT overhead. [AMD §2.14](https://docs.amd.com/v/u/en-US/56305)

On 32 physical cores one private cache budget is available per core. At fixed per-core f, the ideal upper rate is 32f/C for identical single-stream floors C. Sixty-four streams give two per physical core, not 64 copies of the execution units. Package power, boost policy, thermal headroom, OS scheduling and occasional lower-cache/memory traffic remain shared factors. A genuinely warm private stream has no compulsory per-token DRAM weight traffic; model replication does not buy independence from package frequency. Single-core TSC calibration gives no all-core frequency measurement. No package or SMT throughput was measured.

## Which design choices move a floor

The ordering below is for these examples. An architecture choice can lower capacity cost without lowering token latency.

1. **Shape and representation.** Changing D changes the 4LD² term, the 2LDF term, the classifier and the KV cache. At fixed F=64 and the other requested int8 parameters, D=16/32/40 gives A=256/640/880 cycles. Doubling L at D=32 gives 1,152 cycles and repeats sequential block stages. At fixed D=32, changing F=32/64/128 gives A=512/640/896. At this same shape the 4-bit format halves the weight bytes but retains the 640-cycle multiply floor and raises B to 1,488.25 cycles for the specified unpack. Binary A=256, ternary A=288, conditional on sign activations and scalar masks. Stored half needs 1,784 conversion cycles and exceeds 32 KiB at this shape. It saves bytes relative to FP32 without adding a half-precision FMA unit.
2. **Accumulator width, lane organization and range.** The 640→416 whole-step example is the effect of proving narrow accumulation safe. A column tile eliminates six instructions per row. D multiple of 8 fills one float vector (16 fills two), 16 fills a signed-word vector, 32 fills a byte vector (64 fills two). Divisibility should apply to the dimension actually vectorized: k for row dots, m for output tiles, T for time-parallel attention. Scheduling across heads or rows can recover unused lanes. On this machine even two accumulator registers generally leave an FMA latency bubble.
3. **Context and head shape.** At T=8/32/64/128 the same int8 row model gives 808/910/1,048.25/1,344.25 cycles. A stays at 640 through T=64, then reaches 832. Swapping H=1/2/4/8 with D,T fixed leaves A=640 but gives B=1,041/1,041/1,048.25/1,088: short head dots reduce depth while increasing the number of score normalizations. Streaming an eight-position tile is especially attractive when d<8. Multiples of eight avoid an FP32 SIMD tail; powers of two separately simplify ring indexing.
4. **Normalization and weighting.** Each explicit D=32 RMSNorm costs 32 cycles on the reference path, repeated 2L+1 times. A fixed shift or no norm can remove substantial depth in a very small model if training supports it. A constant norm scale can fold into a following weight matrix. A common positive scalar immediately before a bias-free linear argmax can sometimes be omitted exactly in real arithmetic; quantization, additive bias and FP ties require separate checks. Quantized exp2 via a 16-entry nibble shuffle avoids a polynomial at the price of an input domain and error contract. A scalar lookup, vector gather and replicated in-register table have different costs. Local full-mask VPGATHERDD with mask refill cost 16.339 / 16.596 cycles per group even with hot, repeated addresses. Range reduction and denominator handling remain.
5. **Whole-stage tables and unrolling.** Linear maps with discretized inputs can precompute contributions for small groups, trading multiply work for lookup/add and cache capacity. A full table of k binary inputs and m outputs costs 2ᵏm result entries; at k=8 and m=16 one-byte entries this is 4,096 B. At k=32 it already requires over 4 billion rows. A deterministic tiny finite-state organelle could tabulate whole transitions if its complete reachable state space really is small; that leaves the dense-streaming problem. Loop unrolling changes overhead and independent accumulators but leaves the obligatory product count unchanged; excessive unrolling can lose op-cache residency.

## Reproduction and limits of calibration

From the directory containing this report:

```sh
python3 bounds.py --V 64 --D 32 --H 4 --L 1 --F 64 --T 64 --format int8 --context ring
python3 bounds.py --V 64 --D 32 --H 4 --L 1 --F 64 --T 64 --format int8 --context standard --position 7
sh bench/rerun.sh
```

The last command rebuilds inside this directory, runs on CPU 48, and refreshes the raw instruction samples, min/median summaries and decoder results. Compiler tools here were GCC/G++ 13.3.0 and NASM 2.16.01. The instruction harness warms each loop, times 13 batches of 1,024×256 instructions or instruction groups, uses explicit NASM dependencies, RDTSCP/LFENCE and a final store fence, and rejects TSC_AUX migration. It interleaves a dependent ADD chain before and after each trial. Loads/stores address a small aligned hot region. The independent stream uses up to 12 vector destination registers. Bit-deposit/extract test a 32-set-bit alternating mask. Sqrt/div tests use ordinary inputs around one. Operand patterns can change cost. The decoder uses its own same-core ADD calibration and 15 sorted TSC batches. Raw TSC/tok is available for calculating wall time without estimating core frequency.

Calibration uses each case's fastest adjacent ADD-chain average (ticks per ADD, one core cycle per ADD). Using a single preempted calibration or dividing by a slow ADD average produced spurious ratios below one in an initial analysis. Taking the low envelope avoids counting a descheduled calibrator as a slow core; changing boost between calibration and timed work still causes percent-level errors. A reported 4.998 vs a five-cycle model or 0.999 vs one is indistinguishable at this precision. Keep raw ticks and use roughly two significant digits for estimated core cycles. A matching median is stronger evidence than treating the absolute minimum as an exact clock measurement. Hardware documentation and local results cover ordinary hot-cache operation; operand-dependent microcode, speculative scheduling, exact mixed-port arbitration, effective op-cache capacity for the proposed assembly, approximate softmax error, all-core clocks, and an implementation-independent optimum remain unestablished.

### Selected local cross-checks

Per row the MODEL floor is for the named dependency chain or independent instruction mix. Values are estimated core cycles/group. Where there is no trustworthy independent floor, the observation stands alone.

| object | operation / size | MODEL floor | BEST-KNOWN measured min / median | ratio min / median | assumptions and what moves it |
|---|---|---:|---:|---:|---|
| FP32 FMA | YMM accumulator dependency | 5 | 4.998 / 5.180 | ≈1.00 / 1.04 | register operands, change the reduction tree |
| FP32 FMA | independent YMM FMA | 0.5 | 0.500 / 0.500 | 1.00 / 1.00 | full lanes, two pipes |
| FP32 sum | dependent YMM add | 3 | 2.999 / 2.999 | ≈1.00 / ≈1.00 | three-cycle dependence |
| mixed int8 | dependent multiply then widen | 7 | 6.996 / 7.200 | ≈1.00 / 1.03 | 4+3 on one chain |
| half decode | 8 halves from memory | 1 | 1.000 / 1.002 | 1.00 / 1.00 | one FP3 conversion |
| L1 | two 32 B loads + one 32 B store | 1 | 1.001 / 1.026 | 1.00 / 1.03 | distinct aligned addresses |
| scalar bit count | independent POPCNT | 0.25 | 0.253 / 0.253 | 1.01 / 1.01 | full integer issue for this mix |
| scalar bit gather/scatter | PEXT / PDEP, independent, dense alternating mask | unknown for this operand | 138.661 / 144.580 and 145.318 / 147.152 | — | mask-specific microcode; a lookup giving 19 cycles for another mask cannot predict it |

The independent instruction and complete-token results have different dependency structures. Repeated instruction latency is tested with the destination aliased to an input; e.g. VPERMD chains its index input in this harness. The table below reports the other operand paths as well. Store forwarding is measured as a round trip, and the vector pointer chase includes extraction to a GPR. There is no clean isolated local test of address-to-vector-data latency, no direct local port counters, and no separate measurement of every scheduler size or memory-source path.

## Instruction lookup

Looked-up Zen 2 data, one form per row. Click a form for its laboratory and documentation records. Source is the March 29, 2026 uops.info XML. Number operands from one in Intel syntax, destination first. In the latency column, b/i/m signify address base, address index and memory-data dependencies. An unmarked number is the reported operand-chain result; ≤ is an experimental **upper** bound, unusable as a proved minimum. Results displayed are paths to operand 1, or both register outputs for MULX; flags and gather's modified mask have additional paths at the link. TP is reciprocal throughput in core cycles/instruction, loop / unrolled. The µop count is uops.info's reported executed count; it need not count LSU activity separately. FP01 denotes either pipe, and a load also uses an LSU path. An unknown port breakdown is shown as “?”; no port allocation was inferred from throughput alone. [uops.info data specification](https://uops.info/xml.html), [Fog Zen 2 instruction tables](https://agner.org/optimize/instruction_tables.pdf), [AMD 56305 Appendix A](https://docs.amd.com/v/u/en-US/56305)

The standalone aligned load/store limits are 0.5/1 cycles under AMD's assumptions. VEXTRACTI128 has a register or memory **destination**; gather has only a VSIB memory source. Immediate-shift and vector-count shift forms are distinguished. uops.info's memory FMA throughput is 0.67/0.62, while the port ceiling is 0.50 and this machine reached 0.501 on a favorable load mix. Fog and uops.info differ for some shuffles and conversions; e.g. Fog's reg VPERMD throughput is 1, uops.info and our local experiment give 2.0. Fog lists six/seven macro-ops and 19 cycles for register PDEP/PEXT on his test, and describes microcoded instructions in §22.3 of his microarchitecture manual. Their mask-dependent local results rule out using 19 as a general execution cost. Exact undocumented microcode pipe assignments are unknown. [Fog microarchitecture manual](https://agner.org/optimize/microarchitecture.pdf)

| instruction / source | latency paths (cycles) | TP loop / unrolled | µops | eligible pipeline(s) or known class |
|---|---|---|---:|---|
| [VFMADD231PS (YMM, YMM, M256)](https://uops.info/html-instr/VFMADD231PS_YMM_YMM_M256.html#ZEN2) | 1→1 5, 2→1 5, 3b→1 ≤13, 3i→1 ≤13, 3m→1 ≤13 | 0.67 / 0.62 | 1 | 1*FP01 + LD |
| [VFMADD231PS (YMM, YMM, YMM)](https://uops.info/html-instr/VFMADD231PS_YMM_YMM_YMM.html#ZEN2) | 1→1 5, 2→1 5, 3→1 5 | 0.50 / 0.50 | 1 | 1*FP01 |
| [VMULPS (YMM, YMM, M256)](https://uops.info/html-instr/VMULPS_YMM_YMM_M256.html#ZEN2) | 2→1 3, 3b→1 ≤11, 3i→1 ≤11, 3m→1 ≤11 | 0.50 / 0.50 | 1 | 1*FP01 + LD |
| [VMULPS (YMM, YMM, YMM)](https://uops.info/html-instr/VMULPS_YMM_YMM_YMM.html#ZEN2) | 2→1 3, 3→1 3 | 0.50 / 0.50 | 1 | 1*FP01 |
| [VADDPS (YMM, YMM, M256)](https://uops.info/html-instr/VADDPS_YMM_YMM_M256.html#ZEN2) | 2→1 3, 3b→1 ≤11, 3i→1 ≤11, 3m→1 ≤11 | 0.50 / 0.50 | 1 | 1*FP23 + LD |
| [VADDPS (YMM, YMM, YMM)](https://uops.info/html-instr/VADDPS_YMM_YMM_YMM.html#ZEN2) | 2→1 3, 3→1 3 | 0.50 / 0.50 | 1 | 1*FP23 |
| [VMAXPS (YMM, YMM, M256)](https://uops.info/html-instr/VMAXPS_YMM_YMM_M256.html#ZEN2) | 2→1 1, 3b→1 ≤9, 3i→1 ≤9, 3m→1 ≤9 | 0.50 / 0.50 | 1 | 1*FP01 + LD |
| [VMAXPS (YMM, YMM, YMM)](https://uops.info/html-instr/VMAXPS_YMM_YMM_YMM.html#ZEN2) | 2→1 1, 3→1 1 | 0.50 / 0.50 | 1 | 1*FP01 |
| [VDIVPS (YMM, YMM, M256)](https://uops.info/html-instr/VDIVPS_YMM_YMM_M256.html#ZEN2) | 2→1 ≤10, 3b→1 ≤18, 3i→1 ≤18 | 3.50 / 3.50 | 1 | 1*FP3 + LD |
| [VDIVPS (YMM, YMM, YMM)](https://uops.info/html-instr/VDIVPS_YMM_YMM_YMM.html#ZEN2) | 2→1 ≤10, 3→1 ≤10 | 3.50 / 3.50 | 1 | 1*FP3 |
| [VSQRTPS (YMM, M256)](https://uops.info/html-instr/VSQRTPS_YMM_M256.html#ZEN2) | 2b→1 ≤22, 2i→1 ≤22 | 5.50 / 5.50 | 1 | 1*FP3 + LD |
| [VSQRTPS (YMM, YMM)](https://uops.info/html-instr/VSQRTPS_YMM_YMM.html#ZEN2) | 2→1 ≤14 | 5.50 / 5.50 | 1 | 1*FP3 |
| [VRSQRTPS (YMM, M256)](https://uops.info/html-instr/VRSQRTPS_YMM_M256.html#ZEN2) | 2b→1 ≤13, 2i→1 ≤13 | 1.00 / 1.00 | 1 | 1*FP01 + LD |
| [VRSQRTPS (YMM, YMM)](https://uops.info/html-instr/VRSQRTPS_YMM_YMM.html#ZEN2) | 2→1 ≤5 | 1.00 / 1.00 | 1 | 1*FP01 |
| [VRCPPS (YMM, M256)](https://uops.info/html-instr/VRCPPS_YMM_M256.html#ZEN2) | 2b→1 ≤13, 2i→1 ≤13, 2m→1 ≤13 | 1.00 / 1.00 | 1 | 1*FP01 + LD |
| [VRCPPS (YMM, YMM)](https://uops.info/html-instr/VRCPPS_YMM_YMM.html#ZEN2) | 2→1 5 | 1.00 / 1.00 | 1 | 1*FP01 |
| [VCVTPH2PS (YMM, M128)](https://uops.info/html-instr/VCVTPH2PS_YMM_M128.html#ZEN2) | 2b→1 ≤11, 2i→1 ≤11, 2m→1 ≤10 | 1.00 / 1.00 | 1 | 1*FP3 + LD |
| [VCVTPH2PS (YMM, XMM)](https://uops.info/html-instr/VCVTPH2PS_YMM_XMM.html#ZEN2) | 2→1 4 | 1.00 / 1.00 | 2 | P2 + P3 reg (Fog) |
| [VCVTDQ2PS (YMM, M256)](https://uops.info/html-instr/VCVTDQ2PS_YMM_M256.html#ZEN2) | 2b→1 ≤11, 2i→1 ≤11, 2m→1 ≤11 | 1.00 / 1.00 | 1 | 1*FP3 + LD |
| [VCVTDQ2PS (YMM, YMM)](https://uops.info/html-instr/VCVTDQ2PS_YMM_YMM.html#ZEN2) | 2→1 3 | 1.00 / 1.00 | 1 | 1*FP3 |
| [VCVTPS2DQ (YMM, M256)](https://uops.info/html-instr/VCVTPS2DQ_YMM_M256.html#ZEN2) | 2b→1 ≤11, 2i→1 ≤11, 2m→1 ≤11 | 1.00 / 1.00 | 1 | 1*FP3 + LD |
| [VCVTPS2DQ (YMM, YMM)](https://uops.info/html-instr/VCVTPS2DQ_YMM_YMM.html#ZEN2) | 2→1 3 | 1.00 / 1.00 | 1 | 1*FP3 |
| [VBROADCASTSS (YMM, M32)](https://uops.info/html-instr/VBROADCASTSS_YMM_M32.html#ZEN2) | 2b→1 ≤8, 2i→1 ≤8, 2m→1 ≤7 | 0.50 / 0.50 | 1 | LSU load+broadcast |
| [VBROADCASTSS (YMM, XMM)](https://uops.info/html-instr/VBROADCASTSS_YMM_XMM.html#ZEN2) | 2→1 4 | 1.00 / 1.00 | 2 | P12 reg (Fog) |
| [VPMADDUBSW (YMM, YMM, M256)](https://uops.info/html-instr/VPMADDUBSW_YMM_YMM_M256.html#ZEN2) | 2→1 4, 3b→1 ≤12, 3i→1 ≤12, 3m→1 ≤12 | 1.00 / 1.00 | 1 | 1*FP0 + LD |
| [VPMADDUBSW (YMM, YMM, YMM)](https://uops.info/html-instr/VPMADDUBSW_YMM_YMM_YMM.html#ZEN2) | 2→1 4, 3→1 4 | 1.00 / 1.00 | 1 | 1*FP0 |
| [VPMADDWD (YMM, YMM, M256)](https://uops.info/html-instr/VPMADDWD_YMM_YMM_M256.html#ZEN2) | 2→1 3, 3b→1 ≤11, 3i→1 ≤11, 3m→1 ≤11 | 1.00 / 1.00 | 1 | 1*FP0 + LD |
| [VPMADDWD (YMM, YMM, YMM)](https://uops.info/html-instr/VPMADDWD_YMM_YMM_YMM.html#ZEN2) | 2→1 3, 3→1 3 | 1.00 / 1.00 | 1 | 1*FP0 |
| [VPMULLW (YMM, YMM, M256)](https://uops.info/html-instr/VPMULLW_YMM_YMM_M256.html#ZEN2) | 2→1 3, 3b→1 ≤11, 3i→1 ≤11, 3m→1 ≤11 | 1.00 / 1.00 | 1 | 1*FP0 + LD |
| [VPMULLW (YMM, YMM, YMM)](https://uops.info/html-instr/VPMULLW_YMM_YMM_YMM.html#ZEN2) | 2→1 3, 3→1 3 | 1.00 / 1.00 | 1 | 1*FP0 |
| [VPMULHW (YMM, YMM, M256)](https://uops.info/html-instr/VPMULHW_YMM_YMM_M256.html#ZEN2) | 2→1 3, 3b→1 ≤11, 3i→1 ≤11, 3m→1 ≤11 | 1.00 / 1.00 | 1 | 1*FP0 + LD |
| [VPMULHW (YMM, YMM, YMM)](https://uops.info/html-instr/VPMULHW_YMM_YMM_YMM.html#ZEN2) | 2→1 3, 3→1 3 | 1.00 / 1.00 | 1 | 1*FP0 |
| [VPMULHRSW (YMM, YMM, M256)](https://uops.info/html-instr/VPMULHRSW_YMM_YMM_M256.html#ZEN2) | 2→1 4, 3b→1 ≤12, 3i→1 ≤12, 3m→1 ≤12 | 1.00 / 1.00 | 1 | 1*FP0 + LD |
| [VPMULHRSW (YMM, YMM, YMM)](https://uops.info/html-instr/VPMULHRSW_YMM_YMM_YMM.html#ZEN2) | 2→1 4, 3→1 4 | 1.00 / 1.00 | 1 | 1*FP0 |
| [VPMULLD (YMM, YMM, M256)](https://uops.info/html-instr/VPMULLD_YMM_YMM_M256.html#ZEN2) | 2→1 4, 3b→1 ≤12, 3i→1 ≤12, 3m→1 ≤12 | 2.00 / 2.00 | 1 | 1*FP0 + LD |
| [VPMULLD (YMM, YMM, YMM)](https://uops.info/html-instr/VPMULLD_YMM_YMM_YMM.html#ZEN2) | 2→1 4, 3→1 4 | 2.00 / 2.00 | 1 | 1*FP0 |
| [VPADDW (YMM, YMM, M256)](https://uops.info/html-instr/VPADDW_YMM_YMM_M256.html#ZEN2) | 2→1 1, 3b→1 ≤9, 3i→1 ≤9, 3m→1 ≤9 | 0.50 / 0.50 | 1 | 1*FP013 + LD |
| [VPADDW (YMM, YMM, YMM)](https://uops.info/html-instr/VPADDW_YMM_YMM_YMM.html#ZEN2) | 2→1 1, 3→1 1 | 0.33 / 0.33 | 1 | 1*FP013 |
| [VPADDD (YMM, YMM, M256)](https://uops.info/html-instr/VPADDD_YMM_YMM_M256.html#ZEN2) | 2→1 1, 3b→1 ≤9, 3i→1 ≤9, 3m→1 ≤9 | 0.50 / 0.50 | 1 | 1*FP013 + LD |
| [VPADDD (YMM, YMM, YMM)](https://uops.info/html-instr/VPADDD_YMM_YMM_YMM.html#ZEN2) | 2→1 1, 3→1 1 | 0.33 / 0.33 | 1 | 1*FP013 |
| [VPADDSW (YMM, YMM, M256)](https://uops.info/html-instr/VPADDSW_YMM_YMM_M256.html#ZEN2) | 2→1 1, 3b→1 ≤9, 3i→1 ≤9, 3m→1 ≤9 | 0.50 / 0.50 | 1 | 1*FP03 + LD |
| [VPADDSW (YMM, YMM, YMM)](https://uops.info/html-instr/VPADDSW_YMM_YMM_YMM.html#ZEN2) | 2→1 1, 3→1 1 | 0.50 / 0.50 | 1 | 1*FP03 |
| [VPSADBW (YMM, YMM, M256)](https://uops.info/html-instr/VPSADBW_YMM_YMM_M256.html#ZEN2) | 2→1 3, 3b→1 ≤11, 3i→1 ≤11, 3m→1 ≤11 | 1.00 / 1.00 | 1 | 1*FP0 + LD |
| [VPSADBW (YMM, YMM, YMM)](https://uops.info/html-instr/VPSADBW_YMM_YMM_YMM.html#ZEN2) | 2→1 3, 3→1 3 | 1.00 / 1.00 | 1 | 1*FP0 |
| [VPSHUFB (YMM, YMM, M256)](https://uops.info/html-instr/VPSHUFB_YMM_YMM_M256.html#ZEN2) | 2→1 1, 3b→1 ≤9, 3i→1 ≤9, 3m→1 ≤9 | 0.50 / 0.50 | 1 | 1*FP12 + LD |
| [VPSHUFB (YMM, YMM, YMM)](https://uops.info/html-instr/VPSHUFB_YMM_YMM_YMM.html#ZEN2) | 2→1 1, 3→1 1 | 0.50 / 0.50 | 1 | 1*FP12 |
| [VPSIGNB (YMM, YMM, M256)](https://uops.info/html-instr/VPSIGNB_YMM_YMM_M256.html#ZEN2) | 2→1 1, 3b→1 ≤9, 3i→1 ≤9, 3m→1 ≤9 | 0.50 / 0.50 | 1 | 1*FP03 + LD |
| [VPSIGNB (YMM, YMM, YMM)](https://uops.info/html-instr/VPSIGNB_YMM_YMM_YMM.html#ZEN2) | 2→1 1, 3→1 1 | 0.50 / 0.50 | 1 | 1*FP03 |
| [VPMOVSXBW (YMM, M128)](https://uops.info/html-instr/VPMOVSXBW_YMM_M128.html#ZEN2) | 2b→1 ≤9, 2i→1 ≤9, 2m→1 ≤8 | 0.50 / 0.50 | 1 | 1*FP12 + LD |
| [VPMOVSXBW (YMM, XMM)](https://uops.info/html-instr/VPMOVSXBW_YMM_XMM.html#ZEN2) | 2→1 4 | 1.15 / 1.15 | 2 | P12 reg (Fog) |
| [VPMOVZXBW (YMM, M128)](https://uops.info/html-instr/VPMOVZXBW_YMM_M128.html#ZEN2) | 2b→1 ≤9, 2i→1 ≤9, 2m→1 ≤8 | 0.50 / 0.50 | 1 | 1*FP12 + LD |
| [VPMOVZXBW (YMM, XMM)](https://uops.info/html-instr/VPMOVZXBW_YMM_XMM.html#ZEN2) | 2→1 4 | 1.15 / 1.15 | 2 | P12 reg (Fog) |
| [VPACKSSDW (YMM, YMM, M256)](https://uops.info/html-instr/VPACKSSDW_YMM_YMM_M256.html#ZEN2) | 2→1 1, 3b→1 ≤9, 3i→1 ≤9, 3m→1 ≤9 | 0.50 / 0.50 | 1 | 1*FP12 + LD |
| [VPACKSSDW (YMM, YMM, YMM)](https://uops.info/html-instr/VPACKSSDW_YMM_YMM_YMM.html#ZEN2) | 2→1 1, 3→1 1 | 0.50 / 0.50 | 1 | 1*FP12 |
| [VPACKSSWB (YMM, YMM, M256)](https://uops.info/html-instr/VPACKSSWB_YMM_YMM_M256.html#ZEN2) | 2→1 1, 3b→1 ≤9, 3i→1 ≤9, 3m→1 ≤9 | 0.50 / 0.50 | 1 | 1*FP12 + LD |
| [VPACKSSWB (YMM, YMM, YMM)](https://uops.info/html-instr/VPACKSSWB_YMM_YMM_YMM.html#ZEN2) | 2→1 1, 3→1 1 | 0.50 / 0.50 | 1 | 1*FP12 |
| [VPSRAD (YMM, YMM, I8)](https://uops.info/html-instr/VPSRAD_YMM_YMM_I8.html#ZEN2) | 2→1 1 | 1.00 / 1.00 | 1 | 1*FP2 |
| [VPSRAD (YMM, YMM, M128)](https://uops.info/html-instr/VPSRAD_YMM_YMM_M128.html#ZEN2) | 2→1 1, 3b→1 ≤9, 3i→1 ≤9, 3m→1 ≤8 | 1.00 / 1.00 | 1 | 1*FP2 + LD |
| [VPSRAD (YMM, YMM, XMM)](https://uops.info/html-instr/VPSRAD_YMM_YMM_XMM.html#ZEN2) | 2→1 1, 3→1 1 | 1.00 / 1.00 | 1 | 1*FP2 |
| [VPSRAW (YMM, YMM, I8)](https://uops.info/html-instr/VPSRAW_YMM_YMM_I8.html#ZEN2) | 2→1 1 | 1.00 / 1.00 | 1 | 1*FP2 |
| [VPSRAW (YMM, YMM, M128)](https://uops.info/html-instr/VPSRAW_YMM_YMM_M128.html#ZEN2) | 2→1 1, 3b→1 ≤9, 3i→1 ≤9, 3m→1 ≤8 | 1.00 / 1.00 | 1 | 1*FP2 + LD |
| [VPSRAW (YMM, YMM, XMM)](https://uops.info/html-instr/VPSRAW_YMM_YMM_XMM.html#ZEN2) | 2→1 1, 3→1 1 | 1.00 / 1.00 | 1 | 1*FP2 |
| [VPERMD (YMM, YMM, M256)](https://uops.info/html-instr/VPERMD_YMM_YMM_M256.html#ZEN2) | 2→1 3, 3b→1 ≤15, 3i→1 ≤15, 3m→1 ≤15 | 2.00 / 2.00 | 3 | P12 reg (Fog), exact split ? + LD |
| [VPERMD (YMM, YMM, YMM)](https://uops.info/html-instr/VPERMD_YMM_YMM_YMM.html#ZEN2) | 2→1 3, 3→1 8 | 2.00 / 2.00 | 2 | P12 reg (Fog), exact split ? |
| [VEXTRACTI128 (M128, YMM, I8)](https://uops.info/html-instr/VEXTRACTI128_M128_YMM_I8.html#ZEN2) | 1b→1 ≤9, 1i→1 ≤9, 2→1 ≤10 | 2.00 / 2.00 | 2 | P2 reg (Fog), store split ? |
| [VEXTRACTI128 (XMM, YMM, I8)](https://uops.info/html-instr/VEXTRACTI128_XMM_YMM_I8.html#ZEN2) | 2→1 3 | 1.00 / 1.00 | 1 | 1*FP2 |
| [VPHADDD (YMM, YMM, M256)](https://uops.info/html-instr/VPHADDD_YMM_YMM_M256.html#ZEN2) | 2→1 2, 3b→1 ≤10, 3i→1 ≤10, 3m→1 ≤10 | 2.00 / 2.00 | 4 | P0–3 (Fog), split ? + LD |
| [VPHADDD (YMM, YMM, YMM)](https://uops.info/html-instr/VPHADDD_YMM_YMM_YMM.html#ZEN2) | 2→1 2, 3→1 2 | 2.00 / 2.00 | 3 | P0–3 (Fog), split ? |
| [VPGATHERDD (YMM, VSIB_YMM, YMM)](https://uops.info/html-instr/VPGATHERDD_YMM_VSIB_YMM_YMM.html#ZEN2) | 1→1 8, 2b→1 ≤22, 2i→1 ≤21, 2m→1 ≤15, 3→1 22 | 16.00 / 16.00 | 60 | P0,1,2 (Fog), split ? + LD |
| [POPCNT (R64, M64)](https://uops.info/html-instr/POPCNT_R64_M64.html#ZEN2) | 1→1 0, 2b→1 5, 2i→1 5, 2m→1 ≤1 | 0.50 / 0.50 | 1 | integer ALUs (AMD doc) + LD |
| [POPCNT (R64, R64)](https://uops.info/html-instr/POPCNT_R64_R64.html#ZEN2) | 1→1 0, 2→1 1 | 0.33 / 0.31 | 1 | integer ALUs (AMD doc) |
| [PEXT (R64, R64, M64)](https://uops.info/html-instr/PEXT_R64_R64_M64.html#ZEN2) | 2→1 0, 3b→1 22, 3i→1 22, 3m→1 ≤25 | 51.13 / 51.12 | 133 | microcode, pipes ? + LD |
| [PEXT (R64, R64, R64)](https://uops.info/html-instr/PEXT_R64_R64_R64.html#ZEN2) | 2→1 1, 3→1 18 | 19.00 / 19.00 | 7 | microcode, pipes ? |
| [PDEP (R64, R64, M64)](https://uops.info/html-instr/PDEP_R64_R64_M64.html#ZEN2) | 2→1 0, 3b→1 22, 3i→1 22, 3m→1 ≤25 | 43.60 / 43.62 | 119 | microcode, pipes ? + LD |
| [PDEP (R64, R64, R64)](https://uops.info/html-instr/PDEP_R64_R64_R64.html#ZEN2) | 2→1 1, 3→1 18 | 19.00 / 19.00 | 6 | microcode, pipes ? |
| [MULX (R64, R64, M64)](https://uops.info/html-instr/MULX_R64_R64_M64.html#ZEN2) | 3b→1 8, 3i→1 8, 3m→1 ≤4, 3b→2 7, 3i→2 7, 3m→2 ≤3, 4→1 4, 4→2 3 | 1.00 / 1.00 | 2 | integer MUL (AMD §2.10.2) + LD |
| [MULX (R64, R64, R64)](https://uops.info/html-instr/MULX_R64_R64_R64.html#ZEN2) | 3→1 4, 3→2 3, 4→1 4, 4→2 3 | 1.00 / 1.00 | 2 | integer MUL (AMD §2.10.2) |
| [VMOVDQA (M256, YMM)](https://uops.info/html-instr/VMOVDQA_M256_YMM.html#ZEN2) | 1b→1 ≤9, 1i→1 ≤9, 2→1 ≤8 | 1.00 / 1.00 | 1 | 1*FP2 + store AGU |
| [VMOVDQA (YMM, M256)](https://uops.info/html-instr/VMOVDQA_YMM_M256.html#ZEN2) | 2b→1 ≤8, 2i→1 ≤8, 2m→1 ≤8 | 0.50 / 0.50 | 1 | LD (AGU0/1) |
| [VPSHUFD (YMM, M256, I8)](https://uops.info/html-instr/VPSHUFD_YMM_M256_I8.html#ZEN2) | 2b→1 ≤9, 2i→1 ≤9, 2m→1 ≤9 | 0.50 / 0.50 | 1 | 1*FP12 + LD |
| [VPSHUFD (YMM, YMM, I8)](https://uops.info/html-instr/VPSHUFD_YMM_YMM_I8.html#ZEN2) | 2→1 1 | 0.50 / 0.50 | 1 | 1*FP12 |
| [VEXTRACTF128 (M128, YMM, I8)](https://uops.info/html-instr/VEXTRACTF128_M128_YMM_I8.html#ZEN2) | 1b→1 ≤9, 1i→1 ≤9, 2→1 ≤10 | 2.00 / 2.00 | 2 | P2 (Fog) |
| [VEXTRACTF128 (XMM, YMM, I8)](https://uops.info/html-instr/VEXTRACTF128_XMM_YMM_I8.html#ZEN2) | 2→1 3 | 1.00 / 1.00 | 1 | 1*FP2 |
| [VPBROADCASTW (YMM, M16)](https://uops.info/html-instr/VPBROADCASTW_YMM_M16.html#ZEN2) | 2b→1 ≤8, 2i→1 ≤8, 2m→1 ≤7 | 0.50 / 0.50 | 1 | P12 reg (Fog) + LD |
| [VPBROADCASTW (YMM, XMM)](https://uops.info/html-instr/VPBROADCASTW_YMM_XMM.html#ZEN2) | 2→1 4 | 1.00 / 1.00 | 2 | P12 reg (Fog) |
| [VPBROADCASTD (YMM, M32)](https://uops.info/html-instr/VPBROADCASTD_YMM_M32.html#ZEN2) | 2b→1 ≤8, 2i→1 ≤8, 2m→1 ≤7 | 0.50 / 0.50 | 1 | P12 reg (Fog) + LD |
| [VPBROADCASTD (YMM, XMM)](https://uops.info/html-instr/VPBROADCASTD_YMM_XMM.html#ZEN2) | 2→1 4 | 1.00 / 1.00 | 2 | P12 reg (Fog) |
| [VPSLLW (YMM, YMM, I8)](https://uops.info/html-instr/VPSLLW_YMM_YMM_I8.html#ZEN2) | 2→1 1 | 1.00 / 1.00 | 1 | 1*FP2 |
| [VPSLLW (YMM, YMM, M128)](https://uops.info/html-instr/VPSLLW_YMM_YMM_M128.html#ZEN2) | 2→1 1, 3b→1 ≤9, 3i→1 ≤9, 3m→1 ≤8 | 1.00 / 1.00 | 1 | 1*FP2 + LD |
| [VPSLLW (YMM, YMM, XMM)](https://uops.info/html-instr/VPSLLW_YMM_YMM_XMM.html#ZEN2) | 2→1 1, 3→1 1 | 1.00 / 1.00 | 1 | 1*FP2 |
| [VPAND (YMM, YMM, M256)](https://uops.info/html-instr/VPAND_YMM_YMM_M256.html#ZEN2) | 2→1 1, 3b→1 ≤9, 3i→1 ≤9, 3m→1 ≤9 | 0.50 / 0.50 | 1 | 1*FP0123 + LD |
| [VPAND (YMM, YMM, YMM)](https://uops.info/html-instr/VPAND_YMM_YMM_YMM.html#ZEN2) | 2→1 1, 3→1 1 | 0.25 / 0.25 | 1 | 1*FP0123 |
| [VPOR (YMM, YMM, M256)](https://uops.info/html-instr/VPOR_YMM_YMM_M256.html#ZEN2) | 2→1 1, 3b→1 ≤9, 3i→1 ≤9, 3m→1 ≤9 | 0.50 / 0.50 | 1 | 1*FP0123 + LD |
| [VPOR (YMM, YMM, YMM)](https://uops.info/html-instr/VPOR_YMM_YMM_YMM.html#ZEN2) | 2→1 1, 3→1 1 | 0.25 / 0.25 | 1 | 1*FP0123 |
| [VPSUBB (YMM, YMM, M256)](https://uops.info/html-instr/VPSUBB_YMM_YMM_M256.html#ZEN2) | 2→1 1, 3b→1 ≤9, 3i→1 ≤9, 3m→1 ≤9 | 0.50 / 0.50 | 1 | 1*FP013 + LD |
| [VPSUBB (YMM, YMM, YMM)](https://uops.info/html-instr/VPSUBB_YMM_YMM_YMM.html#ZEN2) | 2→1 1, 3→1 1 | 0.33 / 0.33 | 1 | 1*FP013 |
| [VPMOVSXBD (YMM, M64)](https://uops.info/html-instr/VPMOVSXBD_YMM_M64.html#ZEN2) | 2b→1 ≤9, 2i→1 ≤9, 2m→1 ≤8 | 0.50 / 0.50 | 1 | 1*FP12 + LD |
| [VPMOVSXBD (YMM, XMM)](https://uops.info/html-instr/VPMOVSXBD_YMM_XMM.html#ZEN2) | 2→1 4 | 1.15 / 1.15 | 2 | P12 reg (Fog) |
| [VPMOVSXWD (YMM, M128)](https://uops.info/html-instr/VPMOVSXWD_YMM_M128.html#ZEN2) | 2b→1 ≤9, 2i→1 ≤9, 2m→1 ≤8 | 0.50 / 0.50 | 1 | 1*FP12 + LD |
| [VPMOVSXWD (YMM, XMM)](https://uops.info/html-instr/VPMOVSXWD_YMM_XMM.html#ZEN2) | 2→1 4 | 1.15 / 1.15 | 2 | P12 reg (Fog) |
| [VCVTPS2PH (M128, YMM, I8)](https://uops.info/html-instr/VCVTPS2PH_M128_YMM_I8.html#ZEN2) | 1b→1 ≤9, 1i→1 ≤9, 2→1 ≤13 | 2.00 / 2.00 | 3 | P2 + P3 (Fog), store |
| [VCVTPS2PH (XMM, YMM, I8)](https://uops.info/html-instr/VCVTPS2PH_XMM_YMM_I8.html#ZEN2) | 2→1 6 | 1.00 / 1.00 | 2 | P2 + P3 (Fog) |
| [ADD (R64, I8)](https://uops.info/html-instr/ADD_R64_I8.html#ZEN2) | 1→1 1 | 0.25 / 0.25 | 1 | integer ALU0–3 (AMD §2.10.2) |
| [LEA_B (R64)](https://uops.info/html-instr/LEA_B_R64.html#ZEN2) | 2b→1 1 | 0.25 / 0.25 | 1 | integer AGU/ALU (form-dependent) |
| [LEA_B_IS (R64)](https://uops.info/html-instr/LEA_B_IS_R64.html#ZEN2) | 2b→1 2, 2i→1 2 | 0.50 / 0.50 | 1 | integer AGU/ALU (form-dependent) |
