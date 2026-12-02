# femto

A transformer made of bytes that lives in the L1 cache of one core, with a kernel in x86-64
assembly. One organelle is 11 to 16 kB of memory (its ring of keys and values and its
weights, in one piece) and 15 kB of code. On one core of a Threadripper 3970X it says
9 million tokens a second, each from the one before; one on every hardware thread of the
machine say 310 million.

The idea is an *organelle*: a very small transformer that is always on, does one job, and
is fast because nothing it touches ever leaves the first-level cache. Its context is a
ring: a new token overwrites the oldest, so it never has to stop.

State on 2 December 2026: the format, the definition, two kernels and the bounds are
here and agree byte for byte. No organelle has been trained yet. The one that exists was
made by hand (it repeats a pattern for ever) and shows that the thing computes.

## Run it

Needs Julia, NASM and GCC, and a processor with AVX2.

```
make test                 the assembly against the definition, byte for byte
make bench                core cycles per token, one organelle on one core
make swarm                an organelle on every hardware thread
make test SHAPE="16 32 32 1"      another shape: V F T L
make test WINDOW=window           a standard window, not a ring
make test KERNEL=plain            the kernel as one would write it down
```

| File | What it is |
|---|---|
| `femto.jl` | The definition: the layout of a cell, and `step!`, one token in whole numbers. |
| `kernel.jl` | Writes the assembly for a shape: the instructions of a token, then a schedule, then registers. |
| `plain.asm` | The same arithmetic written by hand in the order one thinks of it. Slower; kept as the readable kernel and a second witness. |
| `organelles.jl` | Cells made by hand: `echo`, and `pack!`, which writes a matrix where the kernel reads it. |
| `test.jl`, `bench.c`, `swarm.c` | The test and the two measurements. |
| `bounds/` | How fast such a thing can be at all: report, calculator, the instruction measurements behind it. |
| `tools/` | The microbenchmarks and the simulator script used on the way. |

## The numbers

Measured on an AMD Threadripper 3970X (Zen 2, 32 cores, 64 threads, 32 kB of L1 data cache
per core) under WSL2, on 2 December 2026. Hardware counters do not work there, so time is
the TSC, turned into core cycles by a chain of one-cycle additions timed beside every
batch. The organelle feeds itself, so the tokens form one chain: this is latency, and for
a generator that is its throughput.

Every number is given against a floor. **The floor:** vpmaddubsw is the one instruction
that multiplies here, and one of the four vector pipes of a Zen 2 core runs it, one per
cycle (measured: 1.00 cycle each). A token cannot take fewer cycles than it has
instructions for that pipe. The count is exact; that vpsadbw, vphminposuw and vpblendvb
need the same pipe is taken from LLVM's model of the core. So this is a floor for *this
arithmetic on one stream*, not for transformers at large. `bounds/BOUNDS.md` has the wider
question.

| Shape (V F T L) | Cell | Multiplier-pipe floor | Measured, min / median | Ratio to floor | Tokens per second |
|---|---|---|---|---|---|
| 16 64 64 1, ring | 15,872 B | 312 cycles | 445 / 463 | ×1.43 | 9.0 million |
| 16 64 32 1, ring | 13,056 B | 248 | 375 / 387 | ×1.51 | 10.7 million |
| 16 32 32 1, ring | 10,944 B | 184 | 327 / 336 | ×1.78 | 12.3 million |
| 64 64 64 1, ring | 29,760 B | 366 | 505 / 522 | ×1.38 | 8.0 million |
| 16 64 64 2, ring | 29,632 B | 702 | 1043 / 1067 | ×1.49 | 3.9 million |
| 16 64 64 1, window | 20,160 B | 408 | 571 / 584 | ×1.40 | 7.1 million |
| 16 64 32 1, window | 15,296 B | 344 | 492 / 508 | ×1.43 | 8.2 million |

Tokens per second are at the median. For 16 64 64 1 the same day's history: the first
kernel that worked took 726 cycles, the hand-ordered `plain.asm` takes 502 (×1.61), the
scheduled kernel 445.

**All of the machine.** One organelle on each of the 64 hardware threads: 310.8 million
tokens a second in all, 4.86 million each. One on every second logical processor (32):
222 million. Under WSL2 the logical processors are not pinned to cores, so which
organelles shared a core is not known.

**Where the rest of the time goes** (16 64 64 1; the first two are measured, the others
are read off the schedule and off LLVM's simulation of the core):

- About 30 cycles between the last multiply of a token and the first of the next: the
  answer has to be found (the least of 16 sums), turned into the address of the token's
  row, and the query read from it. Nothing of the next token can start before, on one
  stream. A second organelle on the same core fills the gap.
- A softmax is a chain of about 45 cycles, each instruction waiting for the last, and the
  mix cannot start before two of them are done.
- For every multiply there is an add, and for most a shuffle that spreads two input bytes
  over a register: 850 instructions a token on the three pipes that are left. They are
  nearly as full as the multiplier.
- Sixteen registers. Four softmax chains are under way at once, and the schedule has to
  hold work back to fit.

## An organelle

The stream has width 32 and there are 4 heads of width 8; the vocabulary V (16, 32, 64),
the hidden width F, the number of slots T (32 or 64) and the number of blocks L are free.
A block is attention, then a hidden layer; there is no layer norm, the nonlinearities are a
shift and a clamp.

Everything is whole numbers, and wraps or saturates the same way in the definition and
in the assembly, so the two agree exactly and not to a tolerance:

- A weight is a signed byte. The input of a matrix is unsigned bytes, at most 127. A sum
  is 16 bits. The weights of two neighbouring inputs are stored side by side, sixteen
  outputs to a register, so one vpmaddubsw adds two columns of a matrix into sixteen
  outputs: 32 multiplications a cycle, and never a sum across a register.
- Softmax is a table of 16 entries, 63·2^(−i/2) for a score i steps of 256 below the
  best, and the weights are scaled by a power of two so that they sum to at most 255.
- A slot's position is its age, known to each head as a bias. So in a ring the first
  block's key, query and value depend on the token alone, and are not computed: the
  token's row of the table has them. That takes 96 multiplies off a token.

`femto.jl` says all of it in 285 lines. A cell is state first, then weights, every part
on a cache line of its own.

`echo(shape; period)` in `organelles.jl` is a cell written by hand: every head looks at
one age only, a token's value is its number, and the readout finds it again. Fed any
`period` tokens and then its own answers, it repeats them for ever. The test checks it on
the definition and on both kernels.

## Ring and window

A standard window has absolute positions, added to the token's vector. Then key, query
and value do depend on where the token stands, and must be computed: 408 multiplies a
token against 312, and 571 cycles against 445. And a window is full after T tokens. To go
on it must be emptied, or slid by one, and a slid window has every position changed, so
every key and value in it must be made again: T times the work, for every token. The ring
has no such moment. It is the same sum over the same slots, taken in whatever order they
lie, and what an organelle knows of the order is the age.

## How it got from 726 cycles to 445

In the order it was found. Each line is a measurement, in `tools/` unless said otherwise.

1. **A sum that takes every product costs half a cycle a product.** `vpaddw` after
   `vpmaddubsw`, one register of sums: 1.38 to 1.52 cycles a multiply. Two registers taken
   in turn and added at the end: 1.00. The chain of adds has no slack, and one late add
   is never made up.
2. **Nothing may cross the halves of a register between two matrices.** Sixteen sums are
   shifted, clamped and spread within their half; the other half-order is one swap, made
   while the first four rounds run.
3. **A spread must not read a mask from memory.** A core reads memory twice a cycle and
   a multiply is one read. Every pair of bytes is kept twice, so a `vpshufd` with a
   constant spreads it.
4. **`vpblendvb` runs on the multiplier pipe** (LLVM's model). The key goes into the ring
   as sixteen 16-bit stores by the integer side, which has nothing else to do.
5. **The order of the program is most of it.** The core looks ahead for work, but only 36
   vector instructions far. A softmax written where it belongs fills those places with
   instructions that wait for each other, and the multiplies behind it are not seen:
   LLVM's simulation showed the multiplier idle for 202 of 512 cycles. So `kernel.jl`
   writes the instructions in the order of a schedule: one multiply a cycle, everything
   else when its reader needs it, registers given out afterwards. What a softmax must
   keep while it waits goes to working lines in the cell, not to registers.

`llvm-mca -mcpu=znver2` predicted 512 cycles for `plain.asm` against 504 measured, and 480
for the scheduled kernel against 443: it charges a read from memory to the register it is
combined with, which a real core does not. `tools/mca.py` runs it and lists where the
multiplier waits.

## Bounds

`bounds/BOUNDS.md` was derived separately, before the kernel was written, with an
independent decoder in C++ as the measured comparison (3,732 cycles a token for V = 64,
F = T = 64). Its floor for this kind of arithmetic is 1/32 cycle per multiplication, which
is what the table above counts. `python3 bounds/bounds.py --help` computes space and time
for a shape and a number format.

## Not done

- **No trained organelle.** The plan is a model in floating point that mirrors these
  operations, trained with PicoGPT's code and then with the rounding in the loop, and
  written out with `pack!`. Score biases must stay within ±8,000 and attention scores
  moderate, or 16 bits wrap.
- The softmax chain and the answer-to-next-token chain are the two places where a
  different definition could still buy cycles.
- Two organelles on the two threads of one core should come closest to the floor per
  core. It needs a machine where threads can be pinned to cores to measure.
- V = 64 and two blocks both come to 29.7 kB, which leaves the L1 cache no room for a
  second organelle on the core.
- Measured on Zen 2 only. A core with AVX-512 VNNI multiplies and adds in one instruction
  and has 32 registers; both floors move.
