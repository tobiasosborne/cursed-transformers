# soma

An experiment: an operating system in which every component is a transformer or a decision
model, on bare metal, in assembly language. The question is whether such a system can become
stable enough to host a filesystem, and, if it cannot, how exactly it fails.

"soma" is a working name. Started 30 November 2026.

The aim: an operating system made only of machine-learning components on bare metal, which
heals itself and delivers a reliable filesystem.

**State at the end of 1 December 2026.** Every agent of the design table exists as a small
model, trained in at most about five minutes each (the filesystem keeps the gene of 30
November), and the whole operating system runs end to end: five user processes per
workload are loaded from disk, scheduled and preempted, fault in their pages, open and read
a file and write to the console, with every decision made by a trained model and the reference
running alongside as a shadow. On 101 workloads all 20,771 agent requests were served
exactly as the reference serves them, and every process gave the reference's results.
The same system, nine genes in one image, runs in assembly booted in QEMU and agrees with
the Julia run token for token and byte for byte. These workloads are small and easy; see
[The operating system, version 1](#the-operating-system-version-1) for what this does
and does not show.

**State at the end of 30 November 2026.** A transformer of 153,176 parameters, trained from
scratch, serves a read-only filesystem (open, read, close) with about one wrong request in
250,000. The runner that executes it is written in assembly and agrees with the Julia model
token for token, booted with no operating system. After a model's first error the damage
stays small and most of it disappears again without any repair. The work was stopped part
way through the sweep over sizes and seeds; see [Results so far](#results-so-far) and
[Next steps](#next-steps).

## Rules

- Everything that runs on the machine is x86-64 assembly (NASM). No C, no libraries, no linker
  for the bootable image.
- Every model is trained from scratch on our own machines. Training runs on the host in Julia,
  with PicoGPT's hand-written pullbacks (`train/picogpt`, a snapshot of PicoGPT.jl at commit
  1d4aabf, unchanged).
- The assembly must agree with the Julia model, and a test must show it.

## What exists

| File | What it is |
|---|---|
| `src/gpt.asm` | The forward pass of PicoGPT: `affine`, `layernorm`, `attention_mix`, `gpt_forward`, `argmax`. It reads the model's shape from the gene, so any PicoGPT shape runs. |
| `src/exp.asm` | The exponential function. |
| `src/sample.asm` | Sampling at a temperature; a xorshift generator seeded from the cycle counter. |
| `src/boot.asm` | Multiboot header, the switch to 64-bit mode, SSE. Assembled with `-f bin`. |
| `src/serial.asm` | Output on COM1. |
| `src/speak.asm` | The demonstration: the specimen writes `to be or not to be`. |
| `test/host.asm`, `test/dump.asm` | The forward pass as a Linux process, and booted, writing logits. |
| `test/compare.jl` | Compares those logits with PicoGPT's (tolerance 1e-12). |
| `train/specimen.jl`, `train/gene.jl` | Train the 1,007-parameter specimen; write genes and test cases. |
| `src/runner.asm` | The runner: a request starts the context, the model writes greedy tokens, the runner enforces the grammar and carries out LOAD, STORE, REPLY, FAIL on 4096 bytes. `run!` of `ref/machine.jl`, exactly. |
| `src/serve.asm`, `test/runner-host.asm` | A trained filesystem agent serves a scripted workload, booted (serial) or as a Linux process (stdout). |
| `src/idt.asm` | The interrupt table: vectors 0–31 report vector, error code, RIP (and CR2) on serial, then power off (QEMU status 3). |
| `test/workload.jl`, `test/transcripts.jl` | Write a workload and what the Julia model does with it; compare token for token, memory byte for byte. |
| `test/adversary.jl` | Two hand-made models that overrun and break the grammar, to test the runner's faults. |
| `test/fault.asm`, `test/fault.jl` | Four deliberate faults (#UD, #DE, #PF, #GP) and the check of their reports. |
| `ref/fs.jl` | The filesystem agent as ordinary code: its tables, `open!`, `read!`, `close!`, a layout-free model of what a filesystem means (`World`), and random filesystems (`mkfs`). It also names the role of every token the agent writes. |
| `ref/machine.jl` | The tokens, and `run!`: the loop that asks an agent for its next token and carries out its operations on 4096 bytes. |
| `ref/traces.jl` | Random requests, and transcripts as training batches. |
| `test/reference.jl` | Tests of the reference: 30,000 requests against `World`, replay through the machine, the longest transcript, faults, roles. |
| `train/filesystem.jl` | Trains a filesystem agent on the reference's transcripts and measures it. |
| `train/measure.jl` | Errors by role of token and by comparison; lifetimes on long workloads with the reference as shadow. |
| `train/longlife.jl`, `train/aftermath.jl` | Lifetimes on very long workloads; what happens to memory after the first error. |
| `results/m1/` | The logs of the runs of 30 November 2026, their table (`runs.tsv`), the test log, and the best gene. |
| `ref/os/README.md` | **The contract of the operating system of many agents**: tokens, the ten spaces of memory, every agent's tables and transcripts, the fixed layer, how runs are measured. |
| `ref/os/core.jl`, `ref/os/OS.jl` | The runner with COPY and SEND (messages served by nested requests), decisions masked to their legal options, the scribe, the registry of agents. |
| `ref/os/{dispatcher,scheduler,process,memory,cache,filesystem,driver,loader}.jl` | Each agent as ordinary code, with the sampler its model is trained on. |
| `ref/os/kernel.jl`, `ref/os/workload.jl` | The fixed layer (processor, console, trap entry, context switch, boot, the loop, the shadow) and the workloads (`workload(seed)`; seed 0 is canonical). |
| `train/agent.jl`, `train/models.jl` | Train any agent within a time limit; genes as running agents. |
| `test/os-{process,memory,small,system}.jl` | Tests of the agents' references and of the system. |
| `test/os-decisions.jl`, `test/os-memory-models.jl` | The small genes scored on every input they can be given; the memory gene by case. |
| `test/smoke.jl` | **The smoke test**: the workloads run twice, by the references and by the models with the shadow; writes `build/m2/boot.img` and `smoke.trace`. |
| `src/os/`, `test/os-asm/`, `os.mk` | The system in assembly: the runner of the contract, nine genes, the fixed layer; compared with the Julia trace as a Linux process and booted. |
| `results/m2/` | The eight genes trained on 1 December 2026 (1.6 MB in all) and their training logs. |

A *gene* is a model as the assembly reads it: eight 64-bit integers (`"SOMAGENE"`, V, D, H, F,
L, T, p), then θ as doubles in PicoGPT's order, then the positional code P (D×T).

```sh
make test    # train, then compare logits: Linux process and booted, two models
make run     # boot the specimen in QEMU
```

Needs Julia, NASM, GNU ld and `qemu-system-x86_64`. `make test` last passed with a largest
difference of 1.1e-14 on the specimen and 8.4e-15 on a random 36,161-parameter model with
three blocks and four heads. The sampler has no numerical test.

`make runner-test` (ACCEL= without KVM) runs the filesystem agent `build/m1/fs-D64-L3-H4-s1.gene`
through the runner and compares with the Julia model; `make fault-test` checks the interrupt table.
The gene is trained when it is missing (about 25 minutes). To use the saved one instead:

```sh
mkdir -p build/m1 && cp results/m1/fs-D64-L3-H4-s1.gene build/m1/
julia --startup-file=no test/reference.jl      # the reference filesystem
```

The operating system of many agents, from the saved genes (no training needed):

```sh
julia --startup-file=no test/os-process.jl       # process manager and loader (about 30 s)
julia --startup-file=no test/os-memory.jl        # memory manager and frame head
julia --startup-file=no test/os-small.jl         # dispatcher, scheduler, cache manager, driver
julia --startup-file=no test/os-system.jl        # the reference system and the shadow
julia --startup-file=no -t 4 test/smoke.jl [variants=8]    # the smoke test (variants=100: about 5 min)
make os-host-test os-kernel-test os-kernel-boot-test        # the assembly runner and fixed layer
make os-smoke-host-test os-boot-test             # the trained run in assembly, process and booted
julia --startup-file=no -t 4 train/agent.jl agent=memory D=32 L=3 steps=4000 batch=64   # retrain one agent
```

`make os-smoke-host-test os-boot-test` compare with `build/m2/smoke.trace`, which the smoke
test writes; run the smoke test first.

## The design agreed so far

A microkernel in which each agent is a cell with one job. It owns its tables and talks to
the others only by messages, so there are no locks.

**The fixed layer** is not learned: the processor, memory, disk, trap entry, the context
switch, and a runner that executes forward passes and applies what a model emits. It
enforces and never decides.

**Memory** works as it does for a coding agent. Weights hold the procedure. A short context
holds the request in hand and is cleared after each request. Everything that must persist
lives in exact memory outside the model, reached by five operations: `LOAD addr`,
`STORE addr val`, `COPY src dst n`, `SEND agent msg`, `REPLY val`. A request unrolls as a
transcript of these operations and their results.

| Agent | Kind | Emits |
|---|---|---|
| Dispatcher | transformer (classifier) | which agent gets a trap or syscall |
| Scheduler | decision model | the next process and its time slice |
| Process manager | transformer | updates to the process table |
| Memory manager | transformer + decision head | page-table entries; the head picks a frame or a victim |
| Cache manager | decision model | which block to evict, what to read ahead |
| Filesystem | transformer + decision head | block reads and writes; the head picks a free block |
| Drivers | transformer | writes to device registers |
| Loader | transformer | mapping requests |

Decision models choose among options masked to the legal ones, so they can cost time but
cannot corrupt. Transformers run procedures, and a wrong step there is corruption. User
programs stay ordinary machine code: they are the workload.

**Training and measurement.** Each agent is first written as ordinary reference code. The
reference generates the traces its transformer imitates, and runs alongside as a shadow, so
the tables can be compared after every request and the time to first divergence recorded.

**Expected failure.** With k steps per request and an error probability ε per step, and
exact memory in which a wrong pointer never decays, the lifetime is about 1/(kε) requests.
Address arithmetic is the likely weak point.

## The filesystem, version 0

Version 0 only looks things up: `OPEN pid name` gives a descriptor, `READ pid fd` gives the
next byte, `CLOSE pid fd` gives 00. Nothing is created, written or deleted.

- **Tokens.** 24 in all: sixteen hex digits, the requests `OPEN READ CLOSE`, the operations
  `LOAD STORE REPLY FAIL`, and a filler. A transcript is at most 97 tokens.
- **Memory.** 4096 bytes. An address is three hex digits: table, row, field. The tables are
  the directory, the inodes, each process's open files, their offsets, and the data blocks.
- **Pointers.** A pointer is the first two digits of an address. Every address the agent
  writes is copied digit by digit from the request or from an earlier answer, so this layout
  needs no address arithmetic. What is left is counting (the next slot, offset + 1) and
  comparing (a name with the name wanted, an offset with the file's size).
- **A request**, for example a read by process 3 of its descriptor 3 (`←` marks what the
  machine answers; the agent writes everything else after the request):

  ```
  READ 3 3   LOAD 2 3 3 ← 1 d   LOAD 3 3 3 ← 0 2   LOAD 1 d f ← 0 6   LOAD 1 d 0 ← 4 8
             LOAD 4 8 2 ← 8 f   STORE 3 3 3 0 3   REPLY 8 f
  ```

Training shows the model transcripts of the reference, a new random filesystem and request
for each one, and only the agent's tokens are targets.

## Results so far

All of 30 November 2026. Every measurement is greedy. Logs are in `results/m1/`.

### How well it learns

6000 steps of 256 transcripts each, 4 heads. "Wrong on fresh samples" is over 20,000 single
requests on fresh filesystems. "Wrong along workloads" is over 256 workloads of 2000
requests each on one filesystem, with the reference as shadow. The last column counts the
workloads served without a single error.

| Width | Blocks | Parameters | Seed | Requests wrong, fresh samples | Requests wrong, along workloads | Workloads of 2000 with no error |
|---|---|---|---|---|---|---|
| 32 | 2 | 27,032 | 1 | 7.0% | 10.1% | 0 of 256 |
| 32 | 2 | 27,032 | 2 | 4.2% | 6.3% | 0 |
| 32 | 3 | 39,736 | 1 | 0.36% | 0.49% | 18 |
| 32 | 3 | 39,736 | 2 | 0.20% | 0.37% | 124 |
| 32 | 4 | 52,440 | 1 | 0.55% | 0.88% | 2 |
| 64 | 2 | 103,192 | 1 | 0.55% | 0.80% | 10 |
| 64 | 2 | 103,192 | 2 | 0.43% | 0.57% | 55 |
| 64 | 3 | 153,176 | 1 | 0 of 20,000 | 0.0004% (2 of 512,000) | 254 |
| 64 | 3 | 153,176 | 2 | 0.01% | 0.024% | 241 |
| 64 | 4 | 203,160 | 1 | 0.005% | 0.0004% (2 of 512,000) | 254 |
| 128 | 2 | 402,968 | 1 | 0.44% | 0.76% | 36 |
| 128 | 3 | 601,240 | 1 | 0.02% | 0.033% | 241 |

- **Depth helps more than width.** Every model with two blocks is wrong on half a percent
  of requests or more: width 128 (402,968 parameters) does no better than width 64, and
  worse than width 32 with three blocks (39,736 parameters). Width 64 with three or four
  blocks is wrong on fewer than one request in 4000.
- **The seed matters as much as the size.** The two seeds of width 64 with three blocks
  differ by a factor of sixty along workloads. Twelve of the 27 planned runs finished, so
  no shape has all three seeds and the shapes cannot be ranked yet.
- **The best model on very long workloads** (width 64, three blocks, seed 1; the gene in
  `results/m1/`): 122 workloads of 100,000 requests each, 49 requests wrong in 12.2 million,
  one in 250,000. 111 of the 122 workloads had no error at all.

### How it goes wrong

- **Only on comparisons.** Tokens are sorted by the work they need: an operation the
  procedure fixes, a constant digit, a copied digit, a counted digit, a carry, or the first
  token that depends on a comparison. In the ten models other than the smallest shape, 510
  of 513 wrong tokens are decisions after a comparison. Copying address digits, which was
  expected to be the weak point, almost never fails.
- **Errors come in clusters.** A request is more likely to be wrong when the one before it
  was: 1.3 times for the worst model, up to 15 times for the better ones. Most workloads
  have no error and a few have several: of the 122 long workloads above, 11 hold all 49
  errors. So an error depends on the state of the
  filesystem at hand and is not an independent accident per request.
- **The lifetime law.** The design predicted about 1/(kε) requests before the first error,
  for k tokens per request and an error probability ε per token. Here k = 25.8. In the eight
  models with at least 40 errors on fresh samples, the measured figure is 0.53 to 0.75 of
  that. The likely
  reason, not yet tested: long workloads reach states that fresh training samples seldom
  show. A process holding three open files is 5.9% of the successful opens in training and
  about 23% in steady use. `data=pool` in `train/filesystem.jl` trains on filesystems that
  live on; no such run has been made.
- **Seen in one model each, not yet checked on others:**
  - An earlier 4000-step model (width 64, three blocks) failed only when the process number
    equalled the directory slot and two or three descriptors were busy, which points to
    two addresses that differ only in the table digit being confused.
  - In width 64 with two blocks, comparisons with the constant 00 never fail. The
    end-of-file test (offset against size) is wrong 19 to 25% of the time when the two
    values share only their low digit, a case that 135 of 20,000 training samples show.

### What happens after the first error

The model is left alone on 64 workloads of 2000 requests, with nothing stopping it once it
has gone wrong, and its memory is compared with the reference's after every request
(`train/aftermath.jl`).

| Model | Workloads that diverged | Wrong outcomes afterwards | Faults | Most bytes differing at once | Bytes that differed, and agreed again |
|---|---|---|---|---|---|
| width 64, three blocks, 4000 steps | 8 of 64 | 0.49% | 0 | 6 | 22 of 27 |
| width 64, two blocks | 56 of 64 | 2.0% | 0 | 38 | 761 of 919 |
| width 32, two blocks | 64 of 64 | 16.2% | 0 | 74 | 9667 of 11431 |

- **The damage does not spread.** No model ever broke the grammar or overran, and no byte
  outside the two tables of open files and offsets ever differed: the directory, the inodes
  and the data stayed exact in every run.
- **Most damage disappears by itself.** About five in six of the bytes that came to differ
  agreed with the reference again later. What repaired them was ordinary work: an `OPEN`
  or a `CLOSE` that wrote the cell again (a `READ` in 103 of 10,450 cases). There is no
  repair step anywhere.
- **The limit of this.** Version 0 cannot write file contents or allocate blocks, so the
  only cells a wrong step can spoil are ones that ordinary requests rewrite. A filesystem
  that creates and writes files will not have this property for free.

### The runner in assembly

`make test`, `make fault-test` and `make runner-test` pass (`results/m1/tests.log`):

- **Forward pass:** the assembly's logits agree with PicoGPT's to 1.1e-14 on the specimen
  and 8.4e-15 on a random model, as a Linux process and booted.
- **Runner:** the best filesystem agent serves 256 requests as a Linux process and 64
  booted in QEMU. Every transcript is identical to the Julia model's, token for token, and
  the 4096 bytes of memory are identical at the end.
- **The runner's own faults:** two models made by hand, one that never stops and one that
  breaks the grammar, are stopped as `ref/machine.jl` stops them (32 requests each, as a
  process and booted).
- **Interrupt table:** four deliberate faults (#UD, #DE, #PF, #GP) are each reported on the
  serial line with vector, error code and address, and the machine powers off.

Booted under software emulation, a request takes about 2.4 seconds.

## The operating system, version 1

Built on 1 December 2026 in one day, for breadth: every agent of the design table present,
trained, and running together. The contract is [`ref/os/README.md`](ref/os/README.md);
what follows summarises it and the results.

**How it is put together.** Ten spaces of 4096 bytes: one per agent, user memory (eight
frames of sixteen bytes) and a disk (256 blocks of sixteen bytes). An agent reaches only
its own space with LOAD and STORE; it reaches others only by SEND, a message that the
runner serves as a nested request and whose answer (two digits, or FAIL) it writes into
the sender's transcript. COPY moves sixteen bytes; only the driver may, from disk to user
memory. The fixed layer is ordinary code: a small processor (nine instructions, 64 bytes of
virtual memory per process in four pages), the console, trap entry, the context switch,
boot. It enforces and decides nothing. Every procedure was designed to be easy to learn:
short transcripts (at most 84 tokens), copying digits, few comparisons (most with 00), no
address arithmetic. An answer counts as success only if it is exactly `0 0`, so a wrong
reply stops at the next agent.

**The agents.** Every model is a PicoGPT transformer with 4 heads (the dispatcher 2),
trained from scratch by imitating its reference on random tables (`train/agent.jl`). A
decision model chooses only among the legal options, which the fixed layer computes. The
"teacher-forced" column is the model's greedy tokens given the reference's past, on 2,000
fresh samples; where an agent has few possible inputs these largely repeat training, so
the next column gives scores on every input, or on inputs training never saw. Seconds of
training are wall time on four threads of a laptop at a load of 25 to 45 from other work,
including compilation.

| Agent | Kind | Shape | Parameters | Training | Teacher-forced, requests wrong | Every input / unseen inputs |
|---|---|---|---|---|---|---|
| Dispatcher | decision: trap → service | D16 L1 H2 | 4,566 | 200 steps of 64, 53 s | 0 of 2,000 | 0 wrong of all 9 (all seen in training) |
| Scheduler | decision: next pid and slice | D32 L2 | 27,942 | 1,338 of 128 (time limit), 300 s | 0 of 2,000 | 0 of all 50,440; 0 of the 30,580 unseen |
| Process manager | procedure: SPAWN, EXIT | D32 L2 | 27,942 | 2,000 of 64, 258 s | 0 of 2,000 | 1,804 of the 2,000 repeat training; 0 of the 196 unseen |
| Memory manager | procedure: FAULT, BACK, FREE | D32 L3 | 40,646 | 2,250 of 64 (time limit), 301 s | 3 of 2,000 (all at decisions on failing FAULTs) | — |
| its frame head | decision: a free frame | D16 L1 | 4,566 | 600 of 64, 107 s | 0 of 2,000 | 0 of all 255 masks (247 with a real choice) |
| Cache manager | decision: a frame to take back | D32 L2 | 27,942 | 2,000 of 128, 121 s | 0 of 2,000 | 0 of all 2,040 (all seen in training) |
| Filesystem | procedure: OPEN, READ, CLOSE | D64 L3 | 153,176 | the gene of 30 November (6,000 of 256, about 25 min on 16 threads) | 0 of 20,000 (30 November) | — |
| Driver | procedure: PUT (console), DISK | D32 L2 | 27,942 | 600 of 64, 74 s | 0 of 2,000 | 0 of all 2,304 (all seen in training) |
| Loader | procedure: EXEC | D32 L2 | 27,942 | 2,000 of 64, 122 s | 0 of 2,000 | 46 of the 2,000 repeat training; 0 of the 1,954 unseen |

The smaller shape failed for the memory manager: D32 with two blocks had 463 of 2,000
requests wrong after 800 steps. Depth helped again, as for the filesystem.

**The smoke test** (`test/smoke.jl variants=100`): the canonical workload and 100 variants
(spawn order, disk layout, files, yields), each run twice, by the references and by the
models, nothing corrected, with every request at every depth also served by the reference
on a copy of the machine as the shadow. Five processes per workload: init spawns a `cat`
(opens a file, reads it to the end, prints it), a program that writes and adds bytes in
pages of zeros, a yielder and a greeting. The canonical run: 115 steps, 185 requests, 15
timer traps, two evictions, one page read back after being taken; 2.6 s by the references,
13.6 s by the models.

| Agent | Requests over 101 workloads | Served exactly | Decided by the fixed layer (no legal option) | Model's choices with more than one legal option |
|---|---|---|---|---|
| Dispatcher | 7,214 | 7,214 | 0 | 7,214 |
| Scheduler | 3,160 | 3,160 | 101 | 2,050 (pid; the slice is always a choice of 15) |
| Process manager | 1,010 | 1,010 | | |
| Memory manager | 3,781 | 3,781 | | |
| Frame head | 1,256 | 1,256 | 94 | 995 |
| Cache manager | 94 | 94 | 0 | 94 |
| Filesystem | 1,197 | 1,197 | | |
| Driver | 2,554 | 2,554 | | |
| Loader | 505 | 505 | | |

No faults, no request whose outcome differed, no request the shadow could not judge. Every
process's console output and exit code agreed with the reference run in 101 of 101
workloads. Whole run: 326 s. The report is `results/m2/logs/smoke.log`; the assembly comparisons, `results/m2/logs/asm.log`.

**In assembly** (`make os-smoke-host-test os-boot-test`): the nine genes, the runner of the
contract and the fixed layer, as a Linux process and booted in QEMU with no disk and no
network, reproduce the canonical model run exactly: 185 requests, 3,212 tokens, 100
instruction attempts and 15 timer events with the processor's state, all 40,960 bytes of
memory at the end, 9 console bytes, 8 process records. Two smaller fixtures test the runner
(17 requests) and the fixed layer (13 requests, booted too) the same way.

**Reviews.** Each piece was reviewed by a second model (GPT 6.2 Sol), fixed, and
re-checked once; all four were accepted in the second round with open issues. What the
first round found and how it was closed:

- *Failure answers taken for success.* SPAWN and EXEC took any reply as an acknowledgment,
  EXIT replied 00 when freeing memory failed, and FAULT reported success when reading the
  page from disk failed, leaving a page marked present with nothing in it. Now only
  exactly `0 0` is success, with a FAIL path in each (FAULT undoes the page entry and
  frees the frame). All three agents retrained.
- *A misrouted trap leaked a frame*: a timer trap the dispatcher sends to FAULT installed a
  second frame for a present page. The fixed layer now sends FAULT only for an absent page.
- *Writes lost on eviction*: a program could write to a page backed by disk, which the
  cache manager could take back and read again. Such pages are now read-only.
- *The measurement could flatter*: a corrupted model output could crash the shadow; the
  canonical trace could come from a run in which some agents were silently the reference;
  a replayed answer could be borrowed across a different presentation; decisions the fixed
  layer answered itself counted as model agreement; the trace did not pin the processor;
  185 requests were too few. All fixed: reference exceptions count as unknown, canonical
  artifacts need all nine genes, replay checks the presented request, declines are
  reported apart, every instruction attempt is traced, and the variants raise the counts
  tenfold and more.
- *"0 of 2,000" meant less than it said* for agents with few inputs: they are now scored on
  every input (`test/os-decisions.jl`), with forced and real choices apart, and with how
  many inputs training saw. The scheduler's and cache manager's samples now present
  history as the running system does; both retrained.
- Tests that could pass a wrong transcript now compare literal transcripts and the exact
  positions of decisions.

**What this does not show.**

- *Reliability.* The workloads are short (at most 281 requests each) and nearly all
  their requests take the success path: across the variants every OPEN, CLOSE and page-in
  succeeded, and the only failures are normal end of file and the fixed layer's declines.
  The error paths the models were trained on (wrong replies, failing disks, full tables)
  are measured only on samples, not in the running system.
- *That the small agents generalise.* The dispatcher, cache manager and driver saw every
  input they can be given during training; their perfect scores show memorised tables. The
  scheduler (0 of 30,580 unseen inputs wrong) and the loader (0 of 1,954 unseen) are the
  evidence of generalisation; the process manager's evaluation was 90% training
  transcripts.
- *The memory manager on its hardest path.* It is wrong on 3 of 2,000 fresh requests, all
  failing FAULTs: after an eviction it took the replies `a 0`, `5 0` and `c 0` from DISK for
  success on 3 of 71 such cases, leaving a page marked present with nothing copied in.
- *Long lifetimes* as measured for the filesystem on 30 November: nothing here ran for more
  than a few hundred requests in a row.

**Open issues** (from the second round of review, not fixed today):

- FREE trusts the page table: a stale entry left by a wrong digit elsewhere can make it
  release a frame that now belongs to another process. Checking owners is not done.
- The memory manager's acknowledgment errors above; more samples of nonzero replies ending
  in 0 after an eviction should fix them.
- The workload variants lack failure cases: add a missing file and memory exhaustion, and
  assert them.
- On a data fault the processor trace drops the fetched operand, so two processors that
  read a different operand and fail the same page-in leave the same record.
- `train/agent.jl` reports no score on transcripts training never saw; `test/os-decisions.jl`
  counts what training saw by replaying the current sampler, which is wrong for a gene
  trained with an older one; it scores the driver without the console attached. The cache
  gene was trained before its sampler's retry was changed (which affects only retried
  histories).

## Next steps

1. **Finish the sweep.** 15 of 27 runs are missing (`D` in 32, 64, 128; `L` in 2, 3, 4;
   seeds 1 to 3). Width 128 with four blocks takes nearly two hours with four runs side by
   side; it and three other runs were stopped part way (`results/m1/logs/`).
2. **Train on filesystems that live on** (`data=pool`) and see whether the gap to 1/(kε) and
   the clusters of errors go away.
3. **A filesystem that changes:** create, write and delete, with a decision head that
   picks a free block among the legal ones. A second layout that needs address arithmetic,
   to measure what the pointer trick is worth.
4. **Self-healing on purpose:** redundancy in the tables, and agents trained to find and
   repair differences, measured against the repair that version 0 gets for free.
5. ~~The other agents~~: done on 1 December, see [version 1](#the-operating-system-version-1).
6. **Make version 1 hard.** Workloads that reach the failure paths (missing files, full
   memory, many processes, long runs of thousands of requests) and lifetimes measured as
   for the filesystem; then the open issues above, starting with FREE checking owners.
7. **Agents that do not memorise.** Larger input spaces (more processes, frames, programs)
   so that every agent's score measures generalisation, and an evaluation on unseen
   transcripts in the trainer.

Open: whether to give the models an `ADD` operation (the richer the operations, the less a
model computes and the more it only decides); the larger version with hundreds of cells and
selection.
