# The contract of soma's operating system, version 1

This file fixes the interfaces every part of the multi-agent system is built against: the
tokens, the spaces of memory, every agent's tables and requests, the fixed layer, and how
the system is run and measured. Code: `ref/os/core.jl` implements the shared parts; each
agent is one file in `ref/os/`. When this file and the code disagree, that is a bug; say
so rather than working around it.

Aim for today (1 December 2026): breadth. Every agent of the design table exists, is
trained within a few minutes, and the whole system runs a workload end to end with every
decision made by a trained model and the reference running alongside as a shadow. Each
procedure is designed to be easy to learn: short transcripts, mostly copying, few
comparisons, no address arithmetic.

## Tokens

38 in all, one vocabulary for every agent. 1…24 are version 0's and keep their numbers, so
the filesystem gene of version 0 (V = 24) runs unchanged.

| Tokens | Words |
|---|---|
| 1…16 | the hexadecimal digits 0…f |
| 17 18 19 | `OPEN READ CLOSE` (filesystem requests) |
| 20 21 22 23 | `LOAD STORE REPLY FAIL` |
| 24 | `·` (PAD; never in a transcript) |
| 25 26 | `COPY SEND` |
| 27…38 | `TRAP PICK SPAWN EXIT EXEC FAULT BACK FREE FRAME EVICT DISK PUT` (requests) |

## Memory: ten spaces

The machine has ten spaces of 4096 bytes. Inside a space an address is three hex digits:
table, row, field. An agent's `LOAD` and `STORE` reach only its own space. `COPY` names a
row by three digits (space, table, row) and moves its sixteen bytes; only the pairs of
spaces in `MAY_COPY` are allowed.

| Space | Owner | What is in it |
|---|---|---|
| 0 | dispatcher | nothing |
| 1 | scheduler | cell 000: the last pick (pid); 001: its slice. Written by the fixed layer. |
| 2 | process manager | the process table |
| 3 | memory manager | page tables, backing, frame table |
| 4 | cache manager | cell 000: the last victim (frame). Written by the fixed layer. |
| 5 | filesystem | version 0's tables, unchanged (`ref/fs.jl`) |
| 6 | driver | the device registers (the console) |
| 7 | loader | the program table |
| 8 | (frames) | user memory: frame f is row f of table 0, sixteen bytes; frames 0…7 |
| 9 | (disk) | 256 blocks of sixteen bytes; block b is row b (table b>>4, row b&15); block 00 is all zeros and never written |

## Operations

What a procedure agent writes, carried out by the runner (`run!` in core.jl). `←` marks
the machine's answer.

```
LOAD a a a                ← v v      a byte of the agent's own space
STORE a a a v v
COPY s t r s t r                     row (space, table, row) to row; MAY_COPY only
SEND w d…                 ← v v | FAIL   request w with its digits to the agent serving w;
                                     MAY_SEND only; the answer is the reply, or FAIL
REPLY v v                            done, with a result
FAIL                                 done, with no result
```

A fault ends the request: `:malformed` (the grammar is broken), `:overrun` (longer than
the agent's limit), `:forbidden` (a SEND or COPY the agent may not make). The sender of a
request that faulted gets FAIL.

**An answer is success only if it is exactly `0 0`.** Every agent that sends EXEC, FREE,
BACK or DISK treats FAIL, and any other reply, as failure and takes its FAIL path (below).
A wrong reply from one model therefore stops at the next agent instead of passing as an
acknowledgment. (Added after the first review, 1 December 2026.)

`MAY_SEND`: process manager → EXEC, FREE; loader → BACK; memory manager → FRAME, EVICT,
DISK. `MAY_COPY`: driver, disk → frames.

## Decisions

A decision model reads a request whose digits the fixed layer presents (`present`), and
writes one or two tokens, each chosen among the legal options only (`legal`): it can choose
badly but cannot corrupt. If there is no legal option the fixed layer answers FAIL and does
not ask the model. The fixed layer keeps what the scheduler and the cache manager chose
(`remember!`). A decision reached by SEND (FRAME, EVICT) answers the sender `0 f`.

| Request (as presented) | Writes | Legal | Reference rule |
|---|---|---|---|
| `TRAP c` | a service | `EXIT SPAWN OPEN READ CLOSE PUT PICK FAULT` | the table of trap codes below |
| `PICK c s0…s7` | pid, slice | pid with s = 1 (ready); slice 1…f | the first ready pid after c, cyclically (c itself last); slice 4 |
| `FRAME u0…u7` | frame | frame with u = 0 (free) | the lowest free frame |
| `EVICT h e0…e7` | frame | frame with e = 1 (backed by disk, so it can be read again) | the first such frame after h, cyclically (h itself last) |

`present`: PICK shows the scheduler's cell 000 and the low digit of each process's state
(process space `0 p 0`). FRAME shows the low digit of each frame's in-use flag (memory
space `2 f 3`). EVICT shows the cache manager's cell 000 and, per frame, 1 if it is in use
and backed by a disk block other than 00 (memory space `2 f 2`), else 0.

## The agents

Every transcript below is the reference's. `p` is a pid 0…7, `g` a program 0…f, `v` a
virtual page 0…3, `f` a frame 0…7, `b b` a disk block, `c c` a byte.

### Dispatcher (decision): `TRAP c` → a service

| c | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|---|
| trap | exit | spawn | open | read | close | put | yield | page fault | timer |
| service | EXIT | SPAWN | OPEN | READ | CLOSE | PUT | PICK | FAULT | PICK |

### Scheduler (decision): `PICK c s0…s7` → pid, slice. See Decisions.

### Process manager (procedure), space 2

Table 0, row p: field 0 the state (00 empty, 01 ready, 02 exited), field 1 the program
(0g), field 2 the exit code.

```
SPAWN g    LOAD 0 0 0 ← s s   (… the next row while s s ≠ 00, rows 0…7)
           STORE 0 p 1 0 g    SEND EXEC p g ← 0 0    STORE 0 p 0 0 1    REPLY 0 p
           (FAIL if all eight rows are taken)
           (SEND EXEC p g ← anything but 0 0: FAIL; the row stays empty)
EXIT p c c STORE 0 p 0 0 2    STORE 0 p 2 c c    SEND FREE p ← 0 0    REPLY 0 0
           (SEND FREE p ← anything but 0 0: FAIL; the state 02 and the code stay)
```

Limit 71: SPAWN finding only the last row free, 2 + 8·6 + 6 + 6 + 6 + 3. EXIT is 24
tokens, or 21–22 when FREE fails.

A row once exited stays taken: pids are not reused today.

### Loader (procedure), space 7

Table 0, row g: fields 0…3 the disk block holding virtual page k of program g (00: a page
of zeros). Written at boot.

```
EXEC p g   LOAD 0 g 0 ← b b   SEND BACK p 0 b b ← 0 0
           LOAD 0 g 1 ← b b   SEND BACK p 1 b b ← 0 0
           LOAD 0 g 2 ← b b   SEND BACK p 2 b b ← 0 0
           LOAD 0 g 3 ← b b   SEND BACK p 3 b b ← 0 0    REPLY 0 0
           (after any BACK answer other than 0 0: FAIL at once)
```

Limit 62: 3 + 4·14 + 3.

Nothing is read from disk here: pages come in when they are first touched (FAULT).

### Memory manager (procedure, with the decision head FRAME), space 3

Table 0, row p, field v: the page table entry, `1 f` (present in frame f) or 00. Table 1,
row p, field v: the disk block behind the page. Table 2, row f: field 0 the owner `0 p`,
field 1 the page `0 v`, field 2 the block, field 3 in use (01) or free (00).

```
BACK p v b b   STORE 1 p v b b    REPLY 0 0

FAULT p v      LOAD 1 p v ← b b
               SEND FRAME ← 0 f                       a free frame (the head decides)
                 or ← FAIL, then  SEND EVICT ← 0 f    a frame to take back (the cache manager decides)
                                  LOAD 2 f 0 ← 0 q    LOAD 2 f 1 ← 0 w    STORE 0 q w 0 0
                                  (if EVICT too ← FAIL: FAIL)
               STORE 0 p v 1 f    STORE 2 f 0 0 p    STORE 2 f 1 0 v
               STORE 2 f 2 b b    STORE 2 f 3 0 1
               SEND DISK b b f ← 0 0                  the page's contents (block 00: zeros)
               REPLY 0 0
                 or ← anything but 0 0:  STORE 0 p v 0 0    STORE 2 f 3 0 0    FAIL
                                          (undo the page entry, free the frame again)

FREE p         for v = 0…3:  LOAD 0 p v ← e e;  if e e ≠ 00:  STORE 2 f 3 0 0   STORE 0 p v 0 0
               (f is the low digit of e e)
               REPLY 0 0
```

Limit 84: FAULT with an eviction and DISK answering a wrong reply. FAULT with eviction
and success is 74, with a free frame 53; FREE with four pages present is 77; BACK 14. The
frame head's limit is 10 (FRAME and eight digits, then the choice). FREE trusts the page
table: if a wrong digit elsewhere left a stale entry, FREE can release a frame that now
belongs to another process. Checking owners before releasing is not done (an open issue).

### Cache manager (decision): `EVICT h e0…e7` → frame. See Decisions.

It decides which page of the page cache (the frames) to take back when memory is full.
Only pages backed by a disk block may be taken back; a page of zeros that a program has
written to is never taken back (there is no swap). Read-ahead: not done today.

### Driver (procedure), space 6

Row 0 of table 0 is the console: field 0 the data byte, field 1 the doorbell. When 01 is
stored in the doorbell, the console (fixed layer) writes the data byte as output of the
current process and sets the doorbell back to 00.

```
PUT c c        STORE 0 0 0 c c    STORE 0 0 1 0 1    REPLY 0 0
DISK b b f     COPY 9 b b 8 0 f   REPLY 0 0
```

### Filesystem (procedure), space 5: version 0, unchanged

`OPEN p n n`, `READ p d`, `CLOSE p d` exactly as in `ref/fs.jl`, on its own space. The
gene of 30 November (`results/m1/fs-D64-L3-H4-s1.gene`) serves it.

## The fixed layer (`ref/os/kernel.jl`)

Not learned; it enforces and never decides.

**The processor.** Eight processes; each has a context: pc (0…63), an accumulator, a fail
flag F. A process sees 64 bytes of virtual memory, four pages of sixteen. A virtual address
goes through the page table (memory space `0 p v`): `1 f` gives frame f, anything else is a
page fault (trap 7 with the page). An instruction is two bytes, opcode and argument, at an
even pc; fetching it can fault too. After a fault is served, the instruction runs again.

| Opcode | Instruction | |
|---|---|---|
| 0 | `SYS n` | trap n (0…6, see the dispatcher's table) with the accumulator as argument |
| 1 | `LDI v` | acc ← v |
| 2 | `LD a` | acc ← mem[a] |
| 3 | `ST a` | mem[a] ← acc |
| 4 | `ADD a` | acc ← acc + mem[a] (mod 256) |
| 5 | `ADDI v` | acc ← acc + v (mod 256) |
| 6 | `JMP a` | pc ← a |
| 7 | `JF a` | if F: pc ← a |
| 8 | `JNZ a` | if acc ≠ 0: pc ← a |
| other | | an illegal instruction: the process exits with code ff |

**Read-only pages.** A page backed by a disk block (memory space `1 p v` ≠ 00) holds
code or constants and is read-only: after a successful page walk, `ST` to it is an
illegal instruction. So a page the cache manager takes back never holds a write that
would be lost. Pages of zeros (block 00) are writable and never taken back.

**Trap entry.** A trap is `TRAP c`, sent to the dispatcher; the request is then built from
the service it chose and the trapping process (pid p, accumulator a = `a1 a0`, page v):

| Service | Request | Afterwards |
|---|---|---|
| EXIT | `EXIT p a1 a0` | the process is gone; PICK |
| SPAWN | `SPAWN a0` | acc ← the reply (the child's pid); the child's context is set to pc 0, acc 0, F 0 |
| OPEN | `OPEN p a1 a0` | reply → acc, F ← 0; FAIL → F ← 1 |
| READ | `READ p a0` | likewise |
| CLOSE | `CLOSE p a0` | likewise |
| PUT | `PUT a1 a0` | likewise; the console writes the byte as the process's output |
| FAULT | `FAULT p v` (v: the faulting page; page 0 if the trap was not a page fault) | the instruction runs again; FAIL → the fixed layer sends `EXIT p f f` (the process is killed). FAULT is only sent for a page that is not present: if it is present, a syscall gets F ← 1, a timer goes on to PICK, a page fault retries |
| PICK | `PICK` + presented digits | the chosen process runs for `slice` instructions |

Syscalls other than exit and yield return to the same process, which continues its slice.
A timer trap (8) comes when the slice is used up. Further details the contract left open (illegal
addresses and SYS numbers, what counts against the step budget, failed SPAWN replies, a
model's shorter context) are listed at the top of `ref/os/kernel.jl`.

**Boot.** The fixed layer writes the boot image (`ref/os/workload.jl`): the disk, the
loader's program table, the filesystem's tables; everything else is zero, except the
scheduler's cell 000 = 07 (so the first pick starts at pid 0). It sends `SPAWN 0` to the
process manager (program 0 is init), then PICK. The run ends when PICK finds no ready
process, or after a budget of steps.

## Running and measuring

**Two runs of the same workload.** The reference run: every agent is its reference. The
model run: every agent is its trained model (decisions masked to the legal options),
nothing corrected. The processes' results (each one's console output and exit code) are
compared between the two.

**The shadow.** In the model run, every request any agent serves, at any depth, is also
given to the reference agent on a copy of the machine as it was just before, with each of
its SENDs answered by the answer the model's run got for the same SEND at the same point.
The request is *served exactly* when the reference writes the same transcript, token for
token. (Because an agent's tokens include every address and value it reads and writes,
the same transcript means the same effect on memory.) Per agent the smoke test reports:
requests served, the share served exactly, faults, and the first request where it
differed.

The shadow replays an answer only at the same token position and for the same presented
request; when they differ, or the reference throws, the request's outcome is counted as
unknown. Decisions the fixed layer answered itself (no legal option) are reported apart
from the model's own choices, and among those the ones with more than one legal option.

**Workloads.** `workload(seed)` in `ref/os/workload.jl`: seed 0 is the canonical workload
(init, a greeting, cat, a sum over pages of zeros, a yielder); other seeds vary spawn
order, disk layout, files and yields. The canonical run writes `build/m2/boot.img` and
`build/m2/smoke.trace` (every request, instruction attempt and timer), which the assembly
version must reproduce token for token (`make os-smoke-host-test os-boot-test`).

**Models.** A procedure model writes greedy tokens through `run!`; a decision model writes
through `choose`, masked to the legal options. A model's context is its agent's limit − 1.

## Training an agent

`julia --startup-file=no -t 4 train/agent.jl agent=<name> D=… L=… steps=… batch=…`. The
agent's file registers an `Agent(name, kind, limit, serve, sample)`; `sample(rng)` returns
a transcript and its roles: random tables and a request, served by the reference, with
SENDs answered as the rest of the system could answer them (the sampler's own stub). The
budget: at most about five minutes and four threads per run, and at most two training or
QEMU jobs on the machine at once. Genes kept: `results/m2/<agent>.gene`.
