# HANDOFF — cursed-transformers

State as of 2026-11-30, end of the first day. Read this file, then
[tribbles/README.md](tribbles/README.md) (what the project is, in plain words), then the
header comment of each file in `tribbles/`.

## TL;DR

`tribbles/` holds one experiment: the smallest coding agent that can create itself. An
agent is an awk program (the same for every agent) plus a weights file of integers. Asked
to `spawn`, it copies its weights with `cp` and types its own awk program from memory, one
`echo '…' >> file` line at a time. **This works.** The smallest agent that does it has
8,394 parameters (width 16, 4 heads, one block): a 35 kB weights file and the 2.2 kB
program. It made a byte-exact copy of itself in every world tried, as the trained model,
as its integer body in Julia, in mawk and in BusyBox awk. All tests pass.

## The rule that must not be broken

The user's containment rule: these agents are tested in an emulator only. Never pass an
agent's output to a real shell, `eval` or `run`. A child is bytes in the emulated file
system, never a process, and it is accepted by byte comparison with the parent, never by
running it. Nothing self-copying is written to the real disk. Real bash is used only by
`conform.jl`, on programs drawn from the grammar or typed by the scripted expert, inside
bubblewrap.

## What exists

| Area | Where | Status |
|---|---|---|
| Emulator | `world.jl` | Bash subset with quoted text; in-memory files; 1,000 steps per line. Agrees with real bash on 3,020 random programs, including the expert typing the whole program. |
| Tasks | `tasks.jl` | Nine kinds: eight chores and `spawn`. Scripted expert, test on the files left. The agent reads the request and the last 64 tokens (`BACK`); a line is at most 36 tokens (`LINE`). |
| Program | `tribble.awk`, `self.awk` | 91 lines, 1,001 words, 2,230 bytes. `self.awk` is generated from `tribble.awk` by `lex` in `tasks.jl` (a test checks they match). Integer arithmetic only. |
| Training | `agent.jl`, `train.jl` | Imitation on windows (`glimpse`); half of each batch is `spawn`. `follow` gives the exact probability of a faithful copy at any temperature. |
| Integer body | `body.jl` | 8-bit weights; `Reader` mirrors the awk program number for number. Header of a weights file: `D H L F W A T`, then the words, then integers. |
| Self-creation check | `spawn.jl` | Prints the table in the README. |
| Reward training | `reward.jl` | REINFORCE on the chores. Works as code; did not help (see README). |
| Weights | `weights/` | `D16_H4_L1_s1` (8,394 parameters) and `D24_H4_L1_s1` (14,818), `.w` and `.f32`. |

## Results so far

All runs: 20,000 steps of 64 sessions, learning rate 3e-3, seed 1, 4 heads.

| Shape | Parameters | Chores (250 each) | `spawn` |
|---|---|---|---|
| width 16, one block | 8,394 | all but `find` (227 of 250) | exact copy in 10 of 10 worlds, and in awk |
| width 24, one block | 14,818 | all | exact copy in 10 of 10 worlds, and in awk |
| width 32, one block | 22,778 | all | 0 wrong tokens when following the expert; not run through `spawn.jl` |
| width 16, two blocks | 11,674 | all but `find` (160 of 250) | 0 wrong tokens when following the expert; not run through `spawn.jl` |

Width 24 and width 32 with two blocks were started and stopped before they finished.

Earlier, with the 63-word vocabulary and no `spawn`: the smallest agent solving all eight
chores had 1,959 parameters; reward training lifted no agent past its plateau; training
ends either near-perfect or stuck on `find` at about 64%, and the seed decides which.
Those weights do not load any more and are not in the repository.

## Next

1. **Go smaller.** Nothing below width 16 has been tried with `spawn`. Try width 8 and 12,
   one block, several seeds each (the outcome depends on the seed). The vocabulary costs
   2 × 154 × width parameters, which is most of a small model.
2. **Fix `find` on the smallest agent** (227 of 250). More seeds, or more steps; earlier,
   40,000 steps got agents unstuck where 6,000 did not.
3. **Shrink the weights file.** It is decimal text at about 4 bytes a parameter. Ideas:
   denser encoding, fewer bits with quantisation-aware training, tying the input and
   output word tables.
4. **Shorten the program.** Every word of it has to be memorised. It was golfed once
   (1,072 → 1,001 words). The header parse and the positional code are the largest
   remaining pieces.
5. **Generations.** A child is byte-identical, so it behaves identically; a run of many
   generations at a temperature above zero would show the error threshold directly.

## Practical notes

- Train with one thread per process (`-t 1`; `train.jl` sets BLAS to one thread) and run
  several processes side by side. Threads made small models several times slower.
- A 20,000-step run takes about 55 minutes on this laptop with six running at once.
  Logs only appear when a run ends unless stdout is a terminal.
- This laptop's locale uses a decimal comma, and its BusyBox awk has no `exp`, `sqrt` or
  `sin`. Both are reasons the runtime is integer-only; keep it that way.
- Changing `tribble.awk` changes the vocabulary and the text to memorise, so every agent
  must be retrained. After a change, regenerate `self.awk` with
  `write(SELF, plain(PROGRAM))`.
- In `tribble.awk` there are no local variables. Before adding a variable, check that it
  is not live across a call to `n`, `a` or `f`.
- The work began in the PicoGPT.jl checkout, in an untracked `tribble/` directory on the
  local branch `explore/tribbles`. This repository is now the home; that copy is stale.

## soma

`soma/` is a second experiment, added on 2026-11-30 from a separate working copy
(`~/Projects/soma` on the machine Spiral, which also holds the other trained genes of 30
November under `build/m1/`). Its state, results and next steps are in
[soma/README.md](soma/README.md). Nothing above applies to it, except that it also takes
its model and training code from PicoGPT.jl (a snapshot in `soma/train/picogpt`).

**1 December 2026: the operating system of many agents, version 1** (branch
`soma-os-smoke`, not merged). Every agent of the design table exists as reference code
and as a trained model (`results/m2/`, eight genes, 4,566 to 40,646 parameters, each
trained in at most about five minutes on four threads; the filesystem keeps the gene of 30
November). The whole system runs workloads end to end with every decision made by a model
and the reference as a shadow: on 101 workloads all 20,771 requests were served exactly
and every process gave the reference's results. The same run in assembly (nine genes in
one image, booted in QEMU) agrees token for token and byte for byte. Read
`soma/ref/os/README.md` (the contract) first, then the section "The operating system,
version 1" of `soma/README.md`, which lists what this does not show and the open issues
left by review.

Practical notes for soma:

- Run everything from `soma/`. Nothing needs training: the genes are saved. The smoke test
  `julia --startup-file=no -t 4 test/smoke.jl` writes `build/m2/boot.img` and `smoke.trace`,
  which `make os-smoke-host-test os-boot-test` compare against; run it first.
- `make fault-test` now works on a fresh clone (it used to fail because nothing made
  `build/`).
- `train/agent.jl agent=<name>` trains any agent and stops itself after `minutes=5`; under
  load, Julia's start and compilation take one to three minutes on top.
- The agents' files register themselves in `OS.AGENTS`; a new agent is a new file in
  `ref/os/` added to the list in `ref/os/OS.jl`, with its transcripts in the contract.
- The agents' samplers decide what a model learns. Two lessons of the day: a sampler must
  show the states the running system reaches (boot, history of decisions), and rare
  failure answers must be frequent enough (wrong replies were misread as `0 0` until they
  were one sample in ten).
