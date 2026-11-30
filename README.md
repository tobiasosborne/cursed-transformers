# cursed-transformers

Small experiments in which transformers do things they were probably not meant to do.

| Experiment | What it is |
|---|---|
| [tribbles](tribbles/) | The smallest coding agent that can make a copy of itself. A 2.2 kB awk program and 35 kB of whole numbers that, asked to, type out their own program from memory and copy their weights. Runs in any awk. |

The model and training code come from
[PicoGPT.jl](https://github.com/tobiasosborne/PicoGPT.jl), a transformer written from
scratch in Julia.

[HANDOFF.md](HANDOFF.md) has the current state of the work and what comes next.

Licensed under Apache 2.0, like PicoGPT.jl.
