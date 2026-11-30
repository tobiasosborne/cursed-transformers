# cursed-transformers

Small experiments in which transformers do things they were probably not meant to do.

| Experiment | What it is |
|---|---|
| [tribbles](tribbles/) | The smallest coding agent that can make a copy of itself. A 2.2 kB awk program and 35 kB of whole numbers that, asked to, type out their own program from memory and copy their weights. Runs in any awk. |
| [soma](soma/) | An operating system in which every component is a transformer, on bare metal, in x86-64 assembly. So far: a 153,176-parameter transformer that serves a read-only filesystem with about one wrong request in 250,000, run by an assembly runner that boots with no operating system under it. |

The model and training code come from
[PicoGPT.jl](https://github.com/tobiasosborne/PicoGPT.jl), a transformer written from
scratch in Julia.

[HANDOFF.md](HANDOFF.md) has the current state of the work on tribbles and what comes next;
[soma/README.md](soma/README.md) has the same for soma.

Licensed under Apache 2.0, like PicoGPT.jl.
