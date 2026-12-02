# cursed-transformers

Small experiments in which transformers do things they were probably not meant to do.

| Experiment | What it is |
|---|---|
| [tribbles](tribbles/) | The smallest coding agent that can make a copy of itself. A 2.2 kB awk program and 35 kB of whole numbers that, asked to, type out their own program from memory and copy their weights. Runs in any awk. |
| [soma](soma/) | An operating system in which every component is a transformer, on bare metal, in x86-64 assembly. So far: nine small transformers (dispatcher, scheduler, process manager, memory manager and its frame chooser, cache manager, filesystem, driver, loader) run five user processes per workload, and served all 20,771 requests of 101 short workloads exactly as ordinary reference code does. The same system boots in QEMU with no operating system under it. The workloads are small and easy; reliability is not shown yet. |
| [femto](femto/) | A transformer made of bytes that lives in the L1 cache of one core, with a kernel in x86-64 assembly (AVX2). A cell of 16 kB says a token in 445 core cycles on a Threadripper 3970X, 9 million tokens a second on one core, against a floor of 312 cycles for its arithmetic on that core; 64 of them on 64 hardware threads say 310 million a second. Its context is a ring, so it never stops. No organelle has been trained yet: the one that exists was wired by hand. |

The model and training code come from
[PicoGPT.jl](https://github.com/tobiasosborne/PicoGPT.jl), a transformer written from
scratch in Julia.

[HANDOFF.md](HANDOFF.md) has the current state of the work on tribbles and what comes next;
[soma/README.md](soma/README.md) has the same for soma, and
[femto/README.md](femto/README.md) for femto.

Licensed under Apache 2.0, like PicoGPT.jl.
