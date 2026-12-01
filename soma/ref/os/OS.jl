"""
    OS

The operating system soma written the ordinary way, on the host: every agent of the design
(README, "The design agreed so far") as plain code, the fixed layer around them, and the
contract they keep (ref/os/README.md). The reference is what each agent's model is trained
to imitate, and the shadow the models' work is compared with.

    using: include("ref/os/OS.jl"); using .OS

    core.jl         tokens, spaces, services, the runner, the scribe, the registry
    filesystem.jl   the filesystem agent of version 0 (ref/fs.jl), unchanged, registered
    dispatcher.jl   trap → service                         (decision)
    scheduler.jl    the next process and its time slice    (decision)
    process.jl      the process table: SPAWN, EXIT         (procedure)
    memory.jl       page tables: FAULT, BACK, FREE         (procedure) and its head FRAME (decision)
    cache.jl        which frame to take back               (decision)
    driver.jl       the console and the disk: PUT, DISK    (procedure)
    loader.jl       a program into a process: EXEC        (procedure)
    kernel.jl       the fixed layer: processor, devices, trap entry, context switch, the loop
    workload.jl     the boot image: programs on disk, files, the processes to run
"""
module OS

include(joinpath(dirname(@__DIR__), "Reference.jl"))

include("core.jl")
for file in ("filesystem.jl", "dispatcher.jl", "scheduler.jl", "process.jl", "memory.jl",
             "cache.jl", "driver.jl", "loader.jl", "kernel.jl", "workload.jl")
    isfile(joinpath(@__DIR__, file)) && include(file)
end

export COPY, SEND, TRAP, PICK, SPAWN, EXIT, EXEC, FAULT, BACK, FREE, FRAME, EVICT, DISK, PUT,
       VOCABULARY, WORDS, PAGE, SPACE, SPACES, SERVICES, MAY_SEND, MAY_COPY, TRAP_SERVICES,
       machine_memory, at, present, legal, remember!, answer, run!, choose, Scribe, branch!,
       emit!, load!, store!, copy!, send!, reply!, fail!, transcript, Agent, AGENTS, register!,
       reference!, batch, spell, digit, next_after, masked_argmax

end
