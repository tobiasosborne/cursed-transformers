# The scheduler of the operating system: which process runs next, and for how long.
#
# Included by ref/os/OS.jl. A decision (ref/os/README.md, "Decisions"): the fixed layer
# presents `PICK c s0…s7`, where c is the last pick (cell 000 of the scheduler's space 1)
# and s_p the low digit of process p's state (process space, 0 p 0: 0 empty, 1 ready,
# 2 exited). The scheduler writes two tokens: a pid among the ready ones, and a slice 1…f.
#
#     PICK 2 1 1 2 1 0 0 0 0   3 4          (after pid 2, the next ready pid is 3; slice 4)
#
# The rule: round robin, the first ready pid after c, cyclically, so c itself comes last;
# the slice is always 4. The fixed layer keeps the choice (`remember!`: cell 000 the pid,
# 001 the slice), so the next PICK starts after it. Masking keeps any answer legal: a wrong
# pid costs fairness, never correctness.
#
# The longest transcript is PICK, nine digits, pid and slice: 12 tokens. Trained with
#     julia --startup-file=no -t 4 train/agent.jl agent=scheduler D=32 L=2 H=4 steps=2000 batch=128
# Tested in test/os-small.jl.

const SCHEDULER_LIMIT = 12                       # PICK c s0…s7 pid slice
const SLICE = 4                                  # instructions a process runs per pick

"The first p after c, cyclically (c itself last), with `ok(p)`; nothing if there is none."
next_after(c, ok) = (for k in 1:8
                         p = (c + k) % 8
                         ok(p) && return p
                     end; nothing)

"The reference: the first ready pid after the last pick, and the constant slice."
function serve_scheduler(s::Scribe)
    d = digit.(s.tokens[2:10])
    p = next_after(d[1], q -> d[2 + q] == 1)
    p === nothing && throw(ArgumentError("no process is ready: the fixed layer does not ask"))
    emit!(s, :decide => p + 1, :const => SLICE + 1)
    p << 4 | SLICE
end

"""
A process table and a last pick as the running system has them. Half the samples are the
system's own kind: pids are taken in order and never reused, so the first n rows are ready
or exited and the rest empty. The other half have every row empty, ready or exited at
random, so that the rule is learned for any table. At least one process is ready, always:
with none the fixed layer does not ask.
"""
function sample_scheduler(rng)
    memory = machine_memory()
    states = if rand(rng, Bool)
        n = rand(rng, 1:8)
        ready = rand(rng)
        [p < n ? (rand(rng) < ready ? 1 : 2) : 0 for p in 0:7]
    else
        rand(rng, 0:2, 8)
    end
    if !any(==(1), states)
        taken = findall(!=(0), states)
        states[isempty(taken) ? rand(rng, 1:8) : rand(rng, taken)] = 1
    end
    for p in 0:7
        memory[at(SPACE.process, 0x000 | p << 4)] = states[p + 1]
    end
    memory[at(SPACE.scheduler, 0x000)] = rand(rng, 0:7)
    reference!(memory, :scheduler, [PICK; present(memory, PICK) .+ 1])
end

register!(Agent(:scheduler, :decision, SCHEDULER_LIMIT, serve_scheduler, sample_scheduler))
