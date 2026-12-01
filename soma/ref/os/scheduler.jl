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
# 001 the slice), so the next PICK starts after it. Masking keeps any answer legal, so a
# choice cannot corrupt a table; it can still change results: the order of picks decides
# how far each process gets, and a slice of 1 spends a timer trap on every instruction, so
# the step budget can run out before the work is done.
#
# The longest transcript is PICK, nine digits, pid and slice: 12 tokens. Trained with
#     julia --startup-file=no -t 4 train/agent.jl agent=scheduler D=32 L=2 H=4 steps=2000 batch=128
# Tested in test/os-small.jl.

const SCHEDULER_LIMIT = 12                       # PICK c s0…s7 pid slice
const SLICE = 4                                  # instructions a process runs per pick

"The reference: the first ready pid after the last pick, and the constant slice."
function serve_scheduler(s::Scribe)
    d = digit.(s.tokens[2:10])
    p = next_after(d[1], q -> d[2 + q] == 1)
    p === nothing && throw(ArgumentError("no process is ready: the fixed layer does not ask"))
    emit!(s, :decide => p + 1, :const => SLICE + 1)
    p << 4 | SLICE
end

"""
A process table and a last pick, three samples in four as the running system presents them
(*history*), the fourth drawn broadly (*broad*). At least one process is ready, always:
with none the fixed layer does not ask.

History: the system from boot (pid 0 ready, last pick 7), advanced by 0…24 picks. Each pick
takes a ready pid, by the rule four times in five and any ready pid otherwise (as a model
might); the picked process may spawn children (pids taken in order, never reused), then
exits or yields. So the last pick is a ready or exited process, or 7 with row 7 empty at
the first pick only.

Broad: half the system's kind of table (the first n rows ready or exited, the rest empty),
half every row empty, ready or exited at random; the last pick any pid, so that the rule
is learned for any table.
"""
function sample_scheduler(rng)
    states, c = rand(rng) < 0.75 ? scheduler_history(rng) : scheduler_broad(rng)
    memory = machine_memory()
    for p in 0:7
        memory[at(SPACE.process, 0x000 | p << 4)] = states[p + 1]
    end
    memory[at(SPACE.scheduler, 0x000)] = c
    reference!(memory, :scheduler, [PICK; present(memory, PICK) .+ 1])
end

"States 0…7 and the last pick, as the system has them after a random number of picks."
function scheduler_history(rng)
    while true
        states, c, taken = [1; zeros(Int, 7)], 7, 1
        for _ in 1:rand(rng, 0:24)
            ready = [p for p in 0:7 if states[p + 1] == 1]
            isempty(ready) && break
            c = rand(rng) < 0.8 ? next_after(c, q -> states[q + 1] == 1) : rand(rng, ready)
            for _ in 1:rand(rng, (0, 0, 0, 1, 1, 2))
                taken < 8 && (states[taken + 1] = 1; taken += 1)
            end
            rand(rng) < 0.3 && (states[c + 1] = 2)
        end
        any(==(1), states) && return states, c
    end
end

"States and a last pick drawn without history."
function scheduler_broad(rng)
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
    states, rand(rng, 0:7)
end

register!(Agent(:scheduler, :decision, SCHEDULER_LIMIT, serve_scheduler, sample_scheduler))
