# The process manager of the operating system: SPAWN and EXIT on the process table.
#
# Included by ref/os/OS.jl; nothing here runs by itself. Tests: test/os-process.jl. Train:
#     julia --startup-file=no -t 4 train/agent.jl agent=process
#
# Its space (2) holds the process table: table 0, row p (pid 0…7), field 0 the state
# (00 empty, 01 ready, 02 exited), field 1 the program (0g), field 2 the exit code. A row
# once taken stays taken: pids are not reused, so the rows fill from 0 upward.
#
#     SPAWN g    LOAD 0 0 0 ← s s   (… the next row while s s ≠ 00, rows 0…7)
#                STORE 0 p 1 0 g    SEND EXEC p g ← 0 0    STORE 0 p 0 0 1    REPLY 0 p
#                (FAIL if all eight rows are taken)
#     EXIT p c c STORE 0 p 0 0 2    STORE 0 p 2 c c    SEND FREE p ← 0 0    REPLY 0 0
#
# Beyond the contract (ref/os/README.md says nothing on it): when EXEC answers FAIL (the
# loader faulted), SPAWN writes FAIL at once and the row stays empty (its state was not yet
# stored; only the program field holds a stale byte). When FREE answers FAIL, EXIT replies
# 00 all the same: the process is gone either way. The sampler shows both, rarely.
#
# The longest transcript: SPAWN finding the last row free,
#     2 (request) + 8·6 (LOADs) + 6 (STORE) + 6 (SEND and answer) + 6 (STORE) + 3 (REPLY) = 71.
# EXIT is always 4 + 6 + 6 + 5 + 3 = 24.

const PROCESS_LIMIT = 71
const PROCESS_ROWS = 8

process_cell(p, field) = p << 4 | field             # table 0, row p, field

function process_spawn!(s::Scribe, g)
    for p in 0:PROCESS_ROWS-1
        free = load!(s, process_cell(p, 0), (:const, p == 0 ? :const : :count, :const)) == 0
        # the path not taken: for a free row, the next LOAD (or FAIL after the last row);
        # for a taken row, the STORE
        free ? branch!(s, p == PROCESS_ROWS - 1 ? FAIL : LOAD) : branch!(s, STORE)
        free || continue
        store!(s, process_cell(p, 1), g, (:const, :copy, :const), (:const, :copy))
        a = send!(s, EXEC, [p, g])
        branch!(s, a == :fail ? STORE : FAIL)
        a == :fail && return fail!(s)
        store!(s, process_cell(p, 0), 1, (:const, :copy, :const), (:const, :const))
        return reply!(s, p, (:const, :copy))
    end
    fail!(s)                                        # all eight rows are taken
end

function process_exit!(s::Scribe, p, code)
    store!(s, process_cell(p, 0), 2, (:const, :copy, :const), (:const, :const))
    store!(s, process_cell(p, 2), code, (:const, :copy, :const), (:copy, :copy))
    send!(s, FREE, [p])                             # the answer does not matter
    reply!(s, 0, (:const, :const))
end

function serve_process(s::Scribe)
    what, d = s.tokens[1], digit.(s.tokens[2:end])
    what == SPAWN && return process_spawn!(s, d[1])
    what == EXIT && return process_exit!(s, d[1], d[2] << 4 | d[3])
    throw(ArgumentError("the process manager does not serve $(WORDS[what])"))
end

"""
    process_random_table!(rng, memory) -> rows taken

A process table as the running system leaves it, in the process manager's space of
`memory`: rows 0…k−1 taken (ready or exited, with a program and, if exited, an exit code),
the rest empty, k uniform in 0…8. One table in five instead has its empty rows anywhere
(never seen in the running system, where pids are not reused), so that the model learns
the search for a free row rather than counting.
"""
function process_random_table!(rng, memory)
    k = rand(rng, 0:PROCESS_ROWS)
    taken = rand(rng) < 0.2 ? [rand(rng) < 0.6 for _ in 1:PROCESS_ROWS] : [p < k for p in 0:PROCESS_ROWS-1]
    for p in 0:PROCESS_ROWS-1
        taken[p + 1] || continue
        exited = rand(rng) < 0.4
        memory[at(SPACE.process, process_cell(p, 0))] = exited ? 2 : 1
        memory[at(SPACE.process, process_cell(p, 1))] = rand(rng, 0:15)
        exited && (memory[at(SPACE.process, process_cell(p, 2))] = process_exit_code(rng))
    end
    taken
end

"An exit code: mostly small, sometimes ff (an illegal instruction or a killed process), sometimes any byte."
process_exit_code(rng) = (u = rand(rng); u < 0.5 ? rand(rng, 0:15) : u < 0.7 ? 0xff : rand(rng, 0:255))

"""
    process_stub(rng; fail = 0.05)

Answers a SEND as the rest of the system would: 00 for EXEC and FREE (and BACK). With
probability `fail` the answer is FAIL instead, as when the agent sent to has faulted.
"""
process_stub(rng; fail = 0.05) = r -> rand(rng) < fail ? [FAIL] : hex(0, 2)

"""
    transcript, roles = sample_process(rng)

A random process table and a request, served by the reference. Half SPAWN (a random
program; FAIL when the table is full, one table in nine), half EXIT (mostly of a taken
row, with a random exit code).
"""
function sample_process(rng)
    memory = machine_memory()
    taken = process_random_table!(rng, memory)
    request = if rand(rng) < 0.5
        [SPAWN; hex(rand(rng, 0:15), 1)]
    else
        rows = findall(taken) .- 1
        p = !isempty(rows) && rand(rng) < 0.8 ? rand(rng, rows) : rand(rng, 0:PROCESS_ROWS-1)
        [EXIT; hex(p, 1); hex(process_exit_code(rng), 2)]
    end
    reference!(memory, :process, request; post = process_stub(rng))
end

register!(Agent(:process, :procedure, PROCESS_LIMIT, serve_process, sample_process))
