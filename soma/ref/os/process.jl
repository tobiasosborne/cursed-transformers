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
#                (FAIL after the answer if EXEC answers anything but 0 0)
#     EXIT p c c STORE 0 p 0 0 2    STORE 0 p 2 c c    SEND FREE p ← 0 0    REPLY 0 0
#                (FAIL after the answer if FREE answers anything but 0 0)
#
# An answer is a success only if it is exactly 0 0; FAIL, or any other byte, is a failure.
# When EXEC fails (the loader faulted), SPAWN writes FAIL at once and the row stays empty
# (its state was not yet stored; only the program field holds a stale byte). When FREE
# fails, EXIT writes FAIL, but the row keeps the state 02 and the exit code it stored: the
# process is gone either way, and the sender learns that its frames may not have been freed.
# The sampler shows both failures, rarely.
#
# The longest transcript: SPAWN finding the last row free,
#     2 (request) + 8·6 (LOADs) + 6 (STORE) + 6 (SEND and answer) + 6 (STORE) + 3 (REPLY) = 71.
# EXIT is 4 + 6 + 6 + 5 + 3 = 24 tokens when FREE answers 0 0; 4 + 6 + 6 + 5 + 1 = 22 when
# it answers another byte; 4 + 6 + 6 + 4 + 1 = 21 when it answers FAIL.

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
        ok = send!(s, EXEC, [p, g]) == 0
        branch!(s, ok ? FAIL : STORE)               # the path not taken
        ok || return fail!(s)
        store!(s, process_cell(p, 0), 1, (:const, :copy, :const), (:const, :const))
        return reply!(s, p, (:const, :copy))
    end
    fail!(s)                                        # all eight rows are taken
end

function process_exit!(s::Scribe, p, code)
    store!(s, process_cell(p, 0), 2, (:const, :copy, :const), (:const, :const))
    store!(s, process_cell(p, 2), code, (:const, :copy, :const), (:copy, :copy))
    ok = send!(s, FREE, [p]) == 0
    branch!(s, ok ? FAIL : REPLY)                   # the path not taken
    ok || return fail!(s)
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

"""
    process_boot_table!(rng, memory) -> rows taken

A process table as boot leaves it: rows 0…k−1 ready (init in row 0 and the children it
has spawned so far), the rest empty, k in 0…3 (0, the empty table, one time in two).
"""
function process_boot_table!(rng, memory)
    k = rand(rng) < 0.5 ? 0 : rand(rng, 1:3)
    for p in 0:k-1
        memory[at(SPACE.process, process_cell(p, 0))] = 1
        memory[at(SPACE.process, process_cell(p, 1))] = p == 0 ? 0 : rand(rng, 0:15)
    end
    [p < k for p in 0:PROCESS_ROWS-1]
end

"An exit code: mostly small, sometimes ff (an illegal instruction or a killed process), sometimes any byte."
process_exit_code(rng) = (u = rand(rng); u < 0.5 ? rand(rng, 0:15) : u < 0.7 ? 0xff : rand(rng, 0:255))

"""
A reply other than 0 0, as a faulty agent might write: one of 0 d, d 0 and any other byte
(d ≠ 0), equally often, so that both digits of an answer must be read.
"""
function wrong_reply(rng)
    u = rand(rng)
    hex(u < 1 / 3 ? rand(rng, 1:15) : u < 2 / 3 ? rand(rng, 1:15) << 4 : rand(rng, 1:255), 2)
end

"""
    process_stub(rng; fail = 0.05, wrong = 0.1)

Answers a SEND as the rest of the system would: 00 for EXEC and FREE (and BACK). With
probability `fail` the answer is FAIL instead, as when the agent sent to has faulted, and
with probability `wrong` another reply (`wrong_reply`). Other replies come more often than
FAIL because they are harder: a model trained on 3 in 100 read 0 1 or 3 0 as 0 0.
"""
process_stub(rng; fail = 0.05, wrong = 0.1) =
    r -> (u = rand(rng); u < fail ? [FAIL] : u < fail + wrong ? wrong_reply(rng) : hex(0, 2))

"""
    transcript, roles = sample_process(rng)

A random process table and a request, served by the reference. One sample in eight is
boot: a table from `process_boot_table!` and SPAWN (of program 0, init, on the empty
table). Otherwise half SPAWN of a random program (on a full table, so that it fails, about one
time in eleven: 1/9 of the tables filled in order, 0.6⁸ of the scattered ones), half EXIT (mostly of a taken row, with a random exit code). Each SEND is answered
00, FAIL one time in twenty, another byte one time in ten (`process_stub`).
"""
function sample_process(rng)
    memory = machine_memory()
    if rand(rng) < 1 / 8
        taken = process_boot_table!(rng, memory)
        request = [SPAWN; hex(taken[1] ? rand(rng, 0:15) : 0, 1)]
    else
        taken = process_random_table!(rng, memory)
        request = if rand(rng) < 0.5
            [SPAWN; hex(rand(rng, 0:15), 1)]
        else
            rows = findall(taken) .- 1
            p = !isempty(rows) && rand(rng) < 0.8 ? rand(rng, rows) : rand(rng, 0:PROCESS_ROWS-1)
            [EXIT; hex(p, 1); hex(process_exit_code(rng), 2)]
        end
    end
    reference!(memory, :process, request; post = process_stub(rng))
end

register!(Agent(:process, :procedure, PROCESS_LIMIT, serve_process, sample_process))
