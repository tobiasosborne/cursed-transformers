# The loader of the operating system: EXEC, which tells the memory manager where each page
# of a new process lives on disk.
#
# Included by ref/os/OS.jl; nothing here runs by itself. Tests: test/os-process.jl. Train:
#     julia --startup-file=no -t 4 train/agent.jl agent=loader
#
# Its space (7) holds the program table, written at boot: table 0, row g (program 0…f),
# fields 0…3 the disk block holding virtual page k of program g (00: a page of zeros).
#
#     EXEC p g   LOAD 0 g 0 ← b b   SEND BACK p 0 b b ← 0 0
#                LOAD 0 g 1 ← b b   SEND BACK p 1 b b ← 0 0
#                LOAD 0 g 2 ← b b   SEND BACK p 2 b b ← 0 0
#                LOAD 0 g 3 ← b b   SEND BACK p 3 b b ← 0 0    REPLY 0 0
#
# Nothing is read from disk here: pages come in when they are first touched (FAULT).
#
# An answer is a success only if it is exactly 0 0. When a BACK answers anything else (FAIL:
# the memory manager faulted; or another byte), EXEC writes FAIL at once, after the answer.
# The sampler shows this rarely.
#
# The longest transcript: 3 (request) + 4·(6 LOAD + 8 SEND and answer) + 3 (REPLY) = 62.
# One failing at page k (0…3) is 3 + k·14 + 6 (LOAD) + 8 (SEND and answer; 7 if the answer
# is FAIL) + 1 (FAIL), at most 3 + 42 + 15 = 60.

const LOADER_LIMIT = 62
const LOADER_PAGES = 4

function loader_exec!(s::Scribe, p, g)
    for v in 0:LOADER_PAGES-1
        page = v == 0 ? :const : :count
        b = load!(s, g << 4 | v, (:const, :copy, page))
        # the page digit copies the one just written in the LOAD
        ok = send!(s, BACK, [p, v, b >> 4, b & 15]) == 0
        # the path not taken: on 00, FAIL; on anything else, the next LOAD (or the REPLY
        # after the last page)
        ok ? branch!(s, FAIL) : branch!(s, v == LOADER_PAGES - 1 ? REPLY : LOAD)
        ok || return fail!(s)
    end
    reply!(s, 0, (:const, :const))
end

function serve_loader(s::Scribe)
    what, d = s.tokens[1], digit.(s.tokens[2:end])
    what == EXEC || throw(ArgumentError("the loader does not serve $(WORDS[what])"))
    loader_exec!(s, d[1], d[2])
end

"""
    loader_random_table!(rng, memory)

A random program table in the loader's space of `memory`: for each program 0…f and page
0…3, 00 (a page of zeros) one time in three, else a random block 01…ff.
"""
function loader_random_table!(rng, memory)
    for g in 0:15, v in 0:LOADER_PAGES-1
        memory[at(SPACE.loader, g << 4 | v)] = rand(rng) < 1 / 3 ? 0 : rand(rng, 1:255)
    end
    memory
end

"""
    transcript, roles = sample_loader(rng)

A random program table and `EXEC p g` (pid 0…7, program 0…f), served by the reference,
with each BACK answered 00; FAIL one time in eighty and another byte (`wrong_reply`,
ref/os/process.jl) one time in thirty, so about one request in six fails. Other replies
come more often than FAIL because they are harder: a model trained on one in a hundred and
twenty read 3 0 as 0 0 at the last page.
"""
function sample_loader(rng)
    memory = loader_random_table!(rng, machine_memory())
    request = [EXEC; hex(rand(rng, 0:7), 1); hex(rand(rng, 0:15), 1)]
    post = r -> (u = rand(rng); u < 1 / 80 ? [FAIL] : u < 1 / 80 + 1 / 30 ? wrong_reply(rng) : hex(0, 2))
    reference!(memory, :loader, request; post)
end

register!(Agent(:loader, :procedure, LOADER_LIMIT, serve_loader, sample_loader))
