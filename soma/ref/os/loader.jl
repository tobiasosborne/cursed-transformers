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
# Beyond the contract (ref/os/README.md says nothing on it): when a BACK answers FAIL (the
# memory manager faulted), EXEC writes FAIL at once. The sampler shows this rarely.
#
# The longest transcript: 3 (request) + 4·(6 LOAD + 8 SEND and answer) + 3 (REPLY) = 62.

const LOADER_LIMIT = 62
const LOADER_PAGES = 4

function loader_exec!(s::Scribe, p, g)
    for v in 0:LOADER_PAGES-1
        page = v == 0 ? :const : :count
        b = load!(s, g << 4 | v, (:const, :copy, page))
        a = send!(s, BACK, [p, v, b >> 4, b & 15], [:copy, page, :copy, :copy])
        # the path not taken: on FAIL, the next LOAD (or the REPLY after the last page);
        # on 00, FAIL
        a == :fail ? branch!(s, v == LOADER_PAGES - 1 ? REPLY : LOAD) : branch!(s, FAIL)
        a == :fail && return fail!(s)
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
with each BACK answered 00 (FAIL one time in eighty, so about one request in twenty fails).
"""
function sample_loader(rng)
    memory = loader_random_table!(rng, machine_memory())
    request = [EXEC; hex(rand(rng, 0:7), 1); hex(rand(rng, 0:15), 1)]
    reference!(memory, :loader, request; post = r -> rand(rng) < 1 / 80 ? [FAIL] : hex(0, 2))
end

register!(Agent(:loader, :procedure, LOADER_LIMIT, serve_loader, sample_loader))
