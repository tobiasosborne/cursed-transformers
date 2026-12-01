# Tests of two reference agents of the operating system: the process manager (SPAWN, EXIT;
# ref/os/process.jl) and the loader (EXEC; ref/os/loader.jl).
#
#     julia --startup-file=no test/os-process.jl
#
# What is checked: the reference does what the agent means (a table of processes kept
# without any layout; the BACKs the loader must send); an answer other than exactly 0 0
# (FAIL or another byte) fails the request; replaying the reference's tokens through the
# runner (`run!`) gives the same transcript, outcome and memory; literal transcripts of
# every path, token for token, with the :decide tokens where the paths part; the longest
# transcript is the agent's limit; every SEND is one the agent may make; roles are named;
# the samplers show every case, the boot among them.
# Not checked here: the trained models (train/agent.jl measures them).

include(joinpath(dirname(@__DIR__), "ref", "os", "OS.jl"))
using .OS, Random, Test
using .OS.Reference: Transcript, hex, LOAD, STORE, REPLY, FAIL

rng = Xoshiro(1)
ROLES = (:op, :const, :copy, :count, :carry, :decide)

"""
A post that records what was sent and answers 00, or `bad` (FAIL, or another reply) for
the sends numbered in `failing`.
"""
function recorder(failing = Int[], bad = [FAIL])
    sent = Vector{Vector{Int}}()
    post = r -> (push!(sent, copy(r)); length(sent) in failing ? bad : hex(0, 2))
    sent, post
end

"An answer that is not 0 0: FAIL half the time, else another reply."
bad_answer(rng) = rand(rng) < 0.5 ? [FAIL] : OS.wrong_reply(rng)

"A request for the process manager: SPAWN g or EXIT p c c."
process_request(rng) = rand(rng) < 0.5 ? [SPAWN; hex(rand(rng, 0:15), 1)] :
                       [EXIT; hex(rand(rng, 0:7), 1); hex(rand(rng, 0:255), 2)]

cell(memory, p, f) = memory[at(SPACE.process, p << 4 | f)]

@testset "the process manager means a table of processes" begin
    # A process, without layout: (state, program, exit code); state :empty, :ready, :exited.
    for _ in 1:300
        memory = machine_memory()
        world = Any[(:empty, 0, 0) for _ in 0:7]
        for _ in 1:30
            r = process_request(rng)
            failing = rand(rng) < 0.1 ? [1] : Int[]
            sent, post = recorder(failing, bad_answer(rng))
            tr, roles = reference!(memory, :process, r; post)
            if r[1] == SPAWN
                g = digit(r[2])
                i = findfirst(w -> first(w) == :empty, world)
                if i === nothing
                    @test tr.outcome == :fail
                    @test isempty(sent)
                elseif !isempty(failing)                    # EXEC answered FAIL or another byte
                    @test tr.outcome == :fail
                    @test sent == [[EXEC; hex(i - 1, 1); hex(g, 1)]]
                else
                    @test tr.outcome == i - 1
                    @test sent == [[EXEC; hex(i - 1, 1); hex(g, 1)]]
                    world[i] = (:ready, g, 0)
                end
            else
                p, c = digit(r[2]), digit(r[3]) << 4 | digit(r[4])
                @test tr.outcome == (isempty(failing) ? 0 : :fail)    # the row exits either way
                @test sent == [[FREE; hex(p, 1)]]
                # a row exited without being spawned has no program (its field may be stale)
                world[p + 1] = (:exited, first(world[p + 1]) == :empty ? nothing : world[p + 1][2], c)
            end
            for p in 0:7
                state, program, code = world[p + 1]
                @test cell(memory, p, 0) == (state == :empty ? 0 : state == :ready ? 1 : 2)
                state == :empty || program === nothing || @test cell(memory, p, 1) == program
                state == :exited && @test cell(memory, p, 2) == code
            end
        end
    end
end

@testset "SPAWN after EXIT does not reuse a pid" begin
    memory = machine_memory()
    _, post = recorder()
    spawn(g) = first(reference!(memory, :process, [SPAWN; hex(g, 1)]; post)).outcome
    @test [spawn(g) for g in (0, 3, 5)] == [0, 1, 2]
    @test first(reference!(memory, :process, [EXIT; hex(1, 1); hex(0x2a, 2)]; post)).outcome == 0
    @test [spawn(g) for g in 1:6] == [3, 4, 5, 6, 7, :fail]
end

@testset "the loader sends BACK for pages 0…3 with the table's blocks" begin
    for _ in 1:2000
        memory = OS.loader_random_table!(rng, machine_memory())
        before = copy(memory)
        p, g = rand(rng, 0:7), rand(rng, 0:15)
        failing = rand(rng) < 0.2 ? [rand(rng, 1:4)] : Int[]
        sent, post = recorder(failing, bad_answer(rng))
        tr, _ = reference!(memory, :loader, [EXEC; hex(p, 1); hex(g, 1)]; post)
        n = isempty(failing) ? 4 : failing[1]
        @test sent == [[BACK; hex(p, 1); hex(v, 1); hex(before[at(SPACE.loader, g << 4 | v)], 2)] for v in 0:n-1]
        @test tr.outcome == (isempty(failing) ? 0 : :fail)
        @test memory == before                          # the loader writes nothing
    end
end

"Replay a transcript: the agent's next token, read from the transcript itself."
replay(tr) = tokens -> tr.tokens[length(tokens) + 1]

"A random table and request for each agent: (memory, request)."
function setup(rng, name)
    memory = machine_memory()
    if name == :process
        OS.process_random_table!(rng, memory)
        memory, process_request(rng)
    else
        OS.loader_random_table!(rng, memory)
        memory, [EXEC; hex(rand(rng, 0:7), 1); hex(rand(rng, 0:15), 1)]
    end
end

@testset "the runner carries out what the reference wrote: $name" for name in (:process, :loader)
    limit = AGENTS[name].limit
    longest = 0
    for _ in 1:3000
        memory, r = setup(rng, name)
        before = copy(memory)
        failing = rand(rng) < 0.1 ? [rand(rng, 1:4)] : Int[]
        bad = bad_answer(rng)
        sent, post = recorder(failing, bad)
        tr, roles = reference!(memory, name, r; post)
        answers = [k in failing ? bad : hex(0, 2) for k in eachindex(sent)]
        k = 0
        again = run!(replay(tr), before, name, r; post = q -> (k += 1; @test q == sent[k]; answers[k]), limit)
        @test again.tokens == tr.tokens
        @test again.emitted == tr.emitted
        @test again.outcome == tr.outcome
        @test before == memory
        @test k == length(sent)
        @test length(roles) == length(tr.tokens)
        @test all(roles[t] in ROLES for t in eachindex(roles) if tr.emitted[t])
        @test all(roles[t] == :machine for t in eachindex(roles) if !tr.emitted[t])
        longest = max(longest, length(tr.tokens))
    end
    @test longest ≤ limit
end

"""
The case a sample shows: (request word, what happened). SPAWN: :ok, :full (FAIL before any
SEND), :fail_answer or :other_answer (EXEC answered FAIL or another byte). EXIT: :ok,
:fail_answer, :other_answer (from FREE). EXEC: :ok, :fail_answer, :other_answer (a BACK).
"""
function case(tr)
    tr.outcome == :fail || return (tr.tokens[1], :ok)
    sends = findall(t -> tr.tokens[t] == SEND && tr.emitted[t], eachindex(tr.tokens))
    isempty(sends) && return (tr.tokens[1], :full)
    (tr.tokens[1], tr.tokens[end - 1] == FAIL ? :fail_answer : :other_answer)
end

"Boot: init's SPAWN 0 on the empty table, served."
isboot(tr) = tr.tokens[1:8] == [SPAWN; hex(0, 1); LOAD; hex(0, 3); hex(0, 2)] && tr.outcome == 0

@testset "the samplers: lengths, roles, sends ($name)" for name in (:process, :loader)
    limit = AGENTS[name].limit
    cases = Dict{Any, Int}()
    boots = 0
    n = 5000
    for _ in 1:n
        tr, roles = AGENTS[name].sample(rng)
        @test length(tr.tokens) ≤ limit
        @test length(roles) == length(tr.tokens)
        for t in findall(==(SEND), tr.tokens)
            tr.emitted[t] && @test tr.tokens[t + 1] in MAY_SEND[name]
        end
        cases[case(tr)] = get(cases, case(tr), 0) + 1
        boots += isboot(tr)
    end
    # every case is shown, each at least 30 times in 5000 samples
    expected = name == :process ?
        [(SPAWN, :ok), (SPAWN, :full), (SPAWN, :fail_answer), (SPAWN, :other_answer),
         (EXIT, :ok), (EXIT, :fail_answer), (EXIT, :other_answer)] :
        [(EXEC, :ok), (EXEC, :fail_answer), (EXEC, :other_answer)]
    for c in expected
        @test get(cases, c, 0) ≥ 30
    end
    @test issubset(keys(cases), expected)
    name == :process && @test boots ≥ 200        # boot, SPAWN 0 on the empty table served: about 1 in 16
    println(name, ": ", sort!([(WORDS[w], c, k) for ((w, c), k) in cases]), name == :process ? "; boot $boots of $n" : "")
end

"""
    check(tr, roles, expected, decides)

The transcript is `expected` word for word, and its :decide tokens are exactly at the
positions `decides`.
"""
function check(tr, roles, expected, decides)
    @test split(spell(tr)) == split(expected)
    @test findall(==(:decide), roles) == decides
end

"A process table with rows 0…k−1 taken (ready, or exited for odd rows)."
function table(k)
    memory = machine_memory()
    for p in 0:k-1
        memory[at(SPACE.process, p << 4)] = isodd(p) ? 2 : 1
    end
    memory
end

@testset "literal transcripts: SPAWN" begin
    _, post = recorder()
    tr, roles = reference!(table(0), :process, [SPAWN; hex(9, 1)]; post)
    check(tr, roles, "SPAWN 9 LOAD 0 0 0 ← 0 0 STORE 0 0 1 0 9 SEND EXEC 0 9 ← 0 0 STORE 0 0 0 0 1 REPLY 0 0",
          [9, 21])
    @test tr.outcome == 0
    memory = table(2)
    tr, roles = reference!(memory, :process, [SPAWN; hex(0xc, 1)]; post)
    check(tr, roles, "SPAWN c LOAD 0 0 0 ← 0 1 LOAD 0 1 0 ← 0 2 LOAD 0 2 0 ← 0 0 STORE 0 2 1 0 c " *
                     "SEND EXEC 2 c ← 0 0 STORE 0 2 0 0 1 REPLY 0 2", [9, 15, 21, 33])
    @test tr.outcome == 2
    @test memory[at(SPACE.process, 0x20)] == 1 && memory[at(SPACE.process, 0x21)] == 0xc
    tr, roles = reference!(table(8), :process, [SPAWN; hex(1, 1)]; post)
    check(tr, roles, "SPAWN 1" * prod(" LOAD 0 $p 0 ← 0 $(isodd(p) ? 2 : 1)" for p in 0:7) * " FAIL",
          [9, 15, 21, 27, 33, 39, 45, 51])
    @test tr.outcome == :fail
    # EXEC answers FAIL, or another byte: FAIL after the answer, the row's state stays 00
    for (answer, words) in (([FAIL], "FAIL"), (hex(0x01, 2), "0 1"), (hex(0x10, 2), "1 0"))
        memory = table(2)
        _, bad = recorder([1], answer)
        tr, roles = reference!(memory, :process, [SPAWN; hex(4, 1)]; post = bad)
        check(tr, roles, "SPAWN 4 LOAD 0 0 0 ← 0 1 LOAD 0 1 0 ← 0 2 LOAD 0 2 0 ← 0 0 STORE 0 2 1 0 4 " *
                         "SEND EXEC 2 4 ← $words FAIL", [9, 15, 21, length(tr.tokens)])
        @test tr.outcome == :fail
        @test memory[at(SPACE.process, 0x20)] == 0
    end
end

@testset "literal transcripts: EXIT" begin
    _, post = recorder()
    memory = table(4)
    tr, roles = reference!(memory, :process, [EXIT; hex(3, 1); hex(0x2a, 2)]; post)
    check(tr, roles, "EXIT 3 2 a STORE 0 3 0 0 2 STORE 0 3 2 2 a SEND FREE 3 ← 0 0 REPLY 0 0", [22])
    @test tr.outcome == 0 && length(tr.tokens) == 24
    # FREE answers FAIL, or another byte: FAIL, but the row has exited all the same
    for (answer, words, n) in (([FAIL], "FAIL", 21), (hex(0x01, 2), "0 1", 22), (hex(0xf0, 2), "f 0", 22))
        memory = table(4)
        _, bad = recorder([1], answer)
        tr, roles = reference!(memory, :process, [EXIT; hex(2, 1); hex(0xff, 2)]; post = bad)
        check(tr, roles, "EXIT 2 f f STORE 0 2 0 0 2 STORE 0 2 2 f f SEND FREE 2 ← $words FAIL", [n])
        @test tr.outcome == :fail && length(tr.tokens) == n
        @test memory[at(SPACE.process, 0x20)] == 2 && memory[at(SPACE.process, 0x22)] == 0xff
    end
end

@testset "literal transcripts: EXEC" begin
    memory = machine_memory()
    for (v, b) in enumerate((0x00, 0x3c, 0xff, 0x07))
        memory[at(SPACE.loader, 5 << 4 | (v - 1))] = b
    end
    _, post = recorder()
    tr, roles = reference!(memory, :loader, [EXEC; hex(2, 1); hex(5, 1)]; post)
    check(tr, roles, "EXEC 2 5 LOAD 0 5 0 ← 0 0 SEND BACK 2 0 0 0 ← 0 0 LOAD 0 5 1 ← 3 c SEND BACK 2 1 3 c ← 0 0 " *
                     "LOAD 0 5 2 ← f f SEND BACK 2 2 f f ← 0 0 LOAD 0 5 3 ← 0 7 SEND BACK 2 3 0 7 ← 0 0 REPLY 0 0",
          [18, 32, 46, 60])
    @test tr.outcome == 0
    # the page digit: :const in the first LOAD, :count in the others; :copy in each BACK
    @test [roles[7 + 14v] for v in 0:3] == [:const, :count, :count, :count]
    @test [roles[13 + 14v] for v in 0:3] == fill(:copy, 4)
    # the second BACK answers FAIL; the third answers 1 0
    _, bad = recorder([2], [FAIL])
    tr, roles = reference!(memory, :loader, [EXEC; hex(2, 1); hex(5, 1)]; post = bad)
    check(tr, roles, "EXEC 2 5 LOAD 0 5 0 ← 0 0 SEND BACK 2 0 0 0 ← 0 0 LOAD 0 5 1 ← 3 c SEND BACK 2 1 3 c ← FAIL FAIL",
          [18, 31])
    @test tr.outcome == :fail
    _, bad = recorder([3], hex(0x10, 2))
    tr, roles = reference!(memory, :loader, [EXEC; hex(2, 1); hex(5, 1)]; post = bad)
    check(tr, roles, "EXEC 2 5 LOAD 0 5 0 ← 0 0 SEND BACK 2 0 0 0 ← 0 0 LOAD 0 5 1 ← 3 c SEND BACK 2 1 3 c ← 0 0 " *
                     "LOAD 0 5 2 ← f f SEND BACK 2 2 f f ← 1 0 FAIL", [18, 32, 46])
    @test tr.outcome == :fail
end

@testset "the longest transcripts" begin
    # SPAWN finding only the last row free
    memory = machine_memory()
    for p in 0:6
        memory[at(SPACE.process, p << 4)] = 1
    end
    _, post = recorder()
    tr, roles = reference!(memory, :process, [SPAWN; hex(9, 1)]; post)
    @test tr.outcome == 7
    @test length(tr.tokens) == AGENTS[:process].limit == 71
    @test count(==(:decide), roles) == 9                    # one per row compared, one for EXEC's answer
    # EXIT, FREE answering 00
    tr, _ = reference!(machine_memory(), :process, [EXIT; hex(3, 1); hex(0xff, 2)]; post)
    @test length(tr.tokens) == 24
    # EXEC, every page sent
    tr, roles = reference!(machine_memory(), :loader, [EXEC; hex(2, 1); hex(5, 1)]; post)
    @test length(tr.tokens) == AGENTS[:loader].limit == 62
    @test count(==(:decide), roles) == 4                    # one per answer checked
    println(spell(tr))
end
