# Tests of two reference agents of the operating system: the process manager (SPAWN, EXIT;
# ref/os/process.jl) and the loader (EXEC; ref/os/loader.jl).
#
#     julia --startup-file=no test/os-process.jl
#
# What is checked: the reference does what the agent means (a table of processes kept
# without any layout; the BACKs the loader must send); replaying the reference's tokens
# through the runner (`run!`) gives the same transcript, outcome and memory; the longest
# transcript is the agent's limit; every SEND is one the agent may make; roles are named.
# Not checked here: the trained models (train/agent.jl measures them).

include(joinpath(dirname(@__DIR__), "ref", "os", "OS.jl"))
using .OS, Random, Test
using .OS.Reference: Transcript, hex, LOAD, STORE, REPLY, FAIL

rng = Xoshiro(1)
ROLES = (:op, :const, :copy, :count, :carry, :decide)

"A post that records what was sent and answers 00, or FAIL for the sends numbered in `failing`."
function recorder(failing = Int[])
    sent = Vector{Vector{Int}}()
    post = r -> (push!(sent, copy(r)); length(sent) in failing ? [FAIL] : hex(0, 2))
    sent, post
end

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
            sent, post = recorder(failing)
            tr, roles = reference!(memory, :process, r; post)
            if r[1] == SPAWN
                g = digit(r[2])
                i = findfirst(w -> first(w) == :empty, world)
                if i === nothing
                    @test tr.outcome == :fail
                    @test isempty(sent)
                elseif !isempty(failing)                    # EXEC answered FAIL
                    @test tr.outcome == :fail
                    @test sent == [[EXEC; hex(i - 1, 1); hex(g, 1)]]
                else
                    @test tr.outcome == i - 1
                    @test sent == [[EXEC; hex(i - 1, 1); hex(g, 1)]]
                    world[i] = (:ready, g, 0)
                end
            else
                p, c = digit(r[2]), digit(r[3]) << 4 | digit(r[4])
                @test tr.outcome == 0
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
        sent, post = recorder(failing)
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
        sent, post = recorder(failing)
        tr, roles = reference!(memory, name, r; post)
        answers = [k in failing ? [FAIL] : hex(0, 2) for k in eachindex(sent)]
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

@testset "the samplers: lengths, roles, sends ($name)" for name in (:process, :loader)
    limit = AGENTS[name].limit
    outcomes = Dict{Any, Int}()
    for _ in 1:5000
        tr, roles = AGENTS[name].sample(rng)
        @test length(tr.tokens) ≤ limit
        @test length(roles) == length(tr.tokens)
        for t in findall(==(SEND), tr.tokens)
            tr.emitted[t] && @test tr.tokens[t + 1] in MAY_SEND[name]
        end
        key = (tr.tokens[1], tr.outcome == :fail)
        outcomes[key] = get(outcomes, key, 0) + 1
    end
    # both paths are shown: every request word succeeds in some samples, and SPAWN and EXEC
    # also fail in some (EXIT never fails)
    for w in unique(first.(keys(outcomes)))
        @test get(outcomes, (w, false), 0) > 50
        w == EXIT || @test get(outcomes, (w, true), 0) > 50
    end
    println(name, ": ", sort!([(WORDS[w], f ? "fails" : "succeeds", n) for ((w, f), n) in outcomes]))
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
    # EXIT
    tr, _ = reference!(machine_memory(), :process, [EXIT; hex(3, 1); hex(0xff, 2)]; post)
    @test length(tr.tokens) == 24
    # EXEC, every page sent
    tr, roles = reference!(machine_memory(), :loader, [EXEC; hex(2, 1); hex(5, 1)]; post)
    @test length(tr.tokens) == AGENTS[:loader].limit == 62
    @test count(==(:decide), roles) == 4                    # one per answer checked
    println(spell(tr))
end
