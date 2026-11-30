# Tests of the reference filesystem and of the machine.
#
#     julia --startup-file=no test/reference.jl

include(joinpath(dirname(@__DIR__), "ref", "Reference.jl"))
using .Reference, Random, Test

rng = Xoshiro(1)

@testset "the reference means what the world says" begin
    # Long workloads on one filesystem: after every request the reference's outcome is the
    # one the layout-free model of the filesystem requires.
    for _ in 1:300
        memory, world = mkfs(rng)
        for _ in 1:100
            r = request(rng, world)
            @test serve!(memory, r).outcome == serve!(world, r)
        end
    end
end

@testset "a file read to its end" begin
    memory, world = mkfs(Xoshiro(7))
    name, bytes = first(sort!(collect(world.files); by = length ∘ last, rev = true))
    pid = first(p for p in 0:15 if !haskey(world.open, (p, 0)))
    fd = serve!(memory, [OPEN; pid + 1; hex(name, 2)]).outcome
    @test fd == 0
    got = [serve!(memory, [READ, pid + 1, fd + 1]).outcome for _ in bytes]
    @test got == bytes
    @test serve!(memory, [READ, pid + 1, fd + 1]).outcome == :fail
    @test serve!(memory, [CLOSE, pid + 1, fd + 1]).outcome == 0
    @test serve!(memory, [READ, pid + 1, fd + 1]).outcome == :fail
end

@testset "the machine carries out what the reference wrote" begin
    # Replaying a transcript's tokens through the machine gives the same transcript and
    # leaves the same memory: the scribe and the machine agree on what operations do.
    longest = 0
    for _ in 1:2000
        memory, world = mkfs(rng)
        before = copy(memory)
        r = request(rng, world)
        tr = serve!(memory, r)
        again = run!(replay(tr), before, r)
        @test again.tokens == tr.tokens
        @test again.emitted == tr.emitted
        @test again.outcome == tr.outcome
        @test before == memory
        longest = max(longest, length(tr.tokens))
    end
    @test longest ≤ LIMIT
end

@testset "the longest transcript" begin
    # The file in the last slot searched, and only the last descriptor free.
    memory = zeros(UInt8, MEMORY)
    for slot in 0:SLOTS-1
        memory[address(DIR, slot, 0) + 1] = slot + 1
        memory[address(DIR, slot, 1) + 1] = INODES << 4 | slot
    end
    for fd in 0:FDS-2
        memory[address(FILES, 9, fd) + 1] = INODES << 4
    end
    tr = serve!(memory, [OPEN; 9 + 1; hex(SLOTS, 2)])
    @test tr.outcome == FDS - 1
    @test length(tr.tokens) == LIMIT
end

@testset "faults" begin
    memory, _ = mkfs(rng)
    @test run!(_ -> 1, memory, [READ, 1, 1]).outcome == :malformed          # a digit, not an operation
    @test run!(_ -> PAD, memory, [READ, 1, 1]).outcome == :malformed
    forever = tokens -> (LOAD, 1, 1, 1, 0, 0)[mod1(length(tokens) - 2, 6)]  # LOAD 0 0 0, again and again
    tr = run!(forever, memory, [READ, 1, 1])
    @test tr.outcome == :overrun
    @test length(tr.tokens) ≤ LIMIT
end

@testset "roles" begin
    # Every token the agent writes has a role; the machine's tokens have none. A request
    # makes one comparison per directory slot looked at, per descriptor looked at, and
    # one in CLOSE and one or two in READ (is it open; is it at the end), and each shows up as exactly one :decide.
    for _ in 1:2000
        memory, world = mkfs(rng)
        r = request(rng, world)
        before = copy(memory)
        tr, roles = anatomy!(memory, r)
        @test tr.tokens == serve!(before, r).tokens
        @test (roles .== :machine) == .!tr.emitted
        loads = [tr.tokens[t + 1] - 1 for t in eachindex(tr.tokens) if tr.tokens[t] == LOAD && tr.emitted[t]]
        compares = r[1] == OPEN  ? count(==(DIR), loads) - (FILES in loads) + count(==(FILES), loads) :
                   r[1] == CLOSE ? 1 : 1 + count(==(OFFSETS), loads)
        @test count(==(:decide), roles) == compares
    end
end

@testset "batches" begin
    x, y, m = batch(rng, 64)
    @test size(x) == size(y) == size(m) == (LIMIT - 1, 64)
    @test all(1 .≤ x .≤ VOCABULARY) && all(1 .≤ y .≤ VOCABULARY)
    @test all(y[m] .!= PAD)                         # only real tokens are targets
    # y is x shifted by one, up to each transcript's last token, which only y holds
    @test all((x[2:end, :] .== y[1:end-1, :]) .| (x[2:end, :] .== PAD))
    @test all(any(m; dims = 1))
end

# What the workload looks like.
let n = 20_000, lengths = Int[], count = Dict{Any, Int}(), emitted = 0
    for _ in 1:n
        tr = sample(rng)
        push!(lengths, length(tr.tokens))
        emitted += sum(tr.emitted)
        key = (WORDS[tr.tokens[1]], tr.outcome == :fail ? "fails" : "succeeds")
        count[key] = get(count, key, 0) + 1
    end
    println("\n$n samples: ", round(sum(lengths) / n; digits = 1), " tokens on average, longest ",
            maximum(lengths), "; ", round(emitted / n; digits = 1), " written by the agent")
    for key in sort!(collect(keys(count)))
        println("  ", rpad(join(key, " "), 16), round(100 * count[key] / n; digits = 1), " %")
    end
    println("\nfor example:\n  ", spell(sample(Xoshiro(3))))
end
