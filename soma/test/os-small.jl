# Tests of four small agents of the operating system: the dispatcher, the scheduler, the
# cache manager (decisions) and the driver (a procedure). ref/os/README.md is the contract.
#
#     julia --startup-file=no test/os-small.jl
#
# For each agent: the reference does what the agent means (the dispatcher's table; round
# robin over ready pids and over takeable frames, the last one itself last; the console's
# byte and doorbell; a disk block copied into a frame); replaying the reference's tokens
# through the machine (`choose` for a decision, `run!` for the driver) gives the same
# tokens, outcome and memory; the longest transcript equals the agent's limit; the samplers
# reach every case the running system will (every trap code, pid, frame, byte, block) and
# never a decision with no legal option. The legal mask, whole: for every presented PICK,
# FRAME and EVICT, exactly the ready pids, slices 1…f, the free frames, the takeable frames;
# with no legal option `choose` answers FAIL without asking the model. And the COPY rule:
# the driver's disk → frame COPY is allowed, any other COPY is :forbidden; every block into
# every frame, over bytes already there, with the exact transcript. Runs in about a minute.

include(joinpath(dirname(@__DIR__), "ref", "os", "OS.jl"))
using .OS, Random, Test
using .OS.Reference: Transcript, hex, OPEN, READ, CLOSE, LOAD, STORE, REPLY, FAIL, replay

const N = 20_000                    # samples per agent

"Replay a transcript's choices through `choose`, checking each is among the legal options."
replay_choice(tr) = (tokens, allowed) -> (t = tr.tokens[length(tokens) + 1]; @assert t in allowed; t)

"Expected round robin: the first p after c with ok(p), cyclically, c itself last."
round_robin(c, ok) = first(p for p in mod.(c .+ (1:8), 8) if ok(p))

"Check a decision: replaying through choose and remember! gives the same tokens, outcome, memory."
function check_decision(name, memory, request)
    m1, m2 = copy(memory), copy(memory)
    tr, roles = reference!(m1, name, request)
    again = choose(replay_choice(tr), request)
    remember!(m2, request, again.tokens[length(request)+1:end])
    @test again.tokens == tr.tokens
    @test again.outcome == tr.outcome
    @test m1 == m2
    @test length(roles) == length(tr.tokens)
    tr, roles, m1
end

"A model that must never be asked: choose calls it only when some option is legal."
never_asked(tokens, allowed) = error("asked to choose with $(length(allowed)) options")

@testset "the legal mask" begin
    @test legal([TRAP, 4]) == [TRAP_SERVICES]
    # PICK c s0…s7, every presented request: the ready pids, and every slice 1…f.
    for c in 0:7, k in 0:3^8-1
        s = digits(k; base = 3, pad = 8)
        request = [PICK, c + 1, (s .+ 1)...]
        ready = [p + 1 for p in 0:7 if s[p + 1] == 1]
        if isempty(ready)
            @test legal(request) == [Int[], collect(2:16)]
            tr = choose(never_asked, request)
            @test tr.outcome == :fail && tr.tokens == request && !any(tr.emitted)
        else
            @test legal(request) == [ready, [d + 1 for d in 1:15]]
        end
    end
    # FRAME u0…u7: the free frames. EVICT h e0…e7: the takeable frames.
    for k in 0:255
        b = digits(k; base = 2, pad = 8)
        free = [f + 1 for f in 0:7 if b[f + 1] == 0]
        takeable = [f + 1 for f in 0:7 if b[f + 1] == 1]
        @test legal([FRAME; b .+ 1]) == [free]
        for h in 0:7
            @test legal([EVICT; h + 1; b .+ 1]) == [takeable]
        end
        for (request, options) in (([FRAME; b .+ 1], free), ([EVICT; 4; b .+ 1], takeable))
            isempty(options) || continue
            tr = choose(never_asked, request)
            @test tr.outcome == :fail && tr.tokens == request && !any(tr.emitted)
        end
    end
    # A model that writes outside the mask is caught: the outcome is :malformed.
    @test choose((tokens, allowed) -> 1, [PICK, 1, 2, 1, 1, 1, 1, 1, 1, 1]).outcome == :malformed
end

@testset "dispatcher" begin
    table = Dict(0 => EXIT, 1 => SPAWN, 2 => OPEN, 3 => READ, 4 => CLOSE, 5 => PUT,
                 6 => PICK, 7 => FAULT, 8 => PICK)
    for c in 0:8
        tr, roles, _ = check_decision(:dispatcher, machine_memory(), [TRAP, c + 1])
        @test tr.tokens[3] == table[c] && tr.outcome == table[c]
        @test roles[3] == :decide
        @test tr.tokens[3] in TRAP_SERVICES
    end
    rng = Xoshiro(1)
    seen = Set{Int}()
    longest = 0
    for _ in 1:N
        tr, _ = AGENTS[:dispatcher].sample(rng)
        push!(seen, digit(tr.tokens[2]))
        longest = max(longest, length(tr.tokens))
    end
    @test seen == Set(0:8)
    @test longest == AGENTS[:dispatcher].limit == 3
end

@testset "scheduler" begin
    rng = Xoshiro(2)
    # Round robin on random tables, built here and presented by the fixed layer.
    for _ in 1:2000
        memory = machine_memory()
        states = rand(rng, 0:2, 8)
        any(==(1), states) || (states[rand(rng, 1:8)] = 1)
        c = rand(rng, 0:7)
        for p in 0:7
            memory[at(SPACE.process, p << 4)] = states[p + 1]
        end
        memory[at(SPACE.scheduler, 0x000)] = c
        request = [PICK; present(memory, PICK) .+ 1]
        tr, roles, after = check_decision(:scheduler, memory, request)
        p = round_robin(c, q -> states[q + 1] == 1)
        @test tr.tokens[11:12] == [p + 1, 4 + 1]
        @test tr.outcome == p << 4 | 4
        @test roles[11:12] == [:decide, :const]
        @test after[at(SPACE.scheduler, 0x000)] == p && after[at(SPACE.scheduler, 0x001)] == 4
    end
    # c itself last: only c ready gives c; c and one other give the other.
    memory = machine_memory()
    memory[at(SPACE.process, 0x030)] = 1
    memory[at(SPACE.scheduler, 0x000)] = 3
    @test first(reference!(copy(memory), :scheduler, [PICK; present(memory, PICK) .+ 1])).outcome == 0x34
    memory[at(SPACE.process, 0x010)] = 1
    @test first(reference!(copy(memory), :scheduler, [PICK; present(memory, PICK) .+ 1])).outcome == 0x14
    # No ready process: the fixed layer answers FAIL and does not ask.
    memory = machine_memory()
    memory[at(SPACE.process, 0x000)] = 2
    @test first(reference!(memory, :scheduler, [PICK; present(memory, PICK) .+ 1])).outcome == :fail
    # The sampler.
    chosen, lasts, longest = Set{Int}(), Set{Int}(), 0
    for _ in 1:N
        tr, _ = AGENTS[:scheduler].sample(rng)
        @test all(!isempty, legal(tr.tokens[1:10]))
        push!(chosen, digit(tr.tokens[11])); push!(lasts, digit(tr.tokens[2]))
        longest = max(longest, length(tr.tokens))
    end
    @test chosen == lasts == Set(0:7)
    @test longest == AGENTS[:scheduler].limit == 12
end

@testset "cache manager" begin
    rng = Xoshiro(3)
    for _ in 1:2000
        memory = machine_memory()
        used = rand(rng, Bool, 8)
        block = [rand(rng, Bool) ? rand(rng, 0x01:0xff) : 0x00 for _ in 1:8]
        any(used .& (block .!= 0)) || (f = rand(rng, 1:8); used[f] = true; block[f] = 0x42)
        h = rand(rng, 0:7)
        for f in 0:7
            memory[at(SPACE.memory, 0x202 | f << 4)] = block[f + 1]
            memory[at(SPACE.memory, 0x203 | f << 4)] = used[f + 1]
        end
        memory[at(SPACE.cache, 0x000)] = h
        request = [EVICT; present(memory, EVICT) .+ 1]
        tr, roles, after = check_decision(:cache, memory, request)
        f = round_robin(h, g -> used[g + 1] && block[g + 1] != 0)
        @test tr.tokens[11] == f + 1 && tr.outcome == f
        @test roles[11] == :decide
        @test after[at(SPACE.cache, 0x000)] == f
    end
    # A frame in use with block 00 (a page of zeros) is never taken back; none takeable: FAIL.
    memory = machine_memory()
    for f in 0:7
        memory[at(SPACE.memory, 0x203 | f << 4)] = 1
    end
    @test first(reference!(copy(memory), :cache, [EVICT; present(memory, EVICT) .+ 1])).outcome == :fail
    memory[at(SPACE.memory, 0x252)] = 0x17
    @test first(reference!(copy(memory), :cache, [EVICT; present(memory, EVICT) .+ 1])).outcome == 5
    chosen, lasts, longest = Set{Int}(), Set{Int}(), 0
    for _ in 1:N
        tr, _ = AGENTS[:cache].sample(rng)
        @test all(!isempty, legal(tr.tokens[1:10]))
        push!(chosen, digit(tr.tokens[11])); push!(lasts, digit(tr.tokens[2]))
        longest = max(longest, length(tr.tokens))
    end
    @test chosen == lasts == Set(0:7)
    @test longest == AGENTS[:cache].limit == 11
end

@testset "driver" begin
    rng = Xoshiro(4)
    limit = AGENTS[:driver].limit
    disk_with_data() = (m = machine_memory(); d = at(SPACE.disk, 0);
                        m[d+16:d+PAGE-1] = rand(rng, UInt8, PAGE - 16); m)
    for v in 0:255
        # PUT: the byte in field 0, 01 in the doorbell, nothing else touched.
        memory = disk_with_data()
        request = [PUT; hex(v, 2)]
        m1, m2 = copy(memory), copy(memory)
        tr, roles = reference!(m1, :driver, request)
        @test tr.tokens == [PUT; hex(v, 2); STORE; 1; 1; 1; hex(v, 2); STORE; 1; 1; 2; 1; 2; REPLY; 1; 1]
        @test tr.outcome == 0 && length(tr.tokens) == limit
        expected = copy(memory)
        expected[at(SPACE.driver, 0x000)] = v
        expected[at(SPACE.driver, 0x001)] = 1
        @test m1 == expected
        again = run!(replay(tr), m2, :driver, request; limit)
        @test again.tokens == tr.tokens && again.outcome == tr.outcome && m1 == m2
        # With the console attached, the byte is written out and the doorbell set back.
        out, m3 = UInt8[], copy(memory)
        console(space, a) = (space == SPACE.driver && a == 0x001 && m3[at(space, a)] == 1 &&
                             (push!(out, m3[at(space, 0x000)]); m3[at(space, a)] = 0))
        run!(replay(tr), m3, :driver, request; limit, stored = console)
        @test out == [v] && m3[at(SPACE.driver, 0x001)] == 0
        @test roles[4:9] == [:op, :const, :const, :const, :copy, :copy]
    end
    # DISK: every block b into every frame f, chosen independently, over a frame that
    # already holds other bytes (none zero), so that even block 00 visibly overwrites it.
    for b in 0:255, f in 0:7
        memory = disk_with_data()
        frame = at(SPACE.frames, f << 4)
        memory[frame:frame+15] = rand(rng, 0x01:0xff, 16)
        request = [DISK; hex(b, 2); f + 1]
        m1, m2 = copy(memory), copy(memory)
        tr, roles = reference!(m1, :driver, request)
        @test tr.tokens == [request; COPY; 9 + 1; hex(b, 2); 8 + 1; 0 + 1; f + 1; REPLY; 1; 1]
        @test tr.emitted == [falses(4); trues(10)]
        block = at(SPACE.disk, b << 4)
        expected = copy(memory)
        expected[frame:frame+15] = memory[block:block+15]
        @test m1 == expected
        b == 0 && @test all(==(0), m1[frame:frame+15])
        @test tr.outcome == 0
        again = run!(replay(tr), m2, :driver, request; limit)
        @test again.tokens == tr.tokens && again.outcome == tr.outcome && m1 == m2
        @test roles[5:11] == [:op, :const, :copy, :copy, :const, :const, :copy]
    end
    # The COPY rule: disk → frames for the driver only.
    copying(digits) = (tokens -> [COPY; digits .+ 1; REPLY; 1; 1][length(tokens) - 3])
    request = [DISK; hex(0x35, 2); 3]
    @test run!(copying([9, 3, 5, 8, 0, 3]), machine_memory(), :driver, request; limit).outcome == 0
    @test run!(copying([8, 0, 3, 9, 3, 5]), machine_memory(), :driver, request; limit).outcome == :forbidden
    @test run!(copying([9, 3, 5, 6, 0, 0]), machine_memory(), :driver, request; limit).outcome == :forbidden
    @test run!(copying([9, 3, 5, 8, 0, 3]), machine_memory(), :process, request; limit).outcome == :forbidden
    @test run!(copying([9, 3, 5, 8, 0, 3]), machine_memory(), :memory, request; limit).outcome == :forbidden
    # The sampler: every byte, every block, every frame, both requests; the longest is a PUT.
    bytes, blocks, frames, longest = Set{Int}(), Set{Int}(), Set{Int}(), 0
    for _ in 1:N
        tr, roles = AGENTS[:driver].sample(rng)
        @test tr.outcome == 0 && length(roles) == length(tr.tokens)
        v = digit(tr.tokens[2]) << 4 | digit(tr.tokens[3])
        tr.tokens[1] == PUT ? push!(bytes, v) : (push!(blocks, v); push!(frames, digit(tr.tokens[4])))
        longest = max(longest, length(tr.tokens))
    end
    @test bytes == blocks == Set(0:255) && frames == Set(0:7)
    @test longest == limit == 18
end
