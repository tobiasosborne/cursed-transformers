# Tests of the memory manager of the operating system (FAULT, BACK, FREE) and its decision
# head FRAME (ref/os/memory.jl).
#
#     julia --startup-file=no test/os-memory.jl
#
# What is checked: the reference does what the agent means (pages and frames kept without
# any layout, along random sequences of BACK, FAULT and FREE whose SENDs are answered as the
# system would, DISK sometimes failing: every present page in exactly one frame, the frame
# table agreeing with the page tables, a page taken back no longer present, freed frames
# free, a frame holding its block's bytes, a failed FAULT leaving its page absent and its
# frame free, a FAULT with nothing to take back leaving the machine unchanged); replaying
# the reference's tokens through the runner (`run!`) or `choose` gives the same transcript,
# outcome and memory, also when FRAME and EVICT give other legal frames; the longest
# transcript is the agent's limit; every SEND is one the agent may make; every token has a
# role; the transcripts of the contract, word for word, with the place of every :decide.
# Not checked here: the trained models (test/os-memory-models.jl and train/agent.jl).

include(joinpath(dirname(@__DIR__), "ref", "os", "OS.jl"))
using .OS, Random, Test
using .OS.Reference: Transcript, hex, LOAD, STORE, REPLY, FAIL
using .OS: memory_post, memory_state, failing_disk

rng = Xoshiro(1)
ROLES = (:op, :const, :copy, :count, :carry, :decide)
mm(memory, a) = memory[at(SPACE.memory, a)]

"A post that records every SEND and its answer, around another post."
function recording(post)
    log = Tuple{Vector{Int}, Vector{Int}}[]
    log, r -> (a = post(r); push!(log, (copy(r), copy(a))); a)
end

"Replays recorded answers in order, checking that the same SENDs come."
function replaying(log)
    k = Ref(0)
    r -> (k[] += 1; @test log[k[]][1] == r; log[k[]][2])
end

@testset "the memory manager means pages held in frames" begin
    # Without layout: backing[(p, v)] = block; frame[f] = nothing or (p, v, block);
    # the cache manager's last victim h.
    for run in 1:200
        memory = machine_memory()
        d = at(SPACE.disk, 16)
        rand!(rng, view(memory, d:d+PAGE-17))
        backing = Dict{Tuple{Int, Int}, Int}()
        frame = Vector{Any}(nothing, 8)
        h = 7
        memory[at(SPACE.cache, 0)] = h
        holds(p, v) = findfirst(x -> x !== nothing && x[1:2] == (p, v), frame)
        for _ in 1:60
            x = rand(rng)
            p, v = rand(rng, 0:7), rand(rng, 0:3)
            if x < 0.3
                b = rand(rng) < 0.4 ? 0 : rand(rng, 1:255)
                tr, _ = reference!(memory, :memory, [BACK; hex(p, 1); hex(v, 1); hex(b, 2)];
                                   post = memory_post(memory))
                @test tr.outcome == 0
                backing[(p, v)] = b
            elseif x < 0.85
                holds(p, v) === nothing || continue         # faults come only for absent pages
                b = get(backing, (p, v), 0)
                before = copy(memory)
                disk = rand(rng) < 0.1 ? failing_disk(rng) : nothing
                tr, _ = reference!(memory, :memory, [FAULT; hex(p, 1); hex(v, 1)];
                                   post = memory_post(memory; disk))
                f = findfirst(isnothing, frame)
                if f === nothing                            # full: take one back
                    k = findfirst(i -> frame[mod(h + i, 8) + 1][3] != 0, 1:8)
                    if k === nothing
                        @test tr.outcome == :fail
                        @test memory == before              # nothing at all has changed
                        continue
                    end
                    f = mod(h + k, 8) + 1
                    h = f - 1
                    q, w = frame[f][1:2]
                    @test mm(memory, q << 4 | w) == 0       # taken back: no longer present
                    frame[f] = nothing
                end
                if disk !== nothing                         # the page could not be read:
                    @test tr.outcome == :fail               # page absent, frame f free
                    @test memory[at(SPACE.frames, 0):at(SPACE.frames, 127)] ==
                          before[at(SPACE.frames, 0):at(SPACE.frames, 127)]
                else
                    @test tr.outcome == 0
                    frame[f] = (p, v, b)
                    @test memory[at(SPACE.frames, 16(f - 1)):at(SPACE.frames, 16(f - 1)) + 15] ==
                          memory[at(SPACE.disk, 16b):at(SPACE.disk, 16b) + 15]
                end
            else
                tr, _ = reference!(memory, :memory, [FREE; hex(p, 1)]; post = memory_post(memory))
                @test tr.outcome == 0
                for f in 1:8
                    frame[f] !== nothing && frame[f][1] == p && (frame[f] = nothing)
                end
            end
            # the tables agree with what they mean
            for p in 0:7, v in 0:3
                f = holds(p, v)
                @test mm(memory, p << 4 | v) == (f === nothing ? 0 : 0x10 | (f - 1))
            end
            for f in 1:8
                @test mm(memory, 0x203 | (f - 1) << 4) == (frame[f] === nothing ? 0 : 1)
                frame[f] === nothing && continue
                p, v, b = frame[f]
                @test (mm(memory, 0x200 | (f - 1) << 4), mm(memory, 0x201 | (f - 1) << 4),
                       mm(memory, 0x202 | (f - 1) << 4)) == (p, v, b)
                @test count(g -> g !== nothing && g[1:2] == (p, v), frame) == 1
            end
            @test memory[at(SPACE.cache, 0)] == h
        end
    end
end

@testset "the head picks the lowest free frame" begin
    for _ in 1:2000
        u = rand(rng, 0:1, 8)
        tr, roles = reference!(machine_memory(), :frame, [FRAME; u .+ 1])
        f = findfirst(==(0), u)
        @test tr.outcome == (f === nothing ? :fail : f - 1)
        @test count(tr.emitted) == (f === nothing ? 0 : 1)
        @test all(roles[tr.emitted] .== :decide)
        # replayed through choose, masked to the legal options
        f === nothing && continue
        ch = choose((tokens, allowed) -> (@test tr.tokens[length(tokens) + 1] in allowed;
                                          tr.tokens[length(tokens) + 1]), tr.tokens[1:9])
        @test ch.tokens == tr.tokens && ch.outcome == tr.outcome
    end
end

@testset "replay, limit, SENDs and roles of the memory manager" begin
    longest, kinds = 0, Dict{String, Int}()
    for _ in 1:20_000
        memory, request, case = memory_state(rng)
        before = copy(memory)
        # as the sampler does: FRAME and EVICT give another legal frame one time in three,
        # DISK fails at times (here one in ten)
        seed, disk = rand(rng, UInt), rand(rng) < 0.1 ? failing_disk(rng) : nothing
        log, post = recording(memory_post(memory; rng = Xoshiro(seed), odd = 1/3, disk))
        tr, roles = reference!(memory, :memory, request; post)
        longest = max(longest, length(tr.tokens))
        key = string(case) * ", " * string(count(==(SEND), tr.tokens)) * " sends, " * string(tr.outcome)
        kinds[key] = get(kinds, key, 0) + 1
        # the runner, given the reference's tokens, does the same: the same SENDs, given
        # the same answers by the stub on the runner's own copy of the machine
        again = copy(before)
        replay, stub = replaying(log), memory_post(again; rng = Xoshiro(seed), odd = 1/3, disk)
        rt = run!(tokens -> tr.tokens[length(tokens) + 1], again, :memory, request;
                  post = r -> (a = stub(r); @test a == replay(r); a),
                  limit = AGENTS[:memory].limit)
        @test rt.tokens == tr.tokens && rt.emitted == tr.emitted && rt.outcome == tr.outcome
        @test again == memory
        # every SEND is one the memory manager may make; roles are named
        for t in findall(==(SEND), tr.tokens)
            @test tr.tokens[t + 1] in MAY_SEND[:memory]
        end
        @test all(r in ROLES for r in roles[tr.emitted])
        @test all(roles[.!tr.emitted] .== :machine)
    end
    @test longest == AGENTS[:memory].limit == 84    # FAULT with eviction, DISK failing
    for k in sort!(collect(keys(kinds)))
        println("  ", rpad(k, 36), kinds[k], " of 20000")
    end
    # the longest: FREE with all four pages present
    memory = machine_memory()
    for v in 0:3
        memory[at(SPACE.memory, 0x50 | v)] = 0x10 | v
        memory[at(SPACE.memory, 0x203 | v << 4)] = 1
    end
    tr, _ = reference!(memory, :memory, [FREE; hex(5, 1)]; post = memory_post(memory))
    @test length(tr.tokens) == 77 && tr.outcome == 0
    @test all(memory[at(SPACE.memory, 0x203 | v << 4)] == 0 for v in 0:3)
    println(OS.spell(tr))
end

words(tr) = split(OS.spell(tr))
decides(roles) = findall(==(:decide), roles)

@testset "the transcripts of the contract" begin
    # all frames in use, frame f by process 2's page f & 3 (as the frame table says; the
    # page tables are left out); only frame 5 (if `backed`) holds a page backed by a block
    function full(backed)
        memory = machine_memory()
        put(a, v) = (memory[at(SPACE.memory, a)] = v)
        for f in 0:7
            put(0x200 | f << 4, 2); put(0x201 | f << 4, f & 3)
            put(0x202 | f << 4, f == 5 && backed ? 0x4a : 0); put(0x203 | f << 4, 1)
        end
        put(0x113, 0x7c)                            # process 1, page 3, backed by block 7c
        memory[at(SPACE.cache, 0)] = 6
        memory
    end
    "The same, with frame 5 free (FRAME answers 0 5)."
    one_free() = (memory = full(true); memory[at(SPACE.memory, 0x253)] = 0; memory)
    setmm!(memory, cells...) = (for (a, v) in cells; memory[at(SPACE.memory, a)] = v; end; memory)
    fault13(memory; disk = nothing) =
        reference!(memory, :memory, [FAULT; hex(1, 1); hex(3, 1)]; post = memory_post(memory; disk))

    # with eviction, DISK answering 0 0
    memory = full(true)
    tr, roles = fault13(memory)
    println(OS.spell(tr))
    @test words(tr) == split("FAULT 1 3  LOAD 1 1 3 ← 7 c  SEND  FRAME ← FAIL  SEND  EVICT ← 0 5  " *
        "LOAD 2 5 0 ← 0 2  LOAD 2 5 1 ← 0 1  STORE 0 2 1 0 0  STORE 0 1 3 1 5  STORE 2 5 0 0 1  " *
        "STORE 2 5 1 0 3  STORE 2 5 2 7 c  STORE 2 5 3 0 1  SEND  DISK 7 c 5 ← 0 0  REPLY 0 0")
    @test length(tr.tokens) == 74 && tr.outcome == 0
    # SEND EVICT after FRAME's FAIL; LOAD after EVICT's 0 5; REPLY after DISK's 0 0
    @test decides(roles) == [13, 17, 72]

    # with eviction, DISK failing: FAIL, or a reply other than 0 0; the undoing, then FAIL
    # (FAIL is one token, a reply two: the longest is with a reply, 84 = the limit)
    for (answer, said, n) in (([FAIL], "FAIL", 83), (hex(0x37, 2), "3 7", 84))
        memory = full(true)
        before = copy(memory)
        tr, roles = fault13(memory; disk = answer)
        println(OS.spell(tr))
        @test words(tr) == split("FAULT 1 3  LOAD 1 1 3 ← 7 c  SEND  FRAME ← FAIL  SEND  EVICT ← 0 5  " *
            "LOAD 2 5 0 ← 0 2  LOAD 2 5 1 ← 0 1  STORE 0 2 1 0 0  STORE 0 1 3 1 5  STORE 2 5 0 0 1  " *
            "STORE 2 5 1 0 3  STORE 2 5 2 7 c  STORE 2 5 3 0 1  SEND  DISK 7 c 5 ← $said  " *
            "STORE 0 1 3 0 0  STORE 2 5 3 0 0  FAIL")
        @test length(tr.tokens) == n ≤ AGENTS[:memory].limit && tr.outcome == :fail
        @test decides(roles) == [13, 17, n - 12]   # …and STORE where REPLY was
        # the page taken back stays taken back; the new page is absent; frame 5 is free
        # and keeps the new owner, page and block as stale contents
        expected = setmm!(copy(before), 0x200 | 5 << 4 => 1, 0x201 | 5 << 4 => 3,
                          0x202 | 5 << 4 => 0x7c, 0x203 | 5 << 4 => 0)
        expected[at(SPACE.cache, 0)] = 5
        @test memory == expected
    end

    # a free frame, DISK answering 0 0
    memory = one_free()
    tr, roles = fault13(memory)
    println(OS.spell(tr))
    @test words(tr) == split("FAULT 1 3  LOAD 1 1 3 ← 7 c  SEND  FRAME ← 0 5  " *
        "STORE 0 1 3 1 5  STORE 2 5 0 0 1  STORE 2 5 1 0 3  STORE 2 5 2 7 c  STORE 2 5 3 0 1  " *
        "SEND  DISK 7 c 5 ← 0 0  REPLY 0 0")
    @test length(tr.tokens) == 53 && tr.outcome == 0
    @test decides(roles) == [14, 51]               # STORE after FRAME's 0 5; REPLY after 0 0

    # a free frame, DISK failing
    for (answer, said, n) in (([FAIL], "FAIL", 62), (hex(0x01, 2), "0 1", 63))
        memory = one_free()
        before = copy(memory)
        tr, roles = fault13(memory; disk = answer)
        println(OS.spell(tr))
        @test words(tr) == split("FAULT 1 3  LOAD 1 1 3 ← 7 c  SEND  FRAME ← 0 5  " *
            "STORE 0 1 3 1 5  STORE 2 5 0 0 1  STORE 2 5 1 0 3  STORE 2 5 2 7 c  STORE 2 5 3 0 1  " *
            "SEND  DISK 7 c 5 ← $said  STORE 0 1 3 0 0  STORE 2 5 3 0 0  FAIL")
        @test length(tr.tokens) == n && tr.outcome == :fail
        @test decides(roles) == [14, n - 12]
        @test memory == setmm!(copy(before), 0x200 | 5 << 4 => 1, 0x201 | 5 << 4 => 3,
                               0x202 | 5 << 4 => 0x7c)
    end

    # nothing free, nothing to take back: FAIL, and the machine is as it was
    memory = full(false)
    before = copy(memory)
    tr, roles = reference!(memory, :memory, [FAULT; hex(1, 1); hex(2, 1)]; post = memory_post(memory))
    @test words(tr) == split("FAULT 1 2  LOAD 1 1 2 ← 0 0  SEND  FRAME ← FAIL  SEND  EVICT ← FAIL  FAIL")
    @test decides(roles) == [13, 16]               # SEND EVICT; FAIL after EVICT's FAIL
    @test memory == before
end
