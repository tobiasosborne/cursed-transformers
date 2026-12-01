# Check the workload and the shadow with reference transcripts replayed as model tokens.
#     julia --startup-file=no test/os-system.jl

include(joinpath(dirname(@__DIR__), "ref", "os", "OS.jl"))
using Test

function frames_agree(system)
    memory = system.memory
    mm(a) = memory[OS.at(OS.SPACE.memory, a)]
    counts = zeros(Int, OS.FRAMES)
    for pid in 0:OS.PIDS-1, page in 0:OS.PAGES-1
        entry = Int(mm(pid << 4 | page))
        entry == 0 && continue
        0x10 <= entry < 0x10 + OS.FRAMES || return false
        frame = entry & 15
        counts[frame + 1] += 1
        base = 0x200 | frame << 4
        mm(base) == pid && mm(base + 1) == page || return false
        mm(base + 2) == mm(0x100 | pid << 4 | page) || return false
    end
    all(f -> counts[f + 1] <= 1 && counts[f + 1] == mm(0x203 | f << 4), 0:OS.FRAMES-1)
end

function reference_workload()
    reference = OS.System()
    @test length(reference.memory) == 10 * 4096
    @test all(iszero, view(reference.memory, OS.at(OS.SPACE.disk, 0):OS.at(OS.SPACE.disk, 15)))
    # Look at the tables after every step so the check also sees live pages.
    for budget in 0:OS.STEP_BUDGET
        status = OS.run_system!(reference; budget)
        @test frames_agree(reference)
        status == :finished && break
    end
    @test reference.status == :finished
    @test reference.timer_traps > 0
    @test all(r -> isempty(r.faults), values(reference.stats))

    expected = (("", 0), ("soma\n", 0), ("B", 0x42), ("", 0), ("Hi\n", 0))
    for (i, (output, code)) in enumerate(expected)
        result = OS.process_result(reference, i - 1)
        @test result.state == 2
        @test result.output == collect(codeunits(output))
        @test result.code == code
    end
    for pid in length(expected):OS.PIDS-1
        @test OS.process_result(reference, pid).state == 0
    end
    @test all(f -> reference.memory[OS.at(OS.SPACE.memory, 0x203 | f << 4)] == 0, 0:OS.FRAMES-1)
    @test all(iszero, view(reference.memory, OS.at(OS.SPACE.filesystem, 0x200):OS.at(OS.SPACE.filesystem, 0x2ff)))

    trace = reference.trace
    first_evict = findfirst(r -> r.transcript.tokens[1] == OS.EVICT && r.transcript.outcome isa Int, trace)
    @test first_evict !== nothing
    cat_block = reference.memory[OS.at(OS.SPACE.loader, 0x010)]
    cat_loads = findall(trace) do r
        tokens = r.transcript.tokens
        tokens[1] == OS.DISK && tokens[2:3] == OS.hex(cat_block, 2)
    end
    @test length(cat_loads) >= 2
    @test first(cat_loads) < first_evict < last(cat_loads)
    @test OS.digit(trace[first(cat_loads)].transcript.tokens[4]) == trace[first_evict].transcript.outcome
    reference
end

function replay_workload(reference)
    active = IdDict{Vector{Int}, Int}()
    function next_token(tokens)
        index = get!(active, tokens) do
            length(replay.trace)
        end
        tr = reference.trace[index].transcript
        @test tr.tokens[1:length(tokens)] == tokens
        @test tr.emitted[length(tokens) + 1]
        OS.Reference.replay(tr)(tokens)
    end
    next_choice(tokens, allowed) = next_token(tokens)
    models = Dict(name => (OS.AGENTS[name].kind == :procedure ? next_token : next_choice)
                  for name in OS.AGENT_ORDER)
    replay = OS.System(; models)
    @test OS.run_system!(replay) == :finished
    @test any(r -> r.depth >= 2, replay.trace)
    @test length(replay.trace) == length(reference.trace)
    @test replay.memory == reference.memory
    @test replay.console == reference.console
    @test replay.timer_traps == reference.timer_traps
    for (a, b) in zip(replay.trace, reference.trace)
        @test a.depth == b.depth && a.name == b.name
        @test a.transcript.tokens == b.transcript.tokens && a.transcript.outcome == b.transcript.outcome
    end
    for stats in values(replay.stats)
        @test stats.requests > 0
        @test stats.exact == stats.requests
        @test stats.first_difference === nothing
        @test stats.outcome_differences == stats.outcomes_unknown == 0
        @test isempty(stats.faults)
    end
end

function wrong_driver(reference)
    memory = OS.machine_memory()
    function driver(tokens)
        if tokens[1] == OS.PUT && length(tokens) == 8
            return tokens[3] % 16 + 1  # change the low digit of STORE's data byte
        end
        k = OS.SERVICES[tokens[1]][2] + 1
        tr = first(OS.reference!(memory, :driver, tokens[1:k]))
        OS.Reference.replay(tr)(tokens)
    end
    system = OS.System(; models = Dict(:driver => driver))
    @test OS.run_system!(system) == :finished
    driver_stats = system.stats[:driver]
    puts = count(r -> r.transcript.tokens[1] == OS.PUT, reference.trace)
    @test driver_stats.requests - driver_stats.exact == puts > 0
    @test driver_stats.outcome_differences == driver_stats.outcomes_unknown == 0
    diff = driver_stats.first_difference
    @test diff.actual.tokens[1] == OS.PUT
    @test diff.actual.tokens != diff.shadow.tokens
    @test sum(stats.requests - stats.exact for stats in values(system.stats)) == puts
    @test system.console != reference.console
    @test system.memory[OS.at(OS.SPACE.driver, OS.CONSOLE_DOORBELL)] == 0
end

@testset "Soma system" begin
    reference = reference_workload()
    replay_workload(reference)
    wrong_driver(reference)

    @testset "Divergent SEND and fault propagation" begin
        # The first BACK has the wrong page digit. Its reply is still 00, but the
        # loader's shadow must stop without borrowing that reply. The SPAWN shadow
        # should still get the answer the live loader gave its sender, which is FAIL.
        image = OS.boot_image()
        tr = first(OS.reference!(copy(image), :loader, [OS.EXEC, 1, 1]; post = _ -> OS.hex(0, 2)))
        send = findfirst(==(OS.SEND), tr.tokens)
        script = tr.tokens[1:send+5]
        script[send + 3] = 2
        loader(tokens) = length(tokens) < length(script) ? script[length(tokens) + 1] : OS.PAD
        system = OS.System(; memory = image, models = Dict(:loader => loader))
        @test OS.serve_request!(system, [OS.SPAWN, 1]).outcome == :fail
        @test [r.depth for r in system.trace] == [0, 1, 2]
        @test system.stats[:process].exact == 1
        @test system.stats[:loader].faults == Dict(:malformed => 1)
        @test system.stats[:loader].outcomes_unknown == 1
        diff = system.stats[:loader].first_difference
        @test diff.shadow.outcome == :send_mismatch
        @test length(diff.shadow.tokens) == length(script)
        @test diff.shadow.tokens[send + 3] != diff.actual.tokens[send + 3]
        @test system.stats[:memory].exact == 1
        @test OS.process_result(system, 0).state == 0
    end

    @testset "Different reply" begin
        model(tokens) = (OS.REPLY, 1, 2)[length(tokens) - 4]
        system = OS.System(; models = Dict(:memory => model))
        @test OS.serve_request!(system, [OS.BACK, 1, 1, 1, 1]).outcome == 1
        @test system.stats[:memory].outcome_differences == 1
        @test system.stats[:memory].outcomes_unknown == 0
    end

    @testset "Illegal instruction and failed page-in" begin
        image = OS.boot_image()
        image[OS.at(OS.SPACE.disk, OS.ROW_BYTES)] = 0xff
        illegal = OS.System(; memory = image)
        @test OS.run_system!(illegal) == :finished
        @test OS.process_result(illegal, 0).code == 0xff

        full = OS.System()
        for frame in 0:OS.FRAMES-1
            full.memory[OS.at(OS.SPACE.memory, 0x203 | frame << 4)] = 1
        end
        @test OS.run_system!(full) == :finished
        @test OS.process_result(full, 0).code == 0xff
        @test only(r.transcript.outcome for r in full.trace if r.transcript.tokens[1] == OS.EVICT) == :fail
    end

    invalid = OS.choose((_, _) -> 99, [OS.TRAP, 1])
    @test invalid.outcome == :malformed
    @test occursin("<99>", OS.spell(invalid))
end
