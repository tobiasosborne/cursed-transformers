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
    @test reference.steps == length(reference.processor_trace)
    @test reference.timer_traps == count(r -> r.timer, reference.processor_trace)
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
    requests(service) = [r.transcript for r in trace if r.transcript.tokens[1] == service]
    @test [tr.tokens[2] for tr in requests(OS.SPAWN)] == collect(1:5)
    @test [tr.outcome for tr in requests(OS.SPAWN)] == collect(0:4)
    @test count(tr -> tr.tokens[2] == 7, requests(OS.TRAP)) == 6
    @test count(tr -> tr.tokens[2] == 9, requests(OS.TRAP)) == reference.timer_traps
    @test [(tr.tokens[2] - 1, tr.tokens[3] - 1) for tr in requests(OS.FAULT) if tr.tokens[3] >= 3] ==
        [(1, 2), (2, 2), (2, 3)]
    @test count(tr -> tr.tokens[2:3] == [1, 1] && tr.outcome == 0, requests(OS.DISK)) == 3
    @test [tr.outcome for tr in requests(OS.READ)] == [Int.(codeunits(OS.CAT_BYTES)); :fail]
    @test only(requests(OS.CLOSE)).outcome == 0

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
    @test replay.processor_trace == reference.processor_trace
    for (a, b) in zip(replay.trace, reference.trace)
        @test a.depth == b.depth && a.name == b.name
        @test a.transcript.tokens == b.transcript.tokens && a.transcript.outcome == b.transcript.outcome
    end
    for stats in values(replay.stats)
        @test stats.requests > 0
        @test stats.exact == stats.requests
        @test stats.invoked_exact == stats.invoked == stats.requests - stats.declined
        @test stats.declined_exact == stats.declined
        @test stats.multiple_exact == stats.multiple <= stats.invoked
        @test stats.first_difference === nothing
        @test stats.outcome_differences == stats.outcomes_unknown == stats.reference_undefined == 0
        @test isempty(stats.faults)
    end
    @test replay.stats[:scheduler].declined == 1
    @test 0 < replay.stats[:scheduler].multiple < replay.stats[:scheduler].invoked
    @test replay.stats[:frame].declined > 0
    @test 0 < replay.stats[:frame].multiple < replay.stats[:frame].invoked
    @test sum(s.requests for s in values(replay.service_stats)) == length(replay.trace)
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

    @testset "Seeded workloads" begin
        @test OS.workload(0).image == OS.boot_image()
        for seed in 1:8
            work = OS.workload(seed)
            @test work == OS.workload(seed)
            @test work.image != OS.boot_image()
            system = OS.System(; memory = work.image)
            @test OS.run_system!(system) == :finished
            for (pid, (output, code)) in enumerate(work.expected)
                @test OS.process_result(system, pid - 1) == (; state = 0x02, output, code)
            end
            @test count(r -> r.transcript.tokens[1:2] == [OS.TRAP, 7], system.trace) == work.yields
        end
    end

    @testset "Corrupted filesystem offset and undefined reference" begin
        memory = OS.machine_memory()
        fs = OS.SPACE.filesystem
        memory[OS.at(fs, 0x200)] = 0x10
        memory[OS.at(fs, 0x300)] = 0xff
        memory[OS.at(fs, 0x10f)] = 0x25
        memory[OS.at(fs, 0x25f)] = 0xa2
        req = [OS.READ, 1, 1]
        tr = first(OS.reference!(copy(memory), :filesystem, req))
        models = Dict(:filesystem => OS.Reference.replay(tr))
        system = OS.System(; memory, models)
        @test OS.serve_request!(system, req).outcome == 0xa2
        @test system.memory[OS.at(fs, 0x300)] == 0
        @test system.stats[:filesystem].invoked_exact == 1
        @test system.stats[:filesystem].reference_undefined == 0

        fs_agent = OS.AGENTS[:filesystem]
        function sometimes_undefined(scribe)
            if scribe.memory[OS.at(fs, 0x300)] == 0xff
                OS.emit!(scribe, :op => OS.LOAD)
                throw(InexactError(:trunc, UInt8, 256))
            end
            fs_agent.serve(scribe)
        end
        OS.register!(OS.Agent(fs_agent.name, fs_agent.kind, fs_agent.limit,
                              sometimes_undefined, fs_agent.sample))
        try
            system = OS.System(; memory, models)
            @test OS.serve_request!(system, req).outcome == 0xa2
            @test OS.serve_request!(system, [OS.PUT; OS.hex(0x55, 2)]).outcome == 0
            stats = system.stats[:filesystem]
            @test stats.reference_undefined == stats.outcomes_unknown == 1
            @test stats.first_difference.shadow.tokens == [req; OS.LOAD]
            @test stats.first_difference.shadow.outcome == :reference_undefined
        finally
            OS.register!(fs_agent)
        end
    end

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

    @testset "Nested decisions with different presented digits" begin
        for service in (OS.FRAME, OS.EVICT)
            image = OS.machine_memory()
            flags = ones(UInt8, OS.FRAMES)
            flags[1:2] .= service == OS.FRAME ? 0 : 1
            for f in 0:OS.FRAMES-1
                image[OS.at(OS.SPACE.memory, 0x203 | f << 4)] = flags[f+1]
            end
            image[OS.at(OS.SPACE.memory, 0x202)] = 0x37
            image[OS.at(OS.SPACE.memory, 0x212)] = 0x48
            request = [OS.FAULT, 1, 1]
            # Replace the first LOAD and its answer with a STORE, so the SEND
            # is at the same position but presents different frame information.
            store = service == OS.FRAME ? [3, 0, 1] : [2, 0, 0]
            script = [request; OS.STORE; 3; 1; store .+ 1; OS.SEND; OS.FRAME]
            if service == OS.EVICT
                append!(script, [OS.FAIL, OS.SEND, OS.EVICT])
            end
            append!(script, [OS.hex(1, 2); OS.REPLY; OS.hex(0, 2)])
            model(tokens) = script[length(tokens) + 1]
            system = OS.System(; memory = image, models = Dict(:memory => model))
            @test OS.serve_request!(system, request).outcome == 0
            @test system.trace[end].transcript.tokens[1] == service
            @test system.trace[end].transcript.outcome == 1
            @test system.stats[:memory].outcomes_unknown == 1
            @test system.stats[:memory].first_difference.shadow.outcome == :send_mismatch
            @test system.stats[:memory].first_difference.shadow.tokens[end] == service
        end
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

    @testset "A store to a disk-backed page is illegal after the walk" begin
        image = OS.boot_image()
        code = OS.at(OS.SPACE.disk, OS.ROW_BYTES)
        image[code:code+3] = [OS.OP_LDI, 0xab, OS.OP_ST, 0x10]
        data = OS.at(OS.SPACE.disk, 2 * OS.ROW_BYTES)
        image[data] = 0x42
        system = OS.System(; memory = image)
        @test OS.run_system!(system) == :finished
        @test OS.process_result(system, 0).code == 0xff
        tries = [r for r in system.processor_trace if r.opcode == OS.OP_ST]
        @test length(tries) == 2
        @test tries[1].fault_page == 1
        @test tries[2].operand == 0x10 && tries[2].fault_page === nothing
        @test system.memory[OS.at(OS.SPACE.frames, 0x10)] == system.memory[data] == 0x42
    end

    @testset "Misrouted FAULT on a present page" begin
        dispatch(tokens, _) = OS.digit(tokens[2]) in (6, 8) ? OS.FAULT : OS.DISPATCH[tokens[2]]
        image = OS.boot_image()
        code = OS.at(OS.SPACE.disk, OS.ROW_BYTES)
        image[code:code+9] = [OS.OP_LDI, 0xaa, OS.OP_SYS, 6, OS.OP_JF, 6,
                              OS.OP_LDI, 0x42, OS.OP_SYS, 0]
        system = OS.System(; memory = image, models = Dict(:dispatcher => dispatch))
        @test OS.run_system!(system; budget = 5) == :step_budget
        @test system.steps == 5 && frames_agree(system)
        branch = only(r for r in system.processor_trace if r.opcode == OS.OP_JF)
        @test branch.failed && branch.acc == 0xaa
        @test system.contexts[1].failed && system.contexts[1].acc == 0x42
        @test OS.run_system!(system) == :finished
        @test system.timer_traps == 1
        @test system.service_stats[OS.FAULT].requests == 1
        @test OS.process_result(system, 0).code == 0x42
        @test frames_agree(system)
    end

    invalid = OS.choose((_, _) -> 99, [OS.TRAP, 1])
    @test invalid.outcome == :malformed
    @test occursin("<99>", OS.spell(invalid))
end
