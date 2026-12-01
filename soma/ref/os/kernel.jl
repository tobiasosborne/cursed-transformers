# The processor, console, trap entry and boot loop. Included by ref/os/OS.jl.
# Run the reference and replay checks with julia --startup-file=no test/os-system.jl.
#
# Details left open in ref/os/README.md:
# - An out-of-range data address, invalid SYS number or invalid fetch is illegal. A
#   taken branch must have an even target within the process's 64 bytes.
# - FAULT chosen for a trap other than a page fault gets page 0. An illegal
#   instruction or a failed FAULT sends EXIT ff directly, then asks for a pick.
# - A failed byte syscall (including SPAWN) sets F and leaves acc alone. A SPAWN
#   reply outside the pid range is a failure for the caller. A valid reply clears F.
# - Only executed instructions use up a slice. The budget counts instruction
#   attempts and timer traps, so even repeated faults and misrouted timers are bounded.
# - A stopped shadow has no outcome to compare. Its partial transcript is retained.
# - A doorbell with no current process is cleared without emitting a byte.

const AGENT_ORDER = (:dispatcher, :scheduler, :process, :memory, :frame, :cache,
                     :filesystem, :driver, :loader)
const STEP_BUDGET = 256
const ROW_BYTES = 16
const USER_BYTES = 4 * ROW_BYTES

const OP_SYS, OP_LDI, OP_LD, OP_ST, OP_ADD, OP_ADDI, OP_JMP, OP_JF, OP_JNZ = 0:8

Base.@kwdef mutable struct Context
    pc::Int = 0
    acc::Int = 0
    failed::Bool = false
end

struct RequestRecord
    depth::Int
    name::Symbol
    transcript::Transcript
end

struct RequestDifference
    index::Int
    actual::Transcript
    shadow::Transcript
end

Base.@kwdef mutable struct RequestStats
    requests::Int = 0
    exact::Int = 0
    outcome_differences::Int = 0
    outcomes_unknown::Int = 0
    faults::Dict{Symbol, Int} = Dict{Symbol, Int}()
    first_difference::Union{Nothing, RequestDifference} = nothing
end

mutable struct System
    memory::Vector{UInt8}
    contexts::Vector{Context}
    console::Vector{Vector{UInt8}}
    agents::Dict{Symbol, Any}
    shadow::Bool
    stats::Dict{Symbol, RequestStats}
    trace::Vector{RequestRecord}
    current::Union{Nothing, Int}
    slice::Int
    steps::Int
    timer_traps::Int
    status::Symbol
end

"""
    System(; memory = boot_image(), models = Dict(), shadow = !isempty(models))

Make a machine from a copy of the boot image. Each agent can be `:reference` or
a function. Procedure functions take tokens, and decision functions also take
the allowed choices. Agents left out use their references.
"""
function System(; memory = boot_image(), models = Dict(), shadow = !isempty(models))
    length(memory) == SPACES * PAGE || throw(DimensionMismatch("a machine has $(SPACES * PAGE) bytes"))
    all(name -> name in AGENT_ORDER, keys(models)) || throw(ArgumentError("unknown agent name"))
    agents = Dict{Symbol, Any}(name => get(models, name, :reference) for name in AGENT_ORDER)
    System(copy(memory), [Context() for _ in 1:PIDS], [UInt8[] for _ in 1:PIDS], agents, shadow,
           Dict(name => RequestStats() for name in AGENT_ORDER), RequestRecord[],
           nothing, 0, 0, 0, :unbooted)
end

function console_store!(memory, output, space, address)
    space == SPACE.driver && address == CONSOLE_DOORBELL || return
    bell = at(space, CONSOLE_DOORBELL)
    memory[bell] == 1 || return
    output === nothing || push!(output, memory[at(space, CONSOLE_DATA)])
    memory[bell] = 0
end

struct SendAnswer
    position::Int
    request::Vector{Int}
    reply::Vector{Int}
end

struct ShadowSendMismatch <: Exception end

function shadow_request!(memory, name, request, sends)
    next_send = 0
    function replay_post(r)
        next_send += 1
        next_send <= length(sends) || throw(ShadowSendMismatch())
        entry = sends[next_send]
        entry.position == length(scribe.tokens) && entry.request == r || throw(ShadowSendMismatch())
        entry.reply
    end
    stored(space, address) = console_store!(memory, nothing, space, address)
    scribe = Scribe(memory, name, request; post = replay_post, stored)
    try
        first(reference!(scribe))
    catch e
        e isa ShadowSendMismatch || rethrow()
        transcript(scribe, :send_mismatch)
    end
end

function compare!(stats, index, actual, shadow)
    if shadow.outcome == :send_mismatch
        stats.outcomes_unknown += 1
    else
        stats.outcome_differences += actual.outcome != shadow.outcome
        if actual.tokens == shadow.tokens && actual.outcome == shadow.outcome
            stats.exact += 1
            return
        end
    end
    if stats.first_difference === nothing || index < stats.first_difference.index
        stats.first_difference = RequestDifference(index, actual, shadow)
    end
end

"""
    serve_request!(system, request, depth = 0) -> Transcript

Route one request and all of its SENDs. The trace is indexed as requests begin,
so a sender precedes all of its descendants. Each shadow runs against the live
memory from just before its own request and replays only the sender's direct SENDs.
"""
function serve_request!(system, request, depth = 0)
    service = request[1]
    name = SERVICES[service][1]
    agent = AGENTS[name]
    if service in (PICK, FRAME, EVICT)
        request = [service; present(system.memory, service) .+ 1]
    end
    stats = system.stats[name]
    stats.requests += 1
    index = length(system.trace) + 1
    push!(system.trace, RequestRecord(depth, name, Transcript(request, falses(length(request)), :pending)))

    before = system.shadow ? copy(system.memory) : nothing
    sends = SendAnswer[]
    tokens_in_flight = request
    function post(r)
        reply = answer(serve_request!(system, r, depth + 1).outcome)
        system.shadow && push!(sends, SendAnswer(length(tokens_in_flight), r, reply))
        reply
    end
    output = system.current === nothing ? nothing : system.console[system.current + 1]
    stored(space, address) = console_store!(system.memory, output, space, address)
    model = system.agents[name]
    actual = if model === :reference
        scribe = Scribe(system.memory, name, request; post, stored)
        tokens_in_flight = scribe.tokens
        first(reference!(scribe))
    elseif agent.kind == :decision
        tr = choose(model, request)
        if tr.outcome isa Int
            remember!(system.memory, request, tr.tokens[length(request)+1:end])
        end
        tr
    else
        function next_token(tokens)
            tokens_in_flight = tokens
            model(tokens)
        end
        run!(next_token, system.memory, name, request; post, stored, limit = agent.limit)
    end

    system.trace[index] = RequestRecord(depth, name, actual)
    if actual.outcome in (:malformed, :overrun, :forbidden)
        stats.faults[actual.outcome] = get(stats.faults, actual.outcome, 0) + 1
    end
    if before !== nothing
        compare!(stats, index, actual, shadow_request!(before, name, request, sends))
    end
    actual
end

function pick!(system)
    outcome = serve_request!(system, [PICK]).outcome
    if outcome isa Int
        system.current, system.slice = outcome >> 4, outcome & 15
    else
        system.current, system.slice = nothing, 0
        system.status = :finished
    end
end

function spawn!(system, program)
    pid = serve_request!(system, [SPAWN, (program & 15) + 1]).outcome
    pid isa Int && 0 <= pid < PIDS || return :fail
    system.contexts[pid + 1] = Context()
    pid
end

function exit_process!(system, pid, code)
    serve_request!(system, [EXIT; pid + 1; hex(code, 2)])
    pick!(system)
end

function trap!(system, code; page = 0)
    pid = system.current
    ctx = system.contexts[pid + 1]
    a = ctx.acc
    low = (a & 15) + 1
    service = serve_request!(system, [TRAP, code + 1]).outcome
    if service == PICK
        pick!(system)
    elseif service == EXIT
        exit_process!(system, pid, a)
    elseif service == FAULT
        outcome = serve_request!(system, [FAULT, pid + 1, page + 1]).outcome
        outcome isa Int || exit_process!(system, pid, 0xff)
    else
        outcome = if service == SPAWN
            spawn!(system, a)
        elseif service == OPEN
            serve_request!(system, [OPEN; pid + 1; hex(a, 2)]).outcome
        elseif service == READ || service == CLOSE
            serve_request!(system, [service, pid + 1, low]).outcome
        elseif service == PUT
            serve_request!(system, [PUT; hex(a, 2)]).outcome
        else
            :fail
        end
        ctx.failed = !(outcome isa Int)
        ctx.failed || (ctx.acc = outcome)
    end
end

"A host index for a virtual byte, or nothing if its page is absent."
function physical_address(system, pid, address)
    page, offset = divrem(address, ROW_BYTES)
    entry = system.memory[at(SPACE.memory, pid << 4 | page)]
    0x10 <= entry < 0x10 + FRAMES || return nothing
    at(SPACE.frames, (Int(entry) & 15) * ROW_BYTES + offset)
end

valid_pc(pc) = 0 <= pc < USER_BYTES && iseven(pc)

function instruction!(system)
    pid = system.current
    ctx = system.contexts[pid + 1]
    pc = ctx.pc
    valid_pc(pc) || return exit_process!(system, pid, 0xff)
    fetch = physical_address(system, pid, pc)
    fetch === nothing && return trap!(system, 7; page = pc ÷ ROW_BYTES)
    op, arg = Int(system.memory[fetch]), Int(system.memory[fetch + 1])
    op <= OP_JNZ || return exit_process!(system, pid, 0xff)
    op == OP_SYS && arg > 6 && return exit_process!(system, pid, 0xff)

    data = nothing
    if op in (OP_LD, OP_ST, OP_ADD)
        arg < USER_BYTES || return exit_process!(system, pid, 0xff)
        data = physical_address(system, pid, arg)
        data === nothing && return trap!(system, 7; page = arg ÷ ROW_BYTES)
    end
    jump = op == OP_JMP || (op == OP_JF && ctx.failed) || (op == OP_JNZ && ctx.acc != 0)
    jump && !valid_pc(arg) && return exit_process!(system, pid, 0xff)

    ctx.pc = jump ? arg : pc + 2
    system.slice -= 1
    if op == OP_SYS
        trap!(system, arg)
    elseif op == OP_LDI
        ctx.acc = arg
    elseif op == OP_LD
        ctx.acc = system.memory[data]
    elseif op == OP_ST
        system.memory[data] = ctx.acc
    elseif op == OP_ADD
        ctx.acc = (ctx.acc + system.memory[data]) & 255
    elseif op == OP_ADDI
        ctx.acc = (ctx.acc + arg) & 255
    end
    nothing
end

"""
    run_system!(system; budget = STEP_BUDGET) -> status

Boot if needed and run up to the total step budget. The status is `:finished`
if there was no next pick, or `:step_budget` if the processor reached the limit.
"""
function run_system!(system; budget = STEP_BUDGET)
    budget >= 0 || throw(ArgumentError("step budget must be nonnegative"))
    if system.status == :unbooted
        spawn!(system, 0)
        pick!(system)
    end
    while system.current !== nothing && system.steps < budget
        system.steps += 1
        if system.slice == 0
            system.timer_traps += 1
            trap!(system, 8)
        else
            instruction!(system)
        end
    end
    system.status = system.current === nothing ? :finished : :step_budget
end

function process_result(system, pid)
    state = system.memory[at(SPACE.process, pid << 4)]
    code = state == 2 ? Int(system.memory[at(SPACE.process, pid << 4 | 2)]) : nothing
    (; state, output = system.console[pid + 1], code)
end
