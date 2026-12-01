# Four small agents' genes on every input they can be given, and how many of those inputs
# training already saw: the dispatcher, the scheduler and the cache manager (decisions) and
# the driver (a procedure). ref/os/README.md is the contract.
#
#     julia --startup-file=no -t 4 test/os-decisions.jl [genes=results/m2] [agents=scheduler,cache]
#
# It loads genes, so on a shared machine run it through the slot lock. A minute or two.
#
# Distinct inputs: TRAP c, c 0…8 (9); PICK c s0…s7 with c 0…7, each s 0…2 and at least one
# process ready (8 × (3^8 − 2^8) = 50,440); EVICT h e0…e7 with h 0…7 and at least one frame
# takeable (8 × 255 = 2,040); PUT c c (256) and DISK b b f (256 × 8 = 2,048). With no legal
# option the fixed layer answers FAIL and the model is not asked, so those are not inputs.
#
# Seen by training: the training run is replayed from its log (results/m2/logs/<agent>.log:
# seed, steps done, batch): the same random stream (first the initial weights, then
# `sample` once per transcript, steps × batch times), and the distinct requests counted.
#
# Scored exhaustively, every input, exactly as the system runs the gene: a decision through
# `choose` with the masked argmax (train/models.jl), a procedure free-running through `run!`;
# compared with the reference's transcript (and, for the driver, memory). A decision input
# is *forced* when the mask leaves one option (for the scheduler: one ready pid; the slice
# always has fifteen), else it has more than one option. Errors are split between inputs
# training saw and inputs it did not.

include(joinpath(dirname(@__DIR__), "ref", "os", "OS.jl"))
include(joinpath(dirname(@__DIR__), "train", "models.jl"))   # read_gene, init, the models
using .OS, Random, Printf, LinearAlgebra
using .OS.Reference: hex
BLAS.set_num_threads(1)

argument(key, default) = (i = findfirst(startswith(key * "="), ARGS);
                          i === nothing ? default : String(split(ARGS[i], '='; limit = 2)[2]))
const GENES = argument("genes", joinpath(dirname(@__DIR__), "results", "m2"))
const NAMES = Symbol.(split(argument("agents", "dispatcher,scheduler,cache,driver"), ','))

"Every input of an agent, as its request tokens."
function inputs(name)
    name == :dispatcher && return [[TRAP, c + 1] for c in 0:8]
    name == :scheduler && return [[PICK, c + 1, (s .+ 1)...] for c in 0:7
                                  for s in (digits(k; base = 3, pad = 8) for k in 0:3^8-1)
                                  if any(==(1), s)]
    name == :cache && return [[EVICT, h + 1, (digits(k; base = 2, pad = 8) .+ 1)...]
                              for h in 0:7 for k in 1:255]
    name == :driver && return [[[PUT; hex(v, 2)] for v in 0:255];
                               [[DISK; hex(b, 2); f + 1] for b in 0:255 for f in 0:7]]
end

"The distinct requests training saw, replayed from the training log, and the run's size."
function training_inputs(name, c)
    log = read(joinpath(GENES, "logs", "$name.log"), String)
    m = match(r"seed (\d+), \d+ steps of (\d+)", log)
    seed, B = parse(Int, m[1]), parse(Int, m[2])
    done = maximum(parse(Int, x[1]) for x in eachmatch(r"(?m)^step\s+(\d+)", log))
    rng = Xoshiro(seed)
    init(c, Float32; rng)                 # training drew its initial weights first
    seen = Set{Vector{Int}}()
    for _ in 1:done*B
        tr = first(AGENTS[name].sample(rng))
        push!(seen, tr.tokens[1:findfirst(tr.emitted)-1])
    end
    seen, done, B
end

"Memory for the driver: a disk of random bytes (block 00 zeros) and frames full of other bytes."
function driver_memory(rng)
    memory = machine_memory()
    disk = at(SPACE.disk, 0)
    memory[disk+16:disk+PAGE-1] = rand(rng, UInt8, PAGE - 16)
    frames = at(SPACE.frames, 0)
    memory[frames:frames+127] = rand(rng, 0x01:0xff, 128)
    memory
end

"""
One input scored as the system runs it: (wrong, forced, first token wrong). For the
scheduler the first token is the pid, the second the slice.
"""
function score(name, model, request, rng)
    agent = AGENTS[name]
    if agent.kind == :decision
        expected = first(reference!(machine_memory(), name, request))
        actual = choose(model, request)
        forced = length(first(legal(request))) == 1
        n = length(request)
        (actual.tokens != expected.tokens, forced, actual.tokens[n+1] != expected.tokens[n+1])
    else
        memory = driver_memory(rng)
        m1, m2 = copy(memory), copy(memory)
        expected = first(reference!(m1, name, request))
        actual = OS.run!(model, m2, name, request; limit = agent.limit)
        (actual.tokens != expected.tokens || actual.outcome != expected.outcome || m1 != m2,
         false, false)
    end
end

pc(a, b) = @sprintf("%.1f%%", 100a / b)

function report(name)
    path = joinpath(GENES, "$name.gene")
    θ, c = read_gene(path)
    agent = AGENTS[name]
    model = agent.kind == :decision ? decision_model(θ, c) : procedure_model(θ, c)
    all_inputs = inputs(name)
    seen, done, B = training_inputs(name, c)
    known = [r in seen for r in all_inputs]
    @assert issubset(seen, Set(all_inputs)) "training saw inputs outside the domain"
    results = Vector{NTuple{3, Bool}}(undef, length(all_inputs))
    Threads.@threads for k in eachindex(all_inputs)
        results[k] = score(name, model, all_inputs[k], Xoshiro(k))
    end
    @printf("%s (%s, %d parameters): %d distinct inputs; training saw %d of them (%s) in %d samples (%d steps of %d)\n",
            name, basename(path), length(θ), length(all_inputs), count(known),
            pc(count(known), length(all_inputs)), done * B, done, B)
    groups = if name == :driver
        [("PUT", [r[1] == PUT for r in all_inputs]), ("DISK", [r[1] == DISK for r in all_inputs])]
    elseif name == :dispatcher
        [("one trap code", trues(length(all_inputs)))]
    else
        forced = [r[2] for r in results]
        # The scheduler's slice is always a choice of fifteen; only its pid can be forced.
        name == :scheduler ? [("one ready pid", forced), ("several ready pids", .!forced)] :
                             [("forced (1 option)", forced), ("more than 1 option", .!forced)]
    end
    @printf("  exhaustive, as run:  %-20s %7s %7s %7s %12s %7s %12s\n",
            "", "inputs", "wrong", "seen", "seen wrong", "unseen", "unseen wrong")
    for (label, in_group) in [groups; [("all", trues(length(all_inputs)))]]
        wrong = [r[1] for r in results] .& in_group
        @printf("                       %-20s %7d %7d %7d %12d %7d %12d\n", label,
                count(in_group), count(wrong), count(known .& in_group), count(wrong .& known),
                count(.!known .& in_group), count(wrong .& .!known))
    end
    if name == :scheduler
        pid_wrong = count(r[3] for r in results)
        @printf("  of the scheduler's wrong inputs, pid wrong %d, only the slice wrong %d\n",
                pid_wrong, count(r[1] for r in results) - pid_wrong)
    end
    println()
end

for name in NAMES
    report(name)
    flush(stdout)
end
