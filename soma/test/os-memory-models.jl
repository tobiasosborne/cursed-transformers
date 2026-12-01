# How the trained memory manager and its head FRAME do (ref/os/memory.jl), case by case.
#
#     julia --startup-file=no -t 4 test/os-memory-models.jl [memory=results/m2/memory.gene]
#           [frame=results/m2/frame.gene] [n=2000]
#
# The memory manager: teacher-forced (the reference's past, the model's greedy guess of
# each next token), on the same n fresh samples train/agent.jl measures (seed 20000), with
# the requests wrong counted by case. The case is read from the transcript itself:
#
#     BACK, FREE
#     FAULT, a free frame              FRAME answered a frame, DISK 0 0
#     FAULT, eviction                  FRAME answered FAIL, EVICT a frame, DISK 0 0
#     FAULT fails, no victim           FRAME and EVICT both answered FAIL
#     FAULT fails, DISK (free frame)   DISK answered FAIL or a reply other than 0 0
#     FAULT fails, DISK (eviction)
#
# The head FRAME: every one of the 255 masks with at least one free frame, the model's
# choice masked to the legal frames as it runs; reported for all 255 and for the 247 with
# more than one free frame (the other 8 leave one legal choice, which the mask forces).

include(joinpath(dirname(@__DIR__), "train", "agent.jl"))      # OS, predict, the model
using Random, Printf

setting_path(key, default) = (i = findfirst(startswith(key * "="), ARGS);
                              i === nothing ? default : String(split(ARGS[i], '='; limit = 2)[2]))
const ROOT = dirname(@__DIR__)

"A gene as train/gene.jl writes it: θ and the model's shape."
function load_gene(path)
    open(path) do io
        String(read(io, 8)) == "SOMAGENE" || error("$path is not a gene")
        V, D, H, F, L, T, p = read!(io, Vector{Int64}(undef, 7))
        read!(io, Vector{Float64}(undef, p)), Config(V, D, H, L, T, F)
    end
end

function fault_case(tr)
    t = tr.tokens
    evict = EVICT in t
    disk = findfirst(==(DISK), t)
    disk === nothing && return "FAULT fails, no victim"
    tr.outcome == :fail && return evict ? "FAULT fails, DISK (eviction)" : "FAULT fails, DISK (free frame)"
    evict ? "FAULT, eviction" : "FAULT, a free frame"
end
memory_case(tr) = tr.tokens[1] == FAULT ? fault_case(tr) : OS.WORDS[tr.tokens[1]]

let path = joinpath(ROOT, setting_path("memory", "results/m2/memory.gene")), n = parse(Int, setting_path("n", "2000"))
    θ, c = load_gene(path)
    rng = Xoshiro(20_000)
    trs = [first(AGENTS[:memory].sample(rng)) for _ in 1:n]
    guesses = predict(θ, c, trs, false)
    cases = Dict{String, Vector{Int}}()          # requests, requests wrong, tokens, tokens wrong
    for (tr, g) in zip(trs, guesses)
        written = [t for t in 2:length(tr.tokens) if tr.emitted[t]]
        wrong = count(t -> g[t - 1] != tr.tokens[t], written)
        v = get!(cases, memory_case(tr), zeros(Int, 4))
        v .+= (1, wrong > 0, length(written), wrong)
    end
    println("memory manager ($(basename(path))), teacher-forced, $n fresh samples (seed 20000):")
    @printf("  %-32s %18s %22s\n", "case", "requests wrong", "tokens wrong")
    for k in sort!(collect(keys(cases)))
        v = cases[k]
        @printf("  %-32s %8d of %6d %10d of %8d\n", k, v[2], v[1], v[4], v[3])
    end
    total = sum(values(cases))
    @printf("  %-32s %8d of %6d %10d of %8d\n", "all", total[2], total[1], total[4], total[3])
end

let path = joinpath(ROOT, setting_path("frame", "results/m2/frame.gene"))
    θ, c = load_gene(path)
    masks = [[(m >> f) & 1 for f in 0:7] for m in 0:254]  # 255: all but the full one
    trs = [first(reference!(machine_memory(), :frame, [FRAME; u .+ 1])) for u in masks]
    guesses = predict(θ, c, trs, true)
    right = [g[end] == tr.tokens[end] for (tr, g) in zip(trs, guesses)]
    choices = [count(==(0), u) for u in masks]
    println("frame head ($(basename(path))), masked to the legal frames, every mask with a free frame:")
    @printf("  all masks                       %4d right of %d\n", count(right), length(right))
    @printf("  more than one free frame        %4d right of %d\n", count(right[choices .> 1]), count(choices .> 1))
    @printf("  one free frame (forced)         %4d right of %d\n", count(right[choices .== 1]), count(choices .== 1))
end
