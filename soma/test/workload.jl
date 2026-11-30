# A scripted workload for the runner, and what the Julia model makes of it.
#
#     julia --startup-file=no -t 4 test/workload.jl gene N stem [seed=2026]
#
# One filesystem (Reference.mkfs, at least three files) and N requests (Reference.request),
# from Xoshiro(seed). The requests are drawn as the layout-free World is served, so they
# stay meaningful whatever the model does to its memory.
#
#   stem.work     what src/serve.asm reads: "SOMAWORK", N, the 4096 bytes, then N records
#                 of eight bytes (length, tokens counted from 0, zeros)
#   stem.expect   what it must write: the model (Float64 θ, greedy) run through
#                 Reference.run! on the same memory, request after request; then the
#                 final memory. Lines starting with # are notes, not compared.
#
# Notes: per request, whether the model's transcript is the reference's (the reference
# serving the same request on the same memory), and the smallest logit margin
# (top1 − top2) over every token the model emitted, so that a tie in argmax is no risk.

include(joinpath(dirname(@__DIR__), "train", "measure.jl"))     # read_gene, Reference, PicoGPT
using LinearAlgebra
BLAS.set_num_threads(min(4, Sys.CPU_THREADS))

const NAMES = [string.(0:15; base = 16); "OPEN"; "READ"; "CLOSE"; "LOAD"; "STORE"; "REPLY"; "FAIL"; "PAD"]

said(outcome) = outcome isa Int ? string(outcome; base = 16, pad = 2) : string(outcome)
line(k, tr) = "R $k $(said(tr.outcome)) | " * join(NAMES[tr.tokens], ' ')

function fnv1a(bytes)
    h = 0xcbf29ce484222325
    for b in bytes
        h = (h ⊻ b) * 0x00000100000001b3
    end
    h
end

function main(path, N, stem, seed)
    θ, c = read_gene(path)
    c.T ≥ LIMIT - 1 || error("the model's context T = $(c.T) is shorter than LIMIT − 1")
    rng = Xoshiro(seed)
    memory, world = mkfs(rng)
    while length(world.files) < 3
        memory, world = mkfs(rng)
    end
    start = copy(memory)
    requests = Vector{Vector{Int}}()
    for _ in 1:N
        r = request(rng, world)
        serve!(world, r)
        push!(requests, r)
    end

    open(stem * ".work", "w") do io
        write(io, "SOMAWORK", Int64(N), start)
        for r in requests
            record = zeros(UInt8, 8)
            record[1] = length(r)
            record[2:1+length(r)] = r .- 1
            write(io, record)
        end
    end

    # The model, as agent(θ, c) in train/measure.jl, also noting the margin of each choice.
    margin = Ref(Inf)
    where = Ref((0, 0))
    k = 0
    function model(tokens)
        z = view(first(gpt(θ, reshape(tokens, :, 1), c)), :, length(tokens))
        t = argmax(z)
        second = maximum(z[i] for i in eachindex(z) if i != t)
        if z[t] - second < margin[]
            margin[] = z[t] - second
            where[] = (k, length(tokens) + 1)
        end
        t
    end

    lines = String[]
    agree, tokens = 0, 0
    outcomes = Dict{Any, Int}()
    t0 = time()
    for (i, r) in enumerate(requests)
        k = i
        shadow = copy(memory)
        tr = run!(model, memory, r)
        ref = serve!(shadow, r)
        same = tr.tokens == ref.tokens && tr.outcome == ref.outcome && memory == shadow
        agree += same
        tokens += length(tr.tokens)
        outcomes[tr.outcome isa Int ? :reply : tr.outcome] = get(outcomes, tr.outcome isa Int ? :reply : tr.outcome, 0) + 1
        push!(lines, line(i, tr))
        same || push!(lines, "# request $i differs from the reference: " * line(i, ref))
    end
    seconds = time() - t0

    open(stem * ".expect", "w") do io
        @printf(io, "# %s, seed %d, %d requests, %d transcript tokens\n", path, seed, N, tokens)
        @printf(io, "# the model serves %d of %d requests exactly as the reference does\n", agree, N)
        @printf(io, "# smallest logit margin %.6g (request %d, token %d)\n", margin[], where[]...)
        foreach(l -> println(io, l), lines)
        println(io, "memory ", string(fnv1a(memory); base = 16, pad = 16))
        for a in 0:64:MEMORY-1
            println(io, "m ", string(a; base = 16, pad = 3), " ", bytes2hex(memory[a+1:a+64]))
        end
        println(io, "end ", N)
    end
    @printf("%s: %d requests, %d tokens; agrees with the reference on %d; outcomes %s; smallest margin %.6g at request %d token %d; Julia %.2f s per request\n",
            stem, N, tokens, agree, join(("$k $v" for (k, v) in sort!(collect(outcomes); by = string)), ", "),
            margin[], where[]..., seconds / N)
end

main(ARGS[1], parse(Int, ARGS[2]), ARGS[3], length(ARGS) ≥ 4 ? parse(Int, ARGS[4]) : 2026)
