# Train a transformer to be one agent of the operating system, and measure it.
#
#     julia --startup-file=no -t 4 train/agent.jl agent=<name> [D=32] [L=2] [H=4] [steps=1000]
#           [batch=128] [lr=3e-3] [seed=1] [every=250] [minutes=5] [tag=name] [n=2000]
#
# <name> is a key of OS.AGENTS (ref/os/): dispatcher, scheduler, process, memory, frame,
# cache, driver, loader, filesystem. The model sees transcripts from the agent's `sample`:
# random tables and a request, served by the reference, drawn afresh at every step. Where an
# agent has few distinct transcripts, the same ones come back again and again, and the "fresh
# samples" of the measurement below largely repeat training transcripts (the dispatcher has 9
# inputs; the process manager's evaluation overlapped training on 1,804 of 2,000 requests).
# So a score here measures generalisation only for agents with many possible inputs; see
# test/os-decisions.jl for scores on inputs training never saw. Only the agent's tokens are
# targets. A decision model is trained the same way; when it is
# measured, and when it runs, its choice is masked to the legal options (OS.legal).
#
# Training stops after `steps`, or after `minutes` of wall time, whichever comes first
# (today's budget is about five minutes on four threads). Every `every` steps: the fraction
# of tokens and of requests right on 512 held-out samples (greedy over the whole vocabulary,
# not masked, even for a decision), and the gene so far.
#
# At the end, on n fresh samples, teacher-forced (the reference's past, the model's greedy
# guess of each next token): tokens wrong by role, and requests not served exactly. Writes
# build/m2/<agent>-D<D>-L<L>-H<H>-s<seed>[-tag].gene and appends a line to build/m2/runs.tsv:
# name agent D L H parameters seed steps batch η seconds tokens-wrong tokens requests-wrong n

include("gene.jl")
include(joinpath(dirname(@__DIR__), "ref", "os", "OS.jl"))
using .OS, Statistics, LinearAlgebra
BLAS.set_num_threads(1)

setting(key, default) = (i = findfirst(startswith(key * "="), ARGS);
                         i === nothing ? default : parse(typeof(default), split(ARGS[i], '=')[2]))
word(key, default) = (i = findfirst(startswith(key * "="), ARGS); i === nothing ? default : String(split(ARGS[i], '=')[2]))

"""
    ℓ, Z̄ = surprise(Z, y, m, N)

The surprise at the targets y, summed over the columns m marks and divided by N, and its
gradient in Z (as in train/filesystem.jl).
"""
function surprise(Z, y, m, N)
    Z̄ = zero(Z)
    ℓ = zero(eltype(Z))
    for n in eachindex(y)
        m[n] || continue
        z = view(Z, :, n)
        top = maximum(z)
        s = sum(a -> exp(a - top), z)
        ℓ += log(s) - (z[y[n]] - top)
        @. Z̄[:, n] = exp(z - top) / s
        Z̄[y[n], n] -= 1
    end
    Z̄ ./= N
    ℓ / N, Z̄
end

"The columns of a batch in groups of similar length, each cut where its targets end."
function groups_by_length(m; size = 4)
    lengths = [something(findlast(view(m, :, b)), 1) for b in axes(m, 2)]
    order = sortperm(lengths)
    [(J, maximum(lengths[J])) for J in Iterators.partition(order, size)]
end

function ∇surprise(θ, x, y, m, c)
    N = count(m)
    parts = PicoGPT.without_blas_threads() do
        tasks = [Threads.@spawn begin
                     Z, back = gpt(θ, x[1:n, J], c)
                     ℓ, Z̄ = surprise(Z, vec(y[1:n, J]), vec(m[1:n, J]), N)
                     ℓ, back(Z̄)
                 end
                 for (J, n) in groups_by_length(m)]
        fetch.(tasks)
    end
    θ̄ = last(first(parts))
    for (_, g) in Iterators.drop(parts, 1)
        θ̄ .+= g
    end
    sum(first, parts), θ̄
end

"""
    guesses = predict(θ, c, transcripts, decision)

Teacher-forced greedy guesses: guesses[i][t] is the model's guess of token t + 1 of
transcript i given its first t tokens. For a decision, every guess at a position the agent
wrote is masked to the legal options.
"""
function predict(θ, c, trs, decision)
    out = Vector{Vector{Int}}(undef, length(trs))
    order = sortperm(length.(getfield.(trs, :tokens)))
    parts = collect(Iterators.partition(order, 32))
    PicoGPT.without_blas_threads() do
        Threads.@threads :dynamic for J in parts
            n = maximum(length(trs[j].tokens) for j in J) - 1
            x = fill(OS.PAD, n, length(J))
            for (b, j) in enumerate(J)
                k = length(trs[j].tokens) - 1
                x[1:k, b] = trs[j].tokens[1:k]
            end
            Z = first(gpt(θ, x, c))
            for (b, j) in enumerate(J)
                tr = trs[j]
                k = length(tr.tokens) - 1
                g = [argmax(view(Z, :, (b - 1) * n + t)) for t in 1:k]
                if decision
                    first_written = findfirst(tr.emitted)
                    if first_written !== nothing
                        request = tr.tokens[1:first_written-1]
                        for (i, allowed) in enumerate(OS.legal(request))
                            t = first_written - 1 + i - 1
                            g[t] = OS.masked_argmax(view(Z, :, (b - 1) * n + t), allowed)
                        end
                    end
                end
                out[j] = g
            end
        end
    end
    out
end

"""
    report = measure(θ, c, name; n, seed)

Teacher-forced errors on n fresh samples of agent `name`: tokens wrong by role, requests
not served exactly, and requests wrong by kind of request. A request is served exactly
when every token the agent writes is right given the reference's past; because the model
is greedy, it then serves that request, alone, exactly as the reference does.
"""
function measure(θ, c, name; n = 2000, seed = 20_000, io = stdout)
    rng = Xoshiro(seed)
    samples = [AGENTS[name].sample(rng) for _ in 1:n]
    trs, roles = first.(samples), last.(samples)
    guesses = predict(θ, c, trs, AGENTS[name].kind == :decision)
    total, bad, first_bad = Dict{Symbol, Int}(), Dict{Symbol, Int}(), Dict{Symbol, Int}()
    kinds = Dict{String, Vector{Int}}()
    for (tr, r, g) in zip(trs, roles, guesses)
        w = Int[]
        for t in 2:length(tr.tokens)
            tr.emitted[t] || continue
            total[r[t]] = get(total, r[t], 0) + 1
            if g[t - 1] != tr.tokens[t]
                bad[r[t]] = get(bad, r[t], 0) + 1
                push!(w, t)
            end
        end
        isempty(w) || (first_bad[r[first(w)]] = get(first_bad, r[first(w)], 0) + 1)
        key = WORDS[tr.tokens[1]] * (tr.outcome == :fail ? " fails" : " succeeds")
        v = get!(kinds, key, [0, 0]); v[1] += 1; v[2] += !isempty(w)
    end
    tokens, errors = sum(values(total)), sum(values(bad); init = 0)
    failed = sum(v[2] for v in values(kinds))
    @printf(io, "teacher-forced, %d fresh samples of %s: tokens wrong %d of %d (%.2e); requests wrong %d of %d (%.2e); %.1f agent tokens per request\n",
            n, name, errors, tokens, errors / tokens, failed, n, failed / n, tokens / n)
    @printf(io, "  %-8s %9s %8s %10s %12s\n", "role", "tokens", "wrong", "rate", "first wrong")
    for r in sort!(collect(keys(total)))
        @printf(io, "  %-8s %9d %8d %10.2e %12d\n", r, total[r], get(bad, r, 0), get(bad, r, 0) / total[r], get(first_bad, r, 0))
    end
    for key in sort!(collect(keys(kinds)))
        v = kinds[key]
        @printf(io, "  %-16s %6d requests, %5d wrong (%.2e)\n", key, v[1], v[2], v[2] / v[1])
    end
    (; errors, tokens, failed, n)
end

if abspath(PROGRAM_FILE) == @__FILE__
    const NAME = Symbol(word("agent", ""))
    haskey(AGENTS, NAME) || error("agent=<name> must be one of $(sort!(collect(keys(AGENTS))))")
    const D, L, H = setting("D", 32), setting("L", 2), setting("H", 4)
    const STEPS, SEED, B = setting("steps", 1000), setting("seed", 1), setting("batch", 128)
    const EVERY, MINUTES, N = setting("every", 250), setting("minutes", 5.0), setting("n", 2000)
    const TAG = (t = word("tag", ""); isempty(t) ? "" : "-" * t)
    const hyper = (η = setting("lr", 3e-3), ηmin = 1e-4, warmup = min(50, setting("steps", 1000) ÷ 10), β1 = 0.9, β2 = 0.95, ε = 1e-8, λ = 0.01, clip = 1.0)

    agent = AGENTS[NAME]
    c = Config(V = VOCABULARY, D = D, H = H, L = L, T = agent.limit - 1, F = 4D)
    rng = Xoshiro(SEED)
    θ = init(c, Float32; rng)
    opt = AdamW(θ; hyper.β1, hyper.β2, hyper.ε, λ = decay(c, hyper.λ))
    stem = joinpath(BUILD, "m2", "$(NAME)-D$(D)-L$(L)-H$(H)-s$(SEED)" * TAG)
    @printf("%s agent: D = %d, L = %d, H = %d, T = %d, %d parameters, seed %d, %d steps of %d, η = %g, %d threads, at most %.1f minutes\n",
            NAME, D, L, H, c.T, nparams(c), SEED, STEPS, B, hyper.η, Threads.nthreads(), MINUTES)
    flush(stdout)

    held = OS.batch(Xoshiro(10_000 + SEED), NAME, 512)
    started = time()
    done = 0
    for t in 1:STEPS
        x, y, m = OS.batch(rng, NAME, B)
        ℓ, θ̄ = ∇surprise(θ, x, y, m, c)
        update!(opt, θ, clip!(θ̄, hyper.clip),
                warmup_cosine(t; hyper.η, hyper.warmup, steps = STEPS, hyper.ηmin))
        global done = t
        late = time() - started > 60 * MINUTES
        if t % EVERY == 0 || t == STEPS || late
            x, y, m = held
            Z = first(gpt(θ, x, c))
            guess = reshape(map(argmax, eachcol(Z)), size(x))
            ok = (guess .== y) .& m
            served = vec(sum(ok; dims = 1)) .== vec(sum(m; dims = 1))
            @printf("step %5d  loss %.5f  tokens %.5f  requests %.4f  (unmasked; %.0f s)\n",
                    t, ℓ, count(ok) / count(m), mean(served), time() - started)
            flush(stdout)
            write_gene(stem * ".gene", Float64.(θ), c)
        end
        late && (println("stopped by the time limit after $t steps"); break)
    end
    seconds = time() - started
    println()
    R = measure(Float64.(θ), c, NAME; n = N)
    open(joinpath(BUILD, "m2", "runs.tsv"), "a") do io
        println(io, join((basename(stem), NAME, D, L, H, nparams(c), SEED, done, B, hyper.η,
                          round(Int, seconds), R.errors, R.tokens, R.failed, R.n), '\t'))
    end
end
