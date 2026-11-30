# Train a transformer to be the filesystem agent, and measure how long it lasts.
#
#     julia --startup-file=no -t 16 train/filesystem.jl [D=64] [L=3] [H=4] [steps=4000] [seed=1]
#           [batch=256] [lr=2e-3] [data=fresh|pool] [every=500] [cap=2000] [tag=name]
#
# The model sees transcripts of the reference filesystem (ref/) and learns to write the
# agent's tokens. Every step draws a fresh batch: a new random filesystem and request per
# transcript, so no transcript is seen twice. Only the agent's tokens are targets.
#
# Every `every` steps: the fraction of tokens and of requests right on 1024 held-out
# samples, and the gene so far. At the end, the measurements of train/measure.jl: errors by
# role of token, and lifetimes on long workloads with the reference as shadow.
#
# Writes build/m1/fs-<shape>-s<seed>[-tag].gene and appends a line to build/m1/runs.tsv:
# name D L H parameters seed steps batch η seconds ε request-error p median-life mean-life
# runs-that-never-failed.

include("gene.jl")
include(joinpath(dirname(@__DIR__), "ref", "Reference.jl"))
using .Reference, Statistics

setting(key, default) = (i = findfirst(startswith(key * "="), ARGS);
                         i === nothing ? default : parse(typeof(default), split(ARGS[i], '=')[2]))
const D, L, H = setting("D", 64), setting("L", 3), setting("H", 4)
const STEPS, SEED, B = setting("steps", 4000), setting("seed", 1), setting("batch", 256)
const EVERY, CAP, TAG = setting("every", 500), setting("cap", 2000), (i = findfirst(startswith("tag="), ARGS); i === nothing ? "" : "-" * split(ARGS[i], '=')[2])
const DATA = (i = findfirst(startswith("data="), ARGS); i === nothing ? "fresh" : split(ARGS[i], '=')[2])
const hyper = (η = setting("lr", 2e-3), ηmin = 1e-4, warmup = 100, β1 = 0.9, β2 = 0.95, ε = 1e-8, λ = 0.01, clip = 1.0)

"""
    ℓ, Z̄ = surprise(Z, y, m, N)

The surprise at the targets y, summed over the columns m marks and divided by N, and its
gradient in Z: (softmax − onehot)/N on the marked columns, zero on the others.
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

# The columns of a batch in pairs of similar length, each pair cut where its targets end.
function pairs_by_length(m)
    lengths = [findlast(view(m, :, b)) for b in axes(m, 2)]
    order = sortperm(lengths)
    [(J, maximum(lengths[J])) for J in Iterators.partition(order, 2)]
end

"""
    ℓ, θ̄ = ∇surprise(θ, x, y, m, c)

The mean surprise at the marked targets of a batch and its gradient, each pair of
sequences on a thread of its own (as PicoGPT's ∇loss does).
"""
function ∇surprise(θ, x, y, m, c)
    N = count(m)
    parts = PicoGPT.without_blas_threads() do
        tasks = [Threads.@spawn begin
                     Z, back = gpt(θ, x[1:n, J], c)
                     ℓ, Z̄ = surprise(Z, vec(y[1:n, J]), vec(m[1:n, J]), N)
                     ℓ, back(Z̄)
                 end
                 for (J, n) in pairs_by_length(m)]
        fetch.(tasks)
    end
    θ̄ = last(first(parts))
    for (_, g) in Iterators.drop(parts, 1)
        θ̄ .+= g
    end
    sum(first, parts), θ̄
end

"""
    right, served = grade(θ, x, y, m, c)

Greedy predictions given a correct past: how many marked tokens are right, and for each
sequence whether all of them are. A request with every token right is one the model, left
alone, serves exactly as the reference does.
"""
function grade(θ, x, y, m, c)
    served = falses(size(x, 2))
    right = Threads.Atomic{Int}(0)
    PicoGPT.without_blas_threads() do
        @sync for (J, n) in pairs_by_length(m)
            Threads.@spawn begin
                Z = first(gpt(θ, x[1:n, J], c))
                guess = reshape(map(argmax, eachcol(Z)), n, length(J))
                ok = (guess .== y[1:n, J]) .& m[1:n, J]
                Threads.atomic_add!(right, count(ok))
                served[J] = vec(sum(ok; dims = 1)) .== vec(sum(m[1:n, J]; dims = 1))
            end
        end
    end
    right[], served
end

c = Config(V = VOCABULARY, D = D, H = H, L = L, T = LIMIT - 1, F = 4D)
rng = Xoshiro(SEED)
θ = init(c, Float32; rng)
opt = AdamW(θ; hyper.β1, hyper.β2, hyper.ε, λ = decay(c, hyper.λ))
stem = joinpath(BUILD, "m1", "fs-D$(D)-L$(L)-H$(H)-s$(SEED)" * (DATA == "fresh" ? "" : "-" * DATA) * TAG)
@printf("filesystem agent: D = %d, L = %d, H = %d, %d parameters, seed %d, %d steps of %d, η = %g, data %s, %d threads\n",
        D, L, H, nparams(c), SEED, STEPS, B, hyper.η, DATA, Threads.nthreads())
flush(stdout)

held = batch(Xoshiro(10_000 + SEED), 1024)          # never trained on
# fresh: a new random filesystem per sample. pool: B filesystems that live on (ref/traces.jl),
# warmed up by 2000 requests each before training, then renewed at a rate of 1/1000.
source = DATA == "pool" ? Pool(rng, B) : nothing
source === nothing || foreach(_ -> batch(source), 1:2000)
started = time()
for t in 1:STEPS
    x, y, m = source === nothing ? batch(rng, B) : batch(source)
    ℓ, θ̄ = ∇surprise(θ, x, y, m, c)
    update!(opt, θ, clip!(θ̄, hyper.clip),
            warmup_cosine(t; hyper.η, hyper.warmup, steps = STEPS, hyper.ηmin))
    if t % EVERY == 0 || t == STEPS
        right, served = grade(θ, held..., c)
        @printf("step %6d  loss %.6f  tokens %.6f  requests %.5f  (%.0f s)\n",
                t, ℓ, right / count(held[3]), mean(served), time() - started)
        flush(stdout)
        write_gene(stem * ".gene", Float64.(θ), c)
    end
end
seconds = time() - started

include("measure.jl")
println()
R = roles_report(θ, c)
life = life_report(θ, c, R.ε, R.k; cap = CAP)
flush(stdout)

open(joinpath(BUILD, "m1", "runs.tsv"), "a") do io
    println(io, join((basename(stem), D, L, H, nparams(c), SEED, STEPS, B, hyper.η, round(Int, seconds),
                      R.ε, R.request_error, life.p, median(life.life), mean(life.life),
                      count(==(CAP), life.life)), '\t'))
end
