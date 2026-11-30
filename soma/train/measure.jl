# How well a trained filesystem agent does, and how it goes wrong.
#
#     julia --startup-file=no -t 16 train/measure.jl build/m1/<name>.gene [cap=2000] [runs=256] [seed=1]
#
# Included by train/filesystem.jl as well. Every measurement is greedy (temperature 0).
#
#   roles       teacher-forced: for each role of token (see ref/fs.jl), the fraction wrong;
#               and for each request served wrongly, the role of its first wrong token.
#   lifetime    a long workload on one filesystem with the reference as shadow. Because the
#               model is deterministic, it serves a request exactly as the reference does if
#               and only if it predicts every one of the reference's tokens given the
#               reference's past. So the shadow alone runs the workload, and all its
#               transcripts are graded in batches: the *strict lifetime* is the number of
#               requests before the first one not served exactly. The *free lifetime*, the
#               model running alone until its reply or memory differs, is never shorter;
#               it is measured on a few runs to see how much the two differ.

isdefined(@__MODULE__, :write_gene) || include("gene.jl")
isdefined(@__MODULE__, :Reference) || include(joinpath(dirname(@__DIR__), "ref", "Reference.jl"))
using .Reference, Statistics, Random, Printf

const ROLES = (:op, :const, :copy, :count, :carry, :decide)

"""
    θ, c = read_gene(path)

A model written by `write_gene`.
"""
function read_gene(path)
    open(path) do io
        String(read(io, 8)) == "SOMAGENE" || error("$path is not a gene")
        V, D, H, F, L, T, p = read!(io, Vector{Int64}(undef, 7))
        θ = read!(io, Vector{Float64}(undef, p))
        θ, Config(V, D, H, L, T, F)
    end
end

"""
    guesses = predict(θ, c, transcripts)

For each transcript, the model's greedy guess of every token after the first, given the
transcript's own past: guesses[i][t] is the guess for token t + 1.
"""
function predict(θ, c, trs::Vector{Transcript}; chunk = 32)
    out = Vector{Vector{Int}}(undef, length(trs))
    order = sortperm(length.(getfield.(trs, :tokens)))
    parts = collect(Iterators.partition(order, chunk))
    PicoGPT.without_blas_threads() do
        Threads.@threads :dynamic for J in parts
            n = maximum(length(trs[j].tokens) for j in J) - 1
            x = fill(PAD, n, length(J))
            for (b, j) in enumerate(J)
                k = length(trs[j].tokens) - 1
                x[1:k, b] = trs[j].tokens[1:k]
            end
            Z = first(gpt(θ, x, c))
            g = reshape(map(argmax, eachcol(Z)), n, length(J))
            for (b, j) in enumerate(J)
                out[j] = g[1:length(trs[j].tokens) - 1, b]
            end
        end
    end
    out
end

"The positions (as indices into tokens) the model got wrong."
wrong(tr::Transcript, guess) = [t for t in 2:length(tr.tokens) if tr.emitted[t] && guess[t - 1] != tr.tokens[t]]

"""
    comparison(tr, t)

The comparison a :decide token at position t answers, and whether its two sides were
equal: (:name | :free | :open | :end, equal). :name is a name in the directory against the
name wanted (equal: found); :free a descriptor against 00 (equal: free); :open the same in
READ and CLOSE (equal: not open); :end an offset against the size (equal: at the end).
"""
function comparison(tr::Transcript, t)
    u = findlast(k -> tr.tokens[k] == LOAD && tr.emitted[k], 1:t-1)
    table = tr.tokens[u + 1] - 1
    answer = (tr.tokens[u + 4] - 1) << 4 | (tr.tokens[u + 5] - 1)
    what = tr.tokens[1]
    if what == OPEN
        table == DIR && return :name, answer == ((tr.tokens[3] - 1) << 4 | (tr.tokens[4] - 1))
        return :free, answer == 0
    end
    table == FILES && return :open, answer == 0
    v = findlast(k -> tr.tokens[k] == LOAD && tr.emitted[k], 1:u-1)          # the offset's LOAD
    offset = (tr.tokens[v + 4] - 1) << 4 | (tr.tokens[v + 5] - 1)
    :end, offset == answer
end

"""
    roles_report(θ, c; n, seed)

Teacher-forced errors on n fresh samples, by role and by kind of request.
"""
function roles_report(θ, c; n = 20_000, seed = 20_000, io = stdout)
    rng = Xoshiro(seed)
    trs, roles = Transcript[], Vector{Symbol}[]
    for _ in 1:n
        memory, world = mkfs(rng)
        tr, r = anatomy!(memory, request(rng, world))
        push!(trs, tr); push!(roles, r)
    end
    guesses = predict(θ, c, trs)
    total, bad, first_bad = Dict(r => 0 for r in ROLES), Dict(r => 0 for r in ROLES), Dict(r => 0 for r in ROLES)
    kinds = Dict{Tuple{String, String}, Vector{Int}}()     # (request, outcome) => [n, served exactly]
    compares = Dict{Tuple{Symbol, Bool}, Vector{Int}}()     # (comparison, equal) => [n, wrong]
    for (tr, r, g) in zip(trs, roles, guesses)
        for t in 2:length(tr.tokens)
            tr.emitted[t] || continue
            total[r[t]] += 1
            g[t - 1] != tr.tokens[t] && (bad[r[t]] += 1)
            if r[t] == :decide
                v = get!(compares, comparison(tr, t), [0, 0])
                v[1] += 1; v[2] += g[t - 1] != tr.tokens[t]
            end
        end
        w = wrong(tr, g)
        isempty(w) || (first_bad[r[first(w)]] += 1)
        key = (WORDS[tr.tokens[1]], tr.outcome == :fail ? "fails" : "succeeds")
        v = get!(kinds, key, [0, 0]); v[1] += 1; v[2] += isempty(w)
    end
    tokens, errors = sum(values(total)), sum(values(bad))
    failed = n - sum(v[2] for v in values(kinds))
    @printf(io, "teacher-forced, %d samples: tokens wrong %d of %d (ε = %.2e); requests wrong %d (%.2e); %.1f agent tokens per request\n",
            n, errors, tokens, errors / tokens, failed, failed / n, tokens / n)
    @printf(io, "  %-8s %9s %8s %10s %12s\n", "role", "tokens", "wrong", "rate", "first wrong")
    for r in ROLES
        @printf(io, "  %-8s %9d %8d %10.2e %12d\n", r, total[r], bad[r], bad[r] / max(total[r], 1), first_bad[r])
    end
    @printf(io, "  decisions, by comparison and whether its sides were equal:\n")
    for key in sort!(collect(keys(compares)))
        v = compares[key]
        @printf(io, "    %-5s %-9s %7d decisions, %5d wrong (%.2e)\n", key[1], key[2] ? "equal" : "different", v[1], v[2], v[2] / v[1])
    end
    for key in sort!(collect(keys(kinds)))
        v = kinds[key]
        @printf(io, "  %-6s %-9s %6d requests, %5d wrong (%.2e)\n", key..., v[1], v[1] - v[2], (v[1] - v[2]) / v[1])
    end
    (; ε = errors / tokens, k = tokens / n, request_error = failed / n, total, bad, first_bad, kinds, compares)
end

"""
    workload(rng, cap)

One filesystem with at least three files, and `cap` requests served on it by the reference: the transcripts, and the
filesystem as it was before (so that the model can be run on the same workload).
"""
function workload(rng, cap)
    memory, world = mkfs(rng)
    while length(world.files) < 3                   # a filesystem with something in it
        memory, world = mkfs(rng)
    end
    start = copy(memory)
    rs, trs = Vector{Vector{Int}}(), Transcript[]
    for _ in 1:cap
        r = request(rng, world)
        serve!(world, r)
        push!(rs, r); push!(trs, serve!(memory, r))
    end
    start, rs, trs
end

"""
    lifetimes(θ, c; runs, cap, seed)

Strict lifetimes on `runs` workloads of `cap` requests (cap where nothing failed), and the
error rate per request over every request of every workload (not only up to the first
failure), with what the first wrong token was.
"""
function lifetimes(θ, c; runs = 256, cap = 2000, seed = 30_000)
    loads = [workload(Xoshiro(seed + i), cap) for i in 1:runs]
    trs = reduce(vcat, [l[3] for l in loads])
    ok = isempty.(wrong.(trs, predict(θ, c, trs)))
    ok = reshape(ok, cap, runs)
    life = [something(findfirst(!, view(ok, :, i)), cap + 1) - 1 for i in 1:runs]
    (; life, rate = count(!, ok) / length(ok), failures = count(!, ok), requests = length(ok), loads, ok)
end

"The model as an agent: the likeliest next token."
agent(θ, c) = tokens -> argmax(view(first(gpt(θ, reshape(tokens, :, 1), c)), :, length(tokens)))

"""
    free_lifetime(θ, c, start, requests)

The model alone serves the requests on a copy of `start`, the reference as its shadow,
until its outcome or memory first differs: the number served before that, and what
differed (:none if nothing did).
"""
function free_lifetime(θ, c, start, rs)
    memory, shadow = copy(start), copy(start)
    for (k, r) in enumerate(rs)
        ours, theirs = run!(agent(θ, c), memory, r), serve!(shadow, r)
        if ours.outcome != theirs.outcome || memory != shadow
            return k - 1, (ours.outcome in (:malformed, :overrun) ? ours.outcome :
                           ours.outcome != theirs.outcome ? :reply : :memory)
        end
    end
    length(rs), :none
end

"""
    life_report(θ, c, k; runs, cap, free_runs, free_cap)

Lifetimes, compared with the two predictions: from the measured per-request error rate p
along the workloads (geometric: mean (1 − p)/p) and from the README's 1/(kε).
"""
function life_report(θ, c, ε, k; runs = 256, cap = 2000, free_runs = 32, free_cap = 300, seed = 30_000, io = stdout)
    L = lifetimes(θ, c; runs, cap, seed)
    p = L.rate
    censored = count(==(cap), L.life)
    @printf(io, "strict lifetime, %d runs of up to %d requests: median %.0f, mean %.1f, min %d, max %d, %d never failed\n",
            runs, cap, median(L.life), mean(L.life), minimum(L.life), maximum(L.life), censored)
    @printf(io, "  error rate per request along the workloads p = %.2e (%d of %d); geometric mean lifetime (1-p)/p = %.1f\n",
            p, L.failures, L.requests, p > 0 ? (1 - p) / p : Inf)
    @printf(io, "  README's prediction 1/(kε) = %.1f  (k = %.1f, ε = %.2e)\n", 1 / (k * ε), k, ε)
    # does a failure make the next one more likely? (errors tied to a state of the filesystem)
    after = [(L.ok[t, i], L.ok[t + 1, i]) for i in 1:runs for t in 1:cap-1]
    pf = count(a -> !a[1] && !a[2], after) / max(count(a -> !a[1], after), 1)
    @printf(io, "  P(request fails | previous failed) = %.3f vs p = %.3f\n", pf, p)
    free = Vector{Tuple{Int, Symbol}}(undef, free_runs)
    PicoGPT.without_blas_threads() do
        Threads.@threads :dynamic for i in 1:free_runs
            start, rs, _ = L.loads[i]
            free[i] = free_lifetime(θ, c, start, rs[1:min(free_cap, cap)])
        end
    end
    strictc = min.(L.life[1:free_runs], free_cap)
    causes = [s => count(==(s), last.(free)) for s in unique(last.(free))]
    @printf(io, "free lifetime, first %d runs capped at %d: median %.0f, mean %.1f (strict on the same runs: median %.0f, mean %.1f); free > strict in %d runs; first difference: %s\n",
            free_runs, free_cap, median(first.(free)), mean(first.(free)), median(strictc), mean(strictc),
            count(first.(free) .> strictc), join(["$s $n" for (s, n) in causes], ", "))
    (; L.life, p, free)
end

if abspath(PROGRAM_FILE) == @__FILE__
    path = ARGS[1]
    setting(key, default) = (i = findfirst(startswith(key * "="), ARGS);
                             i === nothing ? default : parse(typeof(default), split(ARGS[i], '=')[2]))
    θ, c = read_gene(path)
    θ = Float32.(θ)
    println(path, ": D = $(c.D), L = $(c.L), H = $(c.H), $(nparams(c)) parameters")
    R = roles_report(θ, c)
    life_report(θ, c, R.ε, R.k; runs = setting("runs", 256), cap = setting("cap", 2000))
end

"""
    open_grid(θ, c; n)

The error rate of OPEN requests that succeed, by where the file is (directory slot s), by
process p, and by how many descriptors b the process already holds (b of 0…3 busy, the
first free one is b): n random filesystems per cell, each made to fit the cell.
"""
function open_grid(θ, c; n = 50, seed = 40_000)
    rng = Xoshiro(seed)
    cells = [(s, p, b) for s in 0:SLOTS-1, p in 0:15, b in 0:FDS-1]
    trs = Transcript[]
    for (s, p, b) in cells, _ in 1:n
        memory, world = mkfs(rng)
        while length(world.files) < 1
            memory, world = mkfs(rng)
        end
        name = rand(rng, sort!(collect(keys(world.files))))
        here = findfirst(k -> memory[address(DIR, k, 0) + 1] == name, 0:SLOTS-1) - 1
        for f in 0:1                               # swap the file's slot with slot s
            a, z = address(DIR, here, f) + 1, address(DIR, s, f) + 1
            memory[a], memory[z] = memory[z], memory[a]
        end
        inodes = [memory[address(DIR, k, 1) + 1] for k in 0:SLOTS-1 if memory[address(DIR, k, 0) + 1] != 0]
        for fd in 0:FDS-1
            memory[address(FILES, p, fd) + 1] = fd < b ? rand(rng, inodes) : 0
        end
        tr = serve!(memory, [OPEN; p + 1; hex(name, 2)])
        @assert tr.outcome == b
        push!(trs, tr)
    end
    ok = isempty.(wrong.(trs, predict(θ, c, trs)))
    rate = [1 - mean(ok[(i - 1) * n + 1 : i * n]) for i in eachindex(cells)]
    reshape(rate, size(cells))
end

"""
    aftermath(θ, c, start, requests)

The model alone serves every request on a copy of `start`, with nothing stopping it after
it first goes wrong; the reference serves them on its own copy. For each request: whether
the outcomes differ, whether the model faulted, and how many bytes of memory differ.
"""
function aftermath(θ, c, start, rs)
    memory, shadow = copy(start), copy(start)
    differ, faulted, bytes = falses(length(rs)), falses(length(rs)), zeros(Int, length(rs))
    for (k, r) in enumerate(rs)
        ours, theirs = run!(agent(θ, c), memory, r), serve!(shadow, r)
        differ[k] = ours.outcome != theirs.outcome
        faulted[k] = ours.outcome in (:malformed, :overrun)
        bytes[k] = count(memory .!= shadow)
    end
    differ, faulted, bytes
end

"""
    failures = long_lifetimes(θ, c; runs, cap, chunk, seed)

As `lifetimes`, for workloads too long to hold at once: each run's requests are made and
graded `chunk` at a time. Returns, for each run, the indices of every request the model
does not serve exactly (the first is the strict lifetime + 1). Same workloads as
`lifetimes` for the same seed.
"""
function long_lifetimes(θ, c; runs = 32, cap = 100_000, chunk = 5000, seed = 30_000, io = stdout)
    failures = [Int[] for _ in 1:runs]
    for i in 1:runs
        rng = Xoshiro(seed + i)
        memory, world = mkfs(rng)
        while length(world.files) < 3
            memory, world = mkfs(rng)
        end
        for k0 in 0:chunk:cap-1
            trs = Transcript[]
            for _ in 1:min(chunk, cap - k0)
                r = request(rng, world)
                serve!(world, r)
                push!(trs, serve!(memory, r))
            end
            ok = isempty.(wrong.(trs, predict(θ, c, trs)))
            append!(failures[i], k0 .+ findall(!, ok))
        end
        @printf(io, "run %d: %d failures in %d requests; first at %s\n", i, length(failures[i]), cap,
                isempty(failures[i]) ? "never" : string(first(failures[i])))
        flush(io)
    end
    failures
end
