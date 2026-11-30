# Workloads: random requests, and their transcripts as batches for training.

"""
    request(rng, world)

A random request, as tokens. Most are ones that succeed: an OPEN of a file that exists, a
READ or CLOSE of a descriptor that is open. The rest ask for a missing file or a closed
descriptor, so that failing is learned too.
"""
function request(rng, w::World)
    u = rand(rng)
    pid = rand(rng, 0:15)
    if u < 0.4
        name = !isempty(w.files) && rand(rng) < 0.8 ? rand(rng, sort!(collect(keys(w.files)))) :
                                                      rand(rng, 1:255)
        return [OPEN; pid + 1; hex(name, 2)]
    end
    fd = rand(rng, 0:FDS-1)
    if !isempty(w.open) && rand(rng) < 0.85
        pid, fd = rand(rng, sort!(collect(keys(w.open))))
    end
    [u < 0.85 ? READ : CLOSE, pid + 1, fd + 1]
end

"""
    sample(rng) -> Transcript

One request on a fresh random filesystem, served by the reference. Training samples are
independent, as they are for the agent: its context is cleared after every request.
"""
function sample(rng = Random.default_rng())
    memory, world = mkfs(rng)
    serve!(memory, request(rng, world))
end

"""
    x, y, m = batch(rng, B; T = LIMIT - 1)

B transcripts as a batch, one per column, filled out with PAD: x is the sequence, y the
same sequence shifted by one, and m marks the positions that count, those whose target
was written by the agent. The machine's tokens are never targets: nothing in the context
predicts what a LOAD will find.
"""
function batch(rng, B; T = LIMIT - 1)
    x, y, m = fill(PAD, T, B), fill(PAD, T, B), falses(T, B)
    for b in 1:B
        tr = sample(rng)
        n = length(tr.tokens) - 1
        x[1:n, b] = tr.tokens[1:n]
        y[1:n, b] = tr.tokens[2:n+1]
        m[1:n, b] = tr.emitted[2:n+1]
    end
    x, y, m
end

"""
    Pool(rng, B; renew = 1/1000)

B filesystems that live on: each call of `batch(pool)` serves one random request on each,
and replaces each by a fresh one with probability `renew` first. Training on a pool shows
the model filesystems as long workloads leave them (descriptors filled up, files read to
their ends), which fresh `mkfs` filesystems rarely are.
"""
struct Pool
    rng::Xoshiro
    memories::Vector{Vector{UInt8}}
    worlds::Vector{World}
    renew::Float64
end
function Pool(rng, B; renew = 1 / 1000)
    fs = [mkfs(rng) for _ in 1:B]
    Pool(rng, first.(fs), last.(fs), renew)
end

function batch(pool::Pool; T = LIMIT - 1)
    B = length(pool.memories)
    x, y, m = fill(PAD, T, B), fill(PAD, T, B), falses(T, B)
    for b in 1:B
        if rand(pool.rng) < pool.renew
            pool.memories[b], pool.worlds[b] = mkfs(pool.rng)
        end
        r = request(pool.rng, pool.worlds[b])
        serve!(pool.worlds[b], r)
        tr = serve!(pool.memories[b], r)
        n = length(tr.tokens) - 1
        x[1:n, b] = tr.tokens[1:n]
        y[1:n, b] = tr.tokens[2:n+1]
        m[1:n, b] = tr.emitted[2:n+1]
    end
    x, y, m
end
