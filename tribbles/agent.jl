# A tribble: the PicoGPT model, reading a session as tokens and writing the next line.
#
# Pretraining is imitation. The expert's sessions are the text, and the model is trained to
# predict the expert's tokens (the lines after each prompt) and nothing else: it is not
# asked to predict what the world prints. Fresh tasks are drawn for every batch.

using PicoGPT, Random, LinearAlgebra, Printf
include("tasks.jl")

encode(ts) = [ID[s] for s in ts]

# Which tokens of a transcript the agent wrote: those after a prompt, up to the newline.
function mine(ts)
    m, on = falses(length(ts)), false
    for (i, s) in enumerate(ts)
        m[i] = on
        s == "\$" && (on = true)
        s == "\n" && (on = false)
    end
    m
end

"""
    x, y, m = pack(transcripts, T; from)

Sessions as a batch, one per column: inputs x, next tokens y, and the mask m of the
positions whose next token the agent wrote. A session longer than T + 1 tokens is cut
off; a shorter one is padded (unmasked). Of session b only the tokens from `from[b]` on
are in the mask.
"""
function pack(transcripts, T; from = ones(Int, length(transcripts)))
    B = length(transcripts)
    x, y, m = fill(ID["\n"], T, B), fill(ID["\n"], T, B), falses(T, B)
    for (b, ts) in enumerate(transcripts)
        n = min(length(ts) - 1, T)
        x[1:n, b], y[1:n, b] = encode(ts[1:n]), encode(ts[2:n+1])
        m[1:n, b] = mine(ts)[2:n+1] .& (2:n+1 .≥ from[b])
    end
    x, y, m
end

"""
    ts, from = glimpse(rng, transcript)

A session as the agent read it when it wrote one of its lines, and that line. While the
whole session is still in reach, every line it has written so far is predicted from
exactly what it read, so all of them are kept (from = 1). Later, only the line being
written is: `from` is where it starts.
"""
function glimpse(rng, ts)
    e = findfirst(==("\n"), ts)
    prompts = findall(==("\$"), ts)
    near = count(≤(e + BACK), prompts)                   # prompts with nothing forgotten
    p = prompts[rand(rng, near:length(prompts))]
    seen = recall(ts[1:p])
    [seen; ts[p+1:findnext(==("\n"), ts, p)]], p ≤ e + BACK ? 1 : length(seen) + 1
end

# What it is fed: every chore as often as the others, and half of all sessions `spawn`,
# which has about a hundred lines to learn where a chore has three.
const DIET = [CHORES; fill("spawn", length(CHORES))]

"""
    x, y, m = batch(rng, B, T; kinds = DIET)

B glimpses of the expert's sessions on fresh tasks, packed.
"""
function batch(rng, B, T; kinds = DIET)
    gs = [(t = task(rng, rand(rng, kinds)); glimpse(rng, session(expert(t), t)[2])) for _ in 1:B]
    pack(first.(gs), T; from = last.(gs))
end

"""
    ℓ, θ̄ = ∇imitation(θ, x, y, m, c)

The mean surprise at the masked positions, and its gradient: the pullback of
(softmax(z) − onehot(y)) / M at those columns of the logits and of zero elsewhere.
"""
function ∇imitation(θ, x, y, m, c)
    Z, back = gpt(θ, x, c)
    P = softmax(Z; dims = 1)
    M = count(m)
    ℓ = zero(eltype(θ))
    for n in eachindex(y)
        if m[n]
            ℓ -= log(P[y[n], n]) / M
            P[y[n], n] -= 1
        else
            P[:, n] .= 0
        end
    end
    ℓ, back(P ./= M)
end

function pretrain(c, rng; steps = 3000, B = 64, η = 3e-3, λ = 0.01, every = 500, kinds = DIET, report = true)
    θ = init(c, Float32; rng)
    opt = AdamW(θ; λ = decay(c, Float32(λ)))
    for t in 1:steps
        x, y, m = batch(rng, B, c.T; kinds)
        ℓ, θ̄ = ∇imitation(θ, x, y, m, c)
        update!(opt, θ, clip!(θ̄, 1), warmup_cosine(t; η, warmup = 100, steps))
        report && (t % every == 0 || t == 1) && @printf "    step %5d   surprise %.4f\n" t ℓ
    end
    θ
end

"""
    policy = tribble(θ, c; τ = 0, rng)

The model as a policy: it reads the request and the last BACK tokens, and extends them
token by token until it writes a newline. τ = 0 takes the likeliest token. A line longer
than `most` tokens is cut off (and will then usually fail to parse).
"""
function tribble(θ, c; τ = 0, rng = Random.default_rng(), most = LINE)
    function (ts)
        ids, line = encode(recall(ts)), String[]
        while length(line) < most && length(ids) ≤ c.T
            z = gpt(θ, reshape(ids, :, 1), c)[1][:, end]
            a = τ == 0 ? argmax(z) : draw(rng, softmax(z ./ eltype(θ)(τ)))
            VOCAB[a] == "\n" && break
            push!(ids, a); push!(line, VOCAB[a])
        end
        line
    end
end

"""
    wrong, logp = follow(θ, c, transcript; τ = 1)

Go through a session line by line, reading what the agent read, and ask of every token in
it that the agent wrote whether the model would have written it too. `wrong` counts the
tokens that are not the model's likeliest. `logp` is the log of the probability that the
model, sampling at temperature τ, writes the whole session token for token.
"""
function follow(θ, c, ts; τ = 1)
    gs = map(findall(==("\$"), ts)) do p
        seen = recall(ts[1:p])
        [seen; ts[p+1:findnext(==("\n"), ts, p)]], length(seen) + 1
    end
    x, y, m = pack(first.(gs), c.T; from = last.(gs))
    Z = gpt(θ, x, c)[1]
    P = softmax(Z ./ eltype(θ)(τ); dims = 1)
    wrong = count(n -> m[n] && argmax(view(Z, :, n)) != y[n], eachindex(y))
    wrong, sum(n -> m[n] ? log(Float64(P[y[n], n])) : 0.0, eachindex(y))
end

"""
    rates = evaluate(θ, c, rng; n = 100)

The fraction of n fresh tasks of each kind that the model solves on its own in the world.
"""
function evaluate(θ, c, rng; n = 100, kinds = CHORES, τ = 0)
    tasks = [(k, task(rng, k)) for k in kinds for _ in 1:n]
    solved = zeros(Int, length(tasks))
    Threads.@threads for i in eachindex(tasks)
        solved[i] = session(tribble(θ, c; τ, rng = Xoshiro(i)), tasks[i][2])[1]
    end
    [k => sum(solved[i] for i in eachindex(tasks) if tasks[i][1] == k) / n for k in kinds]
end
