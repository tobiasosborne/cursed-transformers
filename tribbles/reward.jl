# Post-training by reward.
#
# The agent now works alone. It draws each token from its own distribution (at temperature
# τ, so that it tries things), the world runs its lines, and at the end the test says
# whether the task is solved. That one number, less a small price per line if asked, is the
# return R of the session. No expert is consulted.
#
# The update is REINFORCE (Williams 1992). For a session with return R, the gradient of the
# expected return with respect to the logits z at a token a the agent wrote is
#
#     (R − b) (e_a − p) / τ,        p = softmax(z / τ),
#
# where b is a baseline: the running mean return of that kind of task. It is the imitation
# gradient with the agent's own token in place of the expert's, weighted by how much better
# than usual the session went. The same pullback carries it to θ.

@isdefined(pretrain) || include("agent.jl")

"""
    J, H, θ̄ = ∇return(θ, x, y, m, adv, c; τ)

The gradient of −(mean advantage-weighted log-probability) of the tokens y at the masked
positions, column b weighted by adv[b]. Also returns the mean entropy H of the policy there.
"""
function ∇return(θ, x, y, m, adv, c; τ = 1)
    Z, back = gpt(θ, x, c)
    P = softmax(Z ./ eltype(θ)(τ); dims = 1)
    T, M = size(x, 1), count(m)
    H = zero(eltype(θ))
    for n in eachindex(y)
        if m[n]
            H -= sum(p -> p > 0 ? p * log(p) : zero(p), view(P, :, n)) / M
            g = eltype(θ)(adv[(n-1)÷T+1] / (τ * M))
            P[:, n] .*= g                                   # −g (e_a − p)
            P[y[n], n] -= g
        else
            P[:, n] .= 0
        end
    end
    H, back(P)
end

"""
    θ, record = posttrain(θ, c, rng; steps, B = 64, η = 1e-3, τ = 1, price = 0, kinds = CHORES)

REINFORCE from θ. `price` is charged per line written. `record` holds, every `every` steps,
the mean of solved (0 or 1) per kind over the sessions sampled since the last entry, the
mean number of lines, and the entropy of the policy.
"""
function posttrain(θ, c, rng; steps = 2000, B = 64, η = 1e-3, τ = 1, price = 0, kinds = CHORES, every = 100, λ = 0.01)
    θ = copy(θ)
    opt = AdamW(θ; λ = decay(c, eltype(θ)(λ)))
    base = Dict(k => NaN for k in kinds)                    # running mean return per kind
    record, won, tried, lines, entropy = [], Dict(k => 0 for k in kinds), Dict(k => 0 for k in kinds), 0, 0.0
    for step in 1:steps
        tasks = [task(rng, rand(rng, kinds)) for _ in 1:B]
        runs = [session(tribble(θ, c; τ, rng), t) for t in tasks]
        n = [count(==("\$"), ts) for (_, ts) in runs]
        R = [ok - price * l for ((ok, _), l) in zip(runs, n)]
        adv = zeros(B)
        for (i, t) in enumerate(tasks)
            k = t.words[1]
            isnan(base[k]) && (base[k] = R[i])
            adv[i] = R[i] - base[k]
            won[k] += runs[i][1]; tried[k] += 1
        end
        for (i, t) in enumerate(tasks)                      # update the baselines after use
            k = t.words[1]
            base[k] += 0.05 * (R[i] - base[k])
        end
        x, y, m = pack(last.(runs), c.T)
        H, θ̄ = ∇return(θ, x, y, m, adv, c; τ)
        update!(opt, θ, clip!(θ̄, 1), warmup_cosine(step; η, warmup = min(50, steps ÷ 4), steps))
        lines += sum(n); entropy += H
        if step % every == 0
            push!(record, (; step, solved = Dict(k => won[k] / max(tried[k], 1) for k in kinds),
                        lines = lines / (every * B), entropy = entropy / every))
            foreach(k -> (won[k] = 0; tried[k] = 0), kinds); lines = 0; entropy = 0.0
        end
    end
    θ, record
end
