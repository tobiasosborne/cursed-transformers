# Train one tribble and write it out.
#
#     julia --startup-file=no --project=tribbles -t 1 tribbles/train.jl D L steps seed [H [B]]
#
# Pretraining only: imitation of the expert on fresh tasks (see agent.jl). It writes the
# trained θ (Float32, raw) and the integer body that awk reads, and reports the surprise on
# the expert's tokens, the chores solved alone in the world, and how much of a `spawn`
# session the model would write as the expert does.
# One thread is fastest for models this small; run several seeds side by side instead.

include("body.jl")
BLAS.set_num_threads(1)

D, L, steps, seed = parse.(Int, ARGS[1:4])
H = length(ARGS) ≥ 5 ? parse(Int, ARGS[5]) : 2
B = length(ARGS) ≥ 6 ? parse(Int, ARGS[6]) : 64
c = Config(V = length(VOCAB), D = D, H = H, L = L, T = 7 + BACK + LINE)
t = @elapsed θ = pretrain(c, Xoshiro(seed); steps, B, every = max(1, steps ÷ 10))
x, y, m = batch(Xoshiro(77), 1024, c.T)
r = evaluate(θ, c, Xoshiro(4242); n = 250)
task′ = task(Xoshiro(9), "spawn")
wrong, logp = follow(θ, c, session(expert(task′), task′)[2])
@printf "D %d H %d L %d seed %d: %d parameters, %d steps (%.0f s), surprise %.5f nats per token\n" D H L seed nparams(c) steps t ∇imitation(θ, x, y, m, c)[1]
println("chores solved alone, of 250 each: ", join(("$k $(round(Int, 250v))" for (k, v) in r), ", "))
@printf "spawn: %d tokens it would write otherwise; probability of a faithful copy at temperature 1: %.4f\n" wrong exp(logp)
name = joinpath(@__DIR__, "weights", "D$(D)_H$(H)_L$(L)_s$(seed)")
mkpath(dirname(name))
write(name * ".f32", θ)
save(name * ".w", Body(θ, c))
println("wrote $name.f32 and $name.w")
