# Strict lifetimes on very long workloads.
#     julia -t 16 train/longlife.jl <gene> [runs=32] [cap=100000] [seed=30000]   (run i uses seed + i)
include(joinpath(@__DIR__, "measure.jl"))
setting(key, default) = (i = findfirst(startswith(key * "="), ARGS);
                         i === nothing ? default : parse(typeof(default), split(ARGS[i], '=')[2]))
θ, c = read_gene(ARGS[1]); θ = Float32.(θ)
runs, cap, seed = setting("runs", 32), setting("cap", 100_000), setting("seed", 30_000)
F = long_lifetimes(θ, c; runs, cap, seed)
life = [isempty(f) ? cap : first(f) - 1 for f in F]
n = sum(length, F)
@printf("%s: %d runs of %d requests; strict lifetime median %.0f, mean %.0f, min %d, %d never failed; p = %.2e (%d failures)\n",
        ARGS[1], runs, cap, median(life), mean(life), minimum(life), count(isempty, F), n / (runs * cap), n)
