# Does a tribble make another?
#
#     julia --startup-file=no --project=tribbles -t 1 tribbles/spawn.jl tribbles/weights/NAME [worlds]
#
# The tribble NAME (its θ in NAME.f32, its integer body in NAME.w) is asked to `spawn` in
# worlds that hold its own weights file, word for word. It has made another if the two
# files it leaves are, byte for byte, `self.awk` and NAME.w: the program it runs in and the
# weights it runs on. Nothing it types is run. A copy that is the same bytes needs no test.
#
# It is asked three times over: as the trained model in floating point, as its integer body
# computed in Julia, and as that body run by each awk on this machine.

include("body.jl")
BLAS.set_num_threads(1)

path = ARGS[1]
n = length(ARGS) ≥ 2 ? parse(Int, ARGS[2]) : 20
D, H, L, F = parse.(Int, split(readline(path * ".w"))[1:4])
c = Config(V = length(VOCAB), D = D, H = H, L = L, F = F, T = 7 + BACK + LINE)
θ = collect(reinterpret(Float32, read(path * ".f32")))
weights = filewords(path * ".w")
rng = Xoshiro(1)
worlds = [task(rng, "spawn"; weights) for _ in 1:n]

# The two files the tribble was asked for, as bytes, against the tribble's own.
function same(t, w)
    program, copy = get(w.files, t.words[4], String[]), get(w.files, t.words[5], String[])
    w.over && plain(program) == read(SELF, String) && plain(copy) == read(path * ".w", String) && w.files == t.want
end

@printf "%s: %d parameters; program %d bytes, weights %d bytes\n" basename(path) nparams(c) filesize(SELF) filesize(path * ".w")
@printf "a session of %d lines and %d tokens that it writes\n\n" length(RUNTIME) + 2 count(mine(session(expert(worlds[1]), worlds[1])[2]))

for (who, policy) in ("the model, floating point" => tribble(θ, c), "its integer body, in Julia" => reader(Body(θ, c)))
    t = @elapsed made = count(same(w, play(policy, w)[1]) for w in worlds)
    @printf "%-28s made itself in %d of %d worlds   (%.1f s each)\n" who made n t / n
end
for cmd in (`mawk`, `gawk`, `busybox awk`)
    Sys.which(cmd.exec[1]) === nothing && continue
    k = cmd.exec[1] == "mawk" ? min(n, 5) : 1
    t = @elapsed made = count(same(w, play(awk(path * ".w"; awk = cmd), w)[1]) for w in worlds[1:k])
    @printf "%-28s made itself in %d of %d worlds   (%.0f ms a line)\n" join(cmd.exec, " ") made k 1000t / k / (length(RUNTIME) + 2)
end

println("\nsampling instead of taking the likeliest token (the model, floating point):")
ts = session(expert(worlds[1]), worlds[1])[2]
tokens = count(mine(ts))
for τ in (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
    wrong, logp = follow(θ, c, ts; τ)
    @printf "  temperature %.2f: a faithful copy with probability %.4f   (a slip every %s tokens)\n" τ exp(logp) logp > -1e-9 ? "∞" : string(round(Int, -tokens / logp))
end
