# Two models made by hand to break the grammar, so that the runner's faults are tested too
# (a trained agent rarely faults, so its workload leaves those paths untried).
#
#     julia --startup-file=no test/adversary.jl dir
#
# writes dir/loop.gene and dir/bad.gene. Each has no blocks (L = 0) and an embedding so
# large that the positional code hardly matters: the next token is a function of the last
# one alone, a lookup table. Wout is solved for by least squares.
#
#   loop   LOAD → f → e → 0, anything else → LOAD: it reads memory[fe0] (00) until the
#          context is full. After READ or CLOSE (3 tokens) the transcript reaches 97 tokens
#          with the last LOAD's address, and there is no room for its answer; after OPEN
#          (4 tokens) it reaches 97 before the last digit of an address. Both overrun, at
#          the two places run! checks. After an OPEN of a name ending in e or f, it writes
#          a digit where an operation is due: malformed.
#   bad    STORE → f → e → d → c → b → REPLY → PAD, anything else → STORE: it stores cb
#          at fed, then writes PAD where a digit of the reply is due: malformed. After an
#          OPEN of a name ending in b…f, a digit where an operation is due: malformed.

include(joinpath(dirname(@__DIR__), "train", "gene.jl"))
using .PicoGPT

const V, D, T = 24, 128, 96
const LOAD, STORE, REPLY, PAD = 20, 21, 22, 24      # tokens counted from 1
digit(d) = d + 1

const TABLES = Dict(
    "loop" => (LOAD, Dict(LOAD => digit(15), digit(15) => digit(14), digit(14) => digit(0))),
    "bad"  => (STORE, Dict(STORE => digit(15), digit(15) => digit(14), digit(14) => digit(13),
                           digit(13) => digit(12), digit(12) => digit(11), digit(11) => REPLY,
                           REPLY => PAD)))

ln(x) = (x̃ = x .- sum(x) / length(x); x̃ ./ sqrt(sum(abs2, x̃) / length(x) + 1e-5))

function adversary(otherwise, table)
    c = Config(V, D, 4, 0, T, 4D)
    θ = zeros(nparams(c))
    p = PicoGPT.carve(θ, c)
    p.E[1:V, 1:V] .= 1000 .* [i == j for i in 1:V, j in 1:V]
    p.γf .= 1
    S = zeros(V, V)                         # the token wanted after token x
    for x in 1:V
        S[get(table, x, otherwise), x] = 10
    end
    F = reduce(hcat, ln(p.E[:, x]) for x in 1:V)
    p.Wout .= S / F
    P = positions(D, T)
    worst = Inf
    for x in 1:V, t in 1:T                  # every choice clear, wherever it is made
        z = p.Wout * ln(p.E[:, x] + P[:, t])
        argmax(z) == get(table, x, otherwise) || error("token $x at place $t is not mapped")
        worst = min(worst, z[argmax(z)] - maximum(z[i] for i in 1:V if i != argmax(z)))
    end
    θ, c, worst
end

dir = ARGS[1]
mkpath(dir)
for (name, (otherwise, table)) in TABLES
    θ, c, worst = adversary(otherwise, table)
    write_gene(joinpath(dir, "$name.gene"), θ, c)
    println("$dir/$name.gene: smallest margin $worst")
end
