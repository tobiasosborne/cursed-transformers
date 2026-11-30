# A tribble's body: the trained model as whole numbers, and `tribble.awk` as a policy.
#
# Training uses PicoGPT as it stands, in floating point. What is kept afterwards is a list
# of integers, and a way of running the model that needs only +, −, × and division of
# integers: no exp, no square root, no sine, no decimal point. Then every awk computes
# exactly the same thing in every locale, and `Reader` below computes it too, bit for bit.
#
# Three things change on the way from the trained model to the body.
#
#  1. Folding. LayerNorm's gains and offsets are absorbed by the matrices that read its
#     output; the key and value biases are dropped (the first changes no attention weight,
#     the second moves into the bias of the output matrix); 1/√d and log₂e go into the query
#     matrix, so that scores are measured in bits. The folded model is the same function.
#  2. Fixed point. A stored number is round(W × weight). A value in the stream is an integer
#     near A × value. An affine map is (Σ w x + A b) ÷ W.
#  3. Integer versions of three functions:
#       positions    each pair (sin, cos) is turned by its angle once per token;
#       LayerNorm    centre, then divide by the integer square root of the mean square;
#       softmax      weight 2^(−u) for a score u bits below the best, with
#                    2^(−x) ≈ (64 − 43x + 11x²)/64 on 0 ≤ x < 1 (within 0.3 %).
#
# The awk program that runs is ours: `tribble.awk`, or `self.awk`, which is the same program
# as a tribble types it. It reads the weights and a session and prints one line of tokens,
# which goes to the interpreter in `world.jl` like any other. A program that a tribble has
# typed is a file in that interpreter's world. It is compared with ours and never run.

@isdefined(pretrain) || include("agent.jl")

"""
    fold(θ, c) -> Vector{Float64}

The parameters the body keeps, in the order it reads them: E; for each block the stacked
query, key and value matrix (3D × D) and its bias, Wo and its bias, W1, b1, W2, b2; then
Wout and bout. Every LayerNorm that remains has gain 1 and offset 0.
"""
function fold(θ, c::Config)
    p = carve(Float64.(θ), c)
    κ = log2(ℯ) / √(c.D ÷ c.H)
    out = Vector{Float64}[vec(p.E)]
    for b in p.blocks
        γ, β, zero = b.γ1', b.β1, zeros(c.D)
        push!(out, vec([κ .* b.Wq .* γ; b.Wk .* γ; b.Wv .* γ]), [κ .* (b.Wq * β .+ b.bq); zero; zero],
              vec(b.Wo), b.Wo * (b.Wv * β .+ b.bv) .+ b.bo,
              vec(b.W1 .* b.γ2'), b.W1 * b.β2 .+ b.b1, vec(b.W2), b.b2)
    end
    push!(out, vec(p.Wout .* p.γf'), p.Wout * p.βf .+ p.bout)
    reduce(vcat, out)
end

"""
    Body(θ, c; bits = 8, A = 256, back = BACK)

The model as integers: weights rounded to multiples of 2^-bits, values in the stream
carried as multiples of 1/A. `T` is how far back it reads a session, in tokens. `w` starts with the D turning numbers of the positional code,
A² sin ωᵢ and A² cos ωᵢ, then holds `fold(θ, c)` times W = 2^bits, rounded.
"""
struct Body
    V::Int; D::Int; H::Int; L::Int; F::Int; W::Int; A::Int; T::Int
    w::Vector{Int}
end

function Body(θ, c::Config; bits = 8, A = 256, back = BACK)
    ω = [10000.0^(-(i - 1) / (c.D ÷ 2)) for i in 1:c.D÷2]
    turn = round.(Int, A^2 .* vec([sin.(ω) cos.(ω)]'))
    Body(c.V, c.D, c.H, c.L, c.F, 2^bits, A, back, [turn; round.(Int, 2^bits .* fold(θ, c))])
end

# ── The same computation as tribble.awk, number for number. ──────────────────────────────
mutable struct Reader
    b::Body
    t::Int                      # tokens read so far
    o::Int                      # where the next parameters start in w
    P::Vector{Int}              # the positional code of the next token, times A²
    K::Vector{Vector{Int}}      # keys and values of every column read, block by block
    X::Vector{Int}
end
Reader(b::Body) = Reader(b, 0, 0, [isodd(i) ? b.A^2 : 0 for i in 0:b.D-1], Vector{Int}[], zeros(Int, b.D))

function norm(r::Reader)                                    # A (X − mean) ÷ rms
    (; D, A) = r.b
    m = sum(r.X) ÷ D
    s = sum(x -> (x - m)^2, r.X) ÷ D + 1
    q = s
    while (i = (q + s ÷ q) ÷ 2) < q                         # Newton: q = ⌊√s⌋
        q = i
    end
    [(x - m) * A ÷ q for x in r.X]
end

function affine(r::Reader, rows, cols, I)                   # (W I + A b) ÷ W
    (; W, A, w) = r.b
    o = r.o
    r.o += rows * cols + rows
    [(w[o+rows*cols+i] * A + sum(w[o+(j-1)*rows+i] * I[j] for j in 1:cols)) ÷ W for i in 1:rows]
end

"""
    Z = feed!(r, u)

Read token u: compute its column of the stream from the keys and values of the columns
before it, and return the scores of the next token (integers; only their order matters).
"""
function feed!(r::Reader, u)
    (; V, D, H, L, F, W, A, w) = r.b
    d, P, X = D ÷ H, r.P, r.X
    for i in 1:D
        X[i] = w[u*D+i] * A ÷ W + P[i] ÷ A
    end
    for i in 1:2:D                                          # turn each pair by its angle
        s, c = P[i], P[i+1]
        P[i], P[i+1] = (s * w[i+1] + c * w[i]) ÷ A^2, (c * w[i+1] - s * w[i]) ÷ A^2
    end
    r.o = D * (V + 1)
    for l in 1:L
        Q = affine(r, 3D, D, norm(r))
        push!(r.K, Q[D+1:3D])
        O = zeros(Int, D)
        for h in 0:d:D-1
            S = [sum(Q[i] * r.K[j*L+l][i] for i in h+1:h+d) for j in 0:r.t]
            m = maximum(S)
            for j in eachindex(S)
                e = (m - S[j]) ÷ A                          # bits below the best, times A
                n, x = e ÷ A, e % A
                S[j] = n > 62 ? 0 : (64A * A - 43A * x + 11x * x) ÷ (1 << n)
            end
            z = sum(S)
            for i in h+1:h+d
                O[i] = sum(S[j+1] * r.K[j*L+l][D+i] for j in 0:r.t) ÷ z
            end
        end
        X .+= affine(r, D, D, O)
        U = max.(affine(r, F, D, norm(r)), 0)
        X .+= affine(r, D, F, U)
    end
    r.t += 1
    affine(r, V, D, norm(r))
end

"""
    policy = reader(b::Body; most = LINE)

The body as a policy, computed here in Julia exactly as `tribble.awk` computes it.
"""
function reader(b::Body; most = LINE)
    function (ts)
        r, line, a = Reader(b), String[], 0
        for u in encode(recall(ts; back = b.T))
            a = argmax(feed!(r, u))
        end
        while VOCAB[a] != "\n" && length(line) < most
            push!(line, VOCAB[a])
            a = argmax(feed!(r, a))
        end
        line
    end
end

# ── The body on disk, and awk. ───────────────────────────────────────────────────────────
const SELF = joinpath(@__DIR__, "self.awk")     # plain(PROGRAM): write(SELF, plain(PROGRAM))
spell(s) = s == "\n" ? "\\n" : s

"""
    save(path, b::Body)

The weights file: the shape, the two scales and the reach, then the words, then the
integers.
"""
function save(path, b::Body)
    open(path, "w") do io
        println(io, join((b.D, b.H, b.L, b.F, b.W, b.A, b.T), " "))
        println(io, join(spell.(VOCAB), " "))
        for row in Iterators.partition(b.w, 32)
            println(io, join(row, " "))
        end
    end
end

# A file of the real disk as the words a file in the world holds.
filewords(path) = reduce(vcat, [[String.(split(l)); "\n"] for l in eachline(path)]; init = String[])

# A transcript as the awk program reads it: tokens separated by spaces, one line per line,
# and each prompt on a line of its own.
function wire(ts)
    io = IOBuffer()
    for s in ts
        print(io, s == "\n" ? "\n" : s == "\$" ? "\$\n" : s * " ")
    end
    String(take!(io))
end

"""
    policy = awk(weights; awk = `awk`, env = [], program = SELF)

The policy computed by awk from a weights file, one process per line written. The program
is `self.awk` unless another is given. awk reads no further back than the weights file
says, so it is handed the whole session.
"""
function awk(weights; awk = `awk`, env = String[], program = SELF)
    run = addenv(`$awk -f $program $weights -`, env...)
    ts -> String.(split(read(pipeline(IOBuffer(wire(ts)), run), String)))
end
