# femto: a transformer made of bytes, small enough to live in the L1 cache of one core.
#
# This file is the definition. `step!` computes one token in whole numbers, and the
# assembly (femto.asm) must give the same bytes: there is no tolerance anywhere.
#
# An organelle is one block of memory, the *cell*: its state (a ring of keys and values)
# and its weights, in the layout `Layout` gives. The code holds nothing.
#
# The shape. The stream has width D = 32 and there are H = 4 heads of width 8; these two
# are fixed, because the code is built around them. Free are the vocabulary V, the hidden
# width F, the number of slots T and the number of blocks L.
#
# The arithmetic. One instruction does all the multiplying: vpmaddubsw takes 32 unsigned
# bytes and 32 signed bytes and gives 16 sums of two products. So
#
#   * the input of a matrix comes in *groups* of 16 unsigned bytes, each at most 127: one
#     register of sixteen 16-bit numbers, shifted and clamped, is one group, and nothing is
#     ever moved between the two halves of a register on the way;
#   * a weight is a signed byte. The weights of two neighbouring inputs are stored
#     interleaved, sixteen outputs to a register, so one instruction adds two columns of the
#     matrix into sixteen outputs and nothing ever has to be summed across a register;
#   * sums are kept in 16 bits and wrap. A sum is right whenever the true value fits.
#
# Numbers that have a sign are carried with 64 added (the bias of the matrix takes the 64
# off again), and the nonlinearities are a shift and a clamp.
#
# The ring. A token's key and value overwrite the oldest slot. Attention is a sum over the
# slots in whatever order they lie, and a slot's position is known only as its age, by a
# bias for every head and age. In a ring the first block's key, query and value depend
# on the token alone, so they are not computed: the token's row of the table has them.

const D = 32
const H = 4

"""
    Shape(V, F, T, L; window = false)

V symbols (16, 32 or 64), hidden width F (a multiple of 16, at most 128), T slots (32 or
64), L blocks. With `window` the context is a standard window: positions are absolute and
are added to the token's vector, and the organelle must be reset after T tokens. Without,
it is a ring.
"""
struct Shape
    V::Int; F::Int; T::Int; L::Int
    window::Bool
    function Shape(V, F, T, L; window = false)
        V in (16, 32, 64) && F in 16:16:128 && T in (32, 64) && L ≥ 1 ||
            throw(ArgumentError("femto needs V in (16, 32, 64), F in 16:16:128, T in (32, 64), L ≥ 1"))
        new(V, F, T, L, window)
    end
end
folded(s::Shape) = !s.window        # are the first block's key, query and value in the table?

# The shifts. A stream value of 1.0 is 1024; a weight of 1.0 is 64; a matrix's output of
# 1.0 is 4096.
const S_U = 4       # stream → input of a matrix: (x >> 4) + 64, clamped to 0…127
const S_Q = 7       # query:  (y >> 7) clamped to 0…31
const S_K = 6       # key:    (y >> 6) clamped to −128…127
const S_V = 6       # value:  the same
const S_E = 8       # a score 256 below the best weighs 1/√2 as much
const S_M = 9       # mixed values: (o >> 9) + 64
const S_O = 2       # a matrix's output into the stream: y >> 2
const S_H = 6       # hidden: (y >> 6) clamped to 0…127
# 63·2^(−i/2): the weight of a slot whose score is i steps below the best.
const LUT = UInt8[63, 45, 32, 22, 16, 11, 8, 6, 4, 3, 2, 1, 1, 1, 0, 0]
# A head's weights are scaled by a power of two, so that they sum to at most 255 and to at
# least about 128: the weight of a slot i steps below the best, when the sum Z of the
# table's entries over the slots has n binary digits.
norm(i, n) = (Int(LUT[i+1]) << 8) >> n
const NORMS = [UInt8(norm(i, n)) for n in 12:-1:6 for i in 0:15]        # as the assembly keeps them

"""
    Layout(shape)

Where everything is in the cell, as byte offsets. State first, then weights.

Per block: `ks` the keys (16 rows of 2T bytes: row w holds bytes 2w, 2w+1 of every slot's
key), `vs` the values (T/2 lines of 64 bytes: two slots' values, byte about).

A matrix with G groups of inputs and K registers of outputs is G·8·K registers of weights:
see `matvec`.
"""
struct Layout
    slot::Int                   # the slot the next token is written to
    q::Int                      # 64 bytes for the code: a computed query, and key
    x::Int                      # 64 bytes for the code: the stream, while the heads work
    work::Int                   # 8T bytes for the code: the scores and the weights of the heads
    ks::Vector{Int}; vs::Vector{Int}
    tok::Int                    # a row per token: `row` bytes
    row::Int                    # 256 (key 32, query 32, value 64, vector 64) or 64 (vector)
    pos::Int                    # window only: T × 32 words
    bqkv::Vector{Int}; wqkv::Vector{Int}    # query, key, value: 96 biases (words), 2·8·6 registers
    tb::Vector{Int}                         # 4 heads × 2T words: 32768 + bias of each age, twice
    bo::Vector{Int}; wo::Vector{Int}        # 32 biases, 2·8·2 registers
    b1::Vector{Int}; w1::Vector{Int}        # F biases, 2·8·F/16
    b2::Vector{Int}; w2::Vector{Int}        # 32 biases, F/16·8·2
    bout::Int; wout::Int                    # V words (32767 − bias), 2·8·V/16
    size::Int
end
const R_K, R_Q, R_V, R_E = 0, 32, 64, 128   # where a token's row has its key, query, value, vector

function Layout(s::Shape)
    (; V, F, T, L) = s
    at = Ref(0)
    take(n) = (o = at[]; at[] += (n + 63) & ~63; o)        # everything starts a cache line
    slot = take(8); q = take(64); x = take(64); work = take(8T)
    ks = [take(32T) for _ in 1:L]; vs = [take(32T) for _ in 1:L]
    row = folded(s) ? 256 : 64
    tok = take(row * V)
    pos = s.window ? take(64T) : 0
    bqkv, wqkv, tb, bo, wo, b1, w1, b2, w2 = (Int[] for _ in 1:9)
    for l in 1:L
        computed = l > 1 || !folded(s)
        push!(bqkv, computed ? take(192) : 0); push!(wqkv, computed ? take(3072) : 0)
        push!(tb, take(16T))
        push!(bo, take(64)); push!(wo, take(1024))
        push!(b1, take(2F)); push!(w1, take(32F))
        push!(b2, take(64)); push!(w2, take(32F))
    end
    bout = take(2V); wout = take(32V)
    Layout(slot, q, x, work, ks, vs, tok, row, pos, bqkv, wqkv, tb, bo, wo, b1, w1, b2, w2, bout, wout, at[])
end

# ── Reading and writing a cell ───────────────────────────────────────────────────────────
s8(c, o) = reinterpret(Int8, c[o+1]) % Int
u8(c, o) = Int(c[o+1])
u16(c, o) = Int(c[o+1]) | Int(c[o+2]) << 8
s16(c, o) = wrap(u16(c, o))
put16!(c, o, v) = (c[o+1] = v % UInt8; c[o+2] = (v >> 8) % UInt8)
wrap(v) = (v + 32768) & 0xffff - 32768                    # to a signed 16-bit number
sat(v) = clamp(v, -32768, 32767)
words(cell, o, n) = [s16(cell, o + 2i) for i in 0:n-1]

# The stream as two groups of bytes for a matrix to read.
groups(X) = [clamp.((X[i:i+15] .>> S_U) .+ 64, 0, 127) for i in 1:16:length(X)]

"""
    acc = matvec(cell, w, acc, gs; sub = false)

`acc` (16-bit, K registers of 16) plus the matrix at offset w times the groups gs (16
bytes each). Group g meets 8·K registers of weights, in eight rounds m. A group has eight
pairs of bytes. In round m the low eight outputs of every register take pair m and the
high eight take pair m + 4 (or m − 4), and the register of weights holds, for each of its
outputs, the two weights of that output's pair. With `sub` the products are taken off.
"""
function matvec(cell, w, acc, gs; sub = false)
    acc = copy(acc)
    K = length(acc) ÷ 16
    for (g, u) in enumerate(gs), m in 0:7, k in 0:K-1, ℓ in 0:15
        j = (m + 4 * (ℓ ≥ 8)) % 8                         # the pair this output takes now
        o = w + (((g - 1) * 8 + m) * K + k) * 32 + 2ℓ
        pr = sat(u[2j+1] * s8(cell, o) + u[2j+2] * s8(cell, o + 1))
        acc[16k+ℓ+1] = wrap(acc[16k+ℓ+1] + (sub ? -pr : pr))
    end
    acc
end

"""
    next = step!(cell, shape, token; trace = nothing)

Feed token (0-based) to the organelle in `cell`; the token it says comes next. The ring in
the cell moves on by one slot.
"""
function step!(cell::Vector{UInt8}, s::Shape, token::Integer; trace = nothing)
    (; V, F, T, L) = s
    y = Layout(s)
    c = u16(cell, y.slot)
    row = y.tok + y.row * token
    X = words(cell, row + (folded(s) ? R_E : 0), 32)
    s.window && (X = wrap.(X .+ words(cell, y.pos + 64c, 32)))
    for l in 1:L
        if l == 1 && folded(s)
            kb = [s8(cell, row + R_K + i) for i in 0:31]
            qb = [u8(cell, row + R_Q + i) for i in 0:31]
            vb = [s8(cell, row + R_V + 2i) for i in 0:31]
        else
            a = matvec(cell, y.wqkv[l], words(cell, y.bqkv[l], 96), groups(X))
            qb = clamp.(a[1:32] .>> S_Q, 0, 31)
            kb = clamp.(a[33:64] .>> S_K, -128, 127)
            vb = clamp.(a[65:96] .>> S_V, -128, 127)
        end
        # Into the ring: the key in sixteen rows, the value between its neighbour's bytes.
        for w in 0:15, b in 0:1
            cell[y.ks[l]+w*2T+2c+b+1] = kb[2w+b+1] % UInt8
        end
        for i in 0:31
            cell[y.vs[l]+64*(c>>1)+2i+(c&1)+1] = vb[i+1] % UInt8
        end
        # Scores, kept with 32768 added, as unsigned 16-bit numbers; then weights.
        a = zeros(Int, T, H)
        for h in 0:H-1
            t = [u16(cell, y.tb[l] + h * 4T + 2 * (p + T - c)) for p in 0:T-1]
            for w in 4h:4h+3, p in 0:T-1
                o = y.ks[l] + w * 2T + 2p
                t[p+1] = (t[p+1] + sat(qb[2w+1] * s8(cell, o) + qb[2w+2] * s8(cell, o + 1))) & 0xffff
            end
            steps = [min((maximum(t) - x) >> S_E, 15) for x in t]
            n = ndigits(sum(Int(LUT[i+1]) for i in steps); base = 2)
            a[:, h+1] = [norm(i, n) for i in steps]
        end
        trace === nothing || push!(trace, (; l, kb, qb, vb, a = copy(a)))
        # Mix the values: value byte i belongs to head i ÷ 8.
        o = zeros(Int, 32)
        for P in 0:T÷2-1, i in 0:31
            at = y.vs[l] + 64P + 2i
            o[i+1] = wrap(o[i+1] + sat(a[2P+1, i÷8+1] * s8(cell, at) + a[2P+2, i÷8+1] * s8(cell, at + 1)))
        end
        ob = [(o[i:i+15] .>> S_M) .+ 64 for i in (1, 17)]      # 0…127, as the weights sum to at most 255
        X = sat.(X .+ matvec(cell, y.wo[l], words(cell, y.bo[l], 32), ob) .>> S_O)
        # Think.
        hid = matvec(cell, y.w1[l], words(cell, y.b1[l], F), groups(X))
        hb = [clamp.(hid[i:i+15] .>> S_H, 0, 127) for i in 1:16:F]
        X = sat.(X .+ matvec(cell, y.w2[l], words(cell, y.b2[l], 32), hb) .>> S_O)
        trace === nothing || push!(trace, (; l, ob, hb, X = copy(X)))
    end
    t = matvec(cell, y.wout, words(cell, y.bout, V), groups(X); sub = true) .& 0xffff
    trace === nothing || push!(trace, (; t))
    put16!(cell, y.slot, (c + 1) % T)
    argmin(t) - 1
end

"""
    reset!(cell, shape)

Empty the ring: every slot holds the key and the value zero, and the next token goes to
slot 0. The weights stay.
"""
function reset!(cell, s::Shape)
    y = Layout(s)
    cell[1:y.tok] .= 0
    cell
end

# What the assembler needs to know about a shape.
function include_file(s::Shape)
    y = Layout(s)
    io = IOBuffer()
    println(io, "; written by femto.jl: the shape and the layout of the cell")
    for (k, v) in ((:V, s.V), (:F, s.F), (:T, s.T), (:L, s.L), (:WINDOW, Int(s.window)), (:CELL, y.size),
                   (:S_U, S_U), (:S_Q, S_Q), (:S_K, S_K), (:S_V, S_V), (:S_E, S_E), (:S_M, S_M), (:S_O, S_O), (:S_H, S_H),
                   (:O_SLOT, y.slot), (:O_Q, y.q), (:O_X, y.x), (:O_WORK, y.work), (:O_TOK, y.tok), (:ROWBITS, trailing_zeros(y.row)),
                   (:R_K, R_K), (:R_Q, R_Q), (:R_V, R_V), (:R_E, folded(s) ? R_E : 0),
                   (:O_POS, y.pos), (:O_BOUT, y.bout), (:O_WOUT, y.wout))
        println(io, "%define $k $v")
    end
    for l in 1:s.L, f in (:ks, :vs, :bqkv, :wqkv, :tb, :bo, :wo, :b1, :w1, :b2, :w2)
        println(io, "%define O_$(uppercase(String(f)))$(l-1) $(getfield(y, f)[l])")
    end
    println(io, "%define NORMS ", join(Int.(NORMS), ", "))
    println(io, "%define LUT ", join(Int.(LUT), ", "))
    String(take!(io))
end

"""
    cell = random_cell(rng, shape; size = 24)

A cell with random weights of about the given size, for testing: not a trained model.
"""
function random_cell(rng, s::Shape; size = 24)
    y = Layout(s)
    cell = zeros(UInt8, y.size)
    cell[y.tok+1:end] = reinterpret(UInt8, round.(Int8, clamp.(size .* randn(rng, y.size - y.tok), -128, 127)))
    for t in 0:s.V-1
        row = y.tok + y.row * t
        for i in 0:31                                    # a vector of stream size
            put16!(cell, row + (folded(s) ? R_E : 0) + 2i, round(Int, 600 * randn(rng)))
        end
        folded(s) || continue
        for i in 0:31                                    # a query is at most 31; a value is stored twice
            cell[row+R_Q+i+1] = rand(rng, 0:31)
            cell[row+R_V+2i+2] = cell[row+R_V+2i+1]
        end
    end
    for i in 0:(s.window ? 32s.T - 1 : -1)
        put16!(cell, y.pos + 2i, round(Int, 300 * randn(rng)))
    end
    for l in 1:s.L, h in 0:H-1                           # the bias of each age, and a second copy
        b = round.(Int, 800 .* randn(rng, s.T))
        for i in 0:2s.T-1
            put16!(cell, y.tb[l] + h * 4s.T + 2i,
                   s.window ? (i ≤ s.T ? 32768 : 0) : 32768 + b[mod(-i, s.T)+1])
        end
    end
    cell
end
