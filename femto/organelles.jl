# Organelles made by hand: cells whose weights are written down, not trained. They show
# that the kernel computes what the definition says a transformer computes, and they are
# the way into the format for whoever trains one.

include(joinpath(@__DIR__, "femto.jl"))

"""
    pack!(cell, w, W)

Write the matrix W (outputs × inputs, whole numbers in −128…127) where `matvec` reads it,
at offset w: the inputs are the bytes of the groups in turn, sixteen to a group.
"""
function pack!(cell, w, W::AbstractMatrix{<:Integer})
    K = size(W, 1) ÷ 16
    for o in 0:size(W, 1)-1, b in 0:size(W, 2)-1
        g, bb = divrem(b, 16); j = bb ÷ 2                   # group, byte, pair
        k, ℓ = divrem(o, 16)
        m = ℓ < 8 ? j : (j + 4) % 8                         # the round in which output ℓ takes pair j
        cell[w+((g*8+m)*K+k)*32+2ℓ+bb%2+1] = Int8(W[o+1, b+1]) % UInt8
    end
    cell
end

"""
    cell = echo(shape; period)

A ring oscillator: an organelle that says the token it was fed `period − 1` tokens before
the last. Feed it any `period` tokens and then its own answers, and it repeats them for
ever. V at most 32, one block.

How: every head looks at one age only (the bias of that age is 0, of every other so low
that the table gives it no weight), and takes nothing from keys and queries, which are
zero. A token's value is its number, as one byte of 32 set to 127. The output matrix
copies the mixed value into the stream, the hidden layer does nothing, and the readout
finds the byte that is set.
"""
function echo(s::Shape; period = s.T)
    s.L == 1 && !s.window && s.V ≤ 32 && 2 ≤ period ≤ s.T || throw(ArgumentError("echo needs a ring of one block, V ≤ 32, 2 ≤ period ≤ T"))
    y = Layout(s)
    cell = zeros(UInt8, y.size)
    for v in 0:s.V-1, b in 0:1                              # the value: byte v is 127, and is stored twice
        cell[y.tok+y.row*v+R_V+2v+b+1] = 127
    end
    for h in 0:H-1, i in 0:2s.T-1                           # the age that entry i of the table stands for is −i mod T
        put16!(cell, y.tb[1] + h * 4s.T + 2i, 32768 + (mod(-i, s.T) == period - 1 ? 0 : -8000))
    end
    # the mixed value is 126 where the byte was set and 64 elsewhere; 64·(126 − 64) >> 2 = 992, about 1.0
    pack!(cell, y.wo[1], [o == b ? 64 : 0 for o in 0:31, b in 0:31])
    for o in 0:31; put16!(cell, y.bo[1] + 2o, -64 * 64); end
    pack!(cell, y.wout, [v == b ? 64 : 0 for v in 0:s.V-1, b in 0:31])
    for v in 0:s.V-1; put16!(cell, y.bout + 2v, 32767); end
    cell
end
