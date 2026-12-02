# The assembly against the definition: the same tokens, and the same cell, byte for byte.
#
#     julia test.jl build/<shape>/libfemto.so V F T L [window]

include("organelles.jl")
using Random, Test

lib = abspath(ARGS[1])
s = Shape(parse.(Int, ARGS[2:5])...; window = length(ARGS) > 5)
y = Layout(s)
asm_step!(cell, token) = Int(ccall((:femto_step, lib), Cint, (Ptr{UInt8}, Cint), cell, token))
asm_run!(cell, token, out) = Int(ccall((:femto_run, lib), Cint, (Ptr{UInt8}, Cint, Clong, Ptr{UInt8}), cell, token, length(out), out))
aligned(cell) = (a = Vector{UInt8}(undef, length(cell) + 64); o = (64 - UInt(pointer(a)) % 64) % 64; v = view(a, o+1:o+length(cell)); v .= cell; v)

# Everything outside the lines the assembly uses for itself.
state(cell) = [cell[1:y.q]; cell[y.ks[1]+1:end]]

@testset "femto $(s)" begin
    for (seed, size) in ((1, 8), (2, 16), (3, 24), (4, 40), (5, 80)), fed in (:itself, :noise)
        rng = Xoshiro(seed)
        ref = random_cell(rng, s; size)
        asm = aligned(ref)
        n = s.window ? s.T : 5s.T + 7
        a = b = rand(rng, 0:s.V-1)
        same = true
        for i in 1:n
            a′, b′ = step!(ref, s, a), asm_step!(asm, b)
            same &= a′ == b′ && state(ref) == state(asm)
            same || (println("seed $seed size $size $fed: differs at token $i: $a′ against $b′"); break)
            a = b = fed == :itself ? a′ : rand(rng, 0:s.V-1)
        end
        @test same
    end
    # femto_run is femto_step, fed back
    if !s.window
        ref = random_cell(Xoshiro(9), s; size = 20); asm = aligned(ref)
        out = zeros(UInt8, 300)
        last = asm_run!(asm, 3, out)
        tok = 3
        want = [(tok = step!(ref, s, tok)) for _ in 1:300]
        @test out == want && last == want[end] && state(ref) == state(asm)
    end
    # an organelle made by hand: fed a pattern once, it repeats it for ever
    if !s.window && s.L == 1 && s.V ≤ 32
        for period in (2, 7, s.T)
            pattern = rand(Xoshiro(period), 0:s.V-1, period)
            ref = echo(s; period); asm = aligned(ref)
            a = b = 0
            for x in pattern; a = step!(ref, s, x); b = asm_step!(asm, x); end
            out = zeros(UInt8, 20period)
            asm_run!(asm, b, out)
            got = [b; out[1:end-1]]                         # what it said, from the first free token on
            @test a == b && got == [pattern[mod1(i, period)] for i in 1:20period]
        end
    end
end
