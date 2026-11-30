# Genes and test cases, in the form the assembly reads (see src/gpt.asm).
#
# The model and its training are PicoGPT's, copied unchanged into train/picogpt at commit
# 1d4aabf of ~/Projects/PicoGPT.jl.

include(joinpath(@__DIR__, "picogpt", "src", "PicoGPT.jl"))
using .PicoGPT, Random, Printf

const BUILD = joinpath(dirname(@__DIR__), "build")

"""
    write_gene(path, θ, c)

A model as the assembly reads it: "SOMAGENE", then V D H F L T p as 64-bit integers, then
θ and the positional code P (D×T) as doubles.
"""
function write_gene(path, θ, c::Config)
    length(θ) == nparams(c) || throw(DimensionMismatch("θ does not fit the shape"))
    mkpath(dirname(path))
    open(path, "w") do io
        write(io, "SOMAGENE", Int64[c.V, c.D, c.H, c.F, c.L, c.T, length(θ)])
        write(io, Float64.(θ), Float64.(positions(c.D, c.T)))
    end
    path
end

"""
    write_cases(stem, θ, c, x)

Test cases for the forward pass. Column b of x holds n token ids (counted from 1).
`stem.cases` gets the count, n, and the ids counted from 0 as 32-bit integers;
`stem.logits` gets the logits PicoGPT computes, V×n doubles per case.
"""
function write_cases(stem, θ, c::Config, x)
    open(stem * ".cases", "w") do io
        write(io, Int64[size(x, 2), size(x, 1)], UInt32.(vec(x) .- 1))
    end
    write(stem * ".logits", first(gpt(θ, x, c)))
end
