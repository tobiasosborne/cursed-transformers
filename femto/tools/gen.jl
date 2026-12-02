# gen.jl V F T L: kernels for a grid of scheduler settings, into build/scan/
include(joinpath(@__DIR__, "..", "kernel.jl"))
let a = parse.(Int, ARGS[1:4]), s = Shape(a...)
    mkpath("build/scan")
    for limit in (15, 14, 13, 12, 11), ahead in (0, 1, 2, 3), window in (2, 6, 16), width in (4, 5, 6)
        name = "build/scan/k-$limit-$ahead-$window-$width.asm"
        try
            open(name, "w") do io; kernel(s; io, limit, ahead, window, width); end
        catch e
            rm(name; force = true)
        end
    end
end
