include(joinpath(@__DIR__, "..", "kernel.jl"))
let a = parse.(Int, ARGS[1:4])
    k = Kern(); token!(k, Shape(a...; window = length(ARGS) > 4)); o = schedule!(k)
    notes = unique(x.note for x in k.ins)
    for nt in notes
        all = [x.start for x in k.ins if x.note == nt]; mul = [x.start for x in k.ins if x.note == nt && startswith(x.text, "vpmaddubsw")]
        println(rpad(nt, 30), " all ", lpad(minimum(all), 4), "–", lpad(maximum(all), 4), isempty(mul) ? "" : "   multiplies $(length(mul)): $(minimum(mul))–$(maximum(mul))")
    end
    ms = sort([x.start for x in k.ins if x.pipe == :mul])
    println("multiplier pipe: ", length(ms), " instructions, cycles ", ms[1], "–", ms[end], "; idle inside ", ms[end] - ms[1] + 1 - length(ms))
end
