include(joinpath(@__DIR__, "..", "kernel.jl"))
a = parse.(Int, ARGS[1:4])
k = Kern(); token!(k, Shape(a...; window = length(ARGS) > 4)); o = schedule!(k)
pos = Dict(i => p for (p,i) in enumerate(o)); last = Dict{Int,Int}(); first = Dict{Int,Int}()
for i in o, r in [k.ins[i].use; k.ins[i].def]; last[r] = pos[i]; get!(first, r, pos[i]); end
live = zeros(Int, length(o)); for (r, f) in first; k.class[r] == :v && (live[f:last[r]] .+= 1); end
p = argmax(live)
println("peak ", maximum(live), " at ", p, " of ", length(o), ", cycle ", k.ins[o[p]].start, ", ", k.ins[o[p]].note, "; over 16 at ", count(>(16), live))
notes = Dict{String,Int}()
for (r,f) in first
    k.class[r] == :v && f <= p <= last[r] || continue
    a = k.ins[k.lastdef[r]]; key = a.note * " " * split(a.text)[1]; notes[key] = get(notes, key, 0) + 1
end
for (key, v) in sort(collect(notes)); println("  ", v, "  ", key); end
