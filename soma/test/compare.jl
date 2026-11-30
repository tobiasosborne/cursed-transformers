# Compare logits computed by the assembly with PicoGPT's.
#
#     julia --startup-file=no test/compare.jl expected.logits computed [tolerance]
#
# `computed` is either raw doubles (the Linux harness) or text with one double per line as
# 16 hexadecimal digits (the serial port of the booted machine; other lines are ignored).

expected = reinterpret(Float64, read(ARGS[1]))
tolerance = length(ARGS) ≥ 3 ? parse(Float64, ARGS[3]) : 1e-12

raw = read(ARGS[2])
hexline(l) = length(l) == 16 && all(isxdigit, l)
computed = if all(b -> b in UInt8.(collect("\r\n")) || isprint(Char(b)), raw)
    [reinterpret(Float64, parse(UInt64, l; base = 16)) for l in strip.(split(String(raw), '\n')) if hexline(l)]
else
    reinterpret(Float64, raw)
end

length(computed) == length(expected) ||
    (println("FAIL  ", ARGS[2], ": ", length(computed), " numbers, expected ", length(expected)); exit(1))
worst = maximum(abs.(computed .- expected))
ok = worst ≤ tolerance
println(ok ? "ok    " : "FAIL  ", ARGS[2], ": ", length(expected), " logits, largest difference ", worst)
exit(ok ? 0 : 1)
