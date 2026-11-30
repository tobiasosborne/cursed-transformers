# Compare what the runner wrote (src/serve.asm) with what the Julia model did
# (test/workload.jl), token for token and byte for byte.
#
#     julia --startup-file=no test/transcripts.jl stem.expect output
#
# Lines of the output that are not transcripts (R), the memory (memory, m) or the end are
# ignored, so the booted machine's serial output can be given as it is.

keep(l) = startswith(l, "R ") || startswith(l, "memory ") || startswith(l, "m ") || startswith(l, "end ")
records(path) = filter(keep, rstrip.(split(read(path, String), '\n')))

expected, computed = records(ARGS[1]), records(ARGS[2])
transcripts(rs) = [split(r, " | ") for r in rs if startswith(r, "R ")]
memory(rs) = hex2bytes(join(split(r)[3] for r in rs if startswith(r, "m ")))

E, C = transcripts(expected), transcripts(computed)
tokens = sum(length(split(e[2])) for e in E; init = 0)
same = 0
for (k, e) in enumerate(E)
    k ≤ length(C) || break
    c = C[k]
    if c == e
        global same += 1
    else
        a, b = split(e[2]), split(c[2])
        t = something(findfirst(i -> i > length(b) || a[i] != b[i], eachindex(a)), length(a) + 1)
        println("request $k differs from token $t:\n  expected  ", join(e, " | "), "\n  computed  ", join(c, " | "))
    end
end
bytes = length(memory(expected))
memory_same = memory(expected) == memory(computed) && bytes == 4096
rest_same = expected == computed                        # checksum and end line included
ok = same == length(E) == length(C) && memory_same && rest_same
println(ok ? "ok    " : "FAIL  ", ARGS[2], ": ", same, " of ", length(E), " transcripts identical (",
        length(C), " written, ", tokens, " tokens expected); memory ",
        memory_same ? "identical ($bytes bytes)" : "differs", "; ",
        rest_same ? "output identical" : "output differs")
exit(ok ? 0 : 1)
