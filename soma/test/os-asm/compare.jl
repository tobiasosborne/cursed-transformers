# Compare the assembly request and memory traces with Julia.
# Run with julia --startup-file=no test/os-asm/compare.jl expected actual.

function compare(expected, actual)
    a = readlines(expected)
    b = readlines(actual)
    for i in 1:min(length(a), length(b))
        a[i] == b[i] && continue
        if startswith(a[i], "memory ") && startswith(b[i], "memory ")
            row = findfirst(j -> a[j] != b[j], i+1:min(length(a), length(b)))
            if row !== nothing
                j = i + row
                error("memory row differs\n  expected: $(a[j])\n  actual:   $(b[j])")
            end
        end
        error("trace line $i differs\n  expected: $(a[i])\n  actual:   $(b[i])")
    end
    length(a) == length(b) || error("$(length(b)) lines, expected $(length(a))")
    requests = filter(line -> startswith(line, "R "), a)
    tokens = sum(length(split(last(split(r, " | "; limit = 2)))) for r in requests; init = 0)
    bytes = sum(length(hex2bytes(split(line)[3])) for line in a if startswith(line, "m "); init = 0)
    bytes == 10 * 4096 || error("expected 40960 memory bytes, found $bytes")
    processes = [split(line) for line in a if startswith(line, "p ")]
    output = sum(length(hex2bytes(p[4])) for p in processes if p[4] != "-"; init = 0)
    length(processes) == 8 || error("expected eight process records")
    last(a) == "end $(length(requests))" || error("the end record must give the request count")
    println("ok  $actual: $(length(requests)) requests, $tokens tokens, $bytes memory bytes, ",
            "$output console bytes, $(length(processes)) process records")
end

compare(ARGS...)
