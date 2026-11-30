# What happens after the first error. The model alone serves long workloads with nothing
# stopping it once it goes wrong; the reference serves the same requests on its own copy.
#
#     julia -t 8 train/aftermath.jl <gene> [runs=64] [cap=2000] [first=1]
#
# Workloads are those of `lifetimes` (train/measure.jl), runs first…first+runs-1.
# For every run that diverges: the share of later requests with a wrong outcome, faults,
# and how many bytes differ from the reference over time. Every byte that comes to differ
# is followed: which table it is in, which request made it differ, and which request (if
# any) made it agree again.

include(joinpath(@__DIR__, "measure.jl"))
using Serialization

const TABLES = Dict(0 => "directory", 1 => "inodes", 2 => "files", 3 => "offsets", 4 => "data")
tablename(a) = get(TABLES, a >> 8, "other")

"""
    follow_damage(θ, c, start, requests)

Runs model and reference side by side. Returns per-request (outcome differs, faulted,
bytes differing) and a list of events (k, :breaks | :heals, address, request kind).
"""
function follow_damage(θ, c, start, rs)
    memory, shadow = copy(start), copy(start)
    n = length(rs)
    differ, faulted, bytes = falses(n), falses(n), zeros(Int, n)
    events = Tuple{Int, Symbol, Int, String}[]
    bad = Set{Int}()
    for (k, r) in enumerate(rs)
        ours, theirs = run!(agent(θ, c), memory, r), serve!(shadow, r)
        differ[k] = ours.outcome != theirs.outcome
        faulted[k] = ours.outcome in (:malformed, :overrun)
        now = Set(findall(memory .!= shadow) .- 1)
        for a in setdiff(now, bad)
            push!(events, (k, :breaks, a, WORDS[r[1]]))
        end
        for a in setdiff(bad, now)
            push!(events, (k, :heals, a, WORDS[r[1]]))
        end
        bad = now
        bytes[k] = length(now)
    end
    differ, faulted, bytes, events
end

function main()
    setting(key, default) = (i = findfirst(startswith(key * "="), ARGS);
                             i === nothing ? default : parse(typeof(default), split(ARGS[i], '=')[2]))
    θ, c = read_gene(ARGS[1]); θ = Float32.(θ)
    runs, cap, first_run = setting("runs", 64), setting("cap", 2000), setting("first", 1)
    ids = first_run:first_run+runs-1
    res = Vector{Any}(undef, runs)
    PicoGPT.without_blas_threads() do
        Threads.@threads :dynamic for j in 1:runs
            start, rs, _ = workload(Xoshiro(30_000 + ids[j]), cap)
            res[j] = follow_damage(θ, c, start, rs)
        end
    end
    serialize(replace(ARGS[1], ".gene" => "") * "-aftermath.jls", (; ids, res))   # raw, in case
    println(ARGS[1], ": $runs runs of $cap requests")
    diverged = 0
    breaks, heals, healers = Dict{String, Int}(), Dict{String, Int}(), Dict{String, Int}()
    unhealed = Dict{String, Int}()
    allwrong, allafter, allfaults, worst = 0, 0, 0, 0
    for (i, (d, f, b, ev)) in zip(ids, res)
        k = findfirst(d .| (b .> 0) .| f)
        k === nothing && continue
        diverged += 1
        after = k+1:cap
        allwrong += count(d[after]); allafter += length(after); allfaults += count(f[k:end])
        worst = max(worst, maximum(b))
        for (_, what, a, kind) in ev
            if what == :breaks
                breaks[tablename(a)] = get(breaks, tablename(a), 0) + 1
            else
                heals[tablename(a)] = get(heals, tablename(a), 0) + 1
                healers[kind] = get(healers, kind, 0) + 1
            end
        end
        last_bad = Set{Int}()
        for (_, what, a, _) in ev
            what == :breaks ? push!(last_bad, a) : delete!(last_bad, a)
        end
        for a in last_bad
            unhealed[tablename(a)] = get(unhealed, tablename(a), 0) + 1
        end
        @printf("  run %3d: first divergence at %4d; afterwards %3d wrong outcomes of %4d (%.2f %%), %d faults; bytes differing: max %d, at end %d; first differing byte in %s\n",
                i, k, count(d[after]), length(after), 100 * mean(d[after]), count(f[k:end]), maximum(b), b[end],
                isempty(ev) ? "-" : tablename(ev[1][3]))
    end
    @printf("%d of %d runs diverged; after divergence %.3f %% wrong outcomes (%d of %d), %d faults; most bytes differing at once: %d\n",
            diverged, runs, 100 * allwrong / max(allafter, 1), allwrong, allafter, allfaults, worst)
    println("bytes that came to differ, by table: ", breaks)
    println("bytes that agreed again, by table:   ", heals)
    println("requests that made them agree again: ", healers)
    println("bytes still differing at the end:    ", unhealed)
end

abspath(PROGRAM_FILE) == (@__FILE__) && main()
