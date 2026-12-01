# Boot and run soma twice, using saved genes and a request-by-request shadow in the second run.
#     julia --startup-file=no -t 4 test/smoke.jl [genes=results/m2] [fs=results/m1/fs-D64-L3-H4-s1.gene]
#
# build/m2/boot.img is the 40,960 bytes of the machine immediately before SPAWN 0,
# in space order. build/m2/smoke.trace describes the model run in this format:
#   R depth agent outcome | token token ...
#   p pid exit output
#   memory hash
#   m offset bytes
#   end requests
# Request lines are in the order they begin, including SENDs (depth 0 at the kernel).
# Tokens are decimal with the vocabulary's 1-based numbering. An outcome is a two-digit
# hex reply or a word such as fail or malformed. Pids are decimal. A process line has a
# two-digit hex exit code and its bytes in hex, using "-" for no exit or empty output.
# The memory hash is 64-bit FNV-1a in hex. Each m line gives 64 bytes in hex at a hex
# offset from the beginning of the machine. The end line gives the decimal request count.

include(joinpath(dirname(@__DIR__), "ref", "os", "OS.jl"))
include(joinpath(dirname(@__DIR__), "train", "models.jl"))
using LinearAlgebra, Printf

const SOMA_ROOT = dirname(@__DIR__)

function smoke_paths(args)
    paths = Dict("genes" => joinpath(SOMA_ROOT, "results", "m2"),
                 "fs" => joinpath(SOMA_ROOT, "results", "m1", "fs-D64-L3-H4-s1.gene"))
    for arg in args
        parts = split(arg, '='; limit = 2)
        length(parts) == 2 || throw(ArgumentError("expected genes=path or fs=path"))
        key, value = parts
        haskey(paths, key) || throw(ArgumentError("unknown smoke argument $key"))
        paths[key] = value
    end
    paths
end

function smoke_models(paths)
    models = Dict{Symbol, Any}()
    labels = Dict{Symbol, String}()
    for name in OS.AGENT_ORDER
        agent = OS.AGENTS[name]
        path = name == :filesystem ? paths["fs"] : joinpath(paths["genes"], "$name.gene")
        if isfile(path)
            loaded = load_agent_model(path, agent.kind)
            c = loaded.config
            c.T >= agent.limit - 1 || error("$path has context $(c.T); $(agent.limit - 1) needed")
            minimum_vocab = name == :filesystem ? 24 : OS.VOCABULARY
            c.V >= minimum_vocab || error("$path has vocabulary $(c.V); $minimum_vocab needed")
            models[name] = loaded.model
            labels[name] = "gene V=$(c.V) D=$(c.D) H=$(c.H) F=$(c.F) L=$(c.L) T=$(c.T), $(loaded.parameters) parameters"
        else
            labels[name] = "reference fallback (missing $(relpath(path, SOMA_ROOT)))"
        end
    end
    models, labels
end

said(outcome::Int) = string(outcome; base = 16, pad = 2)
said(outcome) = string(outcome)
exit_code(code) = code === nothing ? "-" : said(code)

function fnv1a(bytes)
    h = 0xcbf29ce484222325
    for b in bytes
        h = (h ⊻ b) * 0x00000100000001b3
    end
    h
end

function write_smoke_trace(io, system)
    for record in system.trace
        tr = record.transcript
        println(io, "R ", record.depth, ' ', record.name, ' ', said(tr.outcome), " | ", join(tr.tokens, ' '))
    end
    for pid in 0:OS.PIDS-1
        result = OS.process_result(system, pid)
        bytes = isempty(result.output) ? "-" : bytes2hex(result.output)
        println(io, "p ", pid, ' ', exit_code(result.code), ' ', bytes)
    end
    memory = system.memory
    println(io, "memory ", string(fnv1a(memory); base = 16, pad = 16))
    for offset in 0:64:length(memory)-1
        println(io, "m ", string(offset; base = 16, pad = 4), ' ', bytes2hex(view(memory, offset+1:offset+64)))
    end
    println(io, "end ", length(system.trace))
end

function report_agents(system, labels)
    for name in OS.AGENT_ORDER
        stats = system.stats[name]
        n = stats.requests
        share = n == 0 ? "n/a" : @sprintf("%.1f%%", 100 * stats.exact / n)
        faults = isempty(stats.faults) ? "0" :
            join(("$kind=$count" for (kind, count) in sort!(collect(stats.faults); by = first)), ", ")
        println("  ", name, " (", OS.AGENTS[name].kind, ", ", labels[name], ")")
        println("    requests ", n, ", exact ", stats.exact, "/", n, " (", share, ")",
                ", outcomes differing ", stats.outcome_differences, "/", n - stats.outcomes_unknown,
                ", outcomes unknown ", stats.outcomes_unknown, ", faults ", faults)
        difference = stats.first_difference
        if difference !== nothing
            println("    first difference at request ", difference.index)
            println("      model  ", said(difference.actual.outcome), " | ", OS.spell(difference.actual))
            println("      shadow ", said(difference.shadow.outcome), " | ", OS.spell(difference.shadow))
        end
    end
end

function report_processes(reference, model)
    for pid in 0:OS.PIDS-1
        r = OS.process_result(reference, pid)
        m = OS.process_result(model, pid)
        if r.state == m.state == 0 && isempty(r.output) && isempty(m.output)
            continue
        end
        agrees = r == m ? "agree" : "differ"
        @printf("  pid %d  reference output %s exit %s state %02x  model output %s exit %s state %02x  %s\n",
                pid, repr(String(copy(r.output))), exit_code(r.code), r.state,
                repr(String(copy(m.output))), exit_code(m.code), m.state, agrees)
    end
end

function report_run(label, system, seconds)
    @printf("%s %s after %d/%d steps, %d requests, %d timer traps, %.2f s\n",
            label, system.status, system.steps, OS.STEP_BUDGET, length(system.trace),
            system.timer_traps, seconds)
end

function smoke(args = ARGS)
    # A single BLAS thread keeps the reductions deterministic for these small matrices.
    BLAS.set_num_threads(1)
    start = time()
    models, labels = smoke_models(smoke_paths(args))
    image = OS.boot_image()
    reference, model = OS.System(; memory = image), OS.System(; memory = image, models, shadow = true)
    reference_seconds = @elapsed OS.run_system!(reference)
    model_seconds = @elapsed OS.run_system!(model)

    out = joinpath(SOMA_ROOT, "build", "m2")
    mkpath(out)
    write(joinpath(out, "boot.img"), image)
    open(joinpath(out, "smoke.trace"), "w") do io
        write_smoke_trace(io, model)
    end

    report_run("Reference", reference, reference_seconds)
    report_run("Model", model, model_seconds)
    report_agents(model, labels)
    println("Process results")
    report_processes(reference, model)
    @printf("Wall time %.2f s\n", time() - start)
end

if abspath(PROGRAM_FILE) == @__FILE__
    smoke()
end
