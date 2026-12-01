# Boot each workload with the references and with the saved genes and their shadow.
#     julia --startup-file=no -t 4 test/smoke.jl [genes=results/m2] [fs=results/m1/fs-D64-L3-H4-s1.gene]
#         [variants=8] [allow_fallback=false]
#
# build/m2/boot.img is the 40,960 bytes of the machine immediately before SPAWN 0,
# in space order. Only an all-gene run writes the canonical image and trace. With
# allow_fallback=true, a mixed run writes both files and agents.txt in build/m2/mixed/.
# build/m2/smoke.trace describes the seed 0 model run in this format:
#   R depth agent outcome | token token ...
#   I pid pc opcode operand acc F slice
#   T pid pc - - acc F slice
#   p pid exit output
#   memory hash
#   m offset bytes
#   end requests stop_reason steps
# Request lines are in the order they begin, including SENDs (depth 0 at the kernel).
# Tokens are decimal with the vocabulary's 1-based numbering. An outcome is a two-digit
# hex reply or a word such as fail or malformed. Processor state is recorded before
# the attempt or timer. The pc, opcode, operand and acc are two-digit hex. A fault page
# replaces the operand as @ followed by two hex digits. A missing field is "-".
# Pid, F and slice are decimal. A process line has a
# two-digit hex exit code and its bytes in hex, using "-" for no exit or empty output.
# The memory hash is 64-bit FNV-1a in hex. Each m line gives 64 bytes in hex at a hex
# offset from the beginning of the machine. Request and step counts are decimal.

include(joinpath(dirname(@__DIR__), "ref", "os", "OS.jl"))
include(joinpath(dirname(@__DIR__), "train", "models.jl"))
using LinearAlgebra, Printf

const SOMA_ROOT = dirname(@__DIR__)

function smoke_options(args)
    options = Dict("genes" => joinpath(SOMA_ROOT, "results", "m2"),
                   "fs" => joinpath(SOMA_ROOT, "results", "m1", "fs-D64-L3-H4-s1.gene"),
                   "variants" => "8", "allow_fallback" => "false")
    for arg in args
        parts = split(arg, '='; limit = 2)
        length(parts) == 2 || throw(ArgumentError("expected key=value, got $arg"))
        key, value = parts
        haskey(options, key) || throw(ArgumentError("unknown smoke argument $key"))
        options[key] = value
    end
    variants = parse(Int, options["variants"])
    variants >= 0 || throw(ArgumentError("variants must be nonnegative"))
    (; genes = options["genes"], fs = options["fs"], variants,
       allow_fallback = parse(Bool, options["allow_fallback"]))
end

function smoke_models(options)
    models = Dict{Symbol, Any}()
    limits = Dict{Symbol, Int}()
    labels = Dict{Symbol, String}()
    paths = Dict(name => (name == :filesystem ? options.fs : joinpath(options.genes, "$name.gene"))
                 for name in OS.AGENT_ORDER)
    missing = [paths[name] for name in OS.AGENT_ORDER if !isfile(paths[name])]
    if !options.allow_fallback && !isempty(missing)
        error("the canonical smoke run requires all nine genes. Missing files:\n  " *
              join(missing, "\n  "))
    end
    for name in OS.AGENT_ORDER
        agent = OS.AGENTS[name]
        path = paths[name]
        if isfile(path)
            loaded = load_agent_model(path, agent.kind)
            c = loaded.config
            minimum_vocab = name == :filesystem ? 24 : OS.VOCABULARY
            c.V >= minimum_vocab || error("$path has vocabulary $(c.V); $minimum_vocab needed")
            minimum_context = agent.kind == :decision ? agent.limit - 1 :
                maximum(sent + 1 for (owner, sent, _) in values(OS.SERVICES) if owner == name)
            c.T >= minimum_context || error("$path has context $(c.T); $minimum_context needed")
            models[name] = loaded.model
            limits[name] = min(agent.limit, c.T + 1)
            labels[name] = "gene $(relpath(path, SOMA_ROOT)), V=$(c.V) D=$(c.D) H=$(c.H) F=$(c.F) L=$(c.L) T=$(c.T), $(loaded.parameters) parameters"
            if limits[name] < agent.limit
                labels[name] *= ", limit $(limits[name])/$(agent.limit) tokens"
            end
        else
            labels[name] = "reference fallback (missing $(relpath(path, SOMA_ROOT)))"
        end
    end
    models, limits, labels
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
    next_step = 1
    for i in 0:length(system.trace)
        while next_step <= length(system.processor_trace)
            step = system.processor_trace[next_step]
            step.after_requests == i || break
            operand = step.fault_page === nothing ? exit_code(step.operand) : "@" * said(step.fault_page)
            println(io, step.timer ? 'T' : 'I', ' ', step.pid, ' ', said(step.pc), ' ',
                    exit_code(step.opcode), ' ', operand, ' ', said(step.acc), ' ',
                    Int(step.failed), ' ', step.slice)
            next_step += 1
        end
        i == length(system.trace) && break
        record = system.trace[i + 1]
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
    println(io, "end ", length(system.trace), ' ', system.status, ' ', system.steps)
end

function report_stats(stats, decision)
    n = sum(s.requests for s in stats)
    unknown = sum(s.outcomes_unknown for s in stats)
    faults = Dict{Symbol, Int}()
    for s in stats, (kind, count) in s.faults
        faults[kind] = get(faults, kind, 0) + count
    end
    fault_text = isempty(faults) ? "0/$n" :
        join(("$kind=$count/$n" for (kind, count) in sort!(collect(faults); by = first)), ", ")
    println("    exact ", sum(s.exact for s in stats), "/", n,
            ", model exact ", sum(s.invoked_exact for s in stats), "/", sum(s.invoked for s in stats),
            ", outcomes differing ", sum(s.outcome_differences for s in stats), "/", n - unknown,
            ", unknown ", unknown, "/", n,
            " (reference undefined ", sum(s.reference_undefined for s in stats), "/", n, ")",
            ", faults ", fault_text)
    if decision
        println("    declined exact ", sum(s.declined_exact for s in stats), "/", sum(s.declined for s in stats),
                ", model exact with multiple legal first tokens ", sum(s.multiple_exact for s in stats), "/",
                sum(s.multiple for s in stats))
    end
end

function report_agents(runs, labels)
    for name in OS.AGENT_ORDER
        kind = OS.AGENTS[name].kind
        println("  ", name, " (", kind, ", ", labels[name], ")")
        stats = [r.agents[name] for r in runs]
        report_stats(stats, kind == :decision)
        ix = findfirst(s -> s.first_difference !== nothing, stats)
        ix === nothing && continue
        difference = stats[ix].first_difference
        println("    first difference in seed ", ix - 1, ", request ", difference.index)
        println("      served ", said(difference.actual.outcome), " | ", OS.spell(difference.actual))
        println("      shadow ", said(difference.shadow.outcome), " | ", OS.spell(difference.shadow))
    end
end

function report_services(runs)
    for service in sort!(collect(keys(OS.SERVICES)))
        println("  ", OS.WORDS[service])
        report_stats([r.services[service] for r in runs],
                     OS.AGENTS[OS.SERVICES[service][1]].kind == :decision)
    end
end

function report_processes(reference, model; details)
    results = [(pid, OS.process_result(reference, pid), OS.process_result(model, pid))
               for pid in 0:OS.PIDS-1]
    active = filter(results) do (_, r, m)
        r.state != 0 || m.state != 0 || !isempty(r.output) || !isempty(m.output)
    end
    matches = count(((_, r, m),) -> r == m, active)
    println("  process results agree ", matches, "/", length(active))
    for (pid, r, m) in active
        details || r != m || continue
        @printf("  pid %d  reference output %s exit %s state %02x  model output %s exit %s state %02x  %s\n",
                pid, repr(String(copy(r.output))), exit_code(r.code), r.state,
                repr(String(copy(m.output))), exit_code(m.code), m.state, r == m ? "agree" : "differ")
    end
    matches == length(active)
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
    options = smoke_options(args)
    models, limits, labels = smoke_models(options)
    mixed = length(models) != length(OS.AGENT_ORDER)
    runs = map(0:options.variants) do seed
        image = OS.workload(seed).image
        reference = OS.System(; memory = image)
        model = OS.System(; memory = image, models, limits, shadow = true)
        reference_seconds = @elapsed OS.run_system!(reference)
        model_seconds = @elapsed OS.run_system!(model)

        println("Seed ", seed, seed == 0 ? " (canonical workload)" : "")
        report_run("  Reference", reference, reference_seconds)
        report_run(mixed ? "  Mixed" : "  Model", model, model_seconds)
        agrees = report_processes(reference, model; details = seed == 0)
        if seed == 0
            out = joinpath(SOMA_ROOT, "build", "m2")
            mixed && (out = joinpath(out, "mixed"))
            mkpath(out)
            write(joinpath(out, "boot.img"), image)
            open(io -> write_smoke_trace(io, model), joinpath(out, "smoke.trace"), "w")
            if mixed
                open(joinpath(out, "agents.txt"), "w") do io
                    for name in OS.AGENT_ORDER
                        println(io, name, ' ', labels[name])
                    end
                end
            end
        end
        flush(stdout)
        (; agents = model.stats, services = model.service_stats, agrees)
    end
    println("Agent totals across ", length(runs), " workloads")
    report_agents(runs, labels)
    println("Service totals across ", length(runs), " workloads")
    report_services(runs)
    println("All process results agree in ", count(r -> r.agrees, runs), "/", length(runs), " workloads")
    @printf("Wall time %.2f s\n", time() - start)
end

if abspath(PROGRAM_FILE) == @__FILE__
    smoke()
end
