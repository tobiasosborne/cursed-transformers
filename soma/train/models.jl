# Greedy agents from saved genes. Included by test/smoke.jl.
#     julia --startup-file=no -t 4 test/smoke.jl

isdefined(@__MODULE__, :read_gene) || include(joinpath(@__DIR__, "measure.jl"))

function next_logits(θ, config, tokens)
    logits = first(gpt(θ, reshape(tokens, :, 1), config))
    view(logits, :, length(tokens))
end

procedure_model(θ, config) = tokens -> argmax(next_logits(θ, config, tokens))

function decision_model(θ, config)
    function decide(tokens, allowed)
        logits = next_logits(θ, config, tokens)
        # Match a masked argmax over the vocabulary, with the smaller token first on ties.
        argmax(token -> (logits[token], -token), allowed)
    end
end

function load_agent_model(path, kind)
    θ, config = read_gene(path)
    model = kind == :decision ? decision_model(θ, config) : procedure_model(θ, config)
    (; model, config, parameters = length(θ))
end
