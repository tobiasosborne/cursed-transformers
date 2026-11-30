# The machine an agent lives in.
#
# An agent never touches memory. It writes tokens; the machine carries out the operations
# they spell and writes the results back into the same sequence. A request unrolls as a
# transcript, here a READ by process 5 on its descriptor 2 (← marks the machine's tokens):
#
#     READ 5 2   LOAD 2 5 2 ← 1 3   LOAD 3 5 2 ← 0 0   …   STORE 3 5 2 0 1   REPLY 7 e
#
# Memory is 4096 bytes. An address is three hexadecimal digits and a value is two:
#
#     LOAD a b c          the machine answers with the two digits of memory[abc]
#     STORE a b c v w     memory[abc] ← vw; no answer
#     REPLY v w           the request is done, with the result vw
#     FAIL                the request is done, with no result
#
# The machine enforces this grammar and decides nothing else. An agent that breaks it, or
# does not finish within the context length, has faulted.

# Tokens. The first sixteen are the hexadecimal digits: digit d is token d + 1.
const OPEN, READ, CLOSE = 17, 18, 19                # requests
const LOAD, STORE, REPLY, FAIL = 20, 21, 22, 23     # operations
const PAD = 24                                      # fills out a batch; never in a transcript
const VOCABULARY = 24
const WORDS = [string.(0:15; base = 16); "OPEN"; "READ"; "CLOSE"; "LOAD"; "STORE"; "REPLY"; "FAIL"; "·"]

const MEMORY = 4096
const LIMIT = 97                                    # the longest transcript, in tokens (see fs.jl)

"""
    hex(v, n)

The n hexadecimal digits of v, the highest first, as tokens.
"""
hex(v, n) = [((Int(v) >> (4 * (n - k))) & 15) + 1 for k in 1:n]

"""
    Transcript(tokens, emitted, outcome)

A request and everything that followed. `emitted[t]` says who wrote token t: the agent
(true) or the machine (false; the request itself and the results of every LOAD). The
outcome is the reply 0…255, `:fail`, or a fault: `:malformed` or `:overrun`.
"""
struct Transcript
    tokens::Vector{Int}
    emitted::BitVector
    outcome::Union{Int, Symbol}
end

"""
    spell(transcript)

The transcript as text, with ← before each run of tokens the machine wrote.
"""
function spell(tr::Transcript)
    words = String[]
    for t in eachindex(tr.tokens)
        t > 1 && !tr.emitted[t] && tr.emitted[t - 1] && push!(words, "←")
        tr.tokens[t] ≥ OPEN && t > 1 && push!(words, " ")
        push!(words, WORDS[tr.tokens[t]])
    end
    join(words, ' ')
end

struct Fault <: Exception
    kind::Symbol
end

"""
    run!(agent, memory, request; limit = LIMIT) -> Transcript

Let an agent serve one request. `agent(tokens)` returns the next token given everything
so far; the machine applies each operation to `memory` and appends the results.
"""
function run!(agent, memory, request; limit = LIMIT)
    tokens = collect(Int, request)
    emitted = falses(length(tokens))
    function ask()
        length(tokens) < limit || throw(Fault(:overrun))
        t = agent(tokens)
        push!(tokens, t)
        push!(emitted, true)
        t
    end
    function number(n)                              # n digits from the agent
        v = 0
        for _ in 1:n
            t = ask()
            1 ≤ t ≤ 16 || throw(Fault(:malformed))
            v = v << 4 | (t - 1)
        end
        v
    end
    function serve()
        while true
            op = ask()
            if op == LOAD
                a = number(3)
                length(tokens) + 2 ≤ limit || throw(Fault(:overrun))
                append!(tokens, hex(memory[a + 1], 2))
                append!(emitted, (false, false))
            elseif op == STORE
                a = number(3)
                memory[a + 1] = number(2)
            elseif op == REPLY
                return number(2)
            elseif op == FAIL
                return :fail
            else
                throw(Fault(:malformed))
            end
        end
    end
    outcome = try
        serve()
    catch e
        e isa Fault || rethrow()
        e.kind
    end
    Transcript(tokens, emitted, outcome)
end

"""
    replay(transcript)

An agent that writes again what was written in `transcript`.
"""
replay(tr::Transcript) = tokens -> tr.tokens[length(tokens) + 1]
