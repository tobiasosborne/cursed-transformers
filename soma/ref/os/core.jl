# The shared core of the operating system soma: tokens, the spaces of memory, the services
# and who may use them, the runner that carries out what an agent writes, the scribe that
# reference agents write their transcripts with, and the registry of agents.
#
# Included by ref/os/OS.jl; nothing here runs by itself. The contract it implements is
# ref/os/README.md: read that first. The filesystem agent of version 0 (ref/fs.jl) is used
# unchanged; its tokens 1…24 keep their numbers, and every new token comes after them.

using Random
import .Reference
using .Reference: Transcript, hex, OPEN, READ, CLOSE, LOAD, STORE, REPLY, FAIL, PAD

# ── Tokens ───────────────────────────────────────────────────────────────────────────────
# 1…16 the hexadecimal digits (digit d is token d + 1), then as in version 0:
# 17 OPEN 18 READ 19 CLOSE 20 LOAD 21 STORE 22 REPLY 23 FAIL 24 PAD. New here:
const COPY, SEND = 25, 26                           # operations
const TRAP, PICK, SPAWN, EXIT, EXEC, FAULT, BACK, FREE, FRAME, EVICT, DISK, PUT = 27:38
const VOCABULARY = 38
const WORDS = [Reference.WORDS; "COPY"; "SEND"; "TRAP"; "PICK"; "SPAWN"; "EXIT"; "EXEC";
               "FAULT"; "BACK"; "FREE"; "FRAME"; "EVICT"; "DISK"; "PUT"]
const PAGE = 4096                                   # bytes in one space

digit(t) = t - 1                                    # a digit token's value
isdigit_token(t) = 1 ≤ t ≤ 16

"""
The spaces of memory. Each is 4096 bytes, addressed inside by three hexadecimal digits
(table, row, field). An agent's LOAD and STORE reach only its own space. A COPY names rows
by three digits (space, table, row) and moves sixteen bytes.
"""
const SPACE = (dispatcher = 0, scheduler = 1, process = 2, memory = 3, cache = 4,
               filesystem = 5, driver = 6, loader = 7, frames = 8, disk = 9)
const SPACES = 10
machine_memory() = zeros(UInt8, SPACES * PAGE)
at(space, a) = space * PAGE + a + 1                 # the index into the machine's memory

# ── Services ─────────────────────────────────────────────────────────────────────────────
"""
    SERVICES[token] = (agent, sent, served)

Which agent serves a request, how many digits the sender writes after the request word
(`sent`), and how many the request has as the agent sees it (`served`). They differ only
for the decisions PICK, FRAME and EVICT, whose digits the fixed layer presents (`present`).
"""
const SERVICES = Dict(
    TRAP  => (:dispatcher, 1, 1),   # TRAP c                  → the service for trap code c
    PICK  => (:scheduler,  0, 9),   # PICK c s0…s7            → pid, slice (two digits)
    SPAWN => (:process,    1, 1),   # SPAWN g                 → the new pid
    EXIT  => (:process,    3, 3),   # EXIT p c c              → 00
    EXEC  => (:loader,     2, 2),   # EXEC p g                → 00
    FAULT => (:memory,     2, 2),   # FAULT p v               → 00, or FAIL
    BACK  => (:memory,     4, 4),   # BACK p v b b            → 00
    FREE  => (:memory,     1, 1),   # FREE p                  → 00
    FRAME => (:frame,      0, 8),   # FRAME u0…u7             → a free frame
    EVICT => (:cache,      0, 9),   # EVICT h e0…e7           → a frame to take back
    DISK  => (:driver,     3, 3),   # DISK b b f              → 00
    PUT   => (:driver,     2, 2),   # PUT c c                 → 00
    OPEN  => (:filesystem, 3, 3),   # OPEN p n n              → a descriptor, or FAIL
    READ  => (:filesystem, 2, 2),   # READ p d                → a byte, or FAIL
    CLOSE => (:filesystem, 2, 2))   # CLOSE p d               → 00, or FAIL

"The services each agent may SEND. Anything else is a fault (:forbidden)."
const MAY_SEND = Dict(:process => (EXEC, FREE), :loader => (BACK,), :memory => (FRAME, EVICT, DISK))

"The COPYs each agent may make, as (from space, to space)."
const MAY_COPY = Dict(:driver => ((SPACE.disk, SPACE.frames),))

"The services a trap may be dispatched to: what the dispatcher chooses among."
const TRAP_SERVICES = [EXIT, SPAWN, OPEN, READ, CLOSE, PUT, PICK, FAULT]

"""
    present(memory, service) -> digits

What the fixed layer shows a decision model, read from the tables (see the contract):

    PICK    the scheduler's last pick (cell 000 of its space), then for each pid 0…7 the low
            digit of its state in the process table (process space, 0 p 0): 1 is ready
    FRAME   for each frame 0…7, the low digit of its in-use flag (memory space, 2 f 3)
    EVICT   the cache manager's last victim (cell 000 of its space), then for each frame
            1 if it may be taken back (in use and backed by a disk block other than 00)
"""
function present(memory, service)
    mm(a) = memory[at(SPACE.memory, a)]
    if service == PICK
        [memory[at(SPACE.scheduler, 0x000)] & 15;
         [memory[at(SPACE.process, 0x000 | p << 4)] & 15 for p in 0:7]]
    elseif service == FRAME
        [mm(0x203 | f << 4) & 15 for f in 0:7]
    elseif service == EVICT
        [memory[at(SPACE.cache, 0x000)] & 15;
         [Int(mm(0x203 | f << 4) == 1 && mm(0x202 | f << 4) != 0) for f in 0:7]]
    else
        throw(ArgumentError("$(WORDS[service]) is not a decision"))
    end
end

"""
    legal(request) -> [allowed tokens for each token the decision writes]

The options a decision model chooses among, masked to the legal ones. An empty set means
there is nothing to choose: the fixed layer answers FAIL without asking the model.
"""
function legal(request)
    what, d = request[1], digit.(request[2:end])
    what == TRAP  && return [copy(TRAP_SERVICES)]
    what == PICK  && return [[p + 1 for p in 0:7 if d[2 + p] == 1], collect(2:16)]
    what == FRAME && return [[f + 1 for f in 0:7 if d[1 + f] == 0]]
    what == EVICT && return [[f + 1 for f in 0:7 if d[2 + f] == 1]]
    throw(ArgumentError("$(WORDS[what]) is not a decision"))
end

"""
    remember!(memory, request, choice)

What the fixed layer keeps of a decision, in the decider's own space: the scheduler's pick
(cell 000) and slice (cell 001), the cache manager's victim (cell 000).
"""
function remember!(memory, request, choice)
    if request[1] == PICK
        memory[at(SPACE.scheduler, 0x000)] = digit(choice[1])
        memory[at(SPACE.scheduler, 0x001)] = digit(choice[2])
    elseif request[1] == EVICT
        memory[at(SPACE.cache, 0x000)] = digit(choice[1])
    end
    memory
end

"The first p after c, cyclically (c itself last), with `ok(p)`; nothing if there is none.
The rule of the scheduler's and the cache manager's references."
next_after(c, ok) = (for k in 1:8
                         p = (c + k) % 8
                         ok(p) && return p
                     end; nothing)

"""
    masked_argmax(z, allowed)

The token among `allowed` with the highest score in z; on a tie, the smaller token. How a
decision model chooses, in the system and when it is measured.
"""
masked_argmax(z, allowed) = argmax(t -> (z[t], -t), allowed)

"The answer a sender gets: the two digits of a reply, or FAIL (also for a fault)."
answer(outcome) = outcome isa Integer ? hex(outcome, 2) : [FAIL]

# ── The runner ───────────────────────────────────────────────────────────────────────────
struct Fault <: Exception
    kind::Symbol
end

"""
    run!(agent, memory, name, request; post, limit, stored = nothing) -> Transcript

Let a procedure agent serve one request, as `Reference.run!` does for version 0, with two
more operations. `agent(tokens)` gives the next token; `memory` is the whole machine.

    LOAD a a a            ← two digits of the agent's own space
    STORE a a a v v
    COPY s t r s t r      sixteen bytes from row (space s, table t, row r) to another row;
                          only the pairs of spaces in MAY_COPY
    SEND w d…             a request w with SERVICES[w].sent digits; only the services in
                          MAY_SEND. `post(tokens)` serves it and gives the answer, which the
                          machine writes: two digits or FAIL.
    REPLY v v | FAIL      the request is done

`stored(space, a)` is called after every STORE, so that devices can act (the console).
The outcome is the reply, :fail, or a fault: :malformed, :overrun or :forbidden.
"""
function run!(agent, memory, name::Symbol, request; post = r -> [FAIL], limit, stored = nothing)
    space = SPACE[name]
    tokens = collect(Int, request)
    emitted = falses(length(tokens))
    function ask()
        length(tokens) < limit || throw(Fault(:overrun))
        t = agent(tokens)
        push!(tokens, t)
        push!(emitted, true)
        t
    end
    function number(n)
        v = 0
        for _ in 1:n
            t = ask()
            isdigit_token(t) || throw(Fault(:malformed))
            v = v << 4 | digit(t)
        end
        v
    end
    function machine!(ts)
        length(tokens) + length(ts) ≤ limit || throw(Fault(:overrun))
        append!(tokens, ts)
        append!(emitted, falses(length(ts)))
    end
    function serve()
        while true
            op = ask()
            if op == LOAD
                machine!(hex(memory[at(space, number(3))], 2))
            elseif op == STORE
                a = number(3)
                memory[at(space, a)] = number(2)
                stored === nothing || stored(space, a)
            elseif op == COPY
                from, to = number(3), number(3)
                (from >> 8, to >> 8) in get(MAY_COPY, name, ()) || throw(Fault(:forbidden))
                src, dst = (from >> 8) * PAGE + (from & 255) * 16, (to >> 8) * PAGE + (to & 255) * 16
                memory[dst+1:dst+16] = memory[src+1:src+16]
            elseif op == SEND
                w = ask()
                w in get(MAY_SEND, name, ()) || throw(Fault(:forbidden))
                r = [w; [ask() for _ in 1:SERVICES[w][2]]]
                all(isdigit_token, r[2:end]) || throw(Fault(:malformed))
                machine!(post(r))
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
    choose(agent, request) -> Transcript

Let a decision model answer a decision request. `agent(tokens, allowed)` gives the next
token from among `allowed` (the legal ones). The outcome is the choice as a number (the
digits read together; for TRAP the service token), or :fail when there was no legal
option, in which case the model is not asked.
"""
function choose(agent, request)
    tokens = collect(Int, request)
    emitted = falses(length(tokens))
    options = legal(request)
    any(isempty, options) && return Transcript(tokens, emitted, :fail)
    for allowed in options
        token = agent(tokens, allowed)
        push!(tokens, token)
        push!(emitted, true)
        token in allowed || return Transcript(tokens, emitted, :malformed)
    end
    chosen = tokens[length(request)+1:end]
    outcome = request[1] == TRAP ? chosen[1] : foldl((v, t) -> v << 4 | digit(t), chosen; init = 0)
    Transcript(tokens, emitted, outcome)
end

# ── The scribe: how reference agents write their transcripts ─────────────────────────────
# As in ref/fs.jl: the scribe does what the machine would have done, and names the role of
# every token the agent writes (:op, :const, :copy, :count, :carry, :decide; the machine's
# tokens have the role :machine). `branch!` before a token that depends on a comparison
# names how the path not taken would have begun, so that the first token where the two
# paths part is marked :decide.
struct Scribe
    memory::Vector{UInt8}       # the whole machine
    name::Symbol                # the agent writing
    tokens::Vector{Int}
    emitted::BitVector
    roles::Vector{Symbol}
    other::Vector{Int}
    post::Function              # serves a SEND: request tokens → answer tokens
    stored::Union{Nothing, Function}
end
Scribe(memory, name, request; post = r -> [FAIL], stored = nothing) =
    Scribe(memory, name, collect(Int, request), falses(length(request)),
           fill(:machine, length(request)), Int[], post, stored)

branch!(s::Scribe, other...) = (empty!(s.other); append!(s.other, other))

function emit!(s::Scribe, pairs...)
    for (role, t) in pairs
        if !isempty(s.other)
            if t != s.other[1]
                role = :decide
                empty!(s.other)
            else
                popfirst!(s.other)
            end
        end
        push!(s.tokens, t)
        push!(s.emitted, true)
        push!(s.roles, role)
    end
end

function machine!(s::Scribe, ts)
    append!(s.tokens, ts)
    append!(s.emitted, falses(length(ts)))
    append!(s.roles, fill(:machine, length(ts)))
end

roled(roles, v) = (roles[k] => t for (k, t) in enumerate(hex(v, length(roles))))
own(s::Scribe, a) = at(SPACE[s.name], a)

"LOAD a: the agent writes the address; the machine answers with the byte."
function load!(s::Scribe, a, roles = (:const, :copy, :copy))
    emit!(s, :op => LOAD, roled(roles, a)...)
    v = s.memory[own(s, a)]
    machine!(s, hex(v, 2))
    Int(v)
end

function store!(s::Scribe, a, v, roles = (:const, :copy, :copy), values = (:copy, :copy))
    emit!(s, :op => STORE, roled(roles, a)..., roled(values, v)...)
    s.memory[own(s, a)] = v & 0xff
    s.stored === nothing || s.stored(SPACE[s.name], a)
    v
end

"COPY: rows are three digits, space, table, row."
function copy!(s::Scribe, from, to, roles = (:const, :copy, :copy, :const, :const, :copy))
    emit!(s, :op => COPY, roled(roles[1:3], from)..., roled(roles[4:6], to)...)
    src, dst = (from >> 8) * PAGE + (from & 255) * 16, (to >> 8) * PAGE + (to & 255) * 16
    s.memory[dst+1:dst+16] = s.memory[src+1:src+16]
end

"""
    send!(s, service, digits, roles) -> answer tokens

SEND service d…: the request goes to `s.post`, whose answer (two digits or FAIL) the
machine writes. Returns the reply as a number, or :fail.
"""
function send!(s::Scribe, service, digits = Int[], roles = fill(:copy, length(digits)))
    emit!(s, :op => SEND, :op => service, (r => d + 1 for (r, d) in zip(roles, digits))...)
    a = s.post([service; digits .+ 1])
    machine!(s, a)
    a == [FAIL] ? :fail : digit(a[1]) << 4 | digit(a[2])
end

reply!(s::Scribe, v, roles = (:copy, :copy)) = (emit!(s, :op => REPLY, roled(roles, v)...); Int(v))
fail!(s::Scribe) = (emit!(s, :op => FAIL); :fail)

transcript(s::Scribe, outcome) = Transcript(s.tokens, s.emitted, outcome)

# ── The registry ─────────────────────────────────────────────────────────────────────────
"""
    Agent(name, kind, limit, serve, sample)

An agent of the system. `kind` is :procedure or :decision; `limit` is the longest
transcript in tokens (its model's context is limit − 1). `serve(s::Scribe)` is the
reference: it writes the agent's tokens for the request in `s.tokens` and returns the
outcome. `sample(rng)` is one training transcript and its roles: a request on random
tables, served by the reference, with any SEND answered as the rest of the system could
answer it.
"""
struct Agent
    name::Symbol
    kind::Symbol
    limit::Int
    serve::Function
    sample::Function
end
const AGENTS = Dict{Symbol, Agent}()
register!(a::Agent) = (AGENTS[a.name] = a)

"""
    reference!(memory, name, request; post, stored) -> (transcript, roles)

The reference agent `name` serves `request` on the machine's memory, sending through
`post`. For a decision, the fixed layer's part is done too: no legal option gives :fail,
and the choice is remembered (`remember!`). The optional STORE hook works as in `run!`.
`reference!(scribe)` lets a caller keep the partial transcript if its SEND callback stops it.
"""
reference!(memory, name, request; post = r -> [FAIL], stored = nothing) =
    reference!(Scribe(memory, name, request; post, stored))

function reference!(s::Scribe)
    a = AGENTS[s.name]
    request_length = length(s.tokens)
    if a.kind == :decision && any(isempty, legal(s.tokens))
        return transcript(s, :fail), s.roles
    end
    outcome = a.serve(s)
    a.kind == :decision && remember!(s.memory, s.tokens, s.tokens[request_length+1:end])
    transcript(s, outcome), s.roles
end

"""
    x, y, m = batch(rng, name, B)

B training transcripts of agent `name`, one per column, filled out with PAD, as
`Reference.batch` makes them: y is x shifted by one, m marks the targets the agent wrote.
"""
function batch(rng, name::Symbol, B; T = AGENTS[name].limit - 1)
    x, y, m = fill(PAD, T, B), fill(PAD, T, B), falses(T, B)
    for b in 1:B
        tr = first(AGENTS[name].sample(rng))
        n = length(tr.tokens) - 1
        n ≤ T || error("a transcript of $name has $(n + 1) tokens; its limit is $(T + 1)")
        x[1:n, b] = tr.tokens[1:n]
        y[1:n, b] = tr.tokens[2:n+1]
        m[1:n, b] = tr.emitted[2:n+1]
    end
    x, y, m
end

"The transcript as text, with ← before each run of the machine's tokens."
function spell(tr::Transcript)
    words = String[]
    for t in eachindex(tr.tokens)
        t > 1 && !tr.emitted[t] && tr.emitted[t - 1] && push!(words, "←")
        tr.tokens[t] ≥ OPEN && t > 1 && push!(words, " ")
        token = tr.tokens[t]
        push!(words, checkbounds(Bool, WORDS, token) ? WORDS[token] : "<$token>")
    end
    join(words, ' ')
end
