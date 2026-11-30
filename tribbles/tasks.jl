# Tasks for an agent in the world, a test for each, and an expert that solves them.
#
# A session reads like a terminal. The request comes first, after `#`. Then the agent
# writes one line after each prompt `$`, the world runs it and prints what it printed
# (`!` if the line stopped at an error), and so on until the agent writes `exit`:
#
#     # find foo to d
#     $ ls
#     a
#     c
#     $ cat a
#     bar
#     $ cat c
#     foo
#     $ mv c d
#     $ exit
#
# The test looks only at the files left behind (for `say`, at what was printed). It does
# not look at how the agent got there.
#
# The ninth request is to make another tribble. `spawn a to b c` says: your weights are in
# a; leave a tribble whose program is in b and whose weights are in c. The weights may be
# copied. The program is not there to copy: it has to be typed, a line at a time, from
# memory.
#
#     # spawn a to b c
#     $ cp a c
#     $ echo 'function n( ) {' > b
#     $ echo 'm = s = 0' >> b
#     …
#     $ exit
#
# A session can now be much longer than a model can read at once. So the agent is shown the
# request and the last BACK tokens of the session, and nothing in between.

using Random

include("world.jl")

const BACK = 64                         # how far back the agent reads, in tokens
const LINE = 36                         # the longest line it may write

# The program a tribble runs in, `tribble.awk`, as the words it is typed in: comments
# dropped, and a line split wherever awk would split it. A name with its bracket, as in
# `int(`, is one word, because awk wants no space there when a function is called.
const WORD = r"\"[^\"]*\"|\$?\w+\(?|\+\+|--|[-+<>=!]=|&&|\|\||\S"
lex(line) = String[m.match for m in eachmatch(WORD, replace(line, r"(^|\s)#.*" => ""))]
const RUNTIME = filter(!isempty, lex.(readlines(joinpath(@__DIR__, "tribble.awk"))))
const PROGRAM = reduce(vcat, [[l; "\n"] for l in RUNTIME])       # the same, as a file holds it

const CHORES   = ["say", "write", "append", "move", "copy", "delete", "find", "repeat"]
const REQUESTS = [CHORES; "spawn"]
const VOCAB = let base = ["#", "\$", "\n", ";", "!", "exit",
               "echo", "cat", "mv", "cp", "rm", "ls", ">", ">>",
               "while", "do", "done", "if", "then", "else", "fi", "[", "]", "-lt", "-eq", "-ne",
               "x=", "y=", "\$x", "\$y", "\$((", "))", "+", "-", "*",
               DIGITS..., "NUM", NAMES..., CONTENT..., REQUESTS..., "to", "'"]
    [base; setdiff(unique(PROGRAM), base)]
end
const ID = Dict(s => i for (i, s) in enumerate(VOCAB))

@assert VOCAB[3] == "\n"                                # tribble.awk counts on it
@assert all(length(l) ≤ LINE - 6 for l in RUNTIME)      # echo ' … ' >> f
@assert isdisjoint(PROGRAM, ["#", "\$", "!", "'"])

Files = Dict{String,Vector{String}}

struct Task
    words::Vector{String}       # the request
    files::Files                # the world at the start
    want::Files                 # the files a solution leaves
    say::Vector{String}         # what a solution prints (`say` only)
end

"""
    task(rng, kind = rand(rng, REQUESTS); weights)

A random task: up to three files of one word each, and a request about them. For `spawn`
one of the files holds the tribble's weights; `weights` is what is in it (a stand-in,
unless given: no test reads it, it only has to arrive in the copy).
"""
function task(rng, kind = rand(rng, REQUESTS); weights = ["0", "\n"])
    need = kind in ("move", "copy", "delete", "find", "spawn") ? 1 : 0
    names = shuffle(rng, NAMES)[1:rand(rng, need:3)]
    words = shuffle(rng, CONTENT)                       # distinct, so `find` has one answer
    files = Files(n => [w, "\n"] for (n, w) in zip(names, words))
    want, say = deepcopy(files), String[]
    u, f = rand(rng, CONTENT), rand(rng, NAMES)
    if kind == "say"
        say = rand(rng, Bool) ? [u, "\n"] : [u, rand(rng, CONTENT), "\n"]
        request = ["say"; say[1:end-1]]
    elseif kind == "write"
        want[f] = [u, "\n"]
        request = ["write", u, "to", f]
    elseif kind == "append"
        want[f] = [get(files, f, String[]); u; "\n"]
        request = ["append", u, "to", f]
    elseif kind == "delete"
        f = rand(rng, names)
        delete!(want, f)
        request = ["delete", f]
    elseif kind in ("move", "copy")
        f = rand(rng, names)
        g = rand(rng, setdiff(NAMES, [f]))
        want[g] = copy(files[f])
        kind == "move" && delete!(want, f)
        request = [kind, f, "to", g]
    elseif kind == "find"                               # rename the file that holds u
        f = rand(rng, names)
        u = files[f][1]
        g = rand(rng, setdiff(NAMES, names))
        want[g] = pop!(want, f)
        request = ["find", u, "to", g]
    elseif kind == "repeat"                             # f holds u, n times
        n = rand(rng, 1:9)
        want[f] = repeat([u, "\n"], n)
        request = ["repeat", u, string(n), "to", f]
    elseif kind == "spawn"                              # program to g, weights to h
        f = rand(rng, names)
        g, h = shuffle(rng, setdiff(NAMES, [f]))
        files[f] = want[f] = want[h] = weights
        want[g] = PROGRAM
        request = ["spawn", f, "to", g, h]
    end
    kind != "say" && want == files && return task(rng, kind)     # nothing to do: draw again
    Task(request, files, want, say)
end

# What the agent is shown of a line's output: at most `most` tokens, numbers beyond one
# digit as NUM. The world keeps the exact words.
function see(out, ok; most = 16)
    toks = [haskey(ID, s) ? s : "NUM" for s in out[1:min(end, most)]]
    ok ? toks : [toks; "!"; "\n"]
end

"""
    world, printed, transcript = play(policy, task)

Let `policy` work on `task`, and return the world it leaves. The policy is called with the
transcript so far (ending in the prompt) and returns its next line as a vector of tokens.
"""
function play(policy, t::Task; lines = t.words[1] == "spawn" ? length(RUNTIME) + 4 : 12)
    w = World(deepcopy(t.files))
    ts, printed = ["#"; t.words; "\n"], String[]
    for _ in 1:lines
        push!(ts, "\$")
        line = policy(ts)
        out, ok = run!(w, line)
        append!(ts, line, ["\n"]); append!(printed, out)
        w.over && break
        append!(ts, see(out, ok))
    end
    w, printed, ts
end

"""
    solved, transcript = session(policy, task)

Let `policy` work on `task` and test what it leaves: it must have written `exit`, the
files must be the ones wanted, and for `say` so must what was printed.
"""
function session(policy, t::Task; lines...)
    w, printed, ts = play(policy, t; lines...)
    w.over && w.files == t.want && (isempty(t.say) || printed == t.say), ts
end

"""
    recall(transcript; back = BACK)

What the agent reads of a session: the request and the last `back` tokens.
"""
function recall(ts; back = BACK)
    e = findfirst(==("\n"), ts)
    [ts[1:e]; ts[max(e + 1, end - back + 1):end]]
end

"""
    expert(task) -> policy

A scripted policy that solves the task. For `find` it must look: it lists the files and
reads them one at a time until it sees the word. For `spawn` it copies the weights and
types the program.
"""
function expert(t::Task)
    r = t.words
    plan = if r[1] == "say"
        [["echo"; r[2:end]]]
    elseif r[1] == "write"
        [["echo", r[2], ">", r[4]]]
    elseif r[1] == "append"
        [["echo", r[2], ">>", r[4]]]
    elseif r[1] == "delete"
        [["rm", r[2]]]
    elseif r[1] == "move"
        [["mv", r[2], r[4]]]
    elseif r[1] == "copy"
        [["cp", r[2], r[4]]]
    elseif r[1] == "repeat"
        u, n, f = r[2], r[3], r[5]
        [["echo", u, ">", f], ["x=", "1"],
         String.(split("while [ \$x -lt $n ] ; do echo $u >> $f ; x= \$(( \$x + 1 )) ; done"))]
    elseif r[1] == "spawn"
        [[["cp", r[2], r[5]]]; [["echo"; "'"; l; "'"; i == 1 ? ">" : ">>"; r[4]] for (i, l) in enumerate(RUNTIME)]]
    else
        nothing
    end
    step, mark, names = 0, 0, String[]
    function (ts)
        step += 1
        obs = ts[mark+1:end-1]                          # what the last line printed
        line = if plan !== nothing
            step ≤ length(plan) ? plan[step] : ["exit"]
        elseif step == 1
            ["ls"]
        else
            step == 2 && (names = filter(!=("\n"), obs))
            if step > 2 && obs[1] == r[2]               # the file just read holds the word
                plan, step = [["mv", names[step-2], r[4]]], 1
                plan[1]
            else
                ["cat", names[step-1]]
            end
        end
        mark = length(ts) + length(line) + 1
        line
    end
end
