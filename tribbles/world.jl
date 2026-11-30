# The world of the tribbles: a small subset of bash, and an interpreter for it.
#
# A program is a sequence of tokens. Written out with a space between tokens (none after
# `x=`, none inside a quote mark), it is a bash program, and on every run that this interpreter completes
# without an error, bash prints the same and leaves the same files (`conform.jl` checks this).
#
#   line    = command { ; command }
#   command = echo { arg | ' word… ' } [redir] | cat arg [redir] | ls [redir]
#           | mv arg arg | cp arg arg | rm arg
#           | x=arg | x=$(( arg { +|-|* arg } ))
#           | while test ; do line ; done
#           | if test ; then line [ ; else line ] ; fi
#           | exit
#   test    = [ arg -lt|-eq|-ne arg ]
#   redir   = > arg | >> arg
#   arg     = a word (a digit, a name, a content word) | $x | $y
#
# Between quotes every word stands for itself, whatever it is: that is how a program can be
# written into a file. The words `#`, `$` and `!` are refused there, so that no file can
# hold a line that looks like the marks of a session (tasks.jl).
#
# Two integer variables, addition, subtraction and a loop make a counter machine, so the
# language is Turing complete up to the 64 bits of bash's integers.
#
# The interpreter is the whole world. Files are entries of a dictionary, a value is a
# string, and nothing here touches the real file system, starts a process or evaluates
# text as Julia. A program written by an agent is only ever data passed to `run!`.
# It is stricter than bash: anything doubtful (an unset variable, a missing file, a word
# that is not a number where a number is needed) is an error, and an error ends the line.

const DIGITS  = string.(0:9)
const NAMES   = ["a", "b", "c", "d"]
const CONTENT = ["hello", "world", "foo", "bar"]
const DATA    = Set([DIGITS; NAMES; CONTENT])       # the words an argument may be
const VARS    = ["x", "y"]

struct Fail <: Exception end                        # an error: the line stops
struct Exit <: Exception end                        # `exit`: the session is over
fail() = throw(Fail())

mutable struct World
    files::Dict{String,Vector{String}}              # name => words; "\n" ends a line
    vars::Dict{String,String}
    out::Vector{String}                             # what the current line has printed
    fuel::Int                                       # steps the current line may still take
    over::Bool
end
World(files = Dict{String,Vector{String}}()) = World(files, Dict{String,String}(), String[], 0, false)

const FUEL, MOST = 1000, 4096                       # steps per line; words a line may print
tick!(w) = ((w.fuel -= 1) < 0 || length(w.out) > MOST) && fail()

int(s) = (n = tryparse(Int64, s); n === nothing ? fail() : n)
file(s) = startswith(s, "-") ? fail() : s           # `cat -3` would be an option to cat

# ── Parsing. Each rule returns a function of the world: the meaning of what it read. ──────
mutable struct Parser
    t::Vector{String}
    i::Int
end
peek(p) = get(p.t, p.i, "")
next!(p) = (s = peek(p); p.i += 1; s)
expect!(p, s) = next!(p) == s || fail()
isarg(s) = s in DATA || (startswith(s, "\$") && s[2:end] in VARS)

function arg!(p)
    s = next!(p)
    isarg(s) || fail()
    s in DATA && return w -> s
    v = s[2:end]
    w -> get(fail, w.vars, v)
end

function quoted!(p)                                 # ' word… ': the words, as they are
    next!(p)
    words = String[]
    while peek(p) != "'"
        s = next!(p)
        s in ("", "#", "\$", "!", "\n") && fail()
        push!(words, s)
    end
    next!(p)
    isempty(words) && fail()
    length(words) == 1 && occursin(r"^-[neE]+$", words[1]) && fail()     # an option to echo
    w -> words
end

function redir!(p)
    peek(p) in (">", ">>") || return nothing
    append = next!(p) == ">>"
    (arg!(p), append)
end

# Where the output goes. Like bash, open the file before the command runs.
function target!(w, to)
    to === nothing && return w.out
    name = file(to[1](w))
    to[2] ? get!(w.files, name, String[]) : (w.files[name] = String[])
end

function expr!(p)                                   # after "$((": arg { op arg } "))"
    xs, ops = Function[arg!(p)], String[]
    while peek(p) in ("+", "-", "*")
        push!(ops, next!(p)); push!(xs, arg!(p))
    end
    expect!(p, "))")
    function (w)
        v = [int(x(w)) for x in xs]
        total, sign, term = 0, 1, v[1]              # Int64 arithmetic wraps, as in bash
        for (op, n) in zip(ops, v[2:end])
            if op == "*"
                term *= n
            else
                total += sign * term
                sign, term = op == "+" ? 1 : -1, n
            end
        end
        string(total + sign * term)
    end
end

function test!(p)
    expect!(p, "[")
    a, op, b = arg!(p), next!(p), arg!(p)
    expect!(p, "]")
    op == "-lt" ? (w -> int(a(w)) <  int(b(w))) :
    op == "-eq" ? (w -> int(a(w)) == int(b(w))) :
    op == "-ne" ? (w -> int(a(w)) != int(b(w))) : fail()
end

function command!(p)
    s = next!(p)
    if s == "echo"
        args = Function[]
        while isarg(peek(p)) || peek(p) == "'"
            push!(args, peek(p) == "'" ? quoted!(p) : arg!(p))
        end
        to = redir!(p)
        w -> (words = reduce(vcat, [a(w) for a in args]; init = String[]); append!(target!(w, to), words, ["\n"]))
    elseif s == "cat"
        a, to = arg!(p), redir!(p)
        function (w)
            name = file(a(w))
            to === nothing || to[1](w) != name || fail()         # cat a > a
            haskey(w.files, name) || fail()
            words = copy(w.files[name])
            append!(target!(w, to), words)
        end
    elseif s == "ls"
        to = redir!(p)
        function (w)
            out = target!(w, to)
            for name in sort!(collect(keys(w.files)))
                push!(out, name, "\n")
            end
        end
    elseif s == "mv" || s == "cp"
        a, b = arg!(p), arg!(p)
        function (w)
            from, to = file(a(w)), file(b(w))
            from != to && haskey(w.files, from) || fail()
            w.files[to] = s == "mv" ? pop!(w.files, from) : copy(w.files[from])
        end
    elseif s == "rm"
        a = arg!(p)
        w -> (name = file(a(w)); haskey(w.files, name) ? delete!(w.files, name) : fail())
    elseif endswith(s, "=") && s[1:end-1] in VARS
        v = s[1:end-1]
        value = peek(p) == "\$((" ? (next!(p); expr!(p)) : arg!(p)
        w -> (w.vars[v] = value(w))
    elseif s == "while"
        cond = test!(p); expect!(p, ";"); expect!(p, "do")
        body = line!(p); expect!(p, ";"); expect!(p, "done")
        w -> while (tick!(w); cond(w))
            body(w)
        end
    elseif s == "if"
        cond = test!(p); expect!(p, ";"); expect!(p, "then")
        yes, no = line!(p), nothing
        peek(p) == ";" && get(p.t, p.i + 1, "") == "else" && (p.i += 2; no = line!(p))
        expect!(p, ";"); expect!(p, "fi")
        w -> cond(w) ? yes(w) : no === nothing ? nothing : no(w)
    elseif s == "exit"
        w -> throw(Exit())
    else
        fail()
    end
end

function line!(p)
    cs = Function[command!(p)]
    while peek(p) == ";" && get(p.t, p.i + 1, "") ∉ ("done", "else", "fi")
        next!(p); push!(cs, command!(p))
    end
    w -> foreach(c -> (tick!(w); c(w)), cs)
end

"""
    out, ok = run!(w, line)

Run one line (a vector of tokens, without the newline) in the world `w`. `out` is what it
printed and `ok` is false if it stopped at an error. A line that does not parse does
nothing. After `exit`, `w.over` is true.
"""
function run!(w::World, line)
    empty!(w.out); w.fuel = FUEL
    ok = try
        p = Parser(line, 1)
        f = line!(p)
        p.i > length(line) || fail()
        f(w)
        true
    catch e
        e isa Exit ? (w.over = true) : e isa Fail ? false : rethrow()
    end
    copy(w.out), ok
end

# The same line as bash would read it.
function text(line)
    io, quoted, tight = IOBuffer(), false, true     # tight: no space before the next token
    for s in line
        s == "'" && quoted && (tight = true)
        print(io, tight ? "" : " ", s)
        s == "'" && (quoted = !quoted)
        tight = quoted ? s == "'" : s in ("x=", "y=")
    end
    String(take!(io))
end

# Words as the text they are in a file or on the screen: a space between words, "\n" ends
# the line.
function plain(words)
    io, start = IOBuffer(), true
    for s in words
        s == "\n" ? print(io, '\n') : print(io, start ? "" : " ", s)
        start = s == "\n"
    end
    String(take!(io))
end
