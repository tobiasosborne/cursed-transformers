# Does the world agree with bash?   julia --startup-file=no tribbles/conform.jl [programs]
#
# Random programs are drawn from the grammar and run in the interpreter. Those that finish
# without an error are then run by the real bash, and what they print and the files they
# leave are compared.
#
# Among them are the lines with which the scripted expert types a tribble's program, so
# bash is also asked whether those lines leave the file `self.awk`.
#
# Only programs drawn here, from the fixed vocabulary, are given to bash: never anything an
# agent wrote. They cannot name a path outside their directory: outside quotes there is no
# `/`, `..`, `~`, glob or substitution in the vocabulary, and inside single quotes bash
# reads every word as itself. Even so, bash runs inside bubblewrap: the file system is
# read-only except for one temporary directory, and there is no network.

include("tasks.jl")

const QUOTABLE = setdiff(VOCAB, ["#", "\$", "!", "'", "\n"])
quoted(rng) = ["'"; rand(rng, QUOTABLE, rand(rng, 1:6)); "'"]

var(rng)  = rand(rng, ["\$x", "\$y"])
num(rng)  = rand(rng) < 0.5 ? rand(rng, DIGITS) : var(rng)
name(rng) = rand(rng) < 0.8 ? rand(rng, NAMES) : rand(rng) < 0.5 ? var(rng) : rand(rng, [DIGITS; CONTENT])
word(rng) = rand(rng) < 0.7 ? rand(rng, [CONTENT; NAMES; DIGITS]) : var(rng)
redir(rng) = rand(rng) < 0.5 ? String[] : [rand(rng, [">", ">>"]), name(rng)]
test(rng) = ["[", num(rng), rand(rng, ["-lt", "-eq", "-ne"]), num(rng), "]"]
expr(rng) = reduce(vcat, [[rand(rng, ["+", "-", "*"]), num(rng)] for _ in 1:rand(rng, 0:3)]; init = [num(rng)])
line(rng, depth) = reduce((a, b) -> [a; ";"; b], [command(rng, depth) for _ in 1:rand(rng, 1:3)])

function command(rng, depth)
    r = rand(rng)
    r < 0.14 ? ["echo"; [word(rng) for _ in 1:rand(rng, 0:3)]; redir(rng)] :
    r < 0.20 ? ["echo"; reduce(vcat, [rand(rng) < 0.6 ? quoted(rng) : [word(rng)] for _ in 1:rand(rng, 1:3)]); redir(rng)] :
    r < 0.30 ? ["cat"; name(rng); redir(rng)] :
    r < 0.36 ? ["ls"; redir(rng)] :
    r < 0.43 ? ["mv", name(rng), name(rng)] :
    r < 0.50 ? ["cp", name(rng), name(rng)] :
    r < 0.55 ? ["rm", name(rng)] :
    r < 0.63 ? [rand(rng, ["x=", "y="]), word(rng)] :
    r < 0.78 ? [rand(rng, ["x=", "y="]); "\$(("; expr(rng); "))"] :
    depth > 1 ? command(rng, depth) :
    r < 0.84 ? ["while"; test(rng); ";"; "do"; line(rng, depth + 1); ";"; "done"] :
    r < 0.90 ? (v = rand(rng, ["x", "y"]);                                    # a counted loop
                ["while"; "["; "\$$v"; "-lt"; rand(rng, DIGITS); "]"; ";"; "do"; line(rng, depth + 1);
                 ";"; "$v="; "\$(("; "\$$v"; "+"; "1"; "))"; ";"; "done"]) :
    r < 0.98 ? ["if"; test(rng); ";"; "then"; line(rng, depth + 1);
                (rand(rng, Bool) ? [";"; "else"; line(rng, depth + 1)] : String[]); ";"; "fi"] :
               ["exit"]
end

function program(rng)
    lines = [line(rng, 0) for _ in 1:rand(rng, 1:5)]
    rand(rng) < 0.8 && pushfirst!(lines, ["x=", rand(rng, DIGITS), ";", "y=", rand(rng, DIGITS)])
    files = Dict(n => [rand(rng, CONTENT), "\n"] for n in shuffle(rng, NAMES)[1:rand(rng, 0:3)])
    lines, files
end

function emulate(lines, files)
    w, printed = World(deepcopy(files)), String[]
    for l in lines
        out, ok = run!(w, l)
        ok || return nothing
        append!(printed, out)
        w.over && break
    end
    plain(printed), Dict(n => plain(c) for (n, c) in w.files)
end

function main(n)
    rng = Xoshiro(1)
    cases, drawn = [], 0
    while length(cases) < n
        lines, files = program(rng); drawn += 1
        r = emulate(lines, files)
        r === nothing || push!(cases, (; lines, files, r))
    end
    for _ in 1:20                                       # the expert typing the program
        t = task(rng, "spawn")
        e = expert(t)
        lines = [e(String[]) for _ in 1:length(RUNTIME)+1]
        r = emulate(lines, t.files)
        @assert r[2][t.words[4]] == read(joinpath(@__DIR__, "self.awk"), String)
        push!(cases, (; lines, files = t.files, r))
    end
    n = length(cases)
    used(tok) = count(c -> any(tok in l for l in c.lines), cases)
    println("$drawn programs drawn; $n ran without an error in the interpreter")
    println("of those, with a loop: ", used("while"), ", a branch: ", used("if"), ", arithmetic: ", used("\$(("),
            ", a redirection: ", count(c -> any(">" in l || ">>" in l for l in c.lines), cases), ", exit: ", used("exit"),
            ", quoted text: ", used("'"), ", the whole program typed: 20")

    dir = mktempdir()
    for (i, c) in enumerate(cases)
        mkpath("$dir/$i/w")
        write("$dir/$i/prog", join(text.(c.lines), "\n") * "\n")
        for (name, content) in c.files
            write("$dir/$i/w/$name", plain(content))
        end
    end
    write("$dir/driver", "for d in [0-9]*; do (cd \$d/w && timeout 10 bash ../prog > ../out 2> ../err); done\n")
    run(`bwrap --ro-bind / / --dev /dev --proc /proc --tmpfs /tmp --tmpfs /home --bind $dir /tmp/work
         --unshare-all --die-with-parent --chdir /tmp/work env -i LC_ALL=C PATH=/usr/bin:/bin bash driver`)

    bad = 0
    for (i, c) in enumerate(cases)
        printed = read("$dir/$i/out", String)
        left = Dict(name => read("$dir/$i/w/$name", String) for name in readdir("$dir/$i/w"))
        if (printed, left) != c.r
            (bad += 1) ≤ 3 && println("\nDISAGREE on\n", read("$dir/$i/prog", String), "interpreter: ", c.r, "\nbash:        ", (printed, left))
        end
    end
    println(bad == 0 ? "bash agrees on all $n: same output, same files" : "$bad of $n disagree")
    rm(dir; recursive = true)
    bad == 0 || exit(1)
end

main(length(ARGS) ≥ 1 ? parse(Int, ARGS[1]) : 5000)
