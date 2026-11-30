# Tests of the world, the tasks and the model.   julia --startup-file=no --project=tribbles tribbles/test.jl
using Test, Random
include("body.jl")
include("reward.jl")

words(s) = String.(split(s))
function runs(lines...; files = Files())
    w = World(deepcopy(files))
    out = [run!(w, words(l)) for l in lines]
    w, out
end
lines(ws...) = reduce(vcat, [[w, "\n"] for w in ws]; init = String[])

@testset "commands" begin
    w, out = runs("echo hello world", "echo hello > a", "echo foo >> a", "cat a", "cp a b",
                  "mv a c", "ls", "rm b", "ls > d", "cat d", "echo", "cat c > b")
    @test out[1] == (["hello", "world", "\n"], true)
    @test out[4] == (lines("hello", "foo"), true)
    @test out[7] == (lines("b", "c"), true)
    @test out[10] == (lines("c", "d"), true)             # d exists before ls runs
    @test out[11] == (["\n"], true)
    @test w.files["b"] == lines("hello", "foo") == w.files["c"]
end

@testset "quoted text: every word stands for itself" begin
    w, out = runs("echo ' for ( i = D ; i -- ; ) ' > a", "echo ' \$0 != \"\$\" ' foo ' >> ' >> a", "cat a",
                  "echo ' -ne 1 '", "echo ' x= ' ' -lt '")
    @test w.files["a"] == [words("for ( i = D ; i -- ; )"); "\n"; words("\$0 != \"\$\" foo >>"); "\n"]
    @test out[3][1] == w.files["a"] && plain(w.files["a"]) == "for ( i = D ; i -- ; )\n\$0 != \"\$\" foo >>\n"
    @test out[4] == (["-ne", "1", "\n"], true) && out[5] == (["x=", "-lt", "\n"], true)
    @test text(words("echo ' i = 0 ' foo ' x= 1 ' >> a ; x= 1")) == "echo 'i = 0' foo 'x= 1' >> a ; x=1"
    for bad in ("echo ' foo", "echo ' '", "echo ' -ne '", "echo ' a \$ '", "echo ' # '", "echo ' ! '", "cat ' a '", "x= ' a '")
        @test runs(bad)[2][1][2] == false
    end
end

@testset "variables, arithmetic, control" begin
    w, out = runs("x= 3 ; y= \$(( \$x * \$x - 2 * \$x + 1 ))", "echo \$y \$x",
                  "x= 0 ; while [ \$x -lt 5 ] ; do echo foo >> a ; x= \$(( \$x + 1 )) ; done ; echo \$x",
                  "if [ \$x -eq 5 ] ; then echo hello ; else echo world ; fi",
                  "if [ \$x -ne 5 ] ; then echo hello ; fi ; y= bar ; echo \$y > \$y",
                  "x= \$(( 0 - 7 )) ; y= \$(( 2 - \$x )) ; echo \$x \$y")
    @test out[2] == (["4", "3", "\n"], true)
    @test out[3] == (["5", "\n"], true)
    @test w.files["a"] == lines("foo", "foo", "foo", "foo", "foo")
    @test out[4] == (["hello", "\n"], true)
    @test out[5] == (String[], true) && w.files["bar"] == lines("bar")
    @test out[6] == (["-7", "9", "\n"], true)
    @test text(words("x= \$(( \$x + 1 )) ; echo \$x")) == "x=\$(( \$x + 1 )) ; echo \$x"
    # two counters: 3 + 4 by moving one into the other
    w, out = runs("x= 3 ; y= 4", "while [ \$y -ne 0 ] ; do x= \$(( \$x + 1 )) ; y= \$(( \$y - 1 )) ; done ; echo \$x")
    @test out[2][1] == ["7", "\n"]
    # Int64 wraps
    w, out = runs("x= 1 ; y= 0 ; while [ \$y -lt 9 ] ; do x= \$(( \$x * 9 * 9 * 9 * 9 * 9 * 9 * 9 )) ; y= \$(( \$y + 1 )) ; done ; echo \$x")
    @test out[1][1] == [string(foldl((a, _) -> a * 9^7, 1:9; init = 1)), "\n"]
end

@testset "errors stop the line and do nothing more" begin
    for bad in ("cat a", "rm a", "mv a b", "echo \$x", "x= hello ; y= \$(( \$x + 1 ))", "echo hello >",
                "while [ 1 -lt 2 ] ; do echo foo ; done", "frobnicate", "echo hello ;", "x= -3",
                "if [ 1 -lt 2 ] ; then ; fi", "echo while", "[ 1 -lt 2 ]", "cat", "mv a", "")
        w, out = runs(bad)
        @test out[1][2] == false
    end
    w, out = runs("echo hello > a ; cat b ; echo foo > c", "cat a > a", "cp a a",
                  "x= \$(( 0 - 3 )) ; echo hello > \$x", "echo foo ; frobnicate", "echo bar ; exit ; echo foo", "ls")
    @test collect(keys(w.files)) == ["a"] && w.files["a"] == lines("hello")
    @test all(!o[2] for o in out[1:5])
    @test out[5][1] == String[]                          # a line that does not parse runs nothing
    @test out[6] == (lines("bar"), true) && w.over
    w, out = runs("x= 0 ; while [ 0 -eq 0 ] ; do x= \$(( \$x + 1 )) ; done")       # out of fuel
    @test !out[1][2] && 400 < parse(Int, w.vars["x"]) < FUEL
end

@testset "tasks: the expert solves each, and doing nothing does not" begin
    rng = Xoshiro(1)
    longest = 0
    for kind in REQUESTS, _ in 1:(kind == "spawn" ? 50 : 500)
        t = task(rng, kind)
        ok, ts = session(expert(t), t)
        @test ok
        @test all(haskey(ID, s) for s in ts)
        longest = max(longest, length(ts))
        idle, _ = session(ts -> ["exit"], t)
        @test !idle
    end
    println("vocabulary: ", length(VOCAB), " tokens; longest expert transcript: ", longest, " tokens")
    @test all(length(session(expert(t), t)[2]) ≤ 7 + BACK for k in CHORES for t in (task(rng, k) for _ in 1:500))   # chores are read whole
    t = task(Xoshiro(3), "find")
    println(replace(text(session(expert(t), t)[2]), " \n " => "\n", " \n" => "\n"))
end

@testset "spawn: the program is typed, the weights are copied" begin
    @test read(SELF, String) == plain(PROGRAM)                       # self.awk is the typed program
    @test length(RUNTIME) == 91 && sum(length, RUNTIME) == 1001
    c = Config(V = length(VOCAB), D = 8, H = 2, L = 1, T = 7 + BACK + LINE)
    path = joinpath(mktempdir(), "w")
    save(path, Body(init(c; rng = Xoshiro(1)), c))
    weights = filewords(path)                                        # a weights file, as a file in the world
    @test plain(weights) == read(path, String) && length(weights) > 2000
    t = task(Xoshiro(2), "spawn"; weights)
    f, g, h = t.words[[2, 4, 5]]
    ok, ts = session(expert(t), t)
    @test ok && t.want[g] == PROGRAM && t.want[h] == weights == t.files[f]
    @test count(==("\$"), ts) == length(RUNTIME) + 2
    lazy = expert(t)                                                  # one word wrong in one line
    slip(ts) = (l = lazy(ts); length(l) > 20 && l[3] == "X" ? [l[1:2]; "Y"; l[4:end]] : l)
    @test !session(slip, t)[1]
    @test !session(ts -> length(ts) < 9 ? ["cp", f, h] : ["exit"], t)[1]
    @test !session(ts -> length(ts) < 9 ? ["cp", f, g] : length(ts) < 14 ? ["cp", f, h] : ["exit"], t)[1]
    @test recall(ts)[1:7] == ts[1:7] && recall(ts)[8:end] == ts[end-BACK+1:end] && recall(ts[1:30]) == ts[1:30]
end

@testset "the model sees the expert's lines, and only those" begin
    t = task(Xoshiro(3), "find")
    _, ts = session(expert(t), t)
    @test ts[mine(ts)] == ["ls", "\n", "cat", "b", "\n", "mv", "b", "a", "\n", "exit", "\n"]
    T = 7 + BACK + LINE
    x, y, m = batch(Xoshiro(1), 8, T)
    @test x[2:end, :] == y[1:end-1, :] && all(VOCAB[x[1, b]] == "#" for b in 1:8)
    t = task(Xoshiro(4), "spawn")                        # far into a long session: only the line being written
    _, ts = session(expert(t), t)
    rng, seen = Xoshiro(5), 0
    for _ in 1:50
        g, from = glimpse(rng, ts)
        p = findlast(==("\$"), g)
        @test length(g) ≤ T + 1 && g[end] == "\n"
        @test from == 1 ? g == ts[1:length(g)] : from == p + 1 && g[1:p] == recall(g[1:p]) && issubset(g[8:end], ts)
        x, y, m = pack([g], T; from = [from])
        @test VOCAB[y[m]] == (from == 1 ? g[mine(g)] : g[from:end])
        seen += from > 1
    end
    @test seen > 40
    c = Config(V = length(VOCAB), D = 8, H = 2, L = 1, T = T)
    θ = init(c; rng = Xoshiro(1))
    ℓ, θ̄ = ∇imitation(θ, x, y, m, c)
    for i in rand(Xoshiro(2), 1:nparams(c), 20)                      # centred differences
        e = zeros(nparams(c)); e[i] = 1e-5
        @test θ̄[i] ≈ (∇imitation(θ + e, x, y, m, c)[1] - ∇imitation(θ - e, x, y, m, c)[1]) / 2e-5 atol = 1e-7 rtol = 1e-5
    end
end

@testset "reward: the gradient of the weighted log-probability of the agent's own tokens" begin
    c = Config(V = length(VOCAB), D = 8, H = 2, L = 1, T = 48)
    θ, rng = init(c; rng = Xoshiro(1)), Xoshiro(2)
    runs = [session(tribble(θ, c; τ = 2, rng), task(rng, rand(rng, CHORES))) for _ in 1:6]
    x, y, m = pack(last.(runs), c.T)
    adv = randn(rng, 6)
    function J(θ)
        P = softmax(gpt(θ, x, c)[1] ./ 2; dims = 1)
        -sum(adv[(n-1)÷c.T+1] * log(P[y[n], n]) for n in eachindex(y) if m[n]) / count(m)
    end
    H, θ̄ = ∇return(θ, x, y, m, adv, c; τ = 2)
    @test 0 < H < log(c.V)
    for i in rand(rng, 1:nparams(c), 20)
        e = zeros(nparams(c)); e[i] = 1e-5
        @test θ̄[i] ≈ (J(θ + e) - J(θ - e)) / 2e-5 atol = 1e-8 rtol = 1e-5
    end
    θ′, record = posttrain(θ, c, Xoshiro(3); steps = 4, B = 8, every = 2)
    @test length(record) == 2 && θ′ != θ
end

@testset "follow: what the model would write where the expert wrote" begin
    c = Config(V = length(VOCAB), D = 8, H = 2, L = 1, T = 7 + BACK + LINE)
    θ = init(c; rng = Xoshiro(1))
    for kind in ("find", "spawn")
        t = task(Xoshiro(6), kind)
        _, ts = session(expert(t), t)
        wrong, logp = follow(θ, c, ts; τ = 1)
        own, at = 0, 0.0                                 # the same, one line at a time
        for p in findall(==("\$"), ts)[1:min(end, 12)]
            ids = encode(recall(ts[1:p]))
            for s in ts[p+1:findnext(==("\n"), ts, p)]
                z = gpt(θ, reshape(ids, :, 1), c)[1][:, end]
                own += argmax(z) != ID[s]; at += log(softmax(z)[ID[s]])
                push!(ids, ID[s])
            end
        end
        kind == "find" && @test (wrong, logp) == (own, at) || logp ≈ at
        @test wrong ≤ count(mine(ts)) && logp < 0
    end
end

@testset "the body: integers that compute what the model computes" begin
    for (D, L, H) in ((8, 1, 2), (16, 2, 4), (12, 3, 2))
        c = Config(V = length(VOCAB), D = D, H = H, L = L, T = 7 + BACK + LINE)
        θ = init(c; rng = Xoshiro(D)) .+ 0.3 .* randn(Xoshiro(D + 1), nparams(c))   # no gain is 1, no bias 0
        b = Body(θ, c; bits = 20, A = 4096)
        @test length(b.w) == nparams(c) - L * 4D - 2D + D       # γ, β folded; key and value biases stay as zeros
        t = task(Xoshiro(5), "find")
        ids = encode(session(expert(t), t)[2])
        Z = gpt(θ, reshape(ids, :, 1), c)[1]
        r = Reader(b)
        Zi = reduce(hcat, [feed!(r, u) for u in ids]) ./ b.A
        @test maximum(abs, Zi .- Z) < 0.03                       # logits are of order 4
        @test all(argmax(Zi[:, n]) == argmax(Z[:, n]) for n in axes(Z, 2))
    end
end

@testset "awk writes the lines the Julia body writes, in any awk and locale" begin
    dir = mktempdir()
    awks = [(cmd, env) for cmd in (`awk`, `mawk`, `gawk`, `busybox awk`) if Sys.which(cmd.exec[1]) !== nothing
            for env in (String[], ["LC_ALL" => "de_DE.UTF-8"])]
    for (D, L, H) in ((8, 1, 2), (16, 2, 4), (12, 3, 2))
        c = Config(V = length(VOCAB), D = D, H = H, L = L, T = 7 + BACK + LINE)
        b = Body(init(c; rng = Xoshiro(D)) .+ 0.3 .* randn(Xoshiro(D + 1), nparams(c)), c)
        save("$dir/w", b)
        @test !occursin(r"[.,eE]", join(readlines("$dir/w")[[1; 3:end]]))      # whole numbers only
        rng = Xoshiro(7)
        for i in 1:10, (cmd, env) in awks                # self.awk, and tribble.awk with its comments
            t = task(rng)
            _, ts = session(expert(t), t)
            cut = rand(rng, findall(==("\$"), ts))
            program = isodd(i) ? SELF : joinpath(@__DIR__, "tribble.awk")
            @test reader(b)(ts[1:cut]) == awk("$dir/w"; awk = cmd, env, program)(ts[1:cut])
        end
    end
    println("awks tested: ", join(unique(join(cmd.exec, " ") for (cmd, _) in awks), ", "))
end
