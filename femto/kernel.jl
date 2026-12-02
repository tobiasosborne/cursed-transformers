# kernel.jl: the assembly of a femto kernel for one shape, in the order a core wants it.
#
#     julia kernel.jl V F T L [window] > femto.asm
#
# What a token computes is written once, below (`token!`), as instructions on registers
# that have no names yet. It is the same arithmetic as femto.jl's step!, and the test
# holds the two to the same bytes.
#
# Why not write the instructions down in the order one thinks of them? A Zen 2 core has
# one pipe that multiplies (vpmaddubsw), one multiply per cycle, and a token is some 300
# multiplies: the token cannot be faster than that pipe, and is as fast as it only if the
# pipe never waits. The core looks ahead for work, but only 36 vector instructions far.
# A softmax is a chain of thirty instructions, each waiting for the one before; written
# where it belongs, it fills the 36 places and the multiplies behind it are not seen. So
# the instructions are put in the order of a schedule: one multiply every cycle, in the
# order of the longest chain that hangs on each, and everything else just before it is
# needed. Then the registers are given out along that order.

include(joinpath(@__DIR__, "femto.jl"))

mutable struct Ins
    text::String
    def::Vector{Int}; use::Vector{Int}
    lat::Int                              # cycles until the result can be used
    pipe::Symbol                          # :mul (the one pipe), :shuf (two pipes), :vec, :int
    deps::Vector{Tuple{Int,Int}}          # (instruction, cycles after its start)
    late::Bool                            # to be written just before it is needed, not as soon as it can run
    note::String
    start::Int
end

mutable struct Kern
    ins::Vector{Ins}
    class::Vector{Symbol}                 # of each register: :v (ymm) or :g
    lastdef::Dict{Int,Int}                # register → the instruction that last wrote it
    readers::Dict{Int,Vector{Int}}        # … and those that have read it since
    lastw::Dict{Any,Int}                  # memory, by name: the last store
    rsince::Dict{Any,Vector{Int}}         # … and the loads since
    fixed::Dict{Int,String}
    note::String
    late::Bool
end
Kern() = Kern(Ins[], Symbol[], Dict(), Dict(), Dict(), Dict(), Dict(), "", false)
# What is written inside `late(k) do … end` starts registers that only its readers need:
# a load, a spread. It is written just before them.
late(f, k::Kern) = (old = k.late; k.late = true; r = f(); k.late = old; r)

const LOAD = 7          # cycles from an address to the data, on top of the instruction
const FORWARD = 9       # from a store to a load of the same bytes
V!(k) = (push!(k.class, :v); length(k.class))
G!(k) = (push!(k.class, :g); length(k.class))
Y(v) = "{y$v}"; X(v) = "{x$v}"; Q(v) = "{q$v}"; E(v) = "{d$v}"; W(v) = "{w$v}"

"""
    ins!(k, text; def, rmw, lat, pipe, reads, writes)

One instruction. Registers appear in the text as {y7}, {x7} (vector), {q7}, {d7}, {w7}
(integer, 64, 32, 16 bits). `def` are the registers it writes anew, `rmw` those it reads
and writes; the rest it reads. `reads` and `writes` name the memory it touches, where
that memory is written within a token.
"""
function ins!(k::Kern, text; def = Int[], rmw = Int[], lat = 1, pipe = :vec, reads = (), writes = (), wait = FORWARD, late = k.late)
    i = length(k.ins) + 1
    refs = unique(parse(Int, m.captures[1]) for m in eachmatch(r"\{[yxqdw](\d+)\}", text))
    inaddr = Set(parse(Int, m.captures[1]) for b in eachmatch(r"\[[^\]]*\]", text) for m in eachmatch(r"\{[yxqdw](\d+)\}", b.match))
    use = [r for r in refs if !(r in def)]
    deps = Tuple{Int,Int}[]
    for r in use
        haskey(k.lastdef, r) || error("register $r is read before it is written: $text")
        d = k.lastdef[r]
        d > 0 && push!(deps, (d, k.ins[d].lat + (r in inaddr ? LOAD : 0)))
    end
    for r in rmw, j in get(k.readers, r, Int[])           # may not overtake those that read the old value
        push!(deps, (j, 0))
    end
    for t in reads
        haskey(k.lastw, t) && push!(deps, (k.lastw[t], wait))
        push!(get!(k.rsince, t, Int[]), i)
    end
    for t in writes
        haskey(k.lastw, t) && push!(deps, (k.lastw[t], 0))
        for j in get(k.rsince, t, Int[]); push!(deps, (j, 0)); end
        k.lastw[t] = i; k.rsince[t] = Int[]
    end
    for r in use; r in rmw || push!(get!(k.readers, r, Int[]), i); end
    for r in [def; rmw]; k.lastdef[r] = i; k.readers[r] = Int[]; end
    push!(k.ins, Ins(text, [def; rmw], use, lat, pipe, deps, late, k.note, 0))
    i
end

# The forms the kernel uses. Each gives the register of its result.
op(k, name, a, b; lat = 1, pipe = :vec) = (d = V!(k); ins!(k, "$name $(Y(d)), $(Y(a)), $(Y(b))"; def = [d], lat, pipe); d)
opm(k, name, a, mem; lat = 1, pipe = :vec, kw...) = (d = V!(k); ins!(k, "$name $(Y(d)), $(Y(a)), [$mem]"; def = [d], lat, pipe, kw...); d)
opi(k, name, a, imm; lat = 1, pipe = :shuf) = (d = V!(k); ins!(k, "$name $(Y(d)), $(Y(a)), $imm"; def = [d], lat, pipe); d)
opx(k, name, a, b; lat = 1, pipe = :vec) = (d = V!(k); ins!(k, "$name $(X(d)), $(X(a)), $(X(b))"; def = [d], lat, pipe); d)
load(k, name, mem; kw...) = (d = V!(k); ins!(k, "$name $(Y(d)), [$mem]"; def = [d], lat = 1 + LOAD, wait = FORWARD - LOAD, late = true, kw...); d)
store(k, mem, a; kw...) = ins!(k, "vmovdqa [$mem], $(Y(a))"; kw...)
shuf(k, name, a, b) = op(k, name, a, b; pipe = :shuf)
madd(k, a, mem; kw...) = opm(k, "vpmaddubsw", a, mem; lat = 4, pipe = :mul, kw...)
gi(k, text, d; kw...) = (ins!(k, text; def = [d], pipe = :int, kw...); d)
gu(k, text, d; kw...) = (ins!(k, text; rmw = [d], pipe = :int, kw...); d)

# sixteen words (a >> shift) + plus, clamped to 0…127
function clamp127(k, a, shift, plus)
    b = opi(k, "vpsraw", a, shift)
    b = opm(k, "vpaddsw", b, plus == 64 ? "c_u" : "c_s")
    opm(k, "vpsubusw", b, "c_s")
end

"""
One group of sixteen bytes (the words of u) times its 8·K registers of weights at `w`,
added to (or taken off) the sums. In round m the pair of bytes m is spread over the low
half of a register and the pair m ± 4 over the high half. The register `r` has every pair
twice, so a shuffle of doublewords that needs no mask from memory spreads one.

`single`: the sums are finished one after the other, so that the matrix that follows can
start on the first before the last is done. A sum that took every product in turn would
be a chain of adds with no slack (measured: half a cycle lost per product), so then, and
whenever there is one sum only, the products go to two sums in turn.
"""
function group!(k, u, w, sums; single = false, name = "vpaddw")
    K = length(sums)
    r, rs = late(k) do
        r = opm(k, "vpshufb", u, "pairs"; pipe = :shuf)
        r, opi(k, "vperm2i128", r, "$(Y(r)), 1"; lat = 3)
    end
    spread(m) = late(() -> opi(k, "vpshufd", m < 4 ? r : rs, 0x55 * (m % 4)), k)
    if single || K == 1
        for i in 1:K
            a, b = sums[i], 0
            for m in 0:7
                p = madd(k, spread(m), "rdi + $(w + (m * K + i - 1) * 32)")
                if iseven(m)
                    a = op(k, name, a, p)
                else
                    b = b == 0 ? p : op(k, "vpaddw", b, p)
                end
            end
            sums[i] = op(k, name, a, b)
        end
    else
        for m in 0:7
            t = spread(m)
            for i in 1:K
                sums[i] = op(k, name, sums[i], madd(k, t, "rdi + $(w + (m * K + i - 1) * 32)"))
            end
        end
    end
    sums
end

# Where pair w of a computed query or key is in the code's own line, as vpackuswb leaves it.
ppos(w) = 2 * (w & 3) + 16 * ((w >> 2) & 1) + 8 * (w >> 3)

"""
    result = token!(k, shape)

The instructions of one token. The token comes in rsi; the register that has the next
token at the end is returned.
"""
function token!(k::Kern, s::Shape)
    (; V, F, T, L) = s
    y = Layout(s)
    NT, NF, NV = T ÷ 16, F ÷ 16, V ÷ 16
    k.note = "token"
    tok = G!(k); k.fixed[tok] = "rsi"; k.lastdef[tok] = 0          # the token is there already
    gu(k, "shl $(E(tok)), $(trailing_zeros(y.row))", tok)
    row = gi(k, "lea $(Q(G!(k))), [rdi + $(Q(tok)) + $(y.tok)]", length(k.class))
    c = gi(k, "mov $(E(G!(k))), [rdi + $(y.slot)]", length(k.class); lat = 4, reads = (:slot,))
    re = folded(s) ? R_E : 0
    x = folded(s) ? Int[] : [load(k, "vmovdqa", "$(Q(row)) + $(re + 32i)") for i in 0:1]      # folded: read where it is added
    if s.window
        p = gi(k, "mov $(E(G!(k))), $(E(c))", length(k.class)); gu(k, "shl $(E(p)), 6", p)
        x = [opm(k, "vpaddw", x[i+1], "rdi + $(Q(p)) + $(y.pos + 32i)") for i in 0:1]
    end
    # the ring moves on (the store may come whenever: the next token reads it)
    c1 = gi(k, "lea $(E(G!(k))), [$(Q(c)) + 1]", length(k.class)); gu(k, "and $(E(c1)), $(T - 1)", c1)
    ins!(k, "mov [rdi + $(y.slot)], $(E(c1))"; pipe = :int, writes = (:slot,))
    kb = gi(k, "lea $(Q(G!(k))), [rdi + 2*$(Q(c))]", length(k.class))               # the slot, in a row of keys
    ag = gi(k, "lea $(Q(G!(k))), [$(Q(c)) + $(Q(c))]", length(k.class)); gu(k, "neg $(Q(ag))", ag); gu(k, "add $(Q(ag)), rdi", ag)
    vl = gi(k, "mov $(E(G!(k))), $(E(c))", length(k.class)); gu(k, "shr $(E(vl)), 1", vl); gu(k, "shl $(E(vl)), 6", vl); gu(k, "add $(Q(vl)), rdi", vl)
    km = gi(k, "mov $(E(G!(k))), $(E(c))", length(k.class)); gu(k, "and $(E(km)), 1", km); gu(k, "shl $(E(km)), 5", km)
    kt = gi(k, "lea $(Q(G!(k))), [keepmask]", length(k.class)); gu(k, "add $(Q(km)), $(Q(kt))", km)

    for l in 1:L
        fold = l == 1 && folded(s)
        ks, vs, tb = y.ks[l], y.vs[l], y.tb[l]
        k.note = "block $l: key, query, value"
        keep = load(k, "vmovdqa", Q(km))
        if fold
            v = [load(k, "vmovdqa", "$(Q(row)) + $(R_V + 32i)") for i in 0:1]
        else
            for i in 0:1; store(k, "rdi + $(y.x + 32i)", x[i+1]; writes = ((:x, l, i),)); end
            u = [clamp127(k, x[i], S_U, 64) for i in 1:2]
            a = [load(k, "vmovdqa", "rdi + $(y.bqkv[l] + 32i)") for i in 0:5]
            group!(k, u[1], y.wqkv[l], a)
            group!(k, u[2], y.wqkv[l] + 8 * 6 * 32, a)
            q = shuf(k, "vpackuswb", opi(k, "vpsraw", a[1], S_Q), opi(k, "vpsraw", a[2], S_Q))
            store(k, "rdi + $(y.q)", opm(k, "vpminub", q, "c31b"); writes = ((:q, l),))
            kk = shuf(k, "vpacksswb", opi(k, "vpsraw", a[3], S_K), opi(k, "vpsraw", a[4], S_K))
            store(k, "rdi + $(y.q + 32)", kk; writes = ((:k, l),))
            v = map(a[5:6]) do a                                                    # every byte twice
                b = opi(k, "vpsraw", a, S_V); b = shuf(k, "vpacksswb", b, b); shuf(k, "vpunpcklbw", b, b)
            end
        end
        # the value into the ring: two slots share a line, byte about
        for i in 0:1
            d = V!(k)
            ins!(k, "vpblendvb $(Y(d)), $(Y(v[i+1])), [$(Q(vl)) + $(vs + 32i)], $(Y(keep))"; def = [d], pipe = :mul, reads = ((:vs, l),))
            v[i+1] = d
        end
        for i in 0:1; store(k, "$(Q(vl)) + $(vs + 32i)", v[i+1]; writes = ((:vs, l),)); end
        # the key into the ring, sixteen words by the integer side: row w has pair w of
        # every slot's key
        for w in 0:15
            g = G!(k); from = fold ? "$(Q(row)) + $(R_K + 2w)" : "rdi + $(y.q + 32 + ppos(w))"
            ins!(k, "movzx $(E(g)), word [$from]\n    mov [$(Q(kb)) + $(ks + w * 2T)], $(W(g))"; def = [g], pipe = :int,
                 reads = fold ? () : ((:k, l),), writes = ((:ks, l, w),))
        end
        # scores and weights
        for h in 0:H-1
            k.note = "block $l: head $h"
            t = [load(k, "vmovdqu", "$(Q(ag)) + $(tb + h * 4T + 2T + 32j)") for j in 0:NT-1]
            for w in 4h:4h+3
                yq = fold ? load(k, "vpbroadcastw", "$(Q(row)) + $(R_Q + 2w)") :
                            load(k, "vpbroadcastw", "rdi + $(y.q + ppos(w))"; reads = ((:q, l),))
                for j in 0:NT-1
                    # the whole register of the row is read, a word of it was just stored
                    p = madd(k, yq, "rdi + $(ks + w * 2T + 32j)"; reads = ((:ks, l, w),), wait = 14)
                    t[j+1] = op(k, "vpaddw", t[j+1], p)
                end
            end
            # The rest of a head is a chain of some thirty instructions, and four such chains
            # are under way at once. Each puts what it must keep in the cell's working
            # lines for the while, not in registers: the scores, and at the end the weights.
            ws = y.work + (h % 2) * 32NT; wa = y.work + 2 * 32NT + h * 16NT
            m = op(k, "vpmaxuw", t[1], t[2])
            NT == 4 && (m = op(k, "vpmaxuw", m, op(k, "vpmaxuw", t[3], t[4])))
            for j in 0:NT-1; store(k, "rdi + $(ws + 32j)", t[j+1]; writes = ((:ws, h % 2, j),)); end
            # the greatest, in every word: across the halves, then within them
            m = op(k, "vpmaxuw", m, opi(k, "vperm2i128", m, "$(Y(m)), 1"; lat = 3))
            m = op(k, "vpmaxuw", m, opi(k, "vpshufd", m, "0x4e"))
            m = op(k, "vpmaxuw", m, opi(k, "vpshufd", m, "0xb1"))
            m = op(k, "vpmaxuw", m, opm(k, "vpshufb", m, "swapw"; pipe = :shuf))
            # how far below the greatest, in steps of 256, at most 15: a byte a slot
            st = map(0:NT÷2-1) do b
                d = [opi(k, "vpsrlw", opm(k, "vpsubw", m, "rdi + $(ws + 32 * (2b + j))"; reads = ((:ws, h % 2, 2b + j),)), S_E) for j in 0:1]
                opm(k, "vpminub", shuf(k, "vpackuswb", d[1], d[2]), "c15b")
            end
            # the table's entries, their sum Z, and its number of binary digits n
            lut = load(k, "vbroadcasti128", "lut")
            z = [shuf(k, "vpshufb", lut, x) for x in st]
            z = opm(k, "vpsadbw", NT == 4 ? op(k, "vpaddb", z[1], z[2]) : z[1], "zeros"; lat = 3, pipe = :mul)
            hi = V!(k); ins!(k, "vextracti128 $(X(hi)), $(Y(z)), 1"; def = [hi])
            z = opx(k, "vpaddq", z, hi)
            d = V!(k); ins!(k, "vpshufd $(X(d)), $(X(z)), 0x4e"; def = [d], pipe = :shuf)
            z = opx(k, "vpaddq", z, d)
            d = V!(k); ins!(k, "vcvtdq2ps $(X(d)), $(X(z))"; def = [d], lat = 3); z = d       # the exponent of Z is n + 126
            d = V!(k); ins!(k, "vpsrlq $(X(d)), $(X(z)), 23"; def = [d], pipe = :shuf); z = d
            d = V!(k); ins!(k, "vpsubq $(X(d)), $(X(z)), [c126]"; def = [d]); z = d
            # the weights: the table's entries << 8 >> n, looked up by the steps
            tab = map(0:1) do i
                d = V!(k); ins!(k, "vpsrlw $(Y(d)), $(Y(load(k, "vbroadcasti128", "lutw + $(16i)"))), $(X(z))"; def = [d], pipe = :shuf); d
            end
            tab = shuf(k, "vpackuswb", tab[1], tab[2])
            for b in 0:NT÷2-1
                store(k, "rdi + $(wa + 32b)", shuf(k, "vpshufb", tab, st[b+1]); writes = ((:wa, h),))
            end
        end
        # the mix: sixteen bytes of every value (heads 2i, 2i+1), weighed and summed
        o = map(0:1) do i
            k.note = "block $l: mix $i"
            a, b = 0, 0
            for bb in 0:NT÷2-1, half in 0:1
                # the low half: sixteen slots' weights of the first head; the high half: the second's
                wa = y.work + 2 * 32NT + 32bb + 16half
                mm = V!(k); ins!(k, "vmovdqa $(X(mm)), [rdi + $(wa + 2i * 16NT)]"; def = [mm], lat = 1 + LOAD, wait = FORWARD - LOAD, late = true, reads = ((:wa, 2i),))
                d = V!(k); ins!(k, "vinserti128 $(Y(d)), $(Y(mm)), [rdi + $(wa + (2i + 1) * 16NT)], 1"; def = [d], late = true, reads = ((:wa, 2i + 1),)); mm = d
                lo, hi = late(() -> (shuf(k, "vpunpcklwd", mm, mm), shuf(k, "vpunpckhwd", mm, mm)), k)     # every pair of weights twice
                for r in 0:7
                    P = 16bb + 4half + (r < 4 ? r : r + 4)
                    p = madd(k, late(() -> opi(k, "vpshufd", r < 4 ? lo : hi, 0x55 * (r % 4)), k), "rdi + $(vs + 64P + 32i)"; reads = ((:vs, l),))
                    if iseven(r)
                        a = a == 0 ? p : op(k, "vpaddw", a, p)
                    else
                        b = b == 0 ? p : op(k, "vpaddw", b, p)
                    end
                end
            end
            opm(k, "vpaddw", opi(k, "vpsraw", op(k, "vpaddw", a, b), S_M), "c64w")
        end
        k.note = "block $l: out"
        a = [load(k, "vmovdqa", "rdi + $(y.bo[l] + 32i)") for i in 0:1]
        group!(k, o[1], y.wo[l], a)
        group!(k, o[2], y.wo[l] + 8 * 2 * 32, a; single = true)
        x = map(0:1) do i
            fold ? opm(k, "vpaddsw", opi(k, "vpsraw", a[i+1], S_O), "$(Q(row)) + $(R_E + 32i)") :
                   opm(k, "vpaddsw", opi(k, "vpsraw", a[i+1], S_O), "rdi + $(y.x + 32i)"; reads = ((:x, l, i),))
        end
        # the stream waits in the cell while the block thinks: registers are few
        for i in 0:1; store(k, "rdi + $(y.x + 32i)", x[i+1]; writes = ((:x, l, i),)); end
        k.note = "block $l: think"
        u = [clamp127(k, x[i], S_U, 64) for i in 1:2]
        a = [load(k, "vmovdqa", "rdi + $(y.b1[l] + 32i)") for i in 0:NF-1]
        group!(k, u[1], y.w1[l], a)
        group!(k, u[2], y.w1[l] + 8 * NF * 32, a; single = true)
        hb = [clamp127(k, a[i], S_H, 0) for i in 1:NF]
        a = [load(k, "vmovdqa", "rdi + $(y.b2[l] + 32i)") for i in 0:1]
        for i in 1:NF
            group!(k, hb[i], y.w2[l] + (i - 1) * 8 * 2 * 32, a; single = i == NF)
        end
        x = [opm(k, "vpaddsw", opi(k, "vpsraw", a[i], S_O), "rdi + $(y.x + 32 * (i - 1))"; reads = ((:x, l, i - 1),)) for i in 1:2]
    end
    # readout: 32767 − logit, and where the least is (the first, if several)
    k.note = "readout"
    u = [clamp127(k, x[i], S_U, 64) for i in 1:2]
    a = [load(k, "vmovdqa", "rdi + $(y.bout + 32i)") for i in 0:NV-1]
    group!(k, u[1], y.wout, a; name = "vpsubw")
    group!(k, u[2], y.wout + 8 * NV * 32, a; name = "vpsubw", single = true)
    best = idx = 0
    for i in 0:2NV-1                                       # eight logits at a time
        r = a[i÷2+1]
        if isodd(i); d = V!(k); ins!(k, "vextracti128 $(X(d)), $(Y(r)), 1"; def = [d]); r = d; end
        d = V!(k); ins!(k, "vphminposuw $(X(d)), $(X(r))"; def = [d], lat = 4, pipe = :mul)
        g = gi(k, "vmovd $(E(G!(k))), $(X(d))", length(k.class); lat = 3)
        val = gi(k, "movzx $(E(G!(k))), $(W(g))", length(k.class)); gu(k, "shr $(E(g)), 16", g)
        if i == 0
            best, idx = val, g
        else
            gu(k, "add $(E(g)), $(8i)", g)
            ins!(k, "cmp $(E(val)), $(E(best))\n    cmovb $(E(idx)), $(E(g))\n    cmovb $(E(best)), $(E(val))"; rmw = [idx, best], lat = 2, pipe = :int)
        end
    end
    idx
end

"""
    order = schedule!(k)

Give every instruction a cycle and return the order to write them in.

Cycle by cycle, the multiplier pipe takes the first multiply that is ready, in the order
they are written in above, or one of the few after it (which keeps the heads apart, and a
product near the sum that takes it); other instructions run as soon as
they can, the longest chain first: two shuffles a cycle, two of the rest, three of both,
`width` in all. Nothing starts that would need a seventeenth register.

What is marked `late` (a load, a spread) is not run when it can be but when its first
reader runs, that long before as it takes, and is written `ahead` cycles before that: a
register is not to be held, nor a place in the core's window taken, before it is of use.
A load that waits for nothing is written just before its reader: the core is some ten
cycles ahead of itself in reading the program, which is time enough for the memory.
"""
function schedule!(k::Kern; width = 5, ahead = 3, limit = 14, window = 6)
    ins = k.ins; n = length(ins)
    succ = [Tuple{Int,Int}[] for _ in 1:n]
    for (i, a) in enumerate(ins), (d, lag) in a.deps; push!(succ[d], (i, lag)); end
    prio = zeros(Int, n)
    for i in n:-1:1
        prio[i] = ins[i].lat
        for (j, lag) in succ[i]; prio[i] = max(prio[i], lag + prio[j]); end
    end
    start = fill(-1, n); key = fill(-1, n)
    readers = zeros(Int, length(k.class))
    for a in ins, r in a.use; readers[r] += 1; end
    isvec(r) = k.class[r] == :v
    live = 0
    # when i could start: nothing, if it waits for an instruction that is neither placed nor late
    function est(i)
        e = 0
        for (d, lag) in ins[i].deps
            if start[d] ≥ 0
                e = max(e, start[d] + lag)
            elseif ins[d].late
                ed = est(d); ed === nothing && return nothing
                e = max(e, ed + lag)
            else
                return nothing
            end
        end
        e
    end
    # the registers i would start and end, with the late instructions it brings along
    function balance(i, seen = Set{Int}())
        b = count(r -> isvec(r) && readers[r] > 0, ins[i].def) - count(r -> isvec(r) && readers[r] == 1, ins[i].use)
        for (d, _) in ins[i].deps
            start[d] < 0 && !(d in seen) && (push!(seen, d); b += balance(d, seen))
        end
        b
    end
    function place!(i, t)
        for (d, lag) in ins[i].deps
            start[d] < 0 && place!(d, t - lag)
        end
        start[i] = t
        for r in ins[i].use; readers[r] -= 1; isvec(r) && readers[r] == 0 && (live -= 1); end
        for r in ins[i].def; isvec(r) && readers[r] > 0 && !(r in ins[i].use) && (live += 1); end
    end
    todo = [i for i in 1:n if !ins[i].late]
    sort!(todo; by = i -> ins[i].pipe == :mul ? (0, 0, i) : (1, -prio[i], i))
    t = 0; idle = 0; peak = 0
    while !isempty(todo)
        cap = Dict(:mul => 1, :shuf => 2, :vec => 2, :int => 4); room = width; others = 3; any = false
        seen = 0
        for i in todo
            room == 0 && break
            a = ins[i]; p = a.pipe
            p == :mul && (seen += 1) > window && continue      # multiplies stay near the order they are written in
            e = est(i); (e === nothing || e > t) && continue
            free = p == :vec && occursin('[', a.text) && startswith(a.text, "vmov")       # a load or a store takes no pipe
            if !free
                cap[p] == 0 && continue
                p in (:shuf, :vec) && others == 0 && continue
            end
            live + balance(i) > limit + (idle > 40 ? 99 : 0) && continue
            place!(i, t); peak = max(peak, live); any = true
            free || (cap[p] -= 1; p in (:shuf, :vec) && (others -= 1))
            room -= 1
        end
        filter!(i -> start[i] < 0, todo)
        idle = any ? 0 : idle + 1
        t += 1
        t > 100_000 && error("the schedule does not end")
    end
    for i in 1:n; start[i] ≥ 0 || error("marked late, and nothing reads it: $(ins[i].text)"); end
    # where to write them: the late ones `ahead` of their first reader, a pure load just
    # before it; never before anything they read
    first = fill(typemax(Int), n)
    for i in sort(1:n; by = i -> -start[i])
        a = ins[i]
        key[i] = start[i]
        if a.late
            pure = occursin('[', a.text) && !any(isvec, a.use)
            key[i] = minimum((pure ? key[j] - min(lag, 2) : key[j] - lag) for (j, lag) in succ[i]) - ahead
        end
    end
    for i in 1:n, (d, _) in ins[i].deps; key[i] = max(key[i], key[d]); end
    for i in 1:n; ins[i].start = key[i]; end
    sort(1:n; by = i -> (key[i], i))
end

const GPR = ["rax" "eax" "ax"; "rcx" "ecx" "cx"; "rdx" "edx" "dx"; "rsi" "esi" "si";
             "r8" "r8d" "r8w"; "r9" "r9d" "r9w"; "r10" "r10d" "r10w"; "r11" "r11d" "r11w"]

"""
    lines = allocate(k, order)

Names for the registers, along the order: a name is free again after the last
instruction that reads its register.
"""
function allocate(k::Kern, order)
    pos = Dict(i => p for (p, i) in enumerate(order))
    last = Dict{Int,Int}()
    for i in order, r in [k.ins[i].use; k.ins[i].def]; last[r] = max(get(last, r, 0), pos[i]); end
    free = Dict(:v => collect(15:-1:0), :g => collect(8:-1:1))
    filter!(g -> GPR[g, 1] != "rsi", free[:g])
    name = Dict{Int,Int}(r => findfirst(==(f), GPR[:, 1]) for (r, f) in k.fixed)
    peak = Dict(:v => 0, :g => 0)
    lines = String[]
    for (p, i) in enumerate(order)
        a = k.ins[i]
        atom = occursin('\n', a.text)          # several lines: what it writes may not take the place of what it reads
        atom || for r in a.use; last[r] == p && !(r in a.def) && push!(free[k.class[r]], name[r]); end
        for r in a.def
            haskey(name, r) && continue
            isempty(free[k.class[r]]) && error("out of $(k.class[r] == :v ? "vector" : "integer") registers at instruction $p ($(a.note)): $(a.text)")
            name[r] = pop!(free[k.class[r]])
            peak[k.class[r]] = max(peak[k.class[r]], k.class[r] == :v ? 16 - length(free[:v]) : 8 - length(free[:g]))
        end
        text = replace(a.text, r"\{([yxqdw])(\d+)\}" => function (m)
            c, r = m[2], parse(Int, m[3:end-1])
            c == 'y' ? "ymm$(name[r])" : c == 'x' ? "xmm$(name[r])" : GPR[name[r], c == 'q' ? 1 : c == 'd' ? 2 : 3]
        end)
        push!(lines, rpad("    " * text, 64) * "; " * lpad(a.start, 3) * "  " * a.note)
        atom && for r in a.use; last[r] == p && !(r in a.def) && push!(free[k.class[r]], name[r]); end
        for r in a.def; last[r] == p && push!(free[k.class[r]], name[r]); end      # written and never read
    end
    lines, name, peak
end

"""
    kernel(shape; io = stdout, limit, ahead)

Write the assembly. Left to itself it tries how many registers the schedule may count on
(the late instructions take some more, which it does not count) and how far ahead the late
ones are written, and keeps the schedule that ends soonest among those that fit.
"""
function kernel(s::Shape; io = stdout, limit = nothing, ahead = nothing, window = 6, width = 5)
    best = nothing
    for lim in (limit === nothing ? (15:-1:8) : (limit,)), ah in (ahead === nothing ? (3, 2, 1, 0) : (ahead,))
        k = Kern()
        result = token!(k, s)
        order = schedule!(k; limit = lim, ahead = ah, window, width)
        fit = try allocate(k, order) catch e; e isa ErrorException ? nothing : rethrow() end
        fit === nothing && continue
        cycles = maximum(a.start for a in k.ins)
        (best === nothing || cycles < best.cycles) && (best = (; k, result, fit, cycles, limit = lim, ahead = ah))
    end
    best === nothing && error("no schedule fits the registers")
    (; k, result) = best; lines, name, peak = best.fit
    body = join(lines, "\n") * "\n    mov eax, $(GPR[name[result], 2])\n"
    nmul = count(a -> a.pipe == :mul, k.ins)
    print(io, """
; femto, for V = $(s.V), F = $(s.F), T = $(s.T), L = $(s.L)$(s.window ? ", a window" : ", a ring"): written by kernel.jl, which says why
; the instructions come in this order. Do not edit: the arithmetic is in kernel.jl
; (token!) and its definition in femto.jl (step!).
;
;     next = femto_step(cell, token)              rdi, esi -> eax
;     last = femto_run(cell, token, n, out)       feeds every answer back; out gets n bytes
;
; $(length(k.ins)) instructions a token, $nmul of them on the one pipe that multiplies; the schedule
; has the last one start in cycle $(maximum(a.start for a in k.ins)). The number after each instruction is its cycle.

default rel
bits 64

section .rodata
align 64
pairs:      times 2 db 0, 2, 0, 2, 4, 6, 4, 6, 8, 10, 8, 10, 12, 14, 12, 14     ; sixteen words as bytes, each pair twice
keepmask:   times 16 db 0, 0x80                 ; + 32·(slot odd): the bytes of a line of values that stay
            times 16 db 0x80, 0
c_u:        times 16 dw 64 + 32640              ; clamping: saturate at 32767 from above, then take 32640 off
c_s:        times 16 dw 32640
c64w:       times 16 dw 64
c15b:       times 32 db 15
c31b:       times 32 db 31
zeros:      times 32 db 0
lut:        db $(join(Int.(LUT), ", "))
lutw:       dw $(join(Int.(LUT) .<< 8, ", "))
c126:       dq 126, 0
swapw:      times 8 db 2, 3, 0, 1               ; neighbouring words, the other way about

section .text

%macro TOKEN 0
$body%endmacro

global femto_step
align 64
femto_step:
    TOKEN
    vzeroupper
    ret

global femto_run
align 64
femto_run:                      ; rdi = cell, esi = token, rdx = n, rcx = out
    push rbx
    push r12
    mov rbx, rdx
    mov r12, rcx
    test rbx, rbx
    jz .done
align 64
.next:
    TOKEN
    mov [r12], al
    mov esi, eax
    inc r12
    dec rbx
    jnz .next
.done:
    mov eax, esi
    vzeroupper
    pop r12
    pop rbx
    ret
""")
    (; instructions = length(k.ins), multiplies = nmul, cycles = best.cycles, limit = best.limit, ahead = best.ahead, peak)
end

if abspath(PROGRAM_FILE) == @__FILE__
    a = parse.(Int, ARGS[1:4])
    r = kernel(Shape(a...; window = length(ARGS) > 4))
    println(stderr, r)
end
