# The cache manager of the operating system: which frame to take back when memory is full.
#
# Included by ref/os/OS.jl. A decision (ref/os/README.md, "Decisions"): the memory manager
# sends EVICT when no frame is free, and the fixed layer presents `EVICT h e0…e7`, where h
# is the last victim (cell 000 of the cache manager's space 4) and e_f is 1 when frame f is
# in use and backed by a disk block other than 00 (memory space, 2 f 3 and 2 f 2), so that
# its page can be read again; else 0. The cache manager writes one token, such a frame.
#
#     EVICT 5 1 0 1 1 0 0 1 0   6           (after frame 5, the next takeable frame is 6)
#
# The rule: round robin over the takeable frames, the first after h, cyclically, so h
# itself comes last. A page of zeros that a program has written to is never takeable (there
# is no swap). The fixed layer keeps the choice (`remember!`: cell 000), and answers the
# memory manager `0 f`. Read-ahead is not done. Masking keeps any answer legal: a wrong
# frame costs a page read that was not needed, never correctness.
#
# The longest transcript is EVICT, nine digits and a frame: 11 tokens. Trained with
#     julia --startup-file=no -t 4 train/agent.jl agent=cache D=32 L=2 H=4 steps=2000 batch=128
# Tested in test/os-small.jl. `next_after` is in scheduler.jl.

const CACHE_LIMIT = 11                           # EVICT h e0…e7 frame

"The reference: the first takeable frame after the last victim."
function serve_cache(s::Scribe)
    d = digit.(s.tokens[2:10])
    f = next_after(d[1], g -> d[2 + g] == 1)
    f === nothing && throw(ArgumentError("no frame is takeable: the fixed layer does not ask"))
    emit!(s, :decide => f + 1)
    f
end

"""
A frame table and a last victim. Three samples in four are the system's own kind: EVICT is
sent only when every frame is in use, and a frame is takeable when its block is not 00. In
the fourth, each frame is in use or free at random, so the rule is learned for any table.
The share of frames backed by disk varies from sample to sample. At least one frame is
takeable, always: with none the fixed layer does not ask.
"""
function sample_cache(rng)
    memory = machine_memory()
    mm(a) = at(SPACE.memory, a)
    full = rand(rng) < 0.75
    backed = rand(rng)
    used = [full || rand(rng, Bool) for _ in 0:7]
    block = [rand(rng) < backed ? rand(rng, 0x01:0xff) : 0x00 for _ in 0:7]
    if !any(used .& (block .!= 0))
        f = rand(rng, 1:8)
        used[f], block[f] = true, rand(rng, 0x01:0xff)
    end
    for f in 0:7
        memory[mm(0x200 | f << 4)] = rand(rng, 0:7)          # owner, page: not shown
        memory[mm(0x201 | f << 4)] = rand(rng, 0:3)
        memory[mm(0x202 | f << 4)] = block[f + 1]
        memory[mm(0x203 | f << 4)] = used[f + 1]
    end
    memory[at(SPACE.cache, 0x000)] = rand(rng, 0:7)
    reference!(memory, :cache, [EVICT; present(memory, EVICT) .+ 1])
end

register!(Agent(:cache, :decision, CACHE_LIMIT, serve_cache, sample_cache))
