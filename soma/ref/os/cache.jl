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
# memory manager `0 f`. Read-ahead is not done. Masking keeps any answer legal, so a choice
# cannot corrupt a table, and since pages backed by disk are read-only to programs (the
# fixed layer), taking one back loses no write. A choice can still change what happens: a
# page taken back that is needed again soon is read again, and so costs steps.
#
# The longest transcript is EVICT, nine digits and a frame: 11 tokens. Trained with
#     julia --startup-file=no -t 4 train/agent.jl agent=cache D=32 L=2 H=4 steps=2000 batch=128
# Tested in test/os-small.jl. `next_after` is in core.jl.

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
A frame table and a last victim, three samples in four as the running system presents them
(*history*), the fourth drawn broadly (*broad*). At least one frame is takeable, always:
with none the fixed layer does not ask.

History: EVICT is sent only when every frame is in use. The frames start full of pages, each
backed by disk with a probability that varies from sample to sample, and the last victim
is 0 (the cell as booted: the first eviction). Then 0…16 evictions: each takes a takeable
frame, by the rule four times in five and any takeable frame otherwise (as a model might),
becomes the last victim, and receives the faulting page (backed or not); between
evictions, now and then, processes exit and their frames fill again with other pages.

Broad: three in four with every frame in use, else each frame in use or free at random;
blocks at random; the last victim any frame, so that the rule is learned for any table.
"""
function sample_cache(rng)
    used, block, h = rand(rng) < 0.75 ? cache_history(rng) : cache_broad(rng)
    memory = machine_memory()
    mm(a) = at(SPACE.memory, a)
    for f in 0:7
        memory[mm(0x200 | f << 4)] = rand(rng, 0:7)          # owner, page: not shown
        memory[mm(0x201 | f << 4)] = rand(rng, 0:3)
        memory[mm(0x202 | f << 4)] = block[f + 1]
        memory[mm(0x203 | f << 4)] = used[f + 1]
    end
    memory[at(SPACE.cache, 0x000)] = h
    reference!(memory, :cache, [EVICT; present(memory, EVICT) .+ 1])
end

"In use, blocks and the last victim, as the system has them after a few evictions."
function cache_history(rng)
    while true
        backed = rand(rng)                  # drawn again on each try, so no try can stall
        page() = rand(rng) < backed ? rand(rng, 0x01:0xff) : 0x00
        block, h = [page() for _ in 1:8], 0
        for _ in 1:rand(rng, 0:16)
            takeable = [g for g in 0:7 if block[g + 1] != 0]
            isempty(takeable) && break
            h = rand(rng) < 0.8 ? next_after(h, g -> block[g + 1] != 0) : rand(rng, takeable)
            block[h + 1] = page()
            if rand(rng) < 0.2
                for g in 1:8
                    rand(rng) < 0.3 && (block[g] = page())
                end
            end
        end
        any(!=(0), block) && return trues(8), block, h
    end
end

"In use, blocks and a last victim drawn without history."
function cache_broad(rng)
    full = rand(rng) < 0.75
    backed = rand(rng)
    used = [full || rand(rng, Bool) for _ in 0:7]
    block = [rand(rng) < backed ? rand(rng, 0x01:0xff) : 0x00 for _ in 0:7]
    if !any(used .& (block .!= 0))
        f = rand(rng, 1:8)
        used[f], block[f] = true, rand(rng, 0x01:0xff)
    end
    used, block, rand(rng, 0:7)
end

register!(Agent(:cache, :decision, CACHE_LIMIT, serve_cache, sample_cache))
