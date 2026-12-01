# The memory manager of the operating system: page tables (FAULT, BACK, FREE), and its
# decision head FRAME, which picks a free frame.
#
# Included by ref/os/OS.jl; nothing here runs by itself. Tests: test/os-memory.jl. Train:
#     julia --startup-file=no -t 4 train/agent.jl agent=memory
#     julia --startup-file=no -t 4 train/agent.jl agent=frame
#
# Its space (3) holds three tables:
#
#     0  page tables   row p (pid 0…7), field v (page 0…3): 1 f (present in frame f) or 00
#     1  backing       row p, field v: the disk block behind the page (00: a page of zeros)
#     2  frames        row f (frame 0…7): field 0 the owner 0 p, field 1 the page 0 v,
#                      field 2 the block, field 3 in use (01) or free (00)
#
# The procedure (ref/os/README.md, which includes the failing DISK; ← marks what the
# machine answers):
#
#     BACK p v b b   STORE 1 p v b b    REPLY 0 0
#
#     FAULT p v      LOAD 1 p v ← b b
#                    SEND FRAME ← 0 f                     a free frame (the head decides)
#                      or ← FAIL, then  SEND EVICT ← 0 f  a frame to take back
#                                       LOAD 2 f 0 ← 0 q    LOAD 2 f 1 ← 0 w    STORE 0 q w 0 0
#                                       (if EVICT too ← FAIL: FAIL)
#                    STORE 0 p v 1 f    STORE 2 f 0 0 p    STORE 2 f 1 0 v
#                    STORE 2 f 2 b b    STORE 2 f 3 0 1
#                    SEND DISK b b f ← 0 0                the page's contents
#                    REPLY 0 0
#                      or ← anything but 0 0 (FAIL, or another reply): undo what was
#                      just installed, then fail
#                    STORE 0 p v 0 0    STORE 2 f 3 0 0    FAIL
#
#     FREE p         for v = 0…3:  LOAD 0 p v ← e e;  if e e ≠ 00:  STORE 2 f 3 0 0   STORE 0 p v 0 0
#                    (f is the low digit of e e)
#                    REPLY 0 0
#
# DISK's answer counts as success only when it is exactly 0 0; anything else takes the
# failure path. (FRAME and EVICT answer 0 f, a frame; FAIL from them means none.) When DISK fails after an eviction, the page taken back stays taken back
# (its entry is 00, its block is on disk, so a later FAULT brings it in again) and its
# frame is left free.
#
# The longest transcripts:
#     FAULT with eviction and a failing DISK:  3 + 6 + 3 + 4 + 3·6 + 5·6 + 7 + 2·6 + 1
#                                              = 84 tokens = MEMORY_LIMIT
#     FAULT with eviction:  3 + 6 + 3 + 4 + 3·6 + 5·6 + 7 + 3 = 74;  without: 53
#     FAULT without eviction, failing DISK:  3 + 6 + 4 + 5·6 + 7 + 2·6 + 1 = 63
#     FREE with all four pages present:  2 + 4·(6 + 6 + 6) + 3 = 77
#     BACK: 5 + 6 + 3 = 14
#
# The head FRAME: the request as the fixed layer presents it is FRAME u0…u7 (u = the low
# digit of each frame's in-use flag), and the reference writes the lowest frame with u = 0.
# Its transcript is 9 + 1 = 10 tokens = FRAME_LIMIT. With no free frame the fixed layer
# answers FAIL without asking it (reference! in core.jl).

const MEMORY_LIMIT = 84
const FRAME_LIMIT = 10
const FRAMES = 8                                    # frames 0…7 of user memory
const PAGES = 4                                     # virtual pages 0…3 of each process
const PIDS = 8

const PAGE_TABLE, BACKING, FRAME_TABLE = 0, 1, 2
mm_cell(table, row, field) = table << 8 | row << 4 | field

# ── The reference ────────────────────────────────────────────────────────────────────────
function back!(s::Scribe, p, v, b)
    store!(s, mm_cell(BACKING, p, v), b, (:const, :copy, :copy), (:copy, :copy))
    reply!(s, 0, (:const, :const))
end

function fault!(s::Scribe, p, v)
    b = load!(s, mm_cell(BACKING, p, v), (:const, :copy, :copy))
    a = send!(s, FRAME)
    # the path not taken: with a free frame, STORE; without, SEND EVICT
    branch!(s, a == :fail ? STORE : SEND)
    if a == :fail
        a = send!(s, EVICT)
        branch!(s, a == :fail ? LOAD : FAIL)
        a == :fail && return fail!(s)                   # nothing free, nothing to take back
        f = a & 15
        q = load!(s, mm_cell(FRAME_TABLE, f, 0), (:const, :copy, :const)) & 15
        w = load!(s, mm_cell(FRAME_TABLE, f, 1), (:const, :copy, :const)) & 15
        store!(s, mm_cell(PAGE_TABLE, q, w), 0, (:const, :copy, :copy), (:const, :const))
    end
    f = a & 15
    store!(s, mm_cell(PAGE_TABLE, p, v), 0x10 | f, (:const, :copy, :copy), (:const, :copy))
    store!(s, mm_cell(FRAME_TABLE, f, 0), p, (:const, :copy, :const), (:const, :copy))
    store!(s, mm_cell(FRAME_TABLE, f, 1), v, (:const, :copy, :const), (:const, :copy))
    store!(s, mm_cell(FRAME_TABLE, f, 2), b, (:const, :copy, :const), (:copy, :copy))
    store!(s, mm_cell(FRAME_TABLE, f, 3), 1, (:const, :copy, :const), (:const, :const))
    ok = send!(s, DISK, [b >> 4, b & 15, f]) == 0     # success only when exactly 0 0
    # the path not taken: on success, STORE (the undoing); on failure, REPLY
    branch!(s, ok ? STORE : REPLY)
    ok && return reply!(s, 0, (:const, :const))
    store!(s, mm_cell(PAGE_TABLE, p, v), 0, (:const, :copy, :copy), (:const, :const))
    store!(s, mm_cell(FRAME_TABLE, f, 3), 0, (:const, :copy, :const), (:const, :const))
    fail!(s)
end

function free!(s::Scribe, p)
    for v in 0:PAGES-1
        e = load!(s, mm_cell(PAGE_TABLE, p, v), (:const, :copy, v == 0 ? :const : :count))
        # the path not taken: for a present page, the next LOAD (or REPLY after the last);
        # for an absent one, the STORE
        e != 0 ? branch!(s, v == PAGES - 1 ? REPLY : LOAD) : branch!(s, STORE)
        e == 0 && continue
        store!(s, mm_cell(FRAME_TABLE, e & 15, 3), 0, (:const, :copy, :const), (:const, :const))
        store!(s, mm_cell(PAGE_TABLE, p, v), 0, (:const, :copy, :copy), (:const, :const))
    end
    reply!(s, 0, (:const, :const))
end

function serve_memory(s::Scribe)
    what, d = s.tokens[1], digit.(s.tokens[2:end])
    what == BACK  && return back!(s, d[1], d[2], d[3] << 4 | d[4])
    what == FAULT && return fault!(s, d[1], d[2])
    what == FREE  && return free!(s, d[1])
    throw(ArgumentError("not a request of the memory manager: $(WORDS[what])"))
end

"The head: the lowest free frame (u = 0) of FRAME u0…u7."
function serve_frame(s::Scribe)
    u = digit.(s.tokens[2:end])
    f = findfirst(==(0), u) - 1                     # reference! has made sure there is one
    emit!(s, :decide => f + 1)
    f
end

# ── The stub: SENDs answered as the rest of the system would ─────────────────────────────
"""
    memory_post(memory; rng = nothing, odd = 0.0, disk = nothing) -> post

Answers the memory manager's SENDs as the system would, reading the machine as it is:
FRAME → `0 f`, the lowest free frame of the frame table (FAIL when all eight are in use);
EVICT → `0 f`, the first frame after the cache manager's last victim (cell 000 of space 4),
cyclically, that is in use and backed by a block other than 00 (FAIL when there is none),
and that victim is remembered; DISK → 00, and the block is copied into the frame, as the
driver would do.

In the running system FRAME and EVICT are models, which may give any legal choice: with
`rng`, each answers a random legal frame instead with probability `odd`. With `disk` (an
answer: [FAIL] or two digits other than 00), DISK answers that and copies nothing.
"""
function memory_post(memory; rng = nothing, odd = 0.0, disk = nothing)
    other() = rng !== nothing && rand(rng) < odd
    function post(r)
        if r[1] == FRAME
            u = present(memory, FRAME)
            free = findall(==(0), u)
            isempty(free) && return [FAIL]
            hex((other() ? rand(rng, free) : first(free)) - 1, 2)
        elseif r[1] == EVICT
            d = present(memory, EVICT)
            h, e = d[1], d[2:end]
            k = findfirst(i -> e[mod(h + i, FRAMES) + 1] == 1, 1:FRAMES)
            k === nothing && return [FAIL]
            f = other() ? rand(rng, findall(==(1), e)) - 1 : mod(h + k, FRAMES)
            remember!(memory, [EVICT], [f + 1])
            hex(f, 2)
        elseif r[1] == DISK
            disk === nothing || return disk
            b, f = digit(r[2]) << 4 | digit(r[3]), digit(r[4])
            src, dst = at(SPACE.disk, b * 16), at(SPACE.frames, f * 16)
            memory[dst:dst+15] = memory[src:src+15]
            hex(0, 2)
        else
            [FAIL]
        end
    end
end

"A failing DISK answer: FAIL or, as often, a reply other than 00."
failing_disk(rng) = rand(rng, Bool) ? [FAIL] : hex(rand(rng, 1:255), 2)

# ── Random tables ────────────────────────────────────────────────────────────────────────
"The kinds of request the sampler draws, and how often (in hundredths)."
const MEMORY_CASES = (back = 15, free = 35, fault_free = 20, fault_evict = 20, fault_none = 10)

"""
    memory, request, case = memory_state(rng)

A consistent random state of the memory manager's tables and a request on it. A few
processes are alive (1…8); each page of a live process is backed by block 00 (data, about
four in ten) or by a block 01…ff (code). Frames 0…7 are partly or wholly in use; a frame in
use holds a page of a live process, whose entry says `1 f`; a free frame holds stale owner,
page and block. Dead processes have empty page tables and stale backing. The case is
drawn once (MEMORY_CASES), and only the state is drawn again until it fits the case:

    :back         15%   BACK, any p, v, b b
    :free         35%   FREE, a live process (with 0…4 pages present), sometimes a dead one
    :fault_free   20%   FAULT on a page of a live process that is not present; a frame free
    :fault_evict  20%   all frames in use, some may be taken back
    :fault_none   10%   all frames in use, none may be taken back (FAULT fails)
"""
function memory_state(rng)
    x = rand(rng, 1:100)
    case = :back
    for (k, w) in pairs(MEMORY_CASES)
        x ≤ w && (case = k; break)
        x -= w
    end
    what = case == :back ? BACK : case == :free ? FREE : FAULT
    while true
        memory = machine_memory()
        mput!(a, v) = (memory[at(SPACE.memory, a)] = v)
        mget(a) = memory[at(SPACE.memory, a)]
        alive = sort!(shuffle(rng, 0:PIDS-1)[1:rand(rng, 1:PIDS)])
        zeros_share = rand(rng, (0.2, 0.4, 0.6, 0.9))
        for p in 0:PIDS-1, v in 0:PAGES-1
            b = p in alive ? (rand(rng) < zeros_share ? 0 : rand(rng, 1:255)) :
                (rand(rng) < 0.5 ? 0 : rand(rng, 0:255))          # stale
            mput!(mm_cell(BACKING, p, v), b)
        end
        for f in 0:FRAMES-1                                       # stale contents of free frames
            mput!(mm_cell(FRAME_TABLE, f, 0), rand(rng, 0:PIDS-1))
            mput!(mm_cell(FRAME_TABLE, f, 1), rand(rng, 0:PAGES-1))
            mput!(mm_cell(FRAME_TABLE, f, 2), rand(rng, 0:255))
        end
        memory[at(SPACE.cache, 0x000)] = rand(rng, 0:FRAMES-1)    # the last victim
        d = at(SPACE.disk, 16)                                    # the disk; block 00 stays zeros
        rand!(rng, view(memory, d:d+PAGE-17))

        pages = [(p, v) for p in alive for v in 0:PAGES-1]
        backed = [pv for pv in pages if mget(mm_cell(BACKING, pv...)) != 0]
        zero = [pv for pv in pages if mget(mm_cell(BACKING, pv...)) == 0]
        # which pages are present, and how many frames are in use
        if case in (:back, :free, :fault_free)
            used = case == :fault_free ? rand(rng, 0:FRAMES-1) : rand(rng, 0:FRAMES)
            used ≤ length(pages) - (case == :fault_free) || continue
            present_pages = shuffle(rng, pages)[1:used]
        elseif case == :fault_evict
            length(pages) ≥ FRAMES + 1 && !isempty(backed) || continue
            first_one = rand(rng, backed)
            present_pages = [first_one; shuffle(rng, setdiff(pages, [first_one]))[1:FRAMES-1]]
        else                                                      # :fault_none: none backed
            length(zero) ≥ FRAMES && length(pages) ≥ FRAMES + 1 || continue
            present_pages = shuffle(rng, zero)[1:FRAMES]
        end
        frames = shuffle(rng, 0:FRAMES-1)
        for (i, (p, v)) in enumerate(present_pages)
            f = frames[i]
            mput!(mm_cell(PAGE_TABLE, p, v), 0x10 | f)
            mput!(mm_cell(FRAME_TABLE, f, 0), p)
            mput!(mm_cell(FRAME_TABLE, f, 1), v)
            mput!(mm_cell(FRAME_TABLE, f, 2), mget(mm_cell(BACKING, p, v)))
            mput!(mm_cell(FRAME_TABLE, f, 3), 1)
        end

        if what == BACK
            request = [BACK; hex(rand(rng, 0:PIDS-1), 1); hex(rand(rng, 0:PAGES-1), 1); hex(rand(rng, 0:255), 2)]
        elseif what == FREE
            p = rand(rng) < 0.9 ? rand(rng, alive) : rand(rng, 0:PIDS-1)
            request = [FREE; hex(p, 1)]
        else
            absent = setdiff(pages, present_pages)
            isempty(absent) && continue
            request = [FAULT; hex.(rand(rng, absent), 1)...]
        end
        return memory, request, case
    end
end

"""
How often DISK fails in the sampler: of the FAULTs that reach it, 15 in 100 (about 6 in
100 of all samples). At 6 in 100 of those FAULTs (2.4 in 100 samples) the trained model
of 1 December got the failure path wrong 12 times of 47, copying p and v into the undoing
STORE 0 p v 0 0 wrongly.
"""
const DISK_FAILS = 0.15

"""
One training transcript: a state and request (memory_state), served by the reference with
the stub answering; FRAME and EVICT give a random legal frame one time in three, and DISK
fails (FAIL or a reply other than 00) with probability DISK_FAILS.
"""
function sample_memory(rng)
    memory, request, _ = memory_state(rng)
    disk = rand(rng) < DISK_FAILS ? failing_disk(rng) : nothing
    reference!(memory, :memory, request; post = memory_post(memory; rng, odd = 1/3, disk))
end

"A FRAME request as presented: each frame in use (1) or free (0), at least one free."
function sample_frame(rng)
    while true
        density = rand(rng, (0.3, 0.6, 0.85, 0.95))
        u = [Int(rand(rng) < density) for _ in 1:FRAMES]
        any(==(0), u) || continue
        return reference!(machine_memory(), :frame, [FRAME; u .+ 1])
    end
end

register!(Agent(:memory, :procedure, MEMORY_LIMIT, serve_memory, sample_memory))
register!(Agent(:frame, :decision, FRAME_LIMIT, serve_frame, sample_frame))
