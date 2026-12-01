# The filesystem agent, as ordinary code.
#
# Version 0 only looks things up: open, read (one byte) and close. Nothing is created or
# allocated except a descriptor.
#
# Its tables. The first digit of an address names the table, the second the row, the third
# the field, so every table has sixteen rows of sixteen bytes:
#
#     0  directory     row: slot           field 0: name (00 = empty)   field 1: → inode
#     1  inodes        row: inode          fields 0…e: → block k of the file   field f: size
#     2  files         row: process        field fd: → inode (00 = closed)
#     3  offsets       row: process        field fd: the position in the file
#     4  data          row: block          field j: byte j of the block
#
# A pointer (→) is the first two digits of an address, kept in one byte: 13 points at
# inode 3, 4a at block a. Following a pointer is writing its two digits and then a field.
# An offset's two digits are the block's index in the file and the byte's index in the
# block. So every address an operation needs is copied, digit by digit, from the request
# or from an earlier answer: there is no address arithmetic in this layout. The arithmetic
# left over is counting (the next slot, the next descriptor, offset + 1) and comparing
# (a name with the name wanted, an offset with the size).

const DIR, INODES, FILES, OFFSETS, DATA = 0, 1, 2, 3, 4
const SLOTS = 8             # directory slots 0…7 are searched
const FDS = 4               # each process has descriptors 0…3
const BLOCKS = 16           # data blocks, of sixteen bytes
const SIZE = 15             # the field of an inode that holds the file's size in bytes

address(table, row, field) = table << 8 | row << 4 | field
follow(pointer, field) = Int(pointer) << 4 | field

# The reference agent writes its transcript through a scribe, which does what the machine
# would have done. The scribe also names the role of every token the agent writes, so that
# a model's errors can be sorted by the kind of work the token needed:
#
#     :op       an operation the procedure's path fixes (no choice is being made)
#     :const    a digit the procedure fixes (a table, a field, a stored zero)
#     :copy     a digit copied from the request or from an earlier answer
#     :count    a digit one more than an earlier one (the next slot or descriptor, offset + 1)
#     :carry    the high digit of offset + 1 when the low digit carries
#     :decide   the first token that depends on a comparison just made: where the path taken
#               and the path not taken first differ (an operation, or the next slot's digit)
#
# The machine's tokens and the request have the role :machine.
struct Scribe
    memory::Vector{UInt8}
    tokens::Vector{Int}
    emitted::BitVector
    roles::Vector{Symbol}
    other::Vector{Int}          # the path not taken at the last comparison, until it parts
end
Scribe(memory, request) = Scribe(memory, collect(Int, request), falses(length(request)),
                                 fill(:machine, length(request)), Int[])

# After a comparison: `other` is how the path not taken would have begun.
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

roled(roles, v) = (roles[k] => t for (k, t) in enumerate(hex(v, length(roles))))

function load!(s::Scribe, a, roles = (:const, :copy, :copy))
    v = s.memory[a + 1]
    emit!(s, :op => LOAD, roled(roles, a)...)
    append!(s.tokens, hex(v, 2))
    append!(s.emitted, (false, false))
    append!(s.roles, (:machine, :machine))
    Int(v)
end

function store!(s::Scribe, a, v, roles = (:const, :copy, :copy), values = (:copy, :copy))
    emit!(s, :op => STORE, roled(roles, a)..., roled(values, v)...)
    s.memory[a + 1] = v & 0xff                     # two digits, as the machine stores them
end

reply!(s::Scribe, v, roles = (:copy, :copy)) = (emit!(s, :op => REPLY, roled(roles, v)...); Int(v))
fail!(s::Scribe) = (emit!(s, :op => FAIL); :fail)

# OPEN pid name → the descriptor. Names are 01…ff.
# The longest transcript there is: the file in the last slot, the last descriptor free.
#     4 + 8·6 + 6 + 4·6 + 6 + 6 + 3 = 97 tokens = LIMIT
function open!(s::Scribe, pid, name)
    for slot in 0:SLOTS-1
        found = load!(s, address(DIR, slot, 0), (:const, slot == 0 ? :const : :count, :const)) == name
        # the path not taken: on a match, the next slot (or FAIL after the last); else this
        # slot's inode pointer
        found ? branch!(s, (slot == SLOTS - 1 ? (FAIL,) : (LOAD, hex(DIR, 1)..., hex(slot + 1, 1)...))...) :
                branch!(s, LOAD, hex(DIR, 1)..., hex(slot, 1)..., hex(1, 1)...)
        found || continue
        inode = load!(s, address(DIR, slot, 1), (:const, :copy, :const))
        for fd in 0:FDS-1
            free = load!(s, address(FILES, pid, fd), (:const, :copy, fd == 0 ? :const : :count)) == 0
            free ? branch!(s, fd == FDS - 1 ? FAIL : LOAD) : branch!(s, STORE)
            free || continue
            store!(s, address(FILES, pid, fd), inode)
            store!(s, address(OFFSETS, pid, fd), 0, (:const, :copy, :copy), (:const, :const))
            return reply!(s, fd, (:const, :copy))
        end
        return fail!(s)                             # no descriptor free
    end
    fail!(s)                                        # no such file
end

# READ pid fd → the byte at the descriptor's position, which moves on by one.
function read!(s::Scribe, pid, fd)
    inode = load!(s, address(FILES, pid, fd))
    branch!(s, inode == 0 ? LOAD : FAIL)
    inode == 0 && return fail!(s)                   # not open
    offset = load!(s, address(OFFSETS, pid, fd))
    len = load!(s, follow(inode, SIZE), (:copy, :copy, :const))
    branch!(s, offset == len ? LOAD : FAIL)
    offset == len && return fail!(s)               # the end of the file
    block = load!(s, follow(inode, offset >> 4))
    byte = load!(s, follow(block, offset & 15))
    store!(s, address(OFFSETS, pid, fd), offset + 1, (:const, :copy, :copy),
           (offset & 15 == 15 ? :carry : :copy, :count))
    reply!(s, byte)
end

# CLOSE pid fd → 00.
function close!(s::Scribe, pid, fd)
    held = load!(s, address(FILES, pid, fd)) != 0
    branch!(s, held ? FAIL : STORE)
    held || return fail!(s)                         # not open
    store!(s, address(FILES, pid, fd), 0, (:const, :copy, :copy), (:const, :const))
    reply!(s, 0, (:const, :const))
end

"""
    serve!(memory, request) -> Transcript

The reference filesystem serves one request (as tokens) on `memory`.
"""
serve!(memory::Vector{UInt8}, request) = first(anatomy!(memory, request))

"""
    transcript, roles = anatomy!(memory, request)

As `serve!`, and the role of every token (see the scribe).
"""
function anatomy!(memory::Vector{UInt8}, request)
    s = Scribe(memory, request)
    what, args = request[1], request[2:end] .- 1
    outcome = what == OPEN  ? open!(s, args[1], args[2] << 4 | args[3]) :
              what == READ  ? read!(s, args[1], args[2]) :
              what == CLOSE ? close!(s, args[1], args[2]) :
              throw(ArgumentError("not a request: $(WORDS[what])"))
    Transcript(s.tokens, s.emitted, outcome), s.roles
end

"""
    World(files, open)

What a filesystem means, with no layout: `files` maps a name to its bytes, and `open` maps
(process, descriptor) to (name, offset). `serve!(world, request)` gives the outcome the
request must have, and is what the reference itself is tested against.
"""
struct World
    files::Dict{Int, Vector{UInt8}}
    open::Dict{Tuple{Int, Int}, Tuple{Int, Int}}
end
World() = World(Dict{Int, Vector{UInt8}}(), Dict{Tuple{Int, Int}, Tuple{Int, Int}}())

function serve!(w::World, request)
    what, args = request[1], request[2:end] .- 1
    if what == OPEN
        pid, name = args[1], args[2] << 4 | args[3]
        haskey(w.files, name) || return :fail
        fd = findfirst(fd -> !haskey(w.open, (pid, fd)), 0:FDS-1)
        fd === nothing && return :fail
        w.open[(pid, fd - 1)] = (name, 0)
        return fd - 1
    end
    key = (args[1], args[2])
    haskey(w.open, key) || return :fail
    if what == READ
        name, offset = w.open[key]
        offset == length(w.files[name]) && return :fail
        w.open[key] = (name, offset + 1)
        Int(w.files[name][offset + 1])
    else
        delete!(w.open, key)
        0
    end
end

"""
    memory, world = mkfs(rng)

A random filesystem, as bytes and as what they mean: up to six files in random slots and
inodes, their blocks scattered over the data table, and every process with some
descriptors already open at random offsets. Cells the reference never reads (the offset
of a closed descriptor, the pointer of an empty slot) hold stale bytes.
"""
function mkfs(rng = Random.default_rng())
    memory = zeros(UInt8, MEMORY)
    world = World()
    put!(a, v) = (memory[a + 1] = v)

    n = rand(rng, 0:6)
    slots = shuffle(rng, 0:SLOTS-1)
    inodes = shuffle(rng, 0:15)[1:n]
    names = shuffle(rng, 1:255)[1:n]
    free = shuffle(rng, 0:BLOCKS-1)
    largest = rand(rng, (2, 4, 15))                 # mostly small files, sometimes a long one
    for i in 1:n
        blocks = rand(rng, 0:min(length(free), largest))
        size = blocks == 0 ? 0 : rand(rng, 16 * (blocks - 1) + 1 : 16 * blocks)
        bytes = rand(rng, UInt8, size)
        put!(address(DIR, slots[i], 0), names[i])
        put!(address(DIR, slots[i], 1), INODES << 4 | inodes[i])
        put!(address(INODES, inodes[i], SIZE), size)
        for k in 0:blocks-1
            b = pop!(free)
            put!(address(INODES, inodes[i], k), DATA << 4 | b)
            for j in 0:15
                16k + j < size && put!(address(DATA, b, j), bytes[16k + j + 1])
            end
        end
        world.files[names[i]] = bytes
    end
    for slot in slots[n+1:end]
        put!(address(DIR, slot, 1), rand(rng, UInt8))               # stale
    end

    for pid in 0:15
        busy = rand(rng)                            # how many descriptors this process holds
        for fd in 0:FDS-1
            if n > 0 && rand(rng) < busy
                i = rand(rng, 1:n)
                size = length(world.files[names[i]])
                offset = rand(rng) < 0.2 ? size : rand(rng, 0:size)
                put!(address(FILES, pid, fd), INODES << 4 | inodes[i])
                put!(address(OFFSETS, pid, fd), offset)
                world.open[(pid, fd)] = (names[i], offset)
            else
                put!(address(OFFSETS, pid, fd), rand(rng, UInt8))   # stale
            end
        end
    end
    memory, world
end
