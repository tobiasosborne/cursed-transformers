# The boot image and user programs, included by ref/os/OS.jl.
# Run them with julia --startup-file=no test/os-system.jl or test/smoke.jl.

const CAT_NAME = 0x61
const CAT_BYTES = "soma\n"

# Each pair is an opcode and an argument. An instruction takes two bytes. A new
# line of addresses marks the start of a page if the program uses two pages.
# Program 0, init: spawn four programs, then exit 00 with no output.
init_program(order) = ((op for program in order for op in ((OP_LDI, program), (OP_SYS, 1)))...,
                       (OP_LDI, 0), (OP_SYS, 0))

# Program 1, cat: save the descriptor at 20 hex, read and print until EOF,
# then close. Exit 00 (ff on an open or close failure).
cat_program(name) =
    ((OP_LDI, name), (OP_SYS, 2), (OP_JF, 0x1c), (OP_ST, 0x20),
     (OP_LD, 0x20), (OP_SYS, 3), (OP_JF, 0x12), (OP_SYS, 5),
     # 10 hex
     (OP_JMP, 0x08), (OP_LD, 0x20), (OP_SYS, 4), (OP_JF, 0x1c),
     (OP_LDI, 0), (OP_SYS, 0), (OP_LDI, 0xff), (OP_SYS, 0))

# Program 2, sum: put two bytes in zero-backed pages, add and print them,
# then recompute the sum for the exit code.
sum_program(a, b) =
    ((OP_LDI, a), (OP_ST, 0x20), (OP_LDI, b), (OP_ST, 0x30),
     (OP_LD, 0x20), (OP_ADD, 0x30), (OP_SYS, 5), (OP_LD, 0x20),
     # 10 hex
     (OP_ADD, 0x30), (OP_SYS, 0))

# Program 3, yield: yield a counted number of times, then exit 00 with no output.
yield_program(n) =
    ((OP_LDI, n), (OP_SYS, 6), (OP_ADDI, 0xff), (OP_JNZ, 0x02), (OP_JMP, 0x10),
     (OP_LDI, 0), (OP_LDI, 0), (OP_LDI, 0),
     # 10 hex
     (OP_LDI, 0), (OP_SYS, 0))

# Program 4, hello: print "Hi\n" through PUT and exit 00.
const HELLO_PROGRAM =
    ((OP_LDI, Int('H')), (OP_SYS, 5), (OP_LDI, Int('i')), (OP_SYS, 5),
     (OP_LDI, 0x0a), (OP_SYS, 5), (OP_LDI, 0), (OP_SYS, 0))

# Init's second code page is first touched while all eight frames are in use.
# The reference takes cat's first code page to load it. After init exits, cat
# jumps back to that first page and has to read it from disk again.
function boot_programs!(memory, programs, blocks)
    next = 1
    for (row, program) in enumerate(programs)
        image = UInt8[byte for instruction in program for byte in instruction]
        for (page, bytes) in enumerate(Iterators.partition(image, ROW_BYTES))
            block = blocks[next]                   # block 00 stays all zeros
            entry = at(SPACE.loader, (row - 1) << 4 | (page - 1))
            dst = at(SPACE.disk, block * ROW_BYTES)
            memory[entry] = block
            copyto!(memory, dst, bytes, 1, length(bytes))
            next += 1
        end
    end
end

function boot_files!(memory, files, slots, inodes, blocks)
    fs_address(table, row, field) = at(SPACE.filesystem, Reference.address(table, row, field))
    next = 1
    for (i, (name, contents)) in enumerate(files)
        slot, inode = slots[i], inodes[i]
        bytes = codeunits(contents)
        memory[fs_address(Reference.DIR, slot, 0)] = name
        memory[fs_address(Reference.DIR, slot, 1)] = Reference.INODES << 4 | inode
        memory[fs_address(Reference.INODES, inode, Reference.SIZE)] = length(bytes)
        for (page, chunk) in enumerate(Iterators.partition(bytes, ROW_BYTES))
            block = blocks[next]
            memory[fs_address(Reference.INODES, inode, page - 1)] = Reference.DATA << 4 | block
            copyto!(memory, fs_address(Reference.DATA, block, 0), chunk, 1, length(chunk))
            next += 1
        end
    end
end

"""
    workload(seed)

The boot image and expected results by pid before running either system.
Seed 0 is the canonical workload. Other seeds shuffle the spawn order and
the program and file layouts, and vary the cat file, sum operands and yields.
"""
function workload(seed::Integer)
    if seed == 0
        order, yields, a, b = 1:4, 6, 0x10, 0x32
        files = ((0x62, "hello"), (CAT_NAME, CAT_BYTES), (0x63, ""))
        disk, slots, inodes, blocks = 1:255, 0:7, 0:15, 0:15
    else
        rng = Xoshiro(seed)
        order, yields = shuffle(rng, 1:4), rand(rng, 1:12)
        a, b = rand(rng, 0:255), rand(rng, 0:255)
        names = shuffle(rng, 1:255)
        sizes = (0, 2, 4, 7, 10, 15, 16, 19)
        contents = String(rand(rng, UInt8(' '):UInt8('~'), sizes[mod1(seed, length(sizes))]))
        files = ((names[1], "hello"), (names[2], contents), (names[3], ""))
        disk = shuffle(rng, 1:255)
        slots, inodes, blocks = shuffle(rng, 0:7), shuffle(rng, 0:15), shuffle(rng, 0:15)
    end
    name, contents = files[2]
    programs = (init_program(order), cat_program(name), sum_program(a, b),
                yield_program(yields), HELLO_PROGRAM)
    memory = machine_memory()
    boot_programs!(memory, programs, disk)
    boot_files!(memory, files, slots, inodes, blocks)
    memory[at(SPACE.scheduler, 0x000)] = 7

    sum_byte = (Int(a) + Int(b)) & 255
    results = ((collect(codeunits(contents)), 0), (UInt8[sum_byte], sum_byte),
               (UInt8[], 0), (UInt8['H', 'i', '\n'], 0))
    expected = [(UInt8[], 0); [results[g] for g in order]]
    (; image = memory, expected, yields)
end

boot_image() = workload(0).image
