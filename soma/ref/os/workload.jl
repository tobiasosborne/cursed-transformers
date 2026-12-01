# The boot image and user programs, included by ref/os/OS.jl.
# Run them with julia --startup-file=no test/os-system.jl or test/smoke.jl.

const CAT_NAME = 0x61
const CAT_BYTES = "soma\n"

# Each pair is an opcode and an argument. An instruction takes two bytes. A new
# line of addresses marks the start of a page if the program uses two pages.
const PROGRAMS = (
    # Program 0, init: spawn programs 1 to 4, then exit 00 with no output.
    ((OP_LDI, 1), (OP_SYS, 1), (OP_LDI, 2), (OP_SYS, 1),
     (OP_LDI, 3), (OP_SYS, 1), (OP_LDI, 4), (OP_SYS, 1),
     # 10 hex
     (OP_LDI, 0), (OP_SYS, 0)),

    # Program 1, cat: save the descriptor at 20 hex, read and print until EOF,
    # then close. Output "soma\n", exit 00 (ff on an open or close failure).
    ((OP_LDI, CAT_NAME), (OP_SYS, 2), (OP_JF, 0x1c), (OP_ST, 0x20),
     (OP_LD, 0x20), (OP_SYS, 3), (OP_JF, 0x12), (OP_SYS, 5),
     # 10 hex
     (OP_JMP, 0x08), (OP_LD, 0x20), (OP_SYS, 4), (OP_JF, 0x1c),
     (OP_LDI, 0), (OP_SYS, 0), (OP_LDI, 0xff), (OP_SYS, 0)),

    # Program 2, sum: put 10 and 32 hex in two zero-backed pages, add them,
    # print 'B' (42 hex), then recompute the sum for exit code 42 hex.
    ((OP_LDI, 0x10), (OP_ST, 0x20), (OP_LDI, 0x32), (OP_ST, 0x30),
     (OP_LD, 0x20), (OP_ADD, 0x30), (OP_SYS, 5), (OP_LD, 0x20),
     # 10 hex
     (OP_ADD, 0x30), (OP_SYS, 0)),

    # Program 3, yield: yield six times, then exit 00 with no output.
    ((OP_LDI, 6), (OP_SYS, 6), (OP_ADDI, 0xff), (OP_JNZ, 0x02), (OP_JMP, 0x10),
     (OP_LDI, 0), (OP_LDI, 0), (OP_LDI, 0),
     # 10 hex
     (OP_LDI, 0), (OP_SYS, 0)),

    # Program 4, hello: print "Hi\n" through PUT and exit 00.
    ((OP_LDI, Int('H')), (OP_SYS, 5), (OP_LDI, Int('i')), (OP_SYS, 5),
     (OP_LDI, 0x0a), (OP_SYS, 5), (OP_LDI, 0), (OP_SYS, 0)),
)

# Init's second code page is first touched while all eight frames are in use.
# The reference takes cat's first code page to load it. After init exits, cat
# jumps back to that first page and has to read it from disk again.
function boot_programs!(memory)
    block = 1                                      # block 00 stays all zeros
    for (row, program) in enumerate(PROGRAMS)
        image = UInt8[byte for instruction in program for byte in instruction]
        for (page, bytes) in enumerate(Iterators.partition(image, ROW_BYTES))
            entry = at(SPACE.loader, (row - 1) << 4 | (page - 1))
            dst = at(SPACE.disk, block * ROW_BYTES)
            memory[entry] = block
            copyto!(memory, dst, bytes, 1, length(bytes))
            block += 1
        end
    end
end

function boot_files!(memory)
    fs_address(table, row, field) = at(SPACE.filesystem, Reference.address(table, row, field))
    files = ((0x62, "hello"), (CAT_NAME, CAT_BYTES), (0x63, ""))
    for (i, (name, contents)) in enumerate(files)
        row = i - 1
        bytes = codeunits(contents)
        memory[fs_address(Reference.DIR, row, 0)] = name
        memory[fs_address(Reference.DIR, row, 1)] = Reference.INODES << 4 | row
        memory[fs_address(Reference.INODES, row, Reference.SIZE)] = length(bytes)
        if !isempty(bytes)
            memory[fs_address(Reference.INODES, row, 0)] = Reference.DATA << 4 | row
            copyto!(memory, fs_address(Reference.DATA, row, 0), bytes, 1, length(bytes))
        end
    end
end

"Write the program disk and the boot tables. The init request has yet to run."
function boot_image()
    memory = machine_memory()
    boot_programs!(memory)
    boot_files!(memory)
    memory[at(SPACE.scheduler, 0x000)] = 7
    memory
end
