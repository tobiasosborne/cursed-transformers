# The driver of the operating system: the console and the disk.
#
# Included by ref/os/OS.jl. A procedure (ref/os/README.md, "Driver"), space 6. Row 0 of
# table 0 is the console: field 0 the data byte, field 1 the doorbell. When 01 is stored in
# the doorbell, the console (the fixed layer, through run!'s `stored`) writes the data byte
# as the current process's output and sets the doorbell back to 00.
#
#     PUT c c      STORE 0 0 0 c c   STORE 0 0 1 0 1   REPLY 0 0
#     DISK b b f   COPY 9 b b 8 0 f   REPLY 0 0          (block b b into frame f)
#
# The driver is the only agent allowed a COPY, and only from the disk (space 9) to the
# frames (space 8). Every digit is a constant or copied from the request: no comparison.
#
# The longest transcript is a PUT: 3 + 6 + 6 + 3 = 18 tokens (a DISK has 4 + 7 + 3 = 14).
# Trained with
#     julia --startup-file=no -t 4 train/agent.jl agent=driver D=32 L=2 H=4 steps=600 batch=64
# Tested in test/os-small.jl.

const DRIVER_LIMIT = 18                          # PUT c c, two STOREs, REPLY
const CONSOLE_DATA, CONSOLE_DOORBELL = 0x000, 0x001

"The reference: PUT writes the byte and rings the doorbell; DISK copies the block to the frame."
function serve_driver(s::Scribe)
    what, d = s.tokens[1], digit.(s.tokens[2:end])
    if what == PUT
        store!(s, CONSOLE_DATA, d[1] << 4 | d[2], (:const, :const, :const))
        store!(s, CONSOLE_DOORBELL, 0x01, (:const, :const, :const), (:const, :const))
    elseif what == DISK
        copy!(s, SPACE.disk << 8 | d[1] << 4 | d[2], SPACE.frames << 8 | d[3],
              (:const, :copy, :copy, :const, :const, :copy))
    else
        throw(ArgumentError("the driver does not serve $(WORDS[what])"))
    end
    reply!(s, 0x00, (:const, :const))
end

"""
A PUT of any byte or a DISK of any block (00…ff, so block 00 of zeros too) into any frame
0…7, equally often, on a disk of random bytes. The console's byte and doorbell start as
they are left between requests: the byte of the last PUT, the doorbell back at 00.
"""
function sample_driver(rng)
    memory = machine_memory()
    memory[at(SPACE.driver, CONSOLE_DATA)] = rand(rng, UInt8)
    disk = at(SPACE.disk, 0)
    memory[disk+16:disk+PAGE-1] = rand(rng, UInt8, PAGE - 16)    # block 00 stays zeros
    request = rand(rng, Bool) ? [PUT; hex(rand(rng, 0:255), 2)] :
                                [DISK; hex(rand(rng, 0:255), 2); rand(rng, 0:7) + 1]
    reference!(memory, :driver, request)
end

register!(Agent(:driver, :procedure, DRIVER_LIMIT, serve_driver, sample_driver))
