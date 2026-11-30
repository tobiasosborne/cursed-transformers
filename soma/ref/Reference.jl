"""
    Reference

The operating system written the ordinary way, on the host: the machine an agent lives in,
and each agent as plain code. The reference is what a transformer is trained to imitate,
and the shadow its work is compared with.

    machine.jl    tokens, memory, and the loop that carries out what an agent emits
    fs.jl         the filesystem agent: its tables, and open, read and close as procedures
    traces.jl     random filesystems and requests, and their transcripts as training batches
"""
module Reference

using Random

include("machine.jl")
include("fs.jl")
include("traces.jl")

export OPEN, READ, CLOSE, LOAD, STORE, REPLY, FAIL, PAD, VOCABULARY, WORDS, MEMORY, LIMIT,
       Transcript, hex, spell, run!, replay,
       DIR, INODES, FILES, OFFSETS, DATA, SLOTS, FDS, BLOCKS, SIZE, address,
       World, serve!, anatomy!, mkfs, request, sample, batch, Pool

end
