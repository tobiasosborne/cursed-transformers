# The filesystem agent in the operating system: version 0 (ref/fs.jl), unchanged.
#
# Included by ref/os/OS.jl. Its tables are its own space (5), laid out exactly as in
# version 0; the reference copies the space out, lets Reference.anatomy! serve the request,
# and copies it back. Process numbers 0…7 of the system are its pids. It sends nothing.

function serve_filesystem(s::Scribe)
    base = at(SPACE.filesystem, 0)
    space = s.memory[base:base+PAGE-1]
    tr, roles = Reference.anatomy!(space, s.tokens)
    s.memory[base:base+PAGE-1] = space
    n = length(s.tokens)
    append!(s.tokens, tr.tokens[n+1:end])
    append!(s.emitted, tr.emitted[n+1:end])
    append!(s.roles, roles[n+1:end])
    tr.outcome
end

function sample_filesystem(rng)
    space, world = Reference.mkfs(rng)
    Reference.anatomy!(space, Reference.request(rng, world))
end

register!(Agent(:filesystem, :procedure, Reference.LIMIT, serve_filesystem, sample_filesystem))
