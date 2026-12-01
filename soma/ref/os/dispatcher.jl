# The dispatcher of the operating system: which service a trap goes to.
#
# Included by ref/os/OS.jl. A decision (ref/os/README.md, "Dispatcher"): the request is
# `TRAP c`, the fixed layer's trap code c (0…8), and the dispatcher writes one token, a
# service, chosen among TRAP_SERVICES (EXIT SPAWN OPEN READ CLOSE PUT PICK FAULT). It owns
# space 0, which holds nothing: the rule is the table below and nothing else.
#
#     TRAP 3   READ                                     (a read syscall goes to the filesystem)
#
# The longest transcript is TRAP c and the service: 3 tokens. Trained with
#     julia --startup-file=no -t 4 train/agent.jl agent=dispatcher D=16 L=1 H=2 steps=200 batch=64
# Tested in test/os-small.jl.

"The service for each trap code 0…8: exit spawn open read close put yield fault timer."
const DISPATCH = [EXIT, SPAWN, OPEN, READ, CLOSE, PUT, PICK, FAULT, PICK]
const DISPATCHER_LIMIT = 3                       # TRAP c service

"The reference: the table. A code the table has no entry for (9…f) is never sent."
function serve_dispatcher(s::Scribe)
    c = digit(s.tokens[2])
    c < length(DISPATCH) || throw(ArgumentError("no trap has code $c"))
    service = DISPATCH[c + 1]
    emit!(s, :decide => service)
    service
end

"A trap of every code, equally often: the nine codes the fixed layer sends."
sample_dispatcher(rng) = reference!(machine_memory(), :dispatcher, [TRAP, rand(rng, 0:8) + 1])

register!(Agent(:dispatcher, :decision, DISPATCHER_LIMIT, serve_dispatcher, sample_dispatcher))
