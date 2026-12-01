# Small genes and a Julia trace covering the assembly runner's operations and faults.
# Run with make os-host-test, or julia --startup-file=no test/os-asm/fixtures.jl.

include("../../ref/os/OS.jl")
include("../../train/gene.jl")
using .OS, .PicoGPT
using .OS.Reference: OPEN, READ, LOAD, STORE, REPLY, FAIL, PAD
using LinearAlgebra

const DIR = joinpath(BUILD, "os-asm")
mkpath(DIR)
BLAS.set_num_threads(1)

digits(ds...) = collect(ds) .+ 1

function write_fixture_trace(path, system)
    byte(x) = string(x; base = 16, pad = 2)
    mktemp(dirname(path)) do tmp, io
        for r in system.trace
            t = r.transcript
            result = t.outcome isa Int ? byte(t.outcome) : string(t.outcome)
            println(io, "R ", r.depth, ' ', r.name, ' ', result, " | ", join(t.tokens, ' '))
        end
        for pid in 0:OS.PIDS-1
            p = OS.process_result(system, pid)
            println(io, "p ", pid, ' ', isnothing(p.code) ? "-" : byte(p.code), ' ',
                    isempty(p.output) ? "-" : bytes2hex(p.output))
        end
        memory = system.memory
        hash = foldl((h, v) -> (h ⊻ v) * 0x100000001b3, memory; init = 0xcbf29ce484222325)
        println(io, "memory ", string(hash; base = 16, pad = 16))
        for offset in 0:64:length(memory)-1
            println(io, "m ", string(offset; base = 16, pad = 4), ' ',
                    bytes2hex(view(memory, offset+1:offset+64)))
        end
        println(io, "end ", length(system.trace))
        close(io)
        mv(tmp, path; force = true)
    end
end

# These zero-block models embed the last token or its position as a unit vector.
# Each output row sums to zero, so layer normalization only scales the scores of
# the active column by a positive constant.
function fixture(name, rankings; by_token = false, vocab = VOCABULARY, dir = DIR)
    limit = OS.AGENTS[name].limit
    width = 2 * cld(length(rankings) + 1, 2)
    c = Config(vocab, width, 1, 0, limit - 1, 4)
    θ = zeros(nparams(c))
    p = PicoGPT.carve(θ, c)
    p.γf .= 1
    P = zeros(c.D, c.T)
    for (column, options) in pairs(rankings)
        if by_token
            p.E[column, column] = 1
        else
            P[column, column] = 1
        end
        for (i, token) in pairs(options)
            p.Wout[token, column] = length(options) - i + 1
        end
    end
    p.Wout[:, end] .= -vec(sum(p.Wout; dims = 2))
    open(joinpath(dir, "$name.gene"), "w") do io
        write(io, "SOMAGENE", Int64[c.V, c.D, c.H, c.F, c.L, c.T, length(θ)])
        write(io, θ, P)
    end
    function model(tokens, allowed = 1:vocab)
        column = by_token ? tokens[end] : length(tokens)
        scores = view(p.Wout, :, column)
        argmax(t -> (scores[t], -t), allowed)
    end
end

positions_for(name) = [Int[] for _ in 1:OS.AGENTS[name].limit-1]
function spell_after!(positions, length, tokens)
    for (i, t) in pairs(tokens)
        positions[length + i - 1] = [t]
    end
end

dispatch = positions_for(:dispatcher)
dispatch[2] = [PAD]                    # every legal token ties, lower token wins
sched = positions_for(:scheduler)
sched[10] = digits(9, 1)                # highest score is always illegal
sched[11] = digits(0, 5)
frame = positions_for(:frame)
frame[9] = digits(0, 1, 3)
cache = positions_for(:cache)
cache[10] = digits(0, 1, 3, 2)

process = positions_for(:process)
spell_after!(process, 2, [STORE; digits(0, 1, 0, 0, 1); SEND; EXEC; digits(1, 0)])
spell_after!(process, 14, [REPLY; digits(1, 2)])
loader = positions_for(:loader)
spell_after!(loader, 3, [SEND; BACK; digits(1, 0, 0xa, 0xb)])
spell_after!(loader, 11, [REPLY; digits(0xa, 1)])
memory = positions_for(:memory)
spell_after!(memory, 2, [SEND, SEND, DISK])          # FREE forbidden, FAULT bad SEND digits
spell_after!(memory, 5, [SEND, FRAME])
spell_after!(memory, 9, [SEND, EVICT])
spell_after!(memory, 13, [SEND; DISK; digits(0xa, 0xb, 3)])
spell_after!(memory, 19, [REPLY; digits(0xb, 2)])    # the nested driver returned FAIL
driver = positions_for(:driver)
spell_after!(driver, 3, [FAIL])                     # PUT
spell_after!(driver, 4, [COPY; digits(9, 0xa, 0xb, 8, 0, 3);
                        COPY; digits(9, 0xa, 0xb, 7, 0, 3)])
fs = [[LOAD] for _ in 1:24]
fs[LOAD] = digits(0xf)
fs[0xf + 1] = digits(0xe)
fs[0xe + 1] = digits(0xd)

models = Dict(
    :dispatcher => fixture(:dispatcher, dispatch),
    :scheduler => fixture(:scheduler, sched),
    :frame => fixture(:frame, frame),
    :cache => fixture(:cache, cache),
    :process => fixture(:process, process),
    :loader => fixture(:loader, loader),
    :memory => fixture(:memory, memory),
    :driver => fixture(:driver, driver),
    :filesystem => fixture(:filesystem, fs; by_token = true, vocab = 24))

start = machine_memory()
start[at(SPACE.scheduler, 0)] = 0xff
start[at(SPACE.cache, 0)] = 0xfe
start[at(SPACE.filesystem, 0xfed)] = 0xab
for (f, used, block) in ((0, 0x11, 0x42), (1, 1, 0), (2, 1, 0x21), (3, 0, 0x37))
    start[at(SPACE.memory, 0x203 + 16f)] = used
    start[at(SPACE.memory, 0x202 + 16f)] = block
end
for offset in 0:15
    start[at(SPACE.disk, 0xab0 + offset)] = 0x70 + offset
end

requests = [[TRAP; digits(8)], [PICK], [SPAWN; digits(0)], [PICK], [FRAME], [EVICT],
            [EXIT; digits(1, 0, 0)], [FREE; digits(1)], [FAULT; digits(1, 0)],
            [PUT; digits(3, 1)], [OPEN; digits(1, 0, 0)], [READ; digits(1, 0)]]
write(joinpath(DIR, "runner.img"), start)
open(joinpath(DIR, "runner.requests"), "w") do io
    for r in requests
        write(io, UInt32.(r .- 1), zeros(UInt32, 5 - length(r)))
    end
end

system = OS.System(; memory = start, models, shadow = false)
for request in requests
    OS.serve_request!(system, request)
end
@assert [r.transcript.outcome for r in system.trace] ==
    [OPEN, :fail, 0x12, 0xa1, 0xb2, 3, 2, :forbidden, 0x15, 3, 2,
     :malformed, :forbidden, :malformed, :fail, :overrun, :overrun]
@assert system.memory[at(SPACE.frames, 0x30):at(SPACE.frames, 0x3f)] == collect(0x70:0x7f)

write_fixture_trace(joinpath(DIR, "runner.trace"), system)

# A process already present at boot exercises the processor independently of training.
# SPAWN fails, then the scheduler picks the resident process. A final missing data
# page makes FAULT report a malformed request and the kernel sends EXIT ff.
kernel_dir = joinpath(DIR, "kernel")
mkpath(kernel_dir)
for name in (:scheduler, :memory, :cache, :filesystem, :loader, :frame)
    cp(joinpath(DIR, "$name.gene"), joinpath(kernel_dir, "$name.gene"); force = true)
end
kernel_models = copy(models)
kernel_dispatch = [[OPEN] for _ in 1:VOCABULARY]
for (i, service) in pairs(OS.DISPATCH)
    kernel_dispatch[i] = [service]
end
kernel_models[:dispatcher] = fixture(:dispatcher, kernel_dispatch; by_token = true, dir = kernel_dir)
kernel_process = positions_for(:process)
spell_after!(kernel_process, 2, [FAIL])
spell_after!(kernel_process, 4, [STORE; digits(0, 1, 0, 0, 2); STORE; digits(0, 1, 2, 15, 15);
                                REPLY; digits(0, 0)])
kernel_models[:process] = fixture(:process, kernel_process; dir = kernel_dir)
kernel_driver = positions_for(:driver)
spell_after!(kernel_driver, 3, [STORE; digits(0, 0, 0, 4, 2); STORE; digits(0, 0, 1, 0, 1);
                               REPLY; digits(0xb, 0xc)])
kernel_models[:driver] = fixture(:driver, kernel_driver; dir = kernel_dir)

image = machine_memory()
image[at(SPACE.process, 0x010)] = 1
for v in 0:2
    image[at(SPACE.memory, 0x010 + v)] = 0x10 + v
end
program = UInt8[
    OS.OP_LDI, 0xfc, OS.OP_ADDI, 6, OS.OP_ST, 0x20, OS.OP_LD, 0x20,
    OS.OP_ADD, 0x20, OS.OP_JNZ, 0x0e, 0xff, 0xff, OS.OP_SYS, 4,
    OS.OP_JF, 0x14, 0xff, 0xff, OS.OP_SYS, 5, OS.OP_JF, 0xff,
    OS.OP_JMP, 0x1c, 0xff, 0xff, OS.OP_SYS, 6, OS.OP_ST, 0x30,
]
image[at(SPACE.frames, 0):at(SPACE.frames, length(program) - 1)] = program
system = OS.System(; memory = image, models = kernel_models, shadow = false)
@assert OS.run_system!(system) == :finished
@assert system.timer_traps == 2
@assert OS.process_result(system, 1) == (; state = 0x02, output = UInt8[0x42], code = 0xff)
@assert system.memory[at(SPACE.frames, 0x20)] == 2
@assert system.memory[at(SPACE.driver, 1)] == 0
write(joinpath(kernel_dir, "boot.img"), image)
write_fixture_trace(joinpath(kernel_dir, "trace"), system)
