# Check the report of a deliberate fault (test/fault.asm) against what it said to expect.
#
#     julia --startup-file=no test/fault.jl serial-output
#
# The machine writes "expect: vector vv error … rip … [cr2 …]" before faulting, and the
# handler (src/idt.asm) "fault: vector vv <name> error … rip … [cr2 …]".

text = read(ARGS[1], String)
lines = strip.(split(text, '\n'))
expect = findfirst(startswith("expect: "), lines)
report = findfirst(startswith("fault: "), lines)
if expect === nothing || report === nothing
    println("FAIL  ", ARGS[1], ": ", expect === nothing ? "no expectation" : "no fault report")
    exit(1)
end
wanted = split(lines[expect])[2:end]
said = split(lines[report])
got = [said[2:3]; said[5:end]]              # without the vector's name
ok = got == wanted
println(ok ? "ok    " : "FAIL  ", ARGS[1], ": ", lines[report], ok ? "" : "  (expected $(lines[expect]))")
exit(ok ? 0 : 1)
