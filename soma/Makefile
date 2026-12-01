# soma: transformers on bare metal.
#
#   make run          boot the specimen in QEMU and let it speak
#   make test         compare the assembly's logits with PicoGPT's, as a Linux process and booted
#   make genes        train the specimen from scratch (Julia)
#   make runner-test  the filesystem agent serves workloads through the runner, as a Linux
#                     process (N_host requests) and booted (N_boot); compared token for token
#                     with the Julia model
#   make fault-test   deliberate faults, each reported by the interrupt table

#
# Where /dev/kvm is missing, `make ACCEL= run` boots under software emulation instead.

JULIA = julia --startup-file=no
ACCEL = -accel kvm -cpu host
MACHINE = qemu-system-x86_64 $(ACCEL) -m 256 -display none -serial stdio \
        -no-reboot -device isa-debug-exit,iobase=0xf4,iosize=4
QEMU  = timeout 60 $(MACHINE)
# The exit device makes QEMU leave with status 1 when the machine powers itself off, and
# with 3 when a fault handler (src/idt.asm) powers it off.
BOOT  = sh -c '"$$@"; test $$? -eq 1' boot $(QEMU)
FAULT = sh -c '"$$@"; test $$? -eq 3' fault $(QEMU)

ENGINE = src/exp.asm src/gpt.asm
FIXED  = src/boot.asm src/serial.asm src/idt.asm src/sample.asm $(ENGINE)
MODELS = specimen random

run: build/soma.bin
	@$(BOOT) -kernel $<

genes: build/genes
build/genes: train/specimen.jl train/gene.jl
	@mkdir -p build
	$(JULIA) -t auto train/specimen.jl
	@touch $@

build/soma.bin: $(FIXED) src/speak.asm build/genes
	@mkdir -p build
	nasm -f bin -DMAIN='"src/speak.asm"' -DGENE='"build/specimen.gene"' \
	    -DABC='"build/specimen.abc"' -o $@ src/boot.asm

# The same forward pass, tested twice: as a Linux process, and booted with no system.
build/host-%: test/host.asm $(ENGINE) build/genes
	nasm -f elf64 -DGENE='"build/$*.gene"' -DCASES='"build/$*.cases"' -o $@.o $<
	ld -o $@ $@.o

build/dump-%.bin: test/dump.asm $(FIXED) build/genes
	nasm -f bin -DMAIN='"test/dump.asm"' -DGENE='"build/$*.gene"' \
	    -DCASES='"build/$*.cases"' -o $@ src/boot.asm

test: $(MODELS:%=build/host-%) $(MODELS:%=build/dump-%.bin)
	@for m in $(MODELS); do \
	    ./build/host-$$m > build/$$m.host && \
	    $(JULIA) test/compare.jl build/$$m.logits build/$$m.host && \
	    $(BOOT) -kernel build/dump-$$m.bin > build/$$m.booted && \
	    $(JULIA) test/compare.jl build/$$m.logits build/$$m.booted || exit 1; \
	done

# The runner. The agent is a trained filesystem gene (train/filesystem.jl); test/workload.jl
# makes its workload and what the Julia model does with it. Two more workloads use models
# made by hand to fault (test/adversary.jl), so that the runner's overrun and malformed
# paths are compared too. Booted under software emulation a request of the trained agent
# takes about 2.4 s, so the booted test serves fewer requests and has its own timeout.
FS_GENE    = build/m1/fs-D64-L3-H4-s1.gene
SEED       = 2026
GENE_host  = $(FS_GENE)
N_host     = 256
GENE_boot  = $(FS_GENE)
N_boot     = 64
GENE_loop  = build/runner/loop.gene
N_loop     = 32
GENE_bad   = build/runner/bad.gene
N_bad      = 32
HOST_RUNS  = host loop bad
BOOT_RUNS  = boot loop bad
BOOT_SLOW  = sh -c '"$$@"; test $$? -eq 1' boot timeout 900 $(MACHINE)
RUNNER     = src/runner.asm src/serve.asm

.SECONDEXPANSION:
.SECONDARY:

# The agent's gene, trained only when it is missing (about 25 minutes on 16 threads).
$(FS_GENE):
	$(JULIA) -t 16 train/filesystem.jl D=64 L=3 H=4 seed=1 steps=6000

build/runner/loop.gene build/runner/bad.gene &: test/adversary.jl train/gene.jl
	$(JULIA) test/adversary.jl build/runner

build/runner/%.work build/runner/%.expect: test/workload.jl $$(GENE_$$*)
	@mkdir -p build/runner
	$(JULIA) -t 4 test/workload.jl $(GENE_$*) $(N_$*) build/runner/$* $(SEED)

build/runner/%.elf: test/runner-host.asm $(RUNNER) $(ENGINE) build/runner/%.work
	nasm -f elf64 -DHOST -DGENE='"$(GENE_$*)"' -DWORK='"build/runner/$*.work"' -o $@.o $<
	ld -o $@ $@.o

build/runner/%.bin: $(FIXED) $(RUNNER) build/runner/%.work
	nasm -f bin -DMAIN='"src/serve.asm"' -DGENE='"$(GENE_$*)"' \
	    -DWORK='"build/runner/$*.work"' -o $@ src/boot.asm

runner-test: $(HOST_RUNS:%=build/runner/%.elf) $(HOST_RUNS:%=build/runner/%.expect) \
             $(BOOT_RUNS:%=build/runner/%.bin) $(BOOT_RUNS:%=build/runner/%.expect)
	@for w in $(HOST_RUNS); do \
	    ./build/runner/$$w.elf > build/runner/$$w.host && \
	    $(JULIA) test/transcripts.jl build/runner/$$w.expect build/runner/$$w.host || exit 1; \
	done
	@for w in $(BOOT_RUNS); do \
	    $(BOOT_SLOW) -kernel build/runner/$$w.bin > build/runner/$$w.booted && \
	    $(JULIA) test/transcripts.jl build/runner/$$w.expect build/runner/$$w.booted || exit 1; \
	done

serve: build/runner/boot.bin
	@$(BOOT_SLOW) -kernel $<

# The interrupt table: four deliberate faults (test/fault.asm), each must be reported.
FAULTS = 0 1 2 3
build/fault-%.bin: test/fault.asm $(FIXED)
	@mkdir -p build
	nasm -f bin -DMAIN='"test/fault.asm"' -DFAULT=$* -o $@ src/boot.asm

fault-test: $(FAULTS:%=build/fault-%.bin)
	@for f in $(FAULTS); do \
	    $(FAULT) -kernel build/fault-$$f.bin > build/fault-$$f.out || \
	        { echo "FAIL  fault $$f: QEMU did not leave with status 3"; cat build/fault-$$f.out; exit 1; }; \
	    $(JULIA) test/fault.jl build/fault-$$f.out || exit 1; \
	done

clean:
	rm -rf build

# The operating system of many agents (ref/os/): its targets live in os.mk.
-include os.mk

.PHONY: run genes test runner-test serve fault-test clean
