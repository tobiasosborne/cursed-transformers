# The many-agent system. make os-host-test checks the runner against small Julia
# cases. make os-kernel-test and make os-kernel-boot-test exercise the processor
# with a small boot image. make os-smoke-host-test and make os-boot-test compare
# the trained run. Run julia --startup-file=no -t 4 test/smoke.jl to prepare it.

OS_DIR = build/os-asm
OS_AGENTS = dispatcher scheduler process memory frame cache driver loader
OS_ASM = src/os/runner.asm src/os/genes.asm src/os/trace.asm
OS_FIXTURE_GENES = $(OS_AGENTS:%=$(OS_DIR)/%.gene) $(OS_DIR)/filesystem.gene
OS_TRAINED_GENES = $(OS_AGENTS:%=results/m2/%.gene) results/m1/fs-D64-L3-H4-s1.gene
OS_FIXTURES = $(OS_FIXTURE_GENES) $(OS_DIR)/runner.img $(OS_DIR)/runner.requests $(OS_DIR)/runner.trace
OS_KERNEL_DIR = $(OS_DIR)/kernel
OS_KERNEL_FIXTURES = $(OS_AGENTS:%=$(OS_KERNEL_DIR)/%.gene) $(OS_KERNEL_DIR)/filesystem.gene \
                     $(OS_KERNEL_DIR)/boot.img $(OS_KERNEL_DIR)/trace
OS_KERNEL_FLAGS = -DOS_GENE_DIR='"$(OS_KERNEL_DIR)/"' -DOS_BOOT_IMAGE='"$(OS_KERNEL_DIR)/boot.img"'
OS_BOOT_IMAGE ?= build/m2/boot.img
OS_SMOKE_TRACE ?= build/m2/smoke.trace
OS_TIMEOUT ?= 180
# Set OS_SLOT to a command prefix when sharing the machine with other jobs.
OS_SLOT ?=
OS_QEMU = $(OS_SLOT) sh -c '"$$@"; status=$$?; if [ "$$status" -ne 1 ]; then echo "QEMU exited with status $$status" >&2; exit 1; fi' qemu \
          timeout $(OS_TIMEOUT) qemu-system-x86_64 $(ACCEL) -m 256 -display none -serial stdio \
          -nodefaults -nic none -monitor none -no-reboot -device isa-debug-exit,iobase=0xf4,iosize=4

$(OS_FIXTURES) $(OS_KERNEL_FIXTURES) &: test/os-asm/fixtures.jl test/smoke.jl train/gene.jl train/models.jl train/measure.jl $(wildcard ref/os/*.jl)
	$(OS_SLOT) $(JULIA) -t 1 test/os-asm/fixtures.jl

$(OS_DIR)/runner.elf: test/os-asm/host.asm test/os-asm/requests.asm $(OS_ASM) $(ENGINE) $(OS_FIXTURES)
	nasm -f elf64 -DOS_RUNNER_FIXTURE -DOS_GENE_DIR='"$(OS_DIR)/"' -o $@.o $<
	ld -o $@ $@.o

os-host-test: $(OS_DIR)/runner.elf $(OS_DIR)/runner.trace
	$(OS_SLOT) $(OS_DIR)/runner.elf > $(OS_DIR)/runner.host
	$(JULIA) -t 1 test/os-asm/compare.jl $(OS_DIR)/runner.trace $(OS_DIR)/runner.host

$(OS_KERNEL_DIR)/kernel.elf: test/os-asm/host.asm src/os/system.asm $(OS_ASM) $(ENGINE) $(OS_KERNEL_FIXTURES)
	nasm -f elf64 $(OS_KERNEL_FLAGS) -o $@.o $<
	ld -o $@ $@.o

$(OS_KERNEL_DIR)/kernel.bin: src/boot.asm src/os/boot.asm src/os/system.asm $(FIXED) $(OS_ASM) $(OS_KERNEL_FIXTURES)
	nasm -f bin -DMAIN='"src/os/boot.asm"' $(OS_KERNEL_FLAGS) -o $@ $<

os-kernel-test: $(OS_KERNEL_DIR)/kernel.elf $(OS_KERNEL_DIR)/trace
	$(OS_SLOT) $(OS_KERNEL_DIR)/kernel.elf > $(OS_KERNEL_DIR)/host
	$(JULIA) -t 1 test/os-asm/compare.jl $(OS_KERNEL_DIR)/trace $(OS_KERNEL_DIR)/host

os-kernel-boot-test: $(OS_KERNEL_DIR)/kernel.bin $(OS_KERNEL_DIR)/trace
	@$(OS_QEMU) -kernel $(OS_KERNEL_DIR)/kernel.bin > $(OS_KERNEL_DIR)/booted
	$(JULIA) -t 1 test/os-asm/compare.jl $(OS_KERNEL_DIR)/trace $(OS_KERNEL_DIR)/booted

$(OS_DIR)/smoke.elf: test/os-asm/host.asm src/os/system.asm $(OS_ASM) $(ENGINE) $(OS_TRAINED_GENES) $(OS_BOOT_IMAGE)
	@mkdir -p $(@D)
	nasm -f elf64 -DOS_BOOT_IMAGE='"$(OS_BOOT_IMAGE)"' -o $@.o $<
	ld -o $@ $@.o

$(OS_DIR)/smoke.bin: src/boot.asm src/os/boot.asm src/os/system.asm $(FIXED) $(OS_ASM) $(OS_TRAINED_GENES) $(OS_BOOT_IMAGE)
	@mkdir -p $(@D)
	nasm -f bin -DMAIN='"src/os/boot.asm"' -DOS_BOOT_IMAGE='"$(OS_BOOT_IMAGE)"' -o $@ $<

os-smoke-host-test: $(OS_DIR)/smoke.elf $(OS_SMOKE_TRACE)
	$(OS_SLOT) $(OS_DIR)/smoke.elf > $(OS_DIR)/smoke.host
	$(JULIA) -t 1 test/os-asm/compare.jl $(OS_SMOKE_TRACE) $(OS_DIR)/smoke.host

os-boot-test: $(OS_DIR)/smoke.bin $(OS_SMOKE_TRACE)
	@$(OS_QEMU) -kernel $(OS_DIR)/smoke.bin > $(OS_DIR)/smoke.booted
	$(JULIA) -t 1 test/os-asm/compare.jl $(OS_SMOKE_TRACE) $(OS_DIR)/smoke.booted

.PHONY: os-host-test os-kernel-test os-kernel-boot-test os-smoke-host-test os-boot-test
