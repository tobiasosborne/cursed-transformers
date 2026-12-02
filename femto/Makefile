# femto: a transformer made of bytes, in the L1 cache.
#
#   make test            the assembly against femto.jl, byte for byte, on random cells
#   make bench           cycles per token on one core
#   make swarm           an organelle on every hardware thread
#
#   SHAPE="V F T L"      the shape (default 16 64 64 1)
#   WINDOW=window        a standard window, not a ring
#   KERNEL=plain         plain.asm, not the scheduled kernel that kernel.jl writes
#
# A kernel is assembled for one shape, in build/<name>.

JULIA = julia --startup-file=no
SHAPE = 16 64 64 1
NAME  = $(if $(filter plain,$(KERNEL)),p-)$(if $(WINDOW),w-)$(shell echo $(SHAPE) | tr ' ' '-')
B     = build/$(NAME)

$(B)/shape.inc: femto.jl
	@mkdir -p $(B)
	$(JULIA) -e 'include("femto.jl"); a = parse.(Int, ARGS[1:4]); write(ARGS[5], include_file(Shape(a...; window = length(ARGS) > 5)))' $(SHAPE) $@ $(WINDOW)

# KERNEL = plain: the kernel as one would write it down (plain.asm), not the scheduled one.
ifeq ($(KERNEL),plain)
$(B)/femto.o: plain.asm $(B)/shape.inc
	nasm -f elf64 -I$(B)/ $(NASMFLAGS) -o $@ plain.asm
else
$(B)/femto.asm: femto.jl kernel.jl
	@mkdir -p $(B)
	$(JULIA) kernel.jl $(SHAPE) $(WINDOW) > $@

$(B)/femto.o: $(B)/femto.asm
	nasm -f elf64 -o $@ $<
endif

$(B)/libfemto.so: $(B)/femto.o
	gcc -shared -nostdlib -Wl,-z,noexecstack -o $@ $<

$(B)/bench: bench.c $(B)/femto.o
	gcc -O2 -o $@ bench.c $(B)/femto.o -Wl,-z,noexecstack

$(B)/random.cell: femto.jl
	$(JULIA) -e 'include("femto.jl"); using Random; a = parse.(Int, ARGS[1:4]); write(ARGS[5], random_cell(Xoshiro(1), Shape(a...; window = length(ARGS) > 5); size = 16))' $(SHAPE) $@ $(WINDOW)

$(B)/swarm: swarm.c $(B)/femto.o
	gcc -O2 -pthread -o $@ swarm.c $(B)/femto.o -Wl,-z,noexecstack

CPU = 34
bench: $(B)/bench $(B)/random.cell
	taskset -c $(CPU) $(B)/bench $(B)/random.cell

# an organelle on each of these hardware threads (default: all)
CPUS = $(shell seq 0 63)
swarm: $(B)/swarm $(B)/random.cell
	$(B)/swarm $(B)/random.cell 4000000 $(CPUS)

test: $(B)/libfemto.so
	$(JULIA) test.jl $(B)/libfemto.so $(SHAPE) $(WINDOW)

clean:
	rm -rf build

.PHONY: test bench swarm clean
