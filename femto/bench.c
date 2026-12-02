// femto: cycles per token on one core.
//
//     bench <cell file> [tokens per batch = 100000] [batches = 31]
//
// The organelle feeds itself, so the tokens form one dependent chain: this measures latency,
// which for a generator is also its throughput. Time is the TSC, turned into core cycles
// by a chain of one-cycle additions timed just before and just after each batch (hardware
// counters do not work under WSL2). Pin it: taskset -c N.
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <x86intrin.h>

int femto_run(uint8_t *cell, int token, long n, uint8_t *out);

static double add_chain(void) {                 // TSC ticks per core cycle
    long n = 4000000; unsigned a; uint64_t x = 0;
    uint64_t t0 = __rdtscp(&a);
    for (long i = 0; i < n; i++) { __asm__ volatile("add $1, %0\n add $1, %0\n add $1, %0\n add $1, %0" : "+r"(x)); }
    uint64_t t1 = __rdtscp(&a);
    return (double)(t1 - t0) / (4.0 * n);
}
static int cmp(const void *a, const void *b) { double x = *(double *)a, y = *(double *)b; return (x > y) - (x < y); }

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: bench cell [tokens] [batches]\n"); return 2; }
    long n = argc > 2 ? atol(argv[2]) : 100000; int batches = argc > 3 ? atoi(argv[3]) : 31;
    FILE *f = fopen(argv[1], "rb"); if (!f) { perror(argv[1]); return 1; }
    fseek(f, 0, SEEK_END); long size = ftell(f); rewind(f);
    uint8_t *cell = aligned_alloc(4096, (size + 4095) & ~4095L);
    if (fread(cell, 1, size, f) != (size_t)size) return 1;
    uint8_t *out = aligned_alloc(4096, (n + 4095) & ~4095L);
    int tok = femto_run(cell, 1, n, out);                           // warm up
    double *cyc = malloc(batches * sizeof *cyc), *tsc = malloc(batches * sizeof *tsc), ref = 0;
    for (int b = 0; b < batches; b++) {
        unsigned a; double c0 = add_chain();
        uint64_t t0 = __rdtscp(&a);
        tok = femto_run(cell, tok, n, out);
        uint64_t t1 = __rdtscp(&a);
        double c1 = add_chain(), c = c0 < c1 ? c0 : c1;
        tsc[b] = (double)(t1 - t0) / n; cyc[b] = tsc[b] / c; ref += c / batches;
    }
    qsort(cyc, batches, sizeof *cyc, cmp); qsort(tsc, batches, sizeof *tsc, cmp);
    unsigned long sum = 0; for (long i = 0; i < n; i++) sum = sum * 31 + out[i];
    printf("cell %ld bytes; %d batches of %ld tokens; TSC ticks per core cycle %.4f\n", size, batches, n, ref);
    printf("core cycles per token: min %.1f  median %.1f  max %.1f\n", cyc[0], cyc[batches / 2], cyc[batches - 1]);
    printf("TSC ticks per token:   min %.1f  median %.1f   (a tick is 1/3693.075 MHz: %.3f million tokens per second at the median)\n",
           tsc[0], tsc[batches / 2], 3693.075 / tsc[batches / 2]);
    printf("checksum of the last batch %lu\n", sum);
    return 0;
}
