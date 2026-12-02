// femto: many organelles at once, one to a hardware thread.
//
//     swarm <cell file> <tokens each> <cpu> [<cpu> ...]
//
// Every thread has its own copy of the cell and feeds its organelle its own answers. They
// start together; each times itself with the TSC. Two threads of one core share its
// multiplier pipe and its L1 cache.
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <pthread.h>
#include <sched.h>
#include <x86intrin.h>

int femto_run(uint8_t *cell, int token, long n, uint8_t *out);

static long size, n; static uint8_t *image; static pthread_barrier_t go;
struct job { int cpu; double ticks, cal; unsigned long sum; };

static double add_chain(void) {                 // TSC ticks per core cycle, as bench.c has it
    long m = 2000000; unsigned a; uint64_t x = 0;
    uint64_t t0 = __rdtscp(&a);
    for (long i = 0; i < m; i++) { __asm__ volatile("add $1, %0\n add $1, %0\n add $1, %0\n add $1, %0" : "+r"(x)); }
    uint64_t t1 = __rdtscp(&a);
    return (double)(t1 - t0) / (4.0 * m);
}

static void *work(void *p) {
    struct job *j = p; cpu_set_t s; CPU_ZERO(&s); CPU_SET(j->cpu, &s);
    pthread_setaffinity_np(pthread_self(), sizeof s, &s);
    uint8_t *cell = aligned_alloc(4096, (size + 4095) & ~4095L), *out = aligned_alloc(4096, 4096);
    memcpy(cell, image, size);
    int tok = femto_run(cell, j->cpu % 16, 4096, out);              // warm up, and differ
    pthread_barrier_wait(&go);
    unsigned a; uint64_t t0 = __rdtscp(&a), t = 0;
    for (long done = 0; done < n; done += 4096) {
        tok = femto_run(cell, tok, 4096, out);
        if (done == n / 2 / 4096 * 4096) { uint64_t c0 = __rdtscp(&a); j->cal = add_chain(); t = __rdtscp(&a) - c0; }   // the clock, under load
    }
    uint64_t t1 = __rdtscp(&a);
    j->ticks = (double)(t1 - t0 - t) / n; j->sum = tok;
    return 0;
}
static int cmp(const void *a, const void *b) { double x = *(double *)a, y = *(double *)b; return (x > y) - (x < y); }

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: swarm cell tokens cpu...\n"); return 2; }
    FILE *f = fopen(argv[1], "rb"); if (!f) { perror(argv[1]); return 1; }
    fseek(f, 0, SEEK_END); size = ftell(f); rewind(f);
    image = malloc(size); if (fread(image, 1, size, f) != (size_t)size) return 1;
    n = atol(argv[2]) / 4096 * 4096; int k = argc - 3;
    pthread_t *t = malloc(k * sizeof *t); struct job *j = calloc(k, sizeof *j);
    pthread_barrier_init(&go, 0, k);
    for (int i = 0; i < k; i++) { j[i].cpu = atoi(argv[3 + i]); pthread_create(&t[i], 0, work, &j[i]); }
    double *x = malloc(k * sizeof *x), *c = malloc(k * sizeof *c), total = 0;
    for (int i = 0; i < k; i++) { pthread_join(t[i], 0); x[i] = j[i].ticks; c[i] = j[i].ticks / j[i].cal; total += 3693.075 / j[i].ticks; }
    qsort(x, k, sizeof *x, cmp); qsort(c, k, sizeof *c, cmp);
    printf("%d organelles, %ld tokens each\n", k, n);
    printf("core cycles per token, each: min %.1f  median %.1f  max %.1f\n", c[0], c[k / 2], c[k - 1]);
    printf("million tokens per second: %.2f each (median), %.1f in all\n", 3693.075 / x[k / 2], total);
    return 0;
}
