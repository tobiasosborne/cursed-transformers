#include <stdio.h>
#include <stdint.h>
#include <x86intrin.h>
#define T(n) extern void n(long);
#define LIST X(t_sf_bw) X(t_sf_bw_hi) X(t_sf_bq) X(t_sf_bq_hi) X(t_sf_same) X(t_sf_words) X(t_bw_reg) X(t_shufb_mem) X(t_permq) X(t_hminpos) X(t_bw_tp) X(t_bq_tp) X(t_madd_bw) X(t_madd6) X(t_divss) X(t_div32) X(t_blendvb) X(t_sad_tp) X(t_madd_sad) X(t_madd_mulhuw) X(t_madd_fma)
extern void t_add(long);
#define X(n) extern void n(long);
LIST
#undef X
static double run(void (*f)(long), long n){ double best=1e30; for(int r=0;r<9;r++){ unsigned a; uint64_t t0=__rdtscp(&a); f(n); uint64_t t1=__rdtscp(&a); double d=(double)(t1-t0)/n; if(d<best)best=d;} return best; }
int main(){ long n=20000000; double cal=run(t_add,n)/4.0; printf("TSC ticks per core cycle %.4f  => core %.0f MHz if TSC is 3693\n", cal, 3693.0/cal);
#define X(nm) printf("%-16s %7.2f cycles/iter\n", #nm, run(nm,n/4)/cal);
LIST
return 0; }
