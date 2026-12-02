#include <stdio.h>
#include <stdint.h>
#include <x86intrin.h>
extern void t_add(long);
#define LIST X(t_mv2,32) X(t_mv1,16) X(t_mv4,64) X(t_mv2x64,64) X(t_mvb2,32) X(t_mvc2,32) X(t_mvd2,32) X(t_boundary,1) X(t_softmax,1) X(t_perm2,1) X(t_extract,1) X(t_movd,1) X(t_argmin,1)
#define X(n,k) extern void n(long);
LIST
#undef X
static double run(void (*f)(long), long n){ double best=1e30; for(int r=0;r<9;r++){ unsigned a; uint64_t t0=__rdtscp(&a); f(n); uint64_t t1=__rdtscp(&a); double d=(double)(t1-t0)/n; if(d<best)best=d;} return best; }
int main(){ long n=2000000; double cal=run(t_add,n*4)/4.0; printf("TSC/cycle %.4f\n", cal);
#define X(nm,k) { double c = run(nm,n)/cal; printf("%-14s %7.2f cycles/iter  %6.3f per unit (%d)\n", #nm, c, c/k, k); }
LIST
return 0; }
