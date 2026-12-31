#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdio.h>
#include <time.h>
enum { N=28, MAX=10000 };
typedef struct {size_t i,j; double y;} Pair;
static Pair rows[MAX];
static size_t count;
static double x[N],a[N][N];

__attribute__((noinline)) static void fit(void) {
    for(size_t i=0;i<N;i++){
        x[i]=0;
        for(size_t j=0;j<N;j++) a[i][j]=0;
    }
    for(size_t k=0;k<count;k++){
        Pair r=rows[k];
        a[r.i][r.i]++; a[r.j][r.j]++; a[r.j][r.i]--;
        x[r.i]-=r.y; x[r.j]+=r.y;
    }
    x[0]=0;
    for(size_t i=1;i<N;i++){
        for(size_t j=1;j<=i;j++){
            double v=a[i][j];
            for(size_t k=1;k<j;k++) v-=a[i][k]*a[j][k];
            a[i][j]=(i==j)?sqrt(v):v/a[j][j];
        }
    }
    for(size_t i=1;i<N;i++){
        for(size_t j=1;j<i;j++) x[i]-=a[i][j]*x[j];
        x[i]/=a[i][i];
    }
    for(size_t i=N-1;i;i--){
        x[i]/=a[i][i];
        for(size_t j=1;j<i;j++) x[j]-=a[i][j]*x[i];
    }
}
static double now(void){
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return t.tv_sec+1e-9*t.tv_nsec;
}
int main(void){
    size_t i,j;
    double p,q;
    while(scanf("%zu,%lf,%zu,%lf",&i,&p,&j,&q)==4){
        if(count==MAX || i>=j || j>=N || !(p>0 && q>0)) return 1;
        rows[count++]=(Pair){i,j,log(q/p)};
    }
    if(count!=604) return 2;
    for(int run=0;run<10;run++){
        double start=now();
        for(int k=0;k<2000;k++){fit(); __asm__ volatile("" ::: "memory");}
        double elapsed=now()-start;
        if(run) printf("%.9f\n",elapsed*5e5);
    }
    for(i=0;i<N;i++) printf("%.17g\n",x[i]);
}
