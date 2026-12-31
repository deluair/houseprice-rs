#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

// Same sorted log-return column, block boundaries, 16-lane reduction,
// anchored Cholesky and two residual passes as the Rust grouped estimator.
enum { N=19, MAX=500000 };
typedef struct {int i,j,start,end; double sum;} Block;
static Block blocks[N*N];
static double y[MAX], a[N*N], x[N];
static int count;

static inline double reduce(const Block *b, int square, double change) {
    double v[16]={0};
    int k=b->start;
    for (; k+16<=b->end; k+=16) {
        for (int i=0;i<16;i++) {
            double z=y[k+i]-change;
            v[i]+=square ? z*z : z;
        }
    }
    for (int stride=8;stride;stride/=2)
        for (int i=0;i<stride;i++) v[i]+=v[i+stride];
    for (;k<b->end;k++) {
        double z=y[k]-change;
        v[0]+=square ? z*z : z;
    }
    return v[0];
}

static inline void solve(double *g,double *rhs,int n,int start){
    for(int i=start;i<n;i++){
        for(int j=start;j<=i;j++){
            double v=g[i*n+j];
            for(int k=start;k<j;k++) v-=g[i*n+k]*g[j*n+k];
            if(i==j && !(v>1e-13*g[i*n+i])) abort();
            g[i*n+j]=(i==j)?1/sqrt(v):v*g[j*n+j];
        }
        for(int j=start;j<i;j++) rhs[i]-=g[i*n+j]*rhs[j];
        rhs[i]*=g[i*n+i];
    }
    for(int i=n-1;i>=start;i--){
        rhs[i]*=g[i*n+i];
        for(int j=start;j<i;j++) rhs[j]-=g[i*n+j]*rhs[i];
    }
}

static inline void assemble(const double *coef, double floor){
    for(int i=0;i<N*N;i++) a[i]=0;
    for(int i=0;i<N;i++) x[i]=0;
    for(int k=0;k<count;k++){
        Block b=blocks[k];
        int i=b.i,j=b.j;
        double h=j-i;
        double w=coef?floor/fmax(floor,coef[0]+h*(coef[1]+h*coef[2])):1;
        double z=w*(b.end-b.start);
        a[i*N+i]+=z; a[j*N+j]+=z; a[j*N+i]-=z;
        x[i]-=w*b.sum; x[j]+=w*b.sum;
    }
    x[0]=0;
    solve(a,x,N,1);
}
__attribute__((noinline)) static void fit(int wrs) {
    for(int k=0;k<count;k++) blocks[k].sum=reduce(blocks+k,0,0.);
    assemble(NULL,1);
    if(!wrs) return;
    double g[9]={0},rhs[3]={0};
    for(int k=0;k<count;k++){
        Block b=blocks[k];
        double h=(b.j-b.i)/(double)N, z[]={1,h,h*h};
        double ss=reduce(&b,1,x[b.j]-x[b.i]);
        for(int i=0;i<3;i++){
            rhs[i]+=z[i]*ss;
            for(int j=0;j<=i;j++) g[i*3+j]+=z[i]*z[j]*(b.end-b.start);
        }
    }
    double floor=fmax(1e-14,1e-6*rhs[0]/g[0]);
    solve(g,rhs,3,0);
    rhs[1]/=N;
    rhs[2]/=N*N;
    assemble(rhs,floor);
}
static double now(void){
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return t.tv_sec+1e-9*t.tv_nsec;
}
int main(int argc,char **argv){
    if(argc!=2 || atoi(argv[1])<=0) return 1;
    int reps=atoi(argv[1]),i,j,m=0;
    double v;
    while(scanf("%d,%d,%lf",&i,&j,&v)==3){
        if(m==MAX || i<0 || i>=j || j>=N || !isfinite(v)) return 1;
        if(!count || blocks[count-1].i!=i || blocks[count-1].j!=j){
            if(count==N*N) return 2;
            blocks[count++]=(Block){i,j,m,m,0};
        }
        y[m++]=v;
        blocks[count-1].end=m;
    }
    if(!feof(stdin) || m==0) return 3;
    for(int wrs=0;wrs<=1;wrs++){
        for(int run=0;run<10;run++){
            double start=now();
            for(int k=0;k<reps;k++){fit(wrs); __asm__ volatile("" ::: "memory");}
            double elapsed=now()-start;
            if(run) printf("%.12g\n",elapsed*1000/reps);
        }
        for(i=0;i<N;i++) printf("%.17g\n",x[i]);
    }
}
