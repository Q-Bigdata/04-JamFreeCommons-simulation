
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <stdint.h>
static uint64_t S[2];
static inline uint64_t rotl(const uint64_t x, int k){ return (x<<k)|(x>>(64-k)); }
static inline uint64_t nxt(void){ uint64_t s0=S[0], s1=S[1], r=s0+s1; s1^=s0; S[0]=rotl(s0,55)^s1^(s1<<14); S[1]=rotl(s1,36); return r; }
static inline double U(void){ return (nxt()>>11)*(1.0/9007199254740992.0); }
static inline int RI(int n){ return (int)(U()*n); }
static uint64_t sm(uint64_t *x){ uint64_t z=(*x+=0x9E3779B97F4A7C15ULL); z=(z^(z>>30))*0xBF58476D1CE4E5B9ULL; z=(z^(z>>27))*0x94D049BB133111EBULL; return z^(z>>31); }

int run_ca(int Lx,int Ly,int w,int N,const double* s,int T,int burn,double mu,double h,double eps,
           unsigned long long seed,int* exit_t,int* exit_id,int max_exits,int64_t* kc,int64_t* kc_door){
  uint64_t sd=seed; S[0]=sm(&sd); S[1]=sm(&sd);
  int c0 = (w%2) ? (Lx/2-(w-1)/2) : (Lx/2-w/2);
  int nc=Lx*Ly; int *valid=calloc(nc,sizeof(int)); double *F=malloc(nc*sizeof(double));
  int *occ=malloc(nc*sizeof(int)); for(int i=0;i<nc;i++) occ[i]=-1;
  for(int y=0;y<Ly;y++) for(int x=0;x<Lx;x++){ int id=y*Lx+x; valid[id]=(y>=1)||(x>=c0&&x<c0+w);
     double d=1e300; for(int c=c0;c<c0+w;c++){ double dd=hypot((double)y,(double)(x-c)); if(dd<d) d=dd; } F[id]=valid[id]?d:INFINITY; }
  int *py=malloc(N*sizeof(int)), *px=malloc(N*sizeof(int));
  /* random initial placement in rows>=1 */
  int *freec=malloc(nc*sizeof(int)); int nf=0; for(int y=1;y<Ly;y++) for(int x=0;x<Lx;x++) freec[nf++]=y*Lx+x;
  for(int i=0;i<N;i++){ int j=i+RI(nf-i); int t=freec[i]; freec[i]=freec[j]; freec[j]=t; int id=freec[i]; py[i]=id/Lx; px[i]=id%Lx; occ[id]=i; }
  int *back=malloc(nc*sizeof(int)); int nb=0; for(int y=Ly-4;y<Ly;y++) for(int x=0;x<Lx;x++) back[nb++]=y*Lx+x;
  int dy[8]={-1,-1,-1,0,0,1,1,1}, dx[8]={-1,0,1,-1,1,-1,0,1};
  int *tgt=malloc(N*sizeof(int)); int *head=malloc(nc*sizeof(int)); int *nxtc=malloc(N*sizeof(int));
  for(int i=0;i<nc;i++) head[i]=-1;
  int *touched=malloc(N*sizeof(int)); int *emp=malloc(nc*sizeof(int));
  int ne=0;
  for(int t=0;t<T;t++){
    for(int i=0;i<N;i++){ if(py[i]==0){ occ[py[i]*Lx+px[i]]=-1; int ncand=0; for(int b=0;b<nb;b++) if(occ[back[b]]<0) emp[ncand++]=back[b];
        int id=emp[RI(ncand)]; py[i]=id/Lx; px[i]=id%Lx; occ[id]=i; if(t>=burn && ne<max_exits){ exit_t[ne]=t; exit_id[ne]=i; ne++; } } }
    int ntouch=0;
    for(int i=0;i<N;i++){
      double fcur=F[py[i]*Lx+px[i]]; int cand[8]; double fc[8]; int nci=0;
      for(int k=0;k<8;k++){ int y=py[i]+dy[k], x=px[i]+dx[k]; if(y<0||y>=Ly||x<0||x>=Lx) continue; int id=y*Lx+x;
        if(!valid[id]||occ[id]>=0) continue; if(F[id] < fcur-1e-9){ cand[nci]=id; fc[nci]=F[id]; nci++; } }
      if(nci==0){ tgt[i]=-1; continue; }
      int pick;
      if(U()<eps) pick=cand[RI(nci)];
      else { double best=INFINITY; int nbst=0; int bl[8]; for(int k=0;k<nci;k++){ if(fc[k]<best-1e-12){best=fc[k]; nbst=0; bl[nbst++]=cand[k];} else if(fabs(fc[k]-best)<=1e-12) bl[nbst++]=cand[k]; } pick=bl[RI(nbst)]; }
      tgt[i]=pick; if(head[pick]<0) touched[ntouch++]=pick; nxtc[i]=head[pick]; head[pick]=i;
    }
    /* resolve */
    for(int q=0;q<ntouch;q++){ int cell=touched[q]; int k=0,m=0; int cl[16], con[16];
      for(int i=head[cell]; i>=0; i=nxtc[i]){ cl[k]=i; con[k]=(U()<s[i]); m+=con[k]; k++; }
      head[cell]=-1;
      if(t>=burn){ kc[k<9?k:9]++; if(cell/Lx==0) kc_door[k<9?k:9]++; }
      double pm; if(k==1) pm=1.0; else if(m==0) pm=1.0-h; else if(m==1) pm=1.0; else pm=pow(1.0-mu,m-1);
      if(U()>=pm) continue;
      int win;
      if(m>=1){ int r=RI(m); int c=0; win=-1; for(int j=0;j<k;j++) if(con[j]){ if(c==r){win=cl[j];break;} c++; } }
      else win=cl[RI(k)];
      occ[py[win]*Lx+px[win]]=-1; py[win]=cell/Lx; px[win]=cell%Lx; occ[cell]=win;
    }
  }
  free(valid);free(F);free(occ);free(py);free(px);free(freec);free(back);free(tgt);free(head);free(nxtc);free(touched);free(emp);
  return ne;
}
