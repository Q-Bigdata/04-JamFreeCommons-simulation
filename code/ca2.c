/* Bottleneck cellular automaton with per-agent accounting.
 *
 * Grid: Lx columns x Ly rows. Row 0 is a wall except for an exit of w cells; rows 1..Ly-1 are floor.
 * Agents move to the free Moore neighbour with the lowest static floor field (Euclidean distance to the
 * nearest exit cell), or with probability eps to a random lower-field neighbour. Updates are parallel.
 * When k >= 2 agents target the same cell, each pushes with its own probability (s_door if the cell is an
 * exit cell, s_int otherwise). One pusher advances; no pusher: one advances w.p. 1-h; m >= 2 pushers:
 * one random pusher advances w.p. (1-mu)^(m-1), otherwise nobody moves.
 * An agent in an exit cell leaves at the start of the next step; with reinject=1 it re-enters a random free
 * cell of the back four rows (steady state), with reinject=0 it is removed (finite evacuation).
 *
 * With s_int == s_door and reinject == 1 the random-number stream, and hence every trajectory, is identical
 * to the original ca.c.
 *
 * Per-agent counts (after burn-in): exits, contested participations (k >= 2), pushes in contested cells,
 * pushes met by at least one other pusher, and the same at exit cells. first_exit[i] is the step of the
 * agent's first exit (-1 if none), for finite evacuations.
 */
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

int run_ca2(int Lx,int Ly,int w,int N,const double* s_int,const double* s_door,int T,int burn,double mu,double h,
            double eps,unsigned long long seed,int reinject,
            int* exit_t,int* exit_id,int max_exits,int64_t* kc,int64_t* kc_door,
            int64_t* n_exit,int64_t* n_conf,int64_t* n_push,int64_t* n_push_contact,int64_t* n_dconf,int64_t* n_dpush,int* first_exit){
  uint64_t sd=seed; S[0]=sm(&sd); S[1]=sm(&sd);
  int c0 = (w%2) ? (Lx/2-(w-1)/2) : (Lx/2-w/2);
  int nc=Lx*Ly; int *valid=calloc(nc,sizeof(int)); double *F=malloc(nc*sizeof(double));
  int *occ=malloc(nc*sizeof(int)); for(int i=0;i<nc;i++) occ[i]=-1;
  for(int y=0;y<Ly;y++) for(int x=0;x<Lx;x++){ int id=y*Lx+x; valid[id]=(y>=1)||(x>=c0&&x<c0+w);
     double d=1e300; for(int c=c0;c<c0+w;c++){ double dd=hypot((double)y,(double)(x-c)); if(dd<d) d=dd; } F[id]=valid[id]?d:INFINITY; }
  int *py=malloc(N*sizeof(int)), *px=malloc(N*sizeof(int)), *alive=malloc(N*sizeof(int));
  int *freec=malloc(nc*sizeof(int)); int nf=0; for(int y=1;y<Ly;y++) for(int x=0;x<Lx;x++) freec[nf++]=y*Lx+x;
  for(int i=0;i<N;i++){ int j=i+RI(nf-i); int t=freec[i]; freec[i]=freec[j]; freec[j]=t; int id=freec[i]; py[i]=id/Lx; px[i]=id%Lx; occ[id]=i; alive[i]=1; first_exit[i]=-1; }
  for(int i=0;i<N;i++){ n_exit[i]=n_conf[i]=n_push[i]=n_push_contact[i]=n_dconf[i]=n_dpush[i]=0; }
  int *back=malloc(nc*sizeof(int)); int nb=0; for(int y=Ly-4;y<Ly;y++) for(int x=0;x<Lx;x++) back[nb++]=y*Lx+x;
  int dy[8]={-1,-1,-1,0,0,1,1,1}, dx[8]={-1,0,1,-1,1,-1,0,1};
  int *tgt=malloc(N*sizeof(int)); int *head=malloc(nc*sizeof(int)); int *nxtc=malloc(N*sizeof(int));
  for(int i=0;i<nc;i++) head[i]=-1;
  int *touched=malloc(N*sizeof(int)); int *emp=malloc(nc*sizeof(int));
  int ne=0, nalive=N;
  for(int t=0;t<T && nalive>0;t++){
    for(int i=0;i<N;i++){ if(alive[i] && py[i]==0){ occ[py[i]*Lx+px[i]]=-1;
        if(t>=burn){ if(ne<max_exits){ exit_t[ne]=t; exit_id[ne]=i; } ne++; n_exit[i]++; }
        if(first_exit[i]<0) first_exit[i]=t;
        if(reinject){ int ncand=0; for(int b=0;b<nb;b++) if(occ[back[b]]<0) emp[ncand++]=back[b];
          int id=emp[RI(ncand)]; py[i]=id/Lx; px[i]=id%Lx; occ[id]=i; }
        else { alive[i]=0; nalive--; } } }
    int ntouch=0;
    for(int i=0;i<N;i++){
      if(!alive[i]){ tgt[i]=-1; continue; }
      double fcur=F[py[i]*Lx+px[i]]; int cand[8]; double fc[8]; int nci=0;
      for(int k=0;k<8;k++){ int y=py[i]+dy[k], x=px[i]+dx[k]; if(y<0||y>=Ly||x<0||x>=Lx) continue; int id=y*Lx+x;
        if(!valid[id]||occ[id]>=0) continue; if(F[id] < fcur-1e-9){ cand[nci]=id; fc[nci]=F[id]; nci++; } }
      if(nci==0){ tgt[i]=-1; continue; }
      int pick;
      if(U()<eps) pick=cand[RI(nci)];
      else { double best=INFINITY; int nbst=0; int bl[8]; for(int k=0;k<nci;k++){ if(fc[k]<best-1e-12){best=fc[k]; nbst=0; bl[nbst++]=cand[k];} else if(fabs(fc[k]-best)<=1e-12) bl[nbst++]=cand[k]; } pick=bl[RI(nbst)]; }
      tgt[i]=pick; if(head[pick]<0) touched[ntouch++]=pick; nxtc[i]=head[pick]; head[pick]=i;
    }
    for(int q=0;q<ntouch;q++){ int cell=touched[q]; int k=0,m=0; int cl[16], con[16]; int door=(cell/Lx==0);
      for(int i=head[cell]; i>=0; i=nxtc[i]){ cl[k]=i; con[k]=(U()<(door?s_door[i]:s_int[i])); m+=con[k]; k++; }
      head[cell]=-1;
      if(t>=burn){ kc[k<9?k:9]++; if(door) kc_door[k<9?k:9]++;
        if(k>=2) for(int j=0;j<k;j++){ int a=cl[j]; n_conf[a]++; if(door) n_dconf[a]++;
            if(con[j]){ n_push[a]++; if(m>=2) n_push_contact[a]++; if(door) n_dpush[a]++; } } }
      double pm; if(k==1) pm=1.0; else if(m==0) pm=1.0-h; else if(m==1) pm=1.0; else pm=pow(1.0-mu,m-1);
      if(U()>=pm) continue;
      int win;
      if(m>=1){ int r=RI(m); int c=0; win=-1; for(int j=0;j<k;j++) if(con[j]){ if(c==r){win=cl[j];break;} c++; } }
      else win=cl[RI(k)];
      occ[py[win]*Lx+px[win]]=-1; py[win]=cell/Lx; px[win]=cell%Lx; occ[cell]=win;
    }
  }
  free(valid);free(F);free(occ);free(py);free(px);free(alive);free(freec);free(back);free(tgt);free(head);free(nxtc);free(touched);free(emp);
  return ne;
}
