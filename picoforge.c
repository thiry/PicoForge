#define _GNU_SOURCE
#define _POSIX_C_SOURCE 200809L
#include <ctype.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

typedef double F;
#define PRAW (1<<30)
#define MAXSYM 64
#define VEC _Pragma("omp simd")
#ifdef SCALAR
#undef VEC
#define VEC
#define VECSUM
#else
#define VECSUM _Pragma("omp simd reduction(+:s)")
#endif

enum { O_LD=1, O_ST, O_DOT, O_ADD, O_SUB, O_RELU, O_SQR, O_LEAF };
enum { M_ADR, M_B, M_BT, M_BF, M_BE, M_CLL, M_R, M_TST, M_ID, M_NUM, M_SR, M_SET, M_CL, M_CI, M_GN1, M_GN2, M_LB, M_OUT, M_END };

typedef struct { char name[32]; int off, n; } Sym;
typedef struct { F *P; Sym *sy; int cap, pl, ns, d, h, N, pbase, np, abase, data_off, label_off, norm_off; } Pool;
typedef struct { int op, d, a, b, ra, rb; } Ins;
typedef struct { Ins *p; Sym *r; int n, cn, nr, cr, out_r, raw_n; } Prog;
typedef struct { int op, l, r, n, nl, nr, vo, po; F ca, cb; } Node;
typedef struct { F *x; int n, c; } Vec;
typedef struct {
  F *P, *G, *val, *adj;
  const Sym *sy;
  Vec *r, sc; int *rt, *rg, gen, nreg;
  Node *t; int nt, ntc, na, pac;
  int cur, tape_on, pbase, psize;
} VM;
typedef struct { int op, a; } MI;
typedef struct { MI *c; char *s; int n, cn, ns, cns; } M2P;
typedef struct { char *s; int n, c; } SB;
typedef struct { uint64_t s; } Rng;
typedef struct { F best_val, last_tr, last_va; int best_ep; } TRes;

static int m2_errpos;
static void die(const char *m){ fprintf(stderr,"picoforge: %s\n",m); exit(1); }
static void *xrealloc(void *p, size_t n){ void *q=realloc(p,n?n:1); if(!q) die("memoire insuffisante"); return q; }
static void *xcalloc(size_t n, size_t z){ void *q=calloc(n?n:1,z); if(!q) die("memoire insuffisante"); return q; }
static char *slurp(const char *f){
  FILE *h=fopen(f,"rb"); if(!h){ perror(f); exit(1); }
  fseek(h,0,SEEK_END); long n=ftell(h); fseek(h,0,SEEK_SET);
  char *s=xrealloc(NULL,n+1); if(fread(s,1,n,h)!=(size_t)n) die("lecture"); s[n]=0; fclose(h); return s;
}
static void sb_room(SB *b, int k){ if(b->n+k+1>b->c){ b->c=b->c?b->c*2:1024; while(b->c<b->n+k+1) b->c*=2; b->s=xrealloc(b->s,b->c); } }
static void sb_n(SB *b, const char *s, int k){ sb_room(b,k); memcpy(b->s+b->n,s,k); b->n+=k; b->s[b->n]=0; }
static void sb_s(SB *b, const char *s){ sb_n(b,s,(int)strlen(s)); }
static void sb_c(SB *b, char c){ sb_n(b,&c,1); }
static void save_text(const char *p, const char *s){ FILE *f=fopen(p,"wb"); if(!f){ perror(p); exit(1); } fputs(s,f); fclose(f); }
static double now_s(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+t.tv_nsec*1e-9; }
static uint64_t r64(Rng *r){ uint64_t x=r->s; x^=x>>12; x^=x<<25; x^=x>>27; r->s=x; return x*2685821657736338717ULL; }
static F ru(Rng *r){ return (r64(r)>>11)*0x1.0p-53; }
static F rn(Rng *r){ F u1=ru(r)+1e-15, u2=ru(r); return sqrt(-2*log(u1))*cos(6.283185307179586*u2); }
static void metric_s(const char *k, const char *v){ FILE *f=fopen("build/metrics.txt","a"); if(f){ fprintf(f,"%s=%s\n",k,v); fclose(f); } }
static void metric_d(const char *k, double v){ char b[64]; snprintf(b,64,"%.17g",v); metric_s(k,b); }
static void metric_i(const char *k, long long v){ char b[64]; snprintf(b,64,"%lld",v); metric_s(k,b); }
static void ensure_build(void){ mkdir("build",0755); }
static void metrics_clear(void){ ensure_build(); FILE *f=fopen("build/metrics.txt","w"); if(f) fclose(f); }

static int ps_find(Pool *p, const char *name){
  for(int i=0;i<p->ns;i++) if(!strcmp(p->sy[i].name,name)) return i;
  return -1;
}
static int ps_add(Pool *p, const char *name, int off, int n){
  int i=ps_find(p,name); if(i>=0) return i;
  if(p->ns>=MAXSYM) die("trop de symboles pool");
  snprintf(p->sy[p->ns].name,32,"%s",name); p->sy[p->ns].off=off; p->sy[p->ns].n=n; return p->ns++;
}
static int palloc(Pool *p, int n){
  if(p->pl+n>p->cap){ p->cap=p->cap?p->cap*2:1024; while(p->cap<p->pl+n) p->cap*=2; p->P=xrealloc(p->P,p->cap*sizeof(F)); }
  memset(p->P+p->pl,0,n*sizeof(F)); int o=p->pl; p->pl+=n; return o;
}
static void pool_base(Pool *p, int d, int h, int N){
  memset(p,0,sizeof *p); p->sy=xcalloc(MAXSYM,sizeof(Sym)); p->d=d; p->h=h; p->N=N;
  ps_add(p,"W1",0,h*d); ps_add(p,"B1",0,h); ps_add(p,"W2",0,d*h); ps_add(p,"B2",0,d);
  ps_add(p,"CUR",-1,d); ps_add(p,"TGT",-(1+d),d);
  int np=h*d+h+d*h+d; p->np=np; p->pbase=palloc(p,np);
  p->sy[0].off=p->pbase; p->sy[1].off=p->pbase+h*d; p->sy[2].off=p->pbase+h*d+h; p->sy[3].off=p->pbase+2*h*d+h;
  palloc(p,0); ps_add(p,"PARAMS",p->pbase,np);
  p->abase=palloc(p,2*np); ps_add(p,"ADAM",p->abase,2*np);
  p->data_off=palloc(p,N*2*d); ps_add(p,"DATA",p->data_off,N*2*d);
  p->label_off=palloc(p,N); ps_add(p,"LABEL",p->label_off,N);
  p->norm_off=palloc(p,2*d); ps_add(p,"NORM",p->norm_off,2*d);
}
static void pool_copy(Pool *d, Pool *s){
  memcpy(d,s,sizeof *d); d->P=xrealloc(NULL,s->pl*sizeof(F)); memcpy(d->P,s->P,s->pl*sizeof(F)); d->cap=s->pl;
  d->sy=xcalloc(MAXSYM,sizeof(Sym)); memcpy(d->sy,s->sy,MAXSYM*sizeof(Sym));
}
static void pool_free(Pool *p){ free(p->P); free(p->sy); memset(p,0,sizeof *p); }
static void pool_save(Pool *p, const char *fn){
  FILE *f=fopen(fn,"wb"); if(!f){ perror(fn); exit(1); }
  int h[12]={0x47504C31,p->pl,p->d,p->h,p->N,p->pbase,p->np,p->abase,p->data_off,p->label_off,p->norm_off,p->ns};
  fwrite(h,sizeof(int),12,f); fwrite(p->sy,sizeof(Sym),p->ns,f); fwrite(p->P,sizeof(F),p->pl,f); fclose(f);
}
static void pool_load(Pool *p, const char *fn){
  FILE *f=fopen(fn,"rb"); if(!f){ perror(fn); exit(1); } int h[12];
  if(fread(h,sizeof(int),12,f)!=12||h[0]!=0x47504C31) die("pool invalide");
  memset(p,0,sizeof *p); p->pl=h[1]; p->cap=h[1]; p->d=h[2]; p->h=h[3]; p->N=h[4]; p->pbase=h[5]; p->np=h[6]; p->abase=h[7]; p->data_off=h[8]; p->label_off=h[9]; p->norm_off=h[10]; p->ns=h[11];
  p->sy=xcalloc(MAXSYM,sizeof(Sym)); p->P=xrealloc(NULL,p->pl*sizeof(F));
  if(fread(p->sy,sizeof(Sym),p->ns,f)!=(size_t)p->ns||fread(p->P,sizeof(F),p->pl,f)!=(size_t)p->pl) die("pool tronque");
  fclose(f);
}

static const char *m2names[]={"ADR","B","BT","BF","BE","CLL","R","TST","ID","NUM","SR","SET","CL","CI","GN1","GN2","LB","OUT","END"};
static int isbr(int op){ return op==M_ADR||op==M_B||op==M_BT||op==M_BF||op==M_CLL; }
static void m2i(M2P *p, int op, int a){
  if(p->n==p->cn){ p->cn=p->cn?p->cn*2:256; p->c=xrealloc(p->c,p->cn*sizeof(MI)); }
  p->c[p->n++]=(MI){op,a};
}
static int m2str(M2P *p, const char *s){
  for(int i=0;i<p->ns;){ int l=strlen(p->s+i); if(!strcmp(p->s+i,s)) return i; i+=l+1; }
  int l=strlen(s), o=p->ns;
  if(p->ns+l+1>p->cns){ p->cns=p->cns?p->cns*2:4096; while(p->cns<p->ns+l+1) p->cns*=2; p->s=xrealloc(p->s,p->cns); }
  memcpy(p->s+p->ns,s,l+1); p->ns+=l+1; return o;
}
static void m2init(M2P *p){ memset(p,0,sizeof *p); m2str(p,""); }
static void m2asm(const char *text, M2P *p){
  char *cp=strdup(text), *save=NULL, *ln=strtok_r(cp,"\n",&save);
  char (*lnames)[64]=xcalloc(8192,64); int *laddr=xcalloc(8192,sizeof(int)), nl=0;
  m2init(p);
  while(ln){
    int l=strlen(ln); while(l>0&&ln[l-1]=='\r') ln[--l]=0;
    if(ln[0]&&ln[0]!=' '&&ln[0]!='\t'){
      char nm[64]={0}; int k=0; for(char *q=ln;*q&&!isspace(*q)&&k<63;q++) nm[k++]=*q; nm[k]=0;
      if(nl<8192){ snprintf(lnames[nl],64,"%s",nm); laddr[nl++]=p->n; }
    } else if(ln[0]){
      char *q=ln; while(*q==' '||*q=='\t') q++; if(!*q){ ln=strtok_r(NULL,"\n",&save); continue; }
      char op[32]={0}; int k=0; while(*q&&!isspace(*q)&&k<31) op[k++]=*q++; op[k]=0;
      while(isspace(*q)) q++;
      char *e=q+strlen(q); while(e>q&&isspace(e[-1])) *--e=0;
      if(e>q+1&&q[0]=='\''&&e[-1]=='\''){ e[-1]=0; q++; }
      int oi=-1; for(int j=0;j<19;j++) if(!strcmp(op,m2names[j])){ oi=j; break; }
      if(oi<0) die("opcode Meta II inconnu");
      m2i(p,oi,(oi==M_CL||oi==M_TST||isbr(oi))?m2str(p,q):0);
    }
    ln=strtok_r(NULL,"\n",&save);
  }
  for(int i=0;i<p->n;i++) if(isbr(p->c[i].op)){
    char *nm=p->s+p->c[i].a; int a=-1;
    for(int j=0;j<nl;j++) if(!strcmp(nm,lnames[j])){ a=laddr[j]; break; }
    if(a<0){ fprintf(stderr,"label Meta II inconnu: %s\n",nm); die("m2asm"); }
    p->c[i].a=a;
  }
  free(lnames); free(laddr); free(cp);
}
static void m2save(M2P *p, const char *fn){
  FILE *f=fopen(fn,"wb"); if(!f) die("m2save"); int h[3]={0x4D324731,p->n,p->ns};
  fwrite(h,sizeof(int),3,f); fwrite(p->c,sizeof(MI),p->n,f); fwrite(p->s,1,p->ns,f); fclose(f);
}
static void m2load(M2P *p, const char *fn){
  FILE *f=fopen(fn,"rb"); if(!f) die("m2load"); int h[3];
  if(fread(h,4,3,f)!=3||h[0]!=0x4D324731) die("m2 entete");
  m2init(p);
  p->cn=p->n=h[1]; p->cns=p->ns=h[2]; p->c=xrealloc(NULL,p->cn*sizeof(MI)); p->s=xrealloc(p->s,p->cns);
  if(fread(p->c,sizeof(MI),p->n,f)!=(size_t)p->n||fread(p->s,1,p->ns,f)!=(size_t)p->ns) die("m2 tronque");
  fclose(f);
}
static void m2free(M2P *p){ free(p->c); free(p->s); memset(p,0,sizeof *p); }

typedef struct { const char *s; int pos, br; char last[1024]; } Sc;
static void blanks(Sc *c){
  for(;;){ while(isspace(c->s[c->pos])) c->pos++; if(c->s[c->pos]=='/'&&c->s[c->pos+1]=='/'){ while(c->s[c->pos]&&c->s[c->pos]!='\n') c->pos++; } else break; }
}
static int tst(Sc *c, const char *a){
  blanks(c); int n=strlen(a), ok=!strncmp(c->s+c->pos,a,n);
  if(ok&&n>0&&(isalnum((unsigned char)a[n-1])||a[n-1]=='_')&&(isalnum((unsigned char)c->s[c->pos+n])||c->s[c->pos+n]=='_')) ok=0;
  if(ok){ memcpy(c->last,a,n+1); c->pos+=n; } return c->br=ok;
}
static int tid(Sc *c){
  blanks(c); int p=c->pos,k=0; if(!isalpha((unsigned char)c->s[p])&&c->s[p]!='_') return c->br=0;
  while(isalnum((unsigned char)c->s[p+k])||c->s[p+k]=='_') k++;
  memcpy(c->last,c->s+p,k); c->last[k]=0; c->pos=p+k; return c->br=1;
}
static int tnum(Sc *c){
  blanks(c); int p=c->pos,k=0; while(isdigit((unsigned char)c->s[p+k])) k++;
  if(!k) return c->br=0;
  if(c->s[p+k]=='.'&&isdigit((unsigned char)c->s[p+k+1])){ k++; while(isdigit((unsigned char)c->s[p+k])) k++; }
  memcpy(c->last,c->s+p,k); c->last[k]=0; c->pos=p+k; return c->br=1;
}
static int tsr(Sc *c){
  blanks(c); int p=c->pos; if(c->s[p]!='\'') return c->br=0; int k=1; while(c->s[p+k]&&c->s[p+k]!='\'') k++;
  if(c->s[p+k]!='\'') return c->br=0;
  k++; memcpy(c->last,c->s+p,k); c->last[k]=0; c->pos=p+k; return c->br=1;
}
typedef struct { int ret,g1,g2; } Frame;
static char *m2run(M2P *p, const char *src){
  Sc c={src,0,0,{0}}; SB o={0}; sb_n(&o,"       ",7);
  Frame st[4096], top={0,-1,-1}; int sp=0, pc=0, done=0, gn1=0, gn2=0; long steps=0;
  while(!done){
    if(++steps>100000000L||pc<0||pc>=p->n){ m2_errpos=c.pos; free(o.s); return NULL; }
    MI in=p->c[pc]; char *a=p->s+in.a; char b[64];
    switch(in.op){
      case M_TST: tst(&c,a); pc++; break;
      case M_ID: tid(&c); pc++; break;
      case M_NUM: tnum(&c); pc++; break;
      case M_SR: tsr(&c); pc++; break;
      case M_SET: c.br=1; pc++; break;
      case M_B: case M_ADR: pc=in.a; break;
      case M_BT: pc=c.br?in.a:pc+1; break;
      case M_BF: pc=!c.br?in.a:pc+1; break;
      case M_BE: if(!c.br){ m2_errpos=c.pos; free(o.s); return NULL; } pc++; break;
      case M_CLL: if(sp>=4096){ m2_errpos=c.pos; free(o.s); return NULL; } st[sp++]=(Frame){pc+1,-1,-1}; pc=in.a; break;
      case M_R: if(!sp) done=1; else pc=st[--sp].ret; break;
      case M_CL: sb_s(&o,a); sb_c(&o,' '); pc++; break;
      case M_CI: sb_s(&o,c.last); pc++; break;
      case M_GN1: { Frame *f=sp?&st[sp-1]:&top; if(f->g1<0) f->g1=gn1++; snprintf(b,64,"A%d ",f->g1); sb_s(&o,b); pc++; break; }
      case M_GN2: { Frame *f=sp?&st[sp-1]:&top; if(f->g2<0) f->g2=gn2++; snprintf(b,64,"B%d ",f->g2); sb_s(&o,b); pc++; break; }
      case M_LB: if(o.n>=7&&!memcmp(o.s+o.n-7,"       ",7)){ o.n-=7; o.s[o.n]=0; } pc++; break;
      case M_OUT: sb_n(&o,"\n       ",8); pc++; break;
      case M_END: done=1; break;
    }
  }
  return o.s;
}
static char *m2must(M2P *p, const char *src){
  char *o=m2run(p,src); if(o) return o;
  char msg[256]; int a=m2_errpos-30; if(a<0) a=0;
  fprintf(stderr,"Meta II erreur a l'offset %d pres de: %.60s\n",m2_errpos,src+a);
  snprintf(msg,256,"echec Meta II offset %d",m2_errpos); die(msg); return NULL;
}
static void prog_init(Prog *g){ memset(g,0,sizeof *g); }
static void prog_free(Prog *g){ free(g->p); free(g->r); memset(g,0,sizeof *g); }
static int preg(Prog *g, const char *s, int create){
  for(int i=0;i<g->nr;i++) if(!strcmp(g->r[i].name,s)) return i;
  if(!create) return -1;
  if(g->nr==g->cr){ g->cr=g->cr?g->cr*2:32; g->r=xrealloc(g->r,g->cr*sizeof(Sym)); }
  int i=g->nr++; memset(&g->r[i],0,sizeof(Sym)); snprintf(g->r[i].name,32,"%s",s); g->r[i].off=i; return i;
}
static int isnum(const char *s){ char *e; if(!*s) return 0; strtol(s,&e,10); return *e==0; }
static int ttok(const char **s, char *b, int n){
  for(;;){ while(isspace((unsigned char)**s)) (*s)++; if(**s==';'){ while(**s&&**s!='\n') (*s)++; } else break; }
  if(!**s) return 0;
  int k=0;
  if(**s=='('||**s==')'){ b[k++]=**s; (*s)++; }
  else while(**s&&!isspace((unsigned char)**s)&&**s!='('&&**s!=')'&&**s!=';'){ if(k<n-1) b[k++]=**s; (*s)++; }
  b[k]=0; return 1;
}
static void push_ins(Prog *g, Ins in){
  if(g->n==g->cn){ g->cn=g->cn?g->cn*2:64; g->p=xrealloc(g->p,g->cn*sizeof(Ins)); }
  g->p[g->n++]=in;
}
static int pool_ref(Pool *p, const char *s){
  if(isnum(s)) return PRAW|atoi(s);
  int i=ps_find(p,s); if(i<0){ fprintf(stderr,"symbole pool absent: %s\n",s); die("pool_ref"); } return i;
}
static void assemble(Pool *p, const char *src, Prog *g){
  prog_init(g); Prog raw; prog_init(&raw); const char *s=src; char op[64],d[64],a[64],b[64],t[64];
  const char *ops[]={"ld","st","dot","add","sub","relu","sqr"};
  while(ttok(&s,t,64)){
    if(!strcmp(t,")")) continue;
    if(strcmp(t,"(")){ fprintf(stderr,"assembleur attend '(', lu %s\n",t); die("syntaxe asm"); }
    if(!ttok(&s,op,64)) die("op manquant");
    int oi=-1; for(int j=0;j<7;j++) if(!strcmp(op,ops[j])) oi=j+1;
    if(oi<0){ fprintf(stderr,"opcode inconnu: %s\n",op); die("asm op"); }
    if(!ttok(&s,d,64)||!ttok(&s,a,64)) die("operandes manquants");
    if(!ttok(&s,b,64)) die("3e operande manquant");
    if(!strcmp(b,")")){ strcpy(b,"0"); }
    else if(!ttok(&s,t,64)||strcmp(t,")")) die("')' attendu");
    Ins in={oi,0,0,0,0,0};
    if(oi==O_LD){
      in.d=preg(&raw,d,1); in.a=pool_ref(p,a); in.b=atoi(b); in.ra=in.rb=0;
      if(in.b<0||((in.a&PRAW)&&in.b<=0)) die("longueur ld invalide");
    } else if(oi==O_ST){
      in.d=pool_ref(p,d); in.a=preg(&raw,a,1); in.ra=1; in.b=atoi(b); in.rb=0;
    } else {
      in.d=preg(&raw,d,1);
      if(isnum(a)){ in.a=atoi(a); in.ra=0; } else { in.a=preg(&raw,a,1); in.ra=1; }
      if(isnum(b)){ in.b=atoi(b); in.rb=0; } else { in.b=preg(&raw,b,1); in.rb=1; }
      if(oi==O_DOT&&!in.ra) die("dot requiert matrice en registre");
    }
    push_ins(&raw,in);
  }
  int nr=raw.nr, out_raw=preg(&raw,"OUT",0); raw.raw_n=raw.n;
  int *lw=xrealloc(NULL,nr*sizeof(int)), *al=xrealloc(NULL,nr*sizeof(int));
  for(int i=0;i<nr;i++){ lw[i]=-1; al[i]=-1; }
  for(int i=0;i<raw.n;i++) if(raw.p[i].op!=O_ST) lw[raw.p[i].d]=i;
  for(int i=0;i<raw.n;i++){
    Ins q=raw.p[i];
    if(q.ra){ while(al[q.a]>=0) q.a=al[q.a]; }
    if(q.rb){ while(al[q.b]>=0) q.b=al[q.b]; }
    if(q.op==O_ADD&&q.ra&&!q.rb&&q.b==0&&q.d!=out_raw&&lw[q.a]<=i){
      if(q.a!=q.d) al[q.d]=q.a;
      continue;
    }
    push_ins(g,q); if(q.op!=O_ST) al[q.d]=-1;
  }
  for(int i=0;i<raw.nr;i++) raw.r[i].off=i;
  g->r=raw.r; g->nr=raw.nr; g->cr=raw.cr; raw.r=NULL; raw.nr=raw.cr=0; g->raw_n=raw.raw_n;
  g->out_r=preg(g,"OUT",0); if(g->out_r<0) g->out_r=0;
  free(lw); free(al); prog_free(&raw);
}
static void prog_save(Prog *g, const char *fn){
  FILE *f=fopen(fn,"wb"); if(!f) die("prog_save"); int h[5]={0x47564D31,g->n,g->nr,g->out_r,g->raw_n};
  fwrite(h,sizeof(int),5,f); fwrite(g->p,sizeof(Ins),g->n,f); fclose(f);
}
static void prog_load(Prog *g, const char *fn){
  FILE *f=fopen(fn,"rb"); if(!f) die("prog_load"); int h[5];
  if(fread(h,4,5,f)!=5||h[0]!=0x47564D31) die("prog entete");
  prog_init(g);
  g->n=g->cn=h[1]; g->nr=h[2]; g->out_r=h[3]; g->raw_n=h[4]; g->p=xrealloc(NULL,g->n*sizeof(Ins));
  if(fread(g->p,sizeof(Ins),g->n,f)!=(size_t)g->n) die("prog tronque");
  fclose(f);
}

static void vec_grow(Vec *v, int n){
  if(v->c<n){ int c=v->c?v->c*2:16; while(c<n) c*=2; v->x=xrealloc(v->x,c*sizeof(F)); v->c=c; }
}
static Vec *vprep(VM *m, int r, int n){ vec_grow(&m->r[r],n); m->r[r].n=n; return &m->r[r]; }
static void vm_init(VM *m, int nr, F *P, const Sym *sy, int tape){
  memset(m,0,sizeof *m); m->nreg=nr; m->r=xcalloc(nr,sizeof(Vec)); m->rt=xcalloc(nr,sizeof(int)); m->rg=xcalloc(nr,sizeof(int));
  m->P=P; m->sy=sy; m->tape_on=tape;
}
static void vm_free(VM *m){
  for(int i=0;i<m->nreg;i++) free(m->r[i].x);
  free(m->r); free(m->sc.x); free(m->rt); free(m->rg); free(m->t); free(m->val); free(m->adj); memset(m,0,sizeof *m);
}
static int tnode(VM *m, int op, int n){
  if(m->nt==m->ntc){ m->ntc=m->ntc?m->ntc*2:256; m->t=xrealloc(m->t,m->ntc*sizeof(Node)); }
  if(m->na+n>m->pac){ int c=m->pac?m->pac*2:4096; while(c<m->na+n) c*=2; m->val=xrealloc(m->val,c*sizeof(F)); m->adj=xrealloc(m->adj,c*sizeof(F)); m->pac=c; }
  int k=m->nt++, vo=m->na; m->na+=n;
  m->t[k]=(Node){op,-1,-1,n,n,n,vo,-1,0,0}; memset(m->adj+vo,0,n*sizeof(F)); return k;
}
static int leaf(VM *m, int r){
  if(m->rg[r]==m->gen) return m->rt[r];
  Vec *v=&m->r[r]; int n=v->n>0?v->n:1, k=tnode(m,O_LEAF,n);
  memcpy(m->val+m->t[k].vo,v->x,n*sizeof(F)); m->rt[r]=k; m->rg[r]=m->gen; return k;
}
static void vm_run(VM *m, Prog *g){
  for(int pc=0;pc<g->n;pc++){
    Ins in=g->p[pc]; int tl=-1, tr=-1;
    if(m->tape_on){ if(in.ra) tl=leaf(m,in.a); if(in.rb) tr=leaf(m,in.b); }
    if(in.op==O_LD){
      int po, n;
      if(in.a&PRAW){ po=in.a&~PRAW; n=in.b; } else { const Sym *s=&m->sy[in.a]; po=s->off<0?m->cur-s->off-1:s->off; n=in.b?in.b:s->n; }
      Vec *d=vprep(m,in.d,n); F *x=d->x; F * __restrict p=m->P+po;
      VEC for(int i=0;i<n;i++) x[i]=p[i];
      if(m->tape_on){ int k=tnode(m,O_LD,n); memcpy(m->val+m->t[k].vo,x,n*sizeof(F)); m->t[k].po=po; m->rt[in.d]=k; m->rg[in.d]=m->gen; }
    } else if(in.op==O_ST){
      int po=(in.d&PRAW)?(in.d&~PRAW):(m->sy[in.d].off<0?m->cur-m->sy[in.d].off-1:m->sy[in.d].off);
      Vec *s=&m->r[in.a]; int n=in.b?in.b:s->n; F * __restrict p=m->P+po, *x=s->x;
      VEC for(int i=0;i<n;i++) p[i]=x[i];
    } else if(in.op==O_DOT){
      Vec *va=&m->r[in.a], *vb=in.rb?&m->r[in.b]:NULL; int k=vb?vb->n:1, n=vb?(va->n/k):va->n;
      if(!vb&&k!=1) die("dot scalaire");
      if(vb&&va->n%k) die("dot dimensions non multiples");
      if(n<1) die("dot vide");
      vec_grow(&m->sc,n); F *o=m->sc.x, *a=va->x, *b=vb?vb->x:NULL; F cb=in.b;
      if(vb){ for(int i=0;i<n;i++){ F s=0; VECSUM for(int j=0;j<k;j++) s+=a[i*k+j]*b[j]; o[i]=s; } }
      else { VEC for(int i=0;i<n;i++) o[i]=a[i]*cb; }
      Vec *d=vprep(m,in.d,n); memcpy(d->x,o,n*sizeof(F));
      if(m->tape_on){ int q=tnode(m,O_DOT,n); memcpy(m->val+m->t[q].vo,o,n*sizeof(F)); m->t[q].l=tl; m->t[q].r=tr; m->t[q].nl=va->n; m->t[q].nr=k; m->t[q].cb=cb; m->rt[in.d]=q; m->rg[in.d]=m->gen; }
    } else {
      Vec *va=in.ra?&m->r[in.a]:NULL; int na=va?va->n:1, nb=in.rb?m->r[in.b].n:1, n=in.op==O_RELU||in.op==O_SQR?na:(na>nb?na:nb);
      if(in.op!=O_RELU&&in.op!=O_SQR&&na!=nb&&na!=1&&nb!=1) die("broadcast incompatible");
      Vec *d=vprep(m,in.d,n); F *x=d->x, *a=va?va->x:NULL, *b=in.rb?m->r[in.b].x:NULL; F ca=in.a, cb=in.b, a0=a?a[0]:ca, b0=b?b[0]:cb;
      if(in.op==O_ADD){ VEC for(int i=0;i<n;i++) x[i]=(na==1?a0:a[i])+(nb==1?b0:b[i]); }
      else if(in.op==O_SUB){ VEC for(int i=0;i<n;i++) x[i]=(na==1?a0:a[i])-(nb==1?b0:b[i]); }
      else if(in.op==O_RELU){ VEC for(int i=0;i<n;i++){ F v=na==1?a0:a[i]; x[i]=v>0?v:0; } }
      else if(in.op==O_SQR){ VEC for(int i=0;i<n;i++){ F v=na==1?a0:a[i]; x[i]=v*v; } }
      if(m->tape_on){ int q=tnode(m,in.op,n); memcpy(m->val+m->t[q].vo,x,n*sizeof(F)); m->t[q].l=tl; m->t[q].r=tr; m->t[q].nl=na; m->t[q].nr=nb; m->rt[in.d]=q; m->rg[in.d]=m->gen; }
    }
  }
}
static void tape_bwd(VM *m, int root, F seed){
  if(root<0) return;
  Node *rn=&m->t[root]; F *gr=m->adj+rn->vo;
  VEC for(int i=0;i<rn->n;i++) gr[i]=seed;
  for(int q=m->nt-1;q>=0;q--){
    Node e=m->t[q]; F *g=m->adj+e.vo;
    if(e.op==O_LD){
      if(m->G&&e.po>=m->pbase&&e.po+e.n<=m->pbase+m->psize){ F * __restrict ga=m->G+e.po-m->pbase; VEC for(int i=0;i<e.n;i++) ga[i]+=g[i]; }
    } else if(e.op==O_ADD||e.op==O_SUB){
      F sg=e.op==O_SUB?-1:1;
      if(e.l>=0){ F * __restrict al=m->adj+m->t[e.l].vo; if(e.nl==e.n){ VEC for(int i=0;i<e.n;i++) al[i]+=g[i]; } else if(e.nl==1){ F s=0; VECSUM for(int i=0;i<e.n;i++) s+=g[i]; al[0]+=s; } }
      if(e.r>=0){ F * __restrict ar=m->adj+m->t[e.r].vo; if(e.nr==e.n){ VEC for(int i=0;i<e.n;i++) ar[i]+=sg*g[i]; } else if(e.nr==1){ F s=0; VECSUM for(int i=0;i<e.n;i++) s+=sg*g[i]; ar[0]+=s; } }
    } else if(e.op==O_DOT){
      int mm=e.n,k=e.nr; F *xl=e.l>=0?m->val+m->t[e.l].vo:NULL, *xr=e.r>=0?m->val+m->t[e.r].vo:NULL;
      if(e.l>=0){ F * __restrict al=m->adj+m->t[e.l].vo; if(xr){ for(int i=0;i<mm;i++){ F gi=g[i]; VEC for(int j=0;j<k;j++) al[i*k+j]+=gi*xr[j]; } } else { for(int i=0;i<mm;i++){ F gi=g[i]; VEC for(int j=0;j<k;j++) al[i*k+j]+=gi*e.cb; } } }
      if(e.r>=0&&xl){ F * __restrict ar=m->adj+m->t[e.r].vo; for(int i=0;i<mm;i++){ F gi=g[i]; VEC for(int j=0;j<k;j++) ar[j]+=gi*xl[i*k+j]; } }
    } else if(e.op==O_RELU){ if(e.l>=0){ F * __restrict al=m->adj+m->t[e.l].vo, *xl=m->val+m->t[e.l].vo; VEC for(int i=0;i<e.n;i++) al[i]+=g[i]*(xl[i]>0); } }
    else if(e.op==O_SQR){ if(e.l>=0){ F * __restrict al=m->adj+m->t[e.l].vo, *xl=m->val+m->t[e.l].vo; VEC for(int i=0;i<e.n;i++) al[i]+=2*xl[i]*g[i]; } }
  }
}
static F sample_pass(Pool *P, Prog *g, VM *m, int s, F seed){
  m->P=P->P; m->sy=P->sy; m->cur=P->data_off+s*2*P->d; if(m->tape_on){ m->nt=0; m->na=0; m->gen++; }
  vm_run(m,g); Vec o=m->r[g->out_r]; F sse=0; for(int i=0;i<o.n;i++) sse+=o.x[i];
  if(m->tape_on&&seed!=0) tape_bwd(m,m->rg[g->out_r]==m->gen?m->rt[g->out_r]:-1,seed);
  return sse;
}
static F batch_loss_grad(Pool *P, Prog *g, int start, int n, F *gout){
  VM m; vm_init(&m,g->nr,P->P,P->sy,1); m.G=gout; m.pbase=P->pbase; m.psize=P->np;
  if(gout) memset(gout,0,P->np*sizeof(F));
  F sse=0; F sc=gout?1.0/(n*P->d):0;
  for(int i=0;i<n;i++) sse+=sample_pass(P,g,&m,start+i,sc);
  vm_free(&m); return sse/(n*P->d);
}

typedef struct { char op[16]; int d, a, b; } Nope;
static F dense_fwd(Pool *P, const F *x, F *h, F *y){
  int d=P->d, hh=P->h; F *W1=P->P+P->sy[0].off, *b1=P->P+P->sy[1].off, *W2=P->P+P->sy[2].off, *b2=P->P+P->sy[3].off;
  for(int i=0;i<hh;i++){ F s=b1[i]; for(int j=0;j<d;j++) s+=W1[i*d+j]*x[j]; h[i]=s>0?s:0; }
  F sse=0; for(int i=0;i<d;i++){ F s=b2[i]; for(int j=0;j<hh;j++) s+=W2[i*hh+j]*h[j]; y[i]=s; }
  return sse;
}
static F eval_split(Pool *P, Prog *g, int start, int n, VM *evm, F *r2){
  evm->tape_on=0; F mt[64]={0}, sst[64]={0}, ssef[64]={0}, sse=0; int d=P->d;
  for(int s=0;s<n;s++){ sample_pass(P,g,evm,start+s,0); F *t=evm->P+P->data_off+(start+s)*2*d+d; for(int j=0;j<d;j++) mt[j]+=t[j]; }
  for(int j=0;j<d;j++) mt[j]/=n;
  for(int s=0;s<n;s++){
    sample_pass(P,g,evm,start+s,0); F *o=evm->r[g->out_r].x, *t=evm->P+P->data_off+(start+s)*2*d+d;
    for(int j=0;j<d;j++){ ssef[j]+=o[j]; F e=t[j]-mt[j]; sst[j]+=e*e; sse+=o[j]; }
  }
  if(r2) for(int j=0;j<d;j++) r2[j]=sst[j]>0?1-ssef[j]/sst[j]:0;
  return sse/(n*d);
}
static void init_weights(Pool *P, int ntrain, uint64_t seed){
  Rng r={seed*6364136223846793005ULL+1442695040888963407ULL}; int d=P->d,h=P->h,np=P->np;
  F *W1=P->P+P->sy[0].off, *b1=P->P+P->sy[1].off, *W2=P->P+P->sy[2].off, *b2=P->P+P->sy[3].off;
  for(int i=0;i<h*d;i++) W1[i]=rn(&r)*sqrt(1.0/d);
  for(int i=0;i<h;i++) b1[i]=0.5;
  for(int i=0;i<d*h;i++) W2[i]=rn(&r)*sqrt(1.0/h);
  for(int i=0;i<d;i++) b2[i]=0;
  for(int s=0;s<ntrain;s++){ F *x=P->P+P->data_off+s*2*d; for(int j=0;j<d;j++) b2[j]+=x[j]/ntrain; }
  memset(P->P+P->abase,0,2*np*sizeof(F));
}
static TRes train_run(Pool *P, Prog *g, int ntrain, int nval, int epochs, int val_every, int T, uint64_t seed, FILE *hf, int slabel){
  init_weights(P,ntrain,seed); int np=P->np, d=P->d;
  int gs=(np+15)&~15;
  F *Gall=xcalloc((size_t)T*gs,sizeof(F)), *Lall=xcalloc(16*T,sizeof(F)), *ls=xcalloc(epochs+1,sizeof(F)), *bestw=xrealloc(NULL,np*sizeof(F));
  F bestval=1e300; int bestep=0; VM valm; vm_init(&valm,g->nr,P->P,P->sy,0); valm.tape_on=0;
  double beta1=0.9, beta2=0.999, lr=0.01, eps=1e-8;
  #pragma omp parallel num_threads(T)
  {
    int tid=omp_get_thread_num(); VM m; vm_init(&m,g->nr,P->P,P->sy,1);
    m.G=Gall+(size_t)tid*gs; m.pbase=P->pbase; m.psize=np;
    for(int ep=1;ep<=epochs;ep++){
      F loc=0; memset(m.G,0,gs*sizeof(F)); F sc=1.0/(ntrain*d);
      #pragma omp for schedule(static)
      for(int i=0;i<ntrain;i++) loc+=sample_pass(P,g,&m,i,sc); Lall[16*tid]=loc;
      if(hf&&(ep==1||ep%val_every==0||ep==epochs)){ _Pragma("omp barrier") }
      #pragma omp single
      {
        F tot=0; for(int t=0;t<T;t++) tot+=Lall[16*t]; ls[ep]=tot/(ntrain*d);
        if(ep==1||ep%val_every==0||ep==epochs){
          F vl=nval>0?eval_split(P,g,ntrain,nval,&valm,NULL):ls[ep];
          if(vl<bestval){ bestval=vl; bestep=ep; memcpy(bestw,P->P+P->pbase,np*sizeof(F)); }
          if(hf) fprintf(hf,"%d,%d,%.12g,%.12g\n",slabel,ep,ls[ep],vl);
        }
      }
      F alpha=lr*sqrt(1-pow(beta2,ep))/(1-pow(beta1,ep));
      #pragma omp for schedule(static)
      for(int p=0;p<np;p++){
        F *mo=P->P+P->abase+p, *vo=P->P+P->abase+np+p, gg=0; for(int t=0;t<T;t++) gg+=Gall[(size_t)t*gs+p];
        *mo=beta1*(*mo)+(1-beta1)*gg; *vo=beta2*(*vo)+(1-beta2)*gg*gg;
        P->P[P->pbase+p]-=alpha*(*mo)/(sqrt(*vo)+eps);
      }
    }
    vm_free(&m);
  }
  memcpy(P->P+P->pbase,bestw,np*sizeof(F));
  TRes r={bestval,ls[epochs],nval>0?eval_split(P,g,ntrain,nval,&valm,NULL):bestval,bestep};
  free(Gall); free(Lall); free(ls); free(bestw); vm_free(&valm); return r;
}

static int iris_rows(const char *fn, F *X, int *y){
  FILE *f=fopen(fn,"r"); if(!f){ perror(fn); exit(1); } int n=0;
  while(n<200&&fscanf(f,"%lf,%lf,%lf,%lf,%d",&X[n*4],&X[n*4+1],&X[n*4+2],&X[n*4+3],&y[n])==5) n++;
  fclose(f); return n;
}
static void iris_setup(Pool *P, const char *csv){
  F X[200*4]; int y[200], n=iris_rows(csv,X,y), ord[150];
  int tr[102], va[24], te[24];
  for(int c=0;c<3;c++){
    int idx[64],m=0; for(int i=0;i<n;i++) if(y[i]==c) idx[m++]=i;
    Rng rc={4242ULL+(uint64_t)c*99}; for(int i=m-1;i>0;i--){ int j=(int)(r64(&rc)%(uint64_t)(i+1)), t=idx[i]; idx[i]=idx[j]; idx[j]=t; }
    for(int j=0;j<34;j++) tr[c*34+j]=idx[j];
    for(int j=0;j<8;j++){ va[c*8+j]=idx[34+j]; te[c*8+j]=idx[42+j]; }
  }
  int p=0; for(int i=0;i<102;i++) ord[p++]=tr[i]; for(int i=0;i<24;i++) ord[p++]=va[i]; for(int i=0;i<24;i++) ord[p++]=te[i];
  pool_base(P,4,2,n); F mn[4]={1e9,1e9,1e9,1e9}, mx[4]={-1e9,-1e9,-1e9,-1e9};
  for(int i=0;i<102;i++) for(int j=0;j<4;j++){ F v=X[ord[i]*4+j]; if(v<mn[j]) mn[j]=v; if(v>mx[j]) mx[j]=v; }
  for(int j=0;j<4;j++){ P->P[P->norm_off+j]=mn[j]; P->P[P->norm_off+4+j]=1.0/(mx[j]-mn[j]); }
  FILE *sf=fopen("build/split.csv","w"); fprintf(sf,"pos,orig,label,split\n");
  for(int i=0;i<n;i++){
    int o=ord[i]; F *rec=P->P+P->data_off+i*8;
    for(int j=0;j<4;j++){ F z=(X[o*4+j]-mn[j])/(mx[j]-mn[j]); rec[j]=z; rec[4+j]=z; }
    P->P[P->label_off+i]=y[o]; fprintf(sf,"%d,%d,%d,%d\n",i,o,y[o],i<102?0:i<126?1:2);
  }
  fclose(sf);
}
static void synth_fill(Pool *P, uint64_t seed){
  Rng r={seed+99}; int d=P->d;
  for(int s=0;s<P->N;s++){ F *rec=P->P+P->data_off+s*2*d; for(int j=0;j<d;j++){ F v=rn(&r); rec[j]=v; rec[d+j]=v; } }
}

typedef struct { M2P m0, m1, kk, kl; Prog pk, pref; char *s1, *kasm; int fixed, canon, rt_k, rt_vm; } Built;
static int canon_eq(const char *a, const char *b){
  while(*a&&*b){
    while(*a==' '||*a=='\t'||*a=='\n'||*a=='\r') a++;
    while(*b==' '||*b=='\t'||*b=='\n'||*b=='\r') b++;
    if(!*a||!*b) break;
    if(*a!=*b) return 0;
    a++; b++;
  }
  while(isspace((unsigned char)*a)) a++;
  while(isspace((unsigned char)*b)) b++;
  return !*a&&!*b;
}
static void build_all(Built *B){
  memset(B,0,sizeof *B); ensure_build();
  char *boot=slurp("boot.m2s"), *ms=slurp("meta2.meta");
  m2init(&B->m0); m2asm(boot,&B->m0);
  B->s1=m2must(&B->m0,ms); m2init(&B->m1); m2asm(B->s1,&B->m1);
  char *s2=m2must(&B->m1,ms); B->fixed=!strcmp(B->s1,s2); B->canon=canon_eq(B->s1,boot);
  save_text("build/meta2.s1",B->s1); save_text("build/meta2.s2",s2); free(s2);
  char *ks=slurp("k.meta"), *kout=m2must(&B->m1,ks); save_text("build/kcompiler.m2s",kout); free(kout);
  char *kcs=slurp("build/kcompiler.m2s"); m2init(&B->kk); m2asm(kcs,&B->kk); free(kcs); m2save(&B->kk,"build/kcompiler.m2");
  m2load(&B->kl,"build/kcompiler.m2"); char *mk=slurp("model.k");
  char *a1=m2must(&B->kk,mk), *a2=m2must(&B->kl,mk); B->rt_k=!strcmp(a1,a2); save_text("build/model.vm.s",a1); B->kasm=a1;
  Pool tp; pool_base(&tp,4,2,150); assemble(&tp,a1,&B->pk); prog_save(&B->pk,"build/model.vm");
  Prog pr; prog_load(&pr,"build/model.vm");
  B->rt_vm=(pr.n==B->pk.n&&pr.nr==B->pk.nr&&pr.out_r==B->pk.out_r); if(B->rt_vm){ for(int i=0;i<pr.n;i++) if(memcmp(&pr.p[i],&B->pk.p[i],sizeof(Ins))) B->rt_vm=0; }
  pool_free(&tp); prog_free(&pr);
  char *rsa=slurp("ref.asm"); Pool refp; pool_base(&refp,4,2,150); assemble(&refp,rsa,&B->pref); pool_free(&refp); free(rsa);
  metric_i("m2_meta_instr",B->m0.n); metric_i("m2_k_instr",B->kk.n);
  metric_i("m2_k_bc_bytes",(long long)(B->kk.n*sizeof(MI)+B->kk.ns+12));
  metric_i("vm_instr_raw",B->pk.raw_n); metric_i("vm_instr_opt",B->pk.n);
  metric_i("vm_ref_instr",B->pref.n); metric_i("vm_bc_bytes",(long long)(B->pk.n*sizeof(Ins)+20));
  free(a2); free(boot); free(ms); free(ks); free(mk);
}
static void clean_built(Built *B){ m2free(&B->m0); m2free(&B->m1); m2free(&B->kk); m2free(&B->kl); prog_free(&B->pk); prog_free(&B->pref); free(B->s1); free(B->kasm); }

static F num_grad_check(Pool *P, Prog *g, int start, int n, F *rel_out){
  int np=P->np; F *ga=xrealloc(NULL,np*sizeof(F)), *gg=xrealloc(NULL,np*sizeof(F)); batch_loss_grad(P,g,start,n,ga);
  F mxr=0, mxa=0, eps=1e-6; F *p=P->P+P->pbase;
  for(int i=0;i<np;i++){
    F v=p[i]; p[i]=v+eps; F lp=batch_loss_grad(P,g,start,n,NULL); p[i]=v-eps; F lm=batch_loss_grad(P,g,start,n,NULL); p[i]=v;
    F gn=(lp-lm)/(2*eps), ae=fabs(ga[i]-gn), re=ae/fmax(1e-8,0.5*(fabs(ga[i])+fabs(gn))); if(ae>mxa) mxa=ae; if(re>mxr) mxr=re;
  }
  if(rel_out) *rel_out=mxa;
  free(ga); free(gg); return mxr;
}
static int cmd_test(void){
  metrics_clear(); Built B; build_all(&B); int ok=1;
  metric_i("meta2_fixed_point",B.fixed); metric_i("meta2_canon",B.canon); metric_i("kcompiler_roundtrip",B.rt_k); metric_i("vm_bin_roundtrip",B.rt_vm);
  ok&=B.fixed&&B.canon&&B.rt_k&&B.rt_vm;
  Pool U; pool_base(&U,4,2,8);
  F mv[12]={1,2,3,4, 0,-1,2,1, 5,0,-1,2}, vv[4]={2,1,0,-1};
  int mo=palloc(&U,12); ps_add(&U,"MAT",mo,12); memcpy(U.P+mo,mv,sizeof mv);
  int vo=palloc(&U,4); ps_add(&U,"V4",vo,4); memcpy(U.P+vo,vv,sizeof vv);
  int qo=palloc(&U,3); ps_add(&U,"DST",qo,3);
  const char *ut="(ld m MAT 0)\n(ld v V4 0)\n(dot d m v)\n(add d d 2)\n(relu r d 0)\n(sqr s r 0)\n(sub z 10 s)\n(ld w V4 2)\n(add q s 2)\n(st DST q 0)\n(ld OUT DST 0)\n";
  Prog ug; assemble(&U,ut,&ug); VM um; vm_init(&um,ug.nr,U.P,U.sy,0); um.cur=U.data_off; vm_run(&um,&ug);
  F exp[3]={6,2,102}, e0=0; for(int i=0;i<3;i++){ e0=fmax(e0,fabs(um.r[ug.out_r].x[i]-exp[i])); e0=fmax(e0,fabs(U.P[qo+i]-exp[i])); }
  metric_d("unit_vm_err",e0); ok&=e0<1e-12&&um.r[preg(&ug,"m",0)].n==12&&um.r[preg(&ug,"d",0)].n==3&&um.r[preg(&ug,"w",0)].n==2; vm_free(&um); prog_free(&ug); pool_free(&U);

  Pool P; iris_setup(&P,"data/iris.csv"); pool_save(&P,"build/iris_init.pool");
  Pool PL; pool_load(&PL,"build/iris_init.pool"); int plr=(PL.pl==P.pl&&PL.np==P.np&&PL.d==P.d&&!memcmp(PL.P,P.P,P.pl*sizeof(F))); pool_free(&PL);
  metric_i("pool_bin_roundtrip",plr); ok&=plr;
  VM v1,v2; vm_init(&v1,B.pk.nr,P.P,P.sy,1); vm_init(&v2,B.pref.nr,P.P,P.sy,1); v1.pbase=v2.pbase=P.pbase; v1.psize=v2.psize=P.np;
  F cdo=0; for(int s=0;s<5;s++){ sample_pass(&P,&B.pk,&v1,s,0); sample_pass(&P,&B.pref,&v2,s,0); for(int j=0;j<4;j++) cdo=fmax(cdo,fabs(v1.r[B.pk.out_r].x[j]-v2.r[B.pref.out_r].x[j])); }
  F *g1=xcalloc(P.np,sizeof(F)), *g2=xcalloc(P.np,sizeof(F));
  v1.G=g1; v2.G=g2; for(int s=0;s<5;s++){ sample_pass(&P,&B.pk,&v1,s,0.1); sample_pass(&P,&B.pref,&v2,s,0.1); }
  F cdg=0; for(int i=0;i<P.np;i++) cdg=fmax(cdg,fabs(g1[i]-g2[i])); free(g1); free(g2); vm_free(&v1); vm_free(&v2);
  F gae=0, gre=num_grad_check(&P,&B.pk,0,10,&gae);
  metric_d("compiler_diff_out",cdo); metric_d("compiler_diff_grad",cdg); metric_d("grad_max_abs",gae); metric_d("grad_max_rel",gre);
  ok&=cdo<1e-12&&cdg<1e-12&&gre<1e-7;
  F mdiff=0, h[16],y[16]; VM im; vm_init(&im,B.pk.nr,P.P,P.sy,0);
  for(int s=0;s<20;s++){ F *x=P.P+P.data_off+s*8; dense_fwd(&P,x,h,y); F sse=0; for(int j=0;j<4;j++){ F e=y[j]-x[4+j]; sse+=e*e; } F vs=sample_pass(&P,&B.pk,&im,s,0); mdiff=fmax(mdiff,fabs(sse-vs)); }
  vm_free(&im); metric_d("vm_math_mse_diff",mdiff); ok&=mdiff<1e-12;

  Pool G, G0; pool_base(&G,6,3,40); synth_fill(&G,42); pool_copy(&G0,&G);
  F ggerr=num_grad_check(&G,&B.pk,0,8,&gae); int gnp=G.np;
  VM ev; vm_init(&ev,B.pk.nr,G0.P,G0.sy,0); F l0=eval_split(&G0,&B.pk,32,8,&ev,NULL);
  train_run(&G,&B.pk,32,8,400,20,2,7,NULL,0); F l1=eval_split(&G,&B.pk,32,8,&ev,NULL);
  metric_d("gen_6_3_6_grad_rel",ggerr); metric_d("gen_6_3_6_val0",l0); metric_d("gen_6_3_6_val1",l1); metric_i("gen_6_3_6_np",gnp);
  ok&=ggerr<1e-7&&l1<l0*0.5;
  pool_free(&G0); vm_free(&ev); pool_free(&G); pool_free(&P); clean_built(&B);
  printf("tests %s (unit=%g comp_out=%g comp_grad=%g grad_rel=%g fixed=%d)\n",ok?"OK":"ECHEC",e0,cdo,cdg,gre,B.fixed);
  return ok?0:1;
}

static void write_latent(Pool *P, Prog *g){
  FILE *f=fopen("build/latent.csv","w"); fprintf(f,"pos,label,split,h1,h2,p0,p1,p2,p3,t0,t1,t2,t3\n");
  VM im; vm_init(&im,g->nr,P->P,P->sy,0); F h[64],y[64];
  for(int s=0;s<P->N;s++){
    F *x=P->P+P->data_off+s*2*P->d; dense_fwd(P,x,h,y); int lab=(int)P->P[P->label_off+s]; int sp=s<102?0:s<126?1:2;
    fprintf(f,"%d,%d,%d,%.10g,%.10g",s,lab,sp,h[0],h[1]); for(int j=0;j<4;j++) fprintf(f,",%.10g",y[j]); for(int j=0;j<4;j++) fprintf(f,",%.10g",x[4+j]); fprintf(f,"\n");
  }
  fclose(f); vm_free(&im);
}
static int cmd_train(int T){
  Built B; build_all(&B); Pool base; iris_setup(&base,"data/iris.csv");
  int epochs=getenv("PICOFORGE_EPOCHS")?atoi(getenv("PICOFORGE_EPOCHS")):8000, seeds=getenv("PICOFORGE_SEEDS")?atoi(getenv("PICOFORGE_SEEDS")):16, ntr=102, nva=24;
  double tstart=now_s();
  FILE *hf=fopen("build/history.csv","w"); fprintf(hf,"seed,epoch,train_mse,val_mse\n");
  FILE *sf=fopen("build/seeds.csv","w"); fprintf(sf,"seed,best_ep,best_val,train_mse,val_mse,test_mse,r2mean\n");
  Pool best; int have=0; F bestv=1e300; int bestseed=-1;
  for(int s=0;s<seeds;s++){
    Pool ps; pool_copy(&ps,&base); TRes r=train_run(&ps,&B.pk,ntr,nva,epochs,20,T,s,hf,s);
    VM ev; vm_init(&ev,B.pk.nr,ps.P,ps.sy,0); F r2[4]; F te=eval_split(&ps,&B.pk,126,24,&ev,r2), trm=eval_split(&ps,&B.pk,0,ntr,&ev,NULL), vam=eval_split(&ps,&B.pk,ntr,nva,&ev,NULL);
    F r2m=0; for(int j=0;j<4;j++) r2m+=r2[j]/4; vm_free(&ev);
    fprintf(sf,"%d,%d,%.12g,%.12g,%.12g,%.12g,%.6g\n",s,r.best_ep,r.best_val,trm,vam,te,r2m);
    fprintf(stderr,"seed %d best_ep=%d val=%.6g test=%.6g\n",s,r.best_ep,r.best_val,te);
    if(r.best_val<bestv){ bestv=r.best_val; bestseed=s; if(have) pool_free(&best); pool_copy(&best,&ps); have=1; }
    pool_free(&ps);
  }
  fclose(hf); fclose(sf); pool_save(&best,"build/iris_best.pool");
  VM ev; vm_init(&ev,B.pk.nr,best.P,best.sy,0); F rtr[4],rva[4],rte[4];
  F mtr=eval_split(&best,&B.pk,0,ntr,&ev,rtr), mva=eval_split(&best,&B.pk,ntr,nva,&ev,rva), mte=eval_split(&best,&B.pk,126,24,&ev,rte);
  metric_i("best_seed",bestseed); metric_d("iris_train_mse",mtr); metric_d("iris_val_mse",mva); metric_d("iris_test_mse",mte);
  for(int j=0;j<4;j++){ char k[32]; snprintf(k,32,"iris_test_r2_%d",j); metric_d(k,rte[j]); snprintf(k,32,"iris_train_r2_%d",j); metric_d(k,rtr[j]); snprintf(k,32,"iris_val_r2_%d",j); metric_d(k,rva[j]); }
  F *lbest=best.P+best.pbase; (void)lbest;
  FILE *wf=fopen("build/weights.csv","w"); const char *wn[4]={"W1","B1","W2","B2"};
  for(int q=0;q<4;q++){ F *w=best.P+best.sy[q].off; for(int j=0;j<best.sy[q].n;j++) fprintf(wf,"%s,%d,%.17g\n",wn[q],j,w[j]); } fclose(wf);
  write_latent(&best,&B.pk);
  FILE *nf=fopen("build/norm.txt","w"); for(int j=0;j<4;j++) fprintf(nf,"%.17g %.17g\n",best.P[best.norm_off+j],best.P[best.norm_off+4+j]); fclose(nf);
  metric_i("cpu_threads_max",omp_get_max_threads()); metric_i("train_parallel_threads",T); metric_d("train_wall_s",now_s()-tstart);
  char cpu[128]="inconnu"; FILE *ci=fopen("/proc/cpuinfo","r"); char ln[256];
  if(ci){ while(fgets(ln,256,ci)) if(!strncmp(ln,"model name",10)){ char *p=strchr(ln,':'); if(p){ snprintf(cpu,128,"%s",p+2); cpu[strcspn(cpu,"\n")]=0; } break; } fclose(ci); }
  metric_s("cpu_model",cpu); pool_free(&best); pool_free(&base); vm_free(&ev); clean_built(&B); return 0;
}

static double bench_one(Pool *P, Prog *g, int B, int iters, int T, int back, F *chk){
  int gs=(P->np+15)&~15; size_t vs=((sizeof(VM)+127)/128+1)*128;
  F *Gall=xcalloc((size_t)T*gs,sizeof(F)), *Lall=xcalloc(16*T,sizeof(F));
  char *vraw=xcalloc(T,vs); VM **vms=xcalloc(T,sizeof(VM*));
  for(int t=0;t<T;t++){ vms[t]=(VM*)(vraw+t*vs); vm_init(vms[t],g->nr,P->P,P->sy,back); vms[t]->G=back?Gall+(size_t)t*gs:NULL; vms[t]->pbase=P->pbase; vms[t]->psize=P->np; sample_pass(P,g,vms[t],t%P->N,back?1e-9:0); }
  double t0=now_s();
  #pragma omp parallel num_threads(T)
  {
    int tid=omp_get_thread_num();
    int a=(int)((long)tid*B/T), b=(int)((long)(tid+1)*B/T); VM *m=vms[tid]; F loc=0;
    if(back) memset(m->G,0,gs*sizeof(F));
    for(int ii=0;ii<iters;ii++) for(int s=a;s<b;s++) loc+=sample_pass(P,g,m,s,back?1e-9:0);
    Lall[16*tid]=loc;
  }
  double dt=now_s()-t0, s=0; for(int t=0;t<T;t++){ s+=Lall[16*t]; for(int p=0;p<P->np;p++) s+=Gall[(size_t)t*gs+p]; vm_free(vms[t]); }
  *chk=s; free(vraw); free(vms); free(Gall); free(Lall); return dt;
}
static int cmd_benchone(int argc, char **argv){
  if(argc<8) die("benchone attend d h batch iters threads back");
  int d=atoi(argv[2]), h=atoi(argv[3]), B=atoi(argv[4]), it=atoi(argv[5]), T=atoi(argv[6]), back=atoi(argv[7]);
  Prog g; prog_load(&g,"build/model.vm"); Pool P; pool_base(&P,d,h,B); synth_fill(&P,100+d+h); init_weights(&P,B,1);
  F sink=0; bench_one(&P,&g,B,it/4+1,T,back,&sink); double dt=bench_one(&P,&g,B,it,T,back,&sink);
  printf("%.9f %.12g\n",(double)B*it/dt,sink); fflush(stdout); pool_free(&P); prog_free(&g); return 0;
}
static int cmd_trainbench(int argc, char **argv){
  if(argc<7) die("trainbench attend d h ntrain epochs threads");
  int d=atoi(argv[2]), h=atoi(argv[3]), nt=atoi(argv[4]), ep=atoi(argv[5]), T=atoi(argv[6]);
  Prog g; prog_load(&g,"build/model.vm"); Pool P; pool_base(&P,d,h,nt+32); synth_fill(&P,77); init_weights(&P,nt,3);
  double a=now_s(); train_run(&P,&g,nt,16,ep,1000,T,3,NULL,0); double dt=now_s()-a;
  printf("%.9f\n",dt); fflush(stdout); pool_free(&P); prog_free(&g); return 0;
}

static void usage(void){ fprintf(stderr,"usage: picoforge {build|test|train|bench|benchone|trainbench}\n"); exit(2); }
int main(int argc, char **argv){
  ensure_build(); if(argc<2) usage();
  if(!strcmp(argv[1],"build")){ Built B; build_all(&B); clean_built(&B); return 0; }
  if(!strcmp(argv[1],"test")) return cmd_test();
  if(!strcmp(argv[1],"train")) return cmd_train(argc>2?atoi(argv[2]):4);
  if(!strcmp(argv[1],"bench")) return system("python3 tools/bench.py");
  if(!strcmp(argv[1],"benchone")) return cmd_benchone(argc,argv);
  if(!strcmp(argv[1],"trainbench")) return cmd_trainbench(argc,argv);
  usage(); return 2;
}
