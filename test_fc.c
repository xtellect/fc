/*
 * fc - Floating-Point Compressor (test/benchmark harness)
 * Copyright (c) 2026 Praveen Vaddadi <thynktank@gmail.com>
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <math.h>
#include <sys/utsname.h>
#include "fc.h"

#ifdef HAVE_ZSTD
#include <zstd.h>
#endif
#ifdef HAVE_LZ4
#include <lz4.h>
#include <lz4hc.h>
#endif
#include "gorilla.h"
#ifdef HAVE_FPZIP
#include <fpzip.h>
#endif

#define DEFAULT_N (1u<<20)
#define PREDLG2 18
#define THREADS 8
#define TRIALS 5

static double now_s(void){
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC,&ts);
    return (double)ts.tv_sec+(double)ts.tv_nsec*1e-9;
}

static int cmp_d(const void*a,const void*b){double x=*(const double*)a,y=*(const double*)b;return (x<y)?-1:(x>y);}
static double median(double*v,int n){qsort(v,(size_t)n,sizeof(double),cmp_d);return v[n/2];}

typedef void (*gen_fn)(double*,size_t);
static void g_constant(double*b,size_t n){for(size_t i=0;i<n;i++)b[i]=3.14159265358979;}
static void g_linear(double*b,size_t n){for(size_t i=0;i<n;i++)b[i]=1.0+1e-3*(double)i;}
static void g_parabolic(double*b,size_t n){for(size_t i=0;i<n;i++)b[i]=0.5*(double)i*(double)i;}
static void g_ar2(double*b,size_t n){for(size_t i=0;i<n;i++){double t=(double)i;b[i]=sin(0.05*t)*exp(-1e-6*t);}}
static void g_piecewise(double*b,size_t n){for(size_t i=0;i<n;i++)b[i]=(i<n/2)?1.0:1.0+1e-3*(double)(i-n/2);}
static void g_intmul(double*b,size_t n){for(size_t i=0;i<n;i++)b[i]=(double)((int64_t)i*1000);}
static void g_decimal(double*b,size_t n){for(size_t i=0;i<n;i++)b[i]=0.01*(double)(i&1023);}
static void g_dict16(double*b,size_t n){for(size_t i=0;i<n;i++)b[i]=(double)(i&15);}
static void g_sin_lo(double*b,size_t n){for(size_t i=0;i<n;i++)b[i]=sin(1e-4*(double)i);}
static void g_audio(double*b,size_t n){for(size_t i=0;i<n;i++){double t=(double)i;b[i]=0.4*sin(1e-4*t)+0.3*sin(5e-4*t)+0.2*sin(1.3e-3*t)+0.1*sin(4.1e-3*t)+0.05*sin(1.07e-2*t);}}
static void g_walk(double*b,size_t n){double pos=0.0;uint64_t s=0xfeedfaceULL;for(size_t i=0;i<n;i++){s=s*6364136223846793005ULL+1442695040888963407ULL;double step=((double)((int32_t)(s>>32))/(double)INT32_MAX)*0.01;pos+=step;b[i]=pos;}}
static void g_quant4(double*b,size_t n){const double L[4]={0.0,1.5,2.7,4.1};for(size_t i=0;i<n;i++)b[i]=L[(i/1024)%4];}
static void g_climate(double*b,size_t n){uint64_t s=0xc0ffeeULL;for(size_t i=0;i<n;i++){double t=(double)i;double trend=1e-5*t;double seasonal=0.5*sin(2.0*3.14159265358979*t/1024.0);s=s*6364136223846793005ULL+1442695040888963407ULL;double noise=((double)((int32_t)(s>>32))/(double)INT32_MAX)*0.01;b[i]=trend+seasonal+noise;}}
static void g_geo(double*b,size_t n){double lat=37.7749;uint64_t s=0xa11ce5ULL;for(size_t i=0;i<n;i++){s=s*6364136223846793005ULL+1442695040888963407ULL;lat+=((double)((int32_t)(s>>32))/(double)INT32_MAX)*1e-5;b[i]=lat;}}
static void g_stocks(double*b,size_t n){double p=100.0;uint64_t s=0xbeef01ULL;for(size_t i=0;i<n;i++){s=s*6364136223846793005ULL+1442695040888963407ULL;double r=((double)((int32_t)(s>>32))/(double)INT32_MAX)*5e-4;p*=1.0+r;b[i]=floor(p*100.0)/100.0;}}
static void g_sensor_noisy(double*b,size_t n){uint64_t s=0x5e1750ULL;for(size_t i=0;i<n;i++){double t=(double)i;double base=20.0+5.0*sin(t*1e-4);s=s*6364136223846793005ULL+1442695040888963407ULL;double noise=((double)((int32_t)(s>>32))/(double)INT32_MAX)*0.05;b[i]=base+noise;}}
static void g_random(double*b,size_t n){uint64_t s=0xdeadbeefULL;for(size_t i=0;i<n;i++){s=s*6364136223846793005ULL+1442695040888963407ULL;memcpy(&b[i],&s,sizeof(b[i]));}}

typedef struct{const char*name;gen_fn gen;double*data;size_t n;}dataset_t;
static dataset_t SYNTH[]={
    {"constant",g_constant,NULL,0},
    {"linear",g_linear,NULL,0},
    {"parabolic",g_parabolic,NULL,0},
    {"ar2-damped",g_ar2,NULL,0},
    {"piecewise",g_piecewise,NULL,0},
    {"int*1000",g_intmul,NULL,0},
    {"decimal-cents",g_decimal,NULL,0},
    {"dict-16",g_dict16,NULL,0},
    {"sin-low-freq",g_sin_lo,NULL,0},
    {"audio-mix",g_audio,NULL,0},
    {"random-walk",g_walk,NULL,0},
    {"quantized-4lvl",g_quant4,NULL,0},
    {"climate",g_climate,NULL,0},
    {"geo-coords",g_geo,NULL,0},
    {"stocks",g_stocks,NULL,0},
    {"sensor-noisy",g_sensor_noisy,NULL,0},
    {"pseudo-random",g_random,NULL,0},
};
#define NSYNTH (sizeof(SYNTH)/sizeof(SYNTH[0]))

static void print_host(FILE*out){
    struct utsname u;
    if(uname(&u)==0)fprintf(out,"  host:    %s %s %s\n",u.sysname,u.release,u.machine);
    char model[256]={0};
    FILE*f=fopen("/proc/cpuinfo","r");
    if(f){char line[512];while(fgets(line,sizeof(line),f))if(strncmp(line,"model name",10)==0){char*c=strchr(line,':');if(c){c++;while(*c==' ')c++;size_t L=strlen(c);if(L&&c[L-1]=='\n')c[L-1]=0;snprintf(model,sizeof(model),"%s",c);}break;}fclose(f);}
    if(*model)fprintf(out,"  cpu:     %s\n",model);
#ifdef __VERSION__
    fprintf(out,"  cc:      %s\n",__VERSION__);
#endif
    fprintf(out,"  config:  pred=%d threads=%d trials=%d\n",PREDLG2,THREADS,TRIALS);
}

typedef struct{const char*codec;size_t orig;size_t comp;double enc_mbs;double dec_mbs;int ok;}row_t;

static char g_fc_modes[256]="";
static row_t bench_fc(const double*src,size_t bytes,unsigned char*cbuf,size_t cap,double*dst){
    row_t r={"fc",bytes,0,0,0,1};
    fc_cfg cfg={PREDLG2,THREADS,0};
    size_t csz=fc_enc(src,bytes,cbuf,cfg);
    if(csz==0||csz>cap){r.ok=0;return r;}
    fc_dec_mode_hist_reset();
    size_t dsz=fc_dec(cbuf,csz,dst);
    g_fc_modes[0]=0;
    int wrote=0;
    for(int m=0;m<64;m++)if(fc_dec_mode_hist[m]){
        size_t L=strlen(g_fc_modes);
        snprintf(g_fc_modes+L,sizeof(g_fc_modes)-L,"%s%s:%lu",wrote?",":"",fc_mode_name(m),fc_dec_mode_hist[m]);
        wrote=1;
    }
    r.ok=(dsz==bytes)&&(memcmp(src,dst,bytes)==0);
    r.comp=csz;
    double encs[TRIALS],decs[TRIALS];
    (void)fc_enc(src,bytes,cbuf,cfg);
    for(int t=0;t<TRIALS;t++){double a=now_s();(void)fc_enc(src,bytes,cbuf,cfg);double b=now_s();encs[t]=b-a;}
    (void)fc_dec(cbuf,csz,dst);
    for(int t=0;t<TRIALS;t++){double a=now_s();(void)fc_dec(cbuf,csz,dst);double b=now_s();decs[t]=b-a;}
    r.enc_mbs=((double)bytes/1048576.0)/median(encs,TRIALS);
    r.dec_mbs=((double)bytes/1048576.0)/median(decs,TRIALS);
    return r;
}

#ifdef HAVE_FPZIP
static size_t fpzip_enc_once(const double*src,size_t n,unsigned char*out,size_t cap){
    FPZ*fpz=fpzip_write_to_buffer(out,cap);
    fpz->type=FPZIP_TYPE_DOUBLE;fpz->prec=0;fpz->nx=(int)n;fpz->ny=1;fpz->nz=1;fpz->nf=1;
    if(!fpzip_write_header(fpz)){fpzip_write_close(fpz);return 0;}
    size_t w=fpzip_write(fpz,src);
    fpzip_write_close(fpz);
    return w;
}
static size_t fpzip_dec_once(const unsigned char*in,size_t in_bytes,double*dst,size_t n){
    FPZ*fpz=fpzip_read_from_buffer(in);
    if(!fpzip_read_header(fpz)){fpzip_read_close(fpz);return 0;}
    if((size_t)fpz->nx!=n){fpzip_read_close(fpz);return 0;}
    size_t r=fpzip_read(fpz,dst);
    fpzip_read_close(fpz);
    (void)in_bytes;
    return r;
}
static row_t bench_fpzip(const double*src,size_t bytes,unsigned char*cbuf,size_t cap,double*dst){
    row_t r={"fpzip",bytes,0,0,0,1};
    size_t n=bytes/sizeof(double);
    size_t csz=fpzip_enc_once(src,n,cbuf,cap);
    if(csz==0){r.ok=0;return r;}
    size_t dn=fpzip_dec_once(cbuf,csz,dst,n);
    r.ok=(dn>0)&&(memcmp(src,dst,bytes)==0);
    r.comp=csz;
    double encs[TRIALS],decs[TRIALS];
    (void)fpzip_enc_once(src,n,cbuf,cap);
    for(int t=0;t<TRIALS;t++){double a=now_s();(void)fpzip_enc_once(src,n,cbuf,cap);double b=now_s();encs[t]=b-a;}
    (void)fpzip_dec_once(cbuf,csz,dst,n);
    for(int t=0;t<TRIALS;t++){double a=now_s();(void)fpzip_dec_once(cbuf,csz,dst,n);double b=now_s();decs[t]=b-a;}
    r.enc_mbs=((double)bytes/1048576.0)/median(encs,TRIALS);
    r.dec_mbs=((double)bytes/1048576.0)/median(decs,TRIALS);
    return r;
}
#endif

static row_t bench_gorilla(const double*src,size_t bytes,unsigned char*cbuf,size_t cap,double*dst){
    row_t r={"gorilla",bytes,0,0,0,1};
    size_t n=bytes/sizeof(double);
    size_t csz=gorilla_enc(src,n,cbuf,cap);
    if(csz==0){r.ok=0;return r;}
    size_t dn=gorilla_dec(cbuf,csz,dst,n);
    r.ok=(dn==n)&&(memcmp(src,dst,bytes)==0);
    r.comp=csz;
    double encs[TRIALS],decs[TRIALS];
    (void)gorilla_enc(src,n,cbuf,cap);
    for(int t=0;t<TRIALS;t++){double a=now_s();(void)gorilla_enc(src,n,cbuf,cap);double b=now_s();encs[t]=b-a;}
    (void)gorilla_dec(cbuf,csz,dst,n);
    for(int t=0;t<TRIALS;t++){double a=now_s();(void)gorilla_dec(cbuf,csz,dst,n);double b=now_s();decs[t]=b-a;}
    r.enc_mbs=((double)bytes/1048576.0)/median(encs,TRIALS);
    r.dec_mbs=((double)bytes/1048576.0)/median(decs,TRIALS);
    return r;
}

#ifdef HAVE_LZ4
static row_t bench_lz4(const char*name,int hc,const double*src,size_t bytes,unsigned char*cbuf,size_t cap,double*dst){
    row_t r={name,bytes,0,0,0,1};
    int csz=hc?LZ4_compress_HC((const char*)src,(char*)cbuf,(int)bytes,(int)cap,9)
              :LZ4_compress_default((const char*)src,(char*)cbuf,(int)bytes,(int)cap);
    if(csz<=0){r.ok=0;return r;}
    int dsz=LZ4_decompress_safe((const char*)cbuf,(char*)dst,csz,(int)bytes);
    r.ok=(dsz==(int)bytes)&&(memcmp(src,dst,bytes)==0);
    r.comp=(size_t)csz;
    double encs[TRIALS],decs[TRIALS];
    if(hc)(void)LZ4_compress_HC((const char*)src,(char*)cbuf,(int)bytes,(int)cap,9);
    else (void)LZ4_compress_default((const char*)src,(char*)cbuf,(int)bytes,(int)cap);
    for(int t=0;t<TRIALS;t++){double a=now_s();
        if(hc)(void)LZ4_compress_HC((const char*)src,(char*)cbuf,(int)bytes,(int)cap,9);
        else (void)LZ4_compress_default((const char*)src,(char*)cbuf,(int)bytes,(int)cap);
        double b=now_s();encs[t]=b-a;}
    (void)LZ4_decompress_safe((const char*)cbuf,(char*)dst,csz,(int)bytes);
    for(int t=0;t<TRIALS;t++){double a=now_s();(void)LZ4_decompress_safe((const char*)cbuf,(char*)dst,csz,(int)bytes);double b=now_s();decs[t]=b-a;}
    r.enc_mbs=((double)bytes/1048576.0)/median(encs,TRIALS);
    r.dec_mbs=((double)bytes/1048576.0)/median(decs,TRIALS);
    return r;
}
#endif

#ifdef HAVE_ZSTD
static row_t bench_zstd(const char*name,int level,const double*src,size_t bytes,unsigned char*cbuf,size_t cap,double*dst){
    row_t r={name,bytes,0,0,0,1};
    size_t csz=ZSTD_compress(cbuf,cap,src,bytes,level);
    if(ZSTD_isError(csz)){r.ok=0;return r;}
    size_t dsz=ZSTD_decompress(dst,bytes,cbuf,csz);
    r.ok=(dsz==bytes)&&(memcmp(src,dst,bytes)==0);
    r.comp=csz;
    double encs[TRIALS],decs[TRIALS];
    (void)ZSTD_compress(cbuf,cap,src,bytes,level);
    for(int t=0;t<TRIALS;t++){double a=now_s();(void)ZSTD_compress(cbuf,cap,src,bytes,level);double b=now_s();encs[t]=b-a;}
    (void)ZSTD_decompress(dst,bytes,cbuf,csz);
    for(int t=0;t<TRIALS;t++){double a=now_s();(void)ZSTD_decompress(dst,bytes,cbuf,csz);double b=now_s();decs[t]=b-a;}
    r.enc_mbs=((double)bytes/1048576.0)/median(encs,TRIALS);
    r.dec_mbs=((double)bytes/1048576.0)/median(decs,TRIALS);
    return r;
}
#endif

static void print_row(FILE*tty,FILE*csv,const char*ds,row_t r){
    double ratio=(double)r.orig/(double)r.comp;
    fprintf(tty,"  %-22s  %-10s  %10zu  %10zu  %7.2fx  %9.1f  %9.1f   %s\n",
        ds,r.codec,r.orig,r.comp,ratio,r.enc_mbs,r.dec_mbs,r.ok?"OK":"FAIL");
    if(csv)fprintf(csv,"%s,%s,%zu,%zu,%.4f,%.2f,%.2f,%d\n",ds,r.codec,r.orig,r.comp,ratio,r.enc_mbs,r.dec_mbs,r.ok);
}

int main(void){
    unsigned N=DEFAULT_N;
    const char*envN=getenv("FCBENCH_N");
    if(envN){unsigned long v=strtoul(envN,NULL,10);if(v>=1024)N=(unsigned)v;}

    size_t maxbytes=(size_t)N*sizeof(double);
    size_t cap=maxbytes*2+(1u<<16);
    double*src=(double*)malloc(maxbytes);
    double*dst=(double*)malloc(maxbytes);
    unsigned char*cbuf=(unsigned char*)malloc(cap);
    if(!src||!dst||!cbuf){fprintf(stderr,"oom\n");return 1;}

    FILE*csv=fopen("test_fc.csv","w");
    if(csv)fprintf(csv,"dataset,codec,orig_bytes,comp_bytes,ratio,enc_mbs,dec_mbs,ok\n");

    printf("fc test+bench  version=%s\n",fc_ver);
    print_host(stdout);
    printf("  synthetic N=%u doubles (%zu B)\n\n",N,(size_t)N*sizeof(double));
    printf("  %-22s  %-10s  %10s  %10s  %8s  %9s  %9s  %s\n","dataset","codec","orig(B)","comp(B)","ratio","enc MB/s","dec MB/s","status");
    printf("  %-22s  %-10s  %10s  %10s  %8s  %9s  %9s  %s\n","-------","-----","-------","-------","-----","--------","--------","------");

    int fails=0;
    double tot_orig[7]={0},tot_comp[7]={0},tot_enc[7]={0},tot_dec[7]={0};
    int have_z=0,have_l=0;
#ifdef HAVE_ZSTD
    have_z=1;
#endif
#ifdef HAVE_LZ4
    have_l=1;
#endif

    size_t nds=NSYNTH;
    for(size_t k=0;k<nds;k++){
        const char*name;size_t bytes;
        SYNTH[k].gen(src,N);
        name=SYNTH[k].name;
        bytes=(size_t)N*sizeof(double);

        row_t rfc=bench_fc(src,bytes,cbuf,cap,dst);
        if(!rfc.ok)fails++;
        print_row(stdout,csv,name,rfc);
        if(g_fc_modes[0])printf("    fc-modes: %s\n",g_fc_modes);
        tot_orig[0]+=(double)rfc.orig;tot_comp[0]+=(double)rfc.comp;
        tot_enc[0]+=(double)rfc.orig/1048576.0/rfc.enc_mbs;
        tot_dec[0]+=(double)rfc.orig/1048576.0/rfc.dec_mbs;
        row_t rg=bench_gorilla(src,bytes,cbuf,cap,dst);
        if(!rg.ok)fails++;
        print_row(stdout,csv,name,rg);
        tot_orig[5]+=(double)rg.orig;tot_comp[5]+=(double)rg.comp;
        tot_enc[5]+=(double)rg.orig/1048576.0/rg.enc_mbs;
        tot_dec[5]+=(double)rg.orig/1048576.0/rg.dec_mbs;
#ifdef HAVE_FPZIP
        row_t rfp=bench_fpzip(src,bytes,cbuf,cap,dst);
        if(!rfp.ok)fails++;
        print_row(stdout,csv,name,rfp);
        tot_orig[6]+=(double)rfp.orig;tot_comp[6]+=(double)rfp.comp;
        tot_enc[6]+=(double)rfp.orig/1048576.0/rfp.enc_mbs;
        tot_dec[6]+=(double)rfp.orig/1048576.0/rfp.dec_mbs;
#endif
#ifdef HAVE_ZSTD
        row_t rz3=bench_zstd("zstd-3",3,src,bytes,cbuf,cap,dst);
        if(!rz3.ok)fails++;
        print_row(stdout,csv,name,rz3);
        tot_orig[1]+=(double)rz3.orig;tot_comp[1]+=(double)rz3.comp;
        tot_enc[1]+=(double)rz3.orig/1048576.0/rz3.enc_mbs;
        tot_dec[1]+=(double)rz3.orig/1048576.0/rz3.dec_mbs;
        row_t rz19=bench_zstd("zstd-9",9,src,bytes,cbuf,cap,dst);
        if(!rz19.ok)fails++;
        print_row(stdout,csv,name,rz19);
        tot_orig[2]+=(double)rz19.orig;tot_comp[2]+=(double)rz19.comp;
        tot_enc[2]+=(double)rz19.orig/1048576.0/rz19.enc_mbs;
        tot_dec[2]+=(double)rz19.orig/1048576.0/rz19.dec_mbs;
#endif
#ifdef HAVE_LZ4
        row_t rl=bench_lz4("lz4",0,src,bytes,cbuf,cap,dst);
        if(!rl.ok)fails++;
        print_row(stdout,csv,name,rl);
        tot_orig[3]+=(double)rl.orig;tot_comp[3]+=(double)rl.comp;
        tot_enc[3]+=(double)rl.orig/1048576.0/rl.enc_mbs;
        tot_dec[3]+=(double)rl.orig/1048576.0/rl.dec_mbs;
        row_t rlhc=bench_lz4("lz4hc-9",1,src,bytes,cbuf,cap,dst);
        if(!rlhc.ok)fails++;
        print_row(stdout,csv,name,rlhc);
        tot_orig[4]+=(double)rlhc.orig;tot_comp[4]+=(double)rlhc.comp;
        tot_enc[4]+=(double)rlhc.orig/1048576.0/rlhc.enc_mbs;
        tot_dec[4]+=(double)rlhc.orig/1048576.0/rlhc.dec_mbs;
#endif
    }

    putchar('\n');
    /* Encoder mode time/wins profile (aggregated over all datasets in this run). */
    {
        printf("  encoder mode profile (sum across all fc runs in this session):\n");
        typedef struct{int m;unsigned long ns;unsigned long calls;unsigned long wins;}prow;
        prow rows[64];int nrows=0;
        for(int m=0;m<64;m++)if(fc_enc_mode_calls[m]||fc_enc_mode_wins[m]){
            rows[nrows].m=m;rows[nrows].ns=fc_enc_mode_time_ns[m];rows[nrows].calls=fc_enc_mode_calls[m];rows[nrows].wins=fc_enc_mode_wins[m];nrows++;
        }
        for(int i=0;i<nrows-1;i++)for(int j=i+1;j<nrows;j++)if(rows[j].ns>rows[i].ns){prow t=rows[i];rows[i]=rows[j];rows[j]=t;}
        printf("    %-22s %12s %10s %8s %12s\n","mode","time_ms","calls","wins","ms/win");
        for(int i=0;i<nrows;i++){
            double ms=(double)rows[i].ns/1e6;
            double ms_per_win=rows[i].wins?ms/(double)rows[i].wins:0.0;
            printf("    %-22s %12.2f %10lu %8lu %12.3f%s\n",fc_mode_name(rows[i].m),ms,rows[i].calls,rows[i].wins,ms_per_win,rows[i].wins==0?"  (never wins)":"");
        }
        putchar('\n');
    }
    static const char*LBL[7]={"fc","zstd-3","zstd-9","lz4","lz4hc-9","gorilla","fpzip"};
    (void)have_z;(void)have_l;
    int nc=7;
    for(int c=0;c<nc;c++){
        if(tot_orig[c]==0)continue;
        row_t r={LBL[c],(size_t)tot_orig[c],(size_t)tot_comp[c],
            (tot_orig[c]/1048576.0)/tot_enc[c],(tot_orig[c]/1048576.0)/tot_dec[c],
            fails?0:1};
        print_row(stdout,csv,"TOTAL",r);
    }
    printf("\n  status: %s   csv: test_fc.csv\n",fails?"FAILED":"PASSED");

    if(csv)fclose(csv);
    free(src);free(dst);free(cbuf);
    return fails?1:0;
}
