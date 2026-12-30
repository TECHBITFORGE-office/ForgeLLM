// Forge CPU: direct GGUF row products and a batched decoder for Qwen2.
// Python validates all sizes and owns every allocation passed to this DLL.
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0602
#endif
#include <windows.h>
#define API __declspec(dllexport)
#else
#define _GNU_SOURCE
#include <pthread.h>
#define API __attribute__((visibility("default")))
typedef pthread_barrier_t SYNCHRONIZATION_BARRIER;
typedef int LONG;
#endif
#include <stdint.h>
#include <immintrin.h>
#include <math.h>
#include <string.h>
typedef uint8_t u8;
typedef __m256i I;
typedef __m256 F;
typedef struct {const u8 *p; int type, stride;} Matrix;
typedef struct {float d; int8_t q[256]; int16_t sums[16];} Act;
_Static_assert(sizeof(Act)==292,"Python packed activation stride mismatch");
static inline float half(const u8 *p) {
    uint16_t h; memcpy(&h,p,2); return _cvtsh_ss(h);
}
static inline I load(const void *p) {return _mm256_loadu_si256((const I*)p);}
static inline float sum(F x) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(x),_mm256_extractf128_ps(x,1));
    s = _mm_add_ps(s,_mm_movehl_ps(s,s));
    return _mm_cvtss_f32(_mm_add_ss(s,_mm_shuffle_ps(s,s,1)));
}
// Quantize one activation vector once for all output rows. Group sums
// compensate for asymmetric zero points without expanding the weights.
static void pack(const float *x, Act *a, int n) {
    for(int b=0;b<n/256;b++,a++,x+=256) {
#ifdef FORGE_TILE
        // Keep the first maximum's sign even on ties. The scale and the
        // rounding mode must agree with the scalar activation quantizer.
        F sign=_mm256_set1_ps(-0.f), peak8=_mm256_setzero_ps();
        for(int j=0;j<256;j+=8)
            peak8=_mm256_max_ps(peak8,_mm256_andnot_ps(sign,_mm256_loadu_ps(x+j)));
        peak8=_mm256_max_ps(peak8,_mm256_permute2f128_ps(peak8,peak8,1));
        peak8=_mm256_max_ps(peak8,_mm256_permute_ps(peak8,0x4e));
        peak8=_mm256_max_ps(peak8,_mm256_permute_ps(peak8,0xb1));
        float signed_peak=0;
        for(int j=0;j<256;j+=8) {
            F vals=_mm256_andnot_ps(sign,_mm256_loadu_ps(x+j));
            unsigned hits=_mm256_movemask_ps(_mm256_cmp_ps(vals,peak8,_CMP_EQ_OQ));
            if(hits) {signed_peak=x[j+__builtin_ctz(hits)]; break;}
        }
        float inv=signed_peak ? -127.f/signed_peak:0;
        a->d=signed_peak ? 1.f/inv:0;
        for(int k=0;k<256;k+=32) {
            I v[4];
            for(int t=0;t<4;t++)
                v[t]=_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x+k+8*t),_mm256_set1_ps(inv)));
            // AVX2 packs within 128-bit lanes; reorder groups of four bytes.
            I q=_mm256_packs_epi16(_mm256_packs_epi32(v[0],v[1]),_mm256_packs_epi32(v[2],v[3]));
            q=_mm256_permutevar8x32_epi32(q,_mm256_setr_epi32(0,4,1,5,2,6,3,7));
            _mm256_storeu_si256((I*)(a->q+k),q);
            I sums=_mm256_maddubs_epi16(_mm256_set1_epi8(1),q);
            sums=_mm256_hadd_epi16(sums,sums);
            sums=_mm256_hadd_epi16(sums,sums);
            sums=_mm256_hadd_epi16(sums,sums);
            a->sums[k/16]=_mm256_extract_epi16(sums,0);
            a->sums[k/16+1]=_mm256_extract_epi16(sums,8);
        }
#else
        float peak=0, signed_peak=0;
        for(int j=0;j<256;j++) if(fabsf(x[j])>peak) {peak=fabsf(x[j]); signed_peak=x[j];}
        float inv=peak ? -127.f/signed_peak:0;
        a->d = peak ? 1.f/inv:0;
        for(int g=0;g<16;g++) {
            int s=0;
            for(int k=16*g;k<16*g+16;k++) {
                int v=(int)nearbyintf(x[k]*inv);
                a->q[k]=v; s+=v;
            }
            a->sums[g]=s;
        }
#endif
    }
}
// Q4_K and Q5_K pack eight pairs of 6-bit scale/minimum indices in 12 bytes.
static inline int scale(const u8 *s,int g) {
    return g<4 ? s[g]&63 : (s[g+4]&15)|((s[g-4]>>6)<<4);
}
static inline int minimum(const u8 *s,int g) {
    return g<4 ? s[g+4]&63 : (s[g+4]>>4)|((s[g]>>6)<<4);
}
// Scalar format reader for embeddings and less common weight layouts.
static inline float weight(const u8 *p,int type,int i) {
    if(type==0) return ((const float*)p)[i];
    if(type==1) return half(p+2*i);
    if(type==2) {
        p+=18*(i/32);
        return half(p)*(((p[2+i%16]>>(4*((i/16)&1)))&15)-8);
    }
    int block=i/256; i%=256;
    int g=i/32, k=i%32, j=i/16;
    if(type==12 || type==13) {
        p+=block*(type==12?144:176);
        int q=(p[(type==12?16:48)+32*(g/2)+k]>>(4*(g&1)))&15;
        if(type==13) q+=16*((p[16+k]>>g)&1);
        return half(p)*scale(p+4,g)*q-half(p+2)*minimum(p+4,g);
    }
    if(type==14) {
        p+=block*210;
        int q=(p[64*(g/4)+32*(g&1)+k]>>(4*((g/2)&1)))&15;
        q+=16*((p[128+32*(g/4)+k]>>(2*(g%4)))&3);
        return half(p+208)*(int8_t)p[192+j]*(q-32);
    }
    if(type==10) {
        p+=block*84;
        int q=(p[16+32*(g/4)+k]>>(2*(g%4)))&3;
        return half(p+80)*(p[j]&15)*q-half(p+82)*(p[j]>>4);
    }
    p+=block*110;
    int low=(p[96+j%8]>>(4*(j/8)))&15;
    int sc=low+16*((p[104+j%4]>>(2*(j/4)))&3)-32;
    int q=(p[32+32*(g/4)+k]>>(2*(g%4)))&3;
    if(!((p[k]>>g)&1)) q-=4;
    return half(p+108)*sc*q;
}
// Each maddubs combines 2 unsigned weight codes with 2 signed activations;
// the next madd multiplies by group scales and widens into 32-bit lanes.
static inline I dot32(I q,const int8_t *a,I sc) {
    return _mm256_madd_epi16(_mm256_maddubs_epi16(q,load(a)),sc);
}
static float q4(const u8 *p,const Act *a,int blocks) {
    F acc=_mm256_setzero_ps();
    float offset=0;
    for(int b=0;b<blocks;b++,p+=144,a++) {
        I lanes=_mm256_setzero_si256();
        int sub=0;
        for(int g=0;g<4;g++) {
            I bytes=load(p+16+32*g), mask=_mm256_set1_epi8(15);
            I l=_mm256_and_si256(bytes,mask);
            I h=_mm256_and_si256(_mm256_srli_epi16(bytes,4),mask);
            I u=dot32(l,a->q+64*g,_mm256_set1_epi16(scale(p+4,2*g)));
            I v=dot32(h,a->q+64*g+32,_mm256_set1_epi16(scale(p+4,2*g+1)));
            lanes=_mm256_add_epi32(lanes,_mm256_add_epi32(u,v));
            const int16_t *s=a->sums+4*g;
            sub+=minimum(p+4,2*g)*(s[0]+s[1])+minimum(p+4,2*g+1)*(s[2]+s[3]);
        }
        acc=_mm256_fmadd_ps(_mm256_cvtepi32_ps(lanes),_mm256_set1_ps(a->d*half(p)),acc);
        offset+=a->d*half(p+2)*sub;
    }
    return sum(acc)-offset;
}
#ifdef FORGE_FAST
// Decode 8 pairs of six-bit factors simultaneously. The low 8 bytes hold
// factors for the first four groups; their high bits supply the remaining
// groups. Keep minimum corrections in vector lanes across the whole row.
static inline __m128i unpack_factors(const u8 *p) {
    const __m128i order=_mm_setr_epi8(0,1,2,3,8,9,10,11,4,5,6,7,12,13,14,15);
    __m128i head=_mm_loadu_si128((const __m128i*)(p+4));
    __m128i tail=_mm_srli_si128(head,8);
    __m128i nib=_mm_unpacklo_epi32(tail,_mm_srli_epi16(tail,4));
    __m128i upper=_mm_or_si128(_mm_and_si128(nib,_mm_set1_epi8(15)),
                     _mm_and_si128(_mm_srli_epi16(head,2),_mm_set1_epi8(48)));
    return _mm_shuffle_epi8(_mm_unpacklo_epi64(
                   _mm_and_si128(head,_mm_set1_epi8(63)),upper),order);
}
static float q4_fast(const u8 *p,const Act *a,int blocks) {
    F acc=_mm256_setzero_ps();
    float offset=0;
    for(int b=0;b<blocks;b++,p+=144,a++) {
        __m128i factors=unpack_factors(p);
        I minimums=_mm256_cvtepu8_epi16(_mm_unpackhi_epi8(factors,factors));
        I correction=_mm256_madd_epi16(minimums,load(a->sums));
        I lanes=_mm256_setzero_si256();
        I scales=_mm256_broadcastsi128_si256(factors);
        #pragma clang loop unroll(full)
        for(int g=0;g<4;g++) {
            I v=load(p+16+32*g);
            I lo=_mm256_and_si256(v,_mm256_set1_epi8(15));
            I hi=_mm256_and_si256(_mm256_srli_epi16(v,4),_mm256_set1_epi8(15));
            I s0=_mm256_shuffle_epi8(scales,_mm256_set1_epi16(0x8000+2*g));
            I s1=_mm256_shuffle_epi8(scales,_mm256_set1_epi16(0x8001+2*g));
            I u=dot32(lo,a->q+64*g,s0);
            I w=dot32(hi,a->q+64*g+32,s1);
            lanes=_mm256_add_epi32(lanes,_mm256_add_epi32(u,w));
        }
        acc=_mm256_fmadd_ps(_mm256_cvtepi32_ps(lanes),_mm256_set1_ps(a->d*half(p)),acc);
        // Reduce integer corrections *before* float scaling to match the
        // reference's rounding order, including near-tied greedy logits.
        __m128i s=_mm_add_epi32(_mm256_castsi256_si128(correction),
                                _mm256_extracti128_si256(correction,1));
        s=_mm_add_epi32(s,_mm_srli_si128(s,8));
        s=_mm_add_epi32(s,_mm_srli_si128(s,4));
        offset+=a->d*half(p+2)*_mm_cvtsi128_si32(s);
    }
    return sum(acc)-offset;
}
#ifdef FORGE_TILE
// A 1x4 tile shares each unpacked Q4_K block across four prompt tokens.
// Each token retains the same block order and integer correction as q4_fast.
static void q4_tile(const u8 *p,const Act *a,int blocks,int stride,float *result) {
    F acc[4]={0};
    float offsets[4]={0};
    for(int b=0;b<blocks;b++,p+=144,a++) {
        __m128i factors=unpack_factors(p);
        I scales=_mm256_broadcastsi128_si256(factors);
        I minima=_mm256_cvtepu8_epi16(_mm_unpackhi_epi8(factors,factors));
        I lanes[4]={0};
        for(int g=0;g<4;g++) {
            I bytes=load(p+16+32*g);
            I lo=_mm256_and_si256(bytes,_mm256_set1_epi8(15));
            I hi=_mm256_and_si256(_mm256_srli_epi16(bytes,4),_mm256_set1_epi8(15));
            I sl=_mm256_shuffle_epi8(scales,_mm256_set1_epi16(0x8000+2*g));
            I sh=_mm256_shuffle_epi8(scales,_mm256_set1_epi16(0x8001+2*g));
            #pragma clang loop unroll(full)
            for(int t=0;t<4;t++) {
                const int8_t *x=a[t*stride].q+64*g;
                lanes[t]=_mm256_add_epi32(lanes[t],_mm256_add_epi32(dot32(lo,x,sl),dot32(hi,x+32,sh)));
            }
        }
        for(int t=0;t<4;t++) {
            const Act *v=a+t*stride;
            I corr=_mm256_madd_epi16(minima,load(v->sums));
            __m128i s=_mm_add_epi32(_mm256_castsi256_si128(corr),_mm256_extracti128_si256(corr,1));
            s=_mm_add_epi32(s,_mm_srli_si128(s,8));
            s=_mm_add_epi32(s,_mm_srli_si128(s,4));
            offsets[t]+=v->d*half(p+2)*_mm_cvtsi128_si32(s);
            acc[t]=_mm256_fmadd_ps(_mm256_cvtepi32_ps(lanes[t]),_mm256_set1_ps(v->d*half(p)),acc[t]);
        }
    }
    for(int t=0;t<4;t++) result[t]=sum(acc[t])-offsets[t];
}
// Test the exact prefill path against four independent single-column dots.
API void check_tile(const u8 *p,const float *x,int blocks,float *out,Act *buf) {
    for(int t=0;t<4;t++) {
        pack(x+t*blocks*256,buf+t*blocks,blocks*256);
        out[4+t]=q4_fast(p,buf+t*blocks,blocks);
    }
    q4_tile(p,buf,blocks,blocks,out);
}
#endif
#endif
static float q6(const u8 *p,const Act *a,int blocks) {
    F acc=_mm256_setzero_ps();
    for(int b=0;b<blocks;b++,p+=210,a++) {
        I lanes=_mm256_setzero_si256();
        const int8_t *sc=(const int8_t*)p+192;
#ifdef FORGE_TILE
        // Expand all signed scales in one load. Duplicate the low and high
        // halves separately so one byte shuffle selects two scales per dot.
        I factors=_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)sc));
        #pragma clang loop unroll(full)
        for(int h=0;h<2;h++) {
            I high=load(p+128+32*h);
            I scales=h?_mm256_permute2x128_si256(factors,factors,0x11):
                       _mm256_permute2x128_si256(factors,factors,0);
            #pragma clang loop unroll(full)
            for(int k=0;k<4;k++) {
                I lo=load(p+64*h+32*(k&1));
                if(k>=2) lo=_mm256_srli_epi16(lo,4);
                I hi=k<2?_mm256_slli_epi16(high,4-2*k):_mm256_srli_epi16(high,2*k-4);
                I codes=_mm256_or_si256(_mm256_and_si256(lo,_mm256_set1_epi8(15)),
                                        _mm256_and_si256(hi,_mm256_set1_epi8(48)));
                I ix=_mm256_set_m128i(_mm_set1_epi16(0x0302+0x0404*k),
                                      _mm_set1_epi16(0x0100+0x0404*k));
                I s=_mm256_shuffle_epi8(scales,ix);
                lanes=_mm256_add_epi32(lanes,dot32(codes,a->q+128*h+32*k,s));
            }
        }
#else
        for(int h=0;h<2;h++) {
            I hi=load(p+128+32*h);
            for(int k=0;k<4;k++) {
                int g=4*h+k;
                I lo=load(p+64*h+32*(k&1));
                if(k>=2) lo=_mm256_srli_epi16(lo,4);
                I q=_mm256_or_si256(_mm256_and_si256(lo,_mm256_set1_epi8(15)),
                     _mm256_and_si256(_mm256_slli_epi16(hi,4),_mm256_set1_epi8(48)));
                hi=_mm256_srli_epi16(hi,2);
                I scales=_mm256_set_m128i(_mm_set1_epi16(sc[g*2+1]),_mm_set1_epi16(sc[g*2]));
                lanes=_mm256_add_epi32(lanes,dot32(q,a->q+32*g,scales));
            }
        }
#endif
        I fix=_mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)sc)),load(a->sums));
        lanes=_mm256_sub_epi32(lanes,_mm256_slli_epi32(fix,5));
        acc=_mm256_fmadd_ps(_mm256_cvtepi32_ps(lanes),_mm256_set1_ps(a->d*half(p+208)),acc);
    }
    return sum(acc);
}
// Handle the other K formats with groupwise integer dot products.
static float other(const u8 *p,int type,const Act *a,int blocks) {
    float result=0;
    for(int b=0;b<blocks;b++,a++) {
        int total=0,sub=0;
        for(int j=0;j<16;j++) {
            int g=j/2;
            const int8_t *x=a->q+j*16;
            int dot=0;
            if(type==13) {
                for(int k=0;k<16;k++) {
                    int i=(j%2)*16+k;
                    int v=(p[48+32*(g/2)+i]>>(4*(g&1)))&15;
                    dot+=x[k]*(v+16*((p[16+i]>>g)&1));
                }
                total+=dot*scale(p+4,g); sub+=a->sums[j]*minimum(p+4,g);
            } else {
                for(int k=0;k<16;k++) {
                    int i=(j%2)*16+k;
                    int v=(p[(type==10?16:32)+32*(g/4)+i]>>(2*(g%4)))&3;
                    if(type==11 && !((p[i]>>g)&1)) v-=4;
                    dot+=x[k]*v;
                }
                if(type==10) {total+=dot*(p[j]&15); sub+=a->sums[j]*(p[j]>>4);}
                else {
                    int low=(p[96+j%8]>>(4*(j/8)))&15;
                    total+=dot*(low+16*((p[104+j%4]>>(2*(j/4)))&3)-32);
                }
            }
        }
        if(type==13) {result+=a->d*(half(p)*total-half(p+2)*sub); p+=176;}
        else if(type==10) {result+=a->d*(half(p+80)*total-half(p+82)*sub); p+=84;}
        else {result+=a->d*half(p+108)*total; p+=110;}
    }
    return result;
}
static inline float dot(Matrix w,int row,const float *x,const Act *a,int n) {
    const u8 *p=w.p+(size_t)row*w.stride;
#ifdef FORGE_FAST
    if(w.type==12) return q4_fast(p,a,n/256);
#else
    if(w.type==12) return q4(p,a,n/256);
#endif
    if(w.type==14) return q6(p,a,n/256);
    if(w.type>=10) return other(p,w.type,a,n/256);
    float result=0;
    for(int j=0;j<n;j++) result+=weight(p,w.type,j)*x[j];
    return result;
}
// Test entry point: compare packed integer dots with independently decoded rows.
API float check_row(Matrix *w,float *x,int n,float *out,Act *a) {
    for(int i=0;i<n;i++) out[i]=weight(w->p,w->type,i);
    pack(x,a,n);
    return dot(*w,0,x,a,n);
}

// Tensor order per layer: attention norm, Q/K/V, output, FFN norm,
// gate/up/down and the three optional projection biases.
typedef struct {
    Matrix *w;
    float *scratch,*logits,*rope;
    Act *packed;
    u8 *kv;
    int *ids;
    int d,f,heads,kvheads,layers,ctx,vocab,past,batch,all,threads,split,kbits;
    float eps;
} Job;
typedef struct { Job *j; SYNCHRONIZATION_BARRIER *barrier; int tid; volatile LONG *ready;
    volatile LONG *next;
} Worker;
static inline void sync_workers(Worker *w) {
#ifdef _WIN32
    if(w->j->threads>1) EnterSynchronizationBarrier(w->barrier,SYNCHRONIZATION_BARRIER_FLAGS_NO_DELETE);
#else
    if(w->j->threads>1) pthread_barrier_wait(w->barrier);
#endif
}
static void norm(float *dst,const float *x,const float *w,int n,float eps) {
    F s=_mm256_setzero_ps();
    for(int i=0;i<n;i+=8) {
        F v=_mm256_loadu_ps(x+i);
        s=_mm256_fmadd_ps(v,v,s);
    }
    float r=1.f/sqrtf(sum(s)/n+eps);
    for(int i=0;i<n;i++) dst[i]=x[i]*r*w[i];
}
static void rotate(float *x,const float *cs,int n,int split) {
    for(int i=0;i<n/2;i++) {
        int l=split?i:i*2, r=split?i+n/2:l+1;
        float a=x[l], b=x[r];
        x[l]=a*cs[2*i]-b*cs[2*i+1];
        x[r]=a*cs[2*i+1]+b*cs[2*i];
    }
}
static void store_half(u8 *dst,const float *src,int n) {
    for(int i=0;i<n;i+=8)
        _mm_storeu_si128((__m128i*)(dst+2*i),_mm256_cvtps_ph(_mm256_loadu_ps(src+i),0));
}
static inline F get_half(const u8 *p) {
    return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)p));
}
// Optional symmetric key quantization stores one half scale per 32 values.
static void store_key(u8 *dst,const float *x,int n,int bits) {
    if(bits==16) {store_half(dst,x,n); return;}
    int maxcode=(1<<(bits-1))-1;
    for(int i=0;i<n;i+=32,dst+=2+4*bits) {
        float peak=0;
        for(int k=0;k<32;k++) peak=fmaxf(peak,fabsf(x[i+k]));
        uint16_t scale16=_cvtss_sh(peak/maxcode,0);
        memcpy(dst,&scale16,2);
        for(int k=0;k<32;k++) {
            int code=peak?(int)nearbyintf(x[i+k]*maxcode/peak):0;
            if(bits==8) dst[2+k]=(u8)code;
            else if(k%2) dst[2+k/2]|=(code+8)<<4;
            else dst[2+k/2]=code+8;
        }
    }
}
static float score(const u8 *p,const float *q,int n,int bits) {
    if(bits==16) {
        F acc=_mm256_setzero_ps();
        for(int k=0;k<n;k+=8) acc=_mm256_fmadd_ps(get_half(p+2*k),_mm256_loadu_ps(q+k),acc);
        return sum(acc);
    }
    float out=0;
    for(int i=0;i<n;i+=32,p+=2+4*bits) {
        float v=0;
        for(int k=0;k<32;k++) {
            int a=bits==8?(int8_t)p[2+k]:((p[2+k/2]>>(4*(k%2)))&15)-8;
            v+=q[i+k]*a;
        }
        out+=half(p)*v;
    }
    return out;
}
// Each thread owns a contiguous row range. Reuse a weight row for every
// prompt column before advancing, reducing DRAM traffic during prefill.
static void project(Worker *w,Matrix mat,float *dst,int out,const float *x,int n,
                    int count,int stride,const float *bias,int add) {
    Job *j=w->j;
    int first=out*w->tid/j->threads, last=out*(w->tid+1)/j->threads;
#ifdef FORGE_DYNAMIC
    // Every worker visits projections in the same order. Separate cursors
    // let a fast worker advance without resetting a counter still in use.
    if(w->next && count==1 && out>=1024 && j->threads>1) {
        volatile LONG *cursor=w->next++;
        int step=out>=8192?128:32;
        for(;;) {
#ifdef _WIN32
            int base=InterlockedExchangeAdd(cursor,step);
#else
            int base=__atomic_fetch_add(cursor,step,__ATOMIC_RELAXED);
#endif
            if(base>=out) break;
            int end=base+step<out?base+step:out;
            for(int r=base;r<end;r++) {
                float v=dot(mat,r,x,j->packed,n);
                if(bias) v+=bias[r];
                if(add) dst[r]+=v; else dst[r]=v;
            }
        }
        return;
    }
#endif
    int start=0;
#ifdef FORGE_TILE
    if(mat.type==12 && count>=4) {
        start=count-count%4;
        for(int r=first;r<last;r++) for(int t=0;t<start;t+=4) {
            float values[4];
            q4_tile(mat.p+(size_t)r*mat.stride,j->packed+t*stride,n/256,stride,values);
            for(int i=0;i<4;i++) {
                float v=values[i];
                if(bias) v+=bias[r];
                if(add) dst[(t+i)*out+r]+=v; else dst[(t+i)*out+r]=v;
            }
        }
    }
#endif
    for(int r=first;r<last;r++) for(int t=start;t<count;t++) {
        float v=dot(mat,r,x+t*n,j->packed+t*stride,n);
        if(bias) v+=bias[r];
        if(add) dst[t*out+r]+=v; else dst[t*out+r]=v;
    }
}
// One CPU core, same project() implementation as the full decoder. This
// benchmark entry point also works when only a single matrix fits in RAM.
API void check_projection(Matrix *mat,float *x,float *dst,Act *packed,int n,int out,int count) {
    Job j={0};
    j.threads=1;
    j.packed=packed;
    Worker w={&j,NULL,0,NULL};
    for(int i=0;i<count;i++) pack(x+i*n,packed+i*(n/256),n);
    project(&w,*mat,dst,out,x,n,count,n/256,NULL,0);
}
#ifdef _WIN32
static DWORD WINAPI forward_worker(void *ptr) {
    Worker *w=ptr;
    while(!InterlockedCompareExchange(w->ready,0,0)) _mm_pause();
    if(*w->ready<0) return 0;
#else
static void *forward_worker(void *ptr) {
    Worker *w=ptr;
    int state;
    while(!(state=__atomic_load_n(w->ready,__ATOMIC_ACQUIRE))) _mm_pause();
    if(state<0) return NULL;
#endif
    Job *j=w->j;
    int id=w->tid, nt=j->threads, b=j->batch, d=j->d, f=j->f;
    int hd=d/j->heads, kv=j->kvheads*hd, stride=(f+255)/256;
    int keybytes=j->kbits==16?2*hd:hd/32*(2+4*j->kbits);
    int rowbytes=keybytes*j->kvheads+2*kv;
    float *x=j->scratch, *z=x+b*d, *q=z+b*d, *k=q+b*d, *v=k+b*kv;
    float *gate=v+b*kv, *up=gate+b*f;
    Matrix *m=j->w;
    for(int t=id;t<b;t+=nt) {
        const u8 *emb=m[0].p+(size_t)m[0].stride*j->ids[t];
        for(int r=0;r<d;r++) x[t*d+r]=weight(emb,m[0].type,r);
    }
    // Embeddings and first norm share token ownership; all following
    // projections synchronize before a different worker consumes their rows.
    for(int l=0;l<j->layers;l++) {
        Matrix *a=m+3+l*12;
        for(int t=id;t<b;t+=nt) {
            norm(z+t*d,x+t*d,(const float*)a[0].p,d,j->eps);
            pack(z+t*d,j->packed+t*stride,d);
        }
        sync_workers(w);
        project(w,a[1],q,d,z,d,b,stride,(const float*)a[9].p,0);
        project(w,a[2],k,kv,z,d,b,stride,(const float*)a[10].p,0);
        project(w,a[3],v,kv,z,d,b,stride,(const float*)a[11].p,0);
        sync_workers(w);
        u8 *cache=j->kv+(size_t)l*j->ctx*rowbytes;
        for(int t=id;t<b;t+=nt) {
            int pos=j->past+t;
            for(int h=0;h<kv;h+=hd) rotate(k+t*kv+h,j->rope+pos*hd,hd,j->split);
            store_key(cache+pos*rowbytes,k+t*kv,kv,j->kbits);
            store_half(cache+pos*rowbytes+keybytes*j->kvheads,v+t*kv,kv);
        }
        sync_workers(w);
        for(int r=id;r<b*j->heads;r+=nt) {
            int t=r/j->heads, h=r%j->heads, pos=j->past+t;
            int group=h/(j->heads/j->kvheads);
            float *query=q+r*hd, *dst=z+r*hd;
            rotate(query,j->rope+pos*hd,hd,j->split);
            float scores[2048], peak=-INFINITY, denom=0;
            for(int u=0;u<=pos;u++) {
                scores[u]=score(cache+u*rowbytes+group*keybytes,query,hd,j->kbits)/sqrtf((float)hd);
                peak=fmaxf(peak,scores[u]);
            }
            for(int u=0;u<=pos;u++) denom+=(scores[u]=expf(scores[u]-peak));
            memset(dst,0,hd*sizeof(float));
            for(int u=0;u<=pos;u++) {
                const u8 *values=cache+u*rowbytes+keybytes*j->kvheads+2*group*hd;
                F prob=_mm256_set1_ps(scores[u]/denom);
                for(int c=0;c<hd;c+=8)
                    _mm256_storeu_ps(dst+c,_mm256_fmadd_ps(prob,get_half(values+2*c),_mm256_loadu_ps(dst+c)));
            }
        }
        sync_workers(w);
        for(int t=id;t<b;t+=nt) pack(z+t*d,j->packed+t*stride,d);
        sync_workers(w);
        project(w,a[4],x,d,z,d,b,stride,NULL,1);
        sync_workers(w);
        for(int t=id;t<b;t+=nt) {
            norm(z+t*d,x+t*d,(const float*)a[5].p,d,j->eps);
            pack(z+t*d,j->packed+t*stride,d);
        }
        sync_workers(w);
        project(w,a[6],gate,f,z,d,b,stride,NULL,0);
        project(w,a[7],up,f,z,d,b,stride,NULL,0);
        sync_workers(w);
        for(int r=b*f*id/nt;r<b*f*(id+1)/nt;r++)
            gate[r]=up[r]*gate[r]/(1.f+expf(-gate[r]));
        sync_workers(w);
        for(int t=id;t<b;t+=nt) pack(gate+t*f,j->packed+t*stride,f);
        sync_workers(w);
        project(w,a[8],x,d,gate,f,b,stride,NULL,1);
        sync_workers(w);
    }
    int count=j->all?b:1;
    for(int t=id;t<count;t+=nt) {
        norm(z+t*d,x+(t+b-count)*d,(const float*)m[1].p,d,j->eps);
        pack(z+t*d,j->packed+t*stride,d);
    }
    sync_workers(w);
    project(w,m[2],j->logits,j->vocab,z,d,count,stride,NULL,0);
    return 0;
}
API int forward(Job *j) {
    if(j->threads<1 || j->threads>32 || j->past<0 || j->past+j->batch>j->ctx || j->ctx>2048) return -1;
    Worker workers[32]; LONG ready=0;
#ifdef FORGE_DYNAMIC
    if(j->layers<1 || j->layers>128) return -1;
    LONG cursors[128*7+1]={0};
#endif
    SYNCHRONIZATION_BARRIER barrier;
#ifdef _WIN32
    HANDLE handles[32];
    if(!InitializeSynchronizationBarrier(&barrier,j->threads,4000)) return -2;
#else
    pthread_t handles[32];
    if(pthread_barrier_init(&barrier,NULL,j->threads)) return -2;
#endif
    int n=0;
    for(int i=0;i<j->threads;i++) {
        workers[i]=(Worker){j,&barrier,i,&ready};
#ifdef FORGE_DYNAMIC
        workers[i].next=cursors;
#endif
        if(i) {
#ifdef _WIN32
            handles[n]=CreateThread(NULL,0,forward_worker,&workers[i],0,NULL);
            if(!handles[n]) break;
#else
            if(pthread_create(&handles[n],NULL,forward_worker,&workers[i])) break;
#endif
            n++;
        }
    }
    int ok=n==j->threads-1;
#ifdef _WIN32
    InterlockedExchange(&ready,ok?1:-1);
    if(ok) forward_worker(workers);
    if(n) WaitForMultipleObjects(n,handles,TRUE,INFINITE);
    for(int i=0;i<n;i++) CloseHandle(handles[i]);
    DeleteSynchronizationBarrier(&barrier);
#else
    // Abort all launched workers before any reaches a partially filled barrier.
    __atomic_store_n(&ready,ok?1:-1,__ATOMIC_RELEASE);
    if(ok) forward_worker(workers);
    for(int i=0;i<n;i++) pthread_join(handles[i],NULL);
    pthread_barrier_destroy(&barrier);
#endif
    return ok?0:-3;
}

#ifdef _WIN32
// Per-model workers sleep on events between calls, including when chat is
// idle. The calling thread is worker zero. Each dispatch waits for every
// other worker before Python can reuse the job's pointers or close the file.
typedef struct {
    Worker worker;
    HANDLE start,done,thread;
    volatile LONG stop;
} Lane;
typedef struct {
    SYNCHRONIZATION_BARRIER barrier;
    Lane lanes[32];
    int count;
    LONG ready;
} Pool;

static DWORD WINAPI lane_main(void *arg) {
    Lane *lane=arg;
    while(WaitForSingleObject(lane->start,INFINITE)==WAIT_OBJECT_0) {
        if(InterlockedCompareExchange(&lane->stop,0,0)) break;
        forward_worker(&lane->worker);
        SetEvent(lane->done);
    }
    return 0;
}

API void pool_close(Pool *pool) {
    if(!pool) return;
    for(int i=1;i<pool->count;i++) {
        Lane *lane=&pool->lanes[i];
        if(lane->thread) {
            InterlockedExchange(&lane->stop,1);
            SetEvent(lane->start);
            WaitForSingleObject(lane->thread,INFINITE);
            CloseHandle(lane->thread);
        }
        if(lane->start) CloseHandle(lane->start);
        if(lane->done) CloseHandle(lane->done);
    }
    DeleteSynchronizationBarrier(&pool->barrier);
    HeapFree(GetProcessHeap(),0,pool);
}

API Pool *pool_open(int count) {
    if(count<1 || count>32) return NULL;
    Pool *pool=HeapAlloc(GetProcessHeap(),HEAP_ZERO_MEMORY,sizeof(Pool));
    if(!pool) return NULL;
    if(!InitializeSynchronizationBarrier(&pool->barrier,count,4000)) {
        HeapFree(GetProcessHeap(),0,pool);
        return NULL;
    }
    pool->count=count;
    pool->ready=1;
    for(int i=0;i<count;i++) {
        Lane *lane=&pool->lanes[i];
        lane->worker=(Worker){NULL,&pool->barrier,i,&pool->ready};
        if(!i) continue;
        lane->start=CreateEventW(NULL,FALSE,FALSE,NULL);
        lane->done=CreateEventW(NULL,FALSE,FALSE,NULL);
        if(lane->start && lane->done)
            lane->thread=CreateThread(NULL,0,lane_main,lane,0,NULL);
        if(!lane->thread) {pool_close(pool); return NULL;}
    }
    return pool;
}

API int pool_forward(Pool *pool,Job *j) {
    if(!pool || pool->count!=j->threads || j->past<0 ||
       j->past+j->batch>j->ctx || j->ctx>2048) return -1;
    HANDLE done[32];
    pool->lanes[0].worker.j=j;
    for(int i=1;i<pool->count;i++) {
        Lane *lane=&pool->lanes[i];
        lane->worker.j=j;
        done[i-1]=lane->done;
        SetEvent(lane->start);
    }
    forward_worker(&pool->lanes[0].worker);
    if(pool->count>1) WaitForMultipleObjects(pool->count-1,done,TRUE,INFINITE);
    return 0;
}
#endif
