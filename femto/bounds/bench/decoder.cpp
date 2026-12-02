// Independent cost witness. Compile-time dimensions, one full steady-state ring.
#include <immintrin.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

constexpr int D=WIDTH, F=2*D, H=4, T=64, V=64, d=D/H;
enum Format { fp32, fp16, i16, i8, four, ternary, binary };
constexpr Format fmt=static_cast<Format>(FORMAT);
constexpr int bytes(int k) {
    if(fmt==fp32) return 4*k;
    if(fmt==fp16 || fmt==i16) return 2*k;
    if(fmt==i8) return k;
    if(fmt==four) return (k+1)/2;
    return ((k+7)/8)*(fmt==ternary?2:1);
}
using byte=unsigned char;
using cache_t=std::conditional_t<fmt==fp32,float,std::conditional_t<fmt==fp16,uint16_t,
              std::conditional_t<fmt==i16,int16_t,int8_t>>>;
template<int K,int M> using Matrix=std::array<byte,bytes(K)*M>;
struct Model {
    Matrix<D,V> embedding,readout;
    Matrix<D,D> q,k,v,o;
    Matrix<D,F> up;
    Matrix<F,D> down;
    cache_t key[D][T],value[D][T];
};
alignas(64) static Model net;
static volatile uint32_t emitted;
static uint32_t rng=305419896;
static inline uint32_t random_word(){ rng^=rng<<13; rng^=rng>>17; rng^=rng<<5; return rng; }
template<class U> static inline U get(const byte*p){ U u; std::memcpy(&u,p,sizeof(u));return u; }
template<class U> static inline void put(byte*p,U u){ std::memcpy(p,&u,sizeof(u)); }
static inline float coeff(const byte *row,int j,int k) {
    if constexpr(fmt==fp32) return get<float>(row+4*j);
    if constexpr(fmt==fp16) return _cvtsh_ss(get<uint16_t>(row+2*j));
    if constexpr(fmt==i16) return get<int16_t>(row+2*j);
    if constexpr(fmt==i8) return get<int8_t>(row+j);
    if constexpr(fmt==four) return int((row[j/2]>>(4*(j%2)))&15)-8;
    int sign=(row[j/8]>>(j%8))&1;
    if constexpr(fmt==ternary) if(!((row[(k+7)/8+j/8]>>(j%8))&1))return 0;
    return sign ? -1.f : 1.f;
}
template<int K,int M> static void init_matrix(Matrix<K,M>& m){
    for(auto &b:m)b=random_word();
    for(int j=0;j<K*M;j++){
        float x=(int(random_word()%15)-7)*.035f;
        if constexpr(fmt==fp32) put(m.data()+4*j,x);
        if constexpr(fmt==fp16) put(m.data()+2*j,_cvtss_sh(x,0));
        if constexpr(fmt==i16) put(m.data()+2*j,int16_t(int(random_word()%129)-64));
    }
}
static inline float reduce8(__m256 x){
    __m128 a=_mm_add_ps(_mm256_castps256_ps128(x),_mm256_extractf128_ps(x,1));
    a=_mm_add_ps(a,_mm_movehl_ps(a,a));
    return _mm_cvtss_f32(_mm_add_ss(a,_mm_shuffle_ps(a,a,0x55)));
}
template<int N> static inline uint64_t word(const byte*p){
    uint64_t x=0;std::memcpy(&x,p,N);return x;
}
template<int K,int M> __attribute__((noinline)) static void project(const Matrix<K,M>& mat,const float*x,float*y){
    alignas(32) int16_t words[K+16]={};
    alignas(32) byte ub[K+32]={}, mask[(K+7)/8]={};
    if constexpr(fmt==i16) for(int j=0;j<K;j++)words[j]=int16_t(std::clamp(x[j]*32.f,-127.f,127.f));
    if constexpr(fmt==i8 || fmt==four) for(int j=0;j<K;j++)ub[j]=byte(std::clamp(x[j]*32.f,0.f,127.f));
    if constexpr(fmt==binary || fmt==ternary) for(int j=0;j<K;j++)mask[j/8]|=(x[j]<=0)<<(j%8);
    if constexpr(fmt==i8 || fmt==four || fmt==i16){
        // Eight output lanes receive two word or four byte products per input broadcast.
        // Weights are already interleaved by output tile, then by input group.
        constexpr int p=fmt==i16?2:4;
        constexpr int stride=fmt==four?16:32;
        for(int i=0;i<M;i+=8){
            __m256i sums[4]={};
            for(int j=0;j<K;j+=p){
                auto wptr=mat.data()+i*bytes(K)+(j/p)*stride;
                __m256i w;
                if constexpr(fmt==four){
                    auto z=_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)wptr));
                    auto lo=_mm256_and_si256(z,_mm256_set1_epi16(15));
                    auto hi=_mm256_and_si256(_mm256_slli_epi16(z,4),_mm256_set1_epi16(0xf00));
                    w=_mm256_sub_epi8(_mm256_or_si256(lo,hi),_mm256_set1_epi8(8));
                }else w=_mm256_loadu_si256((const __m256i*)wptr);
                __m256i dot;
                if constexpr(fmt==i16){
                    int packed;std::memcpy(&packed,words+j,4);
                    dot=_mm256_madd_epi16(_mm256_set1_epi32(packed),w);
                }else{
                    auto packed=_mm256_set1_epi32(get<int32_t>(ub+j));
                    dot=_mm256_madd_epi16(_mm256_maddubs_epi16(packed,w),_mm256_set1_epi16(1));
                }
                sums[(j/p)%4]=_mm256_add_epi32(sums[(j/p)%4],dot);
            }
            auto sum=_mm256_add_epi32(_mm256_add_epi32(sums[0],sums[1]),_mm256_add_epi32(sums[2],sums[3]));
            _mm256_storeu_ps(y+i,_mm256_mul_ps(_mm256_cvtepi32_ps(sum),_mm256_set1_ps(fmt==four?.005f:.0003f)));
        }
        return;
    }
    for(int i=0;i<M;i++){
        const byte *row=mat.data()+i*bytes(K);
        if constexpr(fmt==fp32 || fmt==fp16) {
            __m256 sum=_mm256_setzero_ps();
            for(int j=0;j<K;j+=8){
                __m256 w;
                if constexpr(fmt==fp32) w=_mm256_loadu_ps((const float*)(row+4*j));
                else w=_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(row+2*j)));
                sum=_mm256_fmadd_ps(w,_mm256_loadu_ps(x+j),sum);
            }
            y[i]=reduce8(sum);
        } else {
            int diff=0,live=0;
            for(int j=0;j<K;j+=64){
                constexpr int tail=K%64?(K%64)/8:8;
                auto read=[j](const byte*p){return (K%64 && j==K-K%64)?word<tail>(p+j/8):word<8>(p+j/8);};
                uint64_t v=read(mask)^read(row);
                if constexpr(fmt==ternary){
                    auto occupied=read(row+(K+7)/8);
                    live+=__builtin_popcountll(occupied);
                    v &= occupied;
                }
                diff+=__builtin_popcountll(v);
            }
            y[i]=((fmt==ternary?live:K)-2*diff)/std::sqrt(float(K));
        }
    }
}
static inline cache_t encode(float x){
    if constexpr(fmt==fp32)return x;
    if constexpr(fmt==fp16)return _cvtss_sh(x,0);
    return cache_t(std::clamp(x*16.f,-127.f,127.f));
}
static inline float decode(cache_t x){
    if constexpr(fmt==fp32)return x;
    if constexpr(fmt==fp16)return _cvtsh_ss(x);
    return float(x)*(1.f/16);
}
static inline __m256 decode8(const cache_t*p){
    if constexpr(fmt==fp32) return _mm256_loadu_ps((const float*)p);
    if constexpr(fmt==fp16) return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)p));
    __m256i v;
    if constexpr(fmt==i16) v=_mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)p));
    else v=_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)p));
    return _mm256_mul_ps(_mm256_cvtepi32_ps(v),_mm256_set1_ps(1.f/16));
}
static void norm(const float*x,float*y){
    float s=0;for(int j=0;j<D;j++)s+=x[j]*x[j];
    float a=_mm_cvtss_f32(_mm_rsqrt_ss(_mm_set_ss(s/D+.00001f)));
    for(int j=0;j<D;j++)y[j]=x[j]*a;
}
__attribute__((noinline)) static int step(int token,int slot){
    alignas(32) float x[D],a[D],q[D],k[D],v[D],out[D]={},hid[F],score[T];
    for(int j=0;j<D;j++)x[j]=coeff(net.embedding.data()+bytes(D)*token,j,D);
    norm(x,a);
    project<D,D>(net.q,a,q);project<D,D>(net.k,a,k);project<D,D>(net.v,a,v);
    for(int j=0;j<D;j++){net.key[j][slot]=encode(k[j]);net.value[j][slot]=encode(v[j]);}
    for(int h=0;h<H;h++){
        __m256 total=_mm256_setzero_ps();
        for(int i=0;i<T;i+=8){
            __m256 scores=_mm256_setzero_ps();
            for(int j=h*d;j<(h+1)*d;j++)scores=_mm256_fmadd_ps(
                _mm256_set1_ps(q[j]),decode8(&net.key[j][i]),scores);
            __m256i age=_mm256_and_si256(_mm256_sub_epi32(_mm256_set1_epi32(slot-i),
                _mm256_setr_epi32(0,1,2,3,4,5,6,7)),_mm256_set1_epi32(T-1));
            scores=_mm256_add_ps(_mm256_max_ps(_mm256_setzero_ps(),_mm256_fmadd_ps(
                _mm256_cvtepi32_ps(age),_mm256_set1_ps(-1.f/128),scores)),_mm256_set1_ps(.001f));
            _mm256_store_ps(score+i,scores);
            total=_mm256_add_ps(total,scores);
        }
        __m256 inv=_mm256_set1_ps(_mm_cvtss_f32(_mm_rcp_ss(_mm_set_ss(reduce8(total)))));
        for(int i=0;i<T;i+=8)_mm256_store_ps(score+i,_mm256_mul_ps(_mm256_load_ps(score+i),inv));
        for(int j=h*d;j<(h+1)*d;j++){
            __m256 acc=_mm256_setzero_ps();
            for(int i=0;i<T;i+=8)acc=_mm256_fmadd_ps(_mm256_load_ps(score+i),decode8(&net.value[j][i]),acc);
            out[j]=reduce8(acc);
        }
    }
    project<D,D>(net.o,out,a);
    for(int j=0;j<D;j++)x[j]+=a[j];
    norm(x,a);project<D,F>(net.up,a,hid);
    for(auto &z:hid)z=std::max(0.f,z);
    project<F,D>(net.down,hid,a);
    for(int j=0;j<D;j++)x[j]+=a[j];
    float logits[V];
    norm(x,a);project<D,V>(net.readout,a,logits);
    int next=int(std::max_element(logits,logits+V)-logits);
    emitted=next; return next;
}
static inline uint64_t stamp(){unsigned aux; _mm_lfence();auto r=__rdtscp(&aux);_mm_lfence();return r;}
static double calibration(){
    uint64_t v=1;auto t=stamp();
    for(int i=0;i<4096;i++)asm volatile(".rept 128\n add $1,%0\n .endr":"+r"(v)::"cc");
    return double(stamp()-t)/(4096*128);
}
int main(){
    init_matrix<D,V>(net.embedding);init_matrix<D,V>(net.readout);
    init_matrix<D,D>(net.q);init_matrix<D,D>(net.k);init_matrix<D,D>(net.v);init_matrix<D,D>(net.o);
    init_matrix<D,F>(net.up);init_matrix<F,D>(net.down);
    int tok=1;
    for(int i=0;i<512;i++)tok=step(tok,i%T);
    double ticks[15],cal[30];
    for(int r=0;r<15;r++){
        cal[2*r]=calibration();
        auto start=stamp();
        for(int i=0;i<2048;i++)tok=step(tok,i%T);
        ticks[r]=double(stamp()-start)/2048;
        cal[2*r+1]=calibration();
    }
    std::sort(ticks,ticks+15);auto ref=*std::min_element(cal,cal+30);
    std::printf("%d %d %zu %.4f %.2f %.2f %.2f %.2f %d\n",FORMAT,D,sizeof(net),ref,ticks[0],ticks[7],
                ticks[0]/ref,ticks[7]/ref,tok);
}
