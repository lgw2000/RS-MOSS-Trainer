#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stddef.h>

#ifdef __AVX512F__
enum { L = 16 };
typedef __m512 F;
#define LOAD _mm512_loadu_ps
#define STORE _mm512_storeu_ps
#define SET _mm512_set1_ps
#define FMA _mm512_fmadd_ps
#define SQRT _mm512_sqrt_ps
#else
enum { L = 8 };
typedef __m256 F;
#define LOAD _mm256_loadu_ps
#define STORE _mm256_storeu_ps
#define SET _mm256_set1_ps
#define FMA _mm256_fmadd_ps
#define SQRT _mm256_sqrt_ps
#endif

// out[r] = vector_norm(grad[r*row:(r+1)*row] / count). Same bits as PyTorch,
// which always reduces eight FP32 lanes without FMA. Leaves grad untouched.
void row_norms(const float *g, float *out, size_t rows, size_t row, int threads, float count) {
    __m256 c = _mm256_set1_ps(count);
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (size_t r = 0; r < rows; r++) {
        __m256 a = _mm256_setzero_ps();
        const float *x = g+r*row;
        for (size_t i = 0; i < row; i += 8) {
            __m256 y = _mm256_loadu_ps(x+i)/c;
            a = a + y*y;
        }
        float lane[8];
        _mm256_storeu_ps(lane, a);
        for (int i = 1; i < 8; i++) lane[0] += lane[i];
        out[r] = sqrtf(lane[0]);
    }
}

#ifdef __AVX512F__
static inline __m256i bf16(__m512 p) {
    // Integer RNE also preserves FP32 subnormals, unlike vcvtneps2bf16.
    __m512i u = _mm512_castps_si512(p);
    __m512i odd = _mm512_srli_epi32(u,16) & _mm512_set1_epi32(1);
    u = _mm512_add_epi32(u, _mm512_add_epi32(odd, _mm512_set1_epi32(0x7fff)));
    return _mm512_cvtepi32_epi16(_mm512_srli_epi32(u,16));
}
#else
static inline __m256i bits(__m256 p) {
    __m256i u = _mm256_castps_si256(p);
    __m256i odd = _mm256_and_si256(_mm256_srli_epi32(u,16), _mm256_set1_epi32(1));
    return _mm256_srli_epi32(_mm256_add_epi32(u, _mm256_add_epi32(odd, _mm256_set1_epi32(0x7fff))),16);
}
#endif

// One cache line of BF16 (32 weights) per iteration. Keep the reference
// rounding boundaries. n must be a multiple of 32.
void adam_pack(float *w, float *m, float *v, const float *g, uint16_t *out, size_t n,
               int threads, float count, float clip, float decay, float rate, float bias) {
    // The snapshot is written once and then only read by GPU DMA. Skip its
    // read-for-ownership when a full line can be streamed.
    int stream = !((uintptr_t)out & 63);
    #pragma omp parallel num_threads(threads)
    {
        #pragma omp for schedule(static)
        for (size_t i = 0; i < n; i += 32) {
            F q[32/L];
            for (int k = 0; k < 32/L; k++) {
                size_t j = i+k*L;
                F x = count == 1.f ? LOAD(g+j)*clip : LOAD(g+j)/count*clip;
                F a = LOAD(m+j), b = LOAD(v+j), p = LOAD(w+j)*decay;
                a = FMA(x-a, SET(.1f), a);
                b = FMA(x*.001f, x, b*.999f);
                p = p - (a*rate) / (SQRT(b)/bias + 1e-8f);
                STORE(m+j, a);
                STORE(v+j, b);
                STORE(w+j, p);
                q[k] = p;
            }
            if (!out) continue;
            for (int k = 0; k < 2; k++) {
#ifdef __AVX512F__
                __m256i z = bf16(q[k]);
#else
                __m256i z = _mm256_permute4x64_epi64(_mm256_packus_epi32(bits(q[2*k]),bits(q[2*k+1])),0xd8);
#endif
                if (stream) _mm256_stream_si256((__m256i *)(out+i+16*k), z);
                else _mm256_storeu_si256((__m256i *)(out+i+16*k), z);
            }
        }
        _mm_sfence();
    }
}
