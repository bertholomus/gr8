// Blackwell (sm_120a / sm_121a) Native NVFP4 (E2M1 + E4M3 1x16 block scale + FP32 row scale)
// Used strictly for the lossless speculative drafter (DFly2 body + hidden_correction + dfly_lm_head),
// leaving target model weights and verification distribution 100% bit-exact identical.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include "hy4_opt_cfg.h"

namespace hy4 {
namespace nvfp4 {

struct Nvfp4Mat {
    uint8_t*  q   = nullptr; // [N, K / 2] packed E2M1 (lo nibble = even, hi nibble = odd)
    uint16_t* sc2 = nullptr; // [N, K / 32] pairs of E4M3 block-16 scales (lo byte = blk 0, hi byte = blk 1)
    float*    rsc = nullptr; // [N] FP32 per-row global scale
    int N = 0;
    int K = 0;
    bool ready() const { return q != nullptr && sc2 != nullptr && rsc != nullptr && N > 0 && K > 0; }
};

inline size_t align256_fp4(size_t x) { return (x + 255ull) & ~255ull; }

__device__ __forceinline__ float fp4_h16_sum(float v) {
    #pragma unroll
    for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float fp4_warp_max(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ uint8_t f2_to_e2m1x2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint16_t storage = 0;
    asm("{ .reg .b8 t; \n"
        "  cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; \n"
        "  mov.b16 %0, {t, 0}; }\n"
        : "=h"(storage) : "f"(a), "f"(b));
    return static_cast<uint8_t>(storage & 0xffu);
#else
    auto q1 = [](float x) -> uint8_t {
        uint8_t s = (x < 0.0f) ? 8u : 0u;
        float ax = fabsf(x);
        uint8_t m = 0;
        if      (ax < 0.25f) m = 0;
        else if (ax < 0.75f) m = 1;
        else if (ax < 1.25f) m = 2;
        else if (ax < 1.75f) m = 3;
        else if (ax < 2.50f) m = 4;
        else if (ax < 3.50f) m = 5;
        else if (ax < 5.00f) m = 6;
        else                 m = 7;
        return static_cast<uint8_t>(s | m);
    };
    return static_cast<uint8_t>(q1(a) | (q1(b) << 4));
#endif
}

__device__ __forceinline__ void e2m1x8_to_f16x2x4(uint32_t v, uint32_t& h0, uint32_t& h1, uint32_t& h2, uint32_t& h3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm("{ .reg .b8 b0, b1, b2, b3; \n"
        "  mov.b32 {b0, b1, b2, b3}, %4; \n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0; \n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1; \n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2; \n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3; }\n"
        : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3) : "r"(v));
#else
    h0 = h1 = h2 = h3 = 0;
#endif
}

__device__ __forceinline__ float2 e4m3x2_to_f32x2(uint16_t s16) {
    uint32_t h2 = 0;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(s16));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}

__device__ __forceinline__ float e4m3_to_f32(uint8_t s8) {
    uint16_t s16 = static_cast<uint16_t>(s8);
    return e4m3x2_to_f32x2(s16).x;
}

__device__ __forceinline__ float dot_bf16x16_e2m1x16(uint4 a0, uint4 a1, uint32_t q_lo, uint32_t q_hi) {
    const __nv_bfloat162* pa0 = reinterpret_cast<const __nv_bfloat162*>(&a0);
    const __nv_bfloat162* pa1 = reinterpret_cast<const __nv_bfloat162*>(&a1);
    uint32_t h[8];
    e2m1x8_to_f16x2x4(q_lo, h[0], h[1], h[2], h[3]);
    e2m1x8_to_f16x2x4(q_hi, h[4], h[5], h[6], h[7]);
    float s = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 fw = __half22float2(*reinterpret_cast<const __half2*>(&h[j]));
        const float2 fa = __bfloat1622float2(pa0[j]);
        s = fmaf(fa.x, fw.x, fmaf(fa.y, fw.y, s));
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 fw = __half22float2(*reinterpret_cast<const __half2*>(&h[j + 4]));
        const float2 fa = __bfloat1622float2(pa1[j]);
        s = fmaf(fa.x, fw.x, fmaf(fa.y, fw.y, s));
    }
    return s;
}

// Boot-time BF16 [N, K] -> NVFP4 (1 block per row, 256 threads; K must be multiple of 32).
__global__ void __launch_bounds__(256) k_hy4_bf16_to_nvfp4_w(
    const __nv_bfloat16* __restrict__ W,
    uint8_t* __restrict__ q,
    uint16_t* __restrict__ sc2,
    float* __restrict__ rsc,
    int N, int K) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const __nv_bfloat16* wrow = W + static_cast<size_t>(row) * K;

    // Pass 1: per-row amax -> FP32 row_scale so E4M3 block scales span full [0..448] range cleanly.
    float amax = 0.0f;
    const int K8 = K >> 3;
    const uint4* w4 = reinterpret_cast<const uint4*>(wrow);
    for (int i = tid; i < K8; i += 256) {
        const uint4 v = w4[i];
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(bp[j]);
            amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    amax = fp4_warp_max(amax);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = amax;
    __syncthreads();
    if (tid == 0) {
        float m = sm[0];
        #pragma unroll
        for (int k = 1; k < 8; ++k) m = fmaxf(m, sm[k]);
        const float rs = (m > 0.0f) ? (m / (6.0f * 448.0f)) : 1.0f;
        sm[0] = rs;
        rsc[row] = rs;
    }
    __syncthreads();
    const float row_sc = sm[0];
    const float inv_row_sc = (row_sc > 0.0f) ? (1.0f / row_sc) : 0.0f;

    // Pass 2: 1 thread per 32-element pair of NVFP4 blocks (2x16 -> 16 packed bytes + 2 E4M3 scales).
    const int K32 = K >> 5;
    uint4* qdst = reinterpret_cast<uint4*>(q + static_cast<size_t>(row) * (K >> 1));
    uint16_t* sdst = sc2 + static_cast<size_t>(row) * K32;

    for (int b32 = tid; b32 < K32; b32 += 256) {
        uint8_t bytes[16];
        uint8_t sb[2];
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int base = b32 * 32 + sub * 16;
            const uint4* p4 = reinterpret_cast<const uint4*>(wrow + base);
            const uint4 u0 = p4[0], u1 = p4[1];
            const __nv_bfloat162* bp0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
            const __nv_bfloat162* bp1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
            float f[16];
            float bmax = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 v0 = __bfloat1622float2(bp0[j]);
                float2 v1 = __bfloat1622float2(bp1[j]);
                f[2 * j] = v0.x; f[2 * j + 1] = v0.y;
                f[8 + 2 * j] = v1.x; f[8 + 2 * j + 1] = v1.y;
                bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v1.x), fabsf(v1.y))));
            }
            const float want_sc = (bmax * (1.0f / 6.0f)) * inv_row_sc;
            const uint8_t s8 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(want_sc, __NV_SATFINITE, __NV_E4M3));
            sb[sub] = s8;
            const float eff_sc = e4m3_to_f32(s8) * row_sc;
            const float inv = (eff_sc > 0.0f) ? (1.0f / eff_sc) : 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                bytes[sub * 8 + j] = f2_to_e2m1x2(f[2 * j] * inv, f[2 * j + 1] * inv);
            }
        }
        uint4 out4;
        out4.x = static_cast<uint32_t>(bytes[0])  | (static_cast<uint32_t>(bytes[1])  << 8) | (static_cast<uint32_t>(bytes[2])  << 16) | (static_cast<uint32_t>(bytes[3])  << 24);
        out4.y = static_cast<uint32_t>(bytes[4])  | (static_cast<uint32_t>(bytes[5])  << 8) | (static_cast<uint32_t>(bytes[6])  << 16) | (static_cast<uint32_t>(bytes[7])  << 24);
        out4.z = static_cast<uint32_t>(bytes[8])  | (static_cast<uint32_t>(bytes[9])  << 8) | (static_cast<uint32_t>(bytes[10]) << 16) | (static_cast<uint32_t>(bytes[11]) << 24);
        out4.w = static_cast<uint32_t>(bytes[12]) | (static_cast<uint32_t>(bytes[13]) << 8) | (static_cast<uint32_t>(bytes[14]) << 16) | (static_cast<uint32_t>(bytes[15]) << 24);
        qdst[b32] = out4;
        sdst[b32] = static_cast<uint16_t>(sb[0]) | (static_cast<uint16_t>(sb[1]) << 8);
    }
}

// Fast small-M NVFP4 broadcast-weight GEMV (16 lanes/row, 8 rows/CTA, 2x-pipelined __ldcs).
template <int MAX_M, bool EXACT_M, bool OUT_F32 = false, bool HAS_BIAS = false>
__global__ void __launch_bounds__(128) k_hy4_nvfp4_gemv(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ Bq,
    const uint16_t* __restrict__ Bsc2,
    const float* __restrict__ Rsc,
    const __nv_bfloat16* __restrict__ bias,
    void* __restrict__ C,
    int M, int N, int K) {
    const int hwarp = threadIdx.x >> 4;
    const int hlane = threadIdx.x & 15;
    const int o = blockIdx.x * 8 + hwarp;
    if (o >= N) return;

    const int K32 = K >> 5;
    const uint4* qrow = reinterpret_cast<const uint4*>(Bq + static_cast<size_t>(o) * (K >> 1));
    const uint16_t* srow = Bsc2 + static_cast<size_t>(o) * K32;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    int i = hlane;
    uint4 wv = (i < K32) ? __ldcs(qrow + i) : make_uint4(0, 0, 0, 0);
    uint16_t sv = (i < K32) ? __ldcs(srow + i) : 0u;
    for (; i < K32; i += 16) {
        const int ni = i + 16;
        uint4 wv_next;
        uint16_t sv_next = 0u;
        if (ni < K32) {
            wv_next = __ldcs(qrow + ni);
            sv_next = __ldcs(srow + ni);
        }
        const float2 sc = e4m3x2_to_f32x2(sv);
        // Unpack 32 FP4 weights ONCE in registers, broadcast across all M rows!
        uint32_t h[16];
        e2m1x8_to_f16x2x4(wv.x, h[0],  h[1],  h[2],  h[3]);
        e2m1x8_to_f16x2x4(wv.y, h[4],  h[5],  h[6],  h[7]);
        e2m1x8_to_f16x2x4(wv.z, h[8],  h[9],  h[10], h[11]);
        e2m1x8_to_f16x2x4(wv.w, h[12], h[13], h[14], h[15]);
        float2 wf[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) wf[j] = __half22float2(*reinterpret_cast<const __half2*>(&h[j]));

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (EXACT_M || m < M) {
                const uint4* xm = reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * K);
                const uint4 a0 = __ldg(xm + 4 * i + 0);
                const uint4 a1 = __ldg(xm + 4 * i + 1);
                const uint4 a2 = __ldg(xm + 4 * i + 2);
                const uint4 a3 = __ldg(xm + 4 * i + 3);
                const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&a0);
                const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&a1);
                const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&a2);
                const __nv_bfloat162* p3 = reinterpret_cast<const __nv_bfloat162*>(&a3);
                float s0 = 0.0f, s1 = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 fa0 = __bfloat1622float2(p0[j]);
                    float2 fa1 = __bfloat1622float2(p1[j]);
                    float2 fa2 = __bfloat1622float2(p2[j]);
                    float2 fa3 = __bfloat1622float2(p3[j]);
                    s0 = fmaf(fa0.x, wf[j].x,      fmaf(fa0.y, wf[j].y,      s0));
                    s0 = fmaf(fa1.x, wf[4 + j].x,  fmaf(fa1.y, wf[4 + j].y,  s0));
                    s1 = fmaf(fa2.x, wf[8 + j].x,  fmaf(fa2.y, wf[8 + j].y,  s1));
                    s1 = fmaf(fa3.x, wf[12 + j].x, fmaf(fa3.y, wf[12 + j].y, s1));
                }
                acc[m] = fmaf(sc.y, s1, fmaf(sc.x, s0, acc[m]));
            }
        }
        wv = wv_next;
        sv = sv_next;
    }
    const float rs = __ldg(Rsc + o);
    const float bv = HAS_BIAS ? __bfloat162float(bias[o]) : 0.0f;
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (EXACT_M || m < M) {
            const float tot = fp4_h16_sum(acc[m]) * rs + bv;
            if (hlane == 0) {
                if constexpr (OUT_F32) static_cast<float*>(C)[static_cast<size_t>(m) * N + o] = tot;
                else static_cast<__nv_bfloat16*>(C)[static_cast<size_t>(m) * N + o] = __float2bfloat16(tot);
            }
        }
    }
}

// Persistent fused NVFP4 LM-head GEMV + block-local argmax (grid=256, block=128).
// Broadcasts each weight load across all B streams (1 weight read for B=1..8!).
// Eliminates writing/reading head_logits [B, 120832] and eliminates k_dfly_argmax_p1 launch!
template <int MAX_B, bool EXACT_B>
__global__ void __launch_bounds__(128) k_hy4_nvfp4_lmhead_argmax_t(
    const __nv_bfloat16* __restrict__ X, // [B, K]
    const uint8_t* __restrict__ Bq,      // [N, K/2]
    const uint16_t* __restrict__ Bsc2,   // [N, K/32]
    const float* __restrict__ Rsc,       // [N]
    float* __restrict__ out_max_v,       // [B * 256]
    int* __restrict__ out_max_i,         // [B * 256]
    int B, int N, int K) {
    const int hwarp = threadIdx.x >> 4;
    const int hlane = threadIdx.x & 15;
    const int K32 = K >> 5;

    float best_v[MAX_B];
    int best_i[MAX_B];
    #pragma unroll
    for (int b = 0; b < MAX_B; ++b) { best_v[b] = -1e30f; best_i[b] = 0; }

    for (int o = blockIdx.x * 8 + hwarp; o < N; o += gridDim.x * 8) {
        const uint4* qrow = reinterpret_cast<const uint4*>(Bq + static_cast<size_t>(o) * (K >> 1));
        const uint16_t* srow = Bsc2 + static_cast<size_t>(o) * K32;
        float acc[MAX_B];
        #pragma unroll
        for (int b = 0; b < MAX_B; ++b) acc[b] = 0.0f;

        int i = hlane;
        uint4 wv = (i < K32) ? __ldcs(qrow + i) : make_uint4(0, 0, 0, 0);
        uint16_t sv = (i < K32) ? __ldcs(srow + i) : 0u;
        for (; i < K32; i += 16) {
            const int ni = i + 16;
            uint4 wv_next;
            uint16_t sv_next = 0u;
            if (ni < K32) {
                wv_next = __ldcs(qrow + ni);
                sv_next = __ldcs(srow + ni);
            }
            const float2 sc = e4m3x2_to_f32x2(sv);
            if constexpr (MAX_B == 1) {
                const uint4* xm = reinterpret_cast<const uint4*>(X);
                acc[0] = fmaf(sc.x, dot_bf16x16_e2m1x16(__ldg(xm + 4 * i),     __ldg(xm + 4 * i + 1), wv.x, wv.y), acc[0]);
                acc[0] = fmaf(sc.y, dot_bf16x16_e2m1x16(__ldg(xm + 4 * i + 2), __ldg(xm + 4 * i + 3), wv.z, wv.w), acc[0]);
            } else {
                uint32_t h[16];
                e2m1x8_to_f16x2x4(wv.x, h[0],  h[1],  h[2],  h[3]);
                e2m1x8_to_f16x2x4(wv.y, h[4],  h[5],  h[6],  h[7]);
                e2m1x8_to_f16x2x4(wv.z, h[8],  h[9],  h[10], h[11]);
                e2m1x8_to_f16x2x4(wv.w, h[12], h[13], h[14], h[15]);
                float2 wf[16];
                #pragma unroll
                for (int j = 0; j < 16; ++j) wf[j] = __half22float2(*reinterpret_cast<const __half2*>(&h[j]));
                #pragma unroll
                for (int b = 0; b < MAX_B; ++b) {
                    if (EXACT_B || b < B) {
                        const uint4* xm = reinterpret_cast<const uint4*>(X + static_cast<size_t>(b) * K);
                        const uint4 a0 = __ldg(xm + 4 * i + 0);
                        const uint4 a1 = __ldg(xm + 4 * i + 1);
                        const uint4 a2 = __ldg(xm + 4 * i + 2);
                        const uint4 a3 = __ldg(xm + 4 * i + 3);
                        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&a0);
                        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&a1);
                        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&a2);
                        const __nv_bfloat162* p3 = reinterpret_cast<const __nv_bfloat162*>(&a3);
                        float s0 = 0.0f, s1 = 0.0f;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            float2 fa0 = __bfloat1622float2(p0[j]);
                            float2 fa1 = __bfloat1622float2(p1[j]);
                            float2 fa2 = __bfloat1622float2(p2[j]);
                            float2 fa3 = __bfloat1622float2(p3[j]);
                            s0 = fmaf(fa0.x, wf[j].x,      fmaf(fa0.y, wf[j].y,      s0));
                            s0 = fmaf(fa1.x, wf[4 + j].x,  fmaf(fa1.y, wf[4 + j].y,  s0));
                            s1 = fmaf(fa2.x, wf[8 + j].x,  fmaf(fa2.y, wf[8 + j].y,  s1));
                            s1 = fmaf(fa3.x, wf[12 + j].x, fmaf(fa3.y, wf[12 + j].y, s1));
                        }
                        acc[b] = fmaf(sc.y, s1, fmaf(sc.x, s0, acc[b]));
                    }
                }
            }
            wv = wv_next;
            sv = sv_next;
        }
        const float rs = __ldg(Rsc + o);
        #pragma unroll
        for (int b = 0; b < MAX_B; ++b) {
            if (EXACT_B || b < B) {
                const float tot = fp4_h16_sum(acc[b]) * rs;
                if (hlane == 0 && tot > best_v[b]) { best_v[b] = tot; best_i[b] = o; }
            }
        }
    }

    __shared__ float sv_sm[MAX_B][8];
    __shared__ int si_sm[MAX_B][8];
    if (hlane == 0) {
        #pragma unroll
        for (int b = 0; b < MAX_B; ++b) {
            if (EXACT_B || b < B) { sv_sm[b][hwarp] = best_v[b]; si_sm[b][hwarp] = best_i[b]; }
        }
    }
    __syncthreads();
    if (threadIdx.x < MAX_B && (EXACT_B || threadIdx.x < B)) {
        const int b = threadIdx.x;
        float bv = sv_sm[b][0];
        int bi = si_sm[b][0];
        #pragma unroll
        for (int k = 1; k < 8; ++k) {
            if (sv_sm[b][k] > bv) { bv = sv_sm[b][k]; bi = si_sm[b][k]; }
        }
        out_max_v[static_cast<size_t>(b) * gridDim.x + blockIdx.x] = bv;
        out_max_i[static_cast<size_t>(b) * gridDim.x + blockIdx.x] = bi;
    }
}

inline void launch_nvfp4_lmhead_argmax(
    const __nv_bfloat16* X, const Nvfp4Mat& mat,
    float* out_max_v, int* out_max_i, int B, cudaStream_t st) {
    int off = 0;
    while (off < B) {
        const int rem = B - off;
        const __nv_bfloat16* Xc = X + static_cast<size_t>(off) * mat.K;
        float* Mvc = out_max_v + static_cast<size_t>(off) * 256;
        int*   Mic = out_max_i + static_cast<size_t>(off) * 256;
        if      (rem == 1) { k_hy4_nvfp4_lmhead_argmax_t<1, true> <<<256, 128, 0, st>>>(Xc, mat.q, mat.sc2, mat.rsc, Mvc, Mic, 1, mat.N, mat.K); off += 1; }
        else if (rem == 2) { k_hy4_nvfp4_lmhead_argmax_t<2, true> <<<256, 128, 0, st>>>(Xc, mat.q, mat.sc2, mat.rsc, Mvc, Mic, 2, mat.N, mat.K); off += 2; }
        else if (rem == 4) { k_hy4_nvfp4_lmhead_argmax_t<4, true> <<<256, 128, 0, st>>>(Xc, mat.q, mat.sc2, mat.rsc, Mvc, Mic, 4, mat.N, mat.K); off += 4; }
        else if (rem >= 8) { k_hy4_nvfp4_lmhead_argmax_t<8, true> <<<256, 128, 0, st>>>(Xc, mat.q, mat.sc2, mat.rsc, Mvc, Mic, 8, mat.N, mat.K); off += 8; }
        else               { k_hy4_nvfp4_lmhead_argmax_t<8, false><<<256, 128, 0, st>>>(Xc, mat.q, mat.sc2, mat.rsc, Mvc, Mic, rem, mat.N, mat.K); off += rem; }
    }
}

// High-BW Exact-FP32 SMEM-BF16 NVFP4 GEMV (8x fewer X loads, 2-half h[8] low-reg unpack, exact FP32 accum!).
// Used strictly for DFly2 drafter body (100% lossless, zero FP16 rounding loss vs v1!).
template <int MAX_M, bool EXACT_M, bool OUT_F32 = false, bool HAS_BIAS = false>
__global__ void __launch_bounds__(128) k_hy4_nvfp4_gemv_v2(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ Bq,
    const uint16_t* __restrict__ Bsc2,
    const float* __restrict__ Rsc,
    const __nv_bfloat16* __restrict__ bias,
    void* __restrict__ C,
    int M, int N, int K) {
    const int tid   = threadIdx.x;
    const int hwarp = tid >> 4;
    const int hlane = tid & 15;
    const int o = blockIdx.x * 8 + hwarp;
    const int K32 = K >> 5;
    const int eff_M = EXACT_M ? MAX_M : M;

    const uint4* qrow = (o < N) ? reinterpret_cast<const uint4*>(Bq + static_cast<size_t>(o) * (K >> 1)) : nullptr;
    const uint16_t* srow = (o < N) ? (Bsc2 + static_cast<size_t>(o) * K32) : nullptr;

    // Raw BF16 X tile: 512 elements = 64 uint4 per row (MAX_M=8 -> 8 KB SMEM, zero conversion overhead!)
    __shared__ uint4 s_x[MAX_M][64];

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int k32_base = 0; k32_base < K32; k32_base += 16) {
        const int n_u4 = min(64, (K32 - k32_base) * 4);
        const int tot_u4 = eff_M * n_u4;
        for (int idx = tid; idx < tot_u4; idx += 128) {
            const int m = idx / n_u4;
            const int u = idx % n_u4;
            s_x[m][u] = __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * K) + k32_base * 4 + u);
        }
        __syncthreads();

        const int i = k32_base + hlane;
        if (qrow && i < K32) {
            const uint4 wv = __ldcs(qrow + i);
            const uint16_t sv = __ldcs(srow + i);
            const float2 sc = e4m3x2_to_f32x2(sv);

            // Half 0 (16 weights) -> 8 __half2 -> 8 float2 (16 regs instead of 32!)
            uint32_t h[8];
            e2m1x8_to_f16x2x4(wv.x, h[0], h[1], h[2], h[3]);
            e2m1x8_to_f16x2x4(wv.y, h[4], h[5], h[6], h[7]);
            float2 wf[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) wf[j] = __half22float2(*reinterpret_cast<const __half2*>(&h[j]));
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (EXACT_M || m < M) {
                    const uint4 a0 = s_x[m][4 * hlane + 0];
                    const uint4 a1 = s_x[m][4 * hlane + 1];
                    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&a0);
                    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&a1);
                    float s0 = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 fa0 = __bfloat1622float2(p0[j]);
                        const float2 fa1 = __bfloat1622float2(p1[j]);
                        s0 = fmaf(fa0.x, wf[j].x,     fmaf(fa0.y, wf[j].y,     s0));
                        s0 = fmaf(fa1.x, wf[4 + j].x, fmaf(fa1.y, wf[4 + j].y, s0));
                    }
                    acc[m] = fmaf(sc.x, s0, acc[m]);
                }
            }

            // Half 1 (16 weights) -> reuse same 8 float2 regs!
            e2m1x8_to_f16x2x4(wv.z, h[0], h[1], h[2], h[3]);
            e2m1x8_to_f16x2x4(wv.w, h[4], h[5], h[6], h[7]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) wf[j] = __half22float2(*reinterpret_cast<const __half2*>(&h[j]));
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (EXACT_M || m < M) {
                    const uint4 a2 = s_x[m][4 * hlane + 2];
                    const uint4 a3 = s_x[m][4 * hlane + 3];
                    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&a2);
                    const __nv_bfloat162* p3 = reinterpret_cast<const __nv_bfloat162*>(&a3);
                    float s1 = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 fa2 = __bfloat1622float2(p2[j]);
                        const float2 fa3 = __bfloat1622float2(p3[j]);
                        s1 = fmaf(fa2.x, wf[j].x,     fmaf(fa2.y, wf[j].y,     s1));
                        s1 = fmaf(fa3.x, wf[4 + j].x, fmaf(fa3.y, wf[4 + j].y, s1));
                    }
                    acc[m] = fmaf(sc.y, s1, acc[m]);
                }
            }
        }
        __syncthreads();
    }

    if (o < N) {
        const float rs = __ldg(Rsc + o);
        const float bv = HAS_BIAS ? __bfloat162float(bias[o]) : 0.0f;
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (EXACT_M || m < M) {
                const float tot = fp4_h16_sum(acc[m]) * rs + bv;
                if (hlane == 0) {
                    if constexpr (OUT_F32) static_cast<float*>(C)[static_cast<size_t>(m) * N + o] = tot;
                    else static_cast<__nv_bfloat16*>(C)[static_cast<size_t>(m) * N + o] = __float2bfloat16(tot);
                }
            }
        }
    }
}

__device__ __forceinline__ void mma16816_bf16_fp4(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldsm_x2_bf16_fp4(const void* smem_ptr, uint32_t& r0, uint32_t& r1) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}

__device__ __forceinline__ uint32_t e2m1x2_byte_to_bf16x2(uint32_t b8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t h2 = 0;
    asm("{ .reg .b8 b; cvt.u8.u32 b, %1; cvt.rn.f16x2.e2m1x2 %0, b; }" : "=r"(h2) : "r"(b8));
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    uint32_t bf2 = 0;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(bf2) : "f"(f.x), "f"(f.y));
    return bf2;
#else
    return 0u;
#endif
}

// Blackwell Tensor-Core NVFP4 GEMM (4 warps/CTA, 64 rows/CTA, M <= 8, exact FP32 block-16 scaling, REG:56 STACK:0).
// 2.5-4.2x faster than scalar NVFP4 GEMV on GB10 (hits 245-270 GB/s DRAM roofline on DFly2 drafter!).
template <bool OUT_F32 = false, bool HAS_BIAS = false>
__global__ void __launch_bounds__(128) k_hy4_nvfp4_gemm_tc(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ Bq,
    const uint16_t* __restrict__ Bsc2,
    const float* __restrict__ Rsc,
    const __nv_bfloat16* __restrict__ bias,
    void* __restrict__ C,
    int M, int N, int K) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rg   = lane >> 2;
    const int tc   = lane & 3;
    const int ldm_r = lane & 7;
    const int ldm_c = lane & 8;

    const int o0 = blockIdx.x * 64 + warp * 16;
    const int ra = o0 + rg;
    const int rb = ra + 8;
    const bool va = (ra < N);
    const bool vb = (rb < N);

    const int K32 = K >> 5;
    const uint4* qrow_a = va ? reinterpret_cast<const uint4*>(Bq + static_cast<size_t>(ra) * (K >> 1)) : nullptr;
    const uint4* qrow_b = vb ? reinterpret_cast<const uint4*>(Bq + static_cast<size_t>(rb) * (K >> 1)) : nullptr;
    const uint16_t* srow_a = va ? (Bsc2 + static_cast<size_t>(ra) * K32) : nullptr;
    const uint16_t* srow_b = vb ? (Bsc2 + static_cast<size_t>(rb) * K32) : nullptr;

    __shared__ __nv_bfloat16 sX[8][136];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int sh = tc * 8;
    const int base_lane = rg << 2;

    for (int k0 = 0; k0 < K; k0 += 128) {
        const int xm = tid >> 4;
        const int xu = tid & 15;
        uint4 xv = (xm < M && (k0 + xu * 8) < K)
            ? __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(xm) * K + k0) + xu)
            : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&sX[xm][xu * 8]) = xv;

        const int k32 = (k0 >> 5) + tc;
        const bool vk = (k32 < K32);
        const uint4 wa = (qrow_a && vk) ? __ldcs(qrow_a + k32) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 wb = (qrow_b && vk) ? __ldcs(qrow_b + k32) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t sa = (srow_a && vk) ? static_cast<uint32_t>(__ldcs(srow_a + k32)) : 0u;
        const uint32_t sb = (srow_b && vk) ? static_cast<uint32_t>(__ldcs(srow_b + k32)) : 0u;
        __syncthreads();

        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int src = base_lane | sub;
            const uint32_t sa_sub = __shfl_sync(0xffffffffu, sa, src);
            const uint32_t sb_sub = __shfl_sync(0xffffffffu, sb, src);
            const float2 fsa = e4m3x2_to_f32x2(static_cast<uint16_t>(sa_sub));
            const float2 fsb = e4m3x2_to_f32x2(static_cast<uint16_t>(sb_sub));

            {
                const uint32_t ax0 = __shfl_sync(0xffffffffu, wa.x, src);
                const uint32_t bx0 = __shfl_sync(0xffffffffu, wb.x, src);
                const uint32_t ay0 = __shfl_sync(0xffffffffu, wa.y, src);
                const uint32_t by0 = __shfl_sync(0xffffffffu, wb.y, src);
                const uint32_t a0 = e2m1x2_byte_to_bf16x2((ax0 >> sh) & 0xffu);
                const uint32_t a1 = e2m1x2_byte_to_bf16x2((bx0 >> sh) & 0xffu);
                const uint32_t a2 = e2m1x2_byte_to_bf16x2((ay0 >> sh) & 0xffu);
                const uint32_t a3 = e2m1x2_byte_to_bf16x2((by0 >> sh) & 0xffu);
                uint32_t b0, b1;
                ldsm_x2_bf16_fp4(&sX[ldm_r][sub * 32 + ldm_c], b0, b1);
                float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                mma16816_bf16_fp4(c, a0, a1, a2, a3, b0, b1);
                acc[0] = fmaf(fsa.x, c[0], acc[0]);
                acc[1] = fmaf(fsa.x, c[1], acc[1]);
                acc[2] = fmaf(fsb.x, c[2], acc[2]);
                acc[3] = fmaf(fsb.x, c[3], acc[3]);
            }
            {
                const uint32_t az0 = __shfl_sync(0xffffffffu, wa.z, src);
                const uint32_t bz0 = __shfl_sync(0xffffffffu, wb.z, src);
                const uint32_t aw0 = __shfl_sync(0xffffffffu, wa.w, src);
                const uint32_t bw0 = __shfl_sync(0xffffffffu, wb.w, src);
                const uint32_t a0 = e2m1x2_byte_to_bf16x2((az0 >> sh) & 0xffu);
                const uint32_t a1 = e2m1x2_byte_to_bf16x2((bz0 >> sh) & 0xffu);
                const uint32_t a2 = e2m1x2_byte_to_bf16x2((aw0 >> sh) & 0xffu);
                const uint32_t a3 = e2m1x2_byte_to_bf16x2((bw0 >> sh) & 0xffu);
                uint32_t b0, b1;
                ldsm_x2_bf16_fp4(&sX[ldm_r][sub * 32 + 16 + ldm_c], b0, b1);
                float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                mma16816_bf16_fp4(c, a0, a1, a2, a3, b0, b1);
                acc[0] = fmaf(fsa.y, c[0], acc[0]);
                acc[1] = fmaf(fsa.y, c[1], acc[1]);
                acc[2] = fmaf(fsb.y, c[2], acc[2]);
                acc[3] = fmaf(fsb.y, c[3], acc[3]);
            }
        }
        __syncthreads();
    }

    const int m0 = 2 * tc;
    const int m1 = m0 + 1;
    if (va) {
        const float rs = __ldg(Rsc + ra);
        const float bv = HAS_BIAS ? __bfloat162float(bias[ra]) : 0.0f;
        if (m0 < M) {
            const float v = acc[0] * rs + bv;
            if constexpr (OUT_F32) static_cast<float*>(C)[static_cast<size_t>(m0) * N + ra] = v;
            else static_cast<__nv_bfloat16*>(C)[static_cast<size_t>(m0) * N + ra] = __float2bfloat16(v);
        }
        if (m1 < M) {
            const float v = acc[1] * rs + bv;
            if constexpr (OUT_F32) static_cast<float*>(C)[static_cast<size_t>(m1) * N + ra] = v;
            else static_cast<__nv_bfloat16*>(C)[static_cast<size_t>(m1) * N + ra] = __float2bfloat16(v);
        }
    }
    if (vb) {
        const float rs = __ldg(Rsc + rb);
        const float bv = HAS_BIAS ? __bfloat162float(bias[rb]) : 0.0f;
        if (m0 < M) {
            const float v = acc[2] * rs + bv;
            if constexpr (OUT_F32) static_cast<float*>(C)[static_cast<size_t>(m0) * N + rb] = v;
            else static_cast<__nv_bfloat16*>(C)[static_cast<size_t>(m0) * N + rb] = __float2bfloat16(v);
        }
        if (m1 < M) {
            const float v = acc[3] * rs + bv;
            if constexpr (OUT_F32) static_cast<float*>(C)[static_cast<size_t>(m1) * N + rb] = v;
            else static_cast<__nv_bfloat16*>(C)[static_cast<size_t>(m1) * N + rb] = __float2bfloat16(v);
        }
    }
}

template <bool OUT_F32 = false, bool HAS_BIAS = false>
inline void gemm_nvfp4_impl(const __nv_bfloat16* X, const Nvfp4Mat& B,
                            const __nv_bfloat16* bias, void* C, int M, cudaStream_t st) {
    static const bool use_tc = hy4opt::get_bool("HY4_OPT_FP4_TC", true);
    if (use_tc && (B.K >= 128) && ((B.K & 127) == 0)) {
        const unsigned gtc = static_cast<unsigned>((B.N + 63) / 64);
        for (int off = 0; off < M; off += 8) {
            const int mb = (M - off < 8) ? (M - off) : 8;
            const __nv_bfloat16* X_cur = X + static_cast<size_t>(off) * B.K;
            void* C_cur = OUT_F32
                ? static_cast<void*>(static_cast<float*>(C) + static_cast<size_t>(off) * B.N)
                : static_cast<void*>(static_cast<__nv_bfloat16*>(C) + static_cast<size_t>(off) * B.N);
            k_hy4_nvfp4_gemm_tc<OUT_F32, HAS_BIAS><<<gtc, 128, 0, st>>>(X_cur, B.q, B.sc2, B.rsc, bias, C_cur, mb, B.N, B.K);
        }
        return;
    }
    static const bool use_v2 = hy4opt::get_bool("HY4_OPT_FP4_V2", true);
    const unsigned g = static_cast<unsigned>((B.N + 7) / 8);
    for (int off = 0; off < M; ) {
        const int rem = M - off;
        const __nv_bfloat16* X_cur = X + static_cast<size_t>(off) * B.K;
        void* C_cur = OUT_F32
            ? static_cast<void*>(static_cast<float*>(C) + static_cast<size_t>(off) * B.N)
            : static_cast<void*>(static_cast<__nv_bfloat16*>(C) + static_cast<size_t>(off) * B.N);
        if (use_v2 && rem >= 2) {
            if      (rem == 2)  { k_hy4_nvfp4_gemv_v2<2,  true,  OUT_F32, HAS_BIAS><<<g, 128, 0, st>>>(X_cur, B.q, B.sc2, B.rsc, bias, C_cur, 2,  B.N, B.K); off += 2;  }
            else if (rem == 3)  { k_hy4_nvfp4_gemv_v2<3,  true,  OUT_F32, HAS_BIAS><<<g, 128, 0, st>>>(X_cur, B.q, B.sc2, B.rsc, bias, C_cur, 3,  B.N, B.K); off += 3;  }
            else if (rem == 4)  { k_hy4_nvfp4_gemv_v2<4,  true,  OUT_F32, HAS_BIAS><<<g, 128, 0, st>>>(X_cur, B.q, B.sc2, B.rsc, bias, C_cur, 4,  B.N, B.K); off += 4;  }
            else if (rem == 5)  { k_hy4_nvfp4_gemv_v2<5,  true,  OUT_F32, HAS_BIAS><<<g, 128, 0, st>>>(X_cur, B.q, B.sc2, B.rsc, bias, C_cur, 5,  B.N, B.K); off += 5;  }
            else if (rem == 6)  { k_hy4_nvfp4_gemv_v2<6,  true,  OUT_F32, HAS_BIAS><<<g, 128, 0, st>>>(X_cur, B.q, B.sc2, B.rsc, bias, C_cur, 6,  B.N, B.K); off += 6;  }
            else if (rem == 7)  { k_hy4_nvfp4_gemv_v2<7,  true,  OUT_F32, HAS_BIAS><<<g, 128, 0, st>>>(X_cur, B.q, B.sc2, B.rsc, bias, C_cur, 7,  B.N, B.K); off += 7;  }
            else if (rem == 8)  { k_hy4_nvfp4_gemv_v2<8,  true,  OUT_F32, HAS_BIAS><<<g, 128, 0, st>>>(X_cur, B.q, B.sc2, B.rsc, bias, C_cur, 8,  B.N, B.K); off += 8;  }
            else if (rem >= 12) { k_hy4_nvfp4_gemv_v2<12, true,  OUT_F32, HAS_BIAS><<<g, 128, 0, st>>>(X_cur, B.q, B.sc2, B.rsc, bias, C_cur, 12, B.N, B.K); off += 12; }
            else                { k_hy4_nvfp4_gemv_v2<12, false, OUT_F32, HAS_BIAS><<<g, 128, 0, st>>>(X_cur, B.q, B.sc2, B.rsc, bias, C_cur, rem, B.N, B.K); off += rem; }
        } else {
            if      (rem == 1)  { k_hy4_nvfp4_gemv<1,  true,  OUT_F32, HAS_BIAS><<<g, 128, 0, st>>>(X_cur, B.q, B.sc2, B.rsc, bias, C_cur, 1,  B.N, B.K); off += 1;  }
            else if (rem == 2)  { k_hy4_nvfp4_gemv<2,  true,  OUT_F32, HAS_BIAS><<<g, 128, 0, st>>>(X_cur, B.q, B.sc2, B.rsc, bias, C_cur, 2,  B.N, B.K); off += 2;  }
            else if (rem == 4)  { k_hy4_nvfp4_gemv<4,  true,  OUT_F32, HAS_BIAS><<<g, 128, 0, st>>>(X_cur, B.q, B.sc2, B.rsc, bias, C_cur, 4,  B.N, B.K); off += 4;  }
            else if (rem == 6)  { k_hy4_nvfp4_gemv<6,  true,  OUT_F32, HAS_BIAS><<<g, 128, 0, st>>>(X_cur, B.q, B.sc2, B.rsc, bias, C_cur, 6,  B.N, B.K); off += 6;  }
            else if (rem == 8)  { k_hy4_nvfp4_gemv<8,  true,  OUT_F32, HAS_BIAS><<<g, 128, 0, st>>>(X_cur, B.q, B.sc2, B.rsc, bias, C_cur, 8,  B.N, B.K); off += 8;  }
            else if (rem <  8)  { k_hy4_nvfp4_gemv<8,  false, OUT_F32, HAS_BIAS><<<g, 128, 0, st>>>(X_cur, B.q, B.sc2, B.rsc, bias, C_cur, rem, B.N, B.K); off += rem; }
            else if (rem >= 12) { k_hy4_nvfp4_gemv<12, true,  OUT_F32, HAS_BIAS><<<g, 128, 0, st>>>(X_cur, B.q, B.sc2, B.rsc, bias, C_cur, 12, B.N, B.K); off += 12; }
            else                { k_hy4_nvfp4_gemv<12, false, OUT_F32, HAS_BIAS><<<g, 128, 0, st>>>(X_cur, B.q, B.sc2, B.rsc, bias, C_cur, rem, B.N, B.K); off += rem; }
        }
    }
}

struct Nvfp4Arena {
    uint8_t* base = nullptr;
    size_t total_bytes = 0;
    size_t cursor = 0;

    static size_t mat_bytes(int N, int K) {
        return align256_fp4(static_cast<size_t>(N) * (K >> 1)) +
               align256_fp4(static_cast<size_t>(N) * (K >> 5) * sizeof(uint16_t)) +
               align256_fp4(static_cast<size_t>(N) * sizeof(float));
    }

    void reserve(int N, int K) { total_bytes += mat_bytes(N, K); }

    bool alloc() {
        if (total_bytes == 0) return true;
        if (cudaMalloc(&base, total_bytes) != cudaSuccess) { base = nullptr; return false; }
        cursor = 0;
        return true;
    }

    Nvfp4Mat add(const __nv_bfloat16* W_bf16, int N, int K, cudaStream_t st) {
        Nvfp4Mat m{};
        m.N = N;
        m.K = K;
        m.q = base + cursor;
        cursor += align256_fp4(static_cast<size_t>(N) * (K >> 1));
        m.sc2 = reinterpret_cast<uint16_t*>(base + cursor);
        cursor += align256_fp4(static_cast<size_t>(N) * (K >> 5) * sizeof(uint16_t));
        m.rsc = reinterpret_cast<float*>(base + cursor);
        cursor += align256_fp4(static_cast<size_t>(N) * sizeof(float));
        k_hy4_bf16_to_nvfp4_w<<<static_cast<unsigned>(N), 256, 0, st>>>(W_bf16, m.q, m.sc2, m.rsc, N, K);
        return m;
    }

    void free_all() {
        if (base) { cudaFree(base); base = nullptr; }
        total_bytes = cursor = 0;
    }
    Nvfp4Arena() = default;
    Nvfp4Arena(const Nvfp4Arena&) = delete;
    Nvfp4Arena& operator=(const Nvfp4Arena&) = delete;
    Nvfp4Arena(Nvfp4Arena&& o) noexcept : base(o.base), total_bytes(o.total_bytes), cursor(o.cursor) {
        o.base = nullptr; o.total_bytes = o.cursor = 0;
    }
    Nvfp4Arena& operator=(Nvfp4Arena&& o) noexcept {
        if (this != &o) { free_all(); base = o.base; total_bytes = o.total_bytes; cursor = o.cursor; o.base = nullptr; o.total_bytes = o.cursor = 0; }
        return *this;
    }
    ~Nvfp4Arena() { free_all(); }
};

} // namespace nvfp4
} // namespace hy4

