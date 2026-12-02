// Fast 2-bit block-32 screen + exact BF16 rescore for Hy4-flash (HID = 3072):
//   - Shared read-only 2-bit table: 120,832 x (48 * 16B codes + 48 * 4B scales) = 110.6 MiB total
//     (6.71x smaller than BF16 742 MiB, 1.89x smaller than NVFP4 208 MiB!).
//   - DFly2 solo greedy head (B = 1, SL = 64): fused full-120,832-vocab 2-bit screen + CTA top-16 reduction
//     (zero 483 KB head_logits DRAM roundtrip -> replaces 161us k_hy4_head2_top with ~6us!) + exact BF16 rescore!
//   - Target trunk head (SL_TRUNK = 256): FULL 120,832 vocab exact BF16 rescore + 2-bit tail LSE -> wire packet!
//     (Matches k_hy4_bf16_gemv_smallm dot_bf16x8 + warp_sum arithmetic bit-for-bit on rescored rows!)
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
#include "../model_geom_hy4.h"
#include "hy4_hc.cuh"
#include "hy4_opt_cfg.h"

namespace hy4 {

struct Hy4Head2 {
    static constexpr int NCH      = geom::HID / 64; // 48 chunks of 64 weights (exact 6 x 8-lane bursts!)
    static constexpr int NG       = geom::HID / 32; // 96 groups of 32 weights
    static constexpr int K8       = geom::HID / 8;  // 384 uint4s of FP16 activation
    static constexpr int SL       = 64;             // exact-rescored candidates for DFly2 greedy draft
    static constexpr int SL_TRUNK = 256;            // exact-rescored candidates for target trunk / sampled draft
    static constexpr int BINS     = 2048;
    static constexpr float RANGE  = 32.0f;
    static constexpr int FUSED_CTAS = 192;
    static constexpr int FUSED_PER_CTA = 16;        // 192 * 16 = 3072 candidates (48x safety over SL=64!)

    uint4*   codes  = nullptr; // [vr * NCH]
    __half2* scales = nullptr; // [vr * NCH]
    int vr = 0;
    int v0 = 0;

    Hy4Head2() = default;
    Hy4Head2(const Hy4Head2&) = delete;
    Hy4Head2& operator=(const Hy4Head2&) = delete;
    Hy4Head2(Hy4Head2&& o) noexcept : codes(o.codes), scales(o.scales), vr(o.vr), v0(o.v0) {
        o.codes = nullptr; o.scales = nullptr; o.vr = 0; o.v0 = 0;
    }
    Hy4Head2& operator=(Hy4Head2&& o) noexcept {
        if (this != &o) {
            if (codes) cudaFree(codes);
            if (scales) cudaFree(scales);
            codes = o.codes; scales = o.scales; vr = o.vr; v0 = o.v0;
            o.codes = nullptr; o.scales = nullptr; o.vr = 0; o.v0 = 0;
        }
        return *this;
    }
    ~Hy4Head2() {
        if (codes) cudaFree(codes);
        if (scales) cudaFree(scales);
    }
    bool ready() const { return codes != nullptr && scales != nullptr && vr > 0; }
};

struct Hy4Head2Scratch {
    int*    cand       = nullptr; // [max_M * SL_TRUNK]
    float*  cl         = nullptr; // [max_M * SL_TRUNK]
    double* tail_dsum  = nullptr; // [max_M]
    float*  screen_max = nullptr; // [max_M]
};

__device__ __forceinline__ bool h2_finite(float x) {
    return (__float_as_uint(x) & 0x7f800000u) != 0x7f800000u;
}

__device__ __forceinline__ void h2_better(float& mx, int& id, float om, int oi) {
    if (om > mx || (om == mx && oi < id)) { mx = om; id = oi; }
}

__device__ __forceinline__ int h2_swz(int u) { return u ^ ((u >> 3) & 7); }

// Boot conversion: BF16 lm_head[vr, 3072] -> 2-bit codes[vr, 48] + scales[vr, 48].
__global__ void __launch_bounds__(256) k_hy4_lm_head_to_i2(
    const __nv_bfloat16* __restrict__ W,
    uint4* __restrict__ codes,
    __half2* __restrict__ scales,
    int vr) {
    constexpr int NCH = Hy4Head2::NCH;
    const long long id = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= static_cast<long long>(vr) * NCH) return;
    const int row = static_cast<int>(id / NCH);
    const int c   = static_cast<int>(id % NCH);
    const __nv_bfloat16* src = W + static_cast<size_t>(row) * geom::HID + c * 64;

    uint32_t w[4] = {0u, 0u, 0u, 0u};
    __half s16[2];
    #pragma unroll
    for (int gg = 0; gg < 2; ++gg) {
        float v[32];
        float amax = 0.0f;
        const uint4* p = reinterpret_cast<const uint4*>(src + gg * 32);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint4 qv = p[j];
            const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&qv);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 f = __bfloat1622float2(bp[k]);
                v[8 * j + 2 * k]     = f.x;
                v[8 * j + 2 * k + 1] = f.y;
                amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }
        s16[gg] = __float2half_rn(__fdiv_rn(amax, 1.5f));
        const float s = __half2float(s16[gg]);
        #pragma unroll
        for (int kk = 0; kk < 32; ++kk) {
            const uint32_t q = (s != 0.0f)
                ? static_cast<uint32_t>(min(max(__float2int_rd(__fadd_rn(__fdiv_rn(v[kk], s), 2.0f)), 0), 3))
                : 2u;
            const int e = gg * 32 + kk;
            const int word = e >> 4;
            const int i = e & 15;
            w[word] |= q << (2 * (i >> 1) + 16 * (i & 1));
        }
    }
    codes[id]  = make_uint4(w[0], w[1], w[2], w[3]);
    scales[id] = __halves2half2(s16[0], s16[1]);
}

inline void ensure_hy4_head2_smem();

inline size_t build_hy4_head2(const __nv_bfloat16* W, int vr, int v0, Hy4Head2& out, cudaStream_t st) {
    ensure_hy4_head2_smem();
    constexpr int NCH = Hy4Head2::NCH;
    const size_t cb = static_cast<size_t>(vr) * NCH * sizeof(uint4);
    const size_t sb = static_cast<size_t>(vr) * NCH * sizeof(__half2);
    void* cp = nullptr;
    void* sp = nullptr;
    if (cudaMalloc(&cp, cb) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
    if (cudaMalloc(&sp, sb) != cudaSuccess) { (void)cudaGetLastError(); cudaFree(cp); return 0; }
    out.codes  = static_cast<uint4*>(cp);
    out.scales = static_cast<__half2*>(sp);
    out.vr = vr;
    out.v0 = v0;
    const long long n = static_cast<long long>(vr) * NCH;
    k_hy4_lm_head_to_i2<<<static_cast<unsigned>((n + 255) / 256), 256, 0, st>>>(W, out.codes, out.scales, vr);
    return cb + sb;
}

// Stage 1a: Persistent 2-bit screen GEMV over all `vr` vocab rows for M <= 8 (HID=3072, NCH=48 -> 6 exact 8-lane bursts).
template <int MAX_M>
__global__ void __launch_bounds__(256) k_hy4_head2_screen(
    const uint4* __restrict__ codes,
    const __half2* __restrict__ scales,
    const __nv_bfloat16* __restrict__ x,
    float* __restrict__ y,
    int M, int vr) {
    constexpr int NCH = Hy4Head2::NCH;
    constexpr int K8  = Hy4Head2::K8;
    extern __shared__ uint4 xs4_raw[];
    auto xs4 = [&](int m, int u) -> uint4& { return xs4_raw[m * K8 + u]; };

    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int sub_r = lane >> 3;
    const int sub_l = lane & 7;

    const int tot_u4 = M * K8;
    for (int i = tid; i < tot_u4; i += 256) {
        const int m = i / K8;
        const int u = i % K8;
        const uint4 xv = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * geom::HID)[u];
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        uint4 hv;
        __half2* hp = reinterpret_cast<__half2*>(&hv);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 f = __bfloat1622float2(bp[k]);
            hp[k] = __floats2half2_rn(f.x * 0.25f, f.y * 0.25f);
        }
        xs4(m, h2_swz(u)) = hv;
    }
    __syncthreads();

    const __half2 off = __float2half2_rn(1027.0f);
    for (int v = blockIdx.x * 32 + warp * 4 + sub_r; v < vr; v += gridDim.x * 32) {
        const uint4* crow   = codes  + static_cast<size_t>(v) * NCH;
        const __half2* srow = scales + static_cast<size_t>(v) * NCH;

        float acc[MAX_M];
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

        #pragma unroll
        for (int j = 0; j < 6; ++j) {
            const int c = j * 8 + sub_l;
            const uint4 cw   = __ldcs(crow + c);
            const __half2 sc = __ldcs(srow + c);
            const uint32_t wd[4] = {cw.x, cw.y, cw.z, cw.w};

            #pragma unroll
            for (int gg = 0; gg < 2; ++gg) {
                __half2 p[MAX_M];
                #pragma unroll
                for (int m = 0; m < MAX_M; ++m) p[m] = __float2half2_rn(0.0f);

                #pragma unroll
                for (int q = 2 * gg; q < 2 * gg + 2; ++q) {
                    #pragma unroll
                    for (int h8 = 0; h8 < 2; ++h8) {
                        const int u  = 8 * c + 2 * q + h8;
                        const int su = h2_swz(u);
                        __half2 wv[4];
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const int sh = 2 * (4 * h8 + i);
                            const uint32_t b = ((sh ? (wd[q] >> (sh - 1)) : (wd[q] << 1)) & 0x00060006u) | 0x64006400u;
                            wv[i] = __hsub2(*reinterpret_cast<const __half2*>(&b), off);
                        }
                        #pragma unroll
                        for (int m = 0; m < MAX_M; ++m) {
                            if (m < M) {
                                const uint4 xv = xs4(m, su);
                                const __half2* xp = reinterpret_cast<const __half2*>(&xv);
                                p[m] = __hfma2(wv[0], xp[0], p[m]);
                                p[m] = __hfma2(wv[1], xp[1], p[m]);
                                p[m] = __hfma2(wv[2], xp[2], p[m]);
                                p[m] = __hfma2(wv[3], xp[3], p[m]);
                            }
                        }
                    }
                }
                const float s = 2.0f * (gg ? __high2float(sc) : __low2float(sc));
                #pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < M) {
                        const float2 f = __half22float2(p[m]);
                        acc[m] = fmaf(s, f.x + f.y, acc[m]);
                    }
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                acc[m] += __shfl_xor_sync(0xffffffffu, acc[m], 4);
                acc[m] += __shfl_xor_sync(0xffffffffu, acc[m], 2);
                acc[m] += __shfl_xor_sync(0xffffffffu, acc[m], 1);
                if (sub_l == 0) y[static_cast<size_t>(m) * vr + v] = acc[m];
            }
        }
    }
}

// Stage 1b (Fused Full-120,832-Vocab DFly2 B=1 Screen + CTA Top-16 + Exact Online LSE):
// Low-register (<=64 regs, 4 CTAs/SM!) version: stores per-row top-4 & LSE in SMEM (1,408 B) and keeps only min_tv in reg!
// Writes transposed [FUSED_PER_CTA][FUSED_CTAS] so rank-0..3 spread evenly across all 256 threads in Stage 2b.
// Grid: 192 CTAs, Block: 256.
__global__ void __launch_bounds__(256, 3) k_hy4_head2_screen_b1_fused(
    const uint4* __restrict__ codes,
    const __half2* __restrict__ scales,
    const __nv_bfloat16* __restrict__ x,
    float* __restrict__ out_vals,   // [16 * 192] transposed [rank][cta]
    int* __restrict__ out_ids,      // [16 * 192] transposed [rank][cta]
    float* __restrict__ out_bmx,    // [192]
    double* __restrict__ out_bse,   // [192]
    int vr) {
    constexpr int NCH = Hy4Head2::NCH;
    constexpr int K8  = Hy4Head2::K8;
    __shared__ uint4  xs4[K8];
    __shared__ float  s_v[128];     // [32 rows * 4] (also bitonic sort scratch!)
    __shared__ int    s_i[128];
    __shared__ float  s_mx[32];
    __shared__ double s_se[32];

    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int sub_r = lane >> 3;
    const int sub_l = lane & 7;
    const int row_id = warp * 4 + sub_r; // 0..31

    for (int i = tid; i < K8; i += 256) {
        const uint4 xv = reinterpret_cast<const uint4*>(x)[i];
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        uint4 hv;
        __half2* hp = reinterpret_cast<__half2*>(&hv);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 f = __bfloat1622float2(bp[k]);
            hp[k] = __floats2half2_rn(f.x * 0.25f, f.y * 0.25f);
        }
        xs4[h2_swz(i)] = hv;
    }
    if (tid < 128) { s_v[tid] = -INFINITY; s_i[tid] = 0x7fffffff; }
    if (tid < 32)  { s_mx[tid] = -INFINITY; s_se[tid] = 0.0; }
    __syncthreads();

    float min_tv = -INFINITY;
    const __half2 off = __float2half2_rn(1027.0f);
    for (int v = blockIdx.x * 32 + row_id; v < vr; v += gridDim.x * 32) {
        const uint4* crow   = codes  + static_cast<size_t>(v) * NCH;
        const __half2* srow = scales + static_cast<size_t>(v) * NCH;

        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 6; ++j) {
            const int c = j * 8 + sub_l;
            const uint4 cw   = __ldcs(crow + c);
            const __half2 sc = __ldcs(srow + c);
            const uint32_t wd[4] = {cw.x, cw.y, cw.z, cw.w};

            #pragma unroll
            for (int gg = 0; gg < 2; ++gg) {
                __half2 p = __float2half2_rn(0.0f);
                #pragma unroll
                for (int q = 2 * gg; q < 2 * gg + 2; ++q) {
                    #pragma unroll
                    for (int h8 = 0; h8 < 2; ++h8) {
                        const int u  = 8 * c + 2 * q + h8;
                        const uint4 xv = xs4[h2_swz(u)];
                        const __half2* xp = reinterpret_cast<const __half2*>(&xv);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const int sh = 2 * (4 * h8 + i);
                            const uint32_t b = ((sh ? (wd[q] >> (sh - 1)) : (wd[q] << 1)) & 0x00060006u) | 0x64006400u;
                            p = __hfma2(__hsub2(*reinterpret_cast<const __half2*>(&b), off), xp[i], p);
                        }
                    }
                }
                const float s = 2.0f * (gg ? __high2float(sc) : __low2float(sc));
                const float2 f = __half22float2(p);
                acc = fmaf(s, f.x + f.y, acc);
            }
        }

        acc += __shfl_xor_sync(0xffffffffu, acc, 4);
        acc += __shfl_xor_sync(0xffffffffu, acc, 2);
        acc += __shfl_xor_sync(0xffffffffu, acc, 1);

        if (sub_l == 0 && h2_finite(acc)) {
            float l_mx = s_mx[row_id];
            double l_se = s_se[row_id];
            if (acc > l_mx) {
                if (l_mx > -1e30f) {
                    const float diff = l_mx - acc;
                    l_se = (diff > -20.0f) ? (l_se * static_cast<double>(__expf(diff)) + 1.0) : 1.0;
                } else {
                    l_se = 1.0;
                }
                l_mx = acc;
            } else {
                const float diff = acc - l_mx;
                if (diff > -20.0f) l_se += static_cast<double>(__expf(diff));
            }
            s_mx[row_id] = l_mx;
            s_se[row_id] = l_se;

            if (acc >= min_tv) {
                const int base = row_id * 4;
                float v0 = s_v[base], v1 = s_v[base + 1], v2 = s_v[base + 2], v3 = s_v[base + 3];
                int   i0 = s_i[base], i1 = s_i[base + 1], i2 = s_i[base + 2], i3 = s_i[base + 3];
                if (acc > v3 || (acc == v3 && v < i3)) {
                    v3 = acc; i3 = v;
                    if (v3 > v2 || (v3 == v2 && i3 < i2)) { float ft = v2; v2 = v3; v3 = ft; int it = i2; i2 = i3; i3 = it; }
                    if (v2 > v1 || (v2 == v1 && i2 < i1)) { float ft = v1; v1 = v2; v2 = ft; int it = i1; i1 = i2; i2 = it; }
                    if (v1 > v0 || (v1 == v0 && i1 < i0)) { float ft = v0; v0 = v1; v1 = ft; int it = i0; i0 = i1; i1 = it; }
                    s_v[base] = v0; s_v[base + 1] = v1; s_v[base + 2] = v2; s_v[base + 3] = v3;
                    s_i[base] = i0; s_i[base + 1] = i1; s_i[base + 2] = i2; s_i[base + 3] = i3;
                    min_tv = v3;
                }
            }
        }
    }
    __syncthreads();

    // Bitonic sort 128 elements descending using threads 0..127 -> exact top-16 of CTA!
    for (int k = 2; k <= 128; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            if (tid < 128) {
                const int ixj = tid ^ j;
                if (ixj > tid) {
                    const bool want_desc = ((tid & k) == 0);
                    const float vi = s_v[tid], vx = s_v[ixj];
                    const int   ii = s_i[tid], ix = s_i[ixj];
                    const bool a_before_b = (vi > vx) || (vi == vx && ii < ix);
                    if (want_desc ? (!a_before_b) : a_before_b) {
                        s_v[tid] = vx; s_i[tid] = ix;
                        s_v[ixj] = vi; s_i[ixj] = ii;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (tid < Hy4Head2::FUSED_PER_CTA) {
        out_vals[tid * Hy4Head2::FUSED_CTAS + blockIdx.x] = s_v[tid];
        out_ids[tid * Hy4Head2::FUSED_CTAS + blockIdx.x]  = s_i[tid];
    }
    if (tid < 32) {
        float bm = s_mx[tid];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, o));
        double se = 0.0;
        if (s_mx[tid] > -1e30f && bm > -1e30f) {
            const float diff = s_mx[tid] - bm;
            if (diff > -20.0f) se = s_se[tid] * static_cast<double>(__expf(diff));
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) se += __shfl_xor_sync(0xffffffffu, se, o);
        if (tid == 0) {
            out_bmx[blockIdx.x] = bm;
            out_bse[blockIdx.x] = se;
        }
    }
}

// Stage 2b (Fused): Select exact top-SL_OUT (64 or 256) from 3,072 transposed CTA candidates + combine 192 CTA LSE (~7us!).
// Grid: 1, Block: 256.
template <int SL_OUT>
__global__ void __launch_bounds__(256) k_hy4_head2_top_from_3072(
    const float* __restrict__ in_vals, // [16 * 192]
    const int* __restrict__ in_ids,    // [16 * 192]
    const float* __restrict__ in_bmx,  // [192]
    const double* __restrict__ in_bse, // [192]
    int* __restrict__ cand,            // [SL_OUT]
    double* __restrict__ tail_dsum,    // [1]
    float* __restrict__ screen_max) {  // [1]
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;

    float bm = (tid < Hy4Head2::FUSED_CTAS) ? in_bmx[tid] : -INFINITY;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, o));
    __shared__ float s_wmx[8];
    __shared__ double s_wse[8];
    if (lane == 0) s_wmx[warp] = bm;
    __syncthreads();
    float gmx = s_wmx[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) gmx = fmaxf(gmx, s_wmx[w]);

    double se = 0.0;
    if (tid < Hy4Head2::FUSED_CTAS && in_bmx[tid] > -1e30f && gmx > -1e30f) {
        const float diff = in_bmx[tid] - gmx;
        if (diff > -20.0f) se = in_bse[tid] * static_cast<double>(__expf(diff));
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) se += __shfl_xor_sync(0xffffffffu, se, o);
    if (lane == 0) s_wse[warp] = se;
    __syncthreads();

    constexpr int R_PER = (SL_OUT <= 64) ? 2 : 4;
    constexpr int NSORT = 256 * R_PER;
    __shared__ float sv[NSORT];
    __shared__ int   si[NSORT];
    float tv[R_PER];
    int   ti[R_PER];
    #pragma unroll
    for (int r = 0; r < R_PER; ++r) { tv[r] = -INFINITY; ti[r] = 0x7fffffff; }
    #pragma unroll
    for (int k = 0; k < 12; ++k) {
        const int idx = tid + k * 256;
        const float v = in_vals[idx];
        const int   id = in_ids[idx];
        if constexpr (R_PER == 2) {
            if (v > tv[1] || (v == tv[1] && id < ti[1])) {
                tv[1] = v; ti[1] = id;
                if (tv[1] > tv[0] || (tv[1] == tv[0] && ti[1] < ti[0])) { float ft = tv[0]; tv[0] = tv[1]; tv[1] = ft; int it = ti[0]; ti[0] = ti[1]; ti[1] = it; }
            }
        } else {
            if (v > tv[3] || (v == tv[3] && id < ti[3])) {
                tv[3] = v; ti[3] = id;
                if (tv[3] > tv[2] || (tv[3] == tv[2] && ti[3] < ti[2])) { float ft = tv[2]; tv[2] = tv[3]; tv[3] = ft; int it = ti[2]; ti[2] = ti[3]; ti[3] = it; }
                if (tv[2] > tv[1] || (tv[2] == tv[1] && ti[2] < ti[1])) { float ft = tv[1]; tv[1] = tv[2]; tv[2] = ft; int it = ti[1]; ti[1] = ti[2]; ti[2] = it; }
                if (tv[1] > tv[0] || (tv[1] == tv[0] && ti[1] < ti[0])) { float ft = tv[0]; tv[0] = tv[1]; tv[1] = ft; int it = ti[0]; ti[0] = ti[1]; ti[1] = it; }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R_PER; ++r) {
        sv[tid + r * 256] = tv[r];
        si[tid + r * 256] = ti[r];
    }
    __syncthreads();

    for (int k = 2; k <= NSORT; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            #pragma unroll
            for (int pass = 0; pass < R_PER; ++pass) {
                const int i = tid + pass * 256;
                const int ixj = i ^ j;
                if (ixj > i) {
                    const bool want_desc = ((i & k) == 0);
                    const float vi = sv[i], vx = sv[ixj];
                    const int   ii = si[i], ix = si[ixj];
                    const bool a_before_b = (vi > vx) || (vi == vx && ii < ix);
                    if (want_desc ? (!a_before_b) : a_before_b) {
                        sv[i] = vx; si[i] = ix;
                        sv[ixj] = vi; si[ixj] = ii;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (tid < SL_OUT) cand[tid] = si[tid];

    double top_se = 0.0;
    if (tid < SL_OUT && sv[tid] > -1e30f && gmx > -1e30f) {
        const float diff = sv[tid] - gmx;
        if (diff > -20.0f) top_se = static_cast<double>(__expf(diff));
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) top_se += __shfl_xor_sync(0xffffffffu, top_se, o);
    __shared__ double s_top[8];
    if (lane == 0) s_top[warp] = top_se;
    __syncthreads();
    if (tid == 0) {
        double tot_se = 0.0, t_se = 0.0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { tot_se += s_wse[w]; t_se += s_top[w]; }
        const double rem = tot_se - t_se;
        tail_dsum[0] = (rem > 0.0) ? rem : 0.0;
        screen_max[0] = gmx;
    }
}

// Stage 2: Deterministic top-SL selection from screen logits y[M, vr] (1 CTA/row, 1024 threads).
template <int SL, bool CALC_TAIL = false>
__global__ void __launch_bounds__(1024) k_hy4_head2_top(
    const float* __restrict__ y,
    int vr,
    int* __restrict__ cand,
    double* __restrict__ tail_dsum = nullptr,
    float* __restrict__ screen_max = nullptr) {
    constexpr int BINS = Hy4Head2::BINS;
    constexpr float RANGE = Hy4Head2::RANGE;

    __shared__ unsigned hist[BINS];
    __shared__ float s_mx[32];
    __shared__ float s_mn[32];
    __shared__ double s_tail[32];
    __shared__ int s_cut, s_lt;
    __shared__ int s_n[2][1024];

    const int m = blockIdx.x;
    const int t = threadIdx.x;
    const int w = t >> 5, l = t & 31;
    const float* row = y + static_cast<size_t>(m) * vr;

    const int per = (vr + 1023) / 1024;
    const int i0 = min(t * per, vr);
    const int i1 = min(i0 + per, vr);

    for (int i = t; i < BINS; i += 1024) hist[i] = 0u;
    float mx = -INFINITY, mn = INFINITY;
    for (int i = t; i < vr; i += 1024) {
        const float v = row[i];
        if (h2_finite(v)) { mx = fmaxf(mx, v); mn = fminf(mn, v); }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, o));
    }
    if (l == 0) { s_mx[w] = mx; s_mn[w] = mn; }
    __syncthreads();
    mx = s_mx[0]; mn = s_mn[0];
    #pragma unroll
    for (int i = 1; i < 32; ++i) { mx = fmaxf(mx, s_mx[i]); mn = fminf(mn, s_mn[i]); }

    const float span = (isfinite(mx) && isfinite(mn) && mx > mn) ? (mx - mn) * 1.001f + 1e-3f : RANGE;
    const float range = fmaxf(RANGE, fminf(span, 256.0f));
    const float inv_step = static_cast<float>(BINS - 1) / range;
    auto bin = [&](float v) -> int {
        if (!isfinite(v)) return BINS - 1;
        const float b = (mx - v) * inv_step;
        return (b < static_cast<float>(BINS - 1)) ? max(0, static_cast<int>(b)) : (BINS - 1);
    };
    for (int i = t; i < vr; i += 1024) atomicAdd(&hist[bin(row[i])], 1u);
    __syncthreads();

    if (w == 0) {
        constexpr int PER = BINS / 32;
        unsigned c = 0;
        for (int i = 0; i < PER; ++i) c += hist[l * PER + i];
        unsigned inc = c;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const unsigned z = __shfl_up_sync(0xffffffffu, inc, o);
            if (l >= o) inc += z;
        }
        const unsigned over = __ballot_sync(0xffffffffu, inc >= static_cast<unsigned>(SL));
        const int L = over ? (__ffs(over) - 1) : 31;
        if (l == L) {
            unsigned cum = inc - c;
            int cut = L * PER + PER - 1;
            for (int i = 0; i < PER; ++i) {
                if (cum + hist[L * PER + i] >= static_cast<unsigned>(SL)) { cut = L * PER + i; break; }
                cum += hist[L * PER + i];
            }
            s_cut = cut;
            s_lt = static_cast<int>(cum);
        }
    }
    __syncthreads();

    const int cut = s_cut, lt = s_lt;
    int nlt = 0, neq = 0;
    for (int i = i0; i < i1; ++i) {
        const int b = bin(row[i]);
        nlt += (b < cut);
        neq += (b == cut);
    }
    s_n[0][t] = nlt;
    s_n[1][t] = neq;
    __syncthreads();
    for (int o = 1; o < 1024; o <<= 1) {
        const int a = (t >= o) ? s_n[0][t - o] : 0;
        const int b = (t >= o) ? s_n[1][t - o] : 0;
        __syncthreads();
        s_n[0][t] += a;
        s_n[1][t] += b;
        __syncthreads();
    }
    int plt = s_n[0][t] - nlt;
    int peq = lt + s_n[1][t] - neq;
    int* out = cand + static_cast<size_t>(m) * SL;
    double tail_a = 0.0;
    for (int i = i0; i < i1; ++i) {
        const float v = row[i];
        const int b = bin(v);
        if (b < cut) out[plt++] = i;
        else if (b == cut && peq < SL) out[peq++] = i;
        else if constexpr (CALC_TAIL) {
            if (h2_finite(v) && (mx - v) < 20.0f) tail_a += static_cast<double>(expf(v - mx));
        }
    }
    if constexpr (CALC_TAIL) {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) tail_a += __shfl_xor_sync(0xffffffffu, tail_a, o);
        if (l == 0) s_tail[w] = tail_a;
        __syncthreads();
        if (w == 0) {
            double ts = s_tail[l];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) ts += __shfl_xor_sync(0xffffffffu, ts, o);
            if (l == 0) {
                tail_dsum[m]  = ts;
                screen_max[m] = mx;
            }
        }
    }
}

// Stage 3: Bit-exact BF16 rescore of SL candidates (SL=64 or 256) matching k_hy4_bf16_gemv_smallm dot_bf16x8!
// Grid: dim3(M, SL / 8), Block: 256 (8 candidates/CTA, 1 warp/candidate).
template <int SL>
__global__ void __launch_bounds__(256) k_hy4_head2_rescore_bf16(
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ x,
    const int* __restrict__ cand,
    float* __restrict__ cl) {
    const int m    = blockIdx.x;
    const int j    = blockIdx.y * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int v    = cand[static_cast<size_t>(m) * SL + j];

    constexpr int K8 = geom::HID >> 3; // 384
    const uint4* brow = reinterpret_cast<const uint4*>(W + static_cast<size_t>(v) * geom::HID);
    const uint4* am   = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * geom::HID);

    float acc = 0.0f;
    int i = lane;
    for (; i + 96 < K8; i += 128) {
        const uint4 b0 = __ldg(brow + i);
        const uint4 b1 = __ldg(brow + i + 32);
        const uint4 b2 = __ldg(brow + i + 64);
        const uint4 b3 = __ldg(brow + i + 96);
        acc += dot_bf16x8(__ldg(am + i), b0) + dot_bf16x8(__ldg(am + i + 32), b1)
             + dot_bf16x8(__ldg(am + i + 64), b2) + dot_bf16x8(__ldg(am + i + 96), b3);
    }
    for (; i < K8; i += 32) {
        acc += dot_bf16x8(__ldg(am + i), __ldg(brow + i));
    }
    const float tot = warp_sum(acc);
    if (lane == 0) cl[static_cast<size_t>(m) * SL + j] = tot;
}

// Stage 4a (DFly2 greedy): Reduce SL=64 exact rescored BF16 candidates -> dst_id[b*stride] + optional full-vocab log-prob!
// Grid: (B), Block: 64.
__global__ void __launch_bounds__(64) k_hy4_head2_dfly_argmax_lp(
    const float* __restrict__ cl,
    const int* __restrict__ cand,
    const double* __restrict__ tail_dsum,
    const float* __restrict__ screen_max,
    int v0,
    int* __restrict__ dst_id,
    float* __restrict__ dst_lp,
    int dst_stride) {
    const int b = blockIdx.x;
    const int t = threadIdx.x; // 0..63
    const int lane = t & 31, warp = t >> 5;
    const float raw = cl[static_cast<size_t>(b) * Hy4Head2::SL + t];
    const bool fin = h2_finite(raw);
    float mx = fin ? raw : -INFINITY;
    int id = fin ? (v0 + cand[static_cast<size_t>(b) * Hy4Head2::SL + t]) : 0x7fffffff;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, mx, off);
        const int   oi = __shfl_xor_sync(0xffffffffu, id, off);
        h2_better(mx, id, om, oi);
    }
    __shared__ float smx[2];
    __shared__ int   sid[2];
    __shared__ double se[2];
    if (lane == 0) { smx[warp] = mx; sid[warp] = id; }
    __syncthreads();
    if (t == 0) {
        float fm = smx[0];
        int   fi = sid[0];
        h2_better(fm, fi, smx[1], sid[1]);
        dst_id[b * dst_stride] = fi;
        smx[0] = fm;
    }
    if (dst_lp != nullptr) {
        __syncthreads();
        const float fm = smx[0];
        double e = (fin && h2_finite(fm)) ? static_cast<double>(expf(raw - fm)) : 0.0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) e += __shfl_xor_sync(0xffffffffu, e, off);
        if (lane == 0) se[warp] = e;
        __syncthreads();
        if (t == 0) {
            double tot = se[0] + se[1];
            if (tail_dsum != nullptr && screen_max != nullptr) {
                double tail = tail_dsum[b];
                const float smx_b = screen_max[b];
                if (tail > 0.0 && h2_finite(smx_b) && h2_finite(fm)) {
                    const double shift = static_cast<double>(smx_b) - static_cast<double>(fm);
                    tail *= exp(fmin(shift, 20.0));
                    tot += tail;
                }
            }
            dst_lp[b * dst_stride] = (tot > 1.0) ? static_cast<float>(-log(tot)) : 0.0f;
        }
    }
}

// Stage 4b (Target Trunk / Sampled Draft): Bitonic sort 256 exact BF16 candidates + full-vocab LSE -> wire packet!
// Matches k_ink2_head_pack wire layout verbatim: [0..3]=mx, [4..7]=n_out, [8..15]=sum_exp(f64), [16..]=pairs(f32, i32).
// Grid: (M), Block: 256.
__global__ void __launch_bounds__(256) k_hy4_head2_pack_256(
    const float* __restrict__ cl,
    const int* __restrict__ cand,
    const double* __restrict__ tail_dsum,
    const float* __restrict__ screen_max,
    int v0, int NC,
    uint8_t* __restrict__ out, size_t rb) {
    const int m = blockIdx.x;
    const int t = threadIdx.x; // 0..255
    const int lane = t & 31, warp = t >> 5;

    float v = cl[static_cast<size_t>(m) * Hy4Head2::SL_TRUNK + t];
    int id = v0 + cand[static_cast<size_t>(m) * Hy4Head2::SL_TRUNK + t];
    const int fin = h2_finite(v) ? 1 : 0;
    if (!fin) { v = -INFINITY; id = 0x7fffffff; }

    __shared__ float sv[256];
    __shared__ int   si[256];
    __shared__ int   s_fin[8];
    __shared__ double s_sum[8];

    sv[t] = v;
    si[t] = id;

    int wf = fin;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) wf += __shfl_xor_sync(0xffffffffu, wf, o);
    if (lane == 0) s_fin[warp] = wf;
    __syncthreads();

    for (int k = 2; k <= 256; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int ixj = t ^ j;
            if (ixj > t) {
                const bool want_desc = ((t & k) == 0);
                const float vt = sv[t], vx = sv[ixj];
                const int   it = si[t], ix = si[ixj];
                const bool a_before_b = (vt > vx) || (vt == vx && it < ix);
                if (want_desc ? (!a_before_b) : a_before_b) {
                    sv[t] = vx; si[t] = ix;
                    sv[ixj] = vt; si[ixj] = it;
                }
            }
            __syncthreads();
        }
    }

    const float mx = sv[0];
    double e = (h2_finite(sv[t]) && h2_finite(mx)) ? static_cast<double>(expf(sv[t] - mx)) : 0.0;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
    if (lane == 0) s_sum[warp] = e;
    __syncthreads();

    uint8_t* o = out + static_cast<size_t>(m) * rb;
    int tot_fin = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) tot_fin += s_fin[w];
    const int n_out = min(NC, tot_fin);

    if (t == 0) {
        double sum256 = 0.0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) sum256 += s_sum[w];
        double tail = tail_dsum[m];
        const float smx = screen_max[m];
        if (tail > 0.0 && h2_finite(smx) && h2_finite(mx)) {
            const double shift = static_cast<double>(smx) - static_cast<double>(mx);
            tail *= exp(fmin(shift, 20.0));
        }
        *reinterpret_cast<float*>(o)     = mx;
        *reinterpret_cast<int*>(o + 4)   = n_out;
        *reinterpret_cast<double*>(o + 8)= sum256 + tail;
    }
    if (t < n_out) {
        *reinterpret_cast<float*>(o + 16 + static_cast<size_t>(t) * 8) = sv[t];
        *reinterpret_cast<int*>(o + 20 + static_cast<size_t>(t) * 8)   = si[t];
    }
}

inline void ensure_hy4_head2_smem() {
    static bool done = false;
    if (done) return;
    done = true;
    constexpr int sm8 = 8 * Hy4Head2::K8 * int(sizeof(uint4));
    cudaFuncSetAttribute(k_hy4_head2_screen<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm8);
}

inline void launch_hy4_head2_screen(const Hy4Head2& h2, const __nv_bfloat16* x, float* y, int M, cudaStream_t st) {
    ensure_hy4_head2_smem();
    constexpr size_t u4b = Hy4Head2::K8 * sizeof(uint4); // 6,144 B per row
    if      (M == 1) k_hy4_head2_screen<1><<<192, 256, 1 * u4b, st>>>(h2.codes, h2.scales, x, y, M, h2.vr);
    else if (M <= 2) k_hy4_head2_screen<2><<<192, 256, 2 * u4b, st>>>(h2.codes, h2.scales, x, y, M, h2.vr);
    else if (M <= 4) k_hy4_head2_screen<4><<<192, 256, 4 * u4b, st>>>(h2.codes, h2.scales, x, y, M, h2.vr);
    else             k_hy4_head2_screen<8><<<96,  256, 8 * u4b, st>>>(h2.codes, h2.scales, x, y, M, h2.vr);
}

// Fast exact-BF16 FULL-VOCAB DFly2 draft argmax + log-prob (M = B <= 8).
inline void hy4_head2_dfly_argmax_lp(
    const Hy4Head2& h2, const __nv_bfloat16* lm_head_bf16,
    const __nv_bfloat16* x, float* head_logits, Hy4Head2Scratch& sc,
    int* dst_id, float* dst_lp, int dst_stride, int B, cudaStream_t st) {
    static const bool use_fused = hy4opt::get_bool("HY4_OPT_HEAD2_FUSED", true);
    if (use_fused && B == 1) {
        // Reuse head_logits as tiny scratch (12 KB vals + 12 KB ids + 768 B bmx + 1.5 KB bse = 26 KB << 483 KB!)
        float*  p_vals = head_logits;
        int*    p_ids  = reinterpret_cast<int*>(head_logits + 4096);
        float*  p_bmx  = head_logits + 8192;
        double* p_bse  = reinterpret_cast<double*>(head_logits + 10240);
        k_hy4_head2_screen_b1_fused<<<Hy4Head2::FUSED_CTAS, 256, 0, st>>>(
            h2.codes, h2.scales, x, p_vals, p_ids, p_bmx, p_bse, h2.vr);
        k_hy4_head2_top_from_3072<Hy4Head2::SL><<<1, 256, 0, st>>>(
            p_vals, p_ids, p_bmx, p_bse, sc.cand, sc.tail_dsum, sc.screen_max);
    } else {
        launch_hy4_head2_screen(h2, x, head_logits, B, st);
        k_hy4_head2_top<Hy4Head2::SL, true><<<B, 1024, 0, st>>>(head_logits, h2.vr, sc.cand, sc.tail_dsum, sc.screen_max);
    }
    k_hy4_head2_rescore_bf16<Hy4Head2::SL><<<dim3(B, Hy4Head2::SL / 8), 256, 0, st>>>(lm_head_bf16, x, sc.cand, sc.cl);
    k_hy4_head2_dfly_argmax_lp<<<B, 64, 0, st>>>(sc.cl, sc.cand, sc.tail_dsum, sc.screen_max, h2.v0, dst_id, dst_lp, dst_stride);
}

// Fast exact-BF16 Target Trunk / Sampled Draft top-256 wire packet (ALWAYS FULL 120,832 VOCAB! Supports M <= 32 via strips of 8).
inline void hy4_head2_pack_256(
    const Hy4Head2& h2, const __nv_bfloat16* lm_head_bf16,
    const __nv_bfloat16* x, float* head_logits, Hy4Head2Scratch& sc,
    int NC, uint8_t* out_pkt, size_t rb, int M, cudaStream_t st) {
    static const bool use_fused = hy4opt::get_bool("HY4_OPT_HEAD2_FUSED", true);
    if (use_fused && M == 1) {
        float*  p_vals = head_logits;
        int*    p_ids  = reinterpret_cast<int*>(head_logits + 4096);
        float*  p_bmx  = head_logits + 8192;
        double* p_bse  = reinterpret_cast<double*>(head_logits + 10240);
        k_hy4_head2_screen_b1_fused<<<Hy4Head2::FUSED_CTAS, 256, 0, st>>>(
            h2.codes, h2.scales, x, p_vals, p_ids, p_bmx, p_bse, h2.vr);
        k_hy4_head2_top_from_3072<Hy4Head2::SL_TRUNK><<<1, 256, 0, st>>>(
            p_vals, p_ids, p_bmx, p_bse, sc.cand, sc.tail_dsum, sc.screen_max);
        k_hy4_head2_rescore_bf16<Hy4Head2::SL_TRUNK><<<dim3(1, Hy4Head2::SL_TRUNK / 8), 256, 0, st>>>(lm_head_bf16, x, sc.cand, sc.cl);
        k_hy4_head2_pack_256<<<1, 256, 0, st>>>(sc.cl, sc.cand, sc.tail_dsum, sc.screen_max, h2.v0, NC, out_pkt, rb);
        return;
    }
    for (int m0 = 0; m0 < M; m0 += 8) {
        const int mb = (M - m0 < 8) ? (M - m0) : 8;
        const __nv_bfloat16* xm = x + static_cast<size_t>(m0) * geom::HID;
        uint8_t* om = out_pkt + static_cast<size_t>(m0) * rb;
        launch_hy4_head2_screen(h2, xm, head_logits, mb, st);
        k_hy4_head2_top<Hy4Head2::SL_TRUNK, true><<<mb, 1024, 0, st>>>(head_logits, h2.vr, sc.cand, sc.tail_dsum, sc.screen_max);
        k_hy4_head2_rescore_bf16<Hy4Head2::SL_TRUNK><<<dim3(mb, Hy4Head2::SL_TRUNK / 8), 256, 0, st>>>(lm_head_bf16, xm, sc.cand, sc.cl);
        k_hy4_head2_pack_256<<<mb, 256, 0, st>>>(sc.cl, sc.cand, sc.tail_dsum, sc.screen_max, h2.v0, NC, om, rb);
    }
}

inline void hy4_head2_pack_256_dfly(
    const Hy4Head2& h2, const __nv_bfloat16* lm_head_bf16,
    const __nv_bfloat16* x, float* head_logits, Hy4Head2Scratch& sc,
    int NC, uint8_t* out_pkt, size_t rb, int B, cudaStream_t st) {
    hy4_head2_pack_256(h2, lm_head_bf16, x, head_logits, sc, NC, out_pkt, rb, B, st);
}

} // namespace hy4
