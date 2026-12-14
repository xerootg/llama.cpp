#include "kt-trellis.cuh"
#include "convert.cuh"
#include "mmvq.cuh"
#include "quantize.cuh"
#include "unary.cuh"
#if defined(GGML_USE_MUSA) && !defined(KT_FN)
#define KT_FN __host__ __device__ static __inline__
#endif
#include "../ggml-kt-trellis.h"
#include "../ggml-quants.h"

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>

#if defined(__CUDA_ARCH__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#define KT_CUDA_RN_INTRINSICS 1
#else
#define KT_CUDA_RN_INTRINSICS 0
#endif

namespace {

static inline int kt_wire_type(ggml_type t) {
    return t == GGML_TYPE_IQ3_KT ? KT_IQ3 : KT_IQ4;
}

__host__ __device__ static inline float kt_ftz_canon(float x) {
    uint32_t u = 0;
#if defined(__CUDA_ARCH__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    u = __float_as_uint(x);
#else
    memcpy(&u, &x, 4);
#endif
    const uint32_t a = u & 0x7fffffffu;
    if ((u & 0x7f800000u) == 0u) {
        u &= 0x80000000u;
    } else if (a > 0x7f800000u) {
        u = 0x7fffffffu;
    } else {
        return x;
    }
#if defined(__CUDA_ARCH__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    return __uint_as_float(u);
#else
    float out = 0.0f;
    memcpy(&out, &u, 4);
    return out;
#endif
}

__device__ static inline float kt_add_dev(float a, float b) {
#if KT_CUDA_RN_INTRINSICS
    return kt_ftz_canon(__fadd_rn(kt_ftz_canon(a), kt_ftz_canon(b)));
#else
    return kt_ftz_canon(kt_ftz_canon(a) + kt_ftz_canon(b));
#endif
}

__device__ static inline float kt_mul_dev(float a, float b) {
#if KT_CUDA_RN_INTRINSICS
    return kt_ftz_canon(__fmul_rn(kt_ftz_canon(a), kt_ftz_canon(b)));
#else
    return kt_ftz_canon(kt_ftz_canon(a) * kt_ftz_canon(b));
#endif
}

__device__ static inline float kt_fma_dev(float a, float b, float c) {
#if KT_CUDA_RN_INTRINSICS
    return kt_ftz_canon(__fmaf_rn(kt_ftz_canon(a), kt_ftz_canon(b), kt_ftz_canon(c)));
#else
    return kt_ftz_canon(fmaf(kt_ftz_canon(a), kt_ftz_canon(b), kt_ftz_canon(c)));
#endif
}

__device__ static inline float kt_int2float_dev(int32_t x) {
#if KT_CUDA_RN_INTRINSICS
    return __int2float_rn(x);
#else
    return (float) x;
#endif
}

__device__ static inline float kt_row_scale_dev(int ty, const uint8_t * row) {
    const float d = kt_ldf32(row);
    return ty == KT_IQ3 ? kt_mul_dev(d, KT_IQ3_FACTOR) : kt_ftz_canon(d);
}

__device__ static inline float kt_q8_1_scale_dev(const block_q8_1 * yb) {
    uint16_t hd = 0;
    memcpy(&hd, &yb->ds, 2);
    return kt_fp16_to_fp32(hd);
}

__device__ static inline bool kt_mmvq_zero_scales_finite(const block_q8_1 * y, int ncols) {
    const int lane = (int) threadIdx.x;
    const int nsub = ncols / QK8_1;
    float bad = 0.0f;
    for (int k = lane; k < nsub; k += 32) {
        const float d = kt_q8_1_scale_dev(&y[k]);
        if (!isfinite(d)) {
            bad = 1.0f;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        bad = fmaxf(bad, ggml_cuda_shfl_xor(bad, off, 32));
    }
    return bad == 0.0f;
}

__device__ static inline bool kt_q8_1_scales_finite_scalar(const block_q8_1 * y, int ncols) {
    const int nsub = ncols / QK8_1;
    for (int k = 0; k < nsub; ++k) {
        if (!isfinite(kt_q8_1_scale_dev(&y[k]))) {
            return false;
        }
    }
    return true;
}

__device__ static inline float kt_apply_glu_dev(ggml_glu_op glu_op, float gate_val, float up_val, float glu_limit) {
    return ggml_cuda_op_glu_single(glu_op, gate_val, up_val, glu_limit);
}

__device__ static inline uint64_t kt_ldg64(const uint64_t * p) {
#if KT_CUDA_RN_INTRINSICS
    return __ldg(p);
#else
    return *p;
#endif
}

__device__ static inline uint32_t kt_ldg32(const uint32_t * p) {
#if KT_CUDA_RN_INTRINSICS
    return __ldg(p);
#else
    return *p;
#endif
}

struct KtCudaDeviceLut {
    const uint64_t * d_iq3_mag = nullptr;
    const uint32_t * d_iq4_s8  = nullptr;
};

struct KtCudaLutSlot {
    std::mutex mu;
    std::atomic<bool> initialized{false};
    uint64_t * d_iq3_mag = nullptr;
    uint32_t * d_iq4_s8  = nullptr;
};

static KtCudaLutSlot g_kt_cuda_lut_slots[GGML_CUDA_MAX_DEVICES];

static KtCudaDeviceLut kt_cuda_get_dev_lut(cudaStream_t stream) {
    const int dev = ggml_cuda_get_device();
    if (dev < 0 || dev >= GGML_CUDA_MAX_DEVICES) {
        return {};
    }
    KtCudaLutSlot & slot = g_kt_cuda_lut_slots[dev];
    if (slot.initialized.load(std::memory_order_acquire)) {
        return { slot.d_iq3_mag, slot.d_iq4_s8 };
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    const cudaError_t cap_err = cudaStreamIsCapturing(stream, &cap);
    if (cap_err == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return {};
    }
    if (cap_err != cudaSuccess) {
        CUDA_CHECK(cap_err);
    }
    std::lock_guard<std::mutex> lock(slot.mu);
    if (slot.initialized.load(std::memory_order_relaxed)) {
        return { slot.d_iq3_mag, slot.d_iq4_s8 };
    }
    const kt_trellis_lut * host_lut = ggml_kt_trellis_get_lut();
    uint64_t * dev_iq3 = nullptr;
    uint32_t * dev_iq4 = nullptr;
    CUDA_CHECK(cudaMalloc((void **) &dev_iq3, sizeof(host_lut->iq3_mag)));
    CUDA_CHECK(cudaMalloc((void **) &dev_iq4, sizeof(host_lut->iq4_s8)));
    CUDA_CHECK(cudaMemcpyAsync(dev_iq3, host_lut->iq3_mag, sizeof(host_lut->iq3_mag), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(dev_iq4, host_lut->iq4_s8, sizeof(host_lut->iq4_s8), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    slot.d_iq3_mag = dev_iq3;
    slot.d_iq4_s8  = dev_iq4;
    slot.initialized.store(true, std::memory_order_release);
    return { dev_iq3, dev_iq4 };
}

__device__ static inline int32_t kt_dot32_scaled_dp4a_dev(
        int ty,
        const uint8_t * blk,
        int ib32,
        const int8_t * q8_qs,
        const uint64_t * d_iq3_mag,
        const uint32_t * d_iq4_s8) {
    int32_t sumi = 0;
    if (ty == KT_IQ3) {
        const int ls = kt_iq3_scale(blk, ib32);
        if (ls == 0) {
            return 0;
        }
        const uint8_t * ql = blk + 4 + 8 * ib32;
        const uint8_t * qh = blk + 68;
        if (d_iq3_mag != nullptr) {
            for (int k = 0; k < 4; ++k) {
                const uint64_t mag8 = kt_ldg64(&d_iq3_mag[kt_ld16(ql + 2 * k)]);
                const uint32_t w_lo = kt_iq3_sign4_swar((uint32_t) mag8, kt_ld32(qh + 8 * k), ib32);
                const uint32_t w_hi = kt_iq3_sign4_swar((uint32_t) (mag8 >> 32), kt_ld32(qh + 8 * k + 4), ib32);
                const int32_t  x_lo = (int32_t) kt_ld32((const uint8_t *) (q8_qs + 8 * k));
                const int32_t  x_hi = (int32_t) kt_ld32((const uint8_t *) (q8_qs + 8 * k + 4));
                sumi = ggml_cuda_dp4a((int) w_lo, x_lo, sumi);
                sumi = ggml_cuda_dp4a((int) w_hi, x_hi, sumi);
            }
        } else {
            for (int k = 0; k < 4; ++k) {
                uint32_t val  = (uint32_t) kt_ld16(ql + 2 * k) + 4096u;
                uint32_t w_lo = 0;
                uint32_t w_hi = 0;
                for (int s = 0; s < 4; ++s) {
                    val *= KT_LCG_A;
                    const uint32_t m = val & KT_LCG_MASK;
                    const int bsum = (int) ((m & 0xffu) + ((m >> 8) & 0xffu) + ((m >> 16) & 0xffu) + (m >> 24)) - 126;
                    const int mag  = bsum < 0 ? -bsum : bsum;
                    const int neg  = (qh[8 * k + s] >> ib32) & 1;
                    w_lo |= (uint32_t) (uint8_t) (neg ? -mag : mag) << (8 * s);
                }
                for (int s = 0; s < 4; ++s) {
                    val *= KT_LCG_A;
                    const uint32_t m = val & KT_LCG_MASK;
                    const int bsum = (int) ((m & 0xffu) + ((m >> 8) & 0xffu) + ((m >> 16) & 0xffu) + (m >> 24)) - 126;
                    const int mag  = bsum < 0 ? -bsum : bsum;
                    const int neg  = (qh[8 * k + 4 + s] >> ib32) & 1;
                    w_hi |= (uint32_t) (uint8_t) (neg ? -mag : mag) << (8 * s);
                }
                sumi = ggml_cuda_dp4a((int) w_lo, (int) kt_ld32((const uint8_t *) (q8_qs + 8 * k)), sumi);
                sumi = ggml_cuda_dp4a((int) w_hi, (int) kt_ld32((const uint8_t *) (q8_qs + 8 * k + 4)), sumi);
            }
        }
        return sumi * ls;
    }

    const uint32_t shw = kt_ld32(blk + 4 * ib32);
    const int ls       = (int) ((shw & 0xffu) >> 1) - 64;
    if (ls == 0) {
        return 0;
    }
    const uint8_t * ql = blk + 32 + 8 * ib32;
    const uint8_t * qh = blk + 96 + 8 * (ib32 & 3);
    const int shift1   = 8 - 4 * (ib32 >> 2);
    if (d_iq4_s8 != nullptr) {
        for (int c = 0; c < 8; ++c) {
            const uint32_t w4 = kt_ldg32(&d_iq4_s8[kt_iq4_seed16(shw, ql[c], qh[c], shift1, c)]);
            sumi = ggml_cuda_dp4a((int) w4, (int) kt_ld32((const uint8_t *) (q8_qs + 4 * c)), sumi);
        }
    } else {
        for (int c = 0; c < 8; ++c) {
            uint32_t val = (uint32_t) kt_iq4_seed16(shw, ql[c], qh[c], shift1, c) + 4096u;
            uint32_t w4  = 0;
            for (int k = 0; k < 4; ++k) {
                val *= KT_LCG_A;
                const uint32_t m = val & KT_LCG_MASK;
                const int8_t w   = (int8_t) ((int) ((m & 0xffu) + ((m >> 8) & 0xffu) + ((m >> 16) & 0xffu) + (m >> 24)) - 126);
                w4 |= (uint32_t) (uint8_t) w << (8 * k);
            }
            sumi = ggml_cuda_dp4a((int) w4, (int) kt_ld32((const uint8_t *) (q8_qs + 4 * c)), sumi);
        }
    }
    return sumi * ls;
}

// Bit-exact 4-warp MMVQ matching kt_cuda_harness.cu::kt_cuda_mmvq_kernel<4>.
__device__ static float kt_dot_row_4warp(
        int ty, const uint8_t * row, int ncols, const block_q8_1 * y_col,
        const uint64_t * d_iq3_mag, const uint32_t * d_iq4_s8) {
    const float rw       = kt_row_scale_dev(ty, row);
    const uint8_t * blks = row + 4;
    const size_t bb      = kt_block_bytes(ty);
    const int nb         = ncols / KT_QK;
    const int tid        = 32 * (int) threadIdx.y + (int) threadIdx.x;
    const int bpi        = 16;

    float tmp = 0.0f;
    for (int kbx = tid / 8; kbx < nb; kbx += bpi) {
        const int j        = tid & 7;
        const block_q8_1 & yb = y_col[8 * kbx + j];
        const int32_t I    = kt_dot32_scaled_dp4a_dev(ty, blks + (size_t) kbx * bb, j, yb.qs, d_iq3_mag, d_iq4_s8);
        const float dy     = kt_q8_1_scale_dev(&yb);
        tmp                = kt_fma_dev(kt_mul_dev(rw, dy), kt_int2float_dev(I), tmp);
    }

    __shared__ float smem[3][32];
    if (threadIdx.y > 0) {
        smem[threadIdx.y - 1][threadIdx.x] = tmp;
    }
    __syncthreads();
    if (threadIdx.y == 0) {
        for (int w = 1; w < 4; ++w) {
            tmp = kt_add_dev(tmp, smem[w - 1][threadIdx.x]);
        }
    }
    __syncthreads();
    for (int off = 16; off > 0; off >>= 1) {
        const float peer = ggml_cuda_shfl_xor(tmp, off, 32);
        tmp = kt_add_dev(tmp, peer);
    }
    return threadIdx.y == 0 ? tmp : 0.0f;
}

template <bool has_fusion>
__global__ void kt_cuda_mmvq_dense_kernel(
        int ty,
        const uint64_t * __restrict__ d_iq3_mag,
        const uint32_t * __restrict__ d_iq4_s8,
        const void * __restrict__ vx,
        const void * __restrict__ vy,
        const ggml_cuda_mm_fusion_args_device fusion,
        float * __restrict__ dst,
        int ncols_x,
        int64_t nrows_x,
        int64_t ncols_dst,
        int64_t stride_row_x_bytes,
        int64_t stride_col_y,
        int64_t stride_col_dst,
        int64_t channel_ratio,
        int64_t nchannels_y,
        int64_t nchannels_dst,
        int64_t stride_channel_x_bytes,
        int64_t stride_channel_y,
        int64_t stride_channel_dst,
        int64_t sample_ratio,
        int64_t nsamples_y,
        int64_t nsamples_dst,
        int64_t stride_sample_x_bytes,
        int64_t stride_sample_y,
        int64_t stride_sample_dst) {
    const int64_t row = (int64_t) blockIdx.x;
    if (row >= nrows_x) {
        return;
    }
    const int64_t col = (int64_t) blockIdx.y;
    if (col >= ncols_dst) {
        return;
    }
    for (int64_t z = (int64_t) blockIdx.z; z < nchannels_dst * nsamples_dst; z += (int64_t) gridDim.z) {
        const int64_t sample_dst  = z / nchannels_dst;
        const int64_t channel_dst = z % nchannels_dst;
        const int64_t channel_x   = channel_dst / channel_ratio;
        const int64_t channel_y   = channel_dst % nchannels_y;
        const int64_t sample_x    = sample_dst / sample_ratio;
        const int64_t sample_y    = sample_dst % nsamples_y;

        const size_t x_off =
            (size_t) sample_x * (size_t) stride_sample_x_bytes +
            (size_t) channel_x * (size_t) stride_channel_x_bytes +
            (size_t) row * (size_t) stride_row_x_bytes;

        const uint8_t * row_ptr = (const uint8_t *) vx + x_off;
        const block_q8_1 * y_col =
            (const block_q8_1 *) vy +
            (size_t) sample_y * (size_t) stride_sample_y +
            (size_t) channel_y * (size_t) stride_channel_y +
            (size_t) col * (size_t) stride_col_y;

        float val = kt_dot_row_4warp(ty, row_ptr, ncols_x, y_col, d_iq3_mag, d_iq4_s8);
        float gate_val = 0.0f;
        if constexpr (has_fusion) {
            if (fusion.gate != nullptr) {
                const uint8_t * gate_ptr = (const uint8_t *) fusion.gate + x_off;
                gate_val = kt_dot_row_4warp(ty, gate_ptr, ncols_x, y_col, d_iq3_mag, d_iq4_s8);
            }
        }

        if (threadIdx.y == 0 && threadIdx.x == 0) {
            const size_t dst_idx =
                (size_t) sample_dst * (size_t) stride_sample_dst +
                (size_t) channel_dst * (size_t) stride_channel_dst +
                (size_t) col * (size_t) stride_col_dst +
                (size_t) row;
            if constexpr (has_fusion) {
                if (fusion.x_bias != nullptr) {
                    val = kt_add_dev(val, ((const float *) fusion.x_bias)[dst_idx]);
                }
                if (fusion.gate != nullptr) {
                    if (fusion.gate_bias != nullptr) {
                        gate_val = kt_add_dev(gate_val, ((const float *) fusion.gate_bias)[dst_idx]);
                    }
                    val = kt_apply_glu_dev(fusion.glu_op, gate_val, val, fusion.glu_limit);
                }
            }
            dst[dst_idx] = val;
        }
    }
}

// Bit-exact 1-warp reduction matching kt_cuda_harness.cu::kt_cuda_mmvq_kernel<1>.
__device__ static float kt_dot_row_1warp(
        int ty, const uint8_t * row, int ncols, const block_q8_1 * y_col,
        const uint64_t * d_iq3_mag, const uint32_t * d_iq4_s8) {
    const float rw       = kt_row_scale_dev(ty, row);
    const uint8_t * blks = row + 4;
    const size_t bb      = kt_block_bytes(ty);
    const int nb         = ncols / KT_QK;
    const int lane       = (int) threadIdx.x;

    float tmp = 0.0f;
    for (int kbx = lane / 8; kbx < nb; kbx += 4) {
        const int j           = lane & 7;
        const block_q8_1 & yb = y_col[8 * kbx + j];
        const int32_t I       = kt_dot32_scaled_dp4a_dev(ty, blks + (size_t) kbx * bb, j, yb.qs, d_iq3_mag, d_iq4_s8);
        const float dy        = kt_q8_1_scale_dev(&yb);
        tmp                   = kt_fma_dev(kt_mul_dev(rw, dy), kt_int2float_dev(I), tmp);
    }

    for (int off = 16; off > 0; off >>= 1) {
        const float peer = ggml_cuda_shfl_xor(tmp, off, 32);
        tmp = kt_add_dev(tmp, peer);
    }
    return tmp;
}

template <bool has_fusion>
__global__ void kt_cuda_mmvq_moe_kernel(
        int ty,
        const uint64_t * __restrict__ d_iq3_mag,
        const uint32_t * __restrict__ d_iq4_s8,
        const void * __restrict__ vx,
        const void * __restrict__ vy,
        const int32_t * __restrict__ ids,
        const ggml_cuda_mm_fusion_args_device fusion,
        float * __restrict__ dst,
        int ncols_x,
        int64_t nrows_x,
        int64_t ncols_dst,
        int64_t stride_row_x_bytes,
        int64_t stride_col_y,
        int64_t stride_col_dst,
        int64_t nchannels_y,
        int64_t stride_channel_x_bytes,
        int64_t stride_channel_y,
        int64_t stride_channel_dst,
        int64_t ids_stride) {
    const int64_t row = (int64_t) blockIdx.x;
    if (row >= nrows_x) {
        return;
    }
    const int64_t token_idx = (int64_t) threadIdx.y;
    if (token_idx >= ncols_dst) {
        return;
    }

    const bool shared_expert = has_fusion && fusion.shared_up != nullptr && blockIdx.y == gridDim.y - 1;
    const int64_t channel_dst = shared_expert ? 0 : (int64_t) blockIdx.y;
    float * out_dst = shared_expert ? fusion.shared_dst : dst;
    const int64_t out_stride_col_dst = shared_expert ? (int64_t) fusion.shared_stride_col_dst : stride_col_dst;

    const int32_t id = shared_expert ? 0 : ids[channel_dst + token_idx * ids_stride];
    if (id < 0) {
        if (threadIdx.x == 0) {
            out_dst[(size_t) channel_dst * (size_t) stride_channel_dst + (size_t) token_idx * (size_t) out_stride_col_dst + (size_t) row] = 0.0f;
        }
        return;
    }

    const int64_t channel_x = (int64_t) id;
    const int64_t channel_y = channel_dst % nchannels_y;
    const block_q8_1 * y_col =
        (const block_q8_1 *) vy +
        (size_t) channel_y * (size_t) stride_channel_y +
        (size_t) token_idx * (size_t) stride_col_y;

    if (!shared_expert && id == fusion.zero_slot && kt_mmvq_zero_scales_finite(y_col, ncols_x)) {
        if (threadIdx.x == 0) {
            out_dst[(size_t) channel_dst * (size_t) stride_channel_dst + (size_t) token_idx * (size_t) out_stride_col_dst + (size_t) row] = 0.0f;
        }
        return;
    }

    const uint8_t * base_x = (const uint8_t *) (shared_expert ? fusion.shared_up : vx);
    const size_t x_off =
        (shared_expert ? (size_t) 0 : (size_t) channel_x * (size_t) stride_channel_x_bytes) +
        (size_t) row * (size_t) stride_row_x_bytes;

    float up_val = kt_dot_row_1warp(ty, base_x + x_off, ncols_x, y_col, d_iq3_mag, d_iq4_s8);
    float gate_val = 0.0f;
    if constexpr (has_fusion) {
        const void * vgate = shared_expert ? fusion.shared_gate : fusion.gate;
        if (vgate != nullptr) {
            gate_val = kt_dot_row_1warp(ty, (const uint8_t *) vgate + x_off, ncols_x, y_col, d_iq3_mag, d_iq4_s8);
        }
    }

    if (threadIdx.x == 0) {
        if constexpr (has_fusion) {
            const size_t bias_idx = (size_t) channel_x * (size_t) stride_channel_dst + (size_t) row;
            if (!shared_expert && fusion.x_bias != nullptr) {
                up_val = kt_add_dev(up_val, ((const float *) fusion.x_bias)[bias_idx]);
            }
            const bool use_gate = (shared_expert ? fusion.shared_gate : fusion.gate) != nullptr;
            if (use_gate) {
                if (!shared_expert && fusion.gate_bias != nullptr) {
                    gate_val = kt_add_dev(gate_val, ((const float *) fusion.gate_bias)[bias_idx]);
                }
                up_val = kt_apply_glu_dev(fusion.glu_op, gate_val, up_val, fusion.glu_limit);
            }
        }
        out_dst[(size_t) channel_dst * (size_t) stride_channel_dst + (size_t) token_idx * (size_t) out_stride_col_dst + (size_t) row] = up_val;
    }
}

struct KtMmqPlan {
    int n;
    int k0[17];
    int k1[17];
};

__host__ __device__ static inline int kt_mmq_best_J(int T) {
    constexpr int Js[11] = { 8, 16, 24, 32, 40, 48, 64, 80, 96, 112, 128 };
    int best = 8;
    int nb_tiles = 0x7fffffff;
    for (int i = 0; i < 11; ++i) {
        if (nb_tiles <= 1) {
            break;
        }
        const int J = Js[i];
        const int n = (T + J - 1) / J;
        if (n < nb_tiles) {
            nb_tiles = n;
            best = J;
        }
    }
    return best;
}

__host__ __device__ static inline KtMmqPlan kt_mmq_make_plan(
        int T, int nch, int z, int it, int col, int nrows, int bpn, int nsm) {
    const int best = kt_mmq_best_J(T);

    KtMmqPlan P{};
    const int64_t ntx    = (T + best - 1) / best;
    const int64_t ntr    = (nrows + 127) / 128;
    const int64_t ntiles = ntx * ntr * nch;
    const int64_t waves  = nsm > 0 ? (ntiles + nsm - 1) / nsm : 0;
    if (waves <= 0 || (100 * ntiles) / ((int64_t) nsm * waves) >= 90) {
        P.n = 1;
        P.k0[0] = 0;
        P.k1[0] = bpn;
        return P;
    }

    const int     jt    = col / best;
    const int64_t total = ntiles * bpn;
    const int64_t ti    = ((int64_t) it * nch + z) * ntx + jt;
    const int64_t t0    = ti * bpn;
    const int64_t t1    = t0 + bpn;

    auto kbc = [&](int b) -> int64_t {
        return ((int64_t) b * total) / nsm;
    };

    int E = 0;
    while (E + 1 < nsm && !(kbc(E) < t1 && kbc(E + 1) >= t1)) {
        ++E;
    }
    if (kbc(E) <= t0) {
        P.n = 1;
        P.k0[0] = 0;
        P.k1[0] = bpn;
        return P;
    }

    P.k0[0] = (int) (kbc(E) - t0);
    P.k1[0] = bpn;
    P.n = 1;
    int64_t stop = kbc(E);
    for (int b = E - 1; b >= 0; --b) {
        const int64_t k = kbc(b);
        if (k == stop) {
            continue;
        }
        if (P.n == 16) {
            P.k0[16] = 0;
            P.k1[16] = (int) (stop - t0);
            P.n = 17;
            break;
        }
        P.k0[P.n] = (int) ((k > t0 ? k : t0) - t0);
        P.k1[P.n] = (int) (stop - t0);
        P.n++;
        if (k <= t0) {
            break;
        }
        stop = k;
    }
    return P;
}

__device__ static float kt_mmq_piece_dev(
        int ty, const uint8_t * row, size_t bb, const block_q8_1 * y_col, int k0, int k1,
        const uint64_t * d_iq3_mag, const uint32_t * d_iq4_s8) {
    const float rw       = kt_row_scale_dev(ty, row);
    const uint8_t * blks = row + 4;
    float sum            = 0.0f;
    for (int kb = k0; kb < k1; ++kb) {
        for (int j = 0; j < 8; ++j) {
            const block_q8_1 & yy = y_col[8 * kb + j];
            const int32_t I       = kt_dot32_scaled_dp4a_dev(ty, blks + (size_t) kb * bb, j, yy.qs, d_iq3_mag, d_iq4_s8);
            const float dy        = kt_q8_1_scale_dev(&yy);
            sum                   = kt_fma_dev(kt_mul_dev(rw, dy), kt_int2float_dev(I), sum);
        }
    }
    return sum;
}

__device__ static float kt_mmq_eval_row_plan(
        int ty, const uint8_t * row, size_t bb, const block_q8_1 * y_col, const KtMmqPlan & plan,
        const uint64_t * d_iq3_mag, const uint32_t * d_iq4_s8) {
    const float head = kt_mmq_piece_dev(ty, row, bb, y_col, plan.k0[0], plan.k1[0], d_iq3_mag, d_iq4_s8);
    if (plan.n == 1) {
        return head;
    }
    float fix = 0.0f;
    for (int i = 1; i < plan.n; ++i) {
        fix = kt_add_dev(fix, kt_mmq_piece_dev(ty, row, bb, y_col, plan.k0[i], plan.k1[i], d_iq3_mag, d_iq4_s8));
    }
    return kt_add_dev(head, fix);
}

template <bool has_fusion>
__global__ void kt_cuda_mmq_dense_kernel(
        int ty,
        const uint64_t * __restrict__ d_iq3_mag,
        const uint32_t * __restrict__ d_iq4_s8,
        const void * __restrict__ vx,
        const void * __restrict__ vy,
        const ggml_cuda_mm_fusion_args_device fusion,
        float * __restrict__ dst,
        int ncols_x,
        int64_t nrows_x,
        int64_t ncols_dst,
        int64_t stride_row_x_bytes,
        int64_t stride_col_y,
        int64_t stride_col_dst,
        int64_t channel_ratio,
        int64_t nchannels_x,
        int64_t nchannels_y,
        int64_t nchannels_dst,
        int64_t stride_channel_x_bytes,
        int64_t stride_channel_y,
        int64_t stride_channel_dst,
        int64_t sample_ratio,
        int64_t nsamples_y,
        int64_t nsamples_dst,
        int64_t stride_sample_x_bytes,
        int64_t stride_sample_y,
        int64_t stride_sample_dst,
        int nsm) {
    const int64_t row = (int64_t) blockIdx.x * (int64_t) blockDim.x + (int64_t) threadIdx.x;
    if (row >= nrows_x) {
        return;
    }
    const int bpn = ncols_x / KT_QK;
    const size_t bb = kt_block_bytes(ty);

    for (int64_t col = (int64_t) blockIdx.y; col < ncols_dst; col += (int64_t) gridDim.y) {
        for (int64_t z = (int64_t) blockIdx.z; z < nchannels_dst * nsamples_dst; z += (int64_t) gridDim.z) {
            const int64_t sample_dst  = z / nchannels_dst;
            const int64_t channel_dst = z % nchannels_dst;
            const int64_t channel_x   = channel_dst / channel_ratio;
            const int64_t channel_y   = channel_dst % nchannels_y;
            const int64_t sample_x    = sample_dst / sample_ratio;
            const int64_t sample_y    = sample_dst % nsamples_y;

            KtMmqPlan plan{};
            if (nsm > 0) {
                plan = kt_mmq_make_plan(
                    (int) ncols_dst, (int) nchannels_x, (int) channel_x, (int) (row / 128), (int) col, (int) nrows_x, bpn, nsm);
            } else {
                plan.n = 1;
                plan.k0[0] = 0;
                plan.k1[0] = bpn;
            }

            const size_t x_off =
                (size_t) sample_x * (size_t) stride_sample_x_bytes +
                (size_t) channel_x * (size_t) stride_channel_x_bytes +
                (size_t) row * (size_t) stride_row_x_bytes;

            const block_q8_1 * y_col =
                (const block_q8_1 *) vy +
                (size_t) sample_y * (size_t) stride_sample_y +
                (size_t) channel_y * (size_t) stride_channel_y +
                (size_t) col * (size_t) stride_col_y;

            float val = kt_mmq_eval_row_plan(ty, (const uint8_t *) vx + x_off, bb, y_col, plan, d_iq3_mag, d_iq4_s8);
            if constexpr (has_fusion) {
                if (fusion.gate != nullptr) {
                    const float gate_val = kt_mmq_eval_row_plan(
                        ty, (const uint8_t *) fusion.gate + x_off, bb, y_col, plan, d_iq3_mag, d_iq4_s8);
                    val = kt_apply_glu_dev(fusion.glu_op, gate_val, val, fusion.glu_limit);
                }
            }

            const size_t dst_idx =
                (size_t) sample_dst * (size_t) stride_sample_dst +
                (size_t) channel_dst * (size_t) stride_channel_dst +
                (size_t) col * (size_t) stride_col_dst +
                (size_t) row;
            dst[dst_idx] = val;
        }
    }
}

template <bool has_fusion>
__global__ void kt_cuda_mmq_streamk_partials_kernel(
        int ty,
        const uint64_t * __restrict__ d_iq3_mag,
        const uint32_t * __restrict__ d_iq4_s8,
        const void * __restrict__ vx,
        const void * __restrict__ vy,
        const ggml_cuda_mm_fusion_args_device fusion,
        float * __restrict__ partials,
        int max_pieces,
        size_t gate_partials_offset,
        int ncols_x,
        int64_t nrows_x,
        int64_t ncols_dst,
        int64_t stride_row_x_bytes,
        int64_t stride_col_y,
        int64_t channel_ratio,
        int64_t nchannels_x,
        int64_t nchannels_y,
        int64_t nchannels_dst,
        int64_t stride_channel_x_bytes,
        int64_t stride_channel_y,
        int64_t sample_ratio,
        int64_t nsamples_y,
        int64_t nsamples_dst,
        int64_t stride_sample_x_bytes,
        int64_t stride_sample_y,
        int nsm) {
    const int64_t row = (int64_t) blockIdx.x * (int64_t) blockDim.x + (int64_t) threadIdx.x;
    if (row >= nrows_x) {
        return;
    }
    const int bpn = ncols_x / KT_QK;
    const size_t bb = kt_block_bytes(ty);
    const int64_t total_cp = ncols_dst * (int64_t) max_pieces;
    const int64_t z_total  = nchannels_dst * nsamples_dst;

    for (int64_t cp = (int64_t) blockIdx.y; cp < total_cp; cp += (int64_t) gridDim.y) {
        const int64_t col = cp / max_pieces;
        const int p       = (int) (cp % max_pieces);
        for (int64_t z = (int64_t) blockIdx.z; z < z_total; z += (int64_t) gridDim.z) {
            const int64_t sample_dst  = z / nchannels_dst;
            const int64_t channel_dst = z % nchannels_dst;
            const int64_t channel_x   = channel_dst / channel_ratio;
            const int64_t channel_y   = channel_dst % nchannels_y;
            const int64_t sample_x    = sample_dst / sample_ratio;
            const int64_t sample_y    = sample_dst % nsamples_y;

            const KtMmqPlan plan = kt_mmq_make_plan(
                (int) ncols_dst, (int) nchannels_x, (int) channel_x, (int) (row / 128), (int) col, (int) nrows_x, bpn, nsm);
            if (p >= plan.n) {
                continue;
            }

            const size_t x_off =
                (size_t) sample_x * (size_t) stride_sample_x_bytes +
                (size_t) channel_x * (size_t) stride_channel_x_bytes +
                (size_t) row * (size_t) stride_row_x_bytes;

            const block_q8_1 * y_col =
                (const block_q8_1 *) vy +
                (size_t) sample_y * (size_t) stride_sample_y +
                (size_t) channel_y * (size_t) stride_channel_y +
                (size_t) col * (size_t) stride_col_y;

            const size_t out_idx =
                (((size_t) z * (size_t) ncols_dst + (size_t) col) * (size_t) nrows_x + (size_t) row) * (size_t) max_pieces + (size_t) p;
            partials[out_idx] = kt_mmq_piece_dev(
                ty, (const uint8_t *) vx + x_off, bb, y_col, plan.k0[p], plan.k1[p], d_iq3_mag, d_iq4_s8);
            if constexpr (has_fusion) {
                if (fusion.gate != nullptr) {
                    partials[gate_partials_offset + out_idx] = kt_mmq_piece_dev(
                        ty, (const uint8_t *) fusion.gate + x_off, bb, y_col, plan.k0[p], plan.k1[p], d_iq3_mag, d_iq4_s8);
                }
            }
        }
    }
}

template <bool has_fusion>
__global__ void kt_cuda_mmq_streamk_reduce_kernel(
        const ggml_cuda_mm_fusion_args_device fusion,
        const float * __restrict__ partials,
        float * __restrict__ dst,
        int max_pieces,
        size_t gate_partials_offset,
        int ncols_x,
        int64_t nrows_x,
        int64_t ncols_dst,
        int64_t stride_col_dst,
        int64_t channel_ratio,
        int64_t nchannels_x,
        int64_t nchannels_dst,
        int64_t stride_channel_dst,
        int64_t nsamples_dst,
        int64_t stride_sample_dst,
        int nsm) {
    const int64_t row = (int64_t) blockIdx.x * (int64_t) blockDim.x + (int64_t) threadIdx.x;
    if (row >= nrows_x) {
        return;
    }
    const int bpn = ncols_x / KT_QK;
    const int64_t z_total = nchannels_dst * nsamples_dst;

    for (int64_t col = (int64_t) blockIdx.y; col < ncols_dst; col += (int64_t) gridDim.y) {
        for (int64_t z = (int64_t) blockIdx.z; z < z_total; z += (int64_t) gridDim.z) {
            const int64_t sample_dst  = z / nchannels_dst;
            const int64_t channel_dst = z % nchannels_dst;
            const int64_t channel_x   = channel_dst / channel_ratio;

            const KtMmqPlan plan = kt_mmq_make_plan(
                (int) ncols_dst, (int) nchannels_x, (int) channel_x, (int) (row / 128), (int) col, (int) nrows_x, bpn, nsm);

            const size_t base = (((size_t) z * (size_t) ncols_dst + (size_t) col) * (size_t) nrows_x + (size_t) row) * (size_t) max_pieces;
            float val = partials[base];
            if (plan.n > 1) {
                float fix = 0.0f;
                for (int i = 1; i < plan.n; ++i) {
                    fix = kt_add_dev(fix, partials[base + (size_t) i]);
                }
                val = kt_add_dev(val, fix);
            }

            if constexpr (has_fusion) {
                if (fusion.gate != nullptr) {
                    const size_t gbase = gate_partials_offset + base;
                    float gate_val = partials[gbase];
                    if (plan.n > 1) {
                        float gfix = 0.0f;
                        for (int i = 1; i < plan.n; ++i) {
                            gfix = kt_add_dev(gfix, partials[gbase + (size_t) i]);
                        }
                        gate_val = kt_add_dev(gate_val, gfix);
                    }
                    val = kt_apply_glu_dev(fusion.glu_op, gate_val, val, fusion.glu_limit);
                }
            }

            const size_t dst_idx =
                (size_t) sample_dst * (size_t) stride_sample_dst +
                (size_t) channel_dst * (size_t) stride_channel_dst +
                (size_t) col * (size_t) stride_col_dst +
                (size_t) row;
            dst[dst_idx] = val;
        }
    }
}

template <bool has_fusion>
__global__ void kt_cuda_mmq_moe_kernel(
        int ty,
        const uint64_t * __restrict__ d_iq3_mag,
        const uint32_t * __restrict__ d_iq4_s8,
        const void * __restrict__ vx,
        const void * __restrict__ vy,
        const int32_t * __restrict__ ids,
        const ggml_cuda_mm_fusion_args_device fusion,
        float * __restrict__ dst,
        int ncols_x,
        int64_t nrows_x,
        int64_t n_expert_used,
        int64_t n_tokens,
        int64_t stride_row_x_bytes,
        int64_t stride_col_y,
        int64_t stride_col_dst,
        int64_t nchannels_y,
        int64_t stride_channel_x_bytes,
        int64_t stride_channel_y,
        int64_t stride_channel_dst,
        int64_t ids_stride) {
    const int64_t row = (int64_t) blockIdx.x * (int64_t) blockDim.x + (int64_t) threadIdx.x;
    if (row >= nrows_x) {
        return;
    }
    const int bpn = ncols_x / KT_QK;
    const size_t bb = kt_block_bytes(ty);

    for (int64_t slot = (int64_t) blockIdx.y; slot < n_expert_used; slot += (int64_t) gridDim.y) {
        for (int64_t tok = (int64_t) blockIdx.z; tok < n_tokens; tok += (int64_t) gridDim.z) {
            const int32_t id = ids[slot + tok * ids_stride];
            const size_t dst_idx =
                (size_t) slot * (size_t) stride_channel_dst +
                (size_t) tok * (size_t) stride_col_dst +
                (size_t) row;
            if (id < 0) {
                dst[dst_idx] = 0.0f;
                continue;
            }
            const int64_t channel_y = slot % nchannels_y;
            const block_q8_1 * y_col =
                (const block_q8_1 *) vy +
                (size_t) tok * (size_t) stride_channel_y +
                (size_t) channel_y * (size_t) stride_col_y;
            if (id == fusion.zero_slot && kt_q8_1_scales_finite_scalar(y_col, ncols_x)) {
                dst[dst_idx] = 0.0f;
                continue;
            }
            const size_t x_off =
                (size_t) id * (size_t) stride_channel_x_bytes +
                (size_t) row * (size_t) stride_row_x_bytes;
            float val = kt_mmq_piece_dev(ty, (const uint8_t *) vx + x_off, bb, y_col, 0, bpn, d_iq3_mag, d_iq4_s8);
            if constexpr (has_fusion) {
                if (fusion.gate != nullptr) {
                    const float gate_val = kt_mmq_piece_dev(
                        ty, (const uint8_t *) fusion.gate + x_off, bb, y_col, 0, bpn, d_iq3_mag, d_iq4_s8);
                    val = kt_apply_glu_dev(fusion.glu_op, gate_val, val, fusion.glu_limit);
                }
            }
            dst[dst_idx] = val;
        }
    }
}

__device__ static inline void kt_dequant_subblock_32(
        int ty, const uint8_t * row, size_t ib, int ib32, int tid, float & out_val,
        const uint64_t * d_iq3_mag, const uint32_t * d_iq4_s8) {
    const float rw       = kt_row_scale_dev(ty, row);
    const size_t bb      = kt_block_bytes(ty);
    const uint8_t * blk  = row + 4 + ib * bb;
    const int ls         = kt_sub_scale(ty, blk, ib32);
    const float dl       = kt_mul_dev(rw, kt_int2float_dev(ls));
    int w_q              = 0;
    if (ty == KT_IQ3) {
        const uint8_t * ql = blk + 4 + 8 * ib32;
        const uint8_t * qh = blk + 68;
        const int j = tid >> 3;
        const int s = tid & 7;
        int mag = 0;
        if (d_iq3_mag != nullptr) {
            const uint64_t mag8 = kt_ldg64(&d_iq3_mag[kt_ld16(ql + 2 * j)]);
            mag = (int) (uint8_t) (mag8 >> (8 * s));
        } else {
            uint32_t val = (uint32_t) kt_ld16(ql + 2 * j) + 4096u;
            for (int step = 0; step <= s; ++step) {
                val *= KT_LCG_A;
            }
            const uint32_t m = val & KT_LCG_MASK;
            const int bsum = (int) ((m & 0xffu) + ((m >> 8) & 0xffu) + ((m >> 16) & 0xffu) + (m >> 24)) - 126;
            mag = bsum < 0 ? -bsum : bsum;
        }
        const int neg = (qh[tid] >> ib32) & 1;
        w_q = neg ? -mag : mag;
    } else {
        const uint32_t shw  = kt_ld32(blk + 4 * ib32);
        const uint8_t * ql  = blk + 32 + 8 * ib32;
        const uint8_t * qh  = blk + 96 + 8 * (ib32 & 3);
        const int shift1    = 8 - 4 * (ib32 >> 2);
        const int j         = tid >> 2;
        const int k         = tid & 3;
        const uint16_t seed = kt_iq4_seed16(shw, ql[j], qh[j], shift1, j);
        if (d_iq4_s8 != nullptr) {
            const uint32_t w4 = kt_ldg32(&d_iq4_s8[seed]);
            w_q = (int) (int8_t) (uint8_t) (w4 >> (8 * k));
        } else {
            uint32_t val = (uint32_t) seed + 4096u;
            for (int step = 0; step <= k; ++step) {
                val *= KT_LCG_A;
            }
            const uint32_t m = val & KT_LCG_MASK;
            w_q = (int) ((m & 0xffu) + ((m >> 8) & 0xffu) + ((m >> 16) & 0xffu) + (m >> 24)) - 126;
        }
    }
    out_val = kt_mul_dev(dl, kt_int2float_dev(w_q));
}

template <typename dst_t>
__global__ void kt_cuda_get_rows_kernel(
        int ty,
        const uint64_t * __restrict__ d_iq3_mag,
        const uint32_t * __restrict__ d_iq4_s8,
        const void * __restrict__ src0,
        const int32_t * __restrict__ src1,
        dst_t * __restrict__ dst,
        int64_t ne00,
        int64_t ne11,
        uint3 ne12_fdv,
        size_t s1,
        size_t s2,
        size_t s3,
        size_t nb01,
        size_t nb02,
        size_t nb03,
        size_t s10,
        size_t s11,
        size_t s12) {
    ggml_cuda_pdl_sync();
    const int64_t nsb = ne00 / KT_QK;
    const int tid = (int) threadIdx.x;

    for (int64_t z = blockIdx.z; z < ne11 * (int64_t) ne12_fdv.z; z += gridDim.z) {
        const int i10 = (int) blockIdx.x;
        const uint2 dm = fast_div_modulo((uint32_t) z, ne12_fdv);
        const int i11 = (int) dm.x;
        const int i12 = (int) dm.y;
        const int i01 = src1[i10 * s10 + i11 * s11 + i12 * s12];

        dst_t * dst_row = dst + i10 * s1 + i11 * s2 + i12 * s3;
        const uint8_t * src0_row = (const uint8_t *) src0 + (size_t) i01 * nb01 + (size_t) i11 * nb02 + (size_t) i12 * nb03;

        for (int64_t ib = blockIdx.y; ib < nsb; ib += gridDim.y) {
            dst_t * dst_sb = dst_row + ib * KT_QK;
            for (int ib32 = 0; ib32 < KT_NSUB; ++ib32) {
                float v = 0.0f;
                kt_dequant_subblock_32(ty, src0_row, (size_t) ib, ib32, tid, v, d_iq3_mag, d_iq4_s8);
                dst_sb[ib32 * KT_SUB + tid] = ggml_cuda_cast<dst_t>(v);
            }
        }
    }
}

template <typename dst_t>
__global__ void kt_cuda_dequantize_rows_kernel(
        int ty,
        const uint64_t * __restrict__ d_iq3_mag,
        const uint32_t * __restrict__ d_iq4_s8,
        const void * __restrict__ src0,
        dst_t * __restrict__ dst,
        int64_t ne00,
        int64_t ne01,
        int64_t ne02,
        int64_t nrows_total,
        size_t nb01,
        size_t nb02,
        size_t nb03) {
    const int64_t row_flat = (int64_t) blockIdx.x;
    if (row_flat >= nrows_total) {
        return;
    }
    const int64_t i01 = row_flat % ne01;
    const int64_t rem = row_flat / ne01;
    const int64_t i02 = rem % ne02;
    const int64_t i03 = rem / ne02;

    const uint8_t * src0_row = (const uint8_t *) src0 + (size_t) i01 * nb01 + (size_t) i02 * nb02 + (size_t) i03 * nb03;
    dst_t * dst_row = dst + (size_t) row_flat * (size_t) ne00;
    const int64_t nsb = ne00 / KT_QK;
    const int tid = (int) threadIdx.x;

    for (int64_t ib = (int64_t) blockIdx.y; ib < nsb; ib += (int64_t) gridDim.y) {
        dst_t * dst_sb = dst_row + ib * KT_QK;
        for (int ib32 = 0; ib32 < KT_NSUB; ++ib32) {
            float v = 0.0f;
            kt_dequant_subblock_32(ty, src0_row, (size_t) ib, ib32, tid, v, d_iq3_mag, d_iq4_s8);
            dst_sb[ib32 * KT_SUB + tid] = ggml_cuda_cast<dst_t>(v);
        }
    }
}

} // namespace

void kt_cuda_mul_mat_vec_q(
        ggml_type type_x,
        const void * vx,
        const void * vy,
        const int32_t * ids,
        const ggml_cuda_mm_fusion_args_device & fusion,
        float * dst,
        int64_t ncols_x,
        int64_t nrows_x,
        int64_t ncols_dst,
        int64_t stride_row_x_bytes,
        int64_t stride_col_y,
        int64_t stride_col_dst,
        int64_t nchannels_x,
        int64_t nchannels_y,
        int64_t nchannels_dst,
        int64_t stride_channel_x_bytes,
        int64_t stride_channel_y,
        int64_t stride_channel_dst,
        int64_t nsamples_x,
        int64_t nsamples_y,
        int64_t stride_sample_x_bytes,
        int64_t stride_sample_y,
        int64_t stride_sample_dst,
        int64_t nsamples_dst,
        int64_t ids_stride,
        cudaStream_t stream) {
    GGML_ASSERT(ncols_x % KT_QK == 0);
    if (nrows_x <= 0 || ncols_dst <= 0 || nchannels_dst <= 0 || nsamples_dst <= 0) {
        return;
    }

    const int ty = kt_wire_type(type_x);
    const KtCudaDeviceLut lut = kt_cuda_get_dev_lut(stream);
    const bool has_fusion =
        fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr || fusion.shared_up != nullptr;

    if (ids == nullptr) {
        const int64_t z_total = nchannels_dst * nsamples_dst;
        const dim3 block_dims(32, 4, 1);
        const dim3 block_nums((unsigned int) nrows_x, (unsigned int) ncols_dst, (unsigned int) MIN(z_total, (int64_t) 65535));
        const int64_t channel_ratio = nchannels_dst / nchannels_x;
        const int64_t sample_ratio  = nsamples_dst / nsamples_x;
        if (has_fusion) {
            kt_cuda_mmvq_dense_kernel<true><<<block_nums, block_dims, 0, stream>>>(
                ty, lut.d_iq3_mag, lut.d_iq4_s8, vx, vy, fusion, dst, (int) ncols_x, nrows_x, ncols_dst,
                stride_row_x_bytes, stride_col_y, stride_col_dst,
                channel_ratio, nchannels_y, nchannels_dst, stride_channel_x_bytes, stride_channel_y, stride_channel_dst,
                sample_ratio, nsamples_y, nsamples_dst, stride_sample_x_bytes, stride_sample_y, stride_sample_dst);
        } else {
            kt_cuda_mmvq_dense_kernel<false><<<block_nums, block_dims, 0, stream>>>(
                ty, lut.d_iq3_mag, lut.d_iq4_s8, vx, vy, fusion, dst, (int) ncols_x, nrows_x, ncols_dst,
                stride_row_x_bytes, stride_col_y, stride_col_dst,
                channel_ratio, nchannels_y, nchannels_dst, stride_channel_x_bytes, stride_channel_y, stride_channel_dst,
                sample_ratio, nsamples_y, nsamples_dst, stride_sample_x_bytes, stride_sample_y, stride_sample_dst);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    GGML_ASSERT(nsamples_dst == 1);
    GGML_ASSERT(ncols_dst <= MMVQ_MAX_BATCH_SIZE);
    const int64_t grid_y = nchannels_dst + (fusion.shared_up != nullptr ? 1 : 0);
    const dim3 block_dims(32, (unsigned int) ncols_dst, 1);
    const dim3 block_nums((unsigned int) nrows_x, (unsigned int) grid_y, 1);
    if (has_fusion) {
        kt_cuda_mmvq_moe_kernel<true><<<block_nums, block_dims, 0, stream>>>(
            ty, lut.d_iq3_mag, lut.d_iq4_s8, vx, vy, ids, fusion, dst, (int) ncols_x, nrows_x, ncols_dst,
            stride_row_x_bytes, stride_col_y, stride_col_dst,
            nchannels_y, stride_channel_x_bytes, stride_channel_y, stride_channel_dst, ids_stride);
    } else {
        kt_cuda_mmvq_moe_kernel<false><<<block_nums, block_dims, 0, stream>>>(
            ty, lut.d_iq3_mag, lut.d_iq4_s8, vx, vy, ids, fusion, dst, (int) ncols_x, nrows_x, ncols_dst,
            stride_row_x_bytes, stride_col_y, stride_col_dst,
            nchannels_y, stride_channel_x_bytes, stride_channel_y, stride_channel_dst, ids_stride);
    }
    CUDA_CHECK(cudaGetLastError());
}

void kt_cuda_mul_mat_q(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_device & fusion,
        int32_t zero_slot,
        cudaStream_t stream) {
    GGML_TENSOR_BINARY_OP_LOCALS;
    GGML_ASSERT(ne00 % KT_QK == 0);
    GGML_ASSERT(ne10 == ne00);

    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);
    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const size_t nbytes_q8 = (size_t) ne13 * (size_t) ne12 * (size_t) ne11 * (size_t) ne10_padded * sizeof(block_q8_1) / QK8_1;

    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), nbytes_q8);
    {
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;
        quantize_row_q8_1_cuda(src1->data, src1->type, src1_q8_1.get(), ne10, s11, s12, s13, ne10_padded, ne11, ne12, ne13, stream);
        CUDA_CHECK(cudaGetLastError());
    }

    const int ty = kt_wire_type(src0->type);
    const KtCudaDeviceLut lut = kt_cuda_get_dev_lut(stream);
    const int64_t stride_col_y     = ne10_padded / QK8_1;
    const int64_t stride_channel_y = ne11 * stride_col_y;
    const int64_t stride_sample_y  = ne12 * stride_channel_y;

    const int64_t s1 = dst->nb[1] / ts_dst;
    const int64_t s2 = dst->nb[2] / ts_dst;
    const int64_t s3 = dst->nb[3] / ts_dst;

    ggml_cuda_mm_fusion_args_device fusion_local = fusion;
    fusion_local.zero_slot = zero_slot;
    const bool has_fusion = fusion_local.gate != nullptr;

    if (ids == nullptr) {
        if (ne01 <= 0 || ne1 <= 0 || ne2 <= 0 || ne3 <= 0) {
            return;
        }
        int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
        if (const char * env_nsm = getenv("GGML_CUDA_KT_MMQ_NSM")) {
            const int override_nsm = atoi(env_nsm);
            if (override_nsm > 0) {
                nsm = override_nsm;
            }
        }
        const dim3 block_dims(128, 1, 1);
        const int64_t channel_ratio = ne2 / ne02;
        const int64_t sample_ratio  = ne3 / ne03;
        const int     bpn           = (int) (ne00 / KT_QK);
        const int     best          = kt_mmq_best_J((int) ne1);
        const int64_t ntx           = (ne1 + best - 1) / best;
        const int64_t ntr           = (ne01 + 127) / 128;
        const int64_t ntiles        = ntx * ntr * ne02;
        const int64_t waves         = nsm > 0 ? (ntiles + nsm - 1) / nsm : 0;
        const bool    need_streamk  = bpn > 1 && waves > 0 && (100 * ntiles) / ((int64_t) nsm * waves) < 90;
        const int     max_pieces    = need_streamk
            ? (int) MIN((int64_t) MIN(17, bpn), (nsm + MAX((int64_t) 1, ntiles) - 1) / MAX((int64_t) 1, ntiles) + 2)
            : 1;
        const size_t  n_outputs     = (size_t) ne01 * (size_t) ne1 * (size_t) (ne2 * ne3);
        const size_t  part_elems    = n_outputs * (size_t) max_pieces;
        const size_t  total_partials = part_elems * (has_fusion ? (size_t) 2 : (size_t) 1);

        if (need_streamk && max_pieces > 1 && total_partials <= (32ULL << 20)) {
            ggml_cuda_pool_alloc<float> partials(ctx.pool(), total_partials);
            const dim3 part_blocks((unsigned int) ntr, (unsigned int) MIN(ne1 * (int64_t) max_pieces, (int64_t) 65535), (unsigned int) MIN(ne2 * ne3, (int64_t) 65535));
            const dim3 red_blocks((unsigned int) ntr, (unsigned int) MIN(ne1, (int64_t) 65535), (unsigned int) MIN(ne2 * ne3, (int64_t) 65535));
            if (has_fusion) {
                kt_cuda_mmq_streamk_partials_kernel<true><<<part_blocks, block_dims, 0, stream>>>(
                    ty, lut.d_iq3_mag, lut.d_iq4_s8, src0->data, src1_q8_1.get(), fusion_local, partials.get(), max_pieces, part_elems,
                    (int) ne00, ne01, ne1,
                    src0->nb[1], stride_col_y,
                    channel_ratio, ne02, ne12, ne2, src0->nb[2], stride_channel_y,
                    sample_ratio, ne13, ne3, src0->nb[3], stride_sample_y, nsm);
                CUDA_CHECK(cudaGetLastError());
                kt_cuda_mmq_streamk_reduce_kernel<true><<<red_blocks, block_dims, 0, stream>>>(
                    fusion_local, partials.get(), (float *) dst->data, max_pieces, part_elems,
                    (int) ne00, ne01, ne1, s1,
                    channel_ratio, ne02, ne2, s2, ne3, s3, nsm);
            } else {
                kt_cuda_mmq_streamk_partials_kernel<false><<<part_blocks, block_dims, 0, stream>>>(
                    ty, lut.d_iq3_mag, lut.d_iq4_s8, src0->data, src1_q8_1.get(), fusion_local, partials.get(), max_pieces, part_elems,
                    (int) ne00, ne01, ne1,
                    src0->nb[1], stride_col_y,
                    channel_ratio, ne02, ne12, ne2, src0->nb[2], stride_channel_y,
                    sample_ratio, ne13, ne3, src0->nb[3], stride_sample_y, nsm);
                CUDA_CHECK(cudaGetLastError());
                kt_cuda_mmq_streamk_reduce_kernel<false><<<red_blocks, block_dims, 0, stream>>>(
                    fusion_local, partials.get(), (float *) dst->data, max_pieces, part_elems,
                    (int) ne00, ne01, ne1, s1,
                    channel_ratio, ne02, ne2, s2, ne3, s3, nsm);
            }
            CUDA_CHECK(cudaGetLastError());
            return;
        }

        const dim3 block_nums((unsigned int) ntr, (unsigned int) MIN(ne1, (int64_t) 65535), (unsigned int) MIN(ne2 * ne3, (int64_t) 65535));
        const int  dense_nsm = need_streamk ? nsm : 0;
        if (has_fusion) {
            kt_cuda_mmq_dense_kernel<true><<<block_nums, block_dims, 0, stream>>>(
                ty, lut.d_iq3_mag, lut.d_iq4_s8, src0->data, src1_q8_1.get(), fusion_local, (float *) dst->data,
                (int) ne00, ne01, ne1,
                src0->nb[1], stride_col_y, s1,
                channel_ratio, ne02, ne12, ne2, src0->nb[2], stride_channel_y, s2,
                sample_ratio, ne13, ne3, src0->nb[3], stride_sample_y, s3, dense_nsm);
        } else {
            kt_cuda_mmq_dense_kernel<false><<<block_nums, block_dims, 0, stream>>>(
                ty, lut.d_iq3_mag, lut.d_iq4_s8, src0->data, src1_q8_1.get(), fusion_local, (float *) dst->data,
                (int) ne00, ne01, ne1,
                src0->nb[1], stride_col_y, s1,
                channel_ratio, ne02, ne12, ne2, src0->nb[2], stride_channel_y, s2,
                sample_ratio, ne13, ne3, src0->nb[3], stride_sample_y, s3, dense_nsm);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    GGML_ASSERT(ne13 == 1 && ne3 == 1);
    const int64_t n_expert_used = ids->ne[0];
    const int64_t n_tokens      = ne12;
    const int64_t ids_stride    = ids->nb[1] / ggml_type_size(ids->type);
    GGML_ASSERT(ne1 == n_expert_used && ne2 == n_tokens);
    if (ne01 <= 0 || n_expert_used <= 0 || n_tokens <= 0) {
        return;
    }

    const dim3 block_dims(128, 1, 1);
    const dim3 block_nums((unsigned int) ((ne01 + 127) / 128), (unsigned int) MIN(n_expert_used, (int64_t) 65535), (unsigned int) MIN(n_tokens, (int64_t) 65535));
    if (has_fusion) {
        kt_cuda_mmq_moe_kernel<true><<<block_nums, block_dims, 0, stream>>>(
            ty, lut.d_iq3_mag, lut.d_iq4_s8, src0->data, src1_q8_1.get(), (const int32_t *) ids->data, fusion_local, (float *) dst->data,
            (int) ne00, ne01, n_expert_used, n_tokens,
            src0->nb[1], stride_col_y, s2,
            ne11, src0->nb[2], stride_channel_y, s1, ids_stride);
    } else {
        kt_cuda_mmq_moe_kernel<false><<<block_nums, block_dims, 0, stream>>>(
            ty, lut.d_iq3_mag, lut.d_iq4_s8, src0->data, src1_q8_1.get(), (const int32_t *) ids->data, fusion_local, (float *) dst->data,
            (int) ne00, ne01, n_expert_used, n_tokens,
            src0->nb[1], stride_col_y, s2,
            ne11, src0->nb[2], stride_channel_y, s1, ids_stride);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <typename dst_t>
void kt_cuda_get_rows(
        ggml_type src0_type,
        const void * src0_d,
        const int32_t * src1_d,
        dst_t * dst_d,
        int64_t ne00,
        size_t nb01,
        size_t nb02,
        size_t nb03,
        int64_t ne10,
        int64_t ne11,
        int64_t ne12,
        size_t nb10,
        size_t nb11,
        size_t nb12,
        size_t nb1,
        size_t nb2,
        size_t nb3,
        cudaStream_t stream) {
    GGML_ASSERT(ne00 % KT_QK == 0);
    if (ne00 <= 0 || ne10 <= 0 || ne11 <= 0 || ne12 <= 0) {
        return;
    }
    const int64_t nsb = ne00 / KT_QK;
    const dim3 block_dims(32, 1, 1);
    const dim3 block_nums((unsigned int) ne10, (unsigned int) MIN(nsb, (int64_t) UINT16_MAX), (unsigned int) MIN(ne11 * ne12, (int64_t) UINT16_MAX));

    const size_t s1  = nb1  / sizeof(dst_t);
    const size_t s2  = nb2  / sizeof(dst_t);
    const size_t s3  = nb3  / sizeof(dst_t);
    const size_t s10 = nb10 / sizeof(int32_t);
    const size_t s11 = nb11 / sizeof(int32_t);
    const size_t s12 = nb12 / sizeof(int32_t);
    const uint3 ne12_fdv = init_fastdiv_values(ne12);
    const KtCudaDeviceLut lut = kt_cuda_get_dev_lut(stream);

    kt_cuda_get_rows_kernel<dst_t><<<block_nums, block_dims, 0, stream>>>(
        kt_wire_type(src0_type), lut.d_iq3_mag, lut.d_iq4_s8, src0_d, src1_d, dst_d,
        ne00, ne11, ne12_fdv, s1, s2, s3, nb01, nb02, nb03, s10, s11, s12);
    CUDA_CHECK(cudaGetLastError());
}

template <typename dst_t>
void kt_cuda_dequantize_rows(
        const void * src0_d,
        ggml_type src0_type,
        dst_t * dst_d,
        int64_t ne00,
        int64_t ne01,
        int64_t ne02,
        int64_t ne03,
        size_t nb01,
        size_t nb02,
        size_t nb03,
        cudaStream_t stream) {
    GGML_ASSERT(ne00 % KT_QK == 0);
    const int64_t nrows_total = ne01 * ne02 * ne03;
    if (ne00 <= 0 || nrows_total <= 0) {
        return;
    }
    const int64_t nsb = ne00 / KT_QK;
    const dim3 block_dims(32, 1, 1);
    const dim3 block_nums((unsigned int) nrows_total, (unsigned int) MIN(nsb, (int64_t) UINT16_MAX), 1);
    const KtCudaDeviceLut lut = kt_cuda_get_dev_lut(stream);
    kt_cuda_dequantize_rows_kernel<dst_t><<<block_nums, block_dims, 0, stream>>>(
        kt_wire_type(src0_type), lut.d_iq3_mag, lut.d_iq4_s8, src0_d, dst_d, ne00, ne01, ne02, nrows_total, nb01, nb02, nb03);
    CUDA_CHECK(cudaGetLastError());
}

template void kt_cuda_get_rows<float>(ggml_type, const void *, const int32_t *, float *, int64_t, size_t, size_t, size_t, int64_t, int64_t, int64_t, size_t, size_t, size_t, size_t, size_t, size_t, cudaStream_t);
template void kt_cuda_get_rows<half>(ggml_type, const void *, const int32_t *, half *, int64_t, size_t, size_t, size_t, int64_t, int64_t, int64_t, size_t, size_t, size_t, size_t, size_t, size_t, cudaStream_t);
template void kt_cuda_get_rows<nv_bfloat16>(ggml_type, const void *, const int32_t *, nv_bfloat16 *, int64_t, size_t, size_t, size_t, int64_t, int64_t, int64_t, size_t, size_t, size_t, size_t, size_t, size_t, cudaStream_t);
template void kt_cuda_get_rows<int32_t>(ggml_type, const void *, const int32_t *, int32_t *, int64_t, size_t, size_t, size_t, int64_t, int64_t, int64_t, size_t, size_t, size_t, size_t, size_t, size_t, cudaStream_t);

template void kt_cuda_dequantize_rows<float>(const void *, ggml_type, float *, int64_t, int64_t, int64_t, int64_t, size_t, size_t, size_t, cudaStream_t);
template void kt_cuda_dequantize_rows<half>(const void *, ggml_type, half *, int64_t, int64_t, int64_t, int64_t, size_t, size_t, size_t, cudaStream_t);
template void kt_cuda_dequantize_rows<nv_bfloat16>(const void *, ggml_type, nv_bfloat16 *, int64_t, int64_t, int64_t, int64_t, size_t, size_t, size_t, cudaStream_t);
