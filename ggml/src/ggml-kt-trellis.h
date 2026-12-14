/* Shared IQ3_KT (154) and IQ4_KT (155) trellis decoder and exact int32 sub-block dot.
 * Plain C99 / C++17 / CUDA (__host__ __device__): canonical procedural spec (0xCBAC1FED)
 * plus a 768 KiB L2-resident codebook (65,536 16-bit seeds -> 8-byte IQ3_KT magnitudes /
 * 4-byte IQ4_KT signed weights) expanded once at startup to remove runtime LCG unpacking.
 *
 * Row binary layout (ncols % 256 == 0):
 *   [float row_d (4 bytes LE)] followed by (ncols / 256) contiguous superblocks:
 *     - IQ3_KT (154): 100 bytes/superblock (scales[4], ql[64], qh[32])
 *     - IQ4_KT (155): 128 bytes/superblock (uint32_t qs[32]: shb[8], ql[64], qh[32])
 */
#ifndef KT_TRELLIS_H
#define KT_TRELLIS_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifndef KT_FN
#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__MUSACC__) || defined(GGML_USE_MUSA)
#define KT_FN __host__ __device__ static __inline__
#else
#define KT_FN static inline
#endif
#endif

#define KT_IQ3        154
#define KT_IQ4        155
#define KT_QK         256
#define KT_SUB        32
#define KT_NSUB       8
#define KT_LCG_A      0xCBAC1FEDu
#define KT_LCG_MASK   0x3f3f3f3fu
#define KT_IQ3_FACTOR 1.01f

typedef struct {
    uint8_t scales[4];
    uint8_t ql[64];
    uint8_t qh[32];
} kt_block_iq3;

typedef struct {
    uint32_t qs[32];
} kt_block_iq4;

#ifdef __cplusplus
static_assert(sizeof(kt_block_iq3) == 100, "kt_block_iq3 must be 100 bytes");
static_assert(sizeof(kt_block_iq4) == 128, "kt_block_iq4 must be 128 bytes");
#else
typedef char kt_static_assert_iq3_size[(sizeof(kt_block_iq3) == 100) ? 1 : -1];
typedef char kt_static_assert_iq4_size[(sizeof(kt_block_iq4) == 128) ? 1 : -1];
#endif

KT_FN int kt_is_trellis(int ty) {
    return ty == KT_IQ3 || ty == KT_IQ4;
}

KT_FN size_t kt_block_bytes(int ty) {
    return ty == KT_IQ3 ? (size_t)sizeof(kt_block_iq3)
         : ty == KT_IQ4 ? (size_t)sizeof(kt_block_iq4)
                        : (size_t)0;
}

KT_FN size_t kt_row_bytes(int ty, size_t ncols) {
    return kt_is_trellis(ty) ? (size_t)4 + (ncols / KT_QK) * kt_block_bytes(ty) : (size_t)0;
}

KT_FN uint16_t kt_ld16(const uint8_t * p) {
    uint16_t v;
    memcpy(&v, p, 2);
    return v;
}

KT_FN uint32_t kt_ld32(const uint8_t * p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

KT_FN float kt_ldf32(const uint8_t * p) {
    float v;
    memcpy(&v, p, 4);
    return v;
}

/* Exact IEEE binary16 -> binary32 without relying on native _Float16 / half conversion instructions. */
KT_FN float kt_fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e    = (uint32_t)(h >> 10) & 31u;
    uint32_t m    = (uint32_t)(h & 1023u);
    uint32_t u;
    if (e == 31u) {
        u = sign | 0x7f800000u | (m << 13);
    } else if (e != 0u) {
        u = sign | ((e + 112u) << 23) | (m << 13);
    } else if (m == 0u) {
        u = sign;
    } else {
        uint32_t exp = 113u;
        while ((m & 1024u) == 0u) {
            m <<= 1;
            --exp;
        }
        u = sign | (exp << 23) | ((m & 1023u) << 13);
    }
    float f;
    memcpy(&f, &u, 4);
    return f;
}

KT_FN int kt_iq3_scale(const uint8_t * blk, int ib32) {
    return (int)((blk[ib32 & 3] >> (4 * (ib32 >> 2))) & 0xfu);
}

KT_FN int kt_iq4_scale(const uint8_t * blk, int ib32) {
    uint32_t shw = kt_ld32(blk + 4 * ib32);
    return (int)((shw & 0xffu) >> 1) - 64;
}

KT_FN int kt_sub_scale(int ty, const uint8_t * blk, int ib32) {
    return ty == KT_IQ3 ? kt_iq3_scale(blk, ib32) : kt_iq4_scale(blk, ib32);
}

KT_FN void kt_iq3_unpack32(const uint8_t * blk, int ib32, int8_t * out) {
    const uint8_t * ql = blk + 4 + 8 * ib32;
    const uint8_t * qh = blk + 68;
    for (int j = 0; j < 4; ++j) {
        uint32_t val = (uint32_t)kt_ld16(ql + 2 * j) + 4096u;
        for (int s = 0; s < 8; ++s) {
            val *= KT_LCG_A;
            uint32_t m = val & KT_LCG_MASK;
            int bsum = (int)((m & 0xffu) + ((m >> 8) & 0xffu) + ((m >> 16) & 0xffu) + (m >> 24)) - 126;
            int mag  = bsum < 0 ? -bsum : bsum;
            int neg  = (qh[8 * j + s] >> ib32) & 1;
            out[8 * j + s] = (int8_t)(neg ? -mag : mag);
        }
    }
}

KT_FN void kt_iq4_unpack32(const uint8_t * blk, int ib32, int8_t * out) {
    uint32_t shw        = kt_ld32(blk + 4 * ib32);
    uint32_t idx0       = ((shw & 1u) << 15) + 4096u;
    const uint8_t * ql  = blk + 32 + 8 * ib32;
    const uint8_t * qh  = blk + 96 + 8 * (ib32 & 3);
    int shift1          = 8 - 4 * (ib32 >> 2);
    for (int j = 0; j < 8; ++j) {
        uint32_t val = (uint32_t)ql[j]
                     + (((uint32_t)qh[j] << shift1) & 0xf00u)
                     + (((shw >> (8 + 3 * j)) & 7u) << 12)
                     + idx0;
        for (int k = 0; k < 4; ++k) {
            val *= KT_LCG_A;
            uint32_t m = val & KT_LCG_MASK;
            out[4 * j + k] = (int8_t)((int)((m & 0xffu) + ((m >> 8) & 0xffu) + ((m >> 16) & 0xffu) + (m >> 24)) - 126);
        }
    }
}

KT_FN void kt_unpack32(int ty, const uint8_t * blk, int ib32, int8_t * out) {
    if (ty == KT_IQ3) {
        kt_iq3_unpack32(blk, ib32, out);
    } else {
        kt_iq4_unpack32(blk, ib32, out);
    }
}

/* Exact 32-weight scaled int32 dot product: sumi * ls (IQ3_KT) or sumi * (ls - 64) (IQ4_KT). */
KT_FN int32_t kt_dot32_scaled(int ty, const uint8_t * blk, int ib32, const int8_t * q8) {
    int8_t w[KT_SUB];
    kt_unpack32(ty, blk, ib32, w);
    int32_t sumi = 0;
    for (int i = 0; i < KT_SUB; ++i) {
        sumi += (int32_t)w[i] * (int32_t)q8[i];
    }
    return sumi * (int32_t)kt_sub_scale(ty, blk, ib32);
}

/* Reference float dequantization matching ik_llama.cpp's dequantize_row_iq{3,4}_kt for ncols % 256 == 0. */
KT_FN void kt_dequant_row_ref(int ty, const uint8_t * row, size_t ncols, float * dst) {
    const float row_d   = kt_ldf32(row);
    const float d       = (ty == KT_IQ3) ? (row_d * KT_IQ3_FACTOR) : row_d;
    const size_t bbytes = kt_block_bytes(ty);
    const size_t nb     = ncols / KT_QK;
    const uint8_t * blk = row + 4;
    int8_t w[KT_SUB];
    for (size_t kb = 0; kb < nb; ++kb, blk += bbytes) {
        for (int ib32 = 0; ib32 < KT_NSUB; ++ib32) {
            const float dl = d * (float)kt_sub_scale(ty, blk, ib32);
            kt_unpack32(ty, blk, ib32, w);
            float * out = dst + kb * KT_QK + (size_t)ib32 * KT_SUB;
            for (int i = 0; i < KT_SUB; ++i) {
                out[i] = dl * (float)w[i];
            }
        }
    }
}

/* Deterministic Pass A/B integrity hash over row scale bits, sub-block integer scales, and decoded int8 weights. */
KT_FN uint64_t kt_fnv1a64_row(int ty, const uint8_t * row, size_t ncols) {
    uint64_t h          = 14695981039346656037ULL;
    const uint64_t p    = 1099511628211ULL;
    const size_t bbytes = kt_block_bytes(ty);
    const size_t nb     = ncols / KT_QK;
    const uint8_t * blk = row + 4;
    int8_t w[KT_SUB];
    h = (h ^ (uint64_t)(uint8_t)ty) * p;
    for (int i = 0; i < 4; ++i) {
        h = (h ^ (uint64_t)row[i]) * p;
    }
    for (size_t kb = 0; kb < nb; ++kb, blk += bbytes) {
        for (int ib32 = 0; ib32 < KT_NSUB; ++ib32) {
            h = (h ^ (uint64_t)(uint8_t)kt_sub_scale(ty, blk, ib32)) * p;
            kt_unpack32(ty, blk, ib32, w);
            for (int i = 0; i < KT_SUB; ++i) {
                h = (h ^ (uint64_t)(uint8_t)w[i]) * p;
            }
        }
    }
    return h;
}

/* 768 KiB L2 codebook expanded once at startup from the 16-bit trellis seed space (0..65535). */
typedef struct kt_trellis_lut {
    uint64_t iq3_mag[65536]; /* 512 KiB: 8 unsigned magnitudes mag[0..7] in 0..126 per 16-bit seed */
    uint32_t iq4_s8[65536];  /* 256 KiB: 4 signed int8 weights w[0..3] in -126..126 per 16-bit seed */
} kt_trellis_lut;

/* Carry-free 4-byte SWAR sign application for IQ3_KT magnitudes (0..126 -> zero stays +0 even when sbit=1). */
KT_FN uint32_t kt_iq3_sign4_swar(uint32_t mag4, uint32_t qh4, int ib32) {
    uint32_t sbits   = (qh4 >> ib32) & 0x01010101u;
    uint32_t has_val = ((mag4 + 0x7f7f7f7fu) >> 7) & 0x01010101u;
    uint32_t neg     = sbits & has_val;
    uint32_t mask    = neg * 0xffu;
    return (mag4 ^ mask) + neg;
}

/* Exact 16-bit seed index (0..65535) for 4-weight tuple j (0..7) in IQ4_KT sub-block ib32. */
KT_FN uint16_t kt_iq4_seed16(uint32_t shw, uint8_t ql_j, uint8_t qh_j, int shift1, int j) {
    return (uint16_t)((uint32_t)ql_j
        | (((uint32_t)qh_j << shift1) & 0xf00u)
        | (((shw >> (8 + 3 * j)) & 7u) << 12)
        | ((shw & 1u) << 15));
}

KT_FN void kt_trellis_lut_init_arrays(uint64_t * iq3_mag, uint32_t * iq4_s8) {
    for (uint32_t u = 0; u < 65536u; ++u) {
        uint32_t val3   = u + 4096u;
        uint64_t iq3_p  = 0;
        for (int s = 0; s < 8; ++s) {
            val3 *= KT_LCG_A;
            uint32_t m = val3 & KT_LCG_MASK;
            int bsum   = (int)((m & 0xffu) + ((m >> 8) & 0xffu) + ((m >> 16) & 0xffu) + (m >> 24)) - 126;
            int mag    = bsum < 0 ? -bsum : bsum;
            iq3_p     |= (uint64_t)(uint8_t)mag << (8 * s);
        }
        iq3_mag[u] = iq3_p;

        uint32_t val4  = u + 4096u;
        uint32_t iq4_p = 0;
        for (int k = 0; k < 4; ++k) {
            val4 *= KT_LCG_A;
            uint32_t m = val4 & KT_LCG_MASK;
            int8_t w   = (int8_t)((int)((m & 0xffu) + ((m >> 8) & 0xffu) + ((m >> 16) & 0xffu) + (m >> 24)) - 126);
            iq4_p     |= (uint32_t)(uint8_t)w << (8 * k);
        }
        iq4_s8[u] = iq4_p;
    }
}

KT_FN void kt_trellis_lut_init(kt_trellis_lut * lut) {
    kt_trellis_lut_init_arrays(lut->iq3_mag, lut->iq4_s8);
}

KT_FN void kt_iq3_unpack32_lut_arrays(const uint64_t * iq3_mag, const uint8_t * blk, int ib32, int8_t * out) {
    const uint8_t * ql = blk + 4 + 8 * ib32;
    const uint8_t * qh = blk + 68;
    for (int j = 0; j < 4; ++j) {
        uint64_t p = iq3_mag[kt_ld16(ql + 2 * j)];
        for (int s = 0; s < 8; ++s) {
            int mag = (int)(uint8_t)(p >> (8 * s));
            int neg = (qh[8 * j + s] >> ib32) & 1;
            out[8 * j + s] = (int8_t)(neg ? -mag : mag);
        }
    }
}

KT_FN void kt_iq4_unpack32_lut_arrays(const uint32_t * iq4_s8, const uint8_t * blk, int ib32, int8_t * out) {
    uint32_t shw        = kt_ld32(blk + 4 * ib32);
    const uint8_t * ql  = blk + 32 + 8 * ib32;
    const uint8_t * qh  = blk + 96 + 8 * (ib32 & 3);
    int shift1          = 8 - 4 * (ib32 >> 2);
    for (int j = 0; j < 8; ++j) {
        uint32_t p = iq4_s8[kt_iq4_seed16(shw, ql[j], qh[j], shift1, j)];
        for (int k = 0; k < 4; ++k) {
            out[4 * j + k] = (int8_t)(uint8_t)(p >> (8 * k));
        }
    }
}

KT_FN void kt_unpack32_lut_arrays(
        const uint64_t * iq3_mag, const uint32_t * iq4_s8,
        int ty, const uint8_t * blk, int ib32, int8_t * out) {
    if (ty == KT_IQ3) {
        kt_iq3_unpack32_lut_arrays(iq3_mag, blk, ib32, out);
    } else {
        kt_iq4_unpack32_lut_arrays(iq4_s8, blk, ib32, out);
    }
}

KT_FN int32_t kt_dot32_scaled_lut_arrays(
        const uint64_t * iq3_mag, const uint32_t * iq4_s8,
        int ty, const uint8_t * blk, int ib32, const int8_t * q8) {
    int8_t w[KT_SUB];
    kt_unpack32_lut_arrays(iq3_mag, iq4_s8, ty, blk, ib32, w);
    int32_t sumi = 0;
    for (int i = 0; i < KT_SUB; ++i) {
        sumi += (int32_t)w[i] * (int32_t)q8[i];
    }
    return sumi * (int32_t)kt_sub_scale(ty, blk, ib32);
}

KT_FN void kt_dequant_row_lut_arrays(
        const uint64_t * iq3_mag, const uint32_t * iq4_s8,
        int ty, const uint8_t * row, size_t ncols, float * dst) {
    const float row_d   = kt_ldf32(row);
    const float d       = (ty == KT_IQ3) ? (row_d * KT_IQ3_FACTOR) : row_d;
    const size_t bbytes = kt_block_bytes(ty);
    const size_t nb     = ncols / KT_QK;
    const uint8_t * blk = row + 4;
    int8_t w[KT_SUB];
    for (size_t kb = 0; kb < nb; ++kb, blk += bbytes) {
        for (int ib32 = 0; ib32 < KT_NSUB; ++ib32) {
            const float dl = d * (float)kt_sub_scale(ty, blk, ib32);
            kt_unpack32_lut_arrays(iq3_mag, iq4_s8, ty, blk, ib32, w);
            float * out = dst + kb * KT_QK + (size_t)ib32 * KT_SUB;
            for (int i = 0; i < KT_SUB; ++i) {
                out[i] = dl * (float)w[i];
            }
        }
    }
}

KT_FN uint64_t kt_fnv1a64_row_lut_arrays(
        const uint64_t * iq3_mag, const uint32_t * iq4_s8,
        int ty, const uint8_t * row, size_t ncols) {
    uint64_t h          = 14695981039346656037ULL;
    const uint64_t p    = 1099511628211ULL;
    const size_t bbytes = kt_block_bytes(ty);
    const size_t nb     = ncols / KT_QK;
    const uint8_t * blk = row + 4;
    int8_t w[KT_SUB];
    h = (h ^ (uint64_t)(uint8_t)ty) * p;
    for (int i = 0; i < 4; ++i) {
        h = (h ^ (uint64_t)row[i]) * p;
    }
    for (size_t kb = 0; kb < nb; ++kb, blk += bbytes) {
        for (int ib32 = 0; ib32 < KT_NSUB; ++ib32) {
            h = (h ^ (uint64_t)(uint8_t)kt_sub_scale(ty, blk, ib32)) * p;
            kt_unpack32_lut_arrays(iq3_mag, iq4_s8, ty, blk, ib32, w);
            for (int i = 0; i < KT_SUB; ++i) {
                h = (h ^ (uint64_t)(uint8_t)w[i]) * p;
            }
        }
    }
    return h;
}

KT_FN void kt_unpack32_lut(const kt_trellis_lut * lut, int ty, const uint8_t * blk, int ib32, int8_t * out) {
    kt_unpack32_lut_arrays(lut->iq3_mag, lut->iq4_s8, ty, blk, ib32, out);
}

KT_FN int32_t kt_dot32_scaled_lut(const kt_trellis_lut * lut, int ty, const uint8_t * blk, int ib32, const int8_t * q8) {
    return kt_dot32_scaled_lut_arrays(lut->iq3_mag, lut->iq4_s8, ty, blk, ib32, q8);
}

KT_FN void kt_dequant_row_lut(const kt_trellis_lut * lut, int ty, const uint8_t * row, size_t ncols, float * dst) {
    kt_dequant_row_lut_arrays(lut->iq3_mag, lut->iq4_s8, ty, row, ncols, dst);
}

KT_FN uint64_t kt_fnv1a64_row_lut(const kt_trellis_lut * lut, int ty, const uint8_t * row, size_t ncols) {
    return kt_fnv1a64_row_lut_arrays(lut->iq3_mag, lut->iq4_s8, ty, row, ncols);
}

#endif
