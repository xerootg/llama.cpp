#include "arg.h"
#include "common.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "llama.h"
#include "../ggml/src/ggml-kt-trellis.h"
#include "../ggml/src/ggml-quants.h"
#include "../src/llama-moe-cache.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#endif

#if defined(__linux__)
#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/wait.h>
#endif

static void set_env_var(const char * k, const char * v) {
#ifdef _WIN32
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}

static void unset_env_var(const char * k) {
#ifdef _WIN32
    _putenv_s(k, "");
#else
    unsetenv(k);
#endif
}

static uint32_t f32_bits(float x) {
    uint32_t u = 0;
    memcpy(&u, &x, 4);
    return u;
}

static float bits_f32(uint32_t u) {
    float x = 0.0f;
    memcpy(&x, &u, 4);
    return x;
}

static void put_u16_le(uint8_t * p, uint16_t v) { memcpy(p, &v, 2); }
static void put_u32_le(uint8_t * p, uint32_t v) { memcpy(p, &v, 4); }
static void put_u64_le(uint8_t * p, uint64_t v) { memcpy(p, &v, 8); }
static void put_f32_le(uint8_t * p, float v)    { memcpy(p, &v, 4); }

static uint64_t align_up_u64(uint64_t v, uint64_t a) {
    return (v + a - 1) / a * a;
}

static std::vector<uint8_t> make_synthetic_kt_matrix(int wire_ty, int ncols, int nrows, uint32_t seed) {
    const size_t rb = kt_row_bytes(wire_ty, (size_t) ncols);
    std::vector<uint8_t> out((size_t) nrows * rb, 0);
    std::mt19937 rng(seed);
    for (int r = 0; r < nrows; ++r) {
        uint8_t * row = out.data() + (size_t) r * rb;
        const float row_d = 0.015625f * (float) (1 + (r % 5));
        put_f32_le(row, row_d);
        for (size_t i = 4; i < rb; ++i) {
            row[i] = (uint8_t) (rng() & 0xffu);
        }
    }
    return out;
}

// Mirror host float tree from kt_cuda_harness.cu for 0-byte-diff CUDA verification.
static inline float host_ftz_canon(float x) {
    const uint32_t u = f32_bits(x);
    const uint32_t a = u & 0x7fffffffu;
    if ((u & 0x7f800000u) == 0u) {
        return bits_f32(u & 0x80000000u);
    }
    if (a > 0x7f800000u) {
        return bits_f32(0x7fffffffu);
    }
    return x;
}

static inline float host_add(float a, float b) { return host_ftz_canon(host_ftz_canon(a) + host_ftz_canon(b)); }
static inline float host_mul(float a, float b) { return host_ftz_canon(host_ftz_canon(a) * host_ftz_canon(b)); }
static inline float host_fma(float a, float b, float c) {
    return host_ftz_canon(std::fmaf(host_ftz_canon(a), host_ftz_canon(b), host_ftz_canon(c)));
}
static inline float host_row_scale(int ty, const uint8_t * row) {
    const float d = kt_ldf32(row);
    return ty == KT_IQ3 ? host_mul(d, KT_IQ3_FACTOR) : host_ftz_canon(d);
}

struct HostQ8Sub {
    int8_t qs[32];
    float  d;
};

static std::vector<float> make_exact_q8_activations(int ncols, int nrows, uint32_t seed, std::vector<HostQ8Sub> & out_sub) {
    GGML_ASSERT(ncols % KT_QK == 0);
    const int nsub_row = ncols / 32;
    out_sub.resize((size_t) nrows * (size_t) nsub_row);
    std::vector<float> f32((size_t) nrows * (size_t) ncols, 0.0f);
    std::mt19937 rng(seed);
    for (int r = 0; r < nrows; ++r) {
        for (int s = 0; s < nsub_row; ++s) {
            const int exp2 = ((r * 3 + s) % 6) - 4;
            const float d = std::ldexp(1.0f, exp2);
            HostQ8Sub & q = out_sub[(size_t) r * nsub_row + s];
            q.d = d;
            for (int i = 0; i < 32; ++i) {
                int v = (i == 0) ? (((s & 1) ? -127 : 127)) : ((int) (rng() % 253) - 126);
                q.qs[i] = (int8_t) v;
                f32[((size_t) r * ncols) + (size_t) s * 32 + i] = (float) v * d;
            }
        }
    }
    return f32;
}

static float host_ref_mmvq(int ty, const uint8_t * row, int ncols, const HostQ8Sub * y, int nwarps) {
    const float rw       = host_row_scale(ty, row);
    const uint8_t * blks = row + 4;
    const size_t bb      = kt_block_bytes(ty);
    const int nb         = ncols / KT_QK;
    const int bpi        = 4 * nwarps;
    float lane[32]{};
    for (int l = 0; l < 32; ++l) {
        float acc = 0.0f;
        for (int w = 0; w < nwarps; ++w) {
            const int tid = 32 * w + l;
            float tmp = 0.0f;
            for (int kbx = tid / 8; kbx < nb; kbx += bpi) {
                const int j = tid & 7;
                const HostQ8Sub & yb = y[8 * kbx + j];
                const int32_t I = kt_dot32_scaled(ty, blks + (size_t) kbx * bb, j, yb.qs);
                tmp = host_fma(host_mul(rw, yb.d), (float) I, tmp);
            }
            acc = w == 0 ? tmp : host_add(acc, tmp);
        }
        lane[l] = acc;
    }
    for (int off = 16; off > 0; off >>= 1) {
        for (int l = 0; l < off; ++l) {
            lane[l] = host_add(lane[l], lane[l + off]);
        }
    }
    return lane[0];
}

struct HostMmqPlan {
    int n = 0;
    int k0[17]{};
    int k1[17]{};
};

static HostMmqPlan host_make_mmq_plan(int T, int nch, int z, int it, int col, int nrows, int bpn, int nsm) {
    static const int Js[11] = { 8, 16, 24, 32, 40, 48, 64, 80, 96, 112, 128 };
    int best = 8, nb = 0x7fffffff;
    for (int J : Js) {
        if (nb <= 1) break;
        const int n = (T + J - 1) / J;
        if (n < nb) { nb = n; best = J; }
    }
    HostMmqPlan P;
    const int64_t ntx    = (T + best - 1) / best;
    const int64_t ntr    = (nrows + 127) / 128;
    const int64_t ntiles = ntx * ntr * nch;
    const int64_t waves  = (ntiles + nsm - 1) / nsm;
    if (waves <= 0 || (100 * ntiles) / ((int64_t) nsm * waves) >= 90) {
        P.n = 1; P.k0[0] = 0; P.k1[0] = bpn;
        return P;
    }
    const int jt        = col / best;
    const int64_t total = ntiles * bpn;
    const int64_t ti    = ((int64_t) it * nch + z) * ntx + jt;
    const int64_t t0    = ti * bpn, t1 = t0 + bpn;
    auto kbc            = [&](int b) { return (int64_t) b * total / nsm; };
    int E               = 0;
    while (E + 1 < nsm && !(kbc(E) < t1 && kbc(E + 1) >= t1)) ++E;
    if (kbc(E) <= t0) { P.n = 1; P.k0[0] = 0; P.k1[0] = bpn; return P; }
    P.k0[0] = (int) (kbc(E) - t0);
    P.k1[0] = bpn;
    P.n = 1;
    int64_t stop = kbc(E);
    for (int b = E - 1; b >= 0; --b) {
        const int64_t k = kbc(b);
        if (k == stop) continue;
        if (P.n == 16) {
            P.k0[16] = 0; P.k1[16] = (int) (stop - t0); P.n = 17; break;
        }
        P.k0[P.n] = (int) ((k > t0 ? k : t0) - t0);
        P.k1[P.n] = (int) (stop - t0);
        P.n++;
        if (k <= t0) break;
        stop = k;
    }
    return P;
}

static float host_ref_mmq(int ty, const uint8_t * row, const HostQ8Sub * y, const HostMmqPlan & P) {
    auto piece = [&](int k0, int k1) {
        const float rw       = host_row_scale(ty, row);
        const uint8_t * blks = row + 4;
        const size_t bb      = kt_block_bytes(ty);
        float sum            = 0.0f;
        for (int kb = k0; kb < k1; ++kb) {
            for (int j = 0; j < 8; ++j) {
                const HostQ8Sub & yy = y[8 * kb + j];
                const int32_t I = kt_dot32_scaled(ty, blks + (size_t) kb * bb, j, yy.qs);
                sum = host_fma(host_mul(rw, yy.d), (float) I, sum);
            }
        }
        return sum;
    };
    const float head = piece(P.k0[0], P.k1[0]);
    if (P.n == 1) return head;
    float fix = 0.0f;
    for (int i = 1; i < P.n; ++i) fix = host_add(fix, piece(P.k0[i], P.k1[i]));
    return host_add(head, fix);
}

static int check_exact_bytes(const char * tag, const float * got, const float * ref, int n) {
    int diffs = 0;
    for (int i = 0; i < n; ++i) {
        const uint32_t a = f32_bits(got[i]);
        const uint32_t b = f32_bits(ref[i]);
        if (a != b) {
            if (diffs < 4) {
                fprintf(stderr, "  [%s] diff @%d: got=0x%08x (%.9g) vs ref=0x%08x (%.9g)\n",
                        tag, i, a, got[i], b, ref[i]);
            }
            diffs++;
        }
    }
    return diffs;
}

struct TempDirGuard {
    std::filesystem::path dir;
    TempDirGuard() {
        auto base = std::filesystem::temp_directory_path();
        for (int attempt = 0; attempt < 64; ++attempt) {
            auto cand = base / ("llama_kt_k3lnk_test_" + std::to_string(
#ifdef _WIN32
                attempt
#else
                (long) getpid() * 100 + attempt
#endif
            ));
            if (std::filesystem::create_directories(cand)) {
                dir = cand;
                return;
            }
        }
        GGML_ABORT("failed to create temp directory");
    }
    ~TempDirGuard() {
        if (!dir.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    }
};

static void test_type_traits_and_validation() {
    printf("[1/5] Checking type traits, row sizes, and row validation...\n");
    GGML_ASSERT(strcmp(ggml_type_name(GGML_TYPE_IQ3_KT), "iq3_kt") == 0);
    GGML_ASSERT(strcmp(ggml_type_name(GGML_TYPE_IQ4_KT), "iq4_kt") == 0);
    GGML_ASSERT(ggml_blck_size(GGML_TYPE_IQ3_KT) == 256);
    GGML_ASSERT(ggml_blck_size(GGML_TYPE_IQ4_KT) == 256);
    GGML_ASSERT(ggml_type_size(GGML_TYPE_IQ3_KT) == 100);
    GGML_ASSERT(ggml_type_size(GGML_TYPE_IQ4_KT) == 128);
    GGML_ASSERT(ggml_row_size(GGML_TYPE_IQ3_KT, 0) == 0);
    GGML_ASSERT(ggml_row_size(GGML_TYPE_IQ4_KT, 0) == 0);
    GGML_ASSERT(ggml_row_size(GGML_TYPE_IQ3_KT, 256) == 104);
    GGML_ASSERT(ggml_row_size(GGML_TYPE_IQ4_KT, 256) == 132);
    GGML_ASSERT(ggml_row_size(GGML_TYPE_IQ3_KT, 512) == 204);
    GGML_ASSERT(ggml_row_size(GGML_TYPE_IQ4_KT, 512) == 260);

    std::vector<uint8_t> r3 = make_synthetic_kt_matrix(KT_IQ3, 512, 1, 11);
    std::vector<uint8_t> r4 = make_synthetic_kt_matrix(KT_IQ4, 512, 1, 22);
    GGML_ASSERT(ggml_validate_row_data(GGML_TYPE_IQ3_KT, r3.data(), r3.size()));
    GGML_ASSERT(ggml_validate_row_data(GGML_TYPE_IQ4_KT, r4.data(), r4.size()));

    // Bad lengths
    GGML_ASSERT(!ggml_validate_row_data(GGML_TYPE_IQ3_KT, r3.data(), 0));
    GGML_ASSERT(!ggml_validate_row_data(GGML_TYPE_IQ3_KT, r3.data(), 4));
    GGML_ASSERT(!ggml_validate_row_data(GGML_TYPE_IQ3_KT, r3.data(), 100));
    GGML_ASSERT(!ggml_validate_row_data(GGML_TYPE_IQ3_KT, r3.data(), 105));
    GGML_ASSERT(!ggml_validate_row_data(GGML_TYPE_IQ4_KT, r4.data(), 128));
    GGML_ASSERT(!ggml_validate_row_data(GGML_TYPE_IQ4_KT, r4.data(), 133));

    // Non-finite row_d must fail validation
    std::vector<uint8_t> bad3 = r3;
    put_u32_le(bad3.data(), 0x7fc00000u); // NaN
    GGML_ASSERT(!ggml_validate_row_data(GGML_TYPE_IQ3_KT, bad3.data(), bad3.size()));
    put_u32_le(bad3.data(), 0x7f800000u); // +Inf
    GGML_ASSERT(!ggml_validate_row_data(GGML_TYPE_IQ3_KT, bad3.data(), bad3.size()));

    ggml_init_params gp = { 16 * ggml_tensor_overhead(), nullptr, true };
    ggml_context_ptr ctx(ggml_init(gp));
    ggml_tensor * t3 = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_IQ3_KT, 512, 7);
    ggml_tensor * t4 = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_IQ4_KT, 512, 5);
    GGML_ASSERT(t3->nb[1] == 204 && ggml_nbytes(t3) == 204 * 7);
    GGML_ASSERT(t4->nb[1] == 260 && ggml_nbytes(t4) == 260 * 5);
    GGML_ASSERT(ggml_is_contiguously_allocated(t3));
    ggml_tensor * t3_view = ggml_view_2d(ctx.get(), t3, 512, 3, t3->nb[1] * 2, 0);
    GGML_ASSERT(!ggml_is_contiguously_allocated(t3_view));

    // Non-KT quantized transposed views (ne[0] not a multiple of blck_size) must return false, not assert.
    ggml_tensor * q4 = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q4_0, 32, 7);
    GGML_ASSERT(ggml_is_contiguously_allocated(q4));
    ggml_tensor * q4_tr = ggml_transpose(ctx.get(), q4);
    GGML_ASSERT(q4_tr->ne[0] == 7 && !ggml_is_contiguously_allocated(q4_tr));

    // Exhaustively verify all 65,536 seeds in ggml_kt_trellis_get_lut() and SWAR sign helper against procedural ref.
    {
        const kt_trellis_lut * lut = ggml_kt_trellis_get_lut();
        GGML_ASSERT(lut != nullptr);
        uint8_t blk3[100] = { 0 };
        uint8_t blk4[128] = { 0 };
        int8_t ref3[KT_SUB] = { 0 };
        int8_t ref4[KT_SUB] = { 0 };
        int8_t got3[KT_SUB] = { 0 };
        int8_t got4[KT_SUB] = { 0 };
        for (uint32_t u = 0; u < 65536u; ++u) {
            put_u16_le(blk3 + 4, (uint16_t) u);
            blk3[68] = 0x55u;
            blk3[69] = 0xaau;
            blk3[70] = 0x0fu;
            blk3[71] = 0xf0u;
            blk3[72] = 0xffu;
            blk3[73] = 0x00u;
            blk3[74] = 0x33u;
            blk3[75] = 0xccu;
            kt_unpack32(KT_IQ3, blk3, 0, ref3);
            kt_unpack32_lut(lut, KT_IQ3, blk3, 0, got3);
            GGML_ASSERT(memcmp(got3, ref3, KT_SUB) == 0);

            const uint64_t mag8 = lut->iq3_mag[u];
            const uint32_t qh_lo = kt_ld32(blk3 + 68);
            const uint32_t qh_hi = kt_ld32(blk3 + 72);
            const uint32_t swar_lo = kt_iq3_sign4_swar((uint32_t) mag8, qh_lo, 0);
            const uint32_t swar_hi = kt_iq3_sign4_swar((uint32_t) (mag8 >> 32), qh_hi, 0);
            GGML_ASSERT(memcmp(&swar_lo, ref3, 4) == 0);
            GGML_ASSERT(memcmp(&swar_hi, ref3 + 4, 4) == 0);

            const uint32_t shw = ((u >> 15) & 1u) | (((u >> 12) & 7u) << 8);
            put_u32_le(blk4, shw);
            blk4[32] = (uint8_t) (u & 0xffu);
            blk4[96] = (uint8_t) ((u >> 8) & 0x0fu);
            kt_unpack32(KT_IQ4, blk4, 0, ref4);
            kt_unpack32_lut(lut, KT_IQ4, blk4, 0, got4);
            GGML_ASSERT(memcmp(got4, ref4, KT_SUB) == 0);
            GGML_ASSERT(memcmp(&lut->iq4_s8[u], ref4, 4) == 0);
        }
        static const uint8_t mags_edge[4] = { 0, 1, 63, 126 };
        uint32_t mag4_edge = 0;
        for (int b = 0; b < 4; ++b) {
            mag4_edge |= (uint32_t) mags_edge[b] << (8 * b);
        }
        for (int ib32 = 0; ib32 < KT_NSUB; ++ib32) {
            for (int m = 0; m < 16; ++m) {
                uint32_t qh4 = 0;
                uint8_t exp_b[4] = { 0 };
                for (int b = 0; b < 4; ++b) {
                    const int sbit = (m >> b) & 1;
                    qh4 |= (uint32_t) sbit << (8 * b + ib32);
                    const int v = (sbit && mags_edge[b] != 0) ? -(int) mags_edge[b] : (int) mags_edge[b];
                    exp_b[b] = (uint8_t) (int8_t) v;
                }
                const uint32_t got_swar = kt_iq3_sign4_swar(mag4_edge, qh4, ib32);
                GGML_ASSERT(memcmp(&got_swar, exp_b, 4) == 0);
            }
        }
    }
}

static void test_gguf_wire_roundtrip(const std::filesystem::path & dir) {
    printf("[2/5] Checking GGUF wire type 154/155 round-trip...\n");
    const std::string path = (dir / "roundtrip.gguf").string();

    std::vector<uint8_t> w3 = make_synthetic_kt_matrix(KT_IQ3, 512, 5, 101);
    std::vector<uint8_t> w4 = make_synthetic_kt_matrix(KT_IQ4, 512, 4, 202);

    {
        gguf_context_ptr g(gguf_init_empty());
        gguf_set_val_str(g.get(), "general.architecture", "llama");
        ggml_init_params gp = { 8 * ggml_tensor_overhead(), nullptr, true };
        ggml_context_ptr ctx(ggml_init(gp));
        ggml_tensor * t3 = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_IQ3_KT, 512, 5);
        ggml_tensor * t4 = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_IQ4_KT, 512, 4);
        ggml_set_name(t3, "t3.weight");
        ggml_set_name(t4, "t4.weight");
        t3->data = w3.data();
        t4->data = w4.data();
        gguf_add_tensor(g.get(), t3);
        gguf_add_tensor(g.get(), t4);
        GGML_ASSERT(gguf_write_to_file(g.get(), path.c_str(), false));
    }

    // Read raw header+tensorinfo bytes and verify wire IDs 154 and 155 are present on disk.
    {
        std::ifstream f(path, std::ios::binary);
        GGML_ASSERT(f.good());
        std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        auto find_wire_after = [&](const char * name, uint32_t expected_wire) {
            const size_t nlen = strlen(name);
            for (size_t i = 0; i + nlen + 4 <= bytes.size(); ++i) {
                if (memcmp(bytes.data() + i, name, nlen) == 0) {
                    // Format: str(u64 len, bytes), u32 n_dims, u64 ne[2], u32 wire_type, u64 offset
                    const size_t pos = i + nlen;
                    if (pos + 4 + 16 + 4 <= bytes.size()) {
                        uint32_t wt = 0;
                        memcpy(&wt, bytes.data() + pos + 4 + 16, 4);
                        if (wt == expected_wire) return true;
                    }
                }
            }
            return false;
        };
        GGML_ASSERT(find_wire_after("t3.weight", 154));
        GGML_ASSERT(find_wire_after("t4.weight", 155));
    }

    {
        ggml_context * raw_ctx = nullptr;
        gguf_context_ptr g(gguf_init_from_file(path.c_str(), {false, &raw_ctx}));
        GGML_ASSERT(g != nullptr && raw_ctx != nullptr);
        ggml_context_ptr ctx(raw_ctx);

        ggml_tensor * t3 = ggml_get_tensor(ctx.get(), "t3.weight");
        ggml_tensor * t4 = ggml_get_tensor(ctx.get(), "t4.weight");
        GGML_ASSERT(t3 != nullptr && t4 != nullptr);
        GGML_ASSERT(t3->type == GGML_TYPE_IQ3_KT && t4->type == GGML_TYPE_IQ4_KT);
        GGML_ASSERT(t3->nb[1] == 204 && ggml_nbytes(t3) == w3.size());
        GGML_ASSERT(t4->nb[1] == 260 && ggml_nbytes(t4) == w4.size());
        GGML_ASSERT(memcmp(t3->data, w3.data(), w3.size()) == 0);
        GGML_ASSERT(memcmp(t4->data, w4.data(), w4.size()) == 0);
    }

    if constexpr (sizeof(size_t) >= 8) {
        auto write_raw_dims_gguf = [](const std::string & out_path, uint32_t wire_type, std::initializer_list<uint64_t> dims) {
            std::vector<uint8_t> raw;
            auto push_bytes = [&](const void * p, size_t n) {
                const auto * b = (const uint8_t *) p;
                raw.insert(raw.end(), b, b + n);
            };
            auto push_u32 = [&](uint32_t v) { uint8_t b[4]; put_u32_le(b, v); push_bytes(b, 4); };
            auto push_u64 = [&](uint64_t v) { uint8_t b[8]; put_u64_le(b, v); push_bytes(b, 8); };
            push_bytes("GGUF", 4);
            push_u32(3); // version
            push_u64(1); // n_tensors
            push_u64(0); // n_kv
            push_u64(8); // name len
            push_bytes("bad.tens", 8);
            push_u32((uint32_t) dims.size()); // n_dims
            for (uint64_t d : dims) {
                push_u64(d);
            }
            push_u32(wire_type);
            push_u64(0); // offset
            while (raw.size() % 32 != 0) {
                raw.push_back(0);
            }
            std::ofstream f(out_path, std::ios::binary | std::ios::trunc);
            GGML_ASSERT(f.good());
            f.write((const char *) raw.data(), (std::streamsize) raw.size());
            GGML_ASSERT(f.good());
        };
        auto write_raw_1tensor_gguf = [&](const std::string & out_path, uint32_t wire_type, uint64_t ne0, uint64_t ne1) {
            write_raw_dims_gguf(out_path, wire_type, {ne0, ne1});
        };

        // Row size overflow check must reject > SIZE_MAX rows before any size_t multiplication can wrap.
        const std::string ovf_f32 = (dir / "overflow_f32.gguf").string();
        write_raw_1tensor_gguf(ovf_f32, 0 /* GGML_TYPE_F32 */, (1ULL << 62), 1);
        gguf_context_ptr g_ovf(gguf_init_from_file(ovf_f32.c_str(), {true, nullptr}));
        GGML_ASSERT(g_ovf == nullptr);

        // Q4_K (type_size=144, blck_size=256) with ne[0]=2^60 previously wrapped 144*2^60 to 0 in ggml_row_size.
        const std::string nowrap_q4k = (dir / "nowrap_q4k.gguf").string();
        write_raw_1tensor_gguf(nowrap_q4k, 12 /* GGML_TYPE_Q4_K */, (1ULL << 60), 2);
        gguf_context_ptr g_q4k(gguf_init_from_file(nowrap_q4k.c_str(), {true, nullptr}));
        GGML_ASSERT(g_q4k != nullptr);
        GGML_ASSERT(gguf_get_tensor_size(g_q4k.get(), 0) == (size_t) 2 * (((size_t) 1 << 60) / 256) * 144);

        // IQ3_KT (wire=154, type_size=100, blck_size=256, row_meta=4) with ne[0]=2^62 previously wrapped 100*2^62 to 0.
        const std::string nowrap_iq3 = (dir / "nowrap_iq3_kt.gguf").string();
        write_raw_1tensor_gguf(nowrap_iq3, 154 /* GGML_GGUF_TYPE_IQ3_KT */, (1ULL << 62), 1);
        gguf_context_ptr g_iq3(gguf_init_from_file(nowrap_iq3.c_str(), {true, nullptr}));
        GGML_ASSERT(g_iq3 != nullptr);
        GGML_ASSERT(gguf_get_tensor_size(g_iq3.get(), 0) == (size_t) 4 + (((size_t) 1 << 62) / 256) * 100);

        // Zero-width 4D shape (0, 2^32, 2^32, 0) must not invoke signed int64 overflow in ggml_nrows.
        const std::pair<const char *, uint32_t> zero_cases[] = {
            { "zero_width_iq3_kt.gguf", 154 /* GGML_GGUF_TYPE_IQ3_KT */ },
            { "zero_width_f32.gguf",      0 /* GGML_TYPE_F32 */ },
        };
        for (const auto & zc : zero_cases) {
            const std::string zpath = (dir / zc.first).string();
            write_raw_dims_gguf(zpath, zc.second, {0ULL, (1ULL << 32), (1ULL << 32), 0ULL});
            ggml_context * zctx_raw = nullptr;
            gguf_context_ptr gz(gguf_init_from_file(zpath.c_str(), {true, &zctx_raw}));
            ggml_context_ptr zctx(zctx_raw);
            GGML_ASSERT(gz != nullptr && zctx != nullptr);
            GGML_ASSERT(gguf_get_tensor_size(gz.get(), 0) == 0);
            ggml_tensor * zt = ggml_get_tensor(zctx.get(), "bad.tens");
            GGML_ASSERT(zt != nullptr);
            GGML_ASSERT(ggml_is_contiguously_allocated(zt));
        }
    }
}

static std::vector<float> make_exact_q8k_activations(int ncols, int nrows, uint32_t seed) {
    GGML_ASSERT(ncols % KT_QK == 0);
    const int nsb_row = ncols / KT_QK;
    std::vector<float> f32((size_t) nrows * (size_t) ncols, 0.0f);
    std::mt19937 rng(seed);
    for (int r = 0; r < nrows; ++r) {
        for (int sb = 0; sb < nsb_row; ++sb) {
            const int exp2 = ((r * 3 + sb) % 5) - 3;
            const float d = std::ldexp(1.0f, exp2);
            for (int i = 0; i < KT_QK; ++i) {
                const int v = (i == 0) ? ((sb & 1) ? -127 : 127) : ((int) (rng() % 253) - 126);
                f32[(size_t) r * ncols + (size_t) sb * KT_QK + i] = (float) v * d;
            }
        }
    }
    return f32;
}

static void run_cpu_op_check(ggml_backend_t cpu, ggml_type gtype, int wire_ty) {
    const int ncols = 512;
    const int nrows = 32;
    const int n_exp = 4;
    const int ncols_y = 2;

    const std::vector<uint8_t> w_all = make_synthetic_kt_matrix(wire_ty, ncols, nrows * n_exp, 300 + wire_ty);
    const std::vector<float> y_f32 = make_exact_q8k_activations(ncols, ncols_y * n_exp, 400 + wire_ty);

    ggml_init_params gp = { 32 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context_ptr ctx(ggml_init(gp));

    ggml_tensor * w2d  = ggml_new_tensor_2d(ctx.get(), gtype, ncols, nrows);
    ggml_tensor * y2d  = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, ncols, ncols_y);
    ggml_tensor * mm   = ggml_mul_mat(ctx.get(), w2d, y2d);

    ggml_tensor * w3d  = ggml_new_tensor_3d(ctx.get(), gtype, ncols, nrows, n_exp);
    ggml_tensor * ym3  = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, ncols, 1, 2);
    ggml_tensor * ids  = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 2, 2);
    ggml_tensor * mmid = ggml_mul_mat_id(ctx.get(), w3d, ym3, ids);

    ggml_tensor * rows_i = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 3);
    ggml_tensor * gr     = ggml_get_rows(ctx.get(), w2d, rows_i);

    ggml_tensor * dst_same = ggml_new_tensor_2d(ctx.get(), gtype, ncols, nrows);
    ggml_tensor * cpy_same = ggml_cpy(ctx.get(), w2d, dst_same);

    ggml_tensor * cpy_f32_dst = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, ncols, nrows);
    ggml_tensor * cpy_f32     = ggml_cpy(ctx.get(), w2d, cpy_f32_dst);

    ggml_tensor * w_sub_view  = ggml_view_2d(ctx.get(), w2d, ncols, nrows / 2, w2d->nb[1] * 2, 0);
    ggml_tensor * dup_view    = ggml_dup(ctx.get(), w_sub_view);

    ggml_tensor * op_src1 = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 3, nrows);
    ggml_tensor * outp    = ggml_out_prod(ctx.get(), w2d, op_src1);

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), cpu));
    GGML_ASSERT(buf != nullptr);

    const size_t mat_bytes = kt_row_bytes(wire_ty, ncols) * (size_t) nrows;
    ggml_backend_tensor_set(w2d, w_all.data(), 0, mat_bytes);
    ggml_backend_tensor_set(w3d, w_all.data(), 0, w_all.size());
    ggml_backend_tensor_set(y2d, y_f32.data(), 0, (size_t) ncols * ncols_y * sizeof(float));
    ggml_backend_tensor_set(ym3, y_f32.data(), 0, (size_t) ncols * 2 * sizeof(float));

    const int32_t ids_vals[4] = { 2, 0, 1, 3 };
    ggml_backend_tensor_set(ids, ids_vals, 0, sizeof(ids_vals));
    const int32_t r_vals[3] = { 3, 0, 17 };
    ggml_backend_tensor_set(rows_i, r_vals, 0, sizeof(r_vals));

    std::vector<float> op1_vals((size_t) 3 * nrows);
    for (size_t i = 0; i < op1_vals.size(); ++i) op1_vals[i] = 0.03125f * (float) ((int) (i % 7) - 3);
    ggml_backend_tensor_set(op_src1, op1_vals.data(), 0, op1_vals.size() * sizeof(float));

    ggml_cgraph * gf = ggml_new_graph_custom(ctx.get(), 1024, false);
    ggml_build_forward_expand(gf, mm);
    ggml_build_forward_expand(gf, mmid);
    ggml_build_forward_expand(gf, gr);
    ggml_build_forward_expand(gf, cpy_same);
    ggml_build_forward_expand(gf, cpy_f32);
    ggml_build_forward_expand(gf, dup_view);
    ggml_build_forward_expand(gf, outp);
    GGML_ASSERT(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);

    const size_t rb = kt_row_bytes(wire_ty, ncols);
    std::vector<float> deq((size_t) nrows * ncols);
    for (int r = 0; r < nrows; ++r) {
        kt_dequant_row_ref(wire_ty, w_all.data() + (size_t) r * rb, (size_t) ncols, deq.data() + (size_t) r * ncols);
    }

    // 1. Check MUL_MAT
    std::vector<float> got_mm((size_t) nrows * ncols_y);
    ggml_backend_tensor_get(mm, got_mm.data(), 0, got_mm.size() * sizeof(float));
    for (int c = 0; c < ncols_y; ++c) {
        for (int r = 0; r < nrows; ++r) {
            double ref = 0.0;
            for (int k = 0; k < ncols; ++k) ref += (double) deq[(size_t) r * ncols + k] * (double) y_f32[(size_t) c * ncols + k];
            GGML_ASSERT(std::fabs((double) got_mm[(size_t) c * nrows + r] - ref) <= 1e-4 * std::max(1.0, std::fabs(ref)));
        }
    }

    // 2. Check MUL_MAT_ID
    std::vector<float> got_id((size_t) nrows * 4);
    ggml_backend_tensor_get(mmid, got_id.data(), 0, got_id.size() * sizeof(float));
    std::vector<float> exp_deq(ncols);
    for (int tok = 0; tok < 2; ++tok) {
        for (int sl = 0; sl < 2; ++sl) {
            const int ex = ids_vals[tok * 2 + sl];
            for (int r = 0; r < nrows; ++r) {
                const uint8_t * erow = w_all.data() + ((size_t) ex * nrows + r) * rb;
                kt_dequant_row_ref(wire_ty, erow, ncols, exp_deq.data());
                double ref = 0.0;
                for (int k = 0; k < ncols; ++k) ref += (double) exp_deq[k] * (double) y_f32[(size_t) tok * ncols + k];
                const float g = got_id[(size_t) (tok * 2 + sl) * nrows + r];
                GGML_ASSERT(std::fabs((double) g - ref) <= 1e-4 * std::max(1.0, std::fabs(ref)));
            }
        }
    }

    // 3. Check GET_ROWS
    std::vector<float> got_gr((size_t) 3 * ncols);
    ggml_backend_tensor_get(gr, got_gr.data(), 0, got_gr.size() * sizeof(float));
    for (int i = 0; i < 3; ++i) {
        GGML_ASSERT(check_exact_bytes("cpu_get_rows", got_gr.data() + (size_t) i * ncols, deq.data() + (size_t) r_vals[i] * ncols, ncols) == 0);
    }

    // 4. Check CPY same-type & F32 + strided DUP
    std::vector<uint8_t> got_same(mat_bytes);
    ggml_backend_tensor_get(dst_same, got_same.data(), 0, mat_bytes);
    GGML_ASSERT(memcmp(got_same.data(), w_all.data(), mat_bytes) == 0);

    std::vector<float> got_cf32((size_t) nrows * ncols);
    ggml_backend_tensor_get(cpy_f32_dst, got_cf32.data(), 0, got_cf32.size() * sizeof(float));
    GGML_ASSERT(check_exact_bytes("cpu_cpy_f32", got_cf32.data(), deq.data(), nrows * ncols) == 0);

    std::vector<uint8_t> got_view((size_t) (nrows / 2) * rb);
    ggml_backend_tensor_get(dup_view, got_view.data(), 0, got_view.size());
    for (int r = 0; r < nrows / 2; ++r) {
        GGML_ASSERT(memcmp(got_view.data() + (size_t) r * rb, w_all.data() + (size_t) (2 * r) * rb, rb) == 0);
    }

    // 5. Check OUT_PROD
    std::vector<float> got_op((size_t) 3 * ncols);
    ggml_backend_tensor_get(outp, got_op.data(), 0, got_op.size() * sizeof(float));
    for (int c = 0; c < 3; ++c) {
        for (int k = 0; k < ncols; ++k) {
            double ref = 0.0;
            for (int r = 0; r < nrows; ++r) ref += (double) deq[(size_t) r * ncols + k] * (double) op1_vals[(size_t) r * 3 + c];
            GGML_ASSERT(std::fabs((double) got_op[(size_t) c * ncols + k] - ref) <= 1e-4 * std::max(1.0, std::fabs(ref)));
        }
    }

    // 6. Check CPU supports_op allowlist rejects unsupported KT ops (e.g. ADD/add_cast, dim-0 CONCAT)
    {
        ggml_init_params gp_cap = { 16 * ggml_tensor_overhead(), nullptr, true };
        ggml_context_ptr ctx_cap(ggml_init(gp_cap));
        ggml_tensor * kw      = ggml_new_tensor_2d(ctx_cap.get(), gtype, ncols, 4);
        ggml_tensor * rhs_f32 = ggml_new_tensor_2d(ctx_cap.get(), GGML_TYPE_F32, ncols, 4);
        ggml_tensor * dst_q8  = ggml_new_tensor_2d(ctx_cap.get(), GGML_TYPE_Q8_0, ncols, 4);
        ggml_tensor * add_f32 = ggml_add_cast(ctx_cap.get(), kw, rhs_f32, GGML_TYPE_F32);
        ggml_tensor * cpy_q8  = ggml_cpy(ctx_cap.get(), kw, dst_q8);
        ggml_tensor * cat_d0  = ggml_concat(ctx_cap.get(), kw, kw, 0);
        ggml_tensor * cat_d1  = ggml_concat(ctx_cap.get(), kw, kw, 1);

        ggml_backend_dev_t cpu_dev = ggml_backend_get_device(cpu);
        GGML_ASSERT(!ggml_backend_dev_supports_op(cpu_dev, add_f32));
        GGML_ASSERT(!ggml_backend_dev_supports_op(cpu_dev, cpy_q8));
        GGML_ASSERT(!ggml_backend_dev_supports_op(cpu_dev, cat_d0));
        GGML_ASSERT( ggml_backend_dev_supports_op(cpu_dev, cat_d1));
        GGML_ASSERT( ggml_backend_dev_supports_op(cpu_dev, dup_view));
        GGML_ASSERT( ggml_backend_dev_supports_op(cpu_dev, cpy_f32));
    }
}

static void test_cpu_ops() {
    printf("[3/5] Checking CPU SIMD/portable vector dot, GET_ROWS, CPY/DUP, OUT_PROD...\n");
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    GGML_ASSERT(cpu != nullptr);
    run_cpu_op_check(cpu, GGML_TYPE_IQ3_KT, KT_IQ3);
    run_cpu_op_check(cpu, GGML_TYPE_IQ4_KT, KT_IQ4);
    ggml_backend_free(cpu);
}

struct K3LnkBuildOpts {
    uint8_t kernel_layout = 0;
    uint8_t resident_layout = 0;
    int corrupt_layer = -1;
    int corrupt_expert = -1;
    bool corrupt_anchor = false;
    uint32_t store_n_expert = 0;
    bool include_remote_worker = false;
    std::string worker_endpoint = "127.0.0.1:1";
};

static std::vector<uint8_t> hash_kt_matrix_meta(int wire_ty, const uint8_t * data, uint32_t ncols, uint32_t nrows,
        uint32_t layer_id, uint32_t expert, uint64_t & out_anchor) {
    const size_t rb = kt_row_bytes(wire_ty, ncols);
    const uint32_t arow = (uint32_t) (((uint64_t) layer_id * 131ULL + (uint64_t) expert * 17ULL) % nrows);
    uint64_t fold = 14695981039346656037ULL;
    out_anchor = 0;
    for (uint32_t r = 0; r < nrows; ++r) {
        const uint64_t rh = kt_fnv1a64_row(wire_ty, data + (size_t) r * rb, ncols);
        fold = (fold ^ rh) * 1099511628211ULL;
        if (r == arow) out_anchor = rh;
    }
    std::vector<uint8_t> res(8);
    put_u64_le(res.data(), fold);
    return res;
}

static void create_minimal_moe_gguf_and_k3lnk(
        const std::filesystem::path & dir,
        const std::string & gguf_path,
        const std::string & k3lnk_path,
        const K3LnkBuildOpts & opts) {
    const uint32_t n_vocab = 64;
    const uint32_t n_embd = 256;
    const uint32_t n_ff = 256;
    const uint32_t n_head = 4;
    const uint32_t n_layer = 2;
    const uint32_t n_expert = 4;
    const uint32_t n_expert_used = 2;

    const std::string base_path = (dir / "base_f32.gguf").string();
    if (!std::filesystem::exists(base_path)) {
        gguf_context_ptr meta(gguf_init_empty());
        gguf_set_val_str(meta.get(), "general.architecture", "llama");
        gguf_set_val_u32(meta.get(), "llama.vocab_size", n_vocab);
        gguf_set_val_u32(meta.get(), "llama.context_length", 64);
        gguf_set_val_u32(meta.get(), "llama.embedding_length", n_embd);
        gguf_set_val_u32(meta.get(), "llama.feed_forward_length", n_ff);
        gguf_set_val_u32(meta.get(), "llama.block_count", n_layer);
        gguf_set_val_u32(meta.get(), "llama.attention.head_count", n_head);
        gguf_set_val_u32(meta.get(), "llama.attention.head_count_kv", n_head);
        gguf_set_val_f32(meta.get(), "llama.attention.layer_norm_rms_epsilon", 1e-5f);
        gguf_set_val_u32(meta.get(), "llama.expert_count", n_expert);
        gguf_set_val_u32(meta.get(), "llama.expert_used_count", n_expert_used);
        gguf_set_val_str(meta.get(), "tokenizer.ggml.model", "none");

        llama_model_params mparams = llama_model_default_params();
        ggml_backend_dev_t devs[] = { nullptr };
        mparams.devices = devs;
        auto set_data = [](ggml_tensor * t, void *) {
            std::mt19937 gen((uint32_t) std::hash<std::string>{}(t->name));
            std::normal_distribution<float> dis(0.0f, 0.02f);
            std::vector<float> buf(ggml_nelements(t));
            for (float & v : buf) v = dis(gen);
            ggml_backend_tensor_set(t, buf.data(), 0, ggml_nbytes(t));
        };
        llama_model_ptr m(llama_model_init_from_user(meta.get(), set_data, nullptr, mparams));
        GGML_ASSERT(m != nullptr);
        llama_model_save_to_file(m.get(), base_path.c_str());
    }

    // Rewrite with KT expert matrices if requested and compute expert payload bytes for .k3lnk.
    const uint32_t eff_n_expert = opts.store_n_expert != 0 ? opts.store_n_expert : n_expert;
    const uint32_t max_experts  = std::max(n_expert, eff_n_expert);
    std::vector<std::vector<uint8_t>> kt_gate(n_layer), kt_up(n_layer), kt_down(n_layer);
    for (uint32_t l = 0; l < n_layer; ++l) {
        kt_gate[l] = make_synthetic_kt_matrix(KT_IQ3, (int) n_embd, (int) (n_ff * max_experts), 7000 + l * 10 + 0);
        kt_up[l]   = make_synthetic_kt_matrix(KT_IQ3, (int) n_embd, (int) (n_ff * max_experts), 7000 + l * 10 + 1);
        kt_down[l] = make_synthetic_kt_matrix(KT_IQ4, (int) n_ff,   (int) (n_embd * max_experts), 7000 + l * 10 + 2);
    }

    if (!std::filesystem::exists(gguf_path)) {
        ggml_context * raw_ctx = nullptr;
        gguf_context_ptr src_g(gguf_init_from_file(base_path.c_str(), {false, &raw_ctx}));
        ggml_context_ptr src_ctx(raw_ctx);
        GGML_ASSERT(src_g != nullptr && src_ctx != nullptr);

        gguf_context_ptr dst_g(gguf_init_empty());
        gguf_set_kv(dst_g.get(), src_g.get());
        gguf_set_val_u32(dst_g.get(), "general.file_type", LLAMA_FTYPE_MOSTLY_IQ3_KT);

        ggml_init_params gp = { (size_t) gguf_get_n_tensors(src_g.get()) * 2 * ggml_tensor_overhead(), nullptr, true };
        ggml_context_ptr dst_ctx(ggml_init(gp));

        for (int i = 0; i < gguf_get_n_tensors(src_g.get()); ++i) {
            const char * tname = gguf_get_tensor_name(src_g.get(), i);
            ggml_tensor * st = ggml_get_tensor(src_ctx.get(), tname);
            GGML_ASSERT(st != nullptr);

            ggml_tensor * nt = nullptr;
            for (uint32_t l = 0; l < n_layer; ++l) {
                std::string gname = "blk." + std::to_string(l) + ".ffn_gate_exps.weight";
                std::string uname = "blk." + std::to_string(l) + ".ffn_up_exps.weight";
                std::string dname = "blk." + std::to_string(l) + ".ffn_down_exps.weight";
                if (gname == tname) {
                    nt = ggml_new_tensor(dst_ctx.get(), GGML_TYPE_IQ3_KT, ggml_n_dims(st), st->ne);
                    nt->data = kt_gate[l].data();
                } else if (uname == tname) {
                    nt = ggml_new_tensor(dst_ctx.get(), GGML_TYPE_IQ3_KT, ggml_n_dims(st), st->ne);
                    nt->data = kt_up[l].data();
                } else if (dname == tname) {
                    nt = ggml_new_tensor(dst_ctx.get(), GGML_TYPE_IQ4_KT, ggml_n_dims(st), st->ne);
                    nt->data = kt_down[l].data();
                }
            }
            if (!nt) {
                nt = ggml_new_tensor(dst_ctx.get(), st->type, ggml_n_dims(st), st->ne);
                nt->data = st->data;
            }
            ggml_set_name(nt, tname);
            gguf_add_tensor(dst_g.get(), nt);
        }
        GGML_ASSERT(gguf_write_to_file(dst_g.get(), gguf_path.c_str(), false));
    }

    // Build .k3lnk (v1, 192B header + layers + residents + digests + arenas)
    const size_t g_bytes = kt_row_bytes(KT_IQ3, n_embd) * n_ff;
    const size_t u_bytes = kt_row_bytes(KT_IQ3, n_embd) * n_ff;
    const size_t d_bytes = kt_row_bytes(KT_IQ4, n_ff) * n_embd;
    const size_t rec_len = g_bytes + u_bytes + d_bytes;

    const uint32_t n_workers = opts.include_remote_worker ? 1u : 0u;
    const size_t total_records = (size_t) n_layer * eff_n_expert;
    const size_t meta_bytes = 192 + (size_t) n_layer * 80 + (size_t) n_workers * 128 + total_records * (32 + 48);
    const uint64_t dev_off  = align_up_u64(meta_bytes, 64);

    // Put even experts in DeviceBank (0) (or tier 2 if include_remote_worker && ex == 2), expert 1 in HostBank (1), expert 3 in LocalNvme (3)
    std::vector<uint64_t> rec_offs(total_records, 0);
    std::vector<uint8_t>  rec_tiers(total_records, 0);
    uint64_t dev_sz = 0, host_sz = 0, rem_sz = 0, nvme_sz = 0;
    uint32_t rem_count = 0;
    for (size_t flat = 0; flat < total_records; ++flat) {
        const uint32_t ex = (uint32_t) (flat % eff_n_expert);
        if (opts.include_remote_worker && ex == 2) {
            rec_tiers[flat] = 2;
            rem_sz += rec_len;
            rem_count++;
        } else {
            rec_tiers[flat] = (ex != 1 && ex != 3) ? 0 : (ex == 1 ? 1 : 3);
            if (rec_tiers[flat] == 0) dev_sz += rec_len;
            else if (rec_tiers[flat] == 1) host_sz += rec_len;
            else nvme_sz += rec_len;
        }
    }
    const uint64_t host_off   = align_up_u64(dev_off + dev_sz, 4096);
    const uint64_t remote_off = align_up_u64(host_off + host_sz, 4096);
    const uint64_t nvme_off   = align_up_u64(remote_off + rem_sz, 4096);
    const uint64_t total_sz   = nvme_off + nvme_sz;

    uint64_t cursors[4] = { dev_off, host_off, remote_off, nvme_off };
    for (size_t flat = 0; flat < total_records; ++flat) {
        const uint8_t t = rec_tiers[flat];
        rec_offs[flat] = cursors[t];
        cursors[t] += rec_len;
    }

    std::vector<uint8_t> lnk(total_sz, 0);
    memcpy(lnk.data(), "K3LNK\x00\x01\x00", 8);
    put_u64_le(lnk.data() + 8, 0x123456789abcdef0ULL); // seed in link_key[0..8]
    memcpy(lnk.data() + 72, "llama", 5);
    put_u32_le(lnk.data() + 104, n_layer);
    put_u32_le(lnk.data() + 108, eff_n_expert);
    put_u32_le(lnk.data() + 112, n_workers);
    lnk[116] = opts.kernel_layout;
    lnk[117] = 0;
    put_u64_le(lnk.data() + 128, dev_off);
    put_u64_le(lnk.data() + 136, host_off);
    put_u64_le(lnk.data() + 144, remote_off);
    put_u64_le(lnk.data() + 152, nvme_off);
    put_u64_le(lnk.data() + 160, total_sz);

    uint8_t * lp = lnk.data() + 192;
    for (uint32_t l = 0; l < n_layer; ++l, lp += 80) {
        put_u32_le(lp + 0, l);
        put_u32_le(lp + 4, KT_IQ3);
        put_u32_le(lp + 8, KT_IQ3);
        put_u32_le(lp + 12, KT_IQ4);
        put_u32_le(lp + 16, n_embd);
        put_u32_le(lp + 20, n_ff);
        put_u64_le(lp + 24, g_bytes);
        put_u64_le(lp + 32, u_bytes);
        put_u64_le(lp + 40, d_bytes);
        put_u64_le(lp + 48, rec_len);
        const uint64_t widened_rec =
            (uint64_t) (4 + n_embd / 32 + n_embd) * n_ff * 2 +
            (uint64_t) (4 + n_ff   / 32 + n_ff)   * n_embd;
        put_u64_le(lp + 56, widened_rec);
    }

    if (opts.include_remote_worker) {
        uint8_t * wp = lp;
        memcpy(wp + 0, "worker0", 7);
        const size_t ep_len = std::min<size_t>(opts.worker_endpoint.size(), 63);
        memcpy(wp + 32, opts.worker_endpoint.data(), ep_len);
        put_u64_le(wp + 96, 64ULL << 20);
        put_u64_le(wp + 104, 100ULL);
        put_u32_le(wp + 112, rem_count);
        put_u64_le(wp + 120, remote_off);
        lp += 128;
    }

    uint8_t * rp = lp;
    uint8_t * dp = lp + total_records * 32;
    for (uint32_t l = 0; l < n_layer; ++l) {
        for (uint32_t ex = 0; ex < eff_n_expert; ++ex) {
            const size_t flat = (size_t) l * eff_n_expert + ex;
            uint8_t * r_entry = rp + flat * 32;
            put_u16_le(r_entry + 0, (uint16_t) l);
            put_u16_le(r_entry + 2, (uint16_t) ex);
            r_entry[4] = rec_tiers[flat];
            r_entry[5] = (flat == 0) ? opts.resident_layout : 0;
            put_u16_le(r_entry + 6, 0);
            put_u64_le(r_entry + 8, rec_offs[flat]);
            put_u64_le(r_entry + 16, rec_len);
            put_u64_le(r_entry + 24, (flat == 0) ? 70000ULL : (uint64_t) (100 - ex * 10));

            uint8_t * payload = lnk.data() + rec_offs[flat];
            const uint8_t * g_src = kt_gate[l].data() + (size_t) ex * g_bytes;
            const uint8_t * u_src = kt_up[l].data()   + (size_t) ex * u_bytes;
            const uint8_t * d_src = kt_down[l].data() + (size_t) ex * d_bytes;
            memcpy(payload, g_src, g_bytes);
            memcpy(payload + g_bytes, u_src, u_bytes);
            memcpy(payload + g_bytes + u_bytes, d_src, d_bytes);

            uint64_t ag = 0, au = 0, ad = 0;
            const auto fg = hash_kt_matrix_meta(KT_IQ3, g_src, n_embd, n_ff, l, ex, ag);
            const auto fu = hash_kt_matrix_meta(KT_IQ3, u_src, n_embd, n_ff, l, ex, au);
            const auto fd = hash_kt_matrix_meta(KT_IQ4, d_src, n_ff, n_embd, l, ex, ad);

            uint8_t * d_entry = dp + flat * 48;
            memcpy(d_entry + 0,  fg.data(), 8);
            memcpy(d_entry + 8,  fu.data(), 8);
            memcpy(d_entry + 16, fd.data(), 8);
            put_u64_le(d_entry + 24, ag);
            put_u64_le(d_entry + 32, au);
            put_u64_le(d_entry + 40, ad);

            if ((int) l == opts.corrupt_layer && (int) ex == opts.corrupt_expert) {
                const size_t rb = kt_row_bytes(KT_IQ3, n_embd);
                const uint32_t arow = (uint32_t) (((uint64_t) l * 131ULL + (uint64_t) ex * 17ULL) % n_ff);
                const uint32_t target_row = opts.corrupt_anchor ? arow : ((arow + 1) % n_ff);
                payload[(size_t) target_row * rb + 12] ^= 0x01u;
            }
        }
    }

    std::ofstream out(k3lnk_path, std::ios::binary | std::ios::trunc);
    GGML_ASSERT(out.good());
    out.write((const char *) lnk.data(), (std::streamsize) lnk.size());
    GGML_ASSERT(out.good());
}

#if defined(__linux__)
static void verify_k3lnk_model_loads_and_decodes(const std::string & gguf_path, const std::string & k3lnk_path, bool full_verify) {
    set_env_var("LLAMA_EXPERT_STORE", k3lnk_path.c_str());
    if (full_verify) {
        set_env_var("LLAMA_EXPERT_STORE_VERIFY", "1");
    } else {
        unset_env_var("LLAMA_EXPERT_STORE_VERIFY");
    }

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0; // keep experts on host so llama_moe_cache binds to .k3lnk
    mp.check_tensors = true; // verify multi-row row_meta_size validation under mmap
    llama_model_ptr model(llama_model_load_from_file(gguf_path.c_str(), mp));
    GGML_ASSERT(model != nullptr);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 32;
    cp.n_batch = 8;
    cp.moe_cache_size = 64ULL << 20;
    llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
    GGML_ASSERT(ctx != nullptr);

    common_batch batch(ctx.get());
    batch.add(1, 0, 0, false);
    batch.add(2, 1, 0, false);
    batch.add(3, 2, 0, true);
    GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
    const float * logits = llama_get_logits_ith(ctx.get(), 2);
    GGML_ASSERT(logits != nullptr);
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    for (int i = 0; i < n_vocab; ++i) {
        GGML_ASSERT(std::isfinite(logits[i]));
    }

    unset_env_var("LLAMA_EXPERT_STORE_VERIFY");
    unset_env_var("LLAMA_EXPERT_STORE");
}
#endif

static ggml_backend_dev_t find_cuda_device();

#if defined(__linux__)
static bool test_cuda_loopback_recv_all(int fd, void * dst, size_t n) {
    char * p = (char *) dst;
    while (n > 0) {
        const ssize_t r = recv(fd, p, n, 0);
        if (r <= 0) {
            if (r < 0 && errno == EINTR) {
                continue;
            }
            return false;
        }
        p += (size_t) r;
        n -= (size_t) r;
    }
    return true;
}

static bool test_cuda_loopback_send_all(int fd, const void * src, size_t n) {
    const char * p = (const char *) src;
    while (n > 0) {
        const ssize_t r = send(fd, p, n, MSG_NOSIGNAL);
        if (r <= 0) {
            if (r < 0 && errno == EINTR) {
                continue;
            }
            return false;
        }
        p += (size_t) r;
        n -= (size_t) r;
    }
    return true;
}

// The engine-level legs of the remote tier compare logits with memcmp, so the loopback boxes must answer the exact
// bits the engine computes locally. They do not compute anything: a capture run of the local-only engine records, per
// decode position, layer and selected expert, the expert's down row as the engine merged it ("ffn_moe_down_merged",
// next to "ffn_moe_topk"), and the boxes replay those rows. A row placed in the wrong slot, combined in another
// order, or lost then shows up in the logits; the perturbing control proves the remote rows do reach them.
struct RemoteRowCapture {
    static constexpr int n_embd = 256;
    static constexpr int n_used = 2;
    std::atomic<int> pos{0}; // the decode position being processed (set by the test thread before each step)
    std::map<std::pair<int, int>, std::vector<int32_t>> topk; // (pos, il) -> selected experts
    std::map<std::pair<int, int>, std::vector<float>>   down; // (pos, il) -> their rows, slot order
    std::map<std::tuple<int, int, int>, std::vector<float>> rows; // (pos, il, expert) -> row

    static int layer_of(const char * name, const char * prefix) {
        const size_t n = strlen(prefix);
        return strncmp(name, prefix, n) == 0 ? atoi(name + n) : -1;
    }
    static bool cb(ggml_tensor * t, bool ask, void * ud) {
        auto * c = (RemoteRowCapture *) ud;
        const int il_k = layer_of(t->name, "ffn_moe_topk-");
        const int il_d = layer_of(t->name, "ffn_moe_down_merged-");
        if (ask) {
            return il_k >= 0 || il_d >= 0;
        }
        const int p = c->pos.load();
        if (il_k >= 0) {
            GGML_ASSERT(t->type == GGML_TYPE_I32 && t->ne[0] == n_used && t->ne[1] == 1);
            std::vector<int32_t> v(n_used);
            ggml_backend_tensor_get(t, v.data(), 0, v.size() * sizeof(int32_t));
            c->topk[{ p, il_k }] = v;
        } else if (il_d >= 0) {
            GGML_ASSERT(t->type == GGML_TYPE_F32 && t->ne[0] == n_embd && t->ne[1] == n_used && t->ne[2] == 1);
            std::vector<float> v((size_t) n_used * n_embd);
            ggml_backend_tensor_get(t, v.data(), 0, v.size() * sizeof(float));
            c->down[{ p, il_d }] = v;
        }
        return true;
    }
    void finish(int n_pos, int n_layer) {
        for (int p = 0; p < n_pos; ++p) {
            for (int il = 0; il < n_layer; ++il) {
                GGML_ASSERT(topk.count({ p, il }) == 1 && down.count({ p, il }) == 1);
                const std::vector<int32_t> & ids = topk[{ p, il }];
                const std::vector<float>   & d   = down[{ p, il }];
                for (int s = 0; s < n_used; ++s) {
                    rows[{ p, il, ids[s] }] = std::vector<float>(d.begin() + (size_t) s * n_embd, d.begin() + (size_t) (s + 1) * n_embd);
                }
            }
        }
    }
};

struct LoopbackMockWorker {
    static constexpr uint32_t n_embd   = 256;
    static constexpr uint32_t n_layer  = 2;
    static constexpr uint32_t n_expert = 4;

    int listen_fd = -1;
    uint16_t port = 0;
    uint32_t expert_mask = 0; // bit e = holds expert e on every layer
    const RemoteRowCapture * cap = nullptr;
    std::atomic<bool> perturb{false};  // control: answer every row + 0.5 (the logits must then differ)
    std::atomic<bool> stop{false};
    std::atomic<bool> accepted{false};
    std::mutex fd_mu;
    int active_cli_fd = -1;
    std::atomic<int>  requests{0};
    std::atomic<int>  pairs{0};
    std::atomic<int>  max_k{0};
    std::atomic<int>  unknown{0};     // rows asked for that the capture does not have (the engine diverged)
    std::atomic<int>  expert_hits[4]{};
    std::thread th;

    void start(uint32_t mask, const RemoteRowCapture * c, uint16_t fixed_port = 0) {
        stop.store(false);
        accepted.store(false);
        expert_mask = mask;
        cap = c;

        listen_fd = socket(AF_INET, SOCK_STREAM, 0);
        GGML_ASSERT(listen_fd >= 0);
        const int one = 1;
        setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = htons(fixed_port);
        GGML_ASSERT(bind(listen_fd, (const sockaddr *) &addr, sizeof(addr)) == 0);
        GGML_ASSERT(listen(listen_fd, 4) == 0);
        socklen_t alen = sizeof(addr);
        GGML_ASSERT(getsockname(listen_fd, (sockaddr *) &addr, &alen) == 0);
        port = ntohs(addr.sin_port);

        th = std::thread([this] { serve_loop(); });
    }

    void shutdown_srv() {
        {
            std::lock_guard<std::mutex> lk(fd_mu);
            stop.store(true);
            if (listen_fd >= 0) {
                ::shutdown(listen_fd, SHUT_RDWR);
            }
            if (active_cli_fd >= 0) {
                ::shutdown(active_cli_fd, SHUT_RDWR);
            }
        }
        if (th.joinable()) {
            th.join();
        }
        if (listen_fd >= 0) {
            close(listen_fd);
            listen_fd = -1;
        }
    }

    ~LoopbackMockWorker() { shutdown_srv(); }

    void serve_loop() {
        while (!stop.load()) {
            pollfd pfd{ listen_fd, POLLIN, 0 };
            if (listen_fd < 0 || poll(&pfd, 1, 50) <= 0) {
                continue;
            }
            const int cli = accept(listen_fd, nullptr, nullptr);
            if (cli < 0) {
                continue;
            }
            {
                std::lock_guard<std::mutex> lk(fd_mu);
                if (stop.load()) {
                    close(cli);
                    break;
                }
                active_cli_fd = cli;
            }
            accepted.store(true);

            // Speaks window-nd (4 + 2*KND = 68 ints, 0x4E450000|k, ntok=1)
            std::vector<int32_t> hdr(68);
            std::vector<float> x_in(n_embd);
            std::vector<float> out_rows;
            while (!stop.load()) {
                if (!test_cuda_loopback_recv_all(cli, hdr.data(), hdr.size() * sizeof(int32_t))) {
                    break;
                }
                const uint32_t magic = (uint32_t) hdr[0] & 0xffff0000u;
                const int k = (int) ((uint32_t) hdr[0] & 0xffffu);
                const int ntok = hdr[1];
                if (magic != 0x4E450000u || k < 1 || k > 32 || ntok != 1) {
                    break;
                }
                if (!test_cuda_loopback_recv_all(cli, x_in.data(), (size_t) n_embd * sizeof(float))) {
                    break;
                }
                // a NaN row is refused by the engine and read locally
                out_rows.assign((size_t) k * n_embd, bits_f32(0x7fc00000u));
                const int p = cap->pos.load();
                for (int r = 0; r < k; ++r) {
                    const int gid = hdr[4 + 2 * r];
                    const uint32_t il = (uint32_t) (gid / (int) n_expert);
                    const uint32_t ex = (uint32_t) (gid % (int) n_expert);
                    if (gid < 0 || il >= n_layer || ex >= n_expert || ((expert_mask >> ex) & 1u) == 0) {
                        continue;
                    }
                    const auto it = cap->rows.find({ p, (int) il, (int) ex });
                    if (it == cap->rows.end()) {
                        unknown.fetch_add(1);
                        continue;
                    }
                    float * dst = out_rows.data() + (size_t) r * n_embd;
                    memcpy(dst, it->second.data(), (size_t) n_embd * sizeof(float));
                    if (perturb.load()) {
                        for (uint32_t j = 0; j < n_embd; ++j) {
                            dst[j] += 0.5f;
                        }
                    }
                    expert_hits[ex].fetch_add(1);
                }
                if (!test_cuda_loopback_send_all(cli, out_rows.data(), out_rows.size() * sizeof(float))) {
                    break;
                }
                requests.fetch_add(1);
                pairs.fetch_add(k);
                int mk = max_k.load();
                while (k > mk && !max_k.compare_exchange_weak(mk, k)) {
                }
            }
            {
                std::lock_guard<std::mutex> lk(fd_mu);
                active_cli_fd = -1;
                close(cli);
            }
        }
    }
};

// what the engine needs for the split GEMV and so for the remote tier: a GPU that reads registered host memory in
// place (the "host bank"; coherent unified memory). Discrete GPUs without it cannot run these legs.
static bool cuda_host_bank_available() {
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("CUDA");
    if (reg == nullptr) {
        return false;
    }
    auto * from_ptr = (ggml_backend_buffer_t (*)(void *, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_host_bank_buffer_from_ptr");
    if (from_ptr == nullptr) {
        return false;
    }
    const size_t n = 1u << 20;
    void * p = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) {
        return false;
    }
    memset(p, 0, n);
    ggml_backend_buffer_t b = from_ptr(p, n);
    const bool ok = b != nullptr;
    if (b != nullptr) {
        ggml_backend_buffer_free(b);
    }
    munmap(p, n);
    return ok;
}

static void wait_accepted(std::initializer_list<LoopbackMockWorker *> boxes) {
    for (int wait = 0; wait < 500; ++wait) {
        bool all = true;
        for (LoopbackMockWorker * b : boxes) {
            all = all && b->accepted.load();
        }
        if (all) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    for (LoopbackMockWorker * b : boxes) {
        GGML_ASSERT(b->accepted.load()); // the engine connected to every box that is up: config, sets and client work
    }
    // let the client threads publish connected=true after accept()
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
}

static uint16_t loopback_dead_port() {
    int probe = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in pa{};
    pa.sin_family = AF_INET;
    pa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    GGML_ASSERT(bind(probe, (const sockaddr *) &pa, sizeof(pa)) == 0);
    socklen_t plen = sizeof(pa);
    GGML_ASSERT(getsockname(probe, (sockaddr *) &pa, &plen) == 0);
    close(probe);
    return ntohs(pa.sin_port);
}

static void run_cuda_remote_mirror_striping_child(const std::filesystem::path & dir) {
    printf("  [cuda-remote] Checking the remote tier on CUDA loopback (logits bit-identical to the local-only run)...\n");
    if (!cuda_host_bank_available()) {
        printf("    (no CUDA device with a host bank: the split GEMV and the remote tier cannot run here; skipping)\n");
        return;
    }
    const std::string gguf_path = (dir / "kt_remote_moe.gguf").string();
    const std::string lnk_path  = (dir / "kt_remote_moe.k3lnk").string();
    create_minimal_moe_gguf_and_k3lnk(dir, gguf_path, lnk_path, {});

    const std::string set0_path = (dir / "box0.set").string();
    const std::string set1_path = (dir / "box1.set").string();
    const std::string set_all_path = (dir / "box_all.set").string();
    {
        std::ofstream f0(set0_path), f1(set1_path), fa(set_all_path);
        for (int l = 0; l < 2; ++l) {
            f0 << l << " 0\n" << l << " 1\n" << l << " 2\n";
            f1 << l << " 1\n" << l << " 2\n" << l << " 3\n";
            fa << l << " 0\n" << l << " 1\n" << l << " 2\n" << l << " 3\n";
        }
    }

    const int n_pos = 10;
    RemoteRowCapture cap;
    // one decode step at position pos (logits for it); the boxes replay the capture's rows of this position
    auto step = [&](llama_context * ctx, int pos) {
        cap.pos.store(pos);
        common_batch b(ctx);
        b.add((pos % 6) + 1, pos, 0, true);
        GGML_ASSERT(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
    };
    auto make_ctx = [&](llama_model * model, bool capture, size_t cache_size = 512ULL * 1024) {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 32;
        cp.n_batch = 8;
        cp.moe_cache_size = cache_size;
        if (capture) {
            cp.cb_eval = RemoteRowCapture::cb;
            cp.cb_eval_user_data = &cap;
        }
        llama_context_ptr ctx(llama_init_from_model(model, cp));
        GGML_ASSERT(ctx != nullptr);
        return ctx;
    };
    std::vector<std::vector<float>> ref(n_pos);
    auto logits_of = [&](llama_context * ctx, llama_model * model) {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
        const float * lg = llama_get_logits_ith(ctx, 0);
        GGML_ASSERT(lg != nullptr);
        return std::vector<float>(lg, lg + n_vocab);
    };
    auto same = [&](const std::vector<float> & got, int pos) {
        return got.size() == ref[pos].size() && memcmp(got.data(), ref[pos].data(), got.size() * sizeof(float)) == 0;
    };

    const llama_model_tensor_buft_override cpu_exps_tbo[] = {
        llm_ffn_exps_cpu_override(),
        { nullptr, nullptr },
    };
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    mp.tensor_buft_overrides = cpu_exps_tbo;

    set_env_var("GGML_CUDA_BATCH_INVARIANT", "1");
    set_env_var("LLAMA_EXPERT_STORE", lnk_path.c_str());
    set_env_var("LLAMA_EXPERT_STORE_NO_WARM", "1");
    unset_env_var("LLAMA_EXPERT_STORE_BYTE_STRIDE");
    set_env_var("LLAMA_EXPERT_STORE_SPLIT", "1");
    set_env_var("LLAMA_EXPERT_STORE_SPLIT_LATE", "8");
    unset_env_var("LLAMA_EXPERT_STORE_REMOTE_CONFIG");
    unset_env_var("LLAMA_EXPERT_STORE_REMOTE_SINGLE");
    unset_env_var("LLAMA_EXPERT_STORE_REMOTE_DISCARD");

    // the local-only reference, then the capture run: same engine with the eval callback; its logits must be the
    // reference's bits too, or the capture changed what it records
    {
        llama_model_ptr m_ref(llama_model_load_from_file(gguf_path.c_str(), mp));
        GGML_ASSERT(m_ref != nullptr);
        {
            llama_context_ptr ctx = make_ctx(m_ref.get(), false);
            for (int pos = 0; pos < n_pos; ++pos) {
                step(ctx.get(), pos);
                ref[pos] = logits_of(ctx.get(), m_ref.get());
                for (float v : ref[pos]) {
                    GGML_ASSERT(std::isfinite(v));
                }
            }
        }
        {
            llama_context_ptr ctx = make_ctx(m_ref.get(), true);
            for (int pos = 0; pos < n_pos; ++pos) {
                step(ctx.get(), pos);
                GGML_ASSERT(same(logits_of(ctx.get(), m_ref.get()), pos));
            }
        }
        cap.finish(n_pos, (int) LoopbackMockWorker::n_layer);
        printf("    captured %zu expert rows of the local-only run (its logits bit-identical to the reference)\n", cap.rows.size());
    }

    const std::string cfg_path = (dir / "boxes.conf").string();
    set_env_var("LLAMA_EXPERT_STORE_REMOTE_CONFIG", cfg_path.c_str());
    set_env_var("LLAMA_EXPERT_STORE_REMOTE_ROWS", "8");

    // 1. single-token offload (REMOTE_SINGLE=4): experts 1 and 2 mirrored on two boxes and striped between them; then
    //    box-a is shut down and its experts fail over to box-b
    set_env_var("LLAMA_EXPERT_STORE_REMOTE_SINGLE", "4");
    {
        LoopbackMockWorker box0, box1;
        box0.start((1u << 0) | (1u << 1) | (1u << 2), &cap);
        box1.start((1u << 1) | (1u << 2) | (1u << 3), &cap);
        {
            std::ofstream f(cfg_path);
            f << "defaults deadline_us=500000\n";
            f << "box name=box-a addr=127.0.0.1:" << box0.port << " set=" << set0_path << "\n";
            f << "box name=box-b addr=127.0.0.1:" << box1.port << " set=" << set1_path << "\n";
        }
        llama_model_ptr m(llama_model_load_from_file(gguf_path.c_str(), mp));
        GGML_ASSERT(m != nullptr);
        llama_context_ptr ctx = make_ctx(m.get(), false);
        wait_accepted({ &box0, &box1 });
        for (int pos = 0; pos < 6; ++pos) {
            step(ctx.get(), pos);
            GGML_ASSERT(same(logits_of(ctx.get(), m.get()), pos));
        }
        const int b0_p = box0.pairs.load();
        const int b1_p = box1.pairs.load();
        const int b1_mirrored = box1.expert_hits[1].load() + box1.expert_hits[2].load();
        const int b0_mirrored = box0.expert_hits[1].load() + box0.expert_hits[2].load();
        printf("    striping: box-a %d pairs, box-b %d pairs (mirrored ex1/ex2 rows: box-a %d, box-b %d), logits bit-identical\n",
            b0_p, b1_p, b0_mirrored, b1_mirrored);
        GGML_ASSERT(b0_p > 0 && b1_p > 0);
        GGML_ASSERT(b1_mirrored > 0);

        box0.shutdown_srv();
        const int b1_mirrored_before = box1.expert_hits[1].load() + box1.expert_hits[2].load();
        for (int pos = 6; pos < n_pos; ++pos) {
            step(ctx.get(), pos);
            GGML_ASSERT(same(logits_of(ctx.get(), m.get()), pos));
        }
        const int b1_mirrored_after = box1.expert_hits[1].load() + box1.expert_hits[2].load();
        printf("    failover to box-b: %d more mirrored rows from box-b, logits bit-identical\n", b1_mirrored_after - b1_mirrored_before);
        GGML_ASSERT(b1_mirrored_after > b1_mirrored_before);
        GGML_ASSERT(box0.unknown.load() == 0 && box1.unknown.load() == 0);
        box1.shutdown_srv();
    }

    // 2. remote rows mixed with fallback rows while a box dies mid-decode, comes back on the same address, and a
    //    third configured box never answers; then the control: boxes that answer wrong rows must change the logits
    {
        LoopbackMockWorker ex0, ex1;
        ex0.start((1u << 0) | (1u << 1) | (1u << 2), &cap);
        ex1.start((1u << 1) | (1u << 2) | (1u << 3), &cap);
        const uint16_t port0 = ex0.port;
        const uint16_t dead_port = loopback_dead_port();
        {
            std::ofstream f(cfg_path);
            f << "defaults deadline_us=200000 trip=1000000\n";
            f << "box name=box-a addr=127.0.0.1:" << port0 << " set=" << set0_path << "\n";
            f << "box name=box-b addr=127.0.0.1:" << ex1.port << " set=" << set1_path << " weight=2\n";
            f << "box name=box-c addr=127.0.0.1:" << dead_port << " set=" << set1_path << "\n";
        }
        llama_model_ptr m(llama_model_load_from_file(gguf_path.c_str(), mp));
        GGML_ASSERT(m != nullptr);
        llama_context_ptr ctx = make_ctx(m.get(), false);
        wait_accepted({ &ex0, &ex1 });
        int a_before_kill = 0, a_at_restart = 0;
        for (int pos = 0; pos < 6; ++pos) {
            if (pos == 2) {
                a_before_kill = ex0.pairs.load();
                ex0.shutdown_srv(); // box-a dies mid-decode
            }
            if (pos == 4) {
                a_at_restart = ex0.pairs.load();
                ex0.start((1u << 0) | (1u << 1) | (1u << 2), &cap, port0); // and comes back
                wait_accepted({ &ex0 }); // the client reconnected by itself
            }
            step(ctx.get(), pos);
            GGML_ASSERT(same(logits_of(ctx.get(), m.get()), pos));
        }
        const int a_after_restart = ex0.pairs.load() - a_at_restart;
        printf("    mixed remote and fallback rows (box-a killed at pos 2, back at pos 4, box-c never up): logits bit-identical, "
            "box-a %d pairs before the kill and %d after the restart, box-b %d pairs\n", a_before_kill, a_after_restart, ex1.pairs.load());
        GGML_ASSERT(a_before_kill > 0 && a_after_restart > 0 && ex1.pairs.load() > 0);
        GGML_ASSERT(ex0.unknown.load() == 0 && ex1.unknown.load() == 0);

        // control: the same boxes now answer every row + 0.5; the logits must differ from the reference
        ex0.perturb.store(true);
        ex1.perturb.store(true);
        const int pairs_before = ex0.pairs.load() + ex1.pairs.load();
        bool differs = false;
        for (int pos = 6; pos < n_pos; ++pos) {
            step(ctx.get(), pos);
            differs = differs || !same(logits_of(ctx.get(), m.get()), pos);
        }
        printf("    control (boxes answer wrong rows): %d pairs served, logits differ from the reference: %s\n",
            ex0.pairs.load() + ex1.pairs.load() - pairs_before, differs ? "yes" : "NO");
        GGML_ASSERT(ex0.pairs.load() + ex1.pairs.load() > pairs_before);
        GGML_ASSERT(differs);
        ex0.shutdown_srv();
        ex1.shutdown_srv();
    }

    // 3. the fallback alone: LLAMA_EXPERT_STORE_REMOTE_DISCARD=1 drops every reply, so every remote row is read
    //    locally while a box serves, dies mid-decode and comes back
    {
        LoopbackMockWorker ex0, ex1;
        ex0.start((1u << 0) | (1u << 1) | (1u << 2), &cap);
        ex1.start((1u << 1) | (1u << 2) | (1u << 3), &cap);
        const uint16_t port0 = ex0.port;
        {
            std::ofstream f(cfg_path);
            f << "defaults deadline_us=200000 trip=1000000\n";
            f << "box name=box-a addr=127.0.0.1:" << port0 << " set=" << set0_path << "\n";
            f << "box name=box-b addr=127.0.0.1:" << ex1.port << " set=" << set1_path << " weight=2\n";
        }
        set_env_var("LLAMA_EXPERT_STORE_REMOTE_DISCARD", "1");
        llama_model_ptr m(llama_model_load_from_file(gguf_path.c_str(), mp));
        GGML_ASSERT(m != nullptr);
        llama_context_ptr ctx = make_ctx(m.get(), false);
        wait_accepted({ &ex0, &ex1 });
        for (int pos = 0; pos < 6; ++pos) {
            if (pos == 2) {
                ex0.shutdown_srv();
            }
            if (pos == 4) {
                ex0.start((1u << 0) | (1u << 1) | (1u << 2), &cap, port0);
                wait_accepted({ &ex0 });
            }
            step(ctx.get(), pos);
            GGML_ASSERT(same(logits_of(ctx.get(), m.get()), pos));
        }
        printf("    fallback only (DISCARD, box killed mid-decode and restarted): logits bit-identical, box-b %d pairs sent\n", ex1.pairs.load());
        GGML_ASSERT(ex1.pairs.load() > 0);
        unset_env_var("LLAMA_EXPERT_STORE_REMOTE_DISCARD");
        ex0.shutdown_srv();
        ex1.shutdown_srv();
    }

    // 4. misses only (REMOTE_SINGLE unset, the wire this PR moved to window-nd): the bank starts empty (NO_WARM), so
    //    the first steps miss and the misses go to the box; its config rows=1 is below the 2 experts a token selects,
    //    so the cap binds and the second miss is read locally
    unset_env_var("LLAMA_EXPERT_STORE_REMOTE_SINGLE");
    {
        LoopbackMockWorker box;
        box.start(0xfu, &cap);
        {
            std::ofstream f(cfg_path);
            f << "defaults deadline_us=500000\n";
            f << "box name=box-a addr=127.0.0.1:" << box.port << " set=" << set_all_path << " rows=1\n";
        }
        llama_model_ptr m(llama_model_load_from_file(gguf_path.c_str(), mp));
        GGML_ASSERT(m != nullptr);
        llama_context_ptr ctx = make_ctx(m.get(), false);
        wait_accepted({ &box });
        for (int pos = 0; pos < n_pos; ++pos) {
            step(ctx.get(), pos);
            GGML_ASSERT(same(logits_of(ctx.get(), m.get()), pos));
        }
        printf("    misses only, rows=1: %d requests, %d pairs, at most %d rows per request, logits bit-identical\n",
            box.requests.load(), box.pairs.load(), box.max_k.load());
        GGML_ASSERT(box.pairs.load() > 0);
        GGML_ASSERT(box.max_k.load() == 1);
        GGML_ASSERT(box.unknown.load() == 0);
        box.shutdown_srv();
    }

    unset_env_var("LLAMA_EXPERT_STORE_REMOTE_ROWS");
    unset_env_var("LLAMA_EXPERT_STORE_REMOTE_CONFIG");
    unset_env_var("LLAMA_EXPERT_STORE_SPLIT_LATE");
    unset_env_var("LLAMA_EXPERT_STORE_SPLIT");
    unset_env_var("LLAMA_EXPERT_STORE_BYTE_STRIDE");
    unset_env_var("LLAMA_EXPERT_STORE_NO_WARM");
    unset_env_var("LLAMA_EXPERT_STORE");
    unset_env_var("GGML_CUDA_BATCH_INVARIANT");
}
#endif

static void test_cli_and_k3lnk_model_e2e(const std::filesystem::path & dir) {
    printf("[4/5] Checking --k3lnk/--verify-store CLI parsing and .k3lnk verification/preload/decode...\n");

    const std::string dummy_lnk  = (dir / "cli_check.k3lnk").string();
    const std::string dummy_gguf = (dir / "cli_check.gguf").string();
    {
        // --verify-store without --k3lnk must fail.
        common_params params;
        std::string a0 = "test-kt-k3lnk";
        std::string a1 = "-m";
        std::string a2 = dummy_gguf;
        std::string a3 = "--verify-store";
        char * argv[] = { a0.data(), a1.data(), a2.data(), a3.data() };
        GGML_ASSERT(!common_params_parse(4, argv, params, LLAMA_EXAMPLE_COMMON));
        unset_env_var("LLAMA_EXPERT_STORE_VERIFY");
        unset_env_var("LLAMA_EXPERT_STORE");
    }
    {
        // --k3lnk with default --moe-cache-mib 0 must fail loudly rather than ignoring the store.
        common_params params;
        std::string a0 = "test-kt-k3lnk";
        std::string a1 = "-m";
        std::string a2 = dummy_gguf;
        std::string a3 = "--k3lnk";
        std::string a4 = dummy_lnk;
        std::string a5 = "--verify-store";
        char * argv[] = { a0.data(), a1.data(), a2.data(), a3.data(), a4.data(), a5.data() };
        GGML_ASSERT(!common_params_parse(6, argv, params, LLAMA_EXAMPLE_COMMON));
        unset_env_var("LLAMA_EXPERT_STORE_VERIFY");
        unset_env_var("LLAMA_EXPERT_STORE");
    }
    {
        // --k3lnk + --verify-store + --moe-cache-mib 64 must succeed.
        common_params params;
        std::string a0 = "test-kt-k3lnk";
        std::string a1 = "-m";
        std::string a2 = dummy_gguf;
        std::string a3 = "--k3lnk";
        std::string a4 = dummy_lnk;
        std::string a5 = "--verify-store";
        std::string a6 = "--moe-cache-mib";
        std::string a7 = "64";
        char * argv[] = { a0.data(), a1.data(), a2.data(), a3.data(), a4.data(), a5.data(), a6.data(), a7.data() };
        GGML_ASSERT(common_params_parse(8, argv, params, LLAMA_EXAMPLE_COMMON));
        const char * es = getenv("LLAMA_EXPERT_STORE");
        const char * ev = getenv("LLAMA_EXPERT_STORE_VERIFY");
        GGML_ASSERT(params.moe_cache_size == (64ULL << 20));
        GGML_ASSERT(es != nullptr && dummy_lnk == es);
        GGML_ASSERT(ev != nullptr && strcmp(ev, "1") == 0);
        unset_env_var("LLAMA_EXPERT_STORE_VERIFY");
        unset_env_var("LLAMA_EXPERT_STORE");
    }

    const std::string gguf_path  = (dir / "kt_moe.gguf").string();
    const std::string valid_lnk  = (dir / "valid.k3lnk").string();
    create_minimal_moe_gguf_and_k3lnk(dir, gguf_path, valid_lnk, {});

    auto make_patched_copy = [&](const std::string & src, const std::string & dst, auto patch_fn) {
        std::ifstream in(src, std::ios::binary | std::ios::ate);
        GGML_ASSERT(in.good());
        const size_t sz = (size_t) in.tellg();
        in.seekg(0);
        std::vector<uint8_t> buf(sz);
        in.read((char *) buf.data(), (std::streamsize) sz);
        GGML_ASSERT(in.good());
        patch_fn(buf);
        std::ofstream out(dst, std::ios::binary | std::ios::trunc);
        GGML_ASSERT(out.good());
        out.write((const char *) buf.data(), (std::streamsize) sz);
        GGML_ASSERT(out.good());
    };

#if defined(__linux__)
    const std::string corr_anc   = (dir / "corrupt_anchor.k3lnk").string();
    const std::string corr_non   = (dir / "corrupt_nonanchor.k3lnk").string();
    const std::string bad_kern   = (dir / "noncanon_kernel.k3lnk").string();
    const std::string bad_res    = (dir / "noncanon_res.k3lnk").string();
    const std::string bad_nexp   = (dir / "bad_nexp.k3lnk").string();

    create_minimal_moe_gguf_and_k3lnk(dir, gguf_path, corr_anc, {0, 0, 0, 0, true});
    create_minimal_moe_gguf_and_k3lnk(dir, gguf_path, corr_non, {0, 0, 0, 0, false});
    create_minimal_moe_gguf_and_k3lnk(dir, gguf_path, bad_kern, {1, 0, -1, -1, false});
    create_minimal_moe_gguf_and_k3lnk(dir, gguf_path, bad_res,  {0, 1, -1, -1, false});
    create_minimal_moe_gguf_and_k3lnk(dir, gguf_path, bad_nexp, {0, 0, -1, -1, false, 5});

    // Valid load: spot-check + warm preload + llama_decode, then full sweep + decode.
    verify_k3lnk_model_loads_and_decodes(gguf_path, valid_lnk, false);
    verify_k3lnk_model_loads_and_decodes(gguf_path, valid_lnk, true);

    auto expect_load_fail_gguf = [&](const std::string & model_path, const std::string & lnk_path, bool full_verify) {
        set_env_var("LLAMA_EXPERT_STORE", lnk_path.c_str());
        if (full_verify) set_env_var("LLAMA_EXPERT_STORE_VERIFY", "1");
        else unset_env_var("LLAMA_EXPERT_STORE_VERIFY");
        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        llama_model_ptr model(llama_model_load_from_file(model_path.c_str(), mp));
        bool rejected = (model == nullptr);
        if (model != nullptr) {
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx = 32;
            cp.n_batch = 8;
            cp.moe_cache_size = 64ULL << 20;
            llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
            rejected = (ctx == nullptr);
        }
        unset_env_var("LLAMA_EXPERT_STORE_VERIFY");
        unset_env_var("LLAMA_EXPERT_STORE");
        GGML_ASSERT(rejected);
    };
    auto expect_load_fail = [&](const std::string & lnk_path, bool full_verify) {
        expect_load_fail_gguf(gguf_path, lnk_path, full_verify);
    };

    // Anchor corruption fails spot check; non-anchor corruption fails full sweep; non-canonical layout, bad geometry & mismatched n_expert rejected.
    expect_load_fail(corr_anc, false);
    expect_load_fail(corr_non, true);
    expect_load_fail(bad_kern, false);
    expect_load_fail(bad_res, false);
    expect_load_fail(bad_nexp, false);

    // Reject malformed .k3lnk geometry (zero ffn_rows) and record_size overflow.
    const std::string bad_geom = (dir / "bad_geom.k3lnk").string();
    make_patched_copy(valid_lnk, bad_geom, [](std::vector<uint8_t> & buf) {
        put_u32_le(buf.data() + 192 + 20, 0); // layer 0 ffn_rows = 0
        for (int i = 0; i < 4; ++i) put_u64_le(buf.data() + 192 + 24 + i * 8, 0);
    });
    expect_load_fail(bad_geom, false);

    const std::string bad_ovf = (dir / "bad_ovf.k3lnk").string();
    make_patched_copy(valid_lnk, bad_ovf, [](std::vector<uint8_t> & buf) {
        put_u64_le(buf.data() + 192 + 48, UINT64_MAX); // layer 0 record_size overflow
    });
    expect_load_fail(bad_ovf, false);

    // Non-row-metadata types (F32) with swapped/scaled matrix dimensions (256x256 vs 128x512) share identical part
    // byte sizes and pass full digest verification, so binding must check dimensions on every layer of the group.
    {
        const std::string base_f32_path = (dir / "base_f32.gguf").string();
        auto write_f32_k3lnk = [&](const std::string & out_path,
                                   uint32_t l0_hcols, uint32_t l0_frows,
                                   uint32_t l1_hcols, uint32_t l1_frows) {
            const uint32_t n_layer = 2;
            const uint32_t n_expert = 4;
            const uint32_t hcols[2] = { l0_hcols, l1_hcols };
            const uint32_t frows[2] = { l0_frows, l1_frows };
            const size_t part_bytes = (size_t) l0_hcols * l0_frows * sizeof(float);
            GGML_ASSERT((size_t) l1_hcols * l1_frows * sizeof(float) == part_bytes);
            const size_t rec_len = 3 * part_bytes;

            const size_t total_records = (size_t) n_layer * n_expert;
            const size_t meta_bytes = 192 + (size_t) n_layer * 80 + total_records * (32 + 48);
            const uint64_t dev_off  = align_up_u64(meta_bytes, 64);
            const uint64_t host_off = align_up_u64(dev_off, 4096);
            const uint64_t total_sz = host_off + (uint64_t) total_records * rec_len;

            std::vector<uint8_t> lnk(total_sz, 0);
            memcpy(lnk.data(), "K3LNK\x00\x01\x00", 8);
            put_u64_le(lnk.data() + 8, 0x0fedcba987654321ULL);
            memcpy(lnk.data() + 72, "llama", 5);
            put_u32_le(lnk.data() + 104, n_layer);
            put_u32_le(lnk.data() + 108, n_expert);
            put_u32_le(lnk.data() + 112, 0);
            lnk[116] = 0;
            lnk[117] = 0;
            put_u64_le(lnk.data() + 128, dev_off);
            put_u64_le(lnk.data() + 136, host_off);
            put_u64_le(lnk.data() + 144, total_sz);
            put_u64_le(lnk.data() + 152, total_sz);
            put_u64_le(lnk.data() + 160, total_sz);

            uint8_t * lp = lnk.data() + 192;
            for (uint32_t l = 0; l < n_layer; ++l, lp += 80) {
                put_u32_le(lp + 0,  l);
                put_u32_le(lp + 4,  0); // GGML_TYPE_F32
                put_u32_le(lp + 8,  0);
                put_u32_le(lp + 12, 0);
                put_u32_le(lp + 16, hcols[l]);
                put_u32_le(lp + 20, frows[l]);
                put_u64_le(lp + 24, part_bytes);
                put_u64_le(lp + 32, part_bytes);
                put_u64_le(lp + 40, part_bytes);
                put_u64_le(lp + 48, rec_len);
                put_u64_le(lp + 56, rec_len);
            }

            auto hash_f32_matrix = [&](const uint8_t * data, uint32_t ncols, uint32_t nrows,
                                       uint32_t layer_id, uint32_t expert, uint64_t & out_anchor) {
                const size_t rb = (size_t) ncols * sizeof(float);
                const uint32_t arow = (uint32_t) (((uint64_t) layer_id * 131ULL + (uint64_t) expert * 17ULL) % nrows);
                uint64_t fold = 14695981039346656037ULL;
                out_anchor = 0;
                for (uint32_t r = 0; r < nrows; ++r) {
                    uint64_t rh = 14695981039346656037ULL;
                    const uint64_t p = 1099511628211ULL;
                    rh = (rh ^ (uint64_t) 0u) * p;
                    const uint8_t * row = data + (size_t) r * rb;
                    for (size_t i = 0; i < rb; ++i) {
                        rh = (rh ^ (uint64_t) row[i]) * p;
                    }
                    fold = (fold ^ rh) * p;
                    if (r == arow) {
                        out_anchor = rh;
                    }
                }
                return fold;
            };

            uint8_t * rp = lp;
            uint8_t * dp = lp + total_records * 32;
            const size_t n_floats_rec = rec_len / sizeof(float);
            std::vector<float> rec_floats(n_floats_rec);
            for (uint32_t l = 0; l < n_layer; ++l) {
                for (uint32_t ex = 0; ex < n_expert; ++ex) {
                    const size_t flat = (size_t) l * n_expert + ex;
                    const uint64_t foff = host_off + (uint64_t) flat * rec_len;
                    uint8_t * r_entry = rp + flat * 32;
                    put_u16_le(r_entry + 0, (uint16_t) l);
                    put_u16_le(r_entry + 2, (uint16_t) ex);
                    r_entry[4] = 1; // HostBank
                    r_entry[5] = 0;
                    put_u16_le(r_entry + 6, 0);
                    put_u64_le(r_entry + 8, foff);
                    put_u64_le(r_entry + 16, rec_len);
                    put_u64_le(r_entry + 24, 100 - ex * 10);

                    for (size_t idx = 0; idx < n_floats_rec; ++idx) {
                        rec_floats[idx] = ((int) ((idx + flat * 13) % 11) - 5) * 0.005f;
                    }
                    uint8_t * payload = lnk.data() + foff;
                    memcpy(payload, rec_floats.data(), rec_len);

                    uint64_t ag = 0, au = 0, ad = 0;
                    const uint64_t fg = hash_f32_matrix(payload,                  hcols[l], frows[l], l, ex, ag);
                    const uint64_t fu = hash_f32_matrix(payload + part_bytes,     hcols[l], frows[l], l, ex, au);
                    const uint64_t fd = hash_f32_matrix(payload + 2 * part_bytes, frows[l], hcols[l], l, ex, ad);

                    uint8_t * d_entry = dp + flat * 48;
                    put_u64_le(d_entry + 0,  fg);
                    put_u64_le(d_entry + 8,  fu);
                    put_u64_le(d_entry + 16, fd);
                    put_u64_le(d_entry + 24, ag);
                    put_u64_le(d_entry + 32, au);
                    put_u64_le(d_entry + 40, ad);
                }
            }

            std::ofstream out(out_path, std::ios::binary | std::ios::trunc);
            GGML_ASSERT(out.good());
            out.write((const char *) lnk.data(), (std::streamsize) lnk.size());
            GGML_ASSERT(out.good());
        };

        const std::string f32_good_lnk   = (dir / "f32_good.k3lnk").string();
        const std::string f32_bad_l0_lnk = (dir / "f32_bad_l0.k3lnk").string();
        const std::string f32_bad_l1_lnk = (dir / "f32_bad_l1.k3lnk").string();
        write_f32_k3lnk(f32_good_lnk,   256, 256, 256, 256);
        write_f32_k3lnk(f32_bad_l0_lnk, 128, 512, 128, 512);
        write_f32_k3lnk(f32_bad_l1_lnk, 256, 256, 128, 512);

        verify_k3lnk_model_loads_and_decodes(base_f32_path, f32_good_lnk, true);
        expect_load_fail_gguf(base_f32_path, f32_bad_l0_lnk, true);
        expect_load_fail_gguf(base_f32_path, f32_bad_l1_lnk, true);
    }

    // Embedded remote worker endpoints in .k3lnk must be ignored without LLAMA_EXPERT_STORE_K3LNK_WORKERS=1.
    {
        int srv_fd = socket(AF_INET, SOCK_STREAM, 0);
        GGML_ASSERT(srv_fd >= 0);
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = 0;
        GGML_ASSERT(bind(srv_fd, (const sockaddr *) &addr, sizeof(addr)) == 0);
        GGML_ASSERT(listen(srv_fd, 4) == 0);
        socklen_t alen = sizeof(addr);
        GGML_ASSERT(getsockname(srv_fd, (sockaddr *) &addr, &alen) == 0);
        const uint16_t port = ntohs(addr.sin_port);

        const std::string worker_lnk = (dir / "embedded_workers.k3lnk").string();
        create_minimal_moe_gguf_and_k3lnk(
            dir, gguf_path, worker_lnk,
            {0, 0, -1, -1, false, 0, true, "127.0.0.1:" + std::to_string(port)});

        set_env_var("LLAMA_EXPERT_STORE_SPLIT", "1");
        unset_env_var("LLAMA_EXPERT_STORE_K3LNK_WORKERS");
        verify_k3lnk_model_loads_and_decodes(gguf_path, worker_lnk, false);
        unset_env_var("LLAMA_EXPERT_STORE_SPLIT");

        pollfd pfd{ srv_fd, POLLIN, 0 };
        GGML_ASSERT(poll(&pfd, 1, 50) == 0);
        close(srv_fd);
    }
#else
    printf("  (skipping Linux-only expert_store .k3lnk runtime checks on this platform)\n");
#endif

    const std::string bad_row_gguf = (dir / "bad_row_mmap.gguf").string();
    size_t corrupt_off = 0;
    {
        gguf_context_ptr g(gguf_init_from_file(gguf_path.c_str(), {true, nullptr}));
        GGML_ASSERT(g != nullptr);
        const int tid = gguf_find_tensor(g.get(), "blk.0.ffn_gate_exps.weight");
        GGML_ASSERT(tid >= 0);
        corrupt_off = gguf_get_data_offset(g.get()) + gguf_get_tensor_offset(g.get(), tid) + kt_row_bytes(KT_IQ3, 256);
    }
    make_patched_copy(gguf_path, bad_row_gguf, [&](std::vector<uint8_t> & buf) {
        put_u32_le(buf.data() + corrupt_off, 0x7fc00000u); // qNaN scale on row 1 (past row 0)
    });
    {
        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        mp.load_mode = LLAMA_LOAD_MODE_MMAP;
        mp.check_tensors = true;
        llama_model_ptr bad_m(llama_model_load_from_file(bad_row_gguf.c_str(), mp));
        GGML_ASSERT(bad_m == nullptr);
    }
}

static ggml_backend_dev_t find_cuda_device() {
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), "CUDA") == 0) {
            return dev;
        }
    }
    return nullptr;
}

static void run_cuda_exact_for_type(ggml_backend_t cuda, ggml_type gtype, int wire_ty) {
    const int ncols = 512;
    const int nrows = 128; // matches 128-row MMQ tile
    const int n_exp = 4;
    const int rb = (int) kt_row_bytes(wire_ty, ncols);

    const std::vector<uint8_t> w_all = make_synthetic_kt_matrix(wire_ty, ncols, nrows * n_exp, 900 + wire_ty);

    // 1. 4-warp Dense MMVQ (ne11 = 1) -> 0 differing bytes vs host_ref_mmvq(..., 4)
    {
        std::vector<HostQ8Sub> y_sub;
        const std::vector<float> y_f32 = make_exact_q8_activations(ncols, 1, 910 + wire_ty, y_sub);

        ggml_init_params gp = { 8 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context_ptr ctx(ggml_init(gp));
        ggml_tensor * w = ggml_new_tensor_2d(ctx.get(), gtype, ncols, nrows);
        ggml_tensor * y = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, ncols, 1);
        ggml_tensor * dst = ggml_mul_mat(ctx.get(), w, y);
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), cuda));
        ggml_backend_tensor_set(w, w_all.data(), 0, (size_t) nrows * rb);
        ggml_backend_tensor_set(y, y_f32.data(), 0, y_f32.size() * sizeof(float));

        ggml_cgraph * gf = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(gf, dst);
        GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);

        std::vector<float> got(nrows), ref(nrows);
        ggml_backend_tensor_get(dst, got.data(), 0, got.size() * sizeof(float));
        for (int r = 0; r < nrows; ++r) {
            ref[r] = host_ref_mmvq(wire_ty, w_all.data() + (size_t) r * rb, ncols, y_sub.data(), 4);
        }
        GGML_ASSERT(check_exact_bytes("cuda_mmvq_4w", got.data(), ref.data(), nrows) == 0);

        // Repeat graph compute to exercise CUDA graph capture/replay paths with the L2 codebook.
        for (int rep = 0; rep < 2; ++rep) {
            std::fill(got.begin(), got.end(), 0.0f);
            GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(dst, got.data(), 0, got.size() * sizeof(float));
            GGML_ASSERT(check_exact_bytes("cuda_mmvq_4w_replay", got.data(), ref.data(), nrows) == 0);
        }

        // 1b. Fused 4-warp Dense MMVQ (gate + up + SWIGLU_CLAMP): exercises kt_dot_row_4warp back-to-back smem barrier.
        ggml_context_ptr ctxg(ggml_init({ 12 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true }));
        ggml_tensor * wg = ggml_new_tensor_2d(ctxg.get(), gtype, ncols, nrows);
        ggml_tensor * wu = ggml_new_tensor_2d(ctxg.get(), gtype, ncols, nrows);
        ggml_tensor * yg = ggml_new_tensor_2d(ctxg.get(), GGML_TYPE_F32, ncols, 1);
        ggml_tensor * mg = ggml_mul_mat(ctxg.get(), wg, yg);
        ggml_tensor * mu = ggml_mul_mat(ctxg.get(), wu, yg);
        ggml_tensor * fg = ggml_swiglu_clamp(ctxg.get(), mg, mu, 7.0f);
        ggml_backend_buffer_ptr bufg(ggml_backend_alloc_ctx_tensors(ctxg.get(), cuda));
        const uint8_t * wg_ptr = w_all.data();
        const uint8_t * wu_ptr = w_all.data() + (size_t) nrows * rb;
        ggml_backend_tensor_set(wg, wg_ptr, 0, (size_t) nrows * rb);
        ggml_backend_tensor_set(wu, wu_ptr, 0, (size_t) nrows * rb);
        ggml_backend_tensor_set(yg, y_f32.data(), 0, y_f32.size() * sizeof(float));

        ggml_cgraph * gfg = ggml_new_graph(ctxg.get());
        ggml_build_forward_expand(gfg, fg);
        GGML_ASSERT(ggml_backend_graph_compute(cuda, gfg) == GGML_STATUS_SUCCESS);

        std::vector<float> got_glu(nrows);
        ggml_backend_tensor_get(fg, got_glu.data(), 0, got_glu.size() * sizeof(float));
        for (int r = 0; r < nrows; ++r) {
            const float rg = host_ref_mmvq(wire_ty, wg_ptr + (size_t) r * rb, ncols, y_sub.data(), 4);
            const float ru = host_ref_mmvq(wire_ty, wu_ptr + (size_t) r * rb, ncols, y_sub.data(), 4);
            const float gv = std::fmin(rg, 7.0f);
            const float uv = std::fmax(std::fmin(ru, 7.0f), -7.0f);
            const float exp_val = (gv / (1.0f + std::exp(-gv))) * uv;
            GGML_ASSERT(std::fabs(got_glu[r] - exp_val) <= 1e-4f * std::max(1.0f, std::fabs(exp_val)));
        }
    }

    // 2. 1-warp MoE MMVQ (ne12 = 3, with invalid -1 slot + SWIGLU_CLAMP fusion / zero_slot)
    {
        const int n_tok = 3;
        const int n_used = 2;
        std::vector<HostQ8Sub> y_sub;
        const std::vector<float> y_f32 = make_exact_q8_activations(ncols, n_tok, 920 + wire_ty, y_sub);

        ggml_init_params gp = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context_ptr ctx(ggml_init(gp));
        ggml_tensor * w = ggml_new_tensor_3d(ctx.get(), gtype, ncols, nrows, n_exp);
        ggml_tensor * y = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, ncols, 1, n_tok);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_used, n_tok);
        ggml_tensor * dst = ggml_mul_mat_id(ctx.get(), w, y, ids);
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), cuda));
        ggml_backend_tensor_set(w, w_all.data(), 0, w_all.size());
        ggml_backend_tensor_set(y, y_f32.data(), 0, y_f32.size() * sizeof(float));
        const int32_t ids_vals[6] = { 2, 0, -1, 3, 1, 2 };
        ggml_backend_tensor_set(ids, ids_vals, 0, sizeof(ids_vals));

        ggml_cgraph * gf = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(gf, dst);
        GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);

        std::vector<float> got((size_t) nrows * n_used * n_tok), ref((size_t) nrows * n_used * n_tok, 0.0f);
        ggml_backend_tensor_get(dst, got.data(), 0, got.size() * sizeof(float));
        for (int t = 0; t < n_tok; ++t) {
            for (int s = 0; s < n_used; ++s) {
                const int ex = ids_vals[t * n_used + s];
                for (int r = 0; r < nrows; ++r) {
                    ref[(size_t) (t * n_used + s) * nrows + r] = ex < 0 ? 0.0f :
                        host_ref_mmvq(wire_ty, w_all.data() + ((size_t) ex * nrows + r) * rb,
                                      ncols, y_sub.data() + (size_t) t * (ncols / 32), 1);
                }
            }
        }
        GGML_ASSERT(check_exact_bytes("cuda_mmvq_1w_moe", got.data(), ref.data(), (int) got.size()) == 0);

        // Fused gate/up SwiGLU clamp + zero_slot (expert 3 cleared via op_params[8] = n_exp)
        ggml_context_ptr ctxf(ggml_init(gp));
        ggml_tensor * wf_up   = ggml_new_tensor_3d(ctxf.get(), gtype, ncols, nrows, n_exp);
        ggml_tensor * wf_gate = ggml_new_tensor_3d(ctxf.get(), gtype, ncols, nrows, n_exp);
        wf_up->op_params[8]   = n_exp;
        wf_gate->op_params[8] = n_exp;
        ggml_tensor * yf      = ggml_new_tensor_3d(ctxf.get(), GGML_TYPE_F32, ncols, 1, n_tok);
        ggml_tensor * idsf    = ggml_new_tensor_2d(ctxf.get(), GGML_TYPE_I32, n_used, n_tok);
        ggml_tensor * m_up    = ggml_mul_mat_id(ctxf.get(), wf_up, yf, idsf);
        ggml_tensor * m_gate  = ggml_mul_mat_id(ctxf.get(), wf_gate, yf, idsf);
        ggml_tensor * glu     = ggml_swiglu_clamp(ctxf.get(), m_gate, m_up, 7.0f);
        ggml_backend_buffer_ptr buff(ggml_backend_alloc_ctx_tensors(ctxf.get(), cuda));
        ggml_backend_tensor_set(wf_up, w_all.data(), 0, w_all.size());
        ggml_backend_tensor_set(wf_gate, w_all.data(), 0, w_all.size());
        ggml_backend_tensor_set(yf, y_f32.data(), 0, y_f32.size() * sizeof(float));
        ggml_backend_tensor_set(idsf, ids_vals, 0, sizeof(ids_vals));

        ggml_cgraph * gff = ggml_new_graph(ctxf.get());
        ggml_build_forward_expand(gff, glu);
        GGML_ASSERT(ggml_backend_graph_compute(cuda, gff) == GGML_STATUS_SUCCESS);
        std::vector<float> got_glu((size_t) nrows * n_used * n_tok);
        ggml_backend_tensor_get(glu, got_glu.data(), 0, got_glu.size() * sizeof(float));
        for (int t = 0; t < n_tok; ++t) {
            for (int s = 0; s < n_used; ++s) {
                const int ex = ids_vals[t * n_used + s];
                for (int r = 0; r < nrows; ++r) {
                    const float g = got_glu[(size_t) (t * n_used + s) * nrows + r];
                    if (ex < 0 || ex == n_exp - 1) {
                        GGML_ASSERT(f32_bits(g) == 0u);
                    } else {
                        const float v = host_ref_mmvq(wire_ty, w_all.data() + ((size_t) ex * nrows + r) * rb,
                                                      ncols, y_sub.data() + (size_t) t * (ncols / 32), 1);
                        const float gv = std::fmin(v, 7.0f);
                        const float uv = std::fmax(std::fmin(v, 7.0f), -7.0f);
                        const float exp_val = (gv / (1.0f + std::exp(-gv))) * uv;
                        GGML_ASSERT(std::fabs(g - exp_val) <= 1e-4f * std::max(1.0f, std::fabs(exp_val)));
                    }
                }
            }
        }

        // Fused routed + shared-expert SwiGLU clamp on a marked KT bank (regression for LLAMA_EXPERT_STORE_SPLIT_COLS=1).
        {
            const std::vector<uint8_t> w_gate_all = make_synthetic_kt_matrix(wire_ty, ncols, nrows * n_exp, 925 + wire_ty);
            const uint8_t * ws_up_ptr   = w_all.data() + (size_t) nrows * rb;
            const uint8_t * ws_gate_ptr = w_gate_all.data() + (size_t) 2 * nrows * rb;

            ggml_init_params gps = { 32 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
            ggml_context_ptr ctxs(ggml_init(gps));
            ggml_tensor * wf_up   = ggml_new_tensor_3d(ctxs.get(), gtype, ncols, nrows, n_exp);
            ggml_tensor * wf_gate = ggml_new_tensor_3d(ctxs.get(), gtype, ncols, nrows, n_exp);
            wf_up->op_params[8]   = n_exp;
            wf_gate->op_params[8] = n_exp;
            ggml_tensor * ws_up   = ggml_new_tensor_2d(ctxs.get(), gtype, ncols, nrows);
            ggml_tensor * ws_gate = ggml_new_tensor_2d(ctxs.get(), gtype, ncols, nrows);
            ggml_tensor * x2d     = ggml_new_tensor_2d(ctxs.get(), GGML_TYPE_F32, ncols, n_tok);
            ggml_tensor * y3d     = ggml_reshape_3d(ctxs.get(), x2d, ncols, 1, n_tok);
            ggml_tensor * idsf    = ggml_new_tensor_2d(ctxs.get(), GGML_TYPE_I32, n_used, n_tok);

            ggml_tensor * r_gate = ggml_mul_mat_id(ctxs.get(), wf_gate, y3d, idsf);
            ggml_tensor * r_up   = ggml_mul_mat_id(ctxs.get(), wf_up,   y3d, idsf);
            ggml_tensor * routed = ggml_swiglu_clamp(ctxs.get(), r_gate, r_up, 7.0f);

            ggml_tensor * s_gate = ggml_mul_mat(ctxs.get(), ws_gate, x2d);
            ggml_tensor * s_up   = ggml_mul_mat(ctxs.get(), ws_up,   x2d);
            ggml_tensor * shared = ggml_swiglu_clamp(ctxs.get(), s_gate, s_up, 7.0f);

            ggml_backend_buffer_ptr bufs(ggml_backend_alloc_ctx_tensors(ctxs.get(), cuda));
            GGML_ASSERT(bufs != nullptr);
            ggml_backend_tensor_set(wf_up,   w_all.data(),      0, w_all.size());
            ggml_backend_tensor_set(wf_gate, w_gate_all.data(), 0, w_gate_all.size());
            ggml_backend_tensor_set(ws_up,   ws_up_ptr,         0, (size_t) nrows * rb);
            ggml_backend_tensor_set(ws_gate, ws_gate_ptr,       0, (size_t) nrows * rb);
            ggml_backend_tensor_set(x2d,     y_f32.data(),      0, y_f32.size() * sizeof(float));
            ggml_backend_tensor_set(idsf,    ids_vals,          0, sizeof(ids_vals));

            ggml_cgraph * gfs = ggml_new_graph(ctxs.get());
            ggml_build_forward_expand(gfs, routed);
            ggml_build_forward_expand(gfs, shared);
            GGML_ASSERT(ggml_graph_n_nodes(gfs) == 7);
            GGML_ASSERT(ggml_backend_graph_compute(cuda, gfs) == GGML_STATUS_SUCCESS);

            std::vector<float> got_routed((size_t) nrows * n_used * n_tok);
            ggml_backend_tensor_get(routed, got_routed.data(), 0, got_routed.size() * sizeof(float));
            for (int t = 0; t < n_tok; ++t) {
                for (int s = 0; s < n_used; ++s) {
                    const int ex = ids_vals[t * n_used + s];
                    for (int r = 0; r < nrows; ++r) {
                        const float g = got_routed[(size_t) (t * n_used + s) * nrows + r];
                        if (ex < 0 || ex == n_exp - 1) {
                            GGML_ASSERT(f32_bits(g) == 0u);
                        } else {
                            const float rg = host_ref_mmvq(
                                wire_ty, w_gate_all.data() + ((size_t) ex * nrows + r) * rb,
                                ncols, y_sub.data() + (size_t) t * (ncols / 32), 1);
                            const float ru = host_ref_mmvq(
                                wire_ty, w_all.data() + ((size_t) ex * nrows + r) * rb,
                                ncols, y_sub.data() + (size_t) t * (ncols / 32), 1);
                            const float gv = std::fmin(rg, 7.0f);
                            const float uv = std::fmax(std::fmin(ru, 7.0f), -7.0f);
                            const float exp_val = (gv / (1.0f + std::exp(-gv))) * uv;
                            GGML_ASSERT(std::fabs(g - exp_val) <= 1e-4f * std::max(1.0f, std::fabs(exp_val)));
                        }
                    }
                }
            }

            std::vector<float> got_shared((size_t) nrows * n_tok);
            ggml_backend_tensor_get(shared, got_shared.data(), 0, got_shared.size() * sizeof(float));
            for (int t = 0; t < n_tok; ++t) {
                for (int r = 0; r < nrows; ++r) {
                    const float g = got_shared[(size_t) t * nrows + r];
                    const float sg = host_ref_mmvq(
                        wire_ty, ws_gate_ptr + (size_t) r * rb,
                        ncols, y_sub.data() + (size_t) t * (ncols / 32), 1);
                    const float su = host_ref_mmvq(
                        wire_ty, ws_up_ptr + (size_t) r * rb,
                        ncols, y_sub.data() + (size_t) t * (ncols / 32), 1);
                    const float gv = std::fmin(sg, 7.0f);
                    const float uv = std::fmax(std::fmin(su, 7.0f), -7.0f);
                    const float exp_val = (gv / (1.0f + std::exp(-gv))) * uv;
                    GGML_ASSERT(std::fabs(g - exp_val) <= 1e-4f * std::max(1.0f, std::fabs(exp_val)));
                }
            }
        }
    }

    // 3. Tiled / Stream-K MMQ (ne11 = 12 triggers stream-K under NSM=48: ntiles=2, waves=1, eff=4% < 90%)
    {
        set_env_var("GGML_CUDA_KT_MMQ_NSM", "48");
        const int ne11 = 12;
        std::vector<HostQ8Sub> y_sub;
        const std::vector<float> y_f32 = make_exact_q8_activations(ncols, ne11, 930 + wire_ty, y_sub);

        ggml_init_params gp = { 8 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context_ptr ctx(ggml_init(gp));
        ggml_tensor * w = ggml_new_tensor_2d(ctx.get(), gtype, ncols, nrows);
        ggml_tensor * y = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, ncols, ne11);
        ggml_tensor * dst = ggml_mul_mat(ctx.get(), w, y);
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), cuda));
        ggml_backend_tensor_set(w, w_all.data(), 0, (size_t) nrows * rb);
        ggml_backend_tensor_set(y, y_f32.data(), 0, y_f32.size() * sizeof(float));

        ggml_cgraph * gf = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(gf, dst);
        GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);

        std::vector<float> got((size_t) nrows * ne11), ref((size_t) nrows * ne11);
        ggml_backend_tensor_get(dst, got.data(), 0, got.size() * sizeof(float));
        bool saw_split = false;
        for (int col = 0; col < ne11; ++col) {
            for (int r = 0; r < nrows; ++r) {
                const HostMmqPlan plan = host_make_mmq_plan(ne11, 1, 0, r / 128, col, nrows, ncols / KT_QK, 48);
                if (plan.n > 1) saw_split = true;
                ref[(size_t) col * nrows + r] = host_ref_mmq(
                    wire_ty, w_all.data() + (size_t) r * rb, y_sub.data() + (size_t) col * (ncols / 32), plan);
            }
        }
        GGML_ASSERT(saw_split);
        GGML_ASSERT(check_exact_bytes("cuda_mmq_streamk", got.data(), ref.data(), (int) got.size()) == 0);

        // Fused dense SwiGLU clamp over parallel stream-K partitions.
        {
            ggml_init_params gpf = { 12 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
            ggml_context_ptr ctxf(ggml_init(gpf));
            ggml_tensor * wu   = ggml_new_tensor_2d(ctxf.get(), gtype, ncols, nrows);
            ggml_tensor * wg   = ggml_new_tensor_2d(ctxf.get(), gtype, ncols, nrows);
            ggml_tensor * yf   = ggml_new_tensor_2d(ctxf.get(), GGML_TYPE_F32, ncols, ne11);
            ggml_tensor * m_u  = ggml_mul_mat(ctxf.get(), wu, yf);
            ggml_tensor * m_g  = ggml_mul_mat(ctxf.get(), wg, yf);
            ggml_tensor * glu  = ggml_swiglu_clamp(ctxf.get(), m_g, m_u, 7.0f);
            ggml_backend_buffer_ptr buff(ggml_backend_alloc_ctx_tensors(ctxf.get(), cuda));
            ggml_backend_tensor_set(wu, w_all.data(), 0, (size_t) nrows * rb);
            ggml_backend_tensor_set(wg, w_all.data(), 0, (size_t) nrows * rb);
            ggml_backend_tensor_set(yf, y_f32.data(), 0, y_f32.size() * sizeof(float));

            ggml_cgraph * gff = ggml_new_graph(ctxf.get());
            ggml_build_forward_expand(gff, glu);
            GGML_ASSERT(ggml_backend_graph_compute(cuda, gff) == GGML_STATUS_SUCCESS);

            std::vector<float> got_glu((size_t) nrows * ne11);
            ggml_backend_tensor_get(glu, got_glu.data(), 0, got_glu.size() * sizeof(float));
            for (size_t i = 0; i < got_glu.size(); ++i) {
                const float v = ref[i];
                const float gv = std::fmin(v, 7.0f);
                const float uv = std::fmax(std::fmin(v, 7.0f), -7.0f);
                const float exp_val = (gv / (1.0f + std::exp(-gv))) * uv;
                GGML_ASSERT(std::fabs(got_glu[i] - exp_val) <= 1e-4f * std::max(1.0f, std::fabs(exp_val)));
            }
        }
        unset_env_var("GGML_CUDA_KT_MMQ_NSM");
    }

    // 4. Batched MoE MMQ (ne12 = 12 -> > MMVQ_MAX_BATCH_SIZE)
    {
        const int n_tok = 12;
        const int n_used = 2;
        std::vector<HostQ8Sub> y_sub;
        const std::vector<float> y_f32 = make_exact_q8_activations(ncols, n_tok, 940 + wire_ty, y_sub);

        ggml_init_params gp = { 8 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context_ptr ctx(ggml_init(gp));
        ggml_tensor * w = ggml_new_tensor_3d(ctx.get(), gtype, ncols, nrows, n_exp);
        ggml_tensor * y = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, ncols, 1, n_tok);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_used, n_tok);
        ggml_tensor * dst = ggml_mul_mat_id(ctx.get(), w, y, ids);
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), cuda));
        ggml_backend_tensor_set(w, w_all.data(), 0, w_all.size());
        ggml_backend_tensor_set(y, y_f32.data(), 0, y_f32.size() * sizeof(float));
        std::vector<int32_t> ids_vals((size_t) n_used * n_tok);
        for (int i = 0; i < n_used * n_tok; ++i) ids_vals[i] = (i == 5) ? -1 : (i % n_exp);
        ggml_backend_tensor_set(ids, ids_vals.data(), 0, ids_vals.size() * sizeof(int32_t));

        ggml_cgraph * gf = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(gf, dst);
        GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);

        std::vector<float> got((size_t) nrows * n_used * n_tok), ref((size_t) nrows * n_used * n_tok, 0.0f);
        ggml_backend_tensor_get(dst, got.data(), 0, got.size() * sizeof(float));
        HostMmqPlan full{};
        full.n = 1; full.k0[0] = 0; full.k1[0] = ncols / KT_QK;
        for (int t = 0; t < n_tok; ++t) {
            for (int s = 0; s < n_used; ++s) {
                const int ex = ids_vals[t * n_used + s];
                for (int r = 0; r < nrows; ++r) {
                    ref[(size_t) (t * n_used + s) * nrows + r] = ex < 0 ? 0.0f :
                        host_ref_mmq(wire_ty, w_all.data() + ((size_t) ex * nrows + r) * rb,
                                     y_sub.data() + (size_t) t * (ncols / 32), full);
                }
            }
        }
        GGML_ASSERT(check_exact_bytes("cuda_mmq_moe", got.data(), ref.data(), (int) got.size()) == 0);
    }

    // 5. GET_ROWS (F32) & cuBLAS dequant fallback (GGML_CUDA_KT_FORCE_CUBLAS=1)
    {
        ggml_init_params gp = { 8 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context_ptr ctx(ggml_init(gp));
        ggml_tensor * w = ggml_new_tensor_2d(ctx.get(), gtype, ncols, nrows);
        ggml_tensor * ri = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 3);
        ggml_tensor * gr = ggml_get_rows(ctx.get(), w, ri);
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), cuda));
        ggml_backend_tensor_set(w, w_all.data(), 0, (size_t) nrows * rb);
        const int32_t rv[3] = { 0, 5, 127 };
        ggml_backend_tensor_set(ri, rv, 0, sizeof(rv));

        ggml_cgraph * gf = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(gf, gr);
        GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);

        std::vector<float> got((size_t) 3 * ncols), ref((size_t) 3 * ncols);
        ggml_backend_tensor_get(gr, got.data(), 0, got.size() * sizeof(float));
        for (int i = 0; i < 3; ++i) {
            kt_dequant_row_ref(wire_ty, w_all.data() + (size_t) rv[i] * rb, (size_t) ncols, ref.data() + (size_t) i * ncols);
        }
        GGML_ASSERT(check_exact_bytes("cuda_get_rows", got.data(), ref.data(), (int) got.size()) == 0);
    }
    {
        set_env_var("GGML_CUDA_KT_FORCE_CUBLAS", "1");
        const int ne11 = 16;
        std::vector<HostQ8Sub> y_sub;
        const std::vector<float> y_f32 = make_exact_q8_activations(ncols, ne11, 950 + wire_ty, y_sub);

        ggml_init_params gp = { 8 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context_ptr ctx(ggml_init(gp));
        ggml_tensor * w = ggml_new_tensor_2d(ctx.get(), gtype, ncols, nrows);
        ggml_tensor * y = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, ncols, ne11);
        ggml_tensor * dst = ggml_mul_mat(ctx.get(), w, y);
        ggml_prec_set_acc(dst, GGML_PREC_F32);
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), cuda));
        ggml_backend_tensor_set(w, w_all.data(), 0, (size_t) nrows * rb);
        ggml_backend_tensor_set(y, y_f32.data(), 0, y_f32.size() * sizeof(float));

        ggml_cgraph * gf = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(gf, dst);
        GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
        unset_env_var("GGML_CUDA_KT_FORCE_CUBLAS");

        std::vector<float> got((size_t) nrows * ne11), deq(ncols);
        ggml_backend_tensor_get(dst, got.data(), 0, got.size() * sizeof(float));
        double sum_err2 = 0.0;
        double sum_ref2 = 0.0;
        for (int col = 0; col < ne11; ++col) {
            for (int r = 0; r < nrows; ++r) {
                kt_dequant_row_ref(wire_ty, w_all.data() + (size_t) r * rb, (size_t) ncols, deq.data());
                double ref = 0.0;
                double ref_l1 = 0.0;
                for (int k = 0; k < ncols; ++k) {
                    const double prod = (double) deq[k] * (double) y_f32[(size_t) col * ncols + k];
                    ref += prod;
                    ref_l1 += std::fabs(prod);
                }
                const float g = got[(size_t) col * nrows + r];
                const double err = std::fabs((double) g - ref);
                // cuBLAS handles run with CUBLAS_TF32_TENSOR_OP_MATH (~2^-10 mantissa); forward dot error scales with L1 norm.
                if (!(err <= 2e-3 * std::max(1.0, ref_l1))) {
                    fprintf(stderr, "  [cuda_cublas ty=%d] diff @(%d,%d): got=%.9g ref=%.9g l1=%.9g (abs=%.9g)\n",
                            wire_ty, col, r, g, ref, ref_l1, err);
                    GGML_ASSERT(false);
                }
                sum_err2 += err * err;
                sum_ref2 += ref * ref;
            }
        }
        const double nmse = sum_err2 / std::max(1.0, sum_ref2);
        GGML_ASSERT(nmse <= 1e-5);
    }
    {
        // Also ensure GGML_CUDA_KT_FORCE_CUBLAS=1 routes small-batch MUL_MAT_ID (ne2 <= 8) via cuBLAS dequant fallback.
        set_env_var("GGML_CUDA_KT_FORCE_CUBLAS", "1");
        const int n_tok = 2;
        const int n_used = 2;
        std::vector<HostQ8Sub> y_sub;
        const std::vector<float> y_f32 = make_exact_q8_activations(ncols, n_tok, 960 + wire_ty, y_sub);

        ggml_init_params gp = { 8 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context_ptr ctx(ggml_init(gp));
        ggml_tensor * w = ggml_new_tensor_3d(ctx.get(), gtype, ncols, nrows, n_exp);
        ggml_tensor * y = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, ncols, 1, n_tok);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_used, n_tok);
        ggml_tensor * dst = ggml_mul_mat_id(ctx.get(), w, y, ids);
        ggml_prec_set_acc(dst, GGML_PREC_F32);
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), cuda));
        ggml_backend_tensor_set(w, w_all.data(), 0, w_all.size());
        ggml_backend_tensor_set(y, y_f32.data(), 0, y_f32.size() * sizeof(float));
        const int32_t ids_vals[4] = { 2, 0, -1, 3 };
        ggml_backend_tensor_set(ids, ids_vals, 0, sizeof(ids_vals));

        ggml_cgraph * gf = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(gf, dst);
        GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
        unset_env_var("GGML_CUDA_KT_FORCE_CUBLAS");

        std::vector<float> got((size_t) nrows * n_used * n_tok), deq(ncols);
        ggml_backend_tensor_get(dst, got.data(), 0, got.size() * sizeof(float));
        double sum_err2 = 0.0;
        double sum_ref2 = 0.0;
        for (int t = 0; t < n_tok; ++t) {
            for (int s = 0; s < n_used; ++s) {
                const int ex = ids_vals[t * n_used + s];
                for (int r = 0; r < nrows; ++r) {
                    const float g = got[(size_t) (t * n_used + s) * nrows + r];
                    if (ex < 0) {
                        GGML_ASSERT(f32_bits(g) == 0u);
                    } else {
                        kt_dequant_row_ref(wire_ty, w_all.data() + ((size_t) ex * nrows + r) * rb, (size_t) ncols, deq.data());
                        double ref = 0.0;
                        double ref_l1 = 0.0;
                        for (int k = 0; k < ncols; ++k) {
                            const double prod = (double) deq[k] * (double) y_f32[(size_t) t * ncols + k];
                            ref += prod;
                            ref_l1 += std::fabs(prod);
                        }
                        const double err = std::fabs((double) g - ref);
                        GGML_ASSERT(err <= 2e-3 * std::max(1.0, ref_l1));
                        sum_err2 += err * err;
                        sum_ref2 += ref * ref;
                    }
                }
            }
        }
        GGML_ASSERT(sum_err2 / std::max(1.0, sum_ref2) <= 1e-5);
    }

    // 6. Strided KT row DUP/CONT on CUDA (2D memcpy + multi-stride kernel) and supports_op guards
    {
        ggml_init_params gp = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context_ptr ctx(ggml_init(gp));
        ggml_tensor * w2d     = ggml_new_tensor_2d(ctx.get(), gtype, ncols, 6);
        ggml_tensor * view_2d = ggml_view_2d(ctx.get(), w2d, ncols, 3, (size_t) 2 * rb, 0);
        ggml_tensor * dup_2d  = ggml_dup(ctx.get(), view_2d);

        ggml_tensor * w3d     = ggml_new_tensor_3d(ctx.get(), gtype, ncols, 4, 4);
        ggml_tensor * view_3d = ggml_view_3d(ctx.get(), w3d, ncols, 2, 2, (size_t) 2 * rb, (size_t) 8 * rb, (size_t) rb);
        ggml_tensor * cont_3d = ggml_cont(ctx.get(), view_3d);

        ggml_tensor * dst_f32 = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, ncols, 3);
        ggml_tensor * bad_cpy = ggml_cpy(ctx.get(), view_2d, dst_f32);
        ggml_tensor * cat_d0  = ggml_concat(ctx.get(), w2d, w2d, 0);

        ggml_backend_dev_t cuda_dev = ggml_backend_get_device(cuda);
        GGML_ASSERT( ggml_backend_dev_supports_op(cuda_dev, dup_2d));
        GGML_ASSERT( ggml_backend_dev_supports_op(cuda_dev, cont_3d));
        GGML_ASSERT(!ggml_backend_dev_supports_op(cuda_dev, bad_cpy));
        GGML_ASSERT(!ggml_backend_dev_supports_op(cuda_dev, cat_d0));

        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), cuda));
        GGML_ASSERT(buf != nullptr);
        ggml_backend_tensor_set(w2d, w_all.data(), 0, (size_t) 6 * rb);
        ggml_backend_tensor_set(w3d, w_all.data(), 0, (size_t) 16 * rb);

        ggml_cgraph * gf = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(gf, dup_2d);
        ggml_build_forward_expand(gf, cont_3d);
        GGML_ASSERT(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);

        std::vector<uint8_t> got_2d((size_t) 3 * rb);
        ggml_backend_tensor_get(dup_2d, got_2d.data(), 0, got_2d.size());
        for (size_t r = 0; r < 3; ++r) {
            GGML_ASSERT(memcmp(got_2d.data() + r * rb, w_all.data() + (2 * r) * rb, rb) == 0);
        }

        std::vector<uint8_t> got_3d((size_t) 4 * rb);
        ggml_backend_tensor_get(cont_3d, got_3d.data(), 0, got_3d.size());
        const size_t src_idx[4] = { 1, 3, 9, 11 };
        for (size_t r = 0; r < 4; ++r) {
            GGML_ASSERT(memcmp(got_3d.data() + r * rb, w_all.data() + src_idx[r] * rb, rb) == 0);
        }
    }
}

static void test_cuda_exactness(const char * self_exe, const std::filesystem::path & dir) {
    (void) self_exe;
    (void) dir;
    ggml_backend_dev_t dev = find_cuda_device();
    if (!dev) {
        printf("[5/5] No CUDA device present; skipping GPU checks.\n");
        return;
    }
    printf("[5/5] Checking live CUDA bit-exactness (0 differing bytes vs float-tree ref)...\n");
    ggml_backend_t cuda = ggml_backend_dev_init(dev, nullptr);
    GGML_ASSERT(cuda != nullptr);
    run_cuda_exact_for_type(cuda, GGML_TYPE_IQ3_KT, KT_IQ3);
    run_cuda_exact_for_type(cuda, GGML_TYPE_IQ4_KT, KT_IQ4);
    ggml_backend_free(cuda);

#if defined(__linux__)
    // split_cols and exact_cols in mmvq.cu are cached in function-local statics on first use,
    // so verify LLAMA_EXPERT_STORE_SPLIT_COLS=1 without GGML_CUDA_EXACT_COLS in a fresh process.
    if (getenv("LLAMA_EXPERT_STORE_SPLIT_COLS") == nullptr) {
        auto run_subcheck = [&](const char * flag, const char * arg_val, const char * split_cols_val) {
            fflush(nullptr);
            const pid_t pid = fork();
            GGML_ASSERT(pid >= 0);
            if (pid == 0) {
                if (split_cols_val != nullptr) {
                    set_env_var("LLAMA_EXPERT_STORE_SPLIT_COLS", split_cols_val);
                } else {
                    unset_env_var("LLAMA_EXPERT_STORE_SPLIT_COLS");
                }
                unset_env_var("GGML_CUDA_EXACT_COLS");
                if (arg_val != nullptr) {
                    execl("/proc/self/exe", self_exe ? self_exe : "test-kt-k3lnk", flag, arg_val, (char *) nullptr);
                } else {
                    execl("/proc/self/exe", self_exe ? self_exe : "test-kt-k3lnk", flag, (char *) nullptr);
                }
                _exit(127);
            }
            int wstatus = 0;
            pid_t waited = 0;
            do {
                waited = waitpid(pid, &wstatus, 0);
            } while (waited == -1 && errno == EINTR);
            GGML_ASSERT(waited == pid);
            GGML_ASSERT(WIFEXITED(wstatus) && WEXITSTATUS(wstatus) == 0);
        };
        run_subcheck("--cuda-split-cols-check", nullptr, "1");
        const std::string dir_str = dir.string();
        run_subcheck("--cuda-remote-striping", dir_str.c_str(), nullptr);
    }
#endif
}

int main(int argc, char ** argv) {
    ggml_backend_load_all();

    if (argc == 2 && strcmp(argv[1], "--cuda-split-cols-check") == 0) {
        test_cuda_exactness(argv[0], {});
        return 0;
    }

    if (argc == 3 && strcmp(argv[1], "--cuda-remote-striping") == 0) {
#if defined(__linux__)
        run_cuda_remote_mirror_striping_child(std::filesystem::path(argv[2]));
#endif
        return 0;
    }

    if (argc == 4 && strcmp(argv[1], "--emit-interop-fixture") == 0) {
        TempDirGuard dir_guard;
        create_minimal_moe_gguf_and_k3lnk(dir_guard.dir, argv[2], argv[3], {});
        printf("Emitted interop fixture GGUF '%s' and .k3lnk '%s'.\n", argv[2], argv[3]);
        return 0;
    }

    if (argc == 4 && strcmp(argv[1], "--verify-external-k3lnk") == 0) {
#if defined(__linux__)
        printf("Verifying external .k3lnk '%s' with GGUF '%s'...\n", argv[2], argv[3]);
        verify_k3lnk_model_loads_and_decodes(argv[3], argv[2], true);
        printf("External .k3lnk verification OK.\n");
        return 0;
#else
        fprintf(stderr, "--verify-external-k3lnk is only supported on Linux.\n");
        return 1;
#endif
    }

    TempDirGuard dir_guard;
    test_type_traits_and_validation();
    test_gguf_wire_roundtrip(dir_guard.dir);
    test_cpu_ops();
    test_cli_and_k3lnk_model_e2e(dir_guard.dir);
    test_cuda_exactness(argv[0], dir_guard.dir);

    printf("ALL test-kt-k3lnk checks PASSED.\n");
    return 0;
}
