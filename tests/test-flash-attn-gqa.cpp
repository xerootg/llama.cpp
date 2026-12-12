// Checks that the CPU flash attention GQA-grouped path (query heads that share a K/V head walk the
// keys together) gives bit-identical results to the one-head-at-a-time path (GGML_CPU_FA_GQA=0),
// for the split-KV decode path and the row-parallel path, with and without mask (shared or per query
// head), sinks, ALiBi and logit softcapping, for several K/V types and thread counts.

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#if defined(_WIN32)
static void set_env(const char * name, const char * value) { _putenv_s(name, value); }
#else
static void set_env(const char * name, const char * value) { setenv(name, value, 1); }
#endif

struct fa_case {
    int64_t   D_k;
    int64_t   D_v;
    int64_t   n_head_kv;
    int64_t   n_grp;     // query heads per K/V head
    int64_t   n_q;       // query rows
    int64_t   n_kv;
    int64_t   ne3;
    ggml_type type_k;
    ggml_type type_v;
    int       mask;      // 0: none, 1: one mask for all heads, 2: one mask per query head
    bool      sinks;
    float     max_bias;
    float     softcap;
};

static void fill_rand(ggml_tensor * t, std::mt19937 & rng) {
    const int64_t n = ggml_nelements(t);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> f(n);
    for (auto & x : f) {
        x = dist(rng);
    }
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(t, f.data(), 0, ggml_nbytes(t));
        return;
    }
    std::vector<uint8_t> q(ggml_nbytes(t));
    if (t->type == GGML_TYPE_F16) {
        ggml_fp32_to_fp16_row(f.data(), (ggml_fp16_t *) q.data(), n);
    } else {
        ggml_quantize_chunk(t->type, f.data(), q.data(), 0, n/t->ne[0], t->ne[0], nullptr);
    }
    ggml_backend_tensor_set(t, q.data(), 0, q.size());
}

// About a quarter of the keys masked out, the rest with a small bias. With one mask per query head, fixed
// stripes also make the heads of a group disagree: keys masked for every head, keys seen only by the later
// heads of the group, and keys seen only by every other head.
static void fill_mask(ggml_tensor * t, std::mt19937 & rng, int64_t n_grp) {
    const int64_t n = ggml_nelements(t);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<ggml_fp16_t> m(n);
    for (int64_t i = 0; i < n; ++i) {
        const float   r  = dist(rng);
        const int64_t ic = i % t->ne[0];
        const int64_t g  = (i / (t->ne[0]*t->ne[1])) % t->ne[2] % n_grp;
        bool masked = r < -0.5f;
        if (t->ne[2] > 1) {
            if (ic % 11 == 0) {
                masked = true;
            } else if (ic % 7 == 0) {
                masked = g < n_grp/2;
            } else if (ic % 5 == 0) {
                masked = g % 2 == 1;
            }
        }
        m[i] = ggml_fp32_to_fp16(masked ? -INFINITY : 0.25f*r);
    }
    ggml_backend_tensor_set(t, m.data(), 0, ggml_nbytes(t));
}

// resolved through the registry: with GGML_BACKEND_DL the CPU backend is a runtime-loaded module
static void cpu_set_n_threads(ggml_backend_t backend, int n_threads) {
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    auto set_n_threads = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
    if (!set_n_threads) {
        fprintf(stderr, "ggml_backend_set_n_threads not available\n");
        exit(1);
    }
    set_n_threads(backend, n_threads);
}

static bool run_case(ggml_backend_t backend, const fa_case & c, int n_threads) {
    std::mt19937 rng(1234);

    const int64_t n_head = c.n_head_kv*c.n_grp;

    ggml_init_params ip = { 64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.D_k, c.n_q,  n_head,      c.ne3);
    ggml_tensor * k = ggml_new_tensor_4d(ctx, c.type_k,      c.D_k, c.n_kv, c.n_head_kv, c.ne3);
    ggml_tensor * v = ggml_new_tensor_4d(ctx, c.type_v,      c.D_v, c.n_kv, c.n_head_kv, c.ne3);
    const int64_t n_mask_heads = c.mask == 2 ? n_head : 1;
    ggml_tensor * m = c.mask  ? ggml_new_tensor_4d(ctx, GGML_TYPE_F16, c.n_kv, c.n_q, n_mask_heads, c.ne3) : nullptr;
    ggml_tensor * s = c.sinks ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_head) : nullptr;

    ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f/sqrtf((float) c.D_k), c.max_bias, c.softcap);
    ggml_flash_attn_ext_set_sinks(out, s);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);

    fill_rand(q, rng);
    fill_rand(k, rng);
    fill_rand(v, rng);
    if (m) {
        fill_mask(m, rng, c.n_grp);
    }
    if (s) {
        fill_rand(s, rng);
    }

    cpu_set_n_threads(backend, n_threads);

    std::vector<float> ref(ggml_nelements(out));
    std::vector<float> grp(ggml_nelements(out));

    set_env("GGML_CPU_FA_GQA", "0");
    ggml_backend_graph_compute(backend, gf);
    ggml_backend_tensor_get(out, ref.data(), 0, ggml_nbytes(out));

    set_env("GGML_CPU_FA_GQA", "1");
    ggml_backend_graph_compute(backend, gf);
    ggml_backend_tensor_get(out, grp.data(), 0, ggml_nbytes(out));

    const bool ok = memcmp(ref.data(), grp.data(), ref.size()*sizeof(float)) == 0;

    int64_t n_diff = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        n_diff += memcmp(&ref[i], &grp[i], sizeof(float)) != 0;
    }

    printf("  D=%lld/%lld kv_heads=%lld grp=%lld n_q=%lld n_kv=%lld ne3=%lld K=%s V=%s mask=%d sinks=%d alibi=%g softcap=%g threads=%d: %s",
           (long long) c.D_k, (long long) c.D_v, (long long) c.n_head_kv, (long long) c.n_grp, (long long) c.n_q,
           (long long) c.n_kv, (long long) c.ne3, ggml_type_name(c.type_k), ggml_type_name(c.type_v),
           c.mask, c.sinks, c.max_bias, c.softcap, n_threads, ok ? "OK\n" : "FAIL");
    if (!ok) {
        printf(" (%lld of %zu values differ)\n", (long long) n_diff, ref.size());
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);

    return ok;
}

int main(void) {
    ggml_backend_load_all();
    ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!backend) {
        fprintf(stderr, "failed to initialize the CPU backend\n");
        return 1;
    }

    std::vector<fa_case> cases;

    const ggml_type kv_types[][2] = {
        { GGML_TYPE_F16,  GGML_TYPE_F16  },
        { GGML_TYPE_F32,  GGML_TYPE_F32  },
        { GGML_TYPE_Q8_0, GGML_TYPE_Q8_0 },
        { GGML_TYPE_Q4_0, GGML_TYPE_Q4_0 },
        { GGML_TYPE_F16,  GGML_TYPE_Q8_0 },
    };

    // n_head_kv, n_grp: Qwen3-style 4x6, 2x8, MQA with more heads than one pass takes, odd group, no GQA
    const int64_t heads[][2] = { { 4, 6 }, { 2, 8 }, { 1, 12 }, { 3, 3 }, { 4, 1 } };

    for (const auto & t : kv_types) {
        for (const auto & h : heads) {
            for (int64_t n_q : { 1, 2, 3, 7 }) {
                for (int64_t n_kv : { 96, 640 }) {
                    cases.push_back({ 128, 128, h[0], h[1], n_q, n_kv, 1, t[0], t[1], true, false, 0.0f, 0.0f });
                }
            }
        }
        // Qwen3.x full-attention shape, decode at a depth that takes the split-KV path
        cases.push_back({ 256, 256, 4, 6, 1, 1536, 1, t[0], t[1], true,  false, 0.0f, 0.0f });
        cases.push_back({ 256, 256, 4, 6, 2, 1536, 1, t[0], t[1], true,  false, 0.0f, 0.0f });
        // no mask, sinks, ALiBi, softcap, broadcast over dim 3, different K and V head sizes
        cases.push_back({ 128, 128, 4, 6, 1, 700,  1, t[0], t[1], false, false, 0.0f, 0.0f });
        cases.push_back({ 128, 128, 4, 6, 1, 700,  1, t[0], t[1], true,  true,  0.0f, 0.0f });
        cases.push_back({ 128, 128, 4, 6, 2, 300,  1, t[0], t[1], true,  true,  8.0f, 0.0f });
        cases.push_back({ 128, 128, 4, 6, 1, 700,  1, t[0], t[1], true,  false, 0.0f, 30.0f });
        cases.push_back({ 128, 128, 2, 4, 3, 200,  2, t[0], t[1], true,  false, 0.0f, 0.0f });
        cases.push_back({ 192, 128, 4, 6, 1, 700,  1, t[0], t[1], true,  false, 0.0f, 0.0f });
        // one mask per query head, so the heads of a group see different keys
        for (const auto & h : heads) {
            for (int64_t n_q : { 1, 3 }) {
                for (int64_t n_kv : { 96, 640 }) {
                    cases.push_back({ 128, 128, h[0], h[1], n_q, n_kv, 1, t[0], t[1], 2, false, 0.0f, 0.0f });
                }
            }
        }
        cases.push_back({ 256, 256, 4, 6, 1, 1536, 1, t[0], t[1], 2,     false, 0.0f, 0.0f });
        cases.push_back({ 128, 128, 4, 6, 2, 300,  1, t[0], t[1], 2,     true,  8.0f, 0.0f });
    }
    // prefill-sized query block with quantized K/V (row-parallel path, not the tiled one)
    cases.push_back({ 128, 128, 4, 6, 70, 300, 1, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, true, false, 0.0f, 0.0f });

    int n_failed = 0;
    int n_run    = 0;
    for (const auto & c : cases) {
        for (int n_threads : { 1, 4, 8, 13 }) {
            n_failed += !run_case(backend, c, n_threads);
            n_run++;
        }
    }

    ggml_backend_free(backend);

    printf("%d of %d cases bit-identical\n", n_run - n_failed, n_run);

    return n_failed == 0 ? 0 : 1;
}
