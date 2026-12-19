// Expert store backend hygiene: verify that on a backend without CUDA/HIP host-bank hooks
// (e.g. CPU-only or another GPU backend), the expert store logs one clear runtime warning naming
// what is missing and falls back to the CPU expert bank even when GPU-only store flags are set,
// while LLAMA_EXPERT_STORE_STRICT_BACKEND=1 turns that into a hard error. Also verify that
// LLAMA_EXPERT_STORE_GPU=0 opts into the CPU expert bank without warning.

#include "common.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "llama.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <random>
#include <string>
#include <vector>

#if defined(__linux__)
#include <unistd.h>

static const uint32_t N_VOCAB  = 32;
static const uint32_t N_EMBD   = 256;
static const uint32_t N_FF     = 256;
static const uint32_t N_HEAD   = 4;
static const uint32_t N_LAYER  = 1;
static const uint32_t N_EXPERT = 8;
static const uint32_t N_USED   = 2;
static const ggml_type EXP_TYPE = GGML_TYPE_Q4_K;
static const size_t   ALIGN    = 4096;

static size_t pad(size_t v, size_t a) { return (v + a - 1) / a * a; }

static std::mutex  g_log_m;
static std::string g_log;

static void log_cb(ggml_log_level level, const char * text, void *) {
    std::lock_guard<std::mutex> lock(g_log_m);
    g_log += text;
    if (getenv("TEST_MOE_BACKEND_VERBOSE") != nullptr || level == GGML_LOG_LEVEL_ERROR) {
        fputs(text, stderr);
    }
}

static size_t count_substr(const std::string & s, const std::string & needle) {
    size_t n = 0, pos = 0;
    while ((pos = s.find(needle, pos)) != std::string::npos) {
        n++;
        pos += needle.size();
    }
    return n;
}

static void build_tiny_store(const std::filesystem::path & dir, const std::string & gguf_path, const std::string & store_path) {
    const std::string base_path = (dir / "base_f32.gguf").string();
    {
        gguf_context_ptr meta(gguf_init_empty());
        gguf_set_val_str(meta.get(), "general.architecture", "llama");
        gguf_set_val_u32(meta.get(), "llama.vocab_size", N_VOCAB);
        gguf_set_val_u32(meta.get(), "llama.context_length", 64);
        gguf_set_val_u32(meta.get(), "llama.embedding_length", N_EMBD);
        gguf_set_val_u32(meta.get(), "llama.feed_forward_length", N_FF);
        gguf_set_val_u32(meta.get(), "llama.block_count", N_LAYER);
        gguf_set_val_u32(meta.get(), "llama.attention.head_count", N_HEAD);
        gguf_set_val_u32(meta.get(), "llama.attention.head_count_kv", N_HEAD);
        gguf_set_val_f32(meta.get(), "llama.attention.layer_norm_rms_epsilon", 1e-5f);
        gguf_set_val_u32(meta.get(), "llama.expert_count", N_EXPERT);
        gguf_set_val_u32(meta.get(), "llama.expert_used_count", N_USED);
        gguf_set_val_str(meta.get(), "tokenizer.ggml.model", "none");

        llama_model_params mparams = llama_model_default_params();
        ggml_backend_dev_t devs[] = { nullptr };
        mparams.devices = devs;
        auto set_data = [](ggml_tensor * t, void *) {
            std::mt19937 gen((uint32_t) std::hash<std::string>{}(t->name));
            std::normal_distribution<float> dis(0.0f, 0.05f);
            std::vector<float> buf(ggml_nelements(t));
            for (float & v : buf) { v = dis(gen); }
            ggml_backend_tensor_set(t, buf.data(), 0, ggml_nbytes(t));
        };
        llama_model_ptr m(llama_model_init_from_user(meta.get(), set_data, nullptr, mparams));
        GGML_ASSERT(m != nullptr);
        llama_model_save_to_file(m.get(), base_path.c_str());
    }

    ggml_context * raw_ctx = nullptr;
    gguf_context_ptr src_g(gguf_init_from_file(base_path.c_str(), { false, &raw_ctx }));
    ggml_context_ptr src_ctx(raw_ctx);
    GGML_ASSERT(src_g != nullptr && src_ctx != nullptr);

    gguf_context_ptr dst_g(gguf_init_empty());
    gguf_set_kv(dst_g.get(), src_g.get());
    ggml_init_params gp = { (size_t) gguf_get_n_tensors(src_g.get()) * 2 * ggml_tensor_overhead(), nullptr, true };
    ggml_context_ptr dst_ctx(ggml_init(gp));

    std::vector<std::vector<std::vector<uint8_t>>> q(N_LAYER, std::vector<std::vector<uint8_t>>(3));
    for (int i = 0; i < gguf_get_n_tensors(src_g.get()); ++i) {
        const char * name = gguf_get_tensor_name(src_g.get(), i);
        ggml_tensor * st = ggml_get_tensor(src_ctx.get(), name);
        GGML_ASSERT(st != nullptr);
        int il = -1, part = -1;
        for (uint32_t l = 0; l < N_LAYER && part < 0; ++l) {
            const std::string b = "blk." + std::to_string(l) + ".ffn_";
            if (b + "gate_exps.weight" == name) { il = (int) l; part = 0; }
            if (b + "up_exps.weight"   == name) { il = (int) l; part = 1; }
            if (b + "down_exps.weight" == name) { il = (int) l; part = 2; }
        }
        ggml_tensor * nt = nullptr;
        if (part >= 0) {
            const int64_t n_per_row = st->ne[0];
            const int64_t nrows     = st->ne[1] * st->ne[2];
            std::vector<uint8_t> & out = q[il][part];
            out.resize(ggml_row_size(EXP_TYPE, n_per_row) * nrows);
            ggml_quantize_chunk(EXP_TYPE, (const float *) st->data, out.data(), 0, nrows, n_per_row, nullptr);
            nt = ggml_new_tensor(dst_ctx.get(), EXP_TYPE, ggml_n_dims(st), st->ne);
            nt->data = out.data();
        } else {
            nt = ggml_new_tensor(dst_ctx.get(), st->type, ggml_n_dims(st), st->ne);
            nt->data = st->data;
        }
        ggml_set_name(nt, name);
        gguf_add_tensor(dst_g.get(), nt);
    }
    GGML_ASSERT(gguf_write_to_file(dst_g.get(), gguf_path.c_str(), false));

    const size_t g_bytes = ggml_row_size(EXP_TYPE, N_EMBD) * N_FF;
    const size_t u_bytes = g_bytes;
    const size_t d_bytes = ggml_row_size(EXP_TYPE, N_FF) * N_EMBD;
    const size_t rec     = pad(g_bytes + u_bytes + d_bytes, ALIGN);
    const size_t recs_off = 2 * ALIGN;
    std::vector<uint8_t> f(recs_off + rec * N_EXPERT * N_LAYER, 0);
    auto put32 = [&](size_t off, uint32_t v) { memcpy(f.data() + off, &v, 4); };
    auto put64 = [&](size_t off, uint64_t v) { memcpy(f.data() + off, &v, 8); };
    memcpy(f.data(), "K3XS", 4);
    put32(4, 1); put32(8, N_LAYER); put32(12, N_EXPERT); put32(16, (uint32_t) ALIGN); put32(20, 64);
    put64(24, ALIGN); put64(32, recs_off);
    for (uint32_t l = 0; l < N_LAYER; ++l) {
        const size_t e = ALIGN + (size_t) l * 64;
        const size_t base = recs_off + (size_t) l * N_EXPERT * rec;
        put32(e + 0, l); put32(e + 4, EXP_TYPE); put32(e + 8, EXP_TYPE); put32(e + 12, EXP_TYPE);
        put64(e + 16, g_bytes); put64(e + 24, u_bytes); put64(e + 32, d_bytes);
        put64(e + 40, rec); put64(e + 48, base);
        for (uint32_t x = 0; x < N_EXPERT; ++x) {
            uint8_t * r = f.data() + base + (size_t) x * rec;
            memcpy(r,                     q[l][0].data() + (size_t) x * g_bytes, g_bytes);
            memcpy(r + g_bytes,           q[l][1].data() + (size_t) x * u_bytes, u_bytes);
            memcpy(r + g_bytes + u_bytes, q[l][2].data() + (size_t) x * d_bytes, d_bytes);
        }
    }
    std::ofstream out(store_path, std::ios::binary | std::ios::trunc);
    out.write((const char *) f.data(), (std::streamsize) f.size());
    GGML_ASSERT(out.good());
}
static void build_tiny_gateless_store(const std::filesystem::path & dir, const std::string & gguf_path, const std::string & store_path) {
    const std::string base_path = (dir / "base_ergo_f32.gguf").string();
    {
        gguf_context_ptr meta(gguf_init_empty());
        gguf_set_val_str(meta.get(), "general.architecture", "ergo");
        gguf_set_val_u32(meta.get(), "ergo.vocab_size", N_VOCAB);
        gguf_set_val_u32(meta.get(), "ergo.context_length", 64);
        gguf_set_val_u32(meta.get(), "ergo.embedding_length", N_EMBD);
        gguf_set_val_u32(meta.get(), "ergo.feed_forward_length", N_FF);
        gguf_set_val_u32(meta.get(), "ergo.block_count", N_LAYER);
        gguf_set_val_u32(meta.get(), "ergo.attention.head_count", N_HEAD);
        gguf_set_val_u32(meta.get(), "ergo.attention.head_count_kv", N_HEAD);
        gguf_set_val_f32(meta.get(), "ergo.attention.layer_norm_rms_epsilon", 1e-5f);
        gguf_set_val_u32(meta.get(), "ergo.leading_dense_block_count", 0);
        gguf_set_val_u32(meta.get(), "ergo.expert_count", N_EXPERT);
        gguf_set_val_u32(meta.get(), "ergo.expert_used_count", N_USED);
        gguf_set_val_u32(meta.get(), "ergo.expert_feed_forward_length", N_FF);
        gguf_set_val_u32(meta.get(), "ergo.expert_shared_feed_forward_length", N_FF);
        gguf_set_val_f32(meta.get(), "ergo.expert_weights_scale", 1.0f);
        gguf_set_val_bool(meta.get(), "ergo.expert_weights_norm", true);
        gguf_set_val_u32(meta.get(), "ergo.attention.sliding_window", 64);
        gguf_set_val_str(meta.get(), "tokenizer.ggml.model", "none");

        llama_model_params mparams = llama_model_default_params();
        ggml_backend_dev_t devs[] = { nullptr };
        mparams.devices = devs;
        auto set_data = [](ggml_tensor * t, void *) {
            std::mt19937 gen((uint32_t) std::hash<std::string>{}(t->name));
            std::normal_distribution<float> dis(0.0f, 0.05f);
            std::vector<float> buf(ggml_nelements(t));
            for (float & v : buf) { v = dis(gen); }
            ggml_backend_tensor_set(t, buf.data(), 0, ggml_nbytes(t));
        };
        llama_model_ptr m(llama_model_init_from_user(meta.get(), set_data, nullptr, mparams));
        GGML_ASSERT(m != nullptr);
        llama_model_save_to_file(m.get(), base_path.c_str());
    }

    ggml_context * raw_ctx = nullptr;
    gguf_context_ptr src_g(gguf_init_from_file(base_path.c_str(), { false, &raw_ctx }));
    ggml_context_ptr src_ctx(raw_ctx);
    GGML_ASSERT(src_g != nullptr && src_ctx != nullptr);

    gguf_context_ptr dst_g(gguf_init_empty());
    gguf_set_kv(dst_g.get(), src_g.get());
    ggml_init_params gp = { (size_t) gguf_get_n_tensors(src_g.get()) * 2 * ggml_tensor_overhead(), nullptr, true };
    ggml_context_ptr dst_ctx(ggml_init(gp));

    std::vector<std::vector<std::vector<uint8_t>>> q(N_LAYER, std::vector<std::vector<uint8_t>>(2));
    for (int i = 0; i < gguf_get_n_tensors(src_g.get()); ++i) {
        const char * name = gguf_get_tensor_name(src_g.get(), i);
        ggml_tensor * st = ggml_get_tensor(src_ctx.get(), name);
        GGML_ASSERT(st != nullptr);
        int il = -1, part = -1;
        for (uint32_t l = 0; l < N_LAYER && part < 0; ++l) {
            const std::string b = "blk." + std::to_string(l) + ".ffn_";
            if (b + "up_exps.weight"   == name) { il = (int) l; part = 0; }
            if (b + "down_exps.weight" == name) { il = (int) l; part = 1; }
        }
        ggml_tensor * nt = nullptr;
        if (part >= 0) {
            const int64_t n_per_row = st->ne[0];
            const int64_t nrows     = st->ne[1] * st->ne[2];
            std::vector<uint8_t> & out = q[il][part];
            out.resize(ggml_row_size(EXP_TYPE, n_per_row) * nrows);
            ggml_quantize_chunk(EXP_TYPE, (const float *) st->data, out.data(), 0, nrows, n_per_row, nullptr);
            nt = ggml_new_tensor(dst_ctx.get(), EXP_TYPE, ggml_n_dims(st), st->ne);
            nt->data = out.data();
        } else {
            nt = ggml_new_tensor(dst_ctx.get(), st->type, ggml_n_dims(st), st->ne);
            nt->data = st->data;
        }
        ggml_set_name(nt, name);
        gguf_add_tensor(dst_g.get(), nt);
    }
    GGML_ASSERT(gguf_write_to_file(dst_g.get(), gguf_path.c_str(), false));

    const size_t u_bytes  = ggml_row_size(EXP_TYPE, N_EMBD) * N_FF;
    const size_t d_bytes  = ggml_row_size(EXP_TYPE, N_FF) * N_EMBD;
    const size_t rec      = pad(u_bytes + d_bytes, ALIGN);
    const size_t recs_off = 2 * ALIGN;
    std::vector<uint8_t> f(recs_off + rec * N_EXPERT * N_LAYER, 0);
    auto put32 = [&](size_t off, uint32_t v) { memcpy(f.data() + off, &v, 4); };
    auto put64 = [&](size_t off, uint64_t v) { memcpy(f.data() + off, &v, 8); };
    memcpy(f.data(), "K3XS", 4);
    put32(4, 1); put32(8, N_LAYER); put32(12, N_EXPERT); put32(16, (uint32_t) ALIGN); put32(20, 64);
    put64(24, ALIGN); put64(32, recs_off);
    for (uint32_t l = 0; l < N_LAYER; ++l) {
        const size_t e = ALIGN + (size_t) l * 64;
        const size_t base = recs_off + (size_t) l * N_EXPERT * rec;
        put32(e + 0, l); put32(e + 4, 0); put32(e + 8, EXP_TYPE); put32(e + 12, EXP_TYPE);
        put64(e + 16, 0); put64(e + 24, u_bytes); put64(e + 32, d_bytes);
        put64(e + 40, rec); put64(e + 48, base);
        for (uint32_t x = 0; x < N_EXPERT; ++x) {
            uint8_t * r = f.data() + base + (size_t) x * rec;
            memcpy(r,           q[l][0].data() + (size_t) x * u_bytes, u_bytes);
            memcpy(r + u_bytes, q[l][1].data() + (size_t) x * d_bytes, d_bytes);
        }
    }
    std::ofstream out(store_path, std::ios::binary | std::ios::trunc);
    out.write((const char *) f.data(), (std::streamsize) f.size());
    GGML_ASSERT(out.good());
}

static ggml_backend_reg_t find_gpu_host_bank_reg() {
    for (const char * name : { "CUDA", "ROCm" }) {
        ggml_backend_reg_t reg = ggml_backend_reg_by_name(name);
        if (reg != nullptr && ggml_backend_reg_dev_count(reg) > 0) {
            return reg;
        }
    }
    return nullptr;
}
#endif

int main() {
#if !defined(__linux__)
    printf("test-moe-store-backend: expert store needs Linux, skipping\n");
    return 0;
#else
    llama_log_set(log_cb, nullptr);
    ggml_backend_load_all();

    std::filesystem::path dir = std::filesystem::current_path() / ("test-moe-store-backend-" + std::to_string(getpid()));
    std::filesystem::create_directories(dir);
    const std::string gguf_path  = (dir / "moe.gguf").string();
    const std::string store_path = (dir / "moe.k3xs").string();
    build_tiny_store(dir, gguf_path, store_path);

    const size_t rec = pad(ggml_row_size(EXP_TYPE, N_EMBD) * N_FF * 2 + ggml_row_size(EXP_TYPE, N_FF) * N_EMBD, ALIGN);

    // Load CPU-only model (no GPU backend attached) to verify fallback and strict-backend gating.
    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t cpu_only[] = { nullptr };
    mp.devices = cpu_only;
    mp.n_gpu_layers = 0;
    mp.use_extra_bufts = false;
    llama_model_ptr model(llama_model_load_from_file(gguf_path.c_str(), mp));
    GGML_ASSERT(model != nullptr);

    setenv("LLAMA_EXPERT_STORE", store_path.c_str(), 1);
    setenv("LLAMA_EXPERT_STORE_NO_WARM", "1", 1);
    setenv("LLAMA_EXPERT_STORE_PREFILL_BANK", "1", 1);
    setenv("LLAMA_EXPERT_STORE_BYTE_STRIDE", "1", 1);
    setenv("LLAMA_EXPERT_STORE_SPLIT", "1", 1);
    setenv("LLAMA_EXPERT_STORE_SELF_PREFETCH", "1", 1);
    setenv("LLAMA_EXPERT_STORE_DEVICE_BANK", "1", 1);
    setenv("LLAMA_EXPERT_STORE_REMOTE_CONFIG", "/nonexistent/remote.conf", 1);
    unsetenv("LLAMA_EXPERT_STORE_GPU");
    unsetenv("LLAMA_EXPERT_STORE_STRICT_BACKEND");

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 64;
    cp.n_batch = 16;
    cp.n_ubatch = 16;
    cp.n_seq_max = 1;
    cp.moe_cache_size = rec * 6;

    // 1. Default fallback: logs exactly one warning naming what is missing, falls back to CPU bank cleanly.
    {
        { std::lock_guard<std::mutex> lock(g_log_m); g_log.clear(); }
        llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
        GGML_ASSERT(ctx != nullptr);
        std::string log;
        { std::lock_guard<std::mutex> lock(g_log_m); log = g_log; }
        const size_t warns = count_substr(log, "falling back to CPU expert bank");
        if (warns != 1 || log.find("no GPU backend loaded") == std::string::npos ||
            log.find("LLAMA_EXPERT_STORE_STRICT_BACKEND=1") == std::string::npos) {
            fprintf(stderr, "FAIL fallback warning check (warns=%zu):\n%s\n", warns, log.c_str());
            std::filesystem::remove_all(dir);
            return 1;
        }
        printf("  fallback without GPU backend: OK (1 clear warning, fell back to CPU bank)\n");
    }

    // 2. Strict mode: turns missing GPU backend into a hard error.
    {
        setenv("LLAMA_EXPERT_STORE_STRICT_BACKEND", "1", 1);
        { std::lock_guard<std::mutex> lock(g_log_m); g_log.clear(); }
        llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
        std::string log;
        { std::lock_guard<std::mutex> lock(g_log_m); log = g_log; }
        if (ctx != nullptr || log.find("LLAMA_EXPERT_STORE_STRICT_BACKEND=1") == std::string::npos ||
            log.find("no GPU backend loaded") == std::string::npos) {
            fprintf(stderr, "FAIL strict mode check (ctx=%p):\n%s\n", (void *) ctx.get(), log.c_str());
            std::filesystem::remove_all(dir);
            return 1;
        }
        printf("  LLAMA_EXPERT_STORE_STRICT_BACKEND=1: OK (hard error naming missing backend)\n");
    }

    // 3. Explicit CPU opt-out (LLAMA_EXPERT_STORE_GPU=0): no fallback warning even with GPU-only knobs set.
    {
        unsetenv("LLAMA_EXPERT_STORE_STRICT_BACKEND");
        setenv("LLAMA_EXPERT_STORE_GPU", "0", 1);
        { std::lock_guard<std::mutex> lock(g_log_m); g_log.clear(); }
        llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
        GGML_ASSERT(ctx != nullptr);
        std::string log;
        { std::lock_guard<std::mutex> lock(g_log_m); log = g_log; }
        if (count_substr(log, "falling back to CPU expert bank") != 0 ||
            count_substr(log, "needs the slot maps on the GPU") != 0 ||
            count_substr(log, "remote config:") != 0) {
            fprintf(stderr, "FAIL explicit GPU=0 check (unexpected warning):\n%s\n", log.c_str());
            std::filesystem::remove_all(dir);
            return 1;
        }
        printf("  LLAMA_EXPERT_STORE_GPU=0: OK (0 fallback warnings with GPU-only knobs set)\n");
    }

    // 4. Gateless MoE model (2 expert tensors: up/down, no gate) with LLAMA_EXPERT_STORE_REMOTE_CONFIG set:
    //    when falling back to the CPU bank (no GPU backend loaded), must not throw the remote-tier gateless error.
    {
        const std::string g_gguf  = (dir / "ergo.gguf").string();
        const std::string g_store = (dir / "ergo.k3xs").string();
        build_tiny_gateless_store(dir, g_gguf, g_store);
        const size_t g_rec = pad(ggml_row_size(EXP_TYPE, N_EMBD) * N_FF + ggml_row_size(EXP_TYPE, N_FF) * N_EMBD, ALIGN);

        llama_model_ptr g_model(llama_model_load_from_file(g_gguf.c_str(), mp));
        GGML_ASSERT(g_model != nullptr);

        setenv("LLAMA_EXPERT_STORE", g_store.c_str(), 1);
        unsetenv("LLAMA_EXPERT_STORE_GPU");
        unsetenv("LLAMA_EXPERT_STORE_STRICT_BACKEND");
        setenv("LLAMA_EXPERT_STORE_REMOTE_CONFIG", "/nonexistent/remote.conf", 1);

        llama_context_params g_cp = cp;
        g_cp.moe_cache_size = g_rec * 6;

        { std::lock_guard<std::mutex> lock(g_log_m); g_log.clear(); }
        llama_context_ptr ctx(llama_init_from_model(g_model.get(), g_cp));
        std::string log;
        { std::lock_guard<std::mutex> lock(g_log_m); log = g_log; }
        if (ctx == nullptr || count_substr(log, "falling back to CPU expert bank") != 1 ||
            log.find("gateless experts") != std::string::npos) {
            fprintf(stderr, "FAIL gateless fallback + REMOTE_CONFIG check (ctx=%p):\n%s\n", (void *) ctx.get(), log.c_str());
            std::filesystem::remove_all(dir);
            return 1;
        }
        printf("  gateless MoE + REMOTE_CONFIG fallback: OK (fell back to CPU bank without throwing)\n");
    }

    // 5. GPU-loaded model with LLAMA_EXPERT_STORE_GPU=0: ensure_staging() must stay pageable (never pin via gpu_reg).
    if (ggml_backend_reg_t gpu_reg = find_gpu_host_bank_reg()) {
        setenv("LLAMA_EXPERT_STORE", store_path.c_str(), 1);
        setenv("LLAMA_EXPERT_STORE_GPU", "0", 1);
        unsetenv("LLAMA_EXPERT_STORE_STRICT_BACKEND");
        unsetenv("LLAMA_EXPERT_STORE_PREFILL_BANK");

        llama_model_params gmp = llama_model_default_params();
        const llama_model_tensor_buft_override cpu_exps[] = { llm_ffn_exps_cpu_override(), { nullptr, nullptr } };
        gmp.tensor_buft_overrides = cpu_exps;
        gmp.use_extra_bufts = false;
        gmp.n_gpu_layers = 99;
        llama_model_ptr gpu_model(llama_model_load_from_file(gguf_path.c_str(), gmp));
        GGML_ASSERT(gpu_model != nullptr);

        { std::lock_guard<std::mutex> lock(g_log_m); g_log.clear(); }
        llama_context_ptr ctx(llama_init_from_model(gpu_model.get(), cp));
        std::string log;
        { std::lock_guard<std::mutex> lock(g_log_m); log = g_log; }
        if (ctx == nullptr ||
            log.find("prefill staging allocated (pageable)") == std::string::npos ||
            log.find("prefill staging allocated (pinned)") != std::string::npos) {
            fprintf(stderr, "FAIL GPU-loaded LLAMA_EXPERT_STORE_GPU=0 staging check (ctx=%p, backend=%s):\n%s\n",
                (void *) ctx.get(), ggml_backend_reg_name(gpu_reg), log.c_str());
            std::filesystem::remove_all(dir);
            return 1;
        }
        printf("  GPU-loaded (%s) LLAMA_EXPERT_STORE_GPU=0 staging: OK (pageable, not pinned)\n", ggml_backend_reg_name(gpu_reg));
    } else {
        printf("  GPU-loaded LLAMA_EXPERT_STORE_GPU=0 staging: skipped (no CUDA/ROCm device)\n");
    }

    model.reset();
    std::filesystem::remove_all(dir);
    printf("test-moe-store-backend: OK\n");
    return 0;
#endif
}
