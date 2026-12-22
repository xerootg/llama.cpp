// Batch-invariant contract, bank size: the logits of a prompt and of the decode after it must not depend on the size
// of the MoE expert bank (--moe-cache-mib). The expert store serves a ubatch from the decode
// slots only if they can hold every expert it may select (llama_moe_cache::get_slot_map), so the bank size decides
// which path a 4-32-token ubatch takes. Before the fix a ubatch the slots could not hold left the bank and ran the
// host path (the CPU's MUL_MAT_ID from the host weights) while a larger bank ran it on the GPU: two arithmetics,
// different logits (GLM-5.3-Flash on a unified-memory host: a ~30-token prompt gave another md5 at 45000 MiB than
// at 78000).
//
// The test builds a tiny llama MoE (32 experts, 4 used, Q4_K experts) and its K3XS expert store, then decodes prompts
// of 6, 12 and 24 tokens plus three greedy decode steps after each, with banks of 64, 28 and 12 slots, and compares
// every logit vector bytewise with the 64-slot run. 6 tokens run the MMVQ MoE kernel, 12 and 24 the MMQ one.
//
// Routing half of the fix: a small bank sends the 12- and 24-token ubatches to the prefill bank (the 64-slot bank
// serves them from the decode slots), not to the host path. Launch half: the MMQ launch tiles both maps over the
// n_expert logical experts (ggml-cuda mmq.cu, ggml_cuda_mmq_bank_map), so they get the same grid and stream-k split
// points. With the earlier slot-map launch (GGML_CUDA_MMQ_SLOTMAP_LOGICAL=0) the 64-slot bank tiles over its 64 slots
// and the prefill map over 32 experts. Whether stream-k splits these tiny matmuls depends on the GPU's SM count, so
// the test sets GGML_CUDA_MMQ_STREAM_K_BLOCKS (7 unless already set; 0 turns it off) to request a split on every GPU.
// Not yet shown: that this makes the earlier launch fail here (on an RTX 3050 it still passed, see PR #27).
//
// It runs with the production switches that matter here (batch-invariant kernels, their fusions, the prefill bank) on a
// CUDA device that can register host banks, and skips without one. The small banks must send the ubatches they
// cannot hold to the prefill bank (checked in the cache's load log) and give the 64-slot bytes.

#include "common.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "llama.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <random>
#include <string>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

static const uint32_t N_VOCAB  = 64;
// N_EMBD is the K of the gate and up matmuls: 3 MMQ K iterations of 256 (MMQ_ITER_K), so stream-k can split a tile
// into parts whose sum order differs from the unsplit tile (with 2 iterations both orders give the same float sum)
static const uint32_t N_EMBD   = 768;
static const uint32_t N_FF     = 256;
static const uint32_t N_HEAD   = 8;
static const uint32_t N_LAYER  = 2;
static const uint32_t N_EXPERT = 32;
static const uint32_t N_USED   = 4;
static const ggml_type EXP_TYPE = GGML_TYPE_Q4_K;
static const size_t   ALIGN    = 4096;

static void set_env(const char * k, const char * v) { setenv(k, v, 1); }

static uint64_t fnv1a(const void * p, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; ++i) {
        h = (h ^ ((const uint8_t *) p)[i]) * 1099511628211ULL;
    }
    return h;
}

static size_t pad(size_t v, size_t a) { return (v + a - 1) / a * a; }

struct log_capture {
    std::mutex m;
    std::string text;
    bool echo = false;
};
static log_capture g_log;

static void log_cb(ggml_log_level level, const char * text, void *) {
    std::lock_guard<std::mutex> lock(g_log.m);
    g_log.text += text;
    if (g_log.echo || level == GGML_LOG_LEVEL_ERROR) {
        fputs(text, stderr);
    }
}

// the F32 model from random weights, then the routed experts requantized to EXP_TYPE; the store holds those bytes
static void build_model_and_store(const std::filesystem::path & dir, const std::string & gguf_path, const std::string & store_path) {
    const std::string base_path = (dir / "base_f32.gguf").string();
    {
        gguf_context_ptr meta(gguf_init_empty());
        gguf_set_val_str(meta.get(), "general.architecture", "llama");
        gguf_set_val_u32(meta.get(), "llama.vocab_size", N_VOCAB);
        gguf_set_val_u32(meta.get(), "llama.context_length", 128);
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
            // the router spreads the tokens over the experts; the rest small enough to keep the activations finite
            const bool router = strstr(t->name, "ffn_gate_inp") != nullptr;
            const bool norm   = strstr(t->name, "_norm") != nullptr;
            std::normal_distribution<float> dis(norm ? 1.0f : 0.0f, router ? 0.5f : (norm ? 0.0f : 0.05f));
            std::vector<float> buf(ggml_nelements(t));
            for (float & v : buf) {
                v = dis(gen);
            }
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

    // quantized experts by layer: [0] gate, [1] up, [2] down
    std::vector<std::vector<std::vector<uint8_t>>> q(N_LAYER, std::vector<std::vector<uint8_t>>(3));
    std::vector<std::vector<uint8_t>> keep;
    keep.reserve(gguf_get_n_tensors(src_g.get()));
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
            GGML_ASSERT(st->type == GGML_TYPE_F32);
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

    // K3XS v1 (format: the store's repack tool, repack-experts.py): header, index at 4096, then per layer n_expert
    // records of gate | up | down, each padded to 4096
    const size_t g_bytes = ggml_row_size(EXP_TYPE, N_EMBD) * N_FF;
    const size_t u_bytes = g_bytes;
    const size_t d_bytes = ggml_row_size(EXP_TYPE, N_FF) * N_EMBD;
    const size_t rec     = pad(g_bytes + u_bytes + d_bytes, ALIGN);
    const size_t recs_off = 2 * ALIGN;
    std::vector<uint8_t> f(recs_off + rec * N_EXPERT * N_LAYER, 0);
    auto put32 = [&](size_t off, uint32_t v) { memcpy(f.data() + off, &v, 4); };
    auto put64 = [&](size_t off, uint64_t v) { memcpy(f.data() + off, &v, 8); };
    memcpy(f.data(), "K3XS", 4);
    put32(4, 1);
    put32(8, N_LAYER);
    put32(12, N_EXPERT);
    put32(16, (uint32_t) ALIGN);
    put32(20, 64);
    put64(24, ALIGN);
    put64(32, recs_off);
    for (uint32_t l = 0; l < N_LAYER; ++l) {
        const size_t e = ALIGN + (size_t) l * 64;
        const size_t base = recs_off + (size_t) l * N_EXPERT * rec;
        put32(e + 0, l);
        put32(e + 4, EXP_TYPE);
        put32(e + 8, EXP_TYPE);
        put32(e + 12, EXP_TYPE);
        put64(e + 16, g_bytes);
        put64(e + 24, u_bytes);
        put64(e + 32, d_bytes);
        put64(e + 40, rec);
        put64(e + 48, base);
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

static size_t record_bytes() {
    return pad(ggml_row_size(EXP_TYPE, N_EMBD) * N_FF * 2 + ggml_row_size(EXP_TYPE, N_FF) * N_EMBD, ALIGN);
}

struct run_result {
    std::vector<std::vector<float>> logits; // per prompt: the prompt's last logits, then one per decode step
    std::string log;
};

static const int PROMPT_LENS[] = { 6, 12, 24 };
static const int N_DECODE = 3;

static run_result run(llama_model * model, size_t n_slots) {
    {
        std::lock_guard<std::mutex> lock(g_log.m);
        g_log.text.clear();
    }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx   = 64;
    cp.n_batch = 32;
    cp.n_ubatch = 32;
    cp.n_seq_max = 1;
    // n_slots + 1 records (the zero record) and half a record of slack
    cp.moe_cache_size = record_bytes() * (n_slots + 1) + record_bytes() / 2;
    llama_context_ptr ctx(llama_init_from_model(model, cp));
    GGML_ASSERT(ctx != nullptr);
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    run_result r;
    for (int L : PROMPT_LENS) {
        llama_memory_clear(llama_get_memory(ctx.get()), true);
        common_batch b(ctx.get());
        for (int i = 0; i < L; ++i) {
            b.add((llama_token) ((i * 7 + L) % (int) N_VOCAB), i, 0, i == L - 1);
        }
        GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
        const float * lg = llama_get_logits_ith(ctx.get(), L - 1);
        GGML_ASSERT(lg != nullptr);
        r.logits.emplace_back(lg, lg + n_vocab);
        for (int s = 0; s < N_DECODE; ++s) {
            const std::vector<float> & last = r.logits.back();
            llama_token next = 0;
            for (int v = 1; v < n_vocab; ++v) {
                if (last[v] > last[next]) {
                    next = v;
                }
            }
            common_batch d(ctx.get());
            d.add(next, L + s, 0, true);
            GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, d.get()) == 0);
            const float * dl = llama_get_logits_ith(ctx.get(), 0);
            GGML_ASSERT(dl != nullptr);
            r.logits.emplace_back(dl, dl + n_vocab);
        }
    }
    ctx.reset();
    std::lock_guard<std::mutex> lock(g_log.m);
    r.log = g_log.text;
    return r;
}

static ggml_backend_reg_t gpu_host_bank_reg() {
    for (const char * name : { "CUDA", "ROCm" }) {
        if (ggml_backend_reg_t reg = ggml_backend_reg_by_name(name)) {
            return reg;
        }
    }
    return nullptr;
}

static bool cuda_prefill_bank_available() {
#if defined(__linux__)
    ggml_backend_reg_t reg = gpu_host_bank_reg();
    if (reg == nullptr) {
        return false;
    }
    auto * from_ptr = (ggml_backend_buffer_t (*)(void *, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_host_bank_buffer_from_ptr");
    auto * pf_ptr   = ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_prefill_bank_buffer_from_ptr");
    if (from_ptr == nullptr || pf_ptr == nullptr) {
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
#else
    return false;
#endif
}

int main(int argc, char ** argv) {
    GGML_UNUSED(argc);
    GGML_UNUSED(argv);
#if !defined(__linux__)
    printf("test-moe-bank-invariant: the expert store needs Linux, skipping\n");
    return 0;
#else
    g_log.echo = getenv("TEST_MOE_BANK_VERBOSE") != nullptr;
    llama_log_set(log_cb, nullptr);
    ggml_backend_load_all();

    // The expert store fills the bank from a hook that runs when the selected experts reach a lookup in another split
    // than the router's: the GPU computes the spine, the bank serves the CPU or the GPU. A CPU-only build has one
    // split, the hook never sees the ids ("the expert store cannot fill them") and the bank stays empty, so there is
    // nothing to compare without a GPU; the plain MoE cache (no store) needs a GPU as well.
    if (!cuda_prefill_bank_available()) {
        printf("test-moe-bank-invariant: no CUDA/ROCm device that registers host banks, skipping (the expert store needs a GPU split)\n");
        return 0;
    }

    // O_DIRECT reads: the store must not be on tmpfs
    const char * tmp_env = getenv("TEST_MOE_BANK_DIR");
    std::filesystem::path dir = tmp_env != nullptr ? std::filesystem::path(tmp_env)
        : std::filesystem::current_path() / ("test-moe-bank-invariant-" + std::to_string(getpid()));
    std::filesystem::create_directories(dir);
    const std::string gguf_path  = (dir / "moe.gguf").string();
    const std::string store_path = (dir / "moe.k3xs").string();
    build_model_and_store(dir, gguf_path, store_path);

    set_env("LLAMA_EXPERT_STORE", store_path.c_str());
    set_env("LLAMA_EXPERT_STORE_NO_WARM", "1");
    // the production switches that matter here, read once by the CUDA backend: set before the first graph
    set_env("GGML_CUDA_BATCH_INVARIANT", "1");
    set_env("GGML_CUDA_BI_FUSE", "1");
    set_env("LLAMA_EXPERT_STORE_PREFILL_BANK", "1");
    // force the stream-k split (see the header): a block count that splits tiles of every launch here
    if (getenv("GGML_CUDA_MMQ_STREAM_K_BLOCKS") == nullptr) {
        set_env("GGML_CUDA_MMQ_STREAM_K_BLOCKS", "7");
    }

    llama_model_params mp = llama_model_default_params();
    const llama_model_tensor_buft_override cpu_exps[] = { llm_ffn_exps_cpu_override(), { nullptr, nullptr } };
    // the routed experts in a plain host buffer (not the CPU repack one): the cache serves only host-resident experts
    mp.tensor_buft_overrides = cpu_exps;
    mp.use_extra_bufts = false;
    mp.n_gpu_layers = 99;
    llama_model_ptr model(llama_model_load_from_file(gguf_path.c_str(), mp));
    GGML_ASSERT(model != nullptr);

    const char * sk = getenv("GGML_CUDA_MMQ_STREAM_K_BLOCKS");
    const char * sl = getenv("GGML_CUDA_MMQ_SLOTMAP_LOGICAL");
    ggml_backend_reg_t reg = gpu_host_bank_reg();
    const char * backend_name = reg != nullptr ? ggml_backend_reg_name(reg) : "GPU";
    printf("test-moe-bank-invariant: %s, batch-invariant, prefill bank, %u experts (%u used), %s experts, record %zu bytes, "
        "stream-k blocks %s, slot map logical %s\n",
        backend_name, N_EXPERT, N_USED, ggml_type_name(EXP_TYPE), record_bytes(), sk != nullptr ? sk : "-", sl != nullptr && strcmp(sl, "0") == 0 ? "off" : "on");

    const size_t slots[] = { 64, 28, 12 };
    std::vector<run_result> res;
    for (size_t n : slots) {
        res.push_back(run(model.get(), n));
    }

    int failures = 0;
    const size_t n_vec = res[0].logits.size();
    for (size_t k = 0; k < 3; ++k) {
        uint64_t all = 14695981039346656037ULL;
        int diff = 0;
        for (size_t i = 0; i < n_vec; ++i) {
            const std::vector<float> & a = res[0].logits[i];
            const std::vector<float> & b = res[k].logits[i];
            all = fnv1a(b.data(), b.size() * sizeof(float)) ^ (all * 1099511628211ULL);
            if (memcmp(a.data(), b.data(), a.size() * sizeof(float)) != 0) {
                diff++;
                if (k > 0) {
                    const int prompt = (int) (i / (1 + N_DECODE));
                    const int step   = (int) (i % (1 + N_DECODE));
                    float maxd = 0.0f;
                    for (size_t v = 0; v < a.size(); ++v) {
                        maxd = std::max(maxd, std::fabs(a[v] - b[v]));
                    }
                    printf("  MISMATCH %zu slots vs 64: %d-token prompt, %s %d, max |diff| %g\n", slots[k], PROMPT_LENS[prompt],
                        step == 0 ? "prompt logits" : "decode step", step, (double) maxd);
                }
            }
        }
        // the routing the bank size chose, from the cache's load log
        const bool to_bank = res[k].log.find("go to the prefill bank") != std::string::npos;
        const bool to_host = res[k].log.find("take the host path") != std::string::npos; // without the prefill bank
        printf("  bank %2zu slots: digest %016" PRIx64 ", %d of %zu logit vectors differ from 64 slots%s%s\n", slots[k], all, diff, n_vec,
            to_bank ? ", small ubatches -> prefill bank" : "", to_host ? ", small ubatches -> host path" : "");
        failures += diff;
        if (k == 0 && to_bank) {
            // the reference must hold every ubatch in its decode slots, or the three runs would not take different routes
            printf("  FAIL: the %zu-slot reference bank sent ubatches to the prefill bank\n", slots[k]);
            failures++;
        }
        if (k > 0 && !to_bank) {
            printf("  FAIL: the %zu-slot bank did not report sending the ubatches it cannot hold to the prefill bank\n", slots[k]);
            failures++;
        }
    }

    model.reset();
    if (tmp_env == nullptr) {
        std::filesystem::remove_all(dir);
    }
    if (failures != 0) {
        printf("test-moe-bank-invariant: FAILED (%d)\n", failures);
        return 1;
    }
    printf("test-moe-bank-invariant: OK, logits bit-identical across bank sizes\n");
    return 0;
#endif
}
