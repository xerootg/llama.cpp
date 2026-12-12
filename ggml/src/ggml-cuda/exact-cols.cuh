#pragma once

// kimi-k3-spark patch 0033 (exact cols): switches and scratch shared by ggml-cuda.cu and fusion.cu
// (upstream #33087 moved the fusion code into fusion.cu)

#include "common.cuh"

#include <cstdlib>
#include <cstring>

[[maybe_unused]] static bool ggml_cuda_exact_mmvq_cols() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_MMVQ_EXACT_COLS"); return e != nullptr && atoi(e) != 0; }();
    return on;
}

// Replay production singleton arithmetic while retaining row-local fusion.
[[maybe_unused]] static bool ggml_cuda_exact_cols() {
    static const bool enabled = [] { const char * e = getenv("GGML_CUDA_EXACT_COLS"); return e != nullptr && atoi(e) != 0; }();
    return enabled;
}

enum class ggml_cuda_fusion_class : unsigned { shared_expert, topk_moe, moe_weighted_reduction, gdn_cache, ssm_scan_cache, snake, matvec, multi_add, multi_mul, rms_norm_rope, rms_norm_scale, rms_norm, rope_set_rows, ssm_conv, softcap, relu_sqr, unary_mul };
// Parse exact comma-delimited names once; dispatch uses only a bit test.
[[maybe_unused]] static bool ggml_cuda_fusion_class_disabled(ggml_cuda_fusion_class cls) {
    static const unsigned mask = [] {
        const char * value = getenv("GGML_CUDA_DISABLE_FUSION_CLASSES");
        const char * names[] = {"shared_expert", "topk_moe", "moe_weighted_reduction", "gdn_cache", "ssm_scan_cache", "snake", "matvec", "multi_add", "multi_mul", "rms_norm_rope", "rms_norm_scale", "rms_norm", "rope_set_rows", "ssm_conv", "softcap", "relu_sqr", "unary_mul"};
        unsigned result = 0;
        if (value) {
            for (const char * p = value; *p;) {
                const char * end = strchr(p, ',');
                if (!end) { end = p + strlen(p); }
                for (unsigned i = 0; i < sizeof(names)/sizeof(names[0]); ++i) {
                    if (strlen(names[i]) == size_t(end - p) && memcmp(p, names[i], end - p) == 0) {
                        result |= 1u << i;
                    }
                }
                p = *end ? end + 1 : end;
            }
        }
        return result;
    }();
    return (mask & (1u << static_cast<unsigned>(cls))) != 0;
}

// Conversion buffers are warmed once per context/stream/slot and retained for capture.
template <typename T> struct ggml_cuda_exact_pool_alloc {
    ggml_backend_cuda_context & ctx;
    int slot;
    T * ptr = nullptr;
    ggml_cuda_pool_alloc<T> fallback;
    ggml_cuda_exact_pool_alloc(ggml_backend_cuda_context & c, int s) : ctx(c), slot(s) {}
    ggml_cuda_exact_pool_alloc(ggml_backend_cuda_context & c, int s, size_t n) : ctx(c), slot(s) { alloc(n); }
    T * alloc(size_t n) {
        if (ggml_cuda_exact_cols()) {
            ctx.reserve_exact_blas(slot, n * sizeof(T));
            ptr = (T *) ctx.exact_blas[slot][ctx.curr_stream_no]->ptr;
        } else {
            ptr = fallback.alloc(ctx.pool(), n);
        }
        return ptr;
    }
    T * get() const { return ptr; }
};

// Retain old arenas: captured graphs may still reference them after growth.
// Main scheduler preallocates in graph_optimize; direct backend callers warm here.
struct ggml_cuda_exact_scratch {
    ggml_backend_cuda_context & ctx;
    int stream;
    unsigned slot;
    char * ptr = nullptr;
    explicit ggml_cuda_exact_scratch(ggml_backend_cuda_context & c) :
        ctx(c), stream(c.curr_stream_no), slot(c.exact_scratch_depth[stream]++) {
        GGML_ASSERT(slot < 2);
    }
    ggml_cuda_exact_scratch(ggml_backend_cuda_context & c, size_t n) : ggml_cuda_exact_scratch(c) { alloc(n); }
    void alloc(size_t n) {
        ctx.reserve_exact_scratch(n);
        ptr = (char *) ctx.exact_scratch[stream]->ptr + slot * ctx.exact_scratch[stream]->size;
    }
    char * get() const { return ptr; }
    ~ggml_cuda_exact_scratch() { --ctx.exact_scratch_depth[stream]; }
};
