#pragma once

#include "ggml-backend.h"

#include <cstdint>
#include <map>
#include <memory>
#include <vector>

// Select a usable remote worker holding expert (bit bx in mask) with minimum current load,
// breaking ties round-robin starting at rr_cursor.
inline int llama_moe_cache_pick_remote_box(
        uint64_t mask,
        size_t nb,
        const uint8_t * usable,
        const int32_t * load,
        const int32_t * cap_per_box,
        int32_t add_load,
        uint32_t & rr_cursor) {
    if (mask == 0 || nb == 0 || usable == nullptr || load == nullptr) {
        return -1;
    }
    const size_t n = nb > 64 ? 64 : nb;
    const size_t start = n > 1 ? (size_t) (rr_cursor % (uint32_t) n) : 0;
    int best_bx = -1;
    int32_t best_load = 0;
    for (size_t step = 0; step < n; ++step) {
        const size_t bx = (start + step) % n;
        if ((mask & (uint64_t(1) << bx)) == 0 || !usable[bx]) {
            continue;
        }
        if (cap_per_box != nullptr && load[bx] + add_load > cap_per_box[bx]) {
            continue;
        }
        if (best_bx < 0 || load[bx] < best_load) {
            best_bx = (int) bx;
            best_load = load[bx];
        }
    }
    if (best_bx >= 0 && (mask & (mask - 1)) != 0) {
        rr_cursor++;
    }
    return best_bx;
}

// Minimum bank alignment for CUDA MMVQ/MMQ and dequantization loads; zero means unaudited.
inline size_t llama_moe_cache_cuda_alignment(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q8_0:
            return 2;
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_IQ3_KT:
        case GGML_TYPE_IQ4_KT:
            return 4;
        default:
            return 0;
    }
}

inline bool llama_moe_cache_byte_stride_aligned(size_t alignment, size_t block_size, size_t part_off, size_t row_stride) {
    // Check block_size too: an odd block would misalign the next block even when rows are aligned.
    return alignment != 0 && 4096 % alignment == 0 && block_size % alignment == 0 &&
        part_off % alignment == 0 && row_stride % alignment == 0;
}

struct llama_model;

// keeps the most recently used experts of host-resident MoE layers in a device buffer
// each layer has a slot map in host memory: when the scheduler copies it to the device, the copy callback uploads the missing experts
class llama_moe_cache {
public:
    // backends are all the backends of the context, each GPU gets its own cache of the given size for the layers assigned to it
    llama_moe_cache(const llama_model & model, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size);
    ~llama_moe_cache();

    // the device that caches layer il
    ggml_backend_t backend(int32_t il) const;

    // the slot map of layer il, if its experts can be read from the cache for n_tokens tokens, nullptr otherwise
    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used) const;

    // the experts of w in the cache, nullptr if w is not cached
    ggml_tensor * get_experts(const ggml_tensor * w, int64_t n_tokens = 0) const;

    // kimi-k3-spark patch 0003: predictive prefetch (LLAMA_EXPERT_STORE_PREFETCH=1, expert store with the slot maps on
    // the GPU and the asynchronous host-bank hook): the graph adds a lookup named "moe_prefetch-<il>" of the experts
    // that layer il's router picks on the previous layer's input, and the cache reads the predicted misses while the
    // GPU still works on the previous layer. A wrong guess only costs a read.
    bool prefetch_enabled() const;

    // kimi-k3-spark patch 0003: self-prefetch (LLAMA_EXPERT_STORE_SELF_PREFETCH=1, same requirements): the graph posts
    // layer il's real selected experts as a "moe_prefetch-<il>" lookup right after the router, then runs the work that
    // does not need the routed experts (shared expert, latent down projection) before the real lookup, so the misses
    // are read while the GPU computes. The real lookup still plans and waits as before: correctness never depends on it.
    bool self_prefetch_enabled() const;
    // LLAMA_EXPERT_STORE_SHARED_EARLY=1 (split GEMV): models that support it build the shared expert before the routed
    // experts and queue it right after the early lookup, so it computes while the layer's misses are read or computed
    // remotely. Node order only; the predictive prefetch implies it where its predictor needs the shared expert.
    bool shared_early() const;
    // LLAMA_EXPERT_STORE_PREFETCH_EARLY=1 (split GEMV, predictor inputs 0-2): the prediction of the next layer is
    // posted right after the shared expert, before this layer's early matmuls and real lookup, instead of after the
    // real lookup, which gives its reads the time of the early matmuls and the wait as well
    bool prefetch_early() const;
    // kimi-k3-spark patch 0003: split expert GEMV (LLAMA_EXPERT_STORE_SPLIT=1, same requirements, single-token decode):
    // the graph looks the selected experts up twice, early ("moe_early-<il>", the experts already complete in the bank,
    // the rest pointing at a zero record) and for real (the misses, the rest pointing at the zero record), runs the
    // expert matmuls on both and merges the rows (merge map), so the resident experts compute while the misses are
    // read. get_split_map: kind 1 early map, 2 late map, 3 merge map, 4 the zero record's slot as an I32 [1, 1].
    bool split_enabled() const;
    // kind 5: an I32 [n_expert_used] of 0, 1, ...; the late and merge maps are read by position with its first
    // split_late_rows() entries.
    // Remote experts (LLAMA_EXPERT_STORE_REMOTE, layers with experts in the remote set only, else nullptr): kind 6 the
    // map of the "moe_rpost-<il>" post, 7 the layer's expert input (F32 [n_in]) the graph copies there before the
    // post, 8 the remote rows (F32 [n_out, n_remote_rows]), 9 their merge positions (I32 [1, n_expert], by position)
    ggml_tensor * get_split_map(int32_t il, int64_t n_tokens, int kind) const;
    int split_late_rows() const;
    // remote experts: true (the default) when the early lookup itself sends the remote requests, so the graph copies
    // the experts' input (kind 7) before the early lookup and builds no "moe_rpost-<il>" post;
    // LLAMA_EXPERT_STORE_REMOTE_LATE_POST=1 restores the separate post after the early lookup
    bool remote_post_early() const;
    // the experts of w in the cache with the zero record included (one more slot), for the split matmuls
    ggml_tensor * get_experts_split(const ggml_tensor * w) const;

    // kimi-k3-spark patch 0003: true when the slot-map lookups run on the GPU (LLAMA_EXPERT_STORE_GPU_SLOTS, the
    // asynchronous host-bank hook); false when they run in the CPU split and the fills happen in the CPU graph hook
    bool lookups_on_gpu() const;

    // kimi-k3-spark patch 0003: what the predictive prefetch applies the next layer's router to
    // (LLAMA_EXPERT_STORE_PREFETCH_INPUT): 0 = this layer's router input, 1 = the alternative the model passes
    // (Kimi K3: the un-normed FFN input plus the shared expert's output, under the next layer's FFN norm)
    int prefetch_input() const;

    // ggml_backend_sched copy callback, returns false if src is not a slot map
    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph);

    // for large batches: copy the experts of w that are in the cache, starting at expert e and up to expert last, to the copy dst of w
    // returns the number of experts copied, 0 if expert e is not in the cache
    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last);

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

    // kimi-k3-spark patch 0003: expert store (LLAMA_EXPERT_STORE=<file from tools/repack-experts.py>).
    // The cache lives in host RAM and is filled from the store with O_DIRECT reads; small batches are served
    // through the slot maps (filled from the CPU graph hook), large batches are read into pinned staging
    // and uploaded from there by the scheduler copy callback.
    // x: the experts' input of the MUL_MAT_ID (its src1), ids_host: the ids' data on the host in the ids' layout
    // (both may be nullptr: the staged path then serves every expert locally)
    bool fill_prefill(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, const ggml_tensor * ids, const std::vector<bool> & used,
                      const ggml_tensor * x = nullptr, const int32_t * ids_host = nullptr);
    void prefill_reset();

    // Remote prefill (LLAMA_EXPERT_STORE_REMOTE_PREFILL=<experts per box per layer>, staged prefill with the remote
    // tier): whole experts of a prompt batch are computed by the boxes that hold them, rows for every token that
    // routed to them, while the Spark reads and uploads the rest. The graph merges the rows into the experts' output
    // with a set_rows: kind 7 the experts' input the graph copies before the bank lookup, kind 8 the rows (F32
    // [n_out, n_used*n_tokens], host memory the GPU reads in place), kind 9 their merge positions (I32 [n_used*n_tokens];
    // a row that is not remote points at the scratch row n_used*n_tokens the graph pads the output with). nullptr when
    // the path does not apply to (il, n_tokens, n_used). A query: the graph then tells the cache whether it merges
    // layer il's rows at that shape with prefill_remote_arm (on = the set_rows is in the graph), once per MoE layer per
    // graph build, so the hooks never post for a graph without the merge.
    ggml_tensor * get_prefill_remote(int32_t il, int64_t n_tokens, int64_t n_used, int kind) const;
    void prefill_remote_arm(int32_t il, int64_t n_tokens, int64_t n_used, bool on) const;
    // a prompt computed in pieces: the context parks the prompt graph's wiring while interleaved steps run and
    // restores it before the next piece (the per-layer words, swapped; empty = none)
    std::vector<int64_t> prefill_remote_wiring_exchange(std::vector<int64_t> v);

    struct impl; // named outside the class by llama_moe_cache_make_room (patch 0045)

private:
    std::unique_ptr<impl> pimpl;
};

using llama_moe_cache_ptr = std::unique_ptr<llama_moe_cache>;

// kimi-k3-spark patch 0045: elastic KV. Called before the KV cache maps `bytes` more GPU memory (on the GB10 that is
// host memory): the expert cache's memory valve releases least recently used slots until the host would keep its
// reserve with those bytes taken. The valve re-arms them by itself once the memory is free again. No-op without a
// running valve.
void llama_moe_cache_make_room(size_t bytes);

// kimi-k3-spark patch 0060: bytes of host cache slots the memory valve could still release (down to its floor), so a
// caller can tell whether a growth of the KV cache can be met without taking memory that is promised elsewhere.
// SIZE_MAX when there is no valve (nothing to account against).
size_t llama_moe_cache_releasable();
// patch 0060: host MemAvailable the valve keeps besides a make_room() request (0 without a valve)
size_t llama_moe_cache_valve_reserve();
