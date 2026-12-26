#pragma once

#include "ggml-backend.h"

#include <cstdint>
#include <map>
#include <memory>
#include <vector>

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

// The alignment that the prefill bank's landing area forces on a group's bank. The landing area is the tail of the
// group's region, one more stretch of slots after the zero record, and is mapped from a shared file: the kernel takes
// that mapping only at a page-aligned address and rounds its length up to whole pages. So with the prefill bank on the
// slot stride, hence the landing area's offset, and the landing area's size are multiples of the system page size
// (page_size); a size that already is gains no padding. Without the prefill bank, or when the store's own alignment
// (align: 4096, or the huge page size of a bank on huge pages) is above the page size, it is returned unchanged.
inline size_t llama_moe_cache_landing_align(bool prefill_bank, size_t align, size_t page_size) {
    return prefill_bank && page_size > align ? page_size : align;
}

// Which maps the split GEMV has for a decode step of n_tokens tokens: the decision of llama_moe_cache::get_split_map
// as a pure function of the store's switches, so a build without a GPU can test it (the split itself needs one).
// kind: 1 early map, 2 late map, 3 merge map, 4 the zero record's slot, 5 the iota; 6-9 the remote tier's post map,
// input, rows and merge map. split_cols_min: the smallest N-token step that takes the split (split_cols on), at most 8.
// remote_cols and remote_multi: LLAMA_EXPERT_STORE_REMOTE_COLS=1 and LLAMA_EXPERT_STORE_REMOTE_MULTI=1, the two forms
// of the batched remote tier (the first turns the single-token tier off).
// One token, with the split on: kinds 1-5, and 6-9 whenever boxes are configured (remote_on) and remote_cols is off.
// Several tokens (split_cols on, at least split_cols_min, at most 8, and 8 experts used per token): kinds 1-5 with
// the misses read locally, boxes configured or not; kinds 7-9 only when the batched tier is on too (boxes configured
// and remote_cols or remote_multi); never kind 6.
inline bool llama_moe_cache_split_map_kind(bool split, int64_t n_tokens, int kind, bool split_cols, int64_t split_cols_min,
                                           int64_t n_expert_used, bool remote_on, bool remote_cols, bool remote_multi) {
    if (!split || n_tokens < 1 ||
        (n_tokens != 1 && (!split_cols || n_tokens < split_cols_min || n_tokens > 8 || n_expert_used != 8))) {
        return false;
    }
    const bool batched = remote_on && split_cols && (remote_cols || remote_multi);
    const bool single  = remote_on && !remote_cols;
    if (n_tokens > 1) {
        switch (kind) {
            case 1: case 2: case 3: case 4: case 5: return true;
            case 7: case 8: case 9:                   return batched;
            default:                                   return false;
        }
    }
    switch (kind) {
        case 1: case 2: case 3: case 4: case 5: return true;
        case 6: case 7: case 8: case 9:          return single;
        default:                                return false;
    }
}

// Rows of the remote tiers' merge map of the expert store's bank. The map is by remote row, and the rows the batched
// tier takes in all can exceed the experts of a layer (two boxes of 32 rows for 32 experts; the single-token tier
// caps its rows at the experts used per token). n_expert: the experts of the layer; remote_rows_max: the rows of the
// remote rows buffer, the most a tier takes in all (0 without the remote tier).
inline int64_t llama_moe_cache_rmerge_rows(int64_t n_expert, int64_t remote_rows_max) {
    return n_expert > remote_rows_max ? n_expert : remote_rows_max;
}

// Rows of a remote layer's rows buffer. Each tier fills it from row 0 with the rows it takes in all: the batched
// tier its rows per box in all (a box without a rows field has 4 there), the single-token tier up to its cap (8, or
// LLAMA_EXPERT_STORE_REMOTE_ROWS). With both tiers (LLAMA_EXPERT_STORE_REMOTE_MULTI=1) the buffer holds the larger
// of the two: sized for the batched tier's count alone, one box of the default rows gave the single-token tier 4
// rows for up to 8. single_rows: 0 when the single-token tier is off (LLAMA_EXPERT_STORE_REMOTE_COLS=1).
inline int64_t llama_moe_cache_rrows(int64_t batched_rows, int64_t single_rows) {
    return batched_rows > single_rows ? batched_rows : single_rows;
}

// The single-token remote tier's cap: the rows it posts per layer at most. LLAMA_EXPERT_STORE_REMOTE_ROWS when it is
// set (1 at least), else 8; never more than the experts a token uses, nor than the wire's most rows in a request. It
// is the same for every layer and is computed once per store. Derived per layer from the rows buffer's count, which
// the batched tier raises, it crept up from the second layer on (three boxes of the default rows next to a model that
// uses more than 8 experts: 12 instead of 8). kmax: remote_client::KMAX.
inline int64_t llama_moe_cache_single_rows(bool rows_set, int64_t rows, int64_t n_expert_used, int64_t kmax) {
    const int64_t want = rows_set ? (rows > 1 ? rows : 1) : 8;
    const int64_t most = n_expert_used < kmax ? n_expert_used : kmax;
    return want < most ? want : most;
}

// The two variables of the batched remote tier are not set at the same time (docs/moe-cache.md): the first turns
// the single-token tier off, the second keeps it on. The store's constructor refuses them together.
inline bool llama_moe_cache_remote_vars_ok(bool remote_cols, bool remote_multi) {
    return !(remote_cols && remote_multi);
}

// Whether the group of a cache snapshot can be applied to the live group of the same index, as a pure function so a
// build without an expert store can test it (the restore itself needs one). Only the record size has to match: the
// entries are filtered by the group's current membership during the restore, so a layer that joined or left the group
// between the save and the restore (the draft layer of MTP is one) only means the layers the snapshot does not cover
// start cold. A record size that differs would misplace every record, so the snapshot is rejected.
inline bool llama_moe_cache_snapshot_group_ok(uint64_t record_size_saved, uint64_t record_size_now) {
    return record_size_saved == record_size_now;
}

// Whether one entry of a cache snapshot's group belongs to the live group `group`, as a pure function for the same
// reason. The key is layer * n_expert + expert with the model's layer index, so a layer that joins or leaves a group
// renumbers nothing. layer_group[il] is the live group of layer il, -1 for a layer without one. An entry of a layer
// that left the group, or a key outside the model, is dropped; the restore reads every kept record from the live
// store, so a kept entry is always its own layer's and expert's bytes.
inline bool llama_moe_cache_snapshot_entry_ok(int32_t key, uint32_t n_expert, const std::vector<int32_t> & layer_group, int32_t group) {
    if (key < 0 || n_expert == 0 || group < 0) {
        return false;
    }
    const uint64_t il = (uint64_t) key / n_expert;
    return il < layer_group.size() && layer_group[il] == group;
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

    // the prefill bank serves every ubatch over 32 tokens and every smaller one whose experts the decode slots of its
    // layer group cannot hold (so a ubatch never leaves the GPU kernels because the bank is small): true if map is
    // a layer's prefill map, i.e. get_slot_map sent the ubatch there
    bool is_prefill_map(const ggml_tensor * map) const;

    // the experts of w in the cache, nullptr if w is not cached; n_tokens and n_used (0: the model's) select the view
    // of the same lookup as get_slot_map (the prefill bank's or the decode slots')
    ggml_tensor * get_experts(const ggml_tensor * w, int64_t n_tokens = 0, int64_t n_used = 0) const;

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
    // Remote experts (LLAMA_EXPERT_STORE_REMOTE_CONFIG, layers with experts in the remote set only, else nullptr): kind 6 the
    // map of the "moe_rpost-<il>" post, 7 the layer's expert input (F32 [n_in]) the graph copies there before the
    // post, 8 the remote rows (F32 [n_out, n_remote_rows]), 9 their merge positions (I32 [1, n_expert] at least, by
    // remote row). An N-token decode (LLAMA_EXPERT_STORE_SPLIT_COLS=1) has no kind 6 and, boxes or no boxes, kinds 1-5
    // with the misses read locally; with the batched remote tier on (LLAMA_EXPERT_STORE_REMOTE_COLS=1 or
    // LLAMA_EXPERT_STORE_REMOTE_MULTI=1) its own 7 (the inputs of the N tokens, F32 [8*n_in]), 8 and 9.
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
