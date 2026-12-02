#include "common.cuh"
#include "ggml.h"

// fused-kernel recurrent-state output; strides in elements (per-seq stride is always D, set in-kernel)
struct ggml_cuda_gated_delta_net_fused_cache {
    float * data;        // rollback slot 0
    int64_t slot_stride; // between rollback slots (0 when K==1)
    // GGML_CUDA_FUSE_GDN_STATE: read the input state straight from the cache rows the elided GET_ROWS
    // would have gathered (row state_ids[seq] of state_base, row stride in floats). nullptr = use src[5].
    const float *   state_base = nullptr;
    const int32_t * state_ids  = nullptr;
    int64_t         state_row_stride = 0;
    int64_t         state_n_rows     = 0; // > 0 (GGML_CUDA_GDN_STATE_CHECK=1): the kernel traps on a row outside the table
};

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// same op, but writes the snapshot(s) into the cache instead of dst (see ggml_cuda_try_gdn_cache_fusion)
void ggml_cuda_op_gated_delta_net_fused_cache(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
                                              ggml_cuda_gated_delta_net_fused_cache cache);
