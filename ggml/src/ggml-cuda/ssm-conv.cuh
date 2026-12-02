#include "common.cuh"

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node = nullptr, ggml_tensor * silu_dst = nullptr);

// GGML_CUDA_FUSE_CONV_STATE: one-token conv step that reads the old taps from the recurrent cache row
// state_ids[0] (replacing GET_ROWS + CONCAT) and writes the shifted taps back (replacing the CPY).
void ggml_cuda_op_ssm_conv_state(ggml_backend_cuda_context & ctx, ggml_tensor * ssm_conv, ggml_tensor * silu_dst,
                                 const ggml_cuda_conv_state_args & a);
