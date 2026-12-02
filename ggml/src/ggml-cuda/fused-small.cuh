#pragma once
#include "common.cuh"

// GGML_CUDA_FUSE_KDA: KDA gate chain MUL(x, b broadcast) -> SCALE -> SIGMOID -> SCALE in one kernel,
// bit-identical to the four kernels it replaces (each intermediate rounded exactly as before).
void ggml_cuda_op_mul_scale_sigmoid_scale(ggml_backend_cuda_context & ctx, const ggml_tensor * mul,
                                          const ggml_tensor * sc1, const ggml_tensor * sc2, ggml_tensor * dst);
