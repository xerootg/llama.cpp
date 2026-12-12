#include "common.cuh"
#include "ggml.h"

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// gate_scale_in/gate_scale_out: the SCALE nodes of a fused [SCALE ->] SIGMOID -> SCALE chain feeding src[2]
void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in = nullptr, const ggml_tensor * gate_scale_out = nullptr);
// fused MUL(x, scale_in) -> ADD(base) -> SIGMOID -> SCALE, dst is the SCALE node
void ggml_cuda_op_dsv4_hc_weights(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * scale_in,
        const ggml_tensor * base, ggml_tensor * dst);

// Fused weight chain (GGML_CUDA_FUSE_HC=1): w[h] = scale_bias(sigmoid(mix[h]*s + b[h])) computed inside HC_PRE / HC_POST.
// Single-token only. Bit-identical to the MUL -> ADD -> SIGMOID -> SCALE kernels it replaces.
struct ggml_cuda_hc_affine {
    const float * mix;   // first of hc values, element stride mix_s
    int64_t       mix_s;
    const float * s;     // scalar
    const float * b;     // hc values, element stride b_s
    int64_t       b_s;
    float         sc;    // SCALE op params
    float         bi;
};
void ggml_cuda_op_dsv4_hc_pre_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_hc_affine & w);
void ggml_cuda_op_dsv4_hc_post_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_hc_affine & w);
