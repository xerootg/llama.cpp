#pragma once

#include "common.cuh"
#include "ggml-backend-impl.h"

// whether a mat-vec node can use the fused MMVQ path
bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor);

// try and fuse nodes starting at node i and return the number of nodes to skip
int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i);

// add alloc deps for the fusions that need their inputs to stay alive (called from graph_optimize)
void ggml_cuda_fusion_add_alloc_deps(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);

// kimi-k3-spark patch 0050: per-evaluation plans of the GDN state and conv state fusions
// (GGML_CUDA_FUSE_GDN_STATE / GGML_CUDA_FUSE_CONV_STATE), made before the graph runs
void ggml_cuda_plan_gdn_state(ggml_backend_cuda_context * ctx, const ggml_cgraph * cgraph);
void ggml_cuda_plan_conv_state(ggml_backend_cuda_context * ctx, const ggml_cgraph * cgraph);
// GGML_CUDA_DUMP_GRAPH=<path>: the open dump file for this graph (debug only), nullptr when not dumping
FILE * ggml_cuda_dump_graph_file(const ggml_cgraph * cgraph);
