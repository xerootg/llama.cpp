#pragma once

#include "common.cuh"

// Dispatch IQ3_KT / IQ4_KT (row-metadata 4-byte float prefix + packed superblocks) using byte strides.
void kt_cuda_mul_mat_vec_q(
    ggml_type type_x,
    const void * vx,
    const void * vy,
    const int32_t * ids,
    const ggml_cuda_mm_fusion_args_device & fusion,
    float * dst,
    int64_t ncols_x,
    int64_t nrows_x,
    int64_t ncols_dst,
    int64_t stride_row_x_bytes,
    int64_t stride_col_y,
    int64_t stride_col_dst,
    int64_t nchannels_x,
    int64_t nchannels_y,
    int64_t nchannels_dst,
    int64_t stride_channel_x_bytes,
    int64_t stride_channel_y,
    int64_t stride_channel_dst,
    int64_t nsamples_x,
    int64_t nsamples_y,
    int64_t stride_sample_x_bytes,
    int64_t stride_sample_y,
    int64_t stride_sample_dst,
    int64_t nsamples_dst,
    int64_t ids_stride,
    cudaStream_t stream);

void kt_cuda_mul_mat_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    const ggml_tensor * ids,
    ggml_tensor * dst,
    const ggml_cuda_mm_fusion_args_device & fusion,
    int32_t zero_slot,
    cudaStream_t stream);

template <typename dst_t>
void kt_cuda_get_rows(
    ggml_type src0_type,
    const void * src0_d,
    const int32_t * src1_d,
    dst_t * dst_d,
    int64_t ne00,
    size_t nb01,
    size_t nb02,
    size_t nb03,
    int64_t ne10,
    int64_t ne11,
    int64_t ne12,
    size_t nb10,
    size_t nb11,
    size_t nb12,
    size_t nb1,
    size_t nb2,
    size_t nb3,
    cudaStream_t stream);

template <typename dst_t>
void kt_cuda_dequantize_rows(
    const void * src0_d,
    ggml_type src0_type,
    dst_t * dst_d,
    int64_t ne00,
    int64_t ne01,
    int64_t ne02,
    int64_t ne03,
    size_t nb01,
    size_t nb02,
    size_t nb03,
    cudaStream_t stream);
