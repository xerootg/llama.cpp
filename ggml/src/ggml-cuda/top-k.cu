#include "argsort.cuh"
#include "top-k.cuh"

// Adjusted implementation thresholds from #28547, can be overridden at build time
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
// not measured on HIP/MUSA, keep the old split
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 1024
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 512
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC

#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT
#    define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT 4096
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT

// bitonic up to this width while nrows fits in one wave of SMs, 0 disables
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 0
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 1024
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS

#ifdef GGML_CUDA_USE_CUB
#    include <cub/cub.cuh>
// DeviceTopK has a race condition before CCCL 3.4.3.
// https://github.com/NVIDIA/cccl/pull/10627
#    if (CCCL_MAJOR_VERSION > 3 || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION > 4) || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION == 4 && CCCL_PATCH_VERSION >= 3))
#        define CUB_TOP_K_AVAILABLE
#        include <cuda/iterator>
using namespace cub;
#    endif  // CCCL >= 3.4.3
#endif      // GGML_CUDA_USE_CUB

// max rows for the per-row DeviceTopK / CUB argsort path before switching to radix / bitonic
#ifndef GGML_CUDA_TOP_K_NROWS_THRESHOLD
#    ifdef CUB_TOP_K_AVAILABLE
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 2
#    else
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 1
#    endif
#endif // GGML_CUDA_TOP_K_NROWS_THRESHOLD

#ifdef CUB_TOP_K_AVAILABLE

static void top_k_cub(ggml_cuda_pool & pool,
                      const float *    src,
                      int *            dst,
                      const int        ncols,
                      const int        k,
                      cudaStream_t     stream) {
    auto requirements = cuda::execution::require(cuda::execution::determinism::not_guaranteed,
                                                 cuda::execution::output_ordering::unsorted);
    auto stream_env   = cuda::stream_ref{ stream };
    auto env          = cuda::std::execution::env{ stream_env, requirements };

    auto indexes_in = cuda::make_counting_iterator(0);

    size_t temp_storage_bytes = 0;
    CUDA_CHECK(DeviceTopK::MaxPairs(nullptr, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst, ncols, k,
                         env));

    ggml_cuda_pool_alloc<uint8_t> temp_storage_alloc(pool, temp_storage_bytes);
    void *                        d_temp_storage = temp_storage_alloc.get();

    CUDA_CHECK(DeviceTopK::MaxPairs(d_temp_storage, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst,
                         ncols, k, env));
}

#endif                            // CUB_TOP_K_AVAILABLE

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

static __device__ __forceinline__ uint32_t top_k_float_to_ordered(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U;
    return bits ^ mask;
}

// one state per cache line, so the gather atomics of different rows do not compete
struct alignas(128) top_k_radix_state {
    uint32_t prefix;
    uint32_t prefix_mask;
    int rank;
    int greater_count;
};

static __global__ void top_k_radix_init(top_k_radix_state * states, int nrows, int k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < nrows) {
        states[row] = {0, 0, k, 0};
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_histogram(
        const float * __restrict__ src,
        const top_k_radix_state * __restrict__ states,
        int * __restrict__ block_histograms,
        int ncols,
        int block_cols,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    const int64_t col_begin = (int64_t) row_block * block_cols;
    const int64_t col_end   = min(col_begin + block_cols, (int64_t) ncols);
    __shared__ int histogram[NBINS];

    histogram[tid] = 0;
    __syncthreads();

    const top_k_radix_state state = states[row];
    for (int64_t col = col_begin + tid; col < col_end; col += BLOCK_SIZE) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if ((key & state.prefix_mask) == state.prefix) {
            atomicAdd(&histogram[(key >> shift) & (NBINS - 1)], 1);
        }
    }
    __syncthreads();

    const size_t histogram_offset =
        ((size_t) row * blocks_per_row + row_block) * NBINS;
    block_histograms[histogram_offset + tid] = histogram[tid];
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_select(
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ int histogram[NBINS];

    int count = 0;
    for (int row_block = 0; row_block < blocks_per_row; ++row_block) {
        const size_t offset = ((size_t) row * blocks_per_row + row_block) * NBINS;
        count += block_histograms[offset + tid];
    }
    histogram[tid] = count;
    __syncthreads();

    if (tid == 0) {
        top_k_radix_state state = states[row];
        int bin = NBINS - 1;
        while (bin > 0 && histogram[bin] < state.rank) {
            state.rank -= histogram[bin--];
        }
        state.prefix |= (uint32_t) bin << shift;
        state.prefix_mask |= (uint32_t) (NBINS - 1) << shift;
        states[row] = state;
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_gather(
        const float * __restrict__ src,
        int * __restrict__ dst,
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int ncols,
        int block_cols,
        int k,
        int blocks_per_row) {
    constexpr int NBINS     = 1 << RADIX_BITS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    __shared__ int warp_ties[nwarps];

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const float * row_src = src + (size_t) row * ncols;
    int * row_dst = dst + (size_t) row * k;
    top_k_radix_state * state = &states[row];
    const uint32_t threshold = state->prefix;
    const int rank = state->rank;

    // each warp reads a contiguous part of the contiguous range of the block
    const int     warp_cols  = block_cols / nwarps;
    const int64_t warp_begin = (int64_t) row_block * block_cols + warp * warp_cols;
    const int64_t warp_end   = min(warp_begin + warp_cols, (int64_t) ncols);

    int nties = 0;
    for (int64_t col = warp_begin + lane; col < warp_end; col += warp_size) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if (key > threshold) {
            const int pos = atomicAdd(&state->greater_count, 1);
            row_dst[pos] = col;
        } else if (key == threshold) {
            nties++;
        }
    }

    // the ties fill the last rank slots in column order, the lowest columns win.
    // the histograms of the last pass count the ties of each block in the bin of the threshold.
    const int * block_ties = block_histograms + (size_t) row * blocks_per_row * NBINS + (threshold & (NBINS - 1));
    int pos = 0;
    for (int b = lane; b < row_block; b += warp_size) {
        pos += block_ties[b * NBINS];
    }
    pos = warp_reduce_sum<warp_size>(pos);
    if (pos >= rank || block_ties[row_block * NBINS] == 0) {
        return; // the same result in all threads of the block
    }

    nties = warp_reduce_sum<warp_size>(nties);
    if (lane == 0) {
        warp_ties[warp] = nties;
    }
    __syncthreads();
    for (int w = 0; w < warp; ++w) {
        pos += warp_ties[w];
    }

    // pos is the same in all lanes of the warp, so the lanes leave the loop together
    const int pos_end = min(pos + nties, rank);
    for (int64_t tile = warp_begin; tile < warp_end && pos < pos_end; tile += warp_size) {
        const int64_t col    = tile + lane;
        const bool    is_tie = col < warp_end && top_k_float_to_ordered(row_src[col]) == threshold;

        const ggml_cuda_thread_mask_t ties = ggml_cuda_ballot(is_tie);
        const int tie_pos = pos + ggml_cuda_popc(ties & (((ggml_cuda_thread_mask_t) 1 << lane) - 1));
        if (is_tie && tie_pos < pos_end) {
            row_dst[k - rank + tie_pos] = col;
        }
        pos += ggml_cuda_popc(ties);
    }
}

static void top_k_radix_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int RADIX_BITS = 8;
    constexpr int NBINS = 1 << RADIX_BITS;
    const int blocks_per_row = (int) std::min<int64_t>(((int64_t) ncols + 1023) / 1024, 64);
    // each block of a row reads a contiguous range of whole tiles
    const int block_cols = (int) (((int64_t) ncols + blocks_per_row * BLOCK_SIZE - 1) / (blocks_per_row * BLOCK_SIZE) * BLOCK_SIZE);

    // chunk the rows to bound the histogram memory to 64 MB
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) blocks_per_row * NBINS * sizeof(int), nrows);

    ggml_cuda_pool_alloc<top_k_radix_state> states_alloc(pool, chunk_nrows);
    ggml_cuda_pool_alloc<int> histograms_alloc(pool, (size_t) chunk_nrows * blocks_per_row * NBINS);
    top_k_radix_state * states = states_alloc.get();
    int * histograms = histograms_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        top_k_radix_init<<<(iter_nrows + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(states, iter_nrows, k);

        const dim3 row_grid(blocks_per_row * iter_nrows);
        for (int shift = 32 - RADIX_BITS; shift >= 0; shift -= RADIX_BITS) {
            top_k_radix_histogram<BLOCK_SIZE, RADIX_BITS>
                <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                    src, states, histograms, ncols, block_cols, blocks_per_row, shift);
            top_k_radix_select<BLOCK_SIZE, RADIX_BITS>
                <<<iter_nrows, BLOCK_SIZE, 0, stream>>>(histograms, states, blocks_per_row, shift);
        }

        top_k_radix_gather<BLOCK_SIZE, RADIX_BITS>
            <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                src, dst, histograms, states, ncols, block_cols, k, blocks_per_row);

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

static void top_k_argsort_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, bool use_cub, cudaStream_t stream) {
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) ncols * sizeof(int), nrows);

    ggml_cuda_pool_alloc<int> tmp_alloc(pool, (size_t) ncols * chunk_nrows);
    int * tmp = tmp_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        if (use_cub) {
#ifdef GGML_CUDA_USE_CUB
            argsort_f32_i32_cuda_cub(pool, src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
#else
            GGML_ABORT("CUB is not available");
#endif // GGML_CUDA_USE_CUB
        } else {
            argsort_f32_i32_cuda_bitonic(src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
        }
        CUDA_CHECK(cudaMemcpy2DAsync(dst, k * sizeof(int), tmp, ncols * sizeof(int), k * sizeof(int), iter_nrows,
                                     cudaMemcpyDeviceToDevice, stream));

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

// patch 0056: exact batch-invariant top-k by radix select. The result is defined by the total order of patch 0054
// (value descending with -0 equal to +0, then lower index first): the k first entries of that order, in that order.
// Every key (value, index) is unique, so any exact algorithm gives the same bytes; this one reads the row five times
// (four 8-bit histogram passes for the k-th value, one ordered pass that keeps the k winners) and sorts only the k
// winners in shared memory, where 0054 sorted the whole row. One block per row: nothing depends on the other rows.
static __device__ __forceinline__ uint32_t top_k_bi_key(const float v) {
    const uint32_t b = __float_as_uint(v == 0.0f ? 0.0f : v); // -0 sorts with +0
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);         // larger float -> larger key
}

template <int nthreads>
__launch_bounds__(nthreads, 1)
static __global__ void k_top_k_bi_exact(const float * __restrict__ x, int * __restrict__ dst, const int ncols, const int k,
                                        const int k_pad) {
    extern __shared__ unsigned long long top_k_bi_cand[]; // k_pad keys: (key << 32) | ~index, 0 = padding
    __shared__ uint32_t hist[256];
    __shared__ uint32_t warp_cnt[nthreads/WARP_SIZE];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ uint32_t s_need;  // winners still to place among the keys that match the prefix
    __shared__ uint32_t s_taken; // winners collected
    __shared__ uint32_t s_eq_seen;
    __shared__ bool     s_done;

    static_assert(nthreads % WARP_SIZE == 0 && nthreads/WARP_SIZE <= WARP_SIZE, "bad nthreads");
    const int     tid  = threadIdx.x;
    const int     lane = tid % WARP_SIZE;
    const int     warp = tid / WARP_SIZE;
    const float * xr   = x   + int64_t(blockIdx.x)*ncols;
    int         * dr   = dst + int64_t(blockIdx.x)*k;

    if (tid == 0) {
        s_prefix = 0;
        s_mask   = 0;
        s_need   = k;
    }

    // the k-th largest key, 8 bits at a time from the top
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = tid; i < 256; i += nthreads) {
            hist[i] = 0;
        }
        __syncthreads();
        const uint32_t prefix = s_prefix;
        const uint32_t mask   = s_mask;
        for (int i = tid; i < ncols; i += nthreads) {
            const uint32_t u = top_k_bi_key(xr[i]);
            if ((u & mask) == prefix) {
                atomicAdd(&hist[(u >> shift) & 0xFF], 1u);
            }
        }
        __syncthreads();
        if (warp == 0) {
            // lane l owns bins 255-8l down to 248-8l; find the bin where the count from the top reaches s_need
            const uint32_t need = s_need;
            uint32_t sum = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                sum += hist[255 - 8*lane - j];
            }
            uint32_t incl = sum;
#pragma unroll
            for (int off = 1; off < WARP_SIZE; off <<= 1) {
                const uint32_t t = ggml_cuda_shfl_up(incl, off, WARP_SIZE);
                if (lane >= off) {
                    incl += t;
                }
            }
            const uint32_t excl  = incl - sum;
            const uint32_t found = (uint32_t) ggml_cuda_ballot(incl >= need);
            const int      owner = __ffs(found) - 1; // found != 0: the matching keys number at least need
            if (lane == owner) {
                uint32_t acc = excl;
                int bin = 255 - 8*lane;
                for (int j = 0; j < 7; ++j, --bin) {
                    const uint32_t h = hist[bin];
                    if (acc + h >= need) {
                        break;
                    }
                    acc += h;
                }
                s_need   = need - acc;
                s_prefix = prefix | (uint32_t(bin) << shift);
                s_mask   = mask   | (0xFFu << shift);
            }
        }
        __syncthreads();
    }

    // keep every key above the k-th and the first (by index) s_need keys equal to it
    const uint32_t kth   = s_prefix;
    const uint32_t n_eq  = s_need;
    if (tid == 0) {
        s_taken   = 0;
        s_eq_seen = 0;
    }
    __syncthreads();
    for (int base = 0; base < ncols; base += nthreads) {
        const int i = base + tid;
        uint32_t u  = 0;
        if (i < ncols) {
            u = top_k_bi_key(xr[i]);
        }
        const bool     gt  = i < ncols && u >  kth;
        const bool     eq  = i < ncols && u == kth;
        const int      subwarp_shift = (ggml_cuda_get_physical_warp_size() == 64) ? (tid & 32) : 0;
        const uint32_t bal = (uint32_t) (uint64_t(ggml_cuda_ballot(eq)) >> subwarp_shift);
        if (lane == 0) {
            warp_cnt[warp] = __popc(bal);
        }
        __syncthreads();
        uint32_t before = s_eq_seen + __popc(bal & ((1u << lane) - 1u));
        for (int w = 0; w < warp; ++w) {
            before += warp_cnt[w];
        }
        if (gt || (eq && before < n_eq)) {
            const uint32_t slot = atomicAdd(&s_taken, 1u);
            top_k_bi_cand[slot] = (uint64_t(u) << 32) | uint64_t(0xFFFFFFFFu - uint32_t(i));
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t total = 0;
            for (int w = 0; w < nthreads/WARP_SIZE; ++w) {
                total += warp_cnt[w];
            }
            s_eq_seen += total;
            s_done     = s_taken >= uint32_t(k);
        }
        __syncthreads();
        if (s_done) {
            break; // uniform: s_done changes only between the next two barriers
        }
    }
    for (int j = k + tid; j < k_pad; j += nthreads) {
        top_k_bi_cand[j] = 0;
    }
    __syncthreads();

    // sort the winners, largest key first (keys are unique, padding last)
    for (int kk = 2; kk <= k_pad; kk <<= 1) {
        for (int j = kk >> 1; j > 0; j >>= 1) {
            for (int t = tid; t < k_pad; t += nthreads) {
                const int ixj = t ^ j;
                if (ixj > t) {
                    const unsigned long long a = top_k_bi_cand[t];
                    const unsigned long long b = top_k_bi_cand[ixj];
                    if ((t & kk) == 0 ? a < b : a > b) {
                        top_k_bi_cand[t]   = b;
                        top_k_bi_cand[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
    for (int j = tid; j < k; j += nthreads) {
        dr[j] = int(0xFFFFFFFFu - uint32_t(top_k_bi_cand[j] & 0xFFFFFFFFull));
    }
}

// false: not handled (k too large for shared memory), the caller sorts
static bool top_k_bi_exact_cuda(const float * x, int * dst, const int64_t ncols, const int64_t nrows, const int64_t k,
                                cudaStream_t stream) {
    if (k < 1 || k > ncols || ncols > INT_MAX || nrows > INT_MAX) {
        return false;
    }
    const int    k_pad  = next_power_of_2((int) k);
    const size_t nbytes = size_t(k_pad) * sizeof(unsigned long long);
    if (nbytes > ggml_cuda_info().devices[ggml_cuda_get_device()].smpb) {
        return false;
    }
    if (ncols <= 2048) {
        k_top_k_bi_exact<256><<<(int) nrows, 256, nbytes, stream>>>(x, dst, (int) ncols, (int) k, k_pad);
    } else {
        k_top_k_bi_exact<1024><<<(int) nrows, 1024, nbytes, stream>>>(x, dst, (int) ncols, (int) k, k_pad);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const float *       src0_d = (const float *) src0->data;
    int *               dst_d  = (int *) dst->data;
    cudaStream_t        stream = ctx.stream();

    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t    ncols = src0->ne[0];
    const int64_t    nrows = ggml_nrows(src0);
    const int64_t    k     = dst->ne[0];
    ggml_cuda_pool & pool  = ctx.pool();

    const int device = ggml_cuda_get_device();

    // patch 0054: batch invariance. The k first entries of the total-order argsort: the selected set (and its order)
    // does not depend on the number of rows, the row width beyond the live entries or tie handling of a kernel.
    // patch 0056: the same k entries in the same order from an exact radix select (one block per row) instead of
    // sorting the whole row; GGML_CUDA_BI_TOPK_SORT=1 keeps the 0054 full sort (same bytes, for A/B timing).
    if (ggml_cuda_batch_invariant() && !ggml_cuda_bi_topk_sort() && top_k_bi_exact_cuda(src0_d, dst_d, ncols, nrows, k, stream)) {
        return;
    }
    if (ggml_cuda_batch_invariant()) {
        const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) ncols * sizeof(int), nrows);
        ggml_cuda_pool_alloc<int> tmp_alloc(pool, (size_t) ncols * chunk_nrows);
        for (int64_t i = 0; i < nrows; i += chunk_nrows) {
            const int iter_nrows = std::min(chunk_nrows, nrows - i);
            argsort_f32_i32_cuda_bi(pool, src0_d, tmp_alloc.get(), ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
            CUDA_CHECK(cudaMemcpy2DAsync(dst_d, k * sizeof(int), tmp_alloc.get(), ncols * sizeof(int), k * sizeof(int), iter_nrows,
                                         cudaMemcpyDeviceToDevice, stream));
            src0_d += (size_t) ncols * iter_nrows;
            dst_d  += (size_t) k     * iter_nrows;
        }
        return;
    }

#ifdef CUB_TOP_K_AVAILABLE
    // a single row always uses DeviceTopK if available
    const bool bitonic_short    = nrows > 1 && ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#else
    const bool bitonic_short    = ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#endif // CUB_TOP_K_AVAILABLE
    const bool bitonic_few_rows = nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD &&
                                  ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS &&
                                  nrows <= ggml_cuda_info().devices[device].nsm;

    if (bitonic_short || bitonic_few_rows) {
        // the padded row must fit in shared memory
        const int ncols_pad = next_power_of_2(ncols);
        if (ncols_pad * sizeof(int) <= ggml_cuda_info().devices[device].smpb) {
            top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, false, stream);
            return;
        }
    }

    if (nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD) {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
        return;
    }

#ifdef CUB_TOP_K_AVAILABLE
    // TODO: Assess perf of `DeviceBatchedTopK` for multi-row TopK & CCCL >= 3.5.0, re-running perf sweep of https://github.com/ggml-org/llama.cpp/pull/28713
    for (int64_t i = 0; i < nrows; i++) {
        top_k_cub(pool, src0_d + i * ncols, dst_d + i * k, ncols, k, stream);
    }
#elif defined(GGML_CUDA_USE_CUB)  // CUB_TOP_K_AVAILABLE
    if (ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT) {
        top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, true, stream);
    } else {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
    }
#else                             // GGML_CUDA_USE_CUB
    top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
#endif                            // CUB_TOP_K_AVAILABLE
}
