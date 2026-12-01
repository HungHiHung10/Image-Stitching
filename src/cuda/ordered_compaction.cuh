#pragma once
#include "core/hd_backend.h"

namespace cuda_detail {

struct Chunk {
    int begin;
    int end;
    int offset;
    int total;
};

static __device__ int block_exclusive_scan(int value, int* scratch, int& total) {
    const int tid = threadIdx.x;
    const int threads = blockDim.x;
    scratch[tid] = value;
    __syncthreads();
    for (int offset = 1; offset < threads; offset <<= 1) {
        const int addend = tid >= offset ? scratch[tid - offset] : 0;
        __syncthreads();
        scratch[tid] += addend;
        __syncthreads();
    }
    total = scratch[threads - 1];
    const int exclusive = scratch[tid] - value;
    __syncthreads();
    return exclusive;
}

static __device__ Chunk ordered_chunk(const int* flags, int count, int* scratch) {
    const int threads = blockDim.x;
    const int per_thread = (count + threads - 1) / threads;
    Chunk chunk;
    chunk.begin = hd::min_of(count, static_cast<int>(threadIdx.x) * per_thread);
    chunk.end = hd::min_of(count, chunk.begin + per_thread);
    int local = 0;
    for (int i = chunk.begin; i < chunk.end; ++i) local += flags[i] != 0;
    chunk.offset = block_exclusive_scan(local, scratch, chunk.total);
    return chunk;
}

}  // namespace cuda_detail
