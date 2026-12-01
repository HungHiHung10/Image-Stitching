#pragma once
#include "cuda/cuda_utils.cuh"

namespace cuda_detail {

inline int blocks_for(long long count, int threads) {
    return static_cast<int>((count + threads - 1) / threads);
}

inline void check_launch() {
    CHECK_CUDA(cudaGetLastError());
}

}  // namespace cuda_detail
