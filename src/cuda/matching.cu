#include "cuda/backend.cuh"
#include "cuda/kernel_utils.cuh"
#include "cuda/ordered_compaction.cuh"

namespace {
using cuda_detail::blocks_for;
using cuda_detail::check_launch;

using cuda_detail::Chunk;
using cuda_detail::ordered_chunk;

constexpr int kThreads = 256;
constexpr int kScanThreads = 1024;

__global__ void match_forward_kernel(const Descriptor256* desc_a, int count_a,
                                     const Descriptor256* desc_b, int count_b,
                                     int* best_index, int* best_distance, int* second_distance) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count_a) return;
    const Descriptor256 query = desc_a[i];
    int best = 256, second = 256, index = -1;
    for (int j = 0; j < count_b; ++j)
        hd::match_keep_top2(hd::hamming256(query.data, desc_b[j].data), j, best, second, index);
    best_index[i] = index;
    best_distance[i] = best;
    second_distance[i] = second;
}

__global__ void match_reverse_kernel(const Descriptor256* desc_a, int count_a,
                                     const Descriptor256* desc_b, int count_b, int* reverse_index) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= count_b) return;
    const Descriptor256 query = desc_b[j];
    int best = 256, index = -1;
    for (int i = 0; i < count_a; ++i)
        hd::match_keep_best(hd::hamming256(query.data, desc_a[i].data), i, best, index);
    reverse_index[j] = index;
}

__global__ void match_forward_tiled_kernel(const Descriptor256* desc_a, int count_a,
                                     const Descriptor256* desc_b, int count_b,
                                     int* best_index, int* best_distance, int* second_distance) {
    __shared__ Descriptor256 candidates[kThreads];
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const bool has_query = i < count_a;
    Descriptor256 query;
    if (has_query) query = desc_a[i];
    int best = 256, second = 256, index = -1;
    for (int start = 0; start < count_b; start += kThreads) {
        const int tile_size = hd::min_of(kThreads, count_b - start);
        if (threadIdx.x < tile_size) candidates[threadIdx.x] = desc_b[start + threadIdx.x];
        // Threads without a query still load candidates and participate in both barriers.
        __syncthreads();
        if (has_query) {
            for (int j = 0; j < tile_size; ++j)
                hd::match_keep_top2(hd::hamming256(query.data, candidates[j].data),
                                    start + j, best, second, index);
        }
        __syncthreads();
    }
    if (!has_query) return;
    best_index[i] = index;
    best_distance[i] = best;
    second_distance[i] = second;
}

__global__ void match_reverse_tiled_kernel(const Descriptor256* desc_a, int count_a,
                                     const Descriptor256* desc_b, int count_b, int* reverse_index) {
    __shared__ Descriptor256 candidates[kThreads];
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const bool has_query = j < count_b;
    Descriptor256 query;
    if (has_query) query = desc_b[j];
    int best = 256, index = -1;
    for (int start = 0; start < count_a; start += kThreads) {
        const int tile_size = hd::min_of(kThreads, count_a - start);
        if (threadIdx.x < tile_size) candidates[threadIdx.x] = desc_a[start + threadIdx.x];
        __syncthreads();
        if (has_query) {
            for (int i = 0; i < tile_size; ++i)
                hd::match_keep_best(hd::hamming256(query.data, candidates[i].data), start + i, best, index);
        }
        __syncthreads();
    }
    if (!has_query) return;
    reverse_index[j] = index;
}

__global__ void match_flag_kernel(int count_a, const int* best_index, const int* best_distance,
                                  const int* second_distance, const int* reverse_index,
                                  float ratio_threshold, int* flags) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count_a) return;
    const int j = best_index[i];
    flags[i] = hd::match_passes_ratio(j, best_distance[i], second_distance[i], ratio_threshold) &&
               reverse_index[j] == i;
}

__global__ void compact_matches_kernel(const int* flags, int count, const int* best_index,
                                       const int* best_distance, Match* matches, int* match_count) {
    __shared__ int scratch[kScanThreads];
    const Chunk chunk = ordered_chunk(flags, count, scratch);
    int out = chunk.offset;
    for (int i = chunk.begin; i < chunk.end; ++i) {
        if (!flags[i]) continue;
        matches[out].queryIdx = i;
        matches[out].trainIdx = best_index[i];
        matches[out].distance = best_distance[i];
        ++out;
    }
    if (threadIdx.x == 0) *match_count = chunk.total;
}

}  // namespace

int GpuBackend::read_counter(Counter slot, cudaStream_t stream) const {
    int value = 0;
    CHECK_CUDA(cudaMemcpyAsync(&value, counters_.data() + slot, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    return value;
}

int GpuBackend::match(const GpuFeatures& a, const GpuFeatures& b, cudaStream_t stream,
                      MatchingMode mode) {
    if (a.count <= 0 || b.count <= 0) return 0;
    counters_.reserve(kCounterSlots);
    forward_index_.reserve(a.count);
    forward_best_.reserve(a.count);
    forward_second_.reserve(a.count);
    flags_.reserve(a.count);
    matches_.reserve(a.count);
    reverse_index_.reserve(b.count);

    if (mode == MatchingMode::SharedTiles) {
        match_forward_tiled_kernel<<<blocks_for(a.count, kThreads), kThreads, 0, stream>>>(
            a.descriptors, a.count, b.descriptors, b.count,
            forward_index_.data(), forward_best_.data(), forward_second_.data());
        check_launch();
        match_reverse_tiled_kernel<<<blocks_for(b.count, kThreads), kThreads, 0, stream>>>(
            a.descriptors, a.count, b.descriptors, b.count, reverse_index_.data());
        check_launch();
    } else {
        match_forward_kernel<<<blocks_for(a.count, kThreads), kThreads, 0, stream>>>(
            a.descriptors, a.count, b.descriptors, b.count,
            forward_index_.data(), forward_best_.data(), forward_second_.data());
        check_launch();
        match_reverse_kernel<<<blocks_for(b.count, kThreads), kThreads, 0, stream>>>(
            a.descriptors, a.count, b.descriptors, b.count, reverse_index_.data());
        check_launch();
    }
    match_flag_kernel<<<blocks_for(a.count, kThreads), kThreads, 0, stream>>>(
        a.count, forward_index_.data(), forward_best_.data(), forward_second_.data(),
        reverse_index_.data(), cfg::kRatioThreshold, flags_.data());
    check_launch();
    compact_matches_kernel<<<1, kScanThreads, 0, stream>>>(
        flags_.data(), a.count, forward_index_.data(), forward_best_.data(),
        matches_.data(), counters_.data() + kMatchCount);
    check_launch();
    return read_counter(kMatchCount, stream);
}

std::vector<Match> GpuBackend::download_matches(int count, cudaStream_t stream) const {
    return matches_.to_host(count, stream);
}
