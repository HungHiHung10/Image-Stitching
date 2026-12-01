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
constexpr int kRefitOk = 2;

__global__ void compact_indices_kernel(const int* flags, int count, int* indices, int* index_count) {
    __shared__ int scratch[kScanThreads];
    const Chunk chunk = ordered_chunk(flags, count, scratch);
    int out = chunk.offset;
    for (int i = chunk.begin; i < chunk.end; ++i)
        if (flags[i]) indices[out++] = i;
    if (threadIdx.x == 0) *index_count = chunk.total;
}

__global__ void gather_points_kernel(const Keypoint* keypoints_a, const Keypoint* keypoints_b,
                                     const Match* matches, int count, float* src, float* dst) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= count) return;
    const Keypoint& b = keypoints_b[matches[k].trainIdx];
    const Keypoint& a = keypoints_a[matches[k].queryIdx];
    src[2 * k] = b.x;
    src[2 * k + 1] = b.y;
    dst[2 * k] = a.x;
    dst[2 * k + 1] = a.y;
}

__global__ void hypothesis_kernel(const float* src, const float* dst, int count, int iterations,
                                  uint32_t seed, GpuModel* models, int* valid) {
    const int iter = blockIdx.x * blockDim.x + threadIdx.x;
    if (iter >= iterations) return;
    int sample[4];
    bool ok = hd::ransac_sample(seed, static_cast<uint32_t>(iter), static_cast<uint32_t>(count), sample);
    if (ok) {
        float s[8], d[8];
        for (int k = 0; k < 4; ++k) {
            s[2 * k] = src[2 * sample[k]];
            s[2 * k + 1] = src[2 * sample[k] + 1];
            d[2 * k] = dst[2 * sample[k]];
            d[2 * k + 1] = dst[2 * sample[k] + 1];
        }
        GpuModel& model = models[iter];
        ok = hd::dlt_fit(s, d, 4, model.h) && hd::invert_h(model.h, model.h_inv);
    }
    valid[iter] = ok ? 1 : 0;
}

__global__ void score_kernel(const float* src, const float* dst, int count, const GpuModel* models,
                             const int* valid, float threshold_sq, int* scores) {
    __shared__ double h[9];
    __shared__ double h_inv[9];
    __shared__ int partial[kThreads];
    const int iter = blockIdx.x;
    const int tid = threadIdx.x;
    if (!valid[iter]) {
        if (tid == 0) scores[iter] = 0;
        return;
    }
    if (tid < 9) h[tid] = models[iter].h[tid];
    else if (tid < 18) h_inv[tid - 9] = models[iter].h_inv[tid - 9];
    __syncthreads();
    int local = 0;
    for (int k = tid; k < count; k += kThreads) {
        const double error = hd::symmetric_error_sq(h, h_inv, dst[2 * k], dst[2 * k + 1], src[2 * k], src[2 * k + 1]);
        local += hd::is_inlier(error, threshold_sq) ? 1 : 0;
    }
    partial[tid] = local;
    __syncthreads();
    for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        __syncthreads();
    }
    if (tid == 0) scores[iter] = partial[0];
}

__device__ bool better_score(int score, int iter, int best_score, int best_iter) {
    return score > best_score || (score == best_score && iter < best_iter);
}

__global__ void select_kernel(const int* scores, int iterations, int* best_iter, int* best_score) {
    __shared__ int top_scores[kScanThreads];
    __shared__ int top_iters[kScanThreads];
    const int tid = threadIdx.x;
    int score = -1, iter = iterations;
    for (int i = tid; i < iterations; i += kScanThreads) {
        if (better_score(scores[i], i, score, iter)) {
            score = scores[i];
            iter = i;
        }
    }
    top_scores[tid] = score;
    top_iters[tid] = iter;
    __syncthreads();
    for (int stride = kScanThreads / 2; stride > 0; stride >>= 1) {
        if (tid < stride && better_score(top_scores[tid + stride], top_iters[tid + stride],
                                         top_scores[tid], top_iters[tid])) {
            top_scores[tid] = top_scores[tid + stride];
            top_iters[tid] = top_iters[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        *best_iter = top_iters[0];
        *best_score = top_scores[0];
    }
}

__global__ void inlier_flag_kernel(const float* src, const float* dst, int count, const GpuModel* model,
                                   float threshold_sq, int* flags) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= count) return;
    const double error = hd::symmetric_error_sq(model->h, model->h_inv, dst[2 * k], dst[2 * k + 1],
                                                src[2 * k], src[2 * k + 1]);
    flags[k] = hd::is_inlier(error, threshold_sq) ? 1 : 0;
}

__global__ void gather_inliers_kernel(const float* src, const float* dst, const int* inliers, int count,
                                      float* inlier_src, float* inlier_dst) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= count) return;
    const int k = inliers[t];
    inlier_src[2 * t] = src[2 * k];
    inlier_src[2 * t + 1] = src[2 * k + 1];
    inlier_dst[2 * t] = dst[2 * k];
    inlier_dst[2 * t + 1] = dst[2 * k + 1];
}

__global__ void refit_kernel(const float* inlier_src, const float* inlier_dst, int count,
                             GpuModel* model, int* status) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    int result = 0;
    if (hd::dlt_fit(inlier_src, inlier_dst, count, model->h))
        result = hd::invert_h(model->h, model->h_inv) ? kRefitOk : 1;
    *status = result;
}

}  // namespace

int GpuBackend::collect_inliers(const GpuModel* model, int match_count, DeviceBuffer<int>& out, Counter slot,
                                cudaStream_t stream) {
    const float threshold_sq = cfg::kInlierThresholdPx * cfg::kInlierThresholdPx;
    inlier_flag_kernel<<<blocks_for(match_count, kThreads), kThreads, 0, stream>>>(
        src_points_.data(), dst_points_.data(), match_count, model, threshold_sq, flags_.data());
    check_launch();
    compact_indices_kernel<<<1, kScanThreads, 0, stream>>>(
        flags_.data(), match_count, out.data(), counters_.data() + slot);
    check_launch();
    return read_counter(slot, stream);
}

bool GpuBackend::estimate_homography(const GpuFeatures& a, const GpuFeatures& b, const Match* matches,
                                     int match_count, Homography3x3& h, int& inlier_count,
                                     cudaStream_t stream) {
    inlier_count = 0;
    if (match_count < 4) return false;
    const int iterations = cfg::kRansacIters;
    const float threshold_sq = cfg::kInlierThresholdPx * cfg::kInlierThresholdPx;
    counters_.reserve(kCounterSlots);
    src_points_.reserve(2 * static_cast<size_t>(match_count));
    dst_points_.reserve(2 * static_cast<size_t>(match_count));
    inlier_src_.reserve(2 * static_cast<size_t>(match_count));
    inlier_dst_.reserve(2 * static_cast<size_t>(match_count));
    flags_.reserve(match_count);
    inliers_.reserve(match_count);
    refined_inliers_.reserve(match_count);
    models_.reserve(iterations);
    valid_.reserve(iterations);
    scores_.reserve(iterations);
    current_model_.reserve(1);
    refined_model_.reserve(1);

    gather_points_kernel<<<blocks_for(match_count, kThreads), kThreads, 0, stream>>>(
        a.keypoints, b.keypoints, matches, match_count, src_points_.data(), dst_points_.data());
    check_launch();
    hypothesis_kernel<<<blocks_for(iterations, kThreads), kThreads, 0, stream>>>(
        src_points_.data(), dst_points_.data(), match_count, iterations, cfg::kRansacSeed,
        models_.data(), valid_.data());
    check_launch();
    score_kernel<<<iterations, kThreads, 0, stream>>>(
        src_points_.data(), dst_points_.data(), match_count, models_.data(), valid_.data(),
        threshold_sq, scores_.data());
    check_launch();
    select_kernel<<<1, kScanThreads, 0, stream>>>(
        scores_.data(), iterations, counters_.data() + kBestIter, counters_.data() + kBestScore);
    check_launch();
    int best[2];
    CHECK_CUDA(cudaMemcpyAsync(best, counters_.data() + kBestIter, sizeof(best), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    const int best_iter = best[0];
    const int best_score = best[1];
    if (best_score < 4) return false;

    CHECK_CUDA(cudaMemcpyAsync(current_model_.data(), models_.data() + best_iter, sizeof(GpuModel),
                               cudaMemcpyDeviceToDevice, stream));
    int count = collect_inliers(current_model_.data(), match_count, inliers_, kInlierCount, stream);
    for (int pass = 0; pass < cfg::kRefitPasses; ++pass) {
        gather_inliers_kernel<<<blocks_for(count, kThreads), kThreads, 0, stream>>>(
            src_points_.data(), dst_points_.data(), inliers_.data(), count,
            inlier_src_.data(), inlier_dst_.data());
        check_launch();
        refit_kernel<<<1, 1, 0, stream>>>(inlier_src_.data(), inlier_dst_.data(), count,
                                          refined_model_.data(), counters_.data() + kRefitStatus);
        check_launch();
        if (read_counter(kRefitStatus, stream) != kRefitOk) break;
        const int refined = collect_inliers(refined_model_.data(), match_count, refined_inliers_,
                                            kRefinedCount, stream);
        if (refined < 4) break;
        current_model_.swap(refined_model_);
        inliers_.swap(refined_inliers_);
        count = refined;
    }
    GpuModel model;
    current_model_.download(&model, 1, stream);
    CHECK_CUDA(cudaStreamSynchronize(stream));
    for (int i = 0; i < 9; ++i) h.h[i] = model.h[i];
    inlier_count = count;
    return count >= 4;
}

std::vector<int> GpuBackend::download_inliers(int count, cudaStream_t stream) const {
    return inliers_.to_host(count, stream);
}
