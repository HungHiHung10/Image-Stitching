#include "cuda/backend.cuh"
#include "cuda/kernel_utils.cuh"

namespace {
using cuda_detail::blocks_for;
using cuda_detail::check_launch;

constexpr int kThreads = 256;
constexpr int kSeamThreads = 1024;
constexpr int kTile = 16;
constexpr int kExposureTerms = 12;
constexpr int kErrorTerms = 2;

struct Mat3 {
    double m[9];
};

struct WarpGeometry {
    hd::RgbView a;
    hd::RgbView b;
    Mat3 h_inv;
    float offset_x;
    float offset_y;
    int width;
    int height;
};

struct BlendParams {
    double gain[3];
    double bias[3];
};

__global__ void prepare_warp(GpuImage a, GpuImage b, Mat3 h, GpuWarpSetup* setup) {
    setup->layout = hd::canvas_layout(h.m, a.width, a.height, b.width, b.height);
    setup->invertible = hd::invert_h(h.m, setup->h_inv);
}

template <int Terms>
__device__ void block_reduce_sums(double (&values)[Terms], unsigned long long& count) {
    __shared__ double sums[Terms][kThreads];
    __shared__ unsigned long long counts[kThreads];
    const int tid = threadIdx.x;
    for (int k = 0; k < Terms; ++k) sums[k][tid] = values[k];
    counts[tid] = count;
    __syncthreads();
    for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            for (int k = 0; k < Terms; ++k) sums[k][tid] += sums[k][tid + stride];
            counts[tid] += counts[tid + stride];
        }
        __syncthreads();
    }
    for (int k = 0; k < Terms; ++k) values[k] = sums[k][0];
    count = counts[0];
}

__device__ bool sample_position(long long sample, int grid_w, int grid_h, const WarpGeometry& g,
                                float& ax, float& ay) {
    if (sample >= static_cast<long long>(grid_w) * grid_h) return false;
    const int px = static_cast<int>(sample % grid_w) * cfg::kExposureStride;
    const int py = static_cast<int>(sample / grid_w) * cfg::kExposureStride;
    ax = px - g.offset_x;
    ay = py - g.offset_y;
    return true;
}

__global__ void exposure_stats_kernel(WarpGeometry g, int grid_w, int grid_h, double* partial_sums,
                                      unsigned long long* partial_counts) {
    double terms[kExposureTerms] = {};
    unsigned long long used = 0;
    float ax, ay, a[3], b[3];
    const long long sample = static_cast<long long>(blockIdx.x) * kThreads + threadIdx.x;
    if (sample_position(sample, grid_w, grid_h, g, ax, ay) &&
        hd::overlap_samples(g.a, g.b, g.h_inv.m, ax, ay, a, b) && hd::exposure_usable(a, b)) {
        used = 1;
        for (int c = 0; c < 3; ++c) {
            terms[c] = b[c];
            terms[3 + c] = a[c];
            terms[6 + c] = b[c] * b[c];
            terms[9 + c] = b[c] * a[c];
        }
    }
    block_reduce_sums<kExposureTerms>(terms, used);
    if (threadIdx.x == 0) {
        for (int k = 0; k < kExposureTerms; ++k) partial_sums[blockIdx.x * kExposureTerms + k] = terms[k];
        partial_counts[blockIdx.x] = used;
    }
}

__global__ void exposure_fit_kernel(const double* partial_sums, const unsigned long long* partial_counts,
                                    int blocks, GpuExposureState* state) {
    double terms[kExposureTerms] = {};
    unsigned long long used = 0;
    for (int block = threadIdx.x; block < blocks; block += kThreads) {
        for (int k = 0; k < kExposureTerms; ++k) terms[k] += partial_sums[block * kExposureTerms + k];
        used += partial_counts[block];
    }
    block_reduce_sums<kExposureTerms>(terms, used);
    if (threadIdx.x == 0) {
        state->exposure_samples = used;
        hd::exposure_fit(used, terms, terms + 3, terms + 6, terms + 9, state->gain, state->bias);
    }
}

__global__ void exposure_error_kernel(WarpGeometry g, int grid_w, int grid_h, const GpuExposureState* state,
                                      double* partial_sums, unsigned long long* partial_counts) {
    double terms[kErrorTerms] = {};
    unsigned long long used = 0;
    float ax, ay, a[3], b[3];
    const long long sample = static_cast<long long>(blockIdx.x) * kThreads + threadIdx.x;
    if (sample_position(sample, grid_w, grid_h, g, ax, ay) &&
        hd::overlap_samples(g.a, g.b, g.h_inv.m, ax, ay, a, b)) {
        for (int c = 0; c < 3; ++c) {
            terms[0] += hd::raw_abs_error(a[c], b[c]);
            terms[1] += hd::corrected_abs_error(a[c], b[c], state->gain[c], state->bias[c]);
        }
        used = 3;
    }
    block_reduce_sums<kErrorTerms>(terms, used);
    if (threadIdx.x == 0) {
        for (int k = 0; k < kErrorTerms; ++k) partial_sums[blockIdx.x * kErrorTerms + k] = terms[k];
        partial_counts[blockIdx.x] = used;
    }
}

__global__ void exposure_decide_kernel(const double* partial_sums, const unsigned long long* partial_counts,
                                       int blocks, GpuExposureState* state) {
    double terms[kErrorTerms] = {};
    unsigned long long used = 0;
    for (int block = threadIdx.x; block < blocks; block += kThreads) {
        for (int k = 0; k < kErrorTerms; ++k) terms[k] += partial_sums[block * kErrorTerms + k];
        used += partial_counts[block];
    }
    block_reduce_sums<kErrorTerms>(terms, used);
    if (threadIdx.x == 0) {
        state->error_samples = used;
        state->raw_error = terms[0];
        state->corrected_error = terms[1];
        const hd::ExposureDecision decision = hd::exposure_decide(
            state->exposure_samples, used, terms[0], terms[1], state->gain, state->bias);
        state->compensate = decision.compensate ? 1 : 0;
        state->use_seam = decision.use_seam ? 1 : 0;
        state->overlap_mae = decision.overlap_mae;
    }
}

__global__ void seam_cost_kernel(WarpGeometry g, BlendParams p, float* cost, int first_x, int width) {
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    const int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (column >= width || py >= g.height) return;
    const int px = first_x + column;
    float a[3], b[3];
    float value = -1.0f;
    if (hd::overlap_samples(g.a, g.b, g.h_inv.m, px - g.offset_x, py - g.offset_y, a, b)) {
        for (int c = 0; c < 3; ++c) b[c] = static_cast<float>(hd::exposure_apply(p.gain[c], p.bias[c], b[c]));
        value = hd::abs_diff_sum(a, b);
    }
    cost[static_cast<size_t>(py) * width + column] = value;
}

__global__ void seam_dp_kernel(const float* cost, int width, int height, double* row_a, double* row_b,
                               int8_t* parent, int* seam_x, int first_x) {
    __shared__ double min_values[kSeamThreads];
    __shared__ int min_indices[kSeamThreads];
    const int tid = threadIdx.x;
    const double inf = hd::infinity_of();
    double* previous = row_a;
    double* current = row_b;
    for (int px = tid; px < width; px += kSeamThreads) previous[px] = inf;
    __syncthreads();
    int first_y = -1, last_y = -1;
    for (int py = 0; py < height; ++py) {
        const float* cost_row = cost + static_cast<size_t>(py) * width;
        int8_t* parent_row = parent + static_cast<size_t>(py) * width;
        int any = 0;
        for (int px = tid; px < width; px += kSeamThreads) {
            const float pixel = cost_row[px];
            double value = inf;
            if (pixel >= 0.0f) {
                any = 1;
                const double pixel_cost = hd::seam_pixel_cost(pixel);
                if (first_y < 0) {
                    value = pixel_cost;
                } else {
                    int direction;
                    const double best = hd::seam_best_previous(previous, width, px, direction);
                    if (hd::is_finite(best)) {
                        value = best + pixel_cost;
                        parent_row[px] = static_cast<int8_t>(direction);
                    }
                }
            }
            current[px] = value;
        }
        if (__syncthreads_or(any)) {
            if (first_y < 0) first_y = py;
            last_y = py;
            double* swap = previous;
            previous = current;
            current = swap;
        }
    }
    double best_value = inf;
    int best_index = width;
    for (int px = tid; px < width; px += kSeamThreads) {
        if (previous[px] < best_value || (previous[px] == best_value && px < best_index)) {
            best_value = previous[px];
            best_index = px;
        }
    }
    min_values[tid] = best_value;
    min_indices[tid] = best_index;
    __syncthreads();
    for (int stride = kSeamThreads / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            const double value = min_values[tid + stride];
            const int index = min_indices[tid + stride];
            if (value < min_values[tid] || (value == min_values[tid] && index < min_indices[tid])) {
                min_values[tid] = value;
                min_indices[tid] = index;
            }
        }
        __syncthreads();
    }
    if (tid == 0 && first_y >= 0) {
        // V1 chooses canvas column zero when all terminal costs are infinite.
        // If that column was excluded its parents were all zero as well.
        if (first_x > 0 && !hd::is_finite(min_values[0])) {
            for (int py = last_y; py >= first_y; --py) seam_x[py] = 0;
            return;
        }
        int x = min_indices[0];
        for (int py = last_y; py >= first_y; --py) {
            seam_x[py] = first_x + x;
            x += parent[static_cast<size_t>(py) * width + x];
            x = hd::seam_clamp_x(x, width);
        }
    }
}

__global__ void warp_blend_kernel(WarpGeometry g, BlendParams p, const int* seam_x, int use_seam,
                                  uint8_t* panorama) {
    const int px = blockIdx.x * blockDim.x + threadIdx.x;
    const int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= g.width || py >= g.height) return;
    const int seam = use_seam ? seam_x[py] : -1;
    hd::warp_blend_pixel(g.a, g.b, g.h_inv.m, g.offset_x, g.offset_y, p.gain, p.bias, seam, px, py,
                         panorama + (static_cast<size_t>(py) * g.width + px) * 3);
}

}  // namespace

void GpuBackend::warp_and_blend(const GpuImage& a, const GpuImage& b, const Homography3x3& h,
                                BlendInfo* info, cudaStream_t stream, bool compact_seam) {
    if (info) *info = BlendInfo{};
    Mat3 transform;
    for (int i = 0; i < 9; ++i) transform.m[i] = h.h[i];
    warp_setup_.reserve(1);
    prepare_warp<<<1, 1, 0, stream>>>(a, b, transform, warp_setup_.data());
    check_launch();
    GpuWarpSetup setup{};
    warp_setup_.download(&setup, 1, stream);
    CHECK_CUDA(cudaStreamSynchronize(stream));
    layout_ = setup.layout;
    const int width = layout_.width;
    const int height = layout_.height;
    if (width <= 0 || height <= 0 || width > cfg::kMaxCanvasSide ||
        height > cfg::kMaxCanvasSide || double(width) * height > cfg::kMaxCanvasPixels)
        throw std::runtime_error("Implausible canvas; check input overlap and matches");
    const size_t pixels = static_cast<size_t>(width) * height;
    panorama_.reserve(pixels * 3);
    if (info) {
        info->canvas_w = width;
        info->canvas_h = height;
        info->offset_x = layout_.offset_x;
        info->offset_y = layout_.offset_y;
    }
    WarpGeometry g;
    if (!setup.invertible) {
        panorama_.fill_bytes(0, pixels * 3, stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        return;
    }
    for (int i = 0; i < 9; ++i) g.h_inv.m[i] = setup.h_inv[i];
    g.a = hd::RgbView{a.data, a.width, a.height};
    g.b = hd::RgbView{b.data, b.width, b.height};
    g.offset_x = layout_.offset_x;
    g.offset_y = layout_.offset_y;
    g.width = width;
    g.height = height;

    const int grid_w = (width + cfg::kExposureStride - 1) / cfg::kExposureStride;
    const int grid_h = (height + cfg::kExposureStride - 1) / cfg::kExposureStride;
    const int sample_blocks = blocks_for(static_cast<long long>(grid_w) * grid_h, kThreads);
    partial_sums_.reserve(static_cast<size_t>(sample_blocks) * kExposureTerms);
    partial_counts_.reserve(sample_blocks);
    exposure_.reserve(1);
    seam_x_.reserve(height);

    exposure_stats_kernel<<<sample_blocks, kThreads, 0, stream>>>(
        g, grid_w, grid_h, partial_sums_.data(), partial_counts_.data());
    check_launch();
    exposure_fit_kernel<<<1, kThreads, 0, stream>>>(
        partial_sums_.data(), partial_counts_.data(), sample_blocks, exposure_.data());
    check_launch();
    exposure_error_kernel<<<sample_blocks, kThreads, 0, stream>>>(
        g, grid_w, grid_h, exposure_.data(), partial_sums_.data(), partial_counts_.data());
    check_launch();
    exposure_decide_kernel<<<1, kThreads, 0, stream>>>(
        partial_sums_.data(), partial_counts_.data(), sample_blocks, exposure_.data());
    check_launch();
    GpuExposureState state;
    exposure_.download(&state, 1, stream);
    CHECK_CUDA(cudaStreamSynchronize(stream));

    log_message(LogLevel::Process) << "Blend: exposure="
        << (state.compensate ? "affine" : "unchanged")
        << ", overlap MAE=" << state.overlap_mae
        << ", seam=" << (state.use_seam ? "optimal" : "feather") << "\n";

    BlendParams params;
    for (int c = 0; c < 3; ++c) {
        params.gain[c] = state.gain[c];
        params.bias[c] = state.bias[c];
    }
    const dim3 tile(kTile, kTile);
    const dim3 grid(blocks_for(width, kTile), blocks_for(height, kTile));
    if (state.use_seam) {
        // overlap_samples requires 0 <= px - offset_x < a.width - 1.
        // Round outward so fractional offsets always retain every valid column.
        const int first_x = compact_seam ? static_cast<int>(std::floor(g.offset_x)) : 0;
        const int end_x = compact_seam ? hd::min_of(width, static_cast<int>(std::ceil(g.offset_x)) + a.width) : width;
        const int seam_width = end_x - first_x;
        const size_t seam_pixels = static_cast<size_t>(seam_width) * height;
        const dim3 seam_grid(blocks_for(seam_width, kTile), grid.y);
        seam_cost_.reserve(seam_pixels);
        seam_parent_.reserve(seam_pixels);
        seam_rows_.reserve(2 * static_cast<size_t>(seam_width));
        seam_parent_.fill_bytes(0, seam_pixels, stream);
        seam_x_.fill_bytes(0xFF, height, stream);
        seam_cost_kernel<<<seam_grid, tile, 0, stream>>>(g, params, seam_cost_.data(), first_x, seam_width);
        check_launch();
        seam_dp_kernel<<<1, kSeamThreads, 0, stream>>>(seam_cost_.data(), seam_width, height, seam_rows_.data(),
                                                       seam_rows_.data() + seam_width, seam_parent_.data(),
                                                       seam_x_.data(), first_x);
        check_launch();
    }
    warp_blend_kernel<<<grid, tile, 0, stream>>>(g, params, seam_x_.data(), state.use_seam, panorama_.data());
    check_launch();

    if (info) {
        info->exposure_applied = state.compensate != 0;
        info->overlap_mae = state.overlap_mae;
        info->seam_used = state.use_seam != 0;
        for (int c = 0; c < 3; ++c) {
            info->gain[c] = state.gain[c];
            info->bias[c] = state.bias[c];
        }
        info->seam_x = state.use_seam ? seam_x_.to_host(height, stream) : std::vector<int>(height, -1);
    }
}

void GpuBackend::download_panorama(ImageRGB& panorama, cudaStream_t stream) const {
    panorama.width = layout_.width;
    panorama.height = layout_.height;
    panorama.channels = 3;
    panorama.data.resize(static_cast<size_t>(layout_.width) * layout_.height * 3);
    copy_panorama_async(panorama.data.data(), stream);
    CHECK_CUDA(cudaStreamSynchronize(stream));
}

void GpuBackend::copy_panorama_async(uint8_t* host_pixels, cudaStream_t stream) const {
    panorama_.download(host_pixels, static_cast<size_t>(layout_.width) * layout_.height * 3, stream);
}
