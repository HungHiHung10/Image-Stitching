#pragma once
#include "cuda/frontend.cuh"
#include "cuda/pinned_panorama.cuh"

enum class SeamDomain { FullCanvas, ImageAColumns };

class CudaPipeline {
public:
    explicit CudaPipeline(MatchingMode matching_mode) : matching_mode_(matching_mode) {}

    bool run_pageable(const ImageRGB& imgA, const ImageRGB& imgB, ImageRGB& panorama,
                      StageTimings& timings, Homography3x3* outH, PipelineTrace* trace,
                      SeamDomain seam_domain);
    bool run_pinned(const ImageRGB& imgA, const ImageRGB& imgB, PinnedPanorama& panorama,
                    StageTimings& timings, Homography3x3* outH, SeamDomain seam_domain);

private:
    template <typename Panorama>
    bool run_gpu(const ImageRGB& imgA, const ImageRGB& imgB, Panorama& panorama,
                 StageTimings& timings, Homography3x3* outH, PipelineTrace* trace, bool compact_seam);

    struct Stream {
        Stream() { CHECK_CUDA(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
        ~Stream() { cudaStreamDestroy(value); }
        Stream(const Stream&) = delete;
        Stream& operator=(const Stream&) = delete;
        cudaStream_t value{};
    };

    const MatchingMode matching_mode_;
    Stream stream_;
    GpuTimer h2d_, preprocess_, keypoints_, descriptors_, matching_, ransac_, blend_, d2h_;
    GpuFrontend frontend_;
    GpuFrontendImage a_, b_;
    GpuBackend backend_;
};
