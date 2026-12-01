#pragma once
#include "core/common.h"
#ifdef STITCH_CUDA
#include "cuda/pipeline.cuh"
#include <memory>
#endif

struct PanoramaView {
    int width;
    int height;
    const uint8_t* pixels;
};

class VersionRunner {
public:
    explicit VersionRunner(int version);
    bool run(const ImageRGB& a, const ImageRGB& b, StageTimings& time,
             Homography3x3* h, PipelineTrace* trace = nullptr);
    PanoramaView output() const;

private:
    using Run = bool (VersionRunner::*)(const ImageRGB&, const ImageRGB&, ImageRGB&,
                                        StageTimings&, Homography3x3*, PipelineTrace*);

    bool run_v0(const ImageRGB&, const ImageRGB&, ImageRGB&,
                StageTimings&, Homography3x3*, PipelineTrace*);
#ifdef STITCH_CUDA
    bool run_v1(const ImageRGB&, const ImageRGB&, ImageRGB&,
                StageTimings&, Homography3x3*, PipelineTrace*);
    bool run_v2(const ImageRGB&, const ImageRGB&, ImageRGB&,
                StageTimings&, Homography3x3*, PipelineTrace*);
    bool run_v3(const ImageRGB&, const ImageRGB&, ImageRGB&,
                StageTimings&, Homography3x3*, PipelineTrace*);
    bool pinned_output_ = false;
    PinnedPanorama pinned_;
    std::unique_ptr<CudaPipeline> cuda_;
#endif
    Run run_ = &VersionRunner::run_v0;
    ImageRGB panorama_;
};
