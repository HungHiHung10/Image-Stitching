#include "versions/runner.h"

bool VersionRunner::run_v3(const ImageRGB& a, const ImageRGB& b, ImageRGB& output,
                           StageTimings& time, Homography3x3* h, PipelineTrace* trace) {
    // The diagnostic dump uses a separate pageable output with the same seam mode.
    if (trace) return cuda_->run_pageable(a, b, output, time, h, trace, SeamDomain::ImageAColumns);
    return cuda_->run_pinned(a, b, pinned_, time, h, SeamDomain::ImageAColumns);
}
