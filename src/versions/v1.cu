#include "versions/runner.h"

bool VersionRunner::run_v1(const ImageRGB& a, const ImageRGB& b, ImageRGB& output,
                           StageTimings& time, Homography3x3* h, PipelineTrace* trace) {
    return cuda_->run_pageable(a, b, output, time, h, trace, SeamDomain::FullCanvas);
}
