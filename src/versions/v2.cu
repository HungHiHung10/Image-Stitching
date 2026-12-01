#include "versions/runner.h"

bool VersionRunner::run_v2(const ImageRGB& a, const ImageRGB& b, ImageRGB& output,
                           StageTimings& time, Homography3x3* h, PipelineTrace* trace) {
    return cuda_->run_pageable(a, b, output, time, h, trace, SeamDomain::ImageAColumns);
}
