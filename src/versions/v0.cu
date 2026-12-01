#include "versions/runner.h"
#include "cpu/pipeline.h"

bool VersionRunner::run_v0(const ImageRGB& a, const ImageRGB& b, ImageRGB& output,
                           StageTimings& time, Homography3x3* h, PipelineTrace* trace) {
    return ::run_v0(a, b, output, time, h, trace);
}
