#include "versions/runner.h"
#include <stdexcept>

VersionRunner::VersionRunner(int version) {
    if (version == 0) return;
#ifdef STITCH_CUDA
    switch (version) {
        case 1: run_ = &VersionRunner::run_v1; break;
        case 2: run_ = &VersionRunner::run_v2; break;
        case 3: run_ = &VersionRunner::run_v3; pinned_output_ = true; break;
        default: throw std::invalid_argument("Unsupported version");
    }
    cuda_.reset(new CudaPipeline(version == 1 ? MatchingMode::Global : MatchingMode::SharedTiles));
#else
    throw std::invalid_argument("GPU versions require a CUDA build");
#endif
}

bool VersionRunner::run(const ImageRGB& a, const ImageRGB& b, StageTimings& time,
                        Homography3x3* h, PipelineTrace* trace) {
    // An untimed diagnostic run must leave the measured panorama intact.
    ImageRGB diagnostic;
    return (this->*run_)(a, b, trace ? diagnostic : panorama_, time, h, trace);
}

PanoramaView VersionRunner::output() const {
#ifdef STITCH_CUDA
    if (pinned_output_) return {pinned_.width(), pinned_.height(), pinned_.data()};
#endif
    return {panorama_.width, panorama_.height, panorama_.data.data()};
}
