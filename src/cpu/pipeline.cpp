// ============================================================================
// CSC14120 - Parallel Programming | Final Project: Panorama Image Stitching
// Module: v0_stitching.cpp (Sequential Pipeline Orchestrator)
// Author: Nguyen Huu Khanh Hung - 23120271 (Member 3)
// Lead Role: System, Data, Profiling & Notebook Lead
//
// Description:
// Integrates Front-end (Stages 1-3) and Back-end (Stages 4-6) into the V0 pipeline
// with isolated, accurate per-stage CPU timing measurements.
// ============================================================================

#include "cpu/pipeline.h"
#include "core/logging.h"
#include "core/validation.h"
#include <algorithm>
#include <iostream>
// Integration validation by Member 3; original code, no external adaptation.

bool run_v0(const ImageRGB& imgA,
            const ImageRGB& imgB,
            ImageRGB& panorama,
            StageTimings& timings,
            Homography3x3* outH,
            PipelineTrace* trace) {
    timings = StageTimings{};
    panorama = ImageRGB{};
    if (trace) *trace = PipelineTrace{};
    for (const auto* image : {&imgA, &imgB}) {
        if (image->width <= 0 || image->height <= 0 || image->channels != 3 ||
            image->data.size() != size_t(image->width) * image->height * 3) {
            log_message(LogLevel::Error) << "Invalid RGB input\n";
            return false;
        }
    }
    CpuTimer timer;
    CpuTimer stage_timer;

    timer.start();

    // ------------------------------------------------------------------------
    // Stage 1: Preprocessing (RGB to Gray + Gaussian Blur)
    // ------------------------------------------------------------------------
    stage_timer.start();
    ImageGray grayA = v0_rgb_to_gray(imgA);
    ImageGray blurA = v0_gaussian_blur(grayA);

    ImageGray grayB = v0_rgb_to_gray(imgB);
    ImageGray blurB = v0_gaussian_blur(grayB);
    timings.stage1_preprocess_ms = stage_timer.stop();
    if (trace) {
        trace->blurredA = blurA;
        trace->blurredB = blurB;
    }

    // ------------------------------------------------------------------------
    // Stage 2: Keypoint Detection (FAST / Harris + NMS + Top-K)
    // ------------------------------------------------------------------------
    stage_timer.start();
    std::vector<Keypoint> kptsA = v0_detect_keypoints(blurA, cfg::kMaxKeypoints);
    std::vector<Keypoint> kptsB = v0_detect_keypoints(blurB, cfg::kMaxKeypoints);
    timings.stage2_keypoint_ms = stage_timer.stop();
    log_message(LogLevel::Process) << "Keypoints: A=" << kptsA.size()
                                   << ", B=" << kptsB.size() << "\n";
    if (trace) {
        trace->kptsA = kptsA;
        trace->kptsB = kptsB;
    }

    // ------------------------------------------------------------------------
    // Stage 3: Feature Description (BRIEF 256-bit Binary Descriptor)
    // ------------------------------------------------------------------------
    stage_timer.start();
    std::vector<Descriptor256> descA = v0_compute_descriptors(blurA, kptsA);
    std::vector<Descriptor256> descB = v0_compute_descriptors(blurB, kptsB);
    timings.stage3_descriptor_ms = stage_timer.stop();
    if (trace) {
        trace->descA = descA;
        trace->descB = descB;
    }

    // ------------------------------------------------------------------------
    // Stage 4: Feature Matching (Hamming Distance + Lowe's Ratio Test)
    // ------------------------------------------------------------------------
    stage_timer.start();
    std::vector<Match> matches = v0_match_descriptors(descA, descB, cfg::kRatioThreshold);
    timings.stage4_matching_ms = stage_timer.stop();
    log_message(LogLevel::Process) << "Mutual ratio matches: " << matches.size() << "\n";
    if (trace) trace->matches = matches;

    if (!check_match_count(matches.size())) return false;

    // ------------------------------------------------------------------------
    // Stage 5: Homography Estimation (RANSAC 4-point DLT)
    // ------------------------------------------------------------------------
    stage_timer.start();
    Homography3x3 H_BtoA;
    std::vector<int> inliers;
    bool ransac_ok = v0_estimate_homography_ransac(kptsA, kptsB, matches, H_BtoA, inliers,
                                                 cfg::kRansacIters, cfg::kInlierThresholdPx);
    timings.stage5_ransac_ms = stage_timer.stop();
    if (trace) {
        trace->inliers = inliers;
        trace->H = H_BtoA;
    }

    if (!check_ransac_consensus(ransac_ok, inliers.size(), matches.size())) return false;
    if (!check_canvas_bounds(H_BtoA, imgA.width, imgA.height, imgB.width, imgB.height)) return false;

    // ------------------------------------------------------------------------
    // Stage 6: Inverse warp + bilinear + exposure compensation + adaptive seam/feather
    // ------------------------------------------------------------------------
    stage_timer.start();
    panorama = v0_warp_and_blend(imgA, imgB, H_BtoA, trace ? &trace->blend : nullptr);
    timings.stage6_warp_blend_ms = stage_timer.stop();

    timings.total_pipeline_ms = timer.stop();
    if (panorama.data.empty()) return false;
    if (outH) *outH = H_BtoA;
    return true;
}
