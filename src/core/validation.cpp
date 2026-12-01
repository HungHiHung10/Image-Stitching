#include "core/validation.h"
#include "core/logging.h"
#include "core/pipeline_config.h"
#include <algorithm>

bool check_match_count(size_t match_count) {
    if (match_count >= 4) return true;
    log_message(LogLevel::Error) << "Insufficient feature matches: " << match_count << " (need >= 4)\n";
    return false;
}

bool check_ransac_consensus(bool ransac_ok, size_t inlier_count, size_t match_count) {
    const size_t minimum_inliers = static_cast<size_t>(cfg::kMinInliers);
    const size_t ratio_den = static_cast<size_t>(cfg::kMinInlierRatioDen);
    const bool weak_consensus = match_count == 0 || inlier_count * ratio_den < match_count;
    if (!ransac_ok || inlier_count < minimum_inliers || weak_consensus) {
        log_message(LogLevel::Error) << "RANSAC consensus too weak: " << inlier_count
                                     << "/" << match_count << " inliers (need >= "
                                     << minimum_inliers << " and >= "
                                     << 100 / cfg::kMinInlierRatioDen << "%)\n";
        return false;
    }
    log_message(LogLevel::Success) << "RANSAC inliers: " << inlier_count
                                   << "/" << match_count << "\n";
    return true;
}

bool check_canvas_bounds(const Homography3x3& H_BtoA, int width_a, int height_a,
                         int width_b, int height_b) {
    const double* matrix = H_BtoA.h;
    double determinant = matrix[0]*(matrix[4]*matrix[8]-matrix[5]*matrix[7])
                       - matrix[1]*(matrix[3]*matrix[8]-matrix[5]*matrix[6])
                       + matrix[2]*(matrix[3]*matrix[7]-matrix[4]*matrix[6]);
    if (!std::isfinite(determinant) || std::abs(determinant) < 1e-12) {
        log_message(LogLevel::Error) << "Singular homography\n";
        return false;
    }
    double min_x = 0, min_y = 0, max_x = width_a - 1, max_y = height_a - 1;
    double first_z = 0;
    for (int corner = 0; corner < 4; ++corner) {
        double x = (corner & 1) ? width_b - 1 : 0;
        double y = (corner & 2) ? height_b - 1 : 0;
        const auto& h = H_BtoA.h;
        double z = h[6]*x + h[7]*y + h[8];
        if (corner == 0) first_z = z;
        double px = (h[0]*x + h[1]*y + h[2]) / z;
        double py = (h[3]*x + h[4]*y + h[5]) / z;
        if (!std::isfinite(px) || !std::isfinite(py) || std::abs(z) < 1e-9 || z*first_z <= 0) {
            log_message(LogLevel::Error) << "Unbounded homography canvas\n";
            return false;
        }
        min_x = std::min(min_x, px); max_x = std::max(max_x, px);
        min_y = std::min(min_y, py); max_y = std::max(max_y, py);
    }
    double width = std::ceil(max_x - min_x + 1), height = std::ceil(max_y - min_y + 1);
    if (width > cfg::kMaxCanvasSide || height > cfg::kMaxCanvasSide ||
        width*height > cfg::kMaxCanvasPixels) {
        log_message(LogLevel::Error) << "Implausible canvas; check input overlap and matches\n";
        return false;
    }
    return true;
}
