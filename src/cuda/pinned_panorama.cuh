#pragma once
#include "cuda/cuda_utils.cuh"
#include <cstddef>
#include <cstdint>

class PinnedPanorama {
public:
    PinnedPanorama() = default;
    ~PinnedPanorama() { if (pixels_) cudaFreeHost(pixels_); }
    PinnedPanorama(const PinnedPanorama&) = delete;
    PinnedPanorama& operator=(const PinnedPanorama&) = delete;

    void resize(int width, int height) {
        if (width <= 0 || height <= 0) throw std::invalid_argument("Invalid pinned panorama dimensions");
        const auto bytes = std::size_t(width) * height * 3;
        if (bytes > capacity_) {
            clear();
            if (pixels_) {
                CHECK_CUDA(cudaFreeHost(pixels_));
                pixels_ = nullptr;
                capacity_ = 0;
            }
            void* storage = nullptr;
            CHECK_CUDA(cudaMallocHost(&storage, bytes));
            pixels_ = static_cast<uint8_t*>(storage);
            capacity_ = bytes;
        }
        width_ = width;
        height_ = height;
    }

    void clear() { width_ = height_ = 0; }
    int width() const { return width_; }
    int height() const { return height_; }
    uint8_t* data() { return pixels_; }
    const uint8_t* data() const { return pixels_; }

private:
    uint8_t* pixels_ = nullptr;
    std::size_t capacity_ = 0;
    int width_ = 0, height_ = 0;
};
