# Author: Nguyen Huu Khanh Hung - 23120271 (Member 3). Portable V0 build; CUDA path remains available.
NVCC ?= nvcc
CXX = g++
TARGET ?= stitch
CORE_SRCS = $(sort $(wildcard core/*.cpp cpu/*.cpp third_party/*.cpp))
SRCS = app/main.cu versions/runner.cu versions/v0.cu $(CORE_SRCS)
HEADERS = $(wildcard core/*.h cpu/*.h third_party/*.h versions/*.h)
CUDA_ARCH ?= sm_75
CUDA_FLAGS = -O3 -std=c++17 --fmad=false -arch=$(CUDA_ARCH)
CUDA_SRCS = $(sort $(wildcard cuda/*.cu)) versions/v1.cu versions/v2.cu versions/v3.cu
CUDA_HEADERS = $(wildcard cuda/*.cuh)
BACKEND_TEST ?= test_backend
BACKEND_SRCS = tests/test_backend.cu cuda/matching.cu cuda/homography.cu cuda/warp_blend.cu $(CORE_SRCS)
all: cpu
cpu: $(SRCS) $(HEADERS)
	$(CXX) -I. -O3 -std=c++14 -x c++ $(SRCS) -o $(TARGET)
cuda: $(SRCS) $(CUDA_SRCS) $(HEADERS) $(CUDA_HEADERS)
	$(NVCC) -I. $(CUDA_FLAGS) -DSTITCH_CUDA $(SRCS) $(CUDA_SRCS) -o $(TARGET)
test-backend: $(BACKEND_SRCS) $(HEADERS) $(CUDA_HEADERS)
	$(NVCC) -I. $(CUDA_FLAGS) $(BACKEND_SRCS) -o $(BACKEND_TEST)
clean:
	rm -f $(TARGET) $(TARGET).exe $(BACKEND_TEST) $(BACKEND_TEST).exe *.o *.obj
.PHONY: all cpu cuda test-backend clean
