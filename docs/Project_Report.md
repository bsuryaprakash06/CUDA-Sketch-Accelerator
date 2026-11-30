# GPU-Accelerated Image Enhancement and Artistic Sketch Generation — Technical Report

## 1. Abstract

High-resolution image processing requires applying pixel-wise transformations and spatial neighborhood convolutions across millions of pixels. While multi-core CPUs execute optimized SIMD routines, thread-level parallelism remains constrained by core count. This project leverages NVIDIA CUDA to offload pixel-level and convolution-based image enhancement filters to the GPU, comparing execution latency against CPU OpenCV baselines. It culminates in a multi-stage **Pencil Sketch** pipeline kept resident in GPU global memory between stages.

## 2. Objectives

1. Implement standard spatial and point-wise image processing kernels in CUDA C++.
2. Orchestrate a multi-stage Pencil Sketch pipeline (`Grayscale -> Invert -> Gaussian Blur -> Color Dodge Blend`) entirely in device memory to minimize PCIe transfers.
3. Measure CPU vs. GPU execution latency and speedup ratios using high-precision `cudaEvent` timing.
4. Provide a reproducible CMake build configuration, automated visualization scripts, and validation checks.

## 3. Methodology

### 3.1 Frameworks and Tools
- **C++17**: Host driver application, memory management, and timing orchestration.
- **CUDA Runtime & Kernels**: Parallel device kernels, constant memory, and pinned host allocations.
- **OpenCV (C++)**: Host-side image decoding/encoding (I/O) and CPU baseline reference functions.
- **CMake 3.18+**: Cross-platform C++/CUDA build system.

### 3.2 CUDA Optimizations Utilized
- **2D Grid & Thread Mapping**: Images map onto 2D blocks of `16x16` threads (256 threads per block), computing global pixel coordinates `(x, y)` directly.
- **Constant Memory (`__constant__`)**: The 5x5 Gaussian filter weights reside in read-only constant memory (`d_gaussianKernel`) for cached broadcast access across warps.
- **Pinned Host Memory (`cudaMallocHost`)**: Accelerates Host-to-Device transfer bandwidth over PCIe.
- **Device-Resident Intermediate Buffers**: Chaining the Pencil Sketch kernels (`launchPencilSketch`) keeps intermediate tensors (`d_gray`, `d_inverted`, `d_blur`) on the device without intermediate host round-trips.
- **CUDA Error Checking (`CUDA_CHECK`)**: Explicit error verification on device allocations, copies, and kernel launches.

### 3.3 Implemented Kernels
- **RGB to Grayscale**: Weighted luminance conversion (`0.299R + 0.587G + 0.114B`) with single-channel bounds guarding.
- **Gaussian Blur**: 5x5 spatial convolution kernel using normalized integer weights (`/ 273.0f`).
- **Sobel Edge Detection**: Horizontal (`Gx`) and vertical (`Gy`) 3x3 gradient filters with clamped magnitude approximation.
- **Sharpening Filter**: High-pass 3x3 convolution kernel (`5 * center - neighbors`).
- **Image Negative & Contrast Enhancement**: Point-wise channel transformations (`255 - p` and `alpha * p + beta`).
- **Color Dodge Blend**: `Output = min(255, (bottom << 8) / (255 - top))` with zero-division guarding (`top >= 255 -> 255`).

## 4. Performance Methodology

Kernel execution is timed strictly with `cudaEventRecord` / `cudaEventElapsedTime`, isolating GPU kernel compute from disk I/O and OpenCV decoding. Host-to-Device (`H2D_Transfer`) latency is recorded separately from compute filters. Metrics are exported to `results/performance_metrics.csv` and plotted via `scripts/plot_performance.py`.
