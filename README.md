# CUDA Sketch Accelerator

A C++17 and NVIDIA CUDA image enhancement suite and benchmarking harness comparing custom GPU kernels against CPU OpenCV baselines. The system implements six core image filters alongside a multi-stage **Pencil Sketch** pipeline executed in device memory, paired with pinned-memory transfers, `cudaEvent` microsecond profiling, and Python visualization tooling.

## Architecture Overview

```text
Input Image (OpenCV imread)
        │
        ├───> CPU Baseline (OpenCV) ─────────────────────────> Timing (std::chrono)
        │                                                             │
        └───> Pinned Host Memory (cudaMallocHost)                     │
                     │                                                │
                     ▼ H2D Transfer (cudaMemcpy)                      │
              GPU Global Memory (d_input)                             │
                     │                                                │
                     ├───> Grayscale / Blur / Sobel / Sharpen         │
                     ├───> Negative / Contrast Enhancement            │
                     └───> Pencil Sketch Pipeline:                    │
                           Grayscale ─> Invert ─> Blur ─> ColorDodge  │
                                  (Chained Device Buffers)            │
                                       │                              │
                                       ▼ D2H Transfer & cudaEvent ────┼──> PerformanceLogger
                                                                      │       │
                                                                      ▼       ▼
                                                           output/*.jpg   results/performance_metrics.csv
                                                                                  │
                                                                                  ▼
                                                                      scripts/plot_performance.py
```

## Features & Implemented Kernels

All CUDA kernels map threads onto a 2D image grid using `16x16` thread blocks (`256` threads per block) with boundary clamping and `CUDA_CHECK` error verification.

| Filter / Stage | Kernel / Function | CUDA Optimization Details | CPU Baseline Equivalent |
|---|---|---|---|
| **RGB to Grayscale** | `rgbToGrayscaleKernel` | BGR luminance (`0.299R + 0.587G + 0.114B`) with single-channel guard | `cv::cvtColor` |
| **Gaussian Blur** | `gaussianBlurKernel` | 5x5 convolution weights stored in `__constant__` memory (`d_gaussianKernel`) | `cv::GaussianBlur` |
| **Sobel Edge Detection** | `sobelEdgeDetectionKernel` | 3x3 horizontal and vertical gradient magnitude (`abs(Gx)/2 + abs(Gy)/2`) | `cv::Sobel` + `cv::addWeighted` |
| **Sharpening** | `sharpenKernel` | 3x3 per-channel high-pass filter (`5 * center - neighbors`) | `cv::filter2D` |
| **Image Negative** | `imageNegativeKernel` | Point-wise channel inversion (`255 - pixel`) | `cv::bitwise_not` |
| **Contrast Enhancement** | `contrastEnhancementKernel` | Point-wise affine scaling (`alpha * pixel + beta`) clamped to `[0, 255]` | `cv::Mat::convertTo` |
| **Pencil Sketch Pipeline** | `launchPencilSketch` | Chains Grayscale -> Negative -> Gaussian Blur -> `colorDodgeBlendKernel` on device | Multi-step OpenCV + `cv::divide` |

## CUDA Optimizations Demonstrated

- **Pinned Host Memory (`cudaMallocHost`)**: Page-locked host allocation improves PCIe DMA throughput during `cudaMemcpyHostToDevice`.
- **Constant Memory Caching (`__constant__`)**: Stores the 5x5 Gaussian convolution kernel in cached constant memory broadcast across thread warps.
- **Device-Resident Pipeline Chaining**: `launchPencilSketch` keeps intermediate buffers (`d_gray`, `d_inverted`, `d_blur`) on the GPU until final Color Dodge blending completes.
- **Isolated Buffer Allocation**: Uses separate source and destination device buffers for neighborhood convolutions (Gaussian Blur, Sobel) to avoid thread read/write race conditions.
- **Accurate GPU Timing**: Measures isolated kernel compute and H2D transfer durations via `cudaEventRecord` and `cudaEventElapsedTime`.

## Project Structure

```text
CUDA-Sketch-Accelerator/
|-- include/
|   |-- cpu_processing.h           # OpenCV CPU baseline processor interface
|   |-- gpu_kernels.cuh            # CUDA error macro (CUDA_CHECK) & kernel launchers
|   `-- utils.h                    # PerformanceLogger structs and declarations
|-- src/
|   |-- cpu_processing.cpp         # CPU OpenCV implementations
|   |-- gpu_kernels.cu             # Custom 2D CUDA image filter kernels
|   |-- main.cpp                   # Benchmark harness, memory management, and I/O
|   |-- pencil_sketch.cu           # Multi-stage CUDA pencil sketch pipeline
|   `-- utils.cpp                  # Console summary formatter and CSV exporter
|-- scripts/
|   |-- generate_sample_image.py   # Synthetic 1080p test image generator
|   `-- plot_performance.py        # CPU vs GPU latency & speedup chart plotter
|-- tests/
|   |-- __init__.py
|   |-- conftest.py                # Optional matplotlib fallback fixtures
|   `-- test_scripts.py            # Python utility & C++/CUDA header consistency tests
|-- docs/
|   |-- Architecture_Flowchart.md  # Host/Device & Pencil Sketch flow diagrams
|   `-- Project_Report.md          # Methodology & technical report
|-- CMakeLists.txt                 # C++17 / CUDA CMake build definition
|-- INSTALL.md                     # Prerequisites and build instructions
|-- LICENSE                        # MIT License
|-- pytest.ini                     # Pytest test runner configuration
|-- README.md                      # Project documentation
|-- requirements.txt               # Python dependencies for scripts and tests
`-- USAGE.md                       # Detailed CLI execution and plotting guide
```

## Quick Start

### 1. Build C++ / CUDA Binary

Requires NVIDIA CUDA Toolkit (11.0+), CMake (3.18+), a C++17 compiler, and OpenCV. See [INSTALL.md](INSTALL.md) for platform-specific setup.

```bash
git clone https://github.com/bsuryaprakash06/CUDA-Sketch-Accelerator.git
cd CUDA-Sketch-Accelerator

cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```

### 2. Generate a Sample Image & Run Benchmarks

```bash
pip install -r requirements.txt

# Synthesize a 1920x1080 geometric/gradient test image
python scripts/generate_sample_image.py --output images/sample.jpg

# Run CPU vs GPU benchmarks (Linux)
./build/CudaImageEnhancement images/sample.jpg

# Run CPU vs GPU benchmarks (Windows)
.\build\Release\CudaImageEnhancement.exe images\sample.jpg
```

Processed output images are written to `output/`, and timing telemetry is exported to `results/performance_metrics.csv`. See [USAGE.md](USAGE.md) for full details.

### 3. Visualize CPU vs GPU Speedups

```bash
python scripts/plot_performance.py --csv results/performance_metrics.csv --output-dir results
```

Outputs `results/execution_time_comparison.png` and `results/speedup_factor.png`.

### 4. Run Python Tests

```bash
pytest
```

## Documentation

- [Installation Guide](INSTALL.md) — Prerequisites, OpenCV configuration, and CMake flags
- [Usage Instructions](USAGE.md) — Running the benchmark binary and generating plots
- [Architecture Flowchart](docs/Architecture_Flowchart.md) — Memory transfer and pipeline diagrams
- [Technical Report](docs/Project_Report.md) — Kernel math, memory hierarchy, and profiling design

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
