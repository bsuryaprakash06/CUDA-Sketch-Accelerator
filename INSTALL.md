# Installation Guide

## Prerequisites

To build and execute the CUDA image processing pipeline, ensure the following dependencies are installed:

1. **NVIDIA GPU**: A CUDA-capable NVIDIA GPU.
2. **CUDA Toolkit**: Install the [NVIDIA CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) (11.0 or higher).
3. **C++17 Compiler**:
   - **Windows**: [Visual Studio](https://visualstudio.microsoft.com/) with the "Desktop development with C++" workload.
   - **Linux**: `gcc` and `g++` (C++17 compatible).
4. **CMake**: Version 3.18 or higher ([cmake.org](https://cmake.org/download/)).
5. **OpenCV (C++)**:
   - Install OpenCV development libraries (e.g., `libopencv-dev` on Ubuntu/Debian or prebuilt binaries on Windows).
   - If using prebuilt binaries on Windows, set `OpenCV_DIR` to the directory containing `OpenCVConfig.cmake` (e.g., `C:\opencv\build`).
6. **Python 3.10+ (Optional)**: Required for sample image generation, benchmark plotting, and running unit tests:
   ```bash
   pip install -r requirements.txt
   ```

## Building the Project

1. **Clone the repository**:
   ```bash
   git clone https://github.com/bsuryaprakash06/CUDA-Sketch-Accelerator.git
   cd CUDA-Sketch-Accelerator
   ```

2. **Configure CMake**:
   ```bash
   cmake -B build -DCMAKE_BUILD_TYPE=Release
   ```
   On Windows with Visual Studio:
   ```powershell
   cmake -B build -G "Visual Studio 17 2022" -A x64
   ```

3. **Compile**:
   ```bash
   cmake --build build --config Release
   ```

4. **Verify Binary**:
   After compilation completes, the `CudaImageEnhancement` executable will be located at `build/CudaImageEnhancement` (Linux) or `build/Release/CudaImageEnhancement.exe` (Windows).
