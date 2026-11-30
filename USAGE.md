# Usage Instructions

Run the compiled executable from the repository root so `output/` and `results/` artifacts are written to the top-level directories.

## Generating a Test Image

If you do not already have a test image, synthesize a 1920x1080 sample image with geometric edges and smooth gradients:

```bash
python scripts/generate_sample_image.py --output images/sample.jpg
```

## Running the Benchmark Executable

### Syntax
```bash
./build/CudaImageEnhancement <path_to_input_image>
```

On Windows:
```powershell
.\build\Release\CudaImageEnhancement.exe images\sample.jpg
```

### Execution Flow
1. Loads the input image via OpenCV and ensures `output/` and `results/` directories exist.
2. Allocates page-locked host memory (`cudaMallocHost`) and device buffers (`cudaMalloc`) for optimized Host-to-Device transfer.
3. Benchmarks each filter sequentially on the **CPU** (OpenCV) and **GPU** (custom CUDA kernels timed with `cudaEvent`):
   - RGB to Grayscale
   - Gaussian Blur (5x5 constant-memory kernel)
   - Sobel Edge Detection
   - Sharpening (3x3 convolution)
   - Image Negative
   - Contrast Enhancement
   - Multi-Stage Pencil Sketch Pipeline (Grayscale -> Negative -> Blur -> Color Dodge Blend)
4. Saves processed images (`cpu_sketch.jpg`, `gpu_sketch.jpg`, `gpu_blur.jpg`, `gpu_sharpen.jpg`, `gpu_negative.jpg`, `gpu_contrast.jpg`, `gpu_edges.jpg`) into `output/`.
5. Prints a summary table and exports timing/speedup telemetry to `results/performance_metrics.csv`.

## Generating Performance Graphs

After running the benchmark executable:

```bash
python scripts/plot_performance.py --csv results/performance_metrics.csv --output-dir results
```

This generates two comparison charts in `results/`:
- `execution_time_comparison.png`: Grouped bar chart comparing CPU vs GPU execution latency (ms).
- `speedup_factor.png`: Speedup factor (`CPU_Time / GPU_Time`) relative to the `1x` CPU baseline.

## Running Python Tests

```bash
pytest
```
