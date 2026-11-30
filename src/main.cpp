#include <chrono>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <opencv2/opencv.hpp>
#include <cuda_runtime.h>

#include "cpu_processing.h"
#include "gpu_kernels.cuh"
#include "utils.h"

namespace fs = std::filesystem;

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <image_path>" << std::endl;
        return -1;
    }

    std::string imagePath = argv[1];
    cv::Mat inputImage = cv::imread(imagePath, cv::IMREAD_COLOR);
    if (inputImage.empty()) {
        std::cerr << "Error: Could not load image from " << imagePath << std::endl;
        return -1;
    }

    fs::create_directories("output");
    fs::create_directories("results");

    int width = inputImage.cols;
    int height = inputImage.rows;
    int channels = inputImage.channels();
    size_t graySize = static_cast<size_t>(width) * height;
    size_t imgSize = graySize * channels;

    std::cout << "Loaded image: " << imagePath << " (" << width << "x" << height << ")" << std::endl;

    PerformanceLogger logger;

    // Output mats
    cv::Mat cpuGray, cpuBlur, cpuSobel, cpuSharpen, cpuNegative, cpuContrast, cpuSketch;
    cv::Mat gpuGray(height, width, CV_8UC1);
    cv::Mat gpuBlur(height, width, CV_8UC1);
    cv::Mat gpuSobel(height, width, CV_8UC1);
    cv::Mat gpuSharpen(height, width, CV_8UC3);
    cv::Mat gpuNegative(height, width, CV_8UC3);
    cv::Mat gpuContrast(height, width, CV_8UC3);
    cv::Mat gpuSketch(height, width, CV_8UC1);

    // -------------------------------------------------------------
    // CUDA Pinned Memory Allocation
    // -------------------------------------------------------------
    unsigned char* h_inputPinned = nullptr;
    CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&h_inputPinned), imgSize));
    std::memcpy(h_inputPinned, inputImage.data, imgSize);

    // Device allocations (separate buffers prevent in-place kernel race conditions)
    unsigned char *d_input = nullptr, *d_gray = nullptr, *d_grayOut = nullptr, *d_output3 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_input, imgSize));
    CUDA_CHECK(cudaMalloc(&d_gray, graySize));
    CUDA_CHECK(cudaMalloc(&d_grayOut, graySize));
    CUDA_CHECK(cudaMalloc(&d_output3, imgSize));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    float gpuTimeMs = 0.0f;

    // Data Transfer (Host to Device)
    CUDA_CHECK(cudaEventRecord(start));
    CUDA_CHECK(cudaMemcpy(d_input, h_inputPinned, imgSize, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&gpuTimeMs, start, stop));
    logger.addRecord("H2D_Transfer", width, height, 0.0f, gpuTimeMs);

    auto measureCpu = [](auto func, float& cpuTime) {
        auto t1 = std::chrono::high_resolution_clock::now();
        func();
        auto t2 = std::chrono::high_resolution_clock::now();
        cpuTime = std::chrono::duration<float, std::milli>(t2 - t1).count();
    };

    float cpuMs = 0.0f;

    // --- 1. Grayscale ---
    measureCpu([&]() { CpuImageProcessor::rgbToGrayscale(inputImage, cpuGray); }, cpuMs);
    CUDA_CHECK(cudaEventRecord(start));
    launchRgbToGrayscale(d_input, d_gray, width, height, channels);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&gpuTimeMs, start, stop));
    CUDA_CHECK(cudaMemcpy(gpuGray.data, d_gray, graySize, cudaMemcpyDeviceToHost));
    logger.addRecord("Grayscale", width, height, cpuMs, gpuTimeMs);

    // --- 2. Gaussian Blur ---
    measureCpu([&]() { CpuImageProcessor::gaussianBlur(cpuGray, cpuBlur); }, cpuMs);
    CUDA_CHECK(cudaEventRecord(start));
    launchGaussianBlur(d_gray, d_grayOut, width, height);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&gpuTimeMs, start, stop));
    CUDA_CHECK(cudaMemcpy(gpuBlur.data, d_grayOut, graySize, cudaMemcpyDeviceToHost));
    logger.addRecord("Gaussian_Blur", width, height, cpuMs, gpuTimeMs);

    // --- 3. Sobel Edge Detection ---
    measureCpu([&]() { CpuImageProcessor::edgeDetectionSobel(cpuGray, cpuSobel); }, cpuMs);
    CUDA_CHECK(cudaEventRecord(start));
    launchSobelEdgeDetection(d_gray, d_grayOut, width, height);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&gpuTimeMs, start, stop));
    CUDA_CHECK(cudaMemcpy(gpuSobel.data, d_grayOut, graySize, cudaMemcpyDeviceToHost));
    logger.addRecord("Sobel_Edge", width, height, cpuMs, gpuTimeMs);

    // --- 4. Sharpen ---
    measureCpu([&]() { CpuImageProcessor::sharpen(inputImage, cpuSharpen); }, cpuMs);
    CUDA_CHECK(cudaEventRecord(start));
    launchSharpen(d_input, d_output3, width, height, channels);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&gpuTimeMs, start, stop));
    CUDA_CHECK(cudaMemcpy(gpuSharpen.data, d_output3, imgSize, cudaMemcpyDeviceToHost));
    logger.addRecord("Sharpen", width, height, cpuMs, gpuTimeMs);

    // --- 5. Image Negative ---
    measureCpu([&]() { CpuImageProcessor::imageNegative(inputImage, cpuNegative); }, cpuMs);
    CUDA_CHECK(cudaEventRecord(start));
    launchImageNegative(d_input, d_output3, width, height, channels);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&gpuTimeMs, start, stop));
    CUDA_CHECK(cudaMemcpy(gpuNegative.data, d_output3, imgSize, cudaMemcpyDeviceToHost));
    logger.addRecord("Image_Negative", width, height, cpuMs, gpuTimeMs);

    // --- 6. Contrast Enhancement ---
    measureCpu([&]() { CpuImageProcessor::contrastEnhancement(inputImage, cpuContrast, 1.5f, 20); }, cpuMs);
    CUDA_CHECK(cudaEventRecord(start));
    launchContrastEnhancement(d_input, d_output3, width, height, channels, 1.5f, 20);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&gpuTimeMs, start, stop));
    CUDA_CHECK(cudaMemcpy(gpuContrast.data, d_output3, imgSize, cudaMemcpyDeviceToHost));
    logger.addRecord("Contrast_Enhance", width, height, cpuMs, gpuTimeMs);

    // --- 7. Pencil Sketch Pipeline ---
    measureCpu([&]() { CpuImageProcessor::createPencilSketch(inputImage, cpuSketch); }, cpuMs);
    CUDA_CHECK(cudaEventRecord(start));
    launchPencilSketch(d_input, d_grayOut, width, height, channels);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&gpuTimeMs, start, stop));
    CUDA_CHECK(cudaMemcpy(gpuSketch.data, d_grayOut, graySize, cudaMemcpyDeviceToHost));
    logger.addRecord("Pencil_Sketch", width, height, cpuMs, gpuTimeMs);

    // Save Output Images
    cv::imwrite("output/cpu_sketch.jpg", cpuSketch);
    cv::imwrite("output/gpu_sketch.jpg", gpuSketch);
    cv::imwrite("output/gpu_blur.jpg", gpuBlur);
    cv::imwrite("output/gpu_sharpen.jpg", gpuSharpen);
    cv::imwrite("output/gpu_negative.jpg", gpuNegative);
    cv::imwrite("output/gpu_contrast.jpg", gpuContrast);
    cv::imwrite("output/gpu_edges.jpg", gpuSobel);
    std::cout << "Images saved to output/ directory." << std::endl;

    // Cleanup
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_gray));
    CUDA_CHECK(cudaFree(d_grayOut));
    CUDA_CHECK(cudaFree(d_output3));
    CUDA_CHECK(cudaFreeHost(h_inputPinned));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    // Log & Save
    logger.printSummary();
    logger.saveToCSV("results/performance_metrics.csv");

    return 0;
}
