#ifndef GPU_KERNELS_CUH
#define GPU_KERNELS_CUH

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err__ = (call);                                           \
        if (err__ != cudaSuccess) {                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n",                 \
                         __FILE__, __LINE__, cudaGetErrorString(err__));      \
            std::exit(EXIT_FAILURE);                                          \
        }                                                                     \
    } while (0)

// CUDA kernels and wrapper functions for image processing
void launchRgbToGrayscale(const unsigned char* d_input, unsigned char* d_output, int width, int height, int channels);
void launchGaussianBlur(const unsigned char* d_input, unsigned char* d_output, int width, int height);
void launchSobelEdgeDetection(const unsigned char* d_input, unsigned char* d_output, int width, int height);
void launchSharpen(const unsigned char* d_input, unsigned char* d_output, int width, int height, int channels);
void launchImageNegative(const unsigned char* d_input, unsigned char* d_output, int width, int height, int channels);
void launchContrastEnhancement(const unsigned char* d_input, unsigned char* d_output, int width, int height, int channels, float alpha, int beta);
void launchPencilSketch(const unsigned char* d_input, unsigned char* d_output, int width, int height, int channels);

#endif // GPU_KERNELS_CUH
