#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>
#include <iostream>

// Device utils
__device__ static inline void cond_swap(float& a, float& b) {
    if (a > b) { float t = a; a = b; b = t; }
}
__device__ static inline void cond_swap_u8(uint8_t& a, uint8_t& b) {
    if (a > b) { uint8_t t = a; a = b; b = t; }
}
__device__ static inline float get_min(float a, float b) { return a < b ? a : b; }
__device__ static inline float get_max(float a, float b) { return a > b ? a : b; }
__device__ static inline uint8_t get_min_u8(uint8_t a, uint8_t b) { return a < b ? a : b; }
__device__ static inline uint8_t get_max_u8(uint8_t a, uint8_t b) { return a > b ? a : b; }

// Median functions (1D and 2D grayscale)
__device__ static float median_7(float arr[7]) {
    cond_swap(arr[0], arr[6]);
    cond_swap(arr[2], arr[3]);
    cond_swap(arr[4], arr[5]);

    cond_swap(arr[0], arr[2]);
    cond_swap(arr[1], arr[4]);
    cond_swap(arr[3], arr[6]);

    arr[1] = get_max(arr[0], arr[1]);
    cond_swap(arr[2], arr[5]);
    cond_swap(arr[3], arr[4]);

    arr[2] = get_max(arr[1], arr[2]);
    arr[4] = get_min(arr[4], arr[6]);

    arr[3] = get_max(arr[2], arr[3]);
    arr[4] = get_min(arr[4], arr[5]);

    arr[3] = get_min(arr[3], arr[4]);

    return arr[3];
}

__device__ static uint8_t median_9(uint8_t window[9]) {
    cond_swap_u8(window[0], window[3]);
    cond_swap_u8(window[1], window[7]);
    cond_swap_u8(window[2], window[5]);
    cond_swap_u8(window[4], window[8]);

    cond_swap_u8(window[0], window[7]);
    cond_swap_u8(window[2], window[4]);
    cond_swap_u8(window[3], window[8]);
    cond_swap_u8(window[5], window[6]);

    window[2] = get_max_u8(window[0], window[2]);
    cond_swap_u8(window[1], window[3]);
    cond_swap_u8(window[4], window[5]);
    window[7] = get_min_u8(window[7], window[8]);

    window[4] = get_max_u8(window[1], window[4]);
    window[3] = get_min_u8(window[3], window[6]);
    window[5] = get_min_u8(window[5], window[7]);

    cond_swap_u8(window[2], window[4]);
    cond_swap_u8(window[3], window[5]);

    window[3] = get_max_u8(window[2], window[3]);
    window[4] = get_min_u8(window[4], window[5]);

    window[4] = get_max_u8(window[3], window[4]);

    return window[4];
}

// Kernels
__global__ void median_filter_7_kernel(const float* input, float* output, int length) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= length) return;

    float window[7];
    for (int j = -3; j <= 3; ++j) {
        int idx = i + j;
        if (idx < 0) idx = 0;
        if (idx >= length) idx = length - 1;
        window[j + 3] = input[idx];
    }
    output[i] = median_7(window);
}

__global__ void median_filter_3x3_kernel(const uint8_t* input, uint8_t* output,
                                         int width, int height, int stride) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    int y0 = (y > 0) ? y - 1 : 0;
    int y1 = y;
    int y2 = (y < height - 1) ? y + 1 : y;

    const uint8_t* row0 = input + y0 * stride;
    const uint8_t* row1 = input + y1 * stride;
    const uint8_t* row2 = input + y2 * stride;

    int x0 = (x > 0) ? x - 1 : 0;
    int x1 = x;
    int x2 = (x < width - 1) ? x + 1 : x;

    uint8_t window[9];
    window[0] = row0[x0]; window[1] = row0[x1]; window[2] = row0[x2];
    window[3] = row1[x0]; window[4] = row1[x1]; window[5] = row1[x2];
    window[6] = row2[x0]; window[7] = row2[x1]; window[8] = row2[x2];

    output[y * stride + x] = median_9(window);
}

// RGB naive kernel (global memory only)
__global__ void median_filter_3x3_rgb_kernel(const uint8_t* __restrict__ input,
                                             uint8_t* __restrict__ output,
                                             int width, int height, int stride) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    int y0 = (y > 0) ? y - 1 : 0;
    int y1 = y;
    int y2 = (y < height - 1) ? y + 1 : y;

    const uint8_t* row0 = input + y0 * stride;
    const uint8_t* row1 = input + y1 * stride;
    const uint8_t* row2 = input + y2 * stride;

    int x0 = (x > 0) ? x - 1 : 0;
    int x1 = x;
    int x2 = (x < width - 1) ? x + 1 : x;

    for (int ch = 0; ch < 3; ++ch) {
        uint8_t window[9];
        window[0] = row0[x0*3 + ch];
        window[1] = row0[x1*3 + ch];
        window[2] = row0[x2*3 + ch];
        window[3] = row1[x0*3 + ch];
        window[4] = row1[x1*3 + ch];
        window[5] = row1[x2*3 + ch];
        window[6] = row2[x0*3 + ch];
        window[7] = row2[x1*3 + ch];
        window[8] = row2[x2*3 + ch];

        output[y * stride + x*3 + ch] = median_9(window);
    }
}

// RGB shared memory kernel
#define BLOCK_DIM 16

__global__ void median_filter_3x3_rgb_shared_kernel(const uint8_t* __restrict__ input,
                                                    uint8_t* __restrict__ output,
                                                    int width, int height, int stride) {
    __shared__ uint8_t tileR[(BLOCK_DIM+2)*(BLOCK_DIM+2)];
    __shared__ uint8_t tileG[(BLOCK_DIM+2)*(BLOCK_DIM+2)];
    __shared__ uint8_t tileB[(BLOCK_DIM+2)*(BLOCK_DIM+2)];

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int loadX = x - 1;
    int loadY = y - 1;

    // Cooperative loading of 3x3 pixels per thread (simple, not fully optimized)
    for (int dy = 0; dy < 3; ++dy) {
        for (int dx = 0; dx < 3; ++dx) {
            int gx = min(max(loadX + dx, 0), width - 1);
            int gy = min(max(loadY + dy, 0), height - 1);
            int globalIdx = gy * stride + gx * 3;

            uint8_t r = input[globalIdx + 0];
            uint8_t g = input[globalIdx + 1];
            uint8_t b = input[globalIdx + 2];

            int sharedIdx = (ty * 3 + dy) * (BLOCK_DIM+2) + (tx * 3 + dx);
            tileR[sharedIdx] = r;
            tileG[sharedIdx] = g;
            tileB[sharedIdx] = b;
        }
    }
    __syncthreads();

    if (x >= width || y >= height) return;

    int sx = tx + 1;
    int sy = ty + 1;

    auto median_from_shared = [&](const uint8_t* tile) -> uint8_t {
        uint8_t window[9];
        int idx = 0;
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                window[idx++] = tile[(sy+dy)*(BLOCK_DIM+2) + (sx+dx)];
            }
        }
        return median_9(window);
    };

    uint8_t medR = median_from_shared(tileR);
    uint8_t medG = median_from_shared(tileG);
    uint8_t medB = median_from_shared(tileB);

    int globalOutIdx = y * stride + x * 3;
    output[globalOutIdx + 0] = medR;
    output[globalOutIdx + 1] = medG;
    output[globalOutIdx + 2] = medB;
}

class MedianFilterCUDA {
public:
    static void median_filter_7(const float* input, float* output, size_t length) {
        float *d_input, *d_output;
        cudaMalloc(&d_input, length * sizeof(float));
        cudaMalloc(&d_output, length * sizeof(float));
        cudaMemcpy(d_input, input, length * sizeof(float), cudaMemcpyHostToDevice);

        dim3 block(256);
        dim3 grid((length + block.x - 1) / block.x);
        median_filter_7_kernel<<<grid, block>>>(d_input, d_output, (int)length);
        cudaDeviceSynchronize();

        cudaMemcpy(output, d_output, length * sizeof(float), cudaMemcpyDeviceToHost);
        cudaFree(d_input);
        cudaFree(d_output);
    }

    static void median_filter_3x3(const uint8_t* input, uint8_t* output,
                                  size_t width, size_t height, size_t stride) {
        uint8_t *d_input, *d_output;
        size_t size = height * stride;
        cudaMalloc(&d_input, size);
        cudaMalloc(&d_output, size);
        cudaMemcpy(d_input, input, size, cudaMemcpyHostToDevice);

        dim3 block(16, 16);
        dim3 grid((width + block.x - 1) / block.x,
                  (height + block.y - 1) / block.y);
        median_filter_3x3_kernel<<<grid, block>>>(d_input, d_output,
                                                  (int)width, (int)height, (int)stride);
        cudaMemcpy(output, d_output, size, cudaMemcpyDeviceToHost);
        cudaFree(d_input);
        cudaFree(d_output);
    }

    // RGB naive
    static void median_filter_3x3_rgb(const uint8_t* input, uint8_t* output,
                                      size_t width, size_t height, size_t stride) {
        uint8_t *d_input, *d_output;
        size_t size = height * stride;
        cudaMalloc(&d_input, size);
        cudaMalloc(&d_output, size);
        cudaMemcpy(d_input, input, size, cudaMemcpyHostToDevice);

        dim3 block(16, 16);
        dim3 grid((width + block.x - 1) / block.x,
                  (height + block.y - 1) / block.y);
        median_filter_3x3_rgb_kernel<<<grid, block>>>(d_input, d_output,
                                                      (int)width, (int)height, (int)stride);
        cudaMemcpy(output, d_output, size, cudaMemcpyDeviceToHost);
        cudaFree(d_input);
        cudaFree(d_output);
    }

    // RGB shared memory
    static void median_filter_3x3_rgb_shared(const uint8_t* input, uint8_t* output,
                                             size_t width, size_t height, size_t stride) {
        uint8_t *d_input, *d_output;
        size_t size = height * stride;
        cudaMalloc(&d_input, size);
        cudaMalloc(&d_output, size);
        cudaMemcpy(d_input, input, size, cudaMemcpyHostToDevice);

        dim3 block(BLOCK_DIM, BLOCK_DIM);
        dim3 grid((width + block.x - 1) / block.x,
                  (height + block.y - 1) / block.y);
        median_filter_3x3_rgb_shared_kernel<<<grid, block>>>(d_input, d_output,
                                                             (int)width, (int)height, (int)stride);
        cudaMemcpy(output, d_output, size, cudaMemcpyDeviceToHost);
        cudaFree(d_input);
        cudaFree(d_output);
    }
};