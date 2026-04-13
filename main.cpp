#include <iostream>
#include <fstream>
#include <random>
#include <vector>
#include <chrono>
#include <iomanip>
#include <cassert>

#include "processFileData.h"
#include "medianFilter.h"
#include "medianFilterSIMD.h"
#include "medianFilterCUDA.h"

// Параметры для 1D фильтра
const size_t data_size = 50000000;
// Параметры для 2D фильтра (grayscale и RGB)
const size_t width = 5000;
const size_t height = 5000;
const float noise_level = 0.5f;
const float outlier = 1.0f;
const size_t outlier_step = 12;

void compare_1D() {
    auto original_data = generate_test_data(data_size, noise_level, outlier, outlier_step);

    std::vector<float> filtered_data(data_size);
    auto start1 = std::chrono::high_resolution_clock::now();
    MedianFilter::median_filter_7(original_data.data(), filtered_data.data(), data_size);
    auto end1 = std::chrono::high_resolution_clock::now();
    auto duration1 = std::chrono::duration_cast<std::chrono::milliseconds>(end1 - start1);
    std::cout << "Single thread version: " << duration1.count() << " ms" << std::endl;

    std::vector<float> filtered_data_gpu(data_size);
    auto start2 = std::chrono::high_resolution_clock::now();
    MedianFilterCUDA::median_filter_7(original_data.data(), filtered_data_gpu.data(), data_size);
    auto end2 = std::chrono::high_resolution_clock::now();
    auto duration2 = std::chrono::duration_cast<std::chrono::milliseconds>(end2 - start2);
    std::cout << "GPU version: " << duration2.count() << " ms" << std::endl;

    std::vector<float> filtered_data_simd(data_size);
    auto start3 = std::chrono::high_resolution_clock::now();
    MedianFilterSIMD::median_filter_7(original_data.data(), filtered_data_simd.data(), data_size);
    auto end3 = std::chrono::high_resolution_clock::now();
    auto duration3 = std::chrono::duration_cast<std::chrono::milliseconds>(end3 - start3);
    std::cout << "SIMD version: " << duration3.count() << " ms" << std::endl;

    assert(compare_data(filtered_data.data(), filtered_data_simd.data(), data_size));
    assert(compare_data(filtered_data.data(), filtered_data_gpu.data(), data_size));
    std::cout << "Filtered 1D data is equal!" << std::endl;
}

void compare_2D() {
    auto original_data = generate_test_data_2D(width, height, noise_level, outlier, outlier_step);

    uint8_t* filtered_data = new uint8_t[width * height];
    auto start1 = std::chrono::high_resolution_clock::now();
    MedianFilter::median_filter_3x3(original_data, filtered_data, width, height, width);
    auto end1 = std::chrono::high_resolution_clock::now();
    auto duration1 = std::chrono::duration_cast<std::chrono::milliseconds>(end1 - start1);
    std::cout << "Single thread version: " << duration1.count() << " ms" << std::endl;

    uint8_t* filtered_data_gpu = new uint8_t[width * height];
    auto start2 = std::chrono::high_resolution_clock::now();
    MedianFilterCUDA::median_filter_3x3(original_data, filtered_data_gpu, width, height, width);
    auto end2 = std::chrono::high_resolution_clock::now();
    auto duration2 = std::chrono::duration_cast<std::chrono::milliseconds>(end2 - start2);
    std::cout << "GPU version: " << duration2.count() << " ms" << std::endl;

    uint8_t* filtered_data_simd = new uint8_t[width * height];
    auto start3 = std::chrono::high_resolution_clock::now();
    MedianFilterSIMD::median_filter_3x3(original_data, filtered_data_simd, width, height, width);
    auto end3 = std::chrono::high_resolution_clock::now();
    auto duration3 = std::chrono::duration_cast<std::chrono::milliseconds>(end3 - start3);
    std::cout << "SIMD version: " << duration3.count() << " ms" << std::endl;

    assert(compare_data(filtered_data, filtered_data_simd, width, height));
    assert(compare_data(filtered_data, filtered_data_gpu, width, height));
    std::cout << "Filtered 2D data is equal!" << std::endl;

    delete[] original_data;
    delete[] filtered_data;
    delete[] filtered_data_gpu;
    delete[] filtered_data_simd;
}

void compare_2D_rgb() {
    // Генерация тестового RGB изображения
    size_t w = width, h = height;
    uint8_t* input = generate_test_data_2D_rgb(w, h, noise_level, outlier, outlier_step);
    size_t stride = w * 3;

    uint8_t* out_cpu = new uint8_t[w * h * 3];
    uint8_t* out_gpu_naive = new uint8_t[w * h * 3];
    uint8_t* out_gpu_shared = new uint8_t[w * h * 3];

    // CPU single thread
    auto t1 = std::chrono::high_resolution_clock::now();
    MedianFilter::median_filter_3x3_rgb(input, out_cpu, w, h, stride);
    auto t2 = std::chrono::high_resolution_clock::now();

    // GPU naive
    auto t3 = std::chrono::high_resolution_clock::now();
    MedianFilterCUDA::median_filter_3x3_rgb(input, out_gpu_naive, w, h, stride);
    auto t4 = std::chrono::high_resolution_clock::now();

    // GPU shared
    auto t5 = std::chrono::high_resolution_clock::now();
    MedianFilterCUDA::median_filter_3x3_rgb_shared(input, out_gpu_shared, w, h, stride);
    auto t6 = std::chrono::high_resolution_clock::now();

    auto cpu_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t2 - t1).count();
    auto gpu_naive_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t4 - t3).count();
    auto gpu_shared_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t6 - t5).count();

    std::cout << "\n=== RGB 3x3 median filter ===" << std::endl;
    std::cout << "CPU single thread: " << cpu_ms << " ms" << std::endl;
    std::cout << "GPU naive (global memory): " << gpu_naive_ms << " ms" << std::endl;
    std::cout << "GPU shared memory: " << gpu_shared_ms << " ms" << std::endl;

    bool ok1 = compare_data_rgb(out_cpu, out_gpu_naive, w, h);
    bool ok2 = compare_data_rgb(out_cpu, out_gpu_shared, w, h);
    std::cout << "Results equal: " << (ok1 && ok2 ? "YES" : "NO") << std::endl;

    // Сохраняем результат CPU версии (можно любую)
    write_ppm("output_rgb.ppm", out_cpu, w, h);

    delete[] input;
    delete[] out_cpu;
    delete[] out_gpu_naive;
    delete[] out_gpu_shared;
}

void process_image(const char* input_file, const char* output_file) {
    std::vector<uint8_t> img;
    size_t w, h;
    if (!read_ppm(input_file, img, w, h)) {
        std::cerr << "Failed to read image: " << input_file << std::endl;
        return;
    }

    std::vector<uint8_t> filtered(img.size());
    size_t stride = w * 3;

    // Используем GPU shared версию
    MedianFilterCUDA::median_filter_3x3_rgb_shared(img.data(), filtered.data(), w, h, stride);

    if (!write_ppm(output_file, filtered.data(), w, h)) {
        std::cerr << "Failed to write image: " << output_file << std::endl;
    } else {
        std::cout << "Filtered image saved to " << output_file << std::endl;
    }
}

int main() {
    // Для тестирования 1D и 2D grayscale можно раскомментировать
    // compare_1D();
    // compare_2D();

    // Тестирование RGB версий на синтетических данных
    compare_2D_rgb();

    // Пример обработки реального изображения (если есть файл input.ppm)
    // process_image("input.ppm", "output.ppm");

    return 0;
}