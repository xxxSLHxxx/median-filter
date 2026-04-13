#pragma once

#include <iostream>
#include <fstream>
#include <random>
#include <vector>
#include <iomanip>
#include <cstdint>

std::vector<float> generate_test_data(size_t size, float noise_level, float outlier, size_t outlier_step);
uint8_t* generate_test_data_2D(size_t w, size_t h, float noise_level, float outlier, size_t outlier_step);
uint8_t* generate_test_data_2D_rgb(size_t w, size_t h, float noise_level, float outlier, size_t outlier_step);
void write_array_to_file(const char* filename, const float* input_data, const float* filtered_data, size_t size);
bool compare_data(const float* A, const float* B, size_t size);
bool compare_data(uint8_t* A, uint8_t* B, size_t width, size_t height);
bool compare_data_rgb(const uint8_t* A, const uint8_t* B, size_t width, size_t height);

// Чтение и запись PPM (P6 binary)
bool write_ppm(const char* filename, const uint8_t* data, size_t width, size_t height);
bool read_ppm(const char* filename, std::vector<uint8_t>& data, size_t& width, size_t& height);

// генерация тестовых данных (grayscale)
std::vector<float> generate_test_data(size_t size, float noise_level, float outlier, size_t outlier_step) {
    std::vector<float> data(size);
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dist(-noise_level, noise_level);

    for (size_t i = 0; i < size; ++i) {
        float signal = std::sin(i * 0.1f);
        float noise = dist(gen);
        if (outlier_step > 0 && i % outlier_step == 0 && i > 0) {
            float direction = (signal >= 0) ? 1.0f : -1.0f;
            noise += outlier * direction;
        }
        data[i] = signal + noise;
    }
    return data;
}

uint8_t* generate_test_data_2D(size_t w, size_t h, float noise_level, float outlier, size_t outlier_step) {
    uint8_t* inputPixels = new uint8_t[w * h];
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dist(-noise_level, noise_level);

    for (size_t y = 0; y < h; y++) {
        for (size_t x = 0; x < w; x++) {
            float signal = std::sin(x * 0.1f);
            float noise = dist(gen);
            if (outlier_step > 0 && x % outlier_step == 0 && x > 0) {
                float direction = (signal >= 0) ? 1.0f : -1.0f;
                noise += outlier * direction;
            }
            inputPixels[y * w + x] = static_cast<uint8_t>(std::clamp(signal * 50.0f + 128.0f + noise * 50.0f, 0.0f, 255.0f));
        }
    }
    return inputPixels;
}

// генерация RGB тестовых данных
uint8_t* generate_test_data_2D_rgb(size_t w, size_t h, float noise_level, float outlier, size_t outlier_step) {
    uint8_t* inputPixels = new uint8_t[w * h * 3];
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dist(-noise_level, noise_level);

    auto clamp = [](float v) -> uint8_t {
        v = std::round(v * 50.0f + 128.0f);
        if (v < 0) return 0;
        if (v > 255) return 255;
        return (uint8_t)v;
    };

    for (size_t y = 0; y < h; ++y) {
        for (size_t x = 0; x < w; ++x) {
            float signalR = std::sin(x * 0.1f);
            float signalG = std::sin(x * 0.1f + 2.0f);
            float signalB = std::sin(x * 0.1f + 4.0f);

            float noise = dist(gen);
            if (outlier_step > 0 && x % outlier_step == 0 && x > 0) {
                float dirR = (signalR >= 0) ? 1.0f : -1.0f;
                float dirG = (signalG >= 0) ? 1.0f : -1.0f;
                float dirB = (signalB >= 0) ? 1.0f : -1.0f;
                // добавляем выбросы по каждому каналу отдельно
                noise += outlier * dirR;
            }

            size_t idx = (y * w + x) * 3;
            inputPixels[idx + 0] = clamp(signalR + noise);
            inputPixels[idx + 1] = clamp(signalG + noise);
            inputPixels[idx + 2] = clamp(signalB + noise);
        }
    }
    return inputPixels;
}

void write_array_to_file(const char* filename, const float* input_data, const float* filtered_data, size_t size) {
    std::ofstream file(filename);
    if (!file) {
        std::cerr << "Error opening file: " << filename << std::endl;
        return;
    }
    file << "input;filtered\n";
    for (size_t i = 0; i < size; ++i) {
        file << std::fixed << std::setprecision(3) << input_data[i] << ";"
             << std::fixed << std::setprecision(3) << filtered_data[i] << "\n";
    }
    std::cout << "Data file complete" << std::endl;
}

bool compare_data(const float* A, const float* B, size_t size) {
    for (size_t i = 0; i < size; ++i)
        if (A[i] != B[i]) return false;
    return true;
}

bool compare_data(uint8_t* A, uint8_t* B, size_t width, size_t height) {
    for (size_t y = 0; y < height; y++) {
        for (size_t x = 0; x < width; x++) {
            if (A[y * width + x] != B[y * width + x]) return false;
        }
    }
    return true;
}

bool compare_data_rgb(const uint8_t* A, const uint8_t* B, size_t width, size_t height) {
    size_t total = width * height * 3;
    for (size_t i = 0; i < total; ++i) {
        if (A[i] != B[i]) return false;
    }
    return true;
}

bool write_ppm(const char* filename, const uint8_t* data, size_t width, size_t height) {
    std::ofstream file(filename, std::ios::binary);
    if (!file) return false;
    file << "P6\n" << width << " " << height << "\n255\n";
    file.write(reinterpret_cast<const char*>(data), width * height * 3);
    return file.good();
}

bool read_ppm(const char* filename, std::vector<uint8_t>& data, size_t& width, size_t& height) {
    std::ifstream file(filename, std::ios::binary);
    if (!file) return false;
    std::string header;
    file >> header;
    if (header != "P6") return false;
    file >> width >> height;
    int maxval;
    file >> maxval;
    file.ignore(1);
    if (maxval != 255) return false;
    data.resize(width * height * 3);
    file.read(reinterpret_cast<char*>(data.data()), width * height * 3);
    return file.good();
}