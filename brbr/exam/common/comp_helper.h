/*
 * Copyright © 2020~2024 Shanghai Biren Technology Co., Ltd. All rights
 * reserved.
 */

#pragma once

#include <random>
#include <thread>
#include <vector>

#include "comp_helper_logs.h"
#include "comp_helper_math.h"

#define DEBUG 0

#if DEBUG
    #define WARMUP 0
    #define AVG_LOOP 1
#else
    #define WARMUP 3
    #define AVG_LOOP 10
#endif

constexpr uint32_t shape_size = 3;
constexpr uint32_t shape_num = 3;
#if DEBUG
    constexpr uint32_t test_shape_lists[shape_num][shape_size] = {
        {15, 4097, 4095}, {19, 3583, 1407}, {3, 7, 13}};
#else
    constexpr uint32_t test_shape_lists[shape_num][shape_size] = {
        {1, 512, 512}, {16, 1000, 1000}, {16, 4096, 4096}};
#endif

// some test case
// small num
// {1, 1, 16}, {1, 16, 1}, {16, 1, 1}};  // 1 passed 2 passed
// {1, 2, 8}, {1, 8, 2}, {1, 4, 4}};  // 1 passed 2 passed
// big num
// {1024, 1024, 1024}, {1024, 1024, 2048}, {1024, 2048, 2047}};  // 1 pass1 2 164.638ms 316.318ms failed
// {1023, 1023, 1023}, {1023, 1023, 2047}, {1023, 2047, 2047}};  // 1  2 passed
// {16, 8192, 8192}, {32, 8192, 8192}, {64, 8192, 8192}};  // 1 pass1 2 failed
// {64, 4096, 4096}, {128, 4096, 4096}, {256, 4096, 4096}};  // 1 pass1 2 failed
// {32, 4096, 4096}, {16, 8192, 4096}, {16, 4096, 8192}};  // 1 passed 2 passed
// odd num
// {15, 4097, 4095}, {19, 3583, 1407}, {3, 7, 13}};  // 1 passed 2 passed
// official num
// {1, 512, 512}, {16, 1000, 1000}, {16, 4096, 4096}};  // 1 passed 2 passed
// {1, 4096, 64}, {16, 4096, 256}, {16, 4096, 4096}};  //  


// #else
//     constexpr uint32_t test_shape_lists[shape_num][shape_size] = {
//         {1, 512, 512}, {16, 1000, 1000}, {16, 4096, 4096}};
// #endif

inline void setRandomNormal(float *ptr, size_t size, float miu = 0.0f, float sigma = 1.0f) {
    // Create random number generator
    std::random_device rd;  // Random device to generate seed
    std::mt19937 gen(rd()); // Mersenne Twister random number generator

    // Define normal distribution with mean miu and standard deviation sigma
    std::normal_distribution<float> distribution(miu, sigma);

    // Fill the array pointed to by ptr
    for (size_t i = 0; i < size; ++i) {
        ptr[i] = distribution(gen);
    }
}

inline void setRandom(float *ptr, size_t size, float buttom = -10.0f,
                      float top = 10.0f) {
    std::random_device rd{};
    std::mt19937 gen{rd()};
    std::uniform_real_distribution<float> d(buttom, top);
    auto func = [&](int tid, int thread_cnt) {
        for (size_t i = tid; i < size; i += thread_cnt) {
            ptr[i] = d(gen);
        }
    };
    int thread_cnt = std::thread::hardware_concurrency();
    std::vector<std::thread> th;
    for (int tid = 0; tid < thread_cnt; tid++) {
        th.push_back(std::thread(func, tid, thread_cnt));
    }
    for (auto &t : th) {
        t.join();
    }
}

inline void fill(float *ptr, size_t size, float val) {
    auto func = [&](int tid, int thread_cnt) {
        for (size_t i = tid; i < size; i += thread_cnt) {
            ptr[i] = val;
        }
    };
    int thread_cnt = std::thread::hardware_concurrency();
    std::vector<std::thread> th;
    for (int tid = 0; tid < thread_cnt; tid++) {
        th.push_back(std::thread(func, tid, thread_cnt));
    }
    for (auto &t : th) {
        t.join();
    }
}
