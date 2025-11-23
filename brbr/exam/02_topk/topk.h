/*
 * Copyright © 2020~2024 Shanghai Biren Technology Co., Ltd. All rights
 * reserved.
 */
#pragma once

#include <supa.h>
#include <supa_tensor.h>
#include <algorithm>
#include <iomanip>

using namespace tensor;

#define TOP_K 16
#define KLOG2 4

#define MAX_SMEM_SIZE 32768 // 32 * 1024
#define MAX_SMEM_SIZE_FP32 8192 // MAX_SMEM_SIZE / 4
#define MAX_SMEM_SIZE_ELEM 4096 // MAX_SMEM_SIZE / 8
#define SPC_NUM 16
#define THREAD_NUM 4096  // thread num per spc
#define THREAD_NUM_PER_CU 1024
#define WARP_PER_CU 16
#define CU_PER_SPC 4

// translate warp idx in spc to local consecutive warp idx in cu, that is to say remove bit2 bit 3
#define WARP_IDX_GLB_TO_WARP_IDX_PER_CU(a) (((a) & 0x3) | ((a) >> 2 & 0xFFFFFFFC))  // eg: 0x11_10_11 => 0x1111
#define WARP_IDX_TO_CU_IDX(a) (((a) >> 2) & 0x3)  // eg: 0x11_10_11 => 0x10

#define REDUCE() { \
    uint32_t thread_cur = ((thread_idx_per_cu >> KLOG2) << (KLOG2 + 1)) + (thread_idx_per_cu & (TOP_K-1)); \
    if (thread_cur < MAX_SMEM_SIZE_ELEM/2) { \
        lmem = max(smem[thread_cur], smem[thread_cur + TOP_K]); \
    } \
    __syncthreads(); \
    if (thread_cur < MAX_SMEM_SIZE_ELEM/2) { \
        smem[thread_idx_per_cu] = lmem; \
    } \
}

#define REBUILD() { \
    bitonic_sort_16(smem+thread_idx_per_cu, \
                    smem[thread_idx_per_cu]); \
}

struct Element {
    float value;
    uint32_t index;

    // reload '<'
    __host__ __device__ bool operator<(const Element& other) const {
        return value < other.value;
    }

    __host__ __device__ bool operator>(const Element& other) const {
        return value > other.value;
    }

    __host__ __device__ void set(float v, uint32_t idx) {
        value = v;
        index = idx;
    }
};


void getTopK(Element* elements, uint32_t total, Element* topK, uint32_t k);

/// \brief This is the topK kernel. Topk op is to get the top 16 largest data
/// from input tensor
///
/// \param[out] output Top16 output tensor
/// \param[out] output_idx The linear index of output tensor.
/// From examples:
/// when coordinate is [2, 3, 4], the linear index is 2 * H * W + 3 * W + 4
/// \param[in] input input tensor, shape is [N, H, W]
/// \param[in] N batch size
/// \param[in] H height
/// \param[in] W wight
void gpuTop16(UmaVector<float, 16> output, UmaVector<uint32_t, 16> output_idx,
              UmaDynMatrix3D<FP32, BLOCK_COL_MAJOR> input, uint32_t N,
              uint32_t H, uint32_t W, suStream_t stream);

void cpuTop16(float *output, uint32_t *output_idx, float *input,
              uint32_t length);

// the following code is added by user
extern "C" {
    __global_mega__ 
    __launch_bounds__(THREAD_NUM) void gpuTop16Kernel(Element* elem_out,
                UmaDynMatrix3D<FP32, BLOCK_COL_MAJOR> input, uint32_t N,
                uint32_t H, uint32_t W);
}

__forceinline__
__device__ uint32_t get_global_data_idx(uint32_t n, uint32_t h, uint32_t w, uint32_t H, uint32_t W);

__forceinline__
__device__ uint32_t nextPowerOfTwo(uint32_t H);

__forceinline__
__device__ void insertMinHeap(Element* heap, uint32_t* size, Element elem);

__forceinline__
__device__ void find_topk_per_warp(Element* dst, Element src);

__forceinline__
__device__ void bitonic_sort_16(Element* dst, Element src);

// my max func
__host__ __device__ Element max(const Element& a, const Element& b);