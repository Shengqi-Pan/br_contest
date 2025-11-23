/*
 * Copyright © 2020~2024 Shanghai Biren Technology Co., Ltd. All rights
 * reserved.
 */

#pragma once

#include "stddef.h"

#include <supa.h>
#include <supa_tensor.h>

#define SPC_NUM 16
#define THREAD_NUM 4096  // thread num per spc

// translate warp idx in spc to local consecutive warp idx in cu, that is to say remove bit2 bit 3
#define WARP_IDX_GLB_TO_WARP_IDX_PER_CU(a) (((a) & 0x3) | ((a) >> 2 & 0xFFFFFFFC))  // eg: 0x11_10_11 => 0x1111
#define WARP_IDX_TO_CU_IDX(a) (((a) >> 2) & 0x3)  // eg: 0x11_10_11 => 0x10

using namespace tensor;

/// \brief This is the rducemean kernel. rducemean op is to get the mean value
/// from input tensor
///
/// \param[out] output the ouput mean value
/// \param[in] input input tensor, shape is [N, H, W]
/// \param[in] N batch size
/// \param[in] H height
/// \param[in] W wight
void gpuReduceMean(float *output, UmaDynMatrix3D<FP32, BLOCK_COL_MAJOR> input,
                   int N, int H, int W, suStream_t stream);

/// \brief This is the rducemean kernel. rducemean op is to get the mean value
/// from input tensor
///
/// \param[out] output the ouput mean value
/// \param[in] input input tensor, shape is [N, H, W]
/// \param[in] N batch size
/// \param[in] H height
/// \param[in] W wight
float cpuReduceMean(float *input, int N, int H, int W);


// the following code is added by user
extern "C" {
    __global_mega__ 
    __launch_bounds__(4096) void gpuReduceMeanKernel(float *sum_per_cu_arr, UmaDynMatrix3D<FP32, BLOCK_COL_MAJOR> input,
                    int N, int H, int W);
}

__device__ __forceinline__ void warp_reduce_sum(float *dst, float src);