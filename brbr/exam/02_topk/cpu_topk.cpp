/*
 * Copyright © 2020~2024 Shanghai Biren Technology Co., Ltd. All rights
 * reserved.
 */
#include "comp_helper_math.h"
#include "topk.h"
#include <stdlib.h>

void cpuTop16(float *output, uint32_t *output_idx, float *input,
              uint32_t length) {
    float maxV[16];
    uint32_t maxI[16];
    for (int i = 0; i < 16; ++i) {
        maxV[i] = -INFINITY;
        maxI[i] = -1;
    }
    for (uint32_t n = 0; n < length; ++n) {
        insertMax(maxV, maxI, 16, input[n], n);
    }
    memcpy(output, maxV, 16 * sizeof(float));
    memcpy(output_idx, maxI, 16 * sizeof(uint32_t));
}