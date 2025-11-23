/*
 * Copyright © 2020~2024 Shanghai Biren Technology Co., Ltd. All rights
 * reserved.
 */
#include "reducemean.h"

float cpuReduceMean(float *input, int N, int H, int W) {
    auto getData = [&](int n, int h, int w) {
        if (n >= N || h >= H || w >= W) {
            return 0.0f;
        }

        return input[n * H * W + h * W + w];
    };

    double sum_all = 0.0f;
    for (int n = 0; n < N; n++) {
        double h_sum = 0.0f;
        for (int h = 0; h < H; h += 16) {
            double hi_sum = 0.0f;
            for (int hi = 0; hi < 16; hi++) {
                double w_sum = 0.0f;
                for (int w = 0; w < W; w += 32) {
                    double wi_sum = 0.0f;
                    for (int wi = 0; wi < 16; wi++) {
                        wi_sum += getData(n, h + hi, w + wi) +
                                  getData(n, h + hi, w + wi + 16);
                    }
                    w_sum += wi_sum;
                }
                hi_sum += w_sum / W;
            }
            h_sum += hi_sum;
        }
        sum_all += h_sum / H;
    }
    return sum_all / N;
}
