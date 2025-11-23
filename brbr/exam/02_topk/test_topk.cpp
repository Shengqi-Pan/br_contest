/*
 * Copyright © 2020~2024 Shanghai Biren Technology Co., Ltd. All rights
 * reserved.
 */
#include "comp_helper.h"

#include "topk.h"

#include <tuple>
#include <vector>
#include <chrono>

bool testTopk(uint32_t N, uint32_t H, uint32_t W, float &perf) {
    float *host_input = nullptr;
    float *host_output = nullptr, *host_output_ret = nullptr;
    uint32_t *host_output_idx = nullptr, *host_output_idx_ret = nullptr;

    size_t size = N * H * W;
    constexpr uint32_t K = 16;

    if (size > UINT32_MAX) {
        std::cout << WARNING_LABEL << "Size is " << size
                  << " too large and skip.\n";
        return true;
    }

    SUPA_CHECK(suMallocHost(&host_input, size * sizeof(float)));
    SUPA_CHECK(suMallocHost(&host_output, K * sizeof(float)));
    SUPA_CHECK(suMallocHost(&host_output_ret, K * sizeof(float)));
    SUPA_CHECK(suMallocHost(&host_output_idx, K * sizeof(uint32_t)));
    SUPA_CHECK(suMallocHost(&host_output_idx_ret, K * sizeof(uint32_t)));
    // setRandom(host_input, size, -1024.0f, 1024.0f);
    setRandomNormal(host_input, size, 0.0f, 1024.0f);

    UmaDynMatrix3D<FP32, BLOCK_COL_MAJOR> input(N, H, W);
    UmaVector<float, K> output;
    UmaVector<uint32_t, K> output_idx;

    input.copyFromRawData(suDenseRowMajor, host_input);
    input.moveToDevice();

    suEvent_t start, end;
    suStream_t stream = NULL;
    SUPA_CHECK(suEventCreate(&start));
    SUPA_CHECK(suEventCreate(&end));

    // warm up
    for (int l = 0; l < WARMUP; l++) {
        gpuTop16(output, output_idx, input, N, H, W, stream);
    }
    SUPA_CHECK(suDeviceSynchronize());

    SUPA_CHECK(suEventRecord(start, stream));
    for (int l = 0; l < AVG_LOOP; l++) {
        gpuTop16(output, output_idx, input, N, H, W, stream);
    }
    SUPA_CHECK(suEventRecord(end, stream));
    SUPA_CHECK(suEventSynchronize(end));
    float ms = 0.0f;
    SUPA_CHECK(suEventElapsedTime(&ms, start, end));
    perf = ms / AVG_LOOP;

    output.moveToHost();
    output_idx.moveToHost();

    output.copyToRawData(suDenseRowMajor, host_output);
    output_idx.copyToRawData(suDenseRowMajor, host_output_idx);

    cpuTop16(host_output_ret, host_output_idx_ret, host_input, N * H * W);

    bool is_pass = evalResv(host_output_ret, host_output, K);

    int idx = 0;
    for (int i = 0; i < K; i++) {
        int l_idx = host_output_idx_ret[i];
        int r_idx = host_output_idx[i];
        if (l_idx == r_idx) {
            continue;
        }

        if (l_idx < 0 || l_idx >= N * H * W) {
            std::cout << WARNING_LABEL << "Left index out of boundary\n";
            is_pass = false;
            break;
        }
        if (r_idx < 0 || r_idx >= N * H * W) {
            std::cout << WARNING_LABEL << "Right index out out of boundary\n";
            is_pass = false;
            break;
        }

        host_output_ret[idx] = host_input[l_idx];
        host_output[idx] = host_input[r_idx];
        idx++;
    }
    /*
    std::cout << "ref data\n";
    for (uint32_t i = 0; i < 16; i++) {
        std::cout << "index:" << i << '\n';
        std::cout << "value:" << host_input[i] << '\n';
    }
    */

    is_pass &= evalResv(host_output_ret, host_output, idx);

    suEventDestroy(start);
    suEventDestroy(end);

    suFree(host_input);
    suFree(host_output);
    suFree(host_output_ret);
    suFree(host_output_idx);
    suFree(host_output_idx_ret);

    return is_pass;
}

int main() {
    float perf_ref[shape_num] = {0.10, 1.3, 21.0};
    bool is_pass = true;
    for (int i = 0; i < shape_num; i++) {
        float perf = 0.0;
        uint32_t N = test_shape_lists[i][0];
        uint32_t H = test_shape_lists[i][1];
        uint32_t W = test_shape_lists[i][2];
        is_pass &= testTopk(N, H, W, perf);
        std::cout << "[ INFO ] During time of Topk kernel in shape [" << N
                  << ", " << H << ", " << W << "] is " << perf
                  << "ms, reference performance in this shape is "
                  << perf_ref[i] << "ms.\n";
        FAILED_PRINT(is_pass, N, H, W);
    }

    RESULT_PRINT(is_pass);
    return is_pass ? EXIT_SUCCESS : EXIT_FAILURE;
}