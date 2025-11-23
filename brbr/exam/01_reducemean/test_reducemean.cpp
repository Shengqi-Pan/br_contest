/*
 * Copyright © 2020~2024 Shanghai Biren Technology Co., Ltd. All rights
 * reserved.
 */

#include "comp_helper.h"
#include "reducemean.h"

bool testReduceMean(int N, int H, int W, float &perf) {
    float *host_input = nullptr, *device_output = nullptr;
    float host_output = 0.0f, host_output_ret = 0.0f;

    size_t size = N * H * W;

    SUPA_CHECK(suMallocHost(&host_input, size * sizeof(float)));
    SUPA_CHECK(suMallocDevice(&device_output, 1 * sizeof(float)));

    setRandom(host_input, size);

    UmaDynMatrix3D<FP32, BLOCK_COL_MAJOR> input(N, H, W);

    input.copyFromRawData(suDenseRowMajor, host_input);
    input.moveToDevice();

    suEvent_t start, end;
    suStream_t stream = NULL;
    SUPA_CHECK(suEventCreate(&start));
    SUPA_CHECK(suEventCreate(&end));
    // warm up
    for (int l = 0; l < WARMUP; l++) {
        gpuReduceMean(device_output, input, N, H, W, stream);
    }
    SUPA_CHECK(suDeviceSynchronize());

    SUPA_CHECK(suEventRecord(start, stream));
    for (int l = 0; l < AVG_LOOP; l++) {
        gpuReduceMean(device_output, input, N, H, W, stream);
    }
    SUPA_CHECK(suEventRecord(end, stream));
    SUPA_CHECK(suEventSynchronize(end));
    float ms = 0.0f;
    SUPA_CHECK(suEventElapsedTime(&ms, start, end));
    perf = ms / AVG_LOOP;

    host_output_ret = cpuReduceMean(host_input, N, H, W);
    SUPA_CHECK(suMemcpy(&host_output, device_output, sizeof(float)));
    bool is_pass = evalResv<ACCUM>(&host_output_ret, &host_output, 1);

    suEventDestroy(start);
    suEventDestroy(end);
    suFree(host_input);
    suFree(device_output);

    return is_pass;
}

int main() {
    float perf_ref[shape_num] = {0.04, 0.18, 2.85};
    bool is_pass = true;
    for (int i = 0; i < shape_num; i++) {
        float perf;
        int N = test_shape_lists[i][0];
        int H = test_shape_lists[i][1];
        int W = test_shape_lists[i][2];
        is_pass &= testReduceMean(N, H, W, perf);
        std::cout << "[ INFO ]  During time of Reducemean kernel in shape ["
                  << N << ", " << H << ", " << W << "] is " << perf
                  << "ms, reference performance in this shape is "
                  << perf_ref[i] << "ms.\n";
        FAILED_PRINT(is_pass, N, H, W);
    }

    RESULT_PRINT(is_pass);
    return is_pass ? EXIT_SUCCESS : EXIT_FAILURE;
}