#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <sys/stat.h>
#include <vector>
#include "stencils.cuh"

// Only the new experimental kernels are declared here.
__global__ void shared_opt_32x8(float *in, float *out, int N);
__global__ void shared_opt_32x16(float *in, float *out, int N);
__global__ void shared_cached_32x8(float *in, float *out, int N);
__global__ void shared_coarse_32x8(float *in, float *out, int N);

#define CHECK(call) do {                                            \
    cudaError_t err = (call);                                        \
    if (err != cudaSuccess) {                                        \
        fprintf(stderr, "%s\n", cudaGetErrorString(err));         \
        exit(1);                                                     \
    }                                                                \
} while (0)

// 1 = basic; 2-6 = shared-memory variants.
void launch(int type, float *in, float *out, int N)
{
    dim3 block(16, 16);
    if (type == 1 || type == 2) {
        dim3 grid((N + 15) / 16, (N + 15) / 16);
        if (type == 1)
            parallel_stencil_kernel<<<grid, block>>>(in, out, N);
        else
            shared_halo_stencil_kernel<<<grid, block>>>(in, out, N);
    } else {
        int height = (type == 4) ? 16 : 8;
        block = dim3(32, type == 6 ? 4 : height);
        dim3 grid((N + 31) / 32, (N + height - 1) / height);
        if (type == 3)
            shared_opt_32x8<<<grid, block>>>(in, out, N);
        else if (type == 4)
            shared_opt_32x16<<<grid, block>>>(in, out, N);
        else if (type == 5)
            shared_cached_32x8<<<grid, block>>>(in, out, N);
        else
            shared_coarse_32x8<<<grid, block>>>(in, out, N);
    }
}

// Return the median kernel-only time across three trials.
float time_kernel(int type, float *in, float *out, int N, int repeats)
{
    size_t bytes = (size_t)N * N * sizeof(float);
    CHECK(cudaMemset(out, 0, bytes)); // Borders remain zero.
    for (int i = 0; i < 10; ++i) launch(type, in, out, N);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    float times[3];
    for (int trial = 0; trial < 3; ++trial) {
        CHECK(cudaEventRecord(start));
        for (int i = 0; i < repeats; ++i) launch(type, in, out, N);
        CHECK(cudaGetLastError());
        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));
        float total_ms = 0.0f;
        CHECK(cudaEventElapsedTime(&total_ms, start, stop));
        times[trial] = total_ms / repeats;
    }
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    std::sort(times, times + 3);
    return times[1];
}

bool test_size(int N, int repeats, FILE *csv)
{
    size_t count = (size_t)N * N;
    size_t bytes = count * sizeof(float);
    std::vector<float> input(count), expected(count, 0.0f), output(count);

    // Use the same known input for each implementation.
    for (int row = 0; row < N; ++row)
        for (int col = 0; col < N; ++col)
            input[row * N + col] = float((17 * row + 31 * col) % 256);

    // CPU reference; leave the border at zero.
    for (int row = 1; row < N - 1; ++row)
        for (int col = 1; col < N - 1; ++col) {
            int p = row * N + col;
            expected[p] = 0.2f * (input[p] + input[p - 1] + input[p + 1] +
                                  input[p - N] + input[p + N]);
        }

    float *d_in = nullptr, *d_out = nullptr;
    CHECK(cudaMalloc((void **)&d_in, bytes));
    CHECK(cudaMalloc((void **)&d_out, bytes));
    CHECK(cudaMemcpy(d_in, input.data(), bytes, cudaMemcpyHostToDevice));

    const char *names[] = {"", "Basic", "SharedHalo16", "Shared32x8", "Shared32x16", "Cached32x8", "Coarse32x8"};
    float basic_ms = 0.0f;
    bool passed = true;
    for (int type = 1; type <= 6; ++type) {
        float ms = time_kernel(type, d_in, d_out, N, repeats);
        CHECK(cudaMemcpy(output.data(), d_out, bytes, cudaMemcpyDeviceToHost));
        bool correct = true;
        for (size_t p = 0; p < count; ++p)
            if (!(std::fabs(output[p] - expected[p]) <= 0.001f)) {
                fprintf(stderr, "FAIL N=%d %s pixel=%zu expected=%.3f actual=%.3f\n",
                        N, names[type], p, expected[p], output[p]);
                correct = false;
                break;
            }
        if (type == 1) basic_ms = ms;
        if (N >= 512) {
            float speedup = ms > 0 ? basic_ms / ms : 0.0f;
            printf("N=%-4d %-12s %8.5f ms | %5.2fx | %s\n",
                   N, names[type], ms, speedup, correct ? "PASS" : "FAIL");
            fprintf(csv, "%d,%s,%.6f,%.3f,%s\n", N, names[type], ms,
                    speedup, correct ? "PASS" : "FAIL");
        }
        passed &= correct;
        if (!correct) break;
    }
    if (passed && N < 512) printf("N=%d: PASS (all six kernels)\n", N);
    CHECK(cudaFree(d_in));
    CHECK(cudaFree(d_out));
    return passed;
}

int main(int argc, char **argv)
{
    int repeats = (argc > 1) ? atoi(argv[1]) : 200;
    if (argc > 2 || repeats < 1) {
        fprintf(stderr, "Usage: %s [repeats >= 1]\n", argv[0]);
        return 1;
    }
    mkdir("result", 0755);
    FILE *csv = fopen("result/shared_opt2_benchmark.csv", "w");
    if (!csv) { perror("result/shared_opt2_benchmark.csv"); return 1; }
    fprintf(csv, "size,kernel,median_ms,speedup_vs_basic,correct\n");

    // Small sizes check border cases; large sizes measure performance.
    const int sizes[] = {3, 7, 8, 9, 16, 17, 31, 32, 33, 127, 512, 1024, 2048};
    bool ok = true;
    for (int N : sizes)
        if (!test_size(N, N < 512 ? 5 : repeats, csv)) {
            ok = false;
            break;
        }
    fclose(csv);
    puts(ok ? "All shared-memory optimization tests passed."
            : "Shared-memory optimization test failed.");
    return ok ? 0 : 1;
}
