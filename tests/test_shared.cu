#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "stencils.cuh"

// Exit with a useful message if any CUDA call fails.
#define CHECK(call) do {                                             \
    cudaError_t err = (call);                                         \
    if (err != cudaSuccess) {                                         \
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err)); \
        exit(1);                                                      \
    }                                                                 \
} while (0)

// Launch all three kernels with matching runtime tile dimensions.
void launch(int type, dim3 blocks, dim3 threads, float *in, float *out, int N)
{
    int tileX = (int)threads.x;
    int tileY = (int)threads.y;
    if (type == 1)
        parallel_stencil_kernel<<<blocks, threads>>>(in, out, N, tileX, tileY);
    else if (type == 2)
        shared_stencil_kernel<<<blocks, threads,
            (size_t)tileX * tileY * sizeof(float)>>>(in, out, N, tileX, tileY);
    else
        shared_halo_stencil_kernel<<<blocks, threads,
            (size_t)(tileX + 2) * (tileY + 2) * sizeof(float)>>>(in, out, N, tileX, tileY);
}

// Warm up the GPU, then time only repeated kernel launches.
float run_kernel(int type, float *in, float *out, int N, int repeats,
                 int tileX, int tileY)
{
    dim3 threads(tileX, tileY);
    int stepX = (type == 2) ? tileX - 2 : tileX;
    int stepY = (type == 2) ? tileY - 2 : tileY;
    dim3 blocks((N + stepX - 1) / stepX, (N + stepY - 1) / stepY);

    CHECK(cudaMemset(out, 0, (size_t)N * N * sizeof(float)));
    launch(type, blocks, threads, in, out, N); // Warm-up run.
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    CHECK(cudaEventRecord(start));

    for (int i = 0; i < repeats; i++)
        launch(type, blocks, threads, in, out, N);

    CHECK(cudaGetLastError());
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));
    float total_ms = 0;
    CHECK(cudaEventElapsedTime(&total_ms, start, stop));
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    return total_ms / repeats;
}

bool test_size(int N, int repeats, int tileX, int tileY)
{
    size_t count = (size_t)N * N;
    size_t bytes = count * sizeof(float);
    std::vector<float> input(count), output(count);

    // A repeatable test image; no external data files are needed.
    for (int row = 0; row < N; row++)
        for (int col = 0; col < N; col++)
            input[row * N + col] = (float)((row * 7 + col * 11) % 256);

    float *d_in = nullptr, *d_out = nullptr;
    CHECK(cudaMalloc((void **)&d_in, bytes));
    CHECK(cudaMalloc((void **)&d_out, bytes));
    CHECK(cudaMemcpy(d_in, input.data(), bytes, cudaMemcpyHostToDevice));

    float times[4] = {0};
    bool passed = true;
    for (int type = 1; type <= 3; type++) {
        times[type] = run_kernel(type, d_in, d_out, N, repeats, tileX, tileY);
        CHECK(cudaMemcpy(output.data(), d_out, bytes, cudaMemcpyDeviceToHost));

        // CPU reference uses the same five-point average as basic_stencil.cu.
        for (int row = 0; row < N; row++) {
            for (int col = 0; col < N; col++) {
                int p = row * N + col;
                float expected = 0.0f; // Outside image interior stays zero.
                if (row > 0 && row < N - 1 && col > 0 && col < N - 1)
                    expected = 0.2f * (input[p] + input[p - 1] +
                        input[p + 1] + input[p - N] + input[p + N]);
                if (std::fabs(output[p] - expected) > 0.001f) {
                    fprintf(stderr, "FAIL N=%d type=%d at (%d,%d)\n",
                            N, type, row, col);
                    passed = false;
                    break;
                }
            }
            if (!passed) break;
        }
        if (!passed) break;
    }
    if (passed) {
        printf("N=%d tile=%dx%d: PASS (basic/shared/halo)", N, tileX, tileY);
        if (N == 512)
            printf(" | GPU ms: %.5f / %.5f / %.5f | halo speedup: %.2fx",
                times[1], times[2], times[3], times[3] > 0 ? times[1] / times[3] : 0);
        printf("\n");
    }
    CHECK(cudaFree(d_in));
    CHECK(cudaFree(d_out));
    return passed;
}

int main()
{
    // Include rectangular tiles and sizes that leave partial blocks at image edges.
    const int sizes[] = {3, 4, 15, 16, 17, 31, 32, 33, 127, 512, 513};
    const int tileSizes[][2] = {{8, 8}, {16, 16}, {32, 8}, {16, 8}};
    for (const auto &tile : tileSizes)
        for (int N : sizes)
            if (!test_size(N, N == 512 ? 100 : 2, tile[0], tile[1])) return 1;
    puts("All shared-memory tile-size correctness tests passed.");
    return 0;
}
