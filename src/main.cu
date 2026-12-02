#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <sys/stat.h>
#include <vector>
#include "stencils.cuh"

#define CUDA_CHECK(call) do {                                          \
    cudaError_t err = (call);                                          \
    if (err != cudaSuccess) {                                          \
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err)); \
        exit(EXIT_FAILURE);                                           \
    }                                                                 \
} while (0)

// Read image size and pixel values from a text file.
bool load_image(const char *path, std::vector<float> &pixels, int N)
{
    FILE *f = fopen(path, "r");
    if (!f) { perror(path); return false; }

    int width, height;
    bool ok = fscanf(f, "%d %d", &width, &height) == 2 &&
              width == N && height == N;
    for (size_t i = 0; ok && i < pixels.size(); ++i)
        ok = fscanf(f, "%f", &pixels[i]) == 1;

    fclose(f);
    if (!ok) fprintf(stderr, "Invalid image: %s\n", path);
    return ok;
}

// CPU version of the five-point stencil. Borders stay zero.
void cpu_stencil(const std::vector<float> &in, std::vector<float> &out, int N)
{
    std::fill(out.begin(), out.end(), 0.0f);
    for (int row = 1; row < N - 1; ++row)
        for (int col = 1; col < N - 1; ++col) {
            int p = row * N + col;
            out[p] = 0.2f * (in[p] + in[p - 1] + in[p + 1] +
                             in[p - N] + in[p + N]);
        }
}

// Check each pixel against the CPU stencil calculation.
bool verify(const std::vector<float> &in, const std::vector<float> &out, int N)
{
    for (int row = 0; row < N; ++row)
        for (int col = 0; col < N; ++col) {
            int p = row * N + col;
            float expected = 0.0f;
            if (row > 0 && row < N - 1 && col > 0 && col < N - 1)
                expected = 0.2f * (in[p] + in[p - 1] + in[p + 1] +
                                   in[p - N] + in[p + N]);
            if (!(std::fabs(out[p] - expected) <= 0.001f)) {
                printf("Mismatch at row %d, col %d\n", row, col);
                return false;
            }
        }
    return true;
}

bool save_image(const char *folder, const std::vector<float> &out, int N)
{
    mkdir("result", 0755);
    mkdir(folder, 0755);
    char path[160];
    snprintf(path, sizeof(path), "%s/stencil_output.txt", folder);
    FILE *f = fopen(path, "w");
    if (!f) { perror(path); return false; }

    fprintf(f, "%d %d\n", N, N);
    for (size_t i = 0; i < out.size(); ++i)
        fprintf(f, "%.2f%c", out[i], (i + 1) % N ? ' ' : '\n');
    fclose(f);
    return true;
}

// Select which CUDA kernel to run.
void launch(int type, dim3 grid, dim3 block, float *in, float *out, int N, int tileX, int tileY)
{
    if (type == 1) parallel_stencil_kernel<<<grid, block>>>(in, out, N, tileX, tileY);
    else if (type == 2) shared_stencil_kernel<<<grid, block, 
        tileX * tileY * sizeof(float)>>>(in, out, N, tileX, tileY);
    else if (type == 3) shared_halo_stencil_kernel<<<grid, block,
        (tileX + 2) * (tileY + 2) * sizeof(float)>>>(in, out, N, tileX, tileY);
    else if (type == 4) register_stencil_kernel<<<grid, block>>>(in, out, N, tileX, tileY);
}

int main(int argc, char **argv)
{
    if (argc < 4 || argc > 5) {
        fprintf(stderr, "Usage: %s N image.txt type [repeats]\n"
                        "Types: 0=all, 1=basic, 2=shared, 3=shared halo, 4=register\n", argv[0]);
        return 1;
    }

    int N = atoi(argv[1]), type = atoi(argv[3]);
    int repeats = argc == 5 ? atoi(argv[4]) : 100;
    if (N < 3 || type < 0 || type > 4 || repeats < 1) {
        fprintf(stderr, "Expected N>=3, type=0..4, repeats>=1.\n");
        return 1;
    }

    const char *names[] = {"", "Basic", "Shared", "SharedHalo", "Register"};
    const char *folders[] = {"", "result/basic_stencil", "result/shared_stencil",
                             "result/shared_halo_stencil", "result/register_stencil"};
    TileConfig configurations[] = {
        {8, 8},
        {16, 16},
        {32, 8},
        {32, 16},
        {32, 32}
    };
    int num_configs = sizeof(configurations) / sizeof(configurations[0]);
    size_t count = (size_t)N * N;
    size_t bytes = count * sizeof(float);
    std::vector<float> input(count), output(count), basic_output(count);
    if (!load_image(argv[2], input, N)) return 1;

    // Run and time the CPU version first.
    std::vector<float> cpu_output(count);
    cpu_stencil(input, cpu_output, N); // Warm up.
    auto cpu_start = std::chrono::steady_clock::now();
    for (int i = 0; i < repeats; ++i)
        cpu_stencil(input, cpu_output, N);
    auto cpu_stop = std::chrono::steady_clock::now();
    double cpu_ms = std::chrono::duration<double, std::milli>(
                        cpu_stop - cpu_start).count() / repeats;

    bool cpu_ok = verify(input, cpu_output, N);
    printf("\n========== CPU BASELINE ==========\n");
    printf("CPU Average execution time: %.6f ms\n", cpu_ms);
    printf("CPU Verification: %s\n", cpu_ok ? "PASS" : "FAIL");
    printf("==================================\n\n");
    if (!cpu_ok) return 1;

    float *d_in = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc((void **)&d_in, bytes));
    CUDA_CHECK(cudaMalloc((void **)&d_out, bytes));
    CUDA_CHECK(cudaMemcpy(d_in, input.data(), bytes, cudaMemcpyHostToDevice));

    float basic_ms = 0.0f;
    bool ok = true;

    for (int c = 0; c < num_configs; ++c) { // runs each tile configurations
        int tileX = configurations[c].x;
        int tileY = configurations[c].y;

        printf("\n========================================\n");
        printf("TESTING TILE SIZE: %dx%d\n", tileX, tileY);
        printf("========================================\n");

        for (int t = type == 0 ? 1 : type; t <= (type == 0 ? 4 : type); ++t) {
            // Type 2 writes 14x14 pixels; type 4 writes two rows per thread.
            dim3 block(tileX, tileY);
            int grid_x, grid_y;
            if (t == 2)
            {
                grid_x = (N - 2 + tileX - 3) / (tileX - 2);
                grid_y = (N - 2 + tileY - 3) / (tileY - 2);
            }
            else if (t == 4)
            {
                grid_x = (N + tileX - 1) / tileX;
                grid_y = (N - 2 + 2 * tileY - 1) / (2 * tileY);
            }
            else 
            {
                grid_x = (N + tileX - 1) / tileX;
                grid_y = (N + tileY - 1) / tileY;
            }
            dim3 grid(grid_x, grid_y);

            CUDA_CHECK(cudaMemset(d_out, 0, bytes));
            launch(t, grid, block, d_in, d_out, N, tileX, tileY); // Warm up.
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemset(d_out, 0, bytes)); // Keep borders zero.

            // Time GPU kernel launches (not memory copies).
            cudaEvent_t start, stop;
            CUDA_CHECK(cudaEventCreate(&start));
            CUDA_CHECK(cudaEventCreate(&stop));
            CUDA_CHECK(cudaEventRecord(start));
            for (int i = 0; i < repeats; ++i)
                launch(t, grid, block, d_in, d_out, N, tileX, tileY);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaEventRecord(stop));
            CUDA_CHECK(cudaEventSynchronize(stop));
            float total_ms;
            CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));
            CUDA_CHECK(cudaEventDestroy(start));
            CUDA_CHECK(cudaEventDestroy(stop));
            float ms = total_ms / repeats;

            CUDA_CHECK(cudaMemcpy(output.data(), d_out, bytes, cudaMemcpyDeviceToHost));
            bool correct = verify(input, output, N);

            // When testing all kernels, compare against the basic GPU kernel.
            bool same = true;
            if (type == 0) {
                if (t == 1) {
                    basic_output = output;
                    basic_ms = ms;
                } else {
                    for (size_t i = 0; i < count; ++i)
                        if (!(std::fabs(output[i] - basic_output[i]) <= 0.001f)) {
                            same = false;
                            break;
                        }
                }
            }

            bool saved = save_image(folders[t], output, N);
            printf("%-10s Tile: %2dx%-2d | Average kernel time: %.6f ms | CPU: %s | Basic: %s\n",
                names[t], tileX, tileY, ms, correct ? "PASS" : "FAIL",
                type == 0 ? (same ? "PASS" : "FAIL") : "N/A");
            printf("Speedup(CPU): %.2fx", ms > 0 ? cpu_ms / ms : 0.0);
            if (type == 0)
                printf(" | Speedup(Basic GPU): %.2fx", ms > 0 ? basic_ms / ms : 0.0f);
            printf("\n\n");

            ok &= correct && same && saved;

            // Add this test to the CSV when benchmarking all kernels.
            if (type == 0) {
                mkdir("result", 0755);
                FILE *csv = fopen("result/benchmark.csv", "a+");
                if (!csv) { perror("result/benchmark.csv"); ok = false; }
                else {
                    fseek(csv, 0, SEEK_END);
                    if (ftell(csv) == 0)
                        fprintf(csv, "image,size,kernel,tile_x,tile_y,"
                                    "average_ms,speedup_vs_CPU,speedup_vs_basic,"
                                    "matches_CPU\n");
                    fprintf(csv, "%s,%d,%s,%d,%d,%.6f,%.3f,%.3f,%s\n",
                            argv[2], N, names[t], tileX, tileY, ms,
                            ms > 0 ? cpu_ms / ms : 0.0,
                            ms > 0 ? basic_ms / ms : 0.0f,
                            correct ? "PASS" : "FAIL");
                    fclose(csv);
                }
            }
            if (!ok) break;
        }
    }

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
    return ok ? 0 : 1;
}
