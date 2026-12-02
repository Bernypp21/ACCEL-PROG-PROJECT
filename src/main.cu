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

// Check each pixel against the CPU 3x3 box blur calculation.
bool verify_blur(const std::vector<unsigned char> &in,
                 const std::vector<unsigned char> &out, int w, int h)
{
    for (int row = 0; row < h; ++row)
        for (int col = 0; col < w; ++col) {
            int pixVal = 0;
            int pixels = 0;
            for (int blurRow = -BLUR_SIZE; blurRow < BLUR_SIZE + 1; ++blurRow)
                for (int blurCol = -BLUR_SIZE; blurCol < BLUR_SIZE + 1; ++blurCol) {
                    int curRow = row + blurRow;
                    int curCol = col + blurCol;
                    if (curRow >= 0 && curRow < h && curCol >= 0 && curCol < w) {
                        pixVal += in[curRow * w + curCol];
                        ++pixels;
                    }
                }
            unsigned char expected = (unsigned char)((float)pixVal / pixels);
            if (out[row * w + col] != expected) {
                printf("Blur mismatch at row %d, col %d (got %u, expected %u)\n",
                       row, col, out[row * w + col], expected);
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

// Select a CUDA kernel. Filipp's tile-size kernels take explicit dimensions.
// The shared kernels use dynamically allocated shared memory.
void launch(int type, dim3 grid, dim3 block, float *in, float *out,
            unsigned char *blur_in, unsigned char *blur_out, int N,
            int tileX, int tileY)
{
    if (type == 1)
        parallel_stencil_kernel<<<grid, block>>>(in, out, N, tileX, tileY);
    else if (type == 2)
        shared_stencil_kernel<<<grid, block,
            (size_t)tileX * tileY * sizeof(float)>>>(in, out, N, tileX, tileY);
    else if (type == 3)
        shared_halo_stencil_kernel<<<grid, block,
            (size_t)(tileX + 2) * (tileY + 2) * sizeof(float)>>>(in, out, N, tileX, tileY);
    else if (type == 4)
        register_stencil_kernel<<<grid, block>>>(in, out, N, tileX, tileY);
    else if (type == 5)
        blurKernel<<<grid, block>>>(blur_in, blur_out, N, N);
}

int main(int argc, char **argv)
{
    if (argc != 4 && argc != 5 && argc != 7) {
        fprintf(stderr, "Usage: %s N image.txt type [repeats [tileX tileY]]\n"
                        "Types: 0=all, 1=basic, 2=shared, 3=shared halo, 4=register, 5=blur\n"
                        "Default tile: 16x16. Example: ./stencil 512 data/words.txt 0 10 32 8\n",
                        argv[0]);
        return 1;
    }

    int N = atoi(argv[1]), type = atoi(argv[3]);
    int repeats = argc >= 5 ? atoi(argv[4]) : 100;
    int tileX = argc == 7 ? atoi(argv[5]) : IN_TILE_DIM;
    int tileY = argc == 7 ? atoi(argv[6]) : IN_TILE_DIM;
    if (N < 3 || type < 0 || type > 5 || repeats < 1 ||
        tileX < 3 || tileY < 3 || (long long)tileX * tileY > 1024) {
        fprintf(stderr, "Expected N>=3, type=0..5, repeats>=1, "
                        "tileX,tileY>=3 and tileX*tileY<=1024.\n");
        return 1;
    }

    // Check actual GPU block limits as well as the portable 1024-thread bound.
    cudaDeviceProp device;
    CUDA_CHECK(cudaGetDeviceProperties(&device, 0));
    if (tileX > device.maxThreadsDim[0] || tileY > device.maxThreadsDim[1] ||
        (long long)tileX * tileY > device.maxThreadsPerBlock ||
        (size_t)(tileX + 2) * (tileY + 2) * sizeof(float) >
            (size_t)device.sharedMemPerBlock) {
        fprintf(stderr, "Requested tile %dx%d exceeds GPU block/shared-memory limits.\n",
                tileX, tileY);
        return 1;
    }

    const char *names[] = {"", "Basic", "Shared", "SharedHalo", "Register", "Blur"};
    const char *folders[] = {"", "result/basic_stencil", "result/shared_stencil",
                             "result/shared_halo_stencil", "result/register_stencil",
                             "result/blur_kernel"};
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

    std::vector<unsigned char> blur_in, blur_out;
    unsigned char *d_blur_in = nullptr, *d_blur_out = nullptr;
    if (type == 0 || type == 5) {
        blur_in.resize(count);
        blur_out.resize(count);
        for (size_t i = 0; i < count; ++i) {
            float v = std::round(input[i]);
            v = std::min(255.0f, std::max(0.0f, v));
            blur_in[i] = (unsigned char)v;
        }
        CUDA_CHECK(cudaMalloc((void **)&d_blur_in, count * sizeof(unsigned char)));
        CUDA_CHECK(cudaMalloc((void **)&d_blur_out, count * sizeof(unsigned char)));
        CUDA_CHECK(cudaMemcpy(d_blur_in, blur_in.data(),
                              count * sizeof(unsigned char), cudaMemcpyHostToDevice));
    }

    // Run Blur (5) first when testing all kernels so it serves as the baseline.
    std::vector<int> run_types = (type == 0)
        ? std::vector<int>{5, 1, 2, 3, 4}
        : std::vector<int>{type};

    float basic_ms = 0.0f;
    float blur_ms = 0.0f;
    bool ok = true;
    for (int t : run_types) {
        // Type 2 reserves a one-pixel halo on each edge (tileX-2 by tileY-2 output).
        // Type 4 computes two rows per thread. Other kernels compute one pixel/thread.
        int stepX = t == 2 ? tileX - 2 : tileX;
        int stepY = t == 2 ? tileY - 2 : tileY;
        dim3 block(tileX, tileY);
        int gridY = t == 4 ? (N - 2 + 2 * tileY - 1) / (2 * tileY)
                           : (N + stepY - 1) / stepY;
        dim3 grid((N + stepX - 1) / stepX, gridY);

        if (t == 5) CUDA_CHECK(cudaMemset(d_blur_out, 0, count * sizeof(unsigned char)));
        else CUDA_CHECK(cudaMemset(d_out, 0, bytes));
        launch(t, grid, block, d_in, d_out, d_blur_in, d_blur_out, N, tileX, tileY); // Warm up.
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        if (t == 5) CUDA_CHECK(cudaMemset(d_blur_out, 0, count * sizeof(unsigned char)));
        else CUDA_CHECK(cudaMemset(d_out, 0, bytes)); // Keep borders zero.

        // Time GPU kernel launches (not memory copies).
        cudaEvent_t start, stop;
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));
        CUDA_CHECK(cudaEventRecord(start));
        for (int i = 0; i < repeats; ++i)
            launch(t, grid, block, d_in, d_out, d_blur_in, d_blur_out, N, tileX, tileY);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float total_ms;
        CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));
        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));
        float ms = total_ms / repeats;

        bool correct = false;
        if (t == 5) {
            CUDA_CHECK(cudaMemcpy(blur_out.data(), d_blur_out,
                                  count * sizeof(unsigned char), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < count; ++i)
                output[i] = (float)blur_out[i];
            correct = verify_blur(blur_in, blur_out, N, N);
            blur_ms = ms;
        } else {
            CUDA_CHECK(cudaMemcpy(output.data(), d_out, bytes, cudaMemcpyDeviceToHost));
            correct = verify(input, output, N);
        }

        // When testing all kernels, compare stencil outputs against the basic GPU kernel.
        bool same = true;
        if (type == 0 && t != 5) {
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
        printf("%-10s Average kernel time: %.6f ms | CPU: %s | Basic: %s\n",
               names[t], ms, correct ? "PASS" : "FAIL",
               (type == 0 && t != 5) ? (same ? "PASS" : "FAIL") : "N/A");
        printf("Speedup(CPU): %.2fx", ms > 0 ? cpu_ms / ms : 0.0);
        if (type == 0) {
            if (t != 5) {
                printf(" | Speedup(Blur): %.2fx | Speedup(Basic GPU): %.2fx",
                       ms > 0 ? blur_ms / ms : 0.0f,
                       ms > 0 ? basic_ms / ms : 0.0f);
            }
        }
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
                    fprintf(csv, "image,size,kernel,average_ms,speedup_vs_CPU,"
                                 "speedup_vs_blur,speedup_vs_basic,matches_CPU\n");
                fprintf(csv, "%s,%d,%s,%.6f,%.3f,%.3f,%.3f,%s\n",
                        argv[2], N, names[t], ms,
                        ms > 0 ? cpu_ms / ms : 0.0,
                        ms > 0 ? blur_ms / ms : 0.0f,
                        (t != 5 && ms > 0) ? basic_ms / ms : 0.0f,
                        correct ? "PASS" : "FAIL");
                fclose(csv);
            }
        }
        if (!ok) break;
    }

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
    if (d_blur_in) CUDA_CHECK(cudaFree(d_blur_in));
    if (d_blur_out) CUDA_CHECK(cudaFree(d_blur_out));
    return ok ? 0 : 1;
}
