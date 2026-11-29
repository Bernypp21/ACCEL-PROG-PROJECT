#include <cuda_runtime.h>

// Experiment C: keep only the 32x8 center tile in shared memory.
// Edge threads read halo pixels through the normal GPU cache.
__global__ void shared_cached_32x8(float *in, float *out, int N)
{
    __shared__ float tile[8][32];

    int tx = threadIdx.x, ty = threadIdx.y;
    int col = blockIdx.x * 32 + tx;
    int row = blockIdx.y * 8 + ty;

    tile[ty][tx] = (row < N && col < N) ? in[row * N + col] : 0.0f;
    __syncthreads();

    if (row > 0 && row < N - 1 && col > 0 && col < N - 1) {
        int p = row * N + col;
        float left  = (tx > 0)  ? tile[ty][tx - 1] : in[p - 1];
        float right = (tx < 31) ? tile[ty][tx + 1] : in[p + 1];
        float up    = (ty > 0)  ? tile[ty - 1][tx] : in[p - N];
        float down  = (ty < 7)  ? tile[ty + 1][tx] : in[p + N];

        out[p] = 0.2f * (tile[ty][tx] + left + right + up + down);
    }
}

// Experiment D: 128 threads share a 32x8 output tile.
// Each thread computes two output rows using the same shared tile.
__global__ void shared_coarse_32x8(float *in, float *out, int N)
{
    __shared__ float tile[10][34]; // Includes a one-pixel halo.
    int tx = threadIdx.x, ty = threadIdx.y;
    int col = blockIdx.x * 32 + tx;
    int first_row = blockIdx.y * 8;

    // Cooperatively load ten rows (eight outputs plus two halo rows).
    for (int r = ty; r < 10; r += 4) {
        int row = first_row + r - 1;
        bool valid = row >= 0 && row < N && col < N;
        tile[r][tx + 1] = valid ? in[row * N + col] : 0.0f;

        if (tx == 0)
            tile[r][0] = (row >= 0 && row < N && col > 0)
                ? in[row * N + col - 1] : 0.0f;
        if (tx == 31)
            tile[r][33] = (row >= 0 && row < N && col + 1 < N)
                ? in[row * N + col + 1] : 0.0f;
    }
    __syncthreads();

    // Each thread now calculates two adjacent rows.
    for (int k = 0; k < 2; ++k) {
        int r = 2 * ty + k + 1; // Shared-memory row.
        int row = first_row + r - 1;
        if (row > 0 && row < N - 1 && col > 0 && col < N - 1) {
            out[row * N + col] = 0.2f * (
                tile[r][tx + 1] + tile[r][tx] + tile[r][tx + 2] +
                tile[r - 1][tx + 1] + tile[r + 1][tx + 1]);
        }
    }
}
