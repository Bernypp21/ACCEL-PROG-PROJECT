#include <cuda_runtime.h>

// Full halo tile: every thread loads a pixel and edge threads load halo pixels.
// This keeps the earlier 32x8 and 32x16 experiments unchanged.
template<int H>
__device__ __forceinline__ void full_halo(float *in, float *out, int N,
                                          float tile[][34])
{
    int tx = threadIdx.x, ty = threadIdx.y;
    int col = blockIdx.x * 32 + tx;
    int row = blockIdx.y * H + ty;
    int x = tx + 1, y = ty + 1;

    tile[y][x] = (row < N && col < N) ? in[row * N + col] : 0.0f;
    if (tx == 0)
        tile[y][0] = (row < N && col > 0) ? in[row * N + col - 1] : 0.0f;
    if (tx == 31)
        tile[y][33] = (row < N && col + 1 < N) ? in[row * N + col + 1] : 0.0f;
    if (ty == 0)
        tile[0][x] = (row > 0 && col < N) ? in[(row - 1) * N + col] : 0.0f;
    if (ty == H - 1)
        tile[H + 1][x] = (row + 1 < N && col < N)
            ? in[(row + 1) * N + col] : 0.0f;

    __syncthreads();
    if (row > 0 && row < N - 1 && col > 0 && col < N - 1)
        out[row * N + col] = 0.2f * (
            tile[y][x] + tile[y][x - 1] + tile[y][x + 1] +
            tile[y - 1][x] + tile[y + 1][x]);
}

__global__ void shared_opt_32x8(float *in, float *out, int N)
{
    __shared__ float tile[10][34];
    full_halo<8>(in, out, N, tile);
}

__global__ void shared_opt_32x16(float *in, float *out, int N)
{
    __shared__ float tile[18][34];
    full_halo<16>(in, out, N, tile);
}

// Cached halo: load only the center tile into shared memory.
// Threads on tile edges get missing neighbors through the GPU cache.
template<int H>
__device__ __forceinline__ void cached_halo(float *in, float *out, int N,
                                            float tile[][32])
{
    int tx = threadIdx.x, ty = threadIdx.y;
    int col = blockIdx.x * 32 + tx;
    int row = blockIdx.y * H + ty;
    tile[ty][tx] = (row < N && col < N) ? in[row * N + col] : 0.0f;
    __syncthreads();

    if (row > 0 && row < N - 1 && col > 0 && col < N - 1) {
        int p = row * N + col;
        float left  = tx > 0 ? tile[ty][tx - 1] : in[p - 1];
        float right = tx < 31 ? tile[ty][tx + 1] : in[p + 1];
        float up    = ty > 0 ? tile[ty - 1][tx] : in[p - N];
        float down  = ty < H - 1 ? tile[ty + 1][tx] : in[p + N];
        out[p] = 0.2f * (tile[ty][tx] + left + right + up + down);
    }
}

// Try three block heights while keeping 32 threads across each row.
__global__ void shared_cached_32x4(float *in, float *out, int N)
{
    __shared__ float tile[4][32];
    cached_halo<4>(in, out, N, tile);
}

__global__ void shared_cached_32x8(float *in, float *out, int N)
{
    __shared__ float tile[8][32];
    cached_halo<8>(in, out, N, tile);
}

__global__ void shared_cached_32x16(float *in, float *out, int N)
{
    __shared__ float tile[16][32];
    cached_halo<16>(in, out, N, tile);
}

// Earlier coarsening experiment: 128 threads produce a 32x8 output tile.
__global__ void shared_coarse_32x8(float *in, float *out, int N)
{
    __shared__ float tile[10][34];
    int tx = threadIdx.x, ty = threadIdx.y;
    int col = blockIdx.x * 32 + tx;
    int first_row = blockIdx.y * 8;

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

    for (int k = 0; k < 2; ++k) {
        int r = 2 * ty + k + 1;
        int row = first_row + r - 1;
        if (row > 0 && row < N - 1 && col > 0 && col < N - 1)
            out[row * N + col] = 0.2f * (
                tile[r][tx + 1] + tile[r][tx] + tile[r][tx + 2] +
                tile[r - 1][tx + 1] + tile[r + 1][tx + 1]);
    }
}
