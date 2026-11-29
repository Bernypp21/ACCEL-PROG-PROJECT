#include <cuda_runtime.h>

// Load a 32-column tile and its four halo edges into shared memory.
// TILE_H lets us compare 8 vs. 16 output rows per block.
template<int TILE_H>
__device__ __forceinline__ void run_shared_tile(float *in, float *out, int N,
                                                 float tile[][34])
{
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int col = blockIdx.x * 32 + tx;
    int row = blockIdx.y * TILE_H + ty;
    int x = tx + 1, y = ty + 1;

    // Every thread loads one pixel from global memory.
    tile[y][x] = (row < N && col < N) ? in[row * N + col] : 0.0f;

    // Edge threads load the neighbors outside the block.
    if (tx == 0)
        tile[y][0] = (row < N && col > 0) ? in[row * N + col - 1] : 0.0f;
    if (tx == 31)
        tile[y][33] = (row < N && col + 1 < N) ? in[row * N + col + 1] : 0.0f;
    if (ty == 0)
        tile[0][x] = (row > 0 && col < N) ? in[(row - 1) * N + col] : 0.0f;
    if (ty == TILE_H - 1)
        tile[TILE_H + 1][x] = (row + 1 < N && col < N)
            ? in[(row + 1) * N + col] : 0.0f;

    __syncthreads(); // All threads must finish loading first.

    // Calculate only interior image pixels; borders stay zero.
    if (row > 0 && row < N - 1 && col > 0 && col < N - 1)
        out[row * N + col] = 0.2f * (
            tile[y][x] + tile[y][x - 1] + tile[y][x + 1] +
            tile[y - 1][x] + tile[y + 1][x]);
}

// Experiment A: 32x8 outputs, 256 threads per block.
__global__ void shared_opt_32x8(float *in, float *out, int N)
{
    __shared__ float tile[10][34];
    run_shared_tile<8>(in, out, N, tile);
}

// Experiment B: 32x16 outputs, 512 threads per block.
__global__ void shared_opt_32x16(float *in, float *out, int N)
{
    __shared__ float tile[18][34];
    run_shared_tile<16>(in, out, N, tile);
}
