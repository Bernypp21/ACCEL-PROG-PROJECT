#include "stencils.cuh"

// Type 2: textbook approach. Threads load a 16x16 input tile,
// but only its middle 14x14 pixels are written as output.
__global__ void shared_stencil_kernel(float *in, float *out, int N)
{
    __shared__ float tile[IN_TILE_DIM][IN_TILE_DIM];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int col = blockIdx.x * OUT_TILE_DIM + tx - 1;
    int row = blockIdx.y * OUT_TILE_DIM + ty - 1;

    // Each thread loads one pixel. Missing image pixels become zero.
    tile[ty][tx] = (row >= 0 && row < N && col >= 0 && col < N)
        ? in[row * N + col] : 0.0f;

    __syncthreads(); // Wait until the entire tile is ready.

    // Outer threads loaded the halo; interior threads do the math.
    if (tx > 0 && tx < IN_TILE_DIM - 1 &&
        ty > 0 && ty < IN_TILE_DIM - 1 &&
        row > 0 && row < N - 1 && col > 0 && col < N - 1)
    {
        out[row * N + col] = 0.2f * (
            tile[ty][tx] + tile[ty][tx - 1] + tile[ty][tx + 1] +
            tile[ty - 1][tx] + tile[ty + 1][tx]);
    }
}

// Type 3: improved approach. A 16x16 block computes 16x16 outputs.
// Edge threads also load the extra one-pixel halo into an 18x18 tile.
__global__ void shared_halo_stencil_kernel(float *in, float *out, int N)
{
    __shared__ float tile[IN_TILE_DIM + 2][IN_TILE_DIM + 2];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int col = blockIdx.x * IN_TILE_DIM + tx;
    int row = blockIdx.y * IN_TILE_DIM + ty;
    int x = tx + 1; // Shared tile has a one-pixel border.
    int y = ty + 1;

    // Load the center part of the shared tile.
    tile[y][x] = (row < N && col < N) ? in[row * N + col] : 0.0f;

    // Threads along each edge load the neighboring halo pixels.
    if (tx == 0)
        tile[y][0] = (row < N && col > 0) ? in[row * N + col - 1] : 0.0f;
    if (tx == IN_TILE_DIM - 1)
        tile[y][IN_TILE_DIM + 1] = (row < N && col + 1 < N)
            ? in[row * N + col + 1] : 0.0f;
    if (ty == 0)
        tile[0][x] = (row > 0 && col < N) ? in[(row - 1) * N + col] : 0.0f;
    if (ty == IN_TILE_DIM - 1)
        tile[IN_TILE_DIM + 1][x] = (row + 1 < N && col < N)
            ? in[(row + 1) * N + col] : 0.0f;

    __syncthreads(); // All pixels are ready before the stencil reads.

    // Image borders stay zero, just like the original basic kernel.
    if (row > 0 && row < N - 1 && col > 0 && col < N - 1)
    {
        out[row * N + col] = 0.2f * (
            tile[y][x] + tile[y][x - 1] + tile[y][x + 1] +
            tile[y - 1][x] + tile[y + 1][x]);
    }
}
