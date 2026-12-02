#include "stencils.cuh"

// Type 2: textbook approach. Threads load a 16x16 input tile,
// but only its middle 14x14 pixels are written as output.
__global__ void shared_stencil_kernel(float *in, float *out, int N, int tileX, int tileY)
{
    extern __shared__ float tile[];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int col = blockIdx.x * (tileX - 2) + tx;
    int row = blockIdx.y * (tileY - 2) + ty;

    int index = ty * tileX + tx;

    // Each thread loads one pixel. Missing image pixels become zero.
    tile[index] = (row >= 0 && row < N && col >= 0 && col < N)
        ? in[row * N + col] : 0.0f;

    __syncthreads(); // Wait until the entire tile is ready.

    // Outer threads loaded the halo; interior threads do the math.
    if (tx > 0 && tx < tileX - 1 &&
        ty > 0 && ty < tileY - 1 &&
        row > 0 && row < N - 1 && col > 0 && col < N - 1)
    {
        out[row * N + col] = 0.2f * (
            tile[index] + tile[index - 1] + tile[index + 1] +
            tile[index - tileX] + tile[index + tileX]);
    }
}

// Type 3: improved approach. A 16x16 block computes 16x16 outputs.
// Edge threads also load the extra one-pixel halo into an 18x18 tile.
__global__ void shared_halo_stencil_kernel(float *in, float *out, int N, int tileX, int tileY)
{
    extern __shared__ float tile[];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int col = blockIdx.x * tileX + tx;
    int row = blockIdx.y * tileY + ty;
    int x = tx + 1; // Shared tile has a one-pixel border.
    int y = ty + 1;

    int pitch = tileX + 2;

    // Load the center part of the shared tile.
    tile[y * pitch + x] = (row < N && col < N) ? in[row * N + col] : 0.0f;

    // Threads along each edge load the neighboring halo pixels.
    if (tx == 0)
        tile[y * pitch] = (row < N && col > 0) ? in[row * N + col - 1] : 0.0f;
    if (tx == tileX - 1)
        tile[y * pitch + tileX + 1] = (row < N && col + 1 < N)
            ? in[row * N + col + 1] : 0.0f;
    if (ty == 0)
        tile[x] = (row > 0 && col < N) ? in[(row - 1) * N + col] : 0.0f;
    if (ty == tileY - 1)
        tile[(tileY + 1) * pitch + x] = (row + 1 < N && col < N)
            ? in[(row + 1) * N + col] : 0.0f;

    __syncthreads(); // All pixels are ready before the stencil reads.

    // Image borders stay zero, just like the original basic kernel.
    if (row > 0 && row < N - 1 && col > 0 && col < N - 1)
    {
        int idx = y * pitch + x;

        out[row * N + col] = 0.2f * (
            tile[idx] + tile[idx - 1] + tile[idx + 1] +
            tile[idx - pitch] + tile[idx + pitch]);
    }
}
