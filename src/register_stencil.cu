#include "stencils.cuh"

// Type 4: each thread computes two pixels in the same column.
// The second pixel reuses values already held in registers.
__global__ void register_stencil_kernel(float *in, float *out, int N, int tileX, int tileY)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = 2 * (blockIdx.y * blockDim.y + threadIdx.y) + 1;

    // The outer image border stays zero.
    if (col <= 0 || col >= N - 1 || row >= N - 1)
        return;

    int p = row * N + col;
    float above = in[p - N];
    float center = in[p];
    float below = in[p + N];

    out[p] = 0.2f * (center + in[p - 1] + in[p + 1] + above + below);

    // Reuse center and below when calculating the next row.
    if (row + 1 < N - 1)
        out[p + N] = 0.2f * (below + in[p + N - 1] + in[p + N + 1]
                              + center + in[p + 2 * N]);
}
