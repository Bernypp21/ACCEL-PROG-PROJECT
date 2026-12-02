#include "stencils.cuh"

// Type 5: naive loop-based 5-point cross (+) stencil baseline using float precision.
__global__ void blurKernel(float *in, float *out, int N)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (col >= 1 && col < N - 1 && row >= 1 && row < N - 1) {
        float pixVal = 0.0f;

        // Average the 5-point cross (+) neighbors while preserving the nested loop structure.
        for (int blurRow = -BLUR_SIZE; blurRow <= BLUR_SIZE; ++blurRow) {
            for (int blurCol = -BLUR_SIZE; blurCol <= BLUR_SIZE; ++blurCol) {
                if (blurRow == 0 || blurCol == 0) {
                    pixVal += in[(row + blurRow) * N + (col + blurCol)];
                }
            }
        }

        // Write out new pixel value.
        out[row * N + col] = 0.2f * pixVal;
    }
}
