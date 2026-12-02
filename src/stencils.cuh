#ifndef STENCILS_CUH
#define STENCILS_CUH

#include <cuda_runtime.h>

#define IN_TILE_DIM 16
#define OUT_TILE_DIM (IN_TILE_DIM - 2)
#define BLUR_SIZE 1

// 1 = basic, 2 = shared tile, 3 = shared halo, 4 = register reuse, 5 = blur baseline.
__global__ void parallel_stencil_kernel(float *in, float *out, int N, int tileX, int tileY);
__global__ void shared_stencil_kernel(float *in, float *out, int N, int tileX, int tileY);
__global__ void shared_halo_stencil_kernel(float *in, float *out, int N, int tileX, int tileY);
__global__ void register_stencil_kernel(float *in, float *out, int N, int tileX, int tileY);
__global__ void blurKernel(unsigned char *in, unsigned char *out, int w, int h);

#endif
