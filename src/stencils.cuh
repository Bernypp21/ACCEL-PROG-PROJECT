#ifndef STENCILS_CUH
#define STENCILS_CUH

#include <cuda_runtime.h>

#define IN_TILE_DIM 16
#define OUT_TILE_DIM (IN_TILE_DIM - 2)

// 1 = basic, 2 = shared tile, 3 = shared halo, 4 = register reuse.
__global__ void parallel_stencil_kernel(float *in, float *out, int N);
__global__ void shared_stencil_kernel(float *in, float *out, int N);
__global__ void shared_halo_stencil_kernel(float *in, float *out, int N);
__global__ void register_stencil_kernel(float *in, float *out, int N);

#endif
