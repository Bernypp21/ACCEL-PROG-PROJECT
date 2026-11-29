# CUDA stencil image-processing project

This is the full project, combining the original source/data files with the latest
shared-memory implementation and an independent GPU test. The original basic
kernel and Python image-conversion utilities are unchanged.

## Code layout

- `src/basic_stencil.cu`: original five-point GPU stencil, using global memory.
- `src/shared_stencil.cu`: **your portion**: type 2 (16x16 input/14x14 output)
  and type 3 (16x16 output with an 18x18 shared-memory halo).
- `tests/test_shared.cu`: **your portion**: tests basic, shared, and halo kernels
  on multiple sizes; prints correctness checks and CUDA event timings.
- `src/register_stencil.cu`: prior type 4 register-kernel example, separate from
  your shared-memory work.
- `src/main.cu`, `src/stencils.cuh`: integration and kernel declarations.
- `src/image_to_text.py`, `src/text_to_image.py`: original image utilities.
- `data/`: original grayscale images and pixel-value text inputs.
- `result/basic_stencil/`: sample output from original upload, not new results.
- `Makefile`: CUDA compilation and test commands.

## Build on Linux with an NVIDIA CUDA toolkit

Verify the available CUDA compiler and architecture with `nvcc --version`
and `nvidia-smi`. For an RTX A2000 (`sm_86`), from this project root:

    make ARCH=sm_86
    make shared-test ARCH=sm_86
    make test ARCH=sm_86
    make benchmark ARCH=sm_86 REPEATS=100

`make shared-test` only compiles/runs the basic kernel and both shared kernels,
without compiling the register kernel or altering the team's main executable.

Manual use:

    ./stencil 512 data/words.txt 2 100    # shared input tile
    ./stencil 512 data/words.txt 3 100    # shared tile + halo
    ./stencil 512 data/words.txt 0 100    # all four kernels

`make benchmark` writes `result/benchmark.csv`. CUDA GPU timings cannot be
verified outside a CUDA-enabled system; no speedup is claimed in advance.

## How shared-memory kernels work

1. Each thread loads a pixel into a shared tile.
2. `__syncthreads()` waits for block-wide loading to finish.
3. Output threads average center, left, right, top, and bottom values.
4. Type 2 uses the tile border as halo; type 3 explicitly loads four halo sides.
5. Image border output remains zero, matching the original basic kernel.

The `tests/test_shared.cu` test uses synthetic images, so it requires no data file.
The original sample images are kept for a full-project benchmark.
