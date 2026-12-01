#!/usr/bin/env bash
set -euo pipefail

# Run the CUDA stencil benchmark across every data/*.txt image and all kernels.
# Usage: ARCH=sm_86 REPEATS=100 ./run_benchmarks.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

ARCH="${ARCH:-sm_86}"
REPEATS="${REPEATS:-100}"

KERNEL_DIRS=(
    "blur_kernel"
    "basic_stencil"
    "shared_stencil"
    "shared_halo_stencil"
    "register_stencil"
)

echo "Building stencil binary (ARCH=$ARCH)..."
make ARCH="$ARCH"

mkdir -p result
rm -f result/benchmark.csv

shopt -s nullglob
IMAGES=(data/*.txt)
shopt -u nullglob

if [ "${#IMAGES[@]}" -eq 0 ]; then
    echo "No .txt image files found in data/." >&2
    exit 1
fi

for img in "${IMAGES[@]}"; do
    read -r width height < "$img"
    if [ "$width" != "$height" ]; then
        echo "Skipping $img (non-square dimensions ${width}x${height})."
        continue
    fi

    stem="$(basename "$img" .txt)"
    echo "============================================================"
    echo "Running all kernels (Blur baseline + 4 stencils) on $img (${width}x${height}, repeats=$REPEATS)"
    echo "============================================================"

    # type=0 runs Blur (5), Basic (1), Shared (2), SharedHalo (3), and Register (4),
    # verifies each kernel, writes result/<kernel>/stencil_output.txt, and appends result/benchmark.csv.
    ./stencil "$width" "$img" 0 "$REPEATS"

    # Archive per-image outputs so plot_images.py can inspect any tested image.
    for dir in "${KERNEL_DIRS[@]}"; do
        if [ -f "result/$dir/stencil_output.txt" ]; then
            cp "result/$dir/stencil_output.txt" "result/$dir/${stem}_output.txt"
        fi
    done
done

echo "All image benchmarks completed. Results saved to result/benchmark.csv."
echo "Generate plots with:"
echo "  python3 scripts/plot_images.py"
echo "  python3 scripts/plot_timing.py"
echo "  python3 scripts/plot_performance.py"
