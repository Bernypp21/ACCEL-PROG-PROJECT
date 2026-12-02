"""Plot execution time comparison across all five CUDA kernels and test images."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from common import (
    FIGURES_DIR,
    KERNEL_COLORS,
    KERNEL_ORDER,
    KERNEL_TITLES,
    format_image_label,
    get_plt,
    load_benchmark_csv,
)

KERNEL_MARKERS = {
    "Blur": "s",
    "Basic": "o",
    "Shared": "^",
    "SharedHalo": "D",
    "Register": "v",
}

# RTX A2000 L2 cache crossover grid size where 2 * N^2 * 4 bytes = 3.0 MiB.
L2_CROSSOVER_N = np.sqrt((3 * 1024 * 1024) / 8.0)


def format_time_label(ms):
    """Format kernel duration concisely in microseconds (<0.1 ms) or milliseconds."""
    if ms < 0.1:
        return f"{ms * 1000.0:.1f}us"
    return f"{ms:.3f}ms"


def main():
    parser = argparse.ArgumentParser(
        description="Plot execution time comparison across all five CUDA kernels."
    )
    parser.add_argument("--csv", help="Path to benchmark.csv (default: result/benchmark.csv)")
    parser.add_argument(
        "--output",
        default=str(FIGURES_DIR / "kernel_timing_comparison.png"),
        help="Output figure path (default: figures/kernel_timing_comparison.png)",
    )
    parser.add_argument("--show", action="store_true", help="Display the figure window.")
    args = parser.parse_args()

    plt = get_plt(show=args.show)
    images, records = load_benchmark_csv(args.csv)
    present_kernels = [
        k for k in KERNEL_ORDER if any((img, sz, k) in records for sz, img in images)
    ]
    if not present_kernels:
        raise ValueError("No recognized kernel entries found in benchmark CSV.")

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    x = np.arange(len(images))
    x_labels = [format_image_label(img, sz) for sz, img in images]

    fig, (ax_bars, ax_scale) = plt.subplots(2, 1, figsize=(14.5, 10.5))

    # Top panel: grouped bar chart on a log y-axis so small and large images are both legible.
    width = 0.82 / max(1, len(present_kernels))
    for i, kernel in enumerate(present_kernels):
        offset = (i - (len(present_kernels) - 1) / 2.0) * width
        vals = [
            records[(img, sz, kernel)]["average_ms"]
            if (img, sz, kernel) in records
            else np.nan
            for sz, img in images
        ]
        bars = ax_bars.bar(
            x + offset,
            vals,
            width=width * 0.92,
            label=KERNEL_TITLES[kernel],
            color=KERNEL_COLORS[kernel],
            edgecolor="white",
            linewidth=0.5,
        )
        for bar, val in zip(bars, vals):
            if np.isfinite(val):
                ax_bars.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() * 1.10,
                    format_time_label(val),
                    ha="center",
                    va="bottom",
                    fontsize=6.8,
                    rotation=60,
                )

    ax_bars.set_yscale("log")
    ax_bars.set_xticks(x)
    ax_bars.set_xticklabels(x_labels, fontsize=9.5)
    ax_bars.set_ylabel("Average Kernel Time (ms, log scale)", fontsize=11)
    ax_bars.set_title(
        "Execution Time Across All Five CUDA Kernels by Test Image (Lower = Faster)",
        fontsize=13,
        fontweight="bold",
    )
    ax_bars.grid(axis="y", which="both", linestyle="--", alpha=0.35)
    ax_bars.set_ylim(0.002, 15.0)
    ax_bars.legend(loc="upper left", ncol=len(present_kernels), fontsize=9)

    # Bottom panel: mean execution time scaling across grid dimensions N.
    grouped = defaultdict(lambda: defaultdict(list))
    for (_img, size, kernel), rec in records.items():
        grouped[size][kernel].append(rec["average_ms"])
    sizes = sorted(grouped.keys())

    for kernel in present_kernels:
        ys = [float(np.mean(grouped[s][kernel])) for s in sizes]
        ax_scale.plot(
            sizes,
            ys,
            color=KERNEL_COLORS[kernel],
            marker=KERNEL_MARKERS[kernel],
            linewidth=2.1,
            markersize=6.5,
            label=KERNEL_TITLES[kernel],
        )

    ax_scale.axvline(
        L2_CROSSOVER_N,
        color="#6b21a8",
        linestyle="--",
        linewidth=1.5,
        label=f"RTX A2000 L2 Cache Limit (~3.0 MB, N~{int(round(L2_CROSSOVER_N))})",
    )
    ax_scale.set_xscale("log", base=2)
    ax_scale.set_yscale("log")
    ax_scale.set_xticks(sizes)
    ax_scale.set_xticklabels([f"{s}x{s}" for s in sizes], fontsize=9.5)
    ax_scale.xaxis.set_minor_formatter(lambda *_args: "")
    ax_scale.set_xlabel("Grid Resolution (N x N float pixels)", fontsize=11)
    ax_scale.set_ylabel("Average Kernel Time (ms, log scale)", fontsize=11)
    ax_scale.set_title(
        "Kernel Execution Time Scaling Across Grid Sizes (Log-Log)",
        fontsize=13,
        fontweight="bold",
    )
    ax_scale.grid(True, which="both", linestyle="--", alpha=0.35)
    ax_scale.legend(loc="upper left", fontsize=9)

    plt.tight_layout()
    out_fig = Path(args.output)
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, dpi=200)
    print(f"Saved timing comparison figure to {out_fig}")

    if args.show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
