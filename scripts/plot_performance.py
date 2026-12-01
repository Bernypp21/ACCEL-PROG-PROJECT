"""Plot kernel performance metrics (speedups and throughput) across test images."""

import argparse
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


def plot_grouped_metric(ax, images, records, kernels, metric_fn, title, ylabel, baseline=None):
    """Draw a grouped bar chart for a derived per-(image, kernel) metric."""
    x = np.arange(len(images))
    width = 0.8 / max(1, len(kernels))

    for i, kernel in enumerate(kernels):
        offset = (i - (len(kernels) - 1) / 2.0) * width
        vals = [
            metric_fn(records[(img, sz, kernel)], sz)
            if (img, sz, kernel) in records
            else np.nan
            for sz, img in images
        ]
        bars = ax.bar(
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
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height(),
                    f"{val:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                    rotation=45,
                )

    if baseline is not None:
        ax.axhline(baseline, color="#222222", linewidth=1.0, linestyle="--", label=f"{baseline:.1f}x baseline")

    ax.set_xticks(x)
    ax.set_xticklabels([format_image_label(img, sz) for sz, img in images], fontsize=8.5)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_ylabel(ylabel, fontsize=10)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.margins(y=0.18)


def main():
    parser = argparse.ArgumentParser(
        description="Plot speedup and throughput performance of each kernel across test data."
    )
    parser.add_argument("--csv", help="Path to benchmark.csv (default: result/benchmark.csv)")
    parser.add_argument(
        "--output",
        default=str(FIGURES_DIR / "kernel_performance.png"),
        help="Output figure path (default: figures/kernel_performance.png)",
    )
    parser.add_argument("--show", action="store_true", help="Display the figure window.")
    args = parser.parse_args()

    plt = get_plt(show=args.show)
    images, records = load_benchmark_csv(args.csv)
    present_kernels = [
        k for k in KERNEL_ORDER if any((img, sz, k) in records for sz, img in images)
    ]
    stencil_kernels = [k for k in present_kernels if k != "Blur"]

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # 1. Speedup vs. Blur baseline.
    plot_grouped_metric(
        axes[0, 0],
        images,
        records,
        stencil_kernels if stencil_kernels else present_kernels,
        lambda r, _sz: r["speedup_vs_blur"],
        "Speedup vs. Blur Baseline",
        "Speedup (x)",
        baseline=1.0,
    )

    # 2. Speedup vs. Basic stencil kernel.
    plot_grouped_metric(
        axes[0, 1],
        images,
        records,
        stencil_kernels if stencil_kernels else present_kernels,
        lambda r, _sz: r["speedup_vs_basic"],
        "Speedup vs. Basic Stencil GPU Kernel",
        "Speedup (x)",
        baseline=1.0,
    )

    # 3. Effective pixel throughput (MPixels/s) for all kernels.
    plot_grouped_metric(
        axes[1, 0],
        images,
        records,
        present_kernels,
        lambda r, sz: (sz * sz) / (r["average_ms"] * 1000.0) if r["average_ms"] > 0 else np.nan,
        "Effective Pixel Throughput",
        "MPixels / sec",
    )

    # 4. Speedup vs. CPU baseline.
    plot_grouped_metric(
        axes[1, 1],
        images,
        records,
        present_kernels,
        lambda r, _sz: r["speedup_vs_CPU"],
        "Speedup vs. CPU Baseline",
        "Speedup (x)",
    )

    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=len(present_kernels),
        fontsize=10,
    )
    fig.suptitle("CUDA Kernel Performance Across Test Images", fontsize=15, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.92])

    out_fig = Path(args.output)
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, dpi=200)
    print(f"Saved performance figure to {out_fig}")

    if args.show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
