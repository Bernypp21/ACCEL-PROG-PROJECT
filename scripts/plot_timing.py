"""Plot kernel execution time and time difference vs. Blur baseline per image."""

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


def main():
    parser = argparse.ArgumentParser(
        description="Plot execution time and time difference for each kernel across images."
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

    fig, (ax_time, ax_diff) = plt.subplots(2, 1, figsize=(13, 9), sharex=True)

    # Top panel: raw average execution time (ms) per kernel per image.
    width = 0.8 / max(1, len(present_kernels))
    for i, kernel in enumerate(present_kernels):
        offset = (i - (len(present_kernels) - 1) / 2.0) * width
        vals = [
            records[(img, sz, kernel)]["average_ms"]
            if (img, sz, kernel) in records
            else np.nan
            for sz, img in images
        ]
        bars = ax_time.bar(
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
                ax_time.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height(),
                    f"{val:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    rotation=45,
                )

    ax_time.set_ylabel("Average Time (ms)", fontsize=11)
    ax_time.set_title("Average GPU Kernel Execution Time by Image", fontsize=13, fontweight="bold")
    ax_time.grid(axis="y", linestyle="--", alpha=0.4)
    ax_time.legend(loc="upper left", ncol=len(present_kernels), fontsize=9)
    ax_time.margins(y=0.18)

    # Bottom panel: time difference compared to Blur baseline (Blur ms - Kernel ms).
    stencil_kernels = [k for k in present_kernels if k != "Blur"]
    diff_width = 0.8 / max(1, len(stencil_kernels))
    for i, kernel in enumerate(stencil_kernels):
        offset = (i - (len(stencil_kernels) - 1) / 2.0) * diff_width
        diffs = []
        for sz, img in images:
            if (img, sz, "Blur") in records and (img, sz, kernel) in records:
                blur_ms = records[(img, sz, "Blur")]["average_ms"]
                kern_ms = records[(img, sz, kernel)]["average_ms"]
                diffs.append(blur_ms - kern_ms)
            else:
                diffs.append(np.nan)

        bars = ax_diff.bar(
            x + offset,
            diffs,
            width=diff_width * 0.92,
            label=KERNEL_TITLES[kernel],
            color=KERNEL_COLORS[kernel],
            edgecolor="white",
            linewidth=0.5,
        )
        for bar, val in zip(bars, diffs):
            if np.isfinite(val):
                va = "bottom" if val >= 0 else "top"
                ax_diff.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height(),
                    f"{val:+.3f}",
                    ha="center",
                    va=va,
                    fontsize=7,
                    rotation=45,
                )

    ax_diff.axhline(0.0, color="#222222", linewidth=1.0, linestyle="--")
    ax_diff.set_xticks(x)
    ax_diff.set_xticklabels(x_labels, fontsize=10)
    ax_diff.set_ylabel("Time Saved vs. Blur (ms)", fontsize=11)
    ax_diff.set_title(
        "Time Difference vs. Blur Baseline (Positive = Faster than Blur Baseline)",
        fontsize=13,
        fontweight="bold",
    )
    ax_diff.grid(axis="y", linestyle="--", alpha=0.4)
    ax_diff.legend(loc="upper left", ncol=max(1, len(stencil_kernels)), fontsize=9)
    ax_diff.margins(y=0.22)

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
