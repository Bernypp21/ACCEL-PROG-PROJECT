"""Plot memory transportation efficiency (effective bandwidth and % of peak DRAM BW)."""

import argparse
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from common import (
    FIGURES_DIR,
    KERNEL_COLORS,
    KERNEL_ORDER,
    KERNEL_TITLES,
    get_plt,
    load_benchmark_csv,
)

# NVIDIA RTX A2000 hardware reference constants (verified via CUDA device attributes).
GPU_NAME = "NVIDIA RTX A2000"
GPU_L2_CACHE_BYTES = 3 * 1024 * 1024  # 3.0 MiB (3,145,728 bytes)
GPU_PEAK_BANDWIDTH_GBPS = 288.048  # 6001 MHz * 2 * (192-bit / 8)
L2_CROSSOVER_N = math.sqrt(GPU_L2_CACHE_BYTES / (2.0 * 4.0))

KERNEL_MARKERS = {
    "Blur": "s",
    "Basic": "o",
    "Shared": "^",
    "SharedHalo": "D",
    "Register": "v",
}


def aggregate_by_size(records):
    """Aggregate benchmark times by grid dimension N across datasets."""
    grouped = defaultdict(lambda: defaultdict(list))
    for (_img, size, kernel), rec in records.items():
        grouped[size][kernel].append(rec["average_ms"])

    sizes = sorted(grouped.keys())
    mean_ms = {
        sz: {k: float(np.mean(vals)) for k, vals in grouped[sz].items()}
        for sz in sizes
    }
    return sizes, mean_ms


def effective_bandwidth_gbps(size, avg_ms):
    """Compute effective memory bandwidth (GB/s) for 1 float read + 1 float write per pixel."""
    total_bytes = 2.0 * (size * size) * 4.0
    return total_bytes / ((avg_ms * 1e-3) * 1e9)


def main():
    parser = argparse.ArgumentParser(
        description="Plot memory transportation efficiency across all five CUDA kernels."
    )
    parser.add_argument("--csv", help="Path to benchmark.csv (default: result/benchmark.csv)")
    parser.add_argument(
        "--output",
        default=str(FIGURES_DIR / "memory_transportation_efficiency.png"),
        help="Output figure path (default: figures/memory_transportation_efficiency.png)",
    )
    parser.add_argument("--show", action="store_true", help="Display the figure window.")
    args = parser.parse_args()

    plt = get_plt(show=args.show)
    _images, records = load_benchmark_csv(args.csv)
    sizes, mean_ms = aggregate_by_size(records)
    present_kernels = [k for k in KERNEL_ORDER if all(k in mean_ms[s] for s in sizes)]

    fig, (ax_bw, ax_eff) = plt.subplots(1, 2, figsize=(15.5, 6.6))

    # Panel A: Effective memory bandwidth (GB/s) vs. grid resolution.
    for kernel in present_kernels:
        bws = [effective_bandwidth_gbps(s, mean_ms[s][kernel]) for s in sizes]
        ax_bw.plot(
            sizes,
            bws,
            color=KERNEL_COLORS[kernel],
            marker=KERNEL_MARKERS[kernel],
            linewidth=2.1,
            markersize=6.5,
            label=KERNEL_TITLES[kernel],
        )

    ax_bw.axhline(
        GPU_PEAK_BANDWIDTH_GBPS,
        color="#b91c1c",
        linestyle="--",
        linewidth=1.5,
        label=f"Peak Theoretical DRAM BW ({GPU_PEAK_BANDWIDTH_GBPS:.0f} GB/s)",
    )
    ax_bw.axvline(
        L2_CROSSOVER_N,
        color="#6b21a8",
        linestyle="--",
        linewidth=1.5,
        label=f"L2 Cache Limit (~3.0 MB, N~{int(round(L2_CROSSOVER_N))})",
    )
    ax_bw.set_xscale("log", base=2)
    ax_bw.set_xticks(sizes)
    ax_bw.set_xticklabels([f"{s}x{s}" for s in sizes], fontsize=9)
    ax_bw.xaxis.set_minor_formatter(lambda *_args: "")
    ax_bw.set_title("Panel A: Effective Memory Bandwidth (2 x N^2 x 4 B)", fontsize=12, fontweight="bold")
    ax_bw.set_xlabel("Grid Resolution (N x N)", fontsize=10.5)
    ax_bw.set_ylabel("Effective Bandwidth (GB/s)", fontsize=10.5)
    ax_bw.set_ylim(0, GPU_PEAK_BANDWIDTH_GBPS * 1.18)
    ax_bw.grid(True, linestyle="--", alpha=0.35)
    ax_bw.legend(loc="lower right", fontsize=8.5, framealpha=0.92)

    # Panel B: Memory transportation efficiency (% of peak theoretical 288 GB/s DRAM bandwidth).
    x = np.arange(len(sizes))
    width = 0.82 / max(1, len(present_kernels))
    for i, kernel in enumerate(present_kernels):
        offset = (i - (len(present_kernels) - 1) / 2.0) * width
        eff_pct = [
            100.0 * effective_bandwidth_gbps(s, mean_ms[s][kernel]) / GPU_PEAK_BANDWIDTH_GBPS
            for s in sizes
        ]
        bars = ax_eff.bar(
            x + offset,
            eff_pct,
            width=width * 0.92,
            color=KERNEL_COLORS[kernel],
            edgecolor="white",
            linewidth=0.5,
            label=KERNEL_TITLES[kernel],
        )
        for bar, val in zip(bars, eff_pct):
            ax_eff.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 1.2,
                f"{val:.0f}%",
                ha="center",
                va="bottom",
                fontsize=6.8,
                rotation=60,
            )

    ax_eff.axhline(100.0, color="#b91c1c", linestyle="--", linewidth=1.3, label="100% Peak DRAM BW")
    boundary_idx = sum(1 for s in sizes if s <= L2_CROSSOVER_N) - 0.5
    if 0 <= boundary_idx < len(sizes) - 0.5:
        ax_eff.axvline(boundary_idx, color="#6b21a8", linestyle="--", linewidth=1.5)
        ax_eff.text(
            boundary_idx - 0.08,
            121.0,
            "L2-Resident",
            ha="right",
            va="top",
            fontsize=9,
            fontweight="bold",
            color="#6b21a8",
        )
        ax_eff.text(
            boundary_idx + 0.08,
            121.0,
            "DRAM-Bound",
            ha="left",
            va="top",
            fontsize=9,
            fontweight="bold",
            color="#6b21a8",
        )

    ax_eff.set_xticks(x)
    ax_eff.set_xticklabels([f"{s}x{s}" for s in sizes], fontsize=9)
    ax_eff.set_title(
        f"Panel B: Memory Transportation Efficiency (% of {GPU_PEAK_BANDWIDTH_GBPS:.0f} GB/s Peak)",
        fontsize=12,
        fontweight="bold",
    )
    ax_eff.set_xlabel("Grid Resolution (N x N)", fontsize=10.5)
    ax_eff.set_ylabel("Bandwidth Efficiency (%)", fontsize=10.5)
    ax_eff.set_ylim(0, 126)
    ax_eff.grid(axis="y", linestyle="--", alpha=0.35)
    ax_eff.legend(loc="upper right", ncol=2, fontsize=8, framealpha=0.92)

    fig.suptitle(
        f"Memory Transportation Efficiency Across All Five Kernels ({GPU_NAME})",
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_fig = Path(args.output)
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, dpi=200)
    print(f"Saved memory transportation efficiency figure to {out_fig}")

    if args.show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
