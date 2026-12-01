"""Shared paths, kernel metadata, and data loaders for plotting scripts."""

import csv
from pathlib import Path

import matplotlib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULT_DIR = PROJECT_ROOT / "result"
FIGURES_DIR = PROJECT_ROOT / "figures"

KERNEL_ORDER = ["Blur", "Basic", "Shared", "SharedHalo", "Register"]

KERNEL_TITLES = {
    "Blur": "Blur Baseline",
    "Basic": "Basic Stencil",
    "Shared": "Shared Stencil",
    "SharedHalo": "Shared Halo Stencil",
    "Register": "Register Reuse Stencil",
}

KERNEL_DIRS = {
    "Blur": "blur_kernel",
    "Basic": "basic_stencil",
    "Shared": "shared_stencil",
    "SharedHalo": "shared_halo_stencil",
    "Register": "register_stencil",
}

KERNEL_COLORS = {
    "Blur": "#5c6b73",
    "Basic": "#2b6cb0",
    "Shared": "#2f855a",
    "SharedHalo": "#d97706",
    "Register": "#c53030",
}


def get_plt(show=False):
    """Import pyplot with a headless backend unless interactive display is requested."""
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def load_text_image(path):
    """Load an image text file (header: width height, followed by pixel values)."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        header = f.readline().split()
        if len(header) != 2:
            raise ValueError(f"Invalid header in {path}: expected 'width height'")
        width, height = int(header[0]), int(header[1])
        pixels = np.loadtxt(f, dtype=np.float32)

    if pixels.size != width * height:
        raise ValueError(
            f"Pixel count mismatch in {path}: expected {width * height}, got {pixels.size}"
        )
    return pixels.reshape((height, width))


def format_image_label(image_path, size):
    """Build a short readable x-axis label such as 'words (512x512)'."""
    stem = Path(image_path).stem
    return f"{stem}\n({size}x{size})"


def load_benchmark_csv(csv_path=None):
    """Load benchmark results from CSV, keeping the latest entry per (image, kernel)."""
    csv_path = Path(csv_path) if csv_path else RESULT_DIR / "benchmark.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Benchmark CSV not found at {csv_path}. "
            "Run ./run_benchmarks.sh or ./stencil <N> <image.txt> 0 <repeats> first."
        )

    latest = {}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            image = row["image"].strip()
            size = int(row["size"])
            kernel = row["kernel"].strip()
            latest[(image, size, kernel)] = {
                "image": image,
                "size": size,
                "kernel": kernel,
                "average_ms": float(row["average_ms"]),
                "speedup_vs_CPU": float(row["speedup_vs_CPU"]),
                "speedup_vs_blur": float(row["speedup_vs_blur"]),
                "speedup_vs_basic": float(row["speedup_vs_basic"]),
                "matches_CPU": row["matches_CPU"].strip(),
            }

    if not latest:
        raise ValueError(f"Benchmark CSV at {csv_path} is empty.")

    images = sorted({(r["size"], r["image"]) for r in latest.values()})
    return images, latest
