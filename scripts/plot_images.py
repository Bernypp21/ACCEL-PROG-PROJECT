"""Plot the original image alongside the output of each CUDA kernel."""

import argparse
from pathlib import Path

from common import (
    DATA_DIR,
    FIGURES_DIR,
    KERNEL_DIRS,
    KERNEL_ORDER,
    KERNEL_TITLES,
    RESULT_DIR,
    get_plt,
    load_benchmark_csv,
    load_text_image,
)


def resolve_original_image(explicit_image):
    """Choose the original input image to compare against result outputs."""
    if explicit_image:
        path = Path(explicit_image)
        if not path.is_absolute():
            path = DATA_DIR.parent / path
        if not path.exists():
            raise FileNotFoundError(f"Input image not found: {path}")
        return path

    # Prefer the most recent image recorded in result/benchmark.csv if available.
    csv_path = RESULT_DIR / "benchmark.csv"
    if csv_path.exists():
        try:
            images, _ = load_benchmark_csv(csv_path)
            if images:
                candidate = DATA_DIR.parent / images[-1][1]
                if candidate.exists():
                    return candidate
        except (ValueError, KeyError):
            pass

    # Otherwise match dimensions of any existing kernel output file.
    for kernel in KERNEL_ORDER:
        out_path = RESULT_DIR / KERNEL_DIRS[kernel] / "stencil_output.txt"
        if out_path.exists():
            with out_path.open("r", encoding="utf-8") as f:
                w, h = map(int, f.readline().split())
            preferred = DATA_DIR / "words.txt"
            if w == 512 and h == 512 and preferred.exists():
                return preferred
            for txt in sorted(DATA_DIR.glob("*.txt")):
                with txt.open("r", encoding="utf-8") as df:
                    dw, dh = map(int, df.readline().split())
                if (dw, dh) == (w, h):
                    return txt

    default = DATA_DIR / "words.txt"
    if default.exists():
        return default
    raise FileNotFoundError("No input .txt images found in data/.")


def find_kernel_output(kernel, image_stem):
    """Find per-image archived output first, then fall back to stencil_output.txt."""
    kernel_dir = RESULT_DIR / KERNEL_DIRS[kernel]
    per_image = kernel_dir / f"{image_stem}_output.txt"
    if per_image.exists():
        return per_image
    latest = kernel_dir / "stencil_output.txt"
    if latest.exists():
        return latest
    return None


def main():
    parser = argparse.ArgumentParser(
        description="Plot the original image vs. each blur/stencil kernel output."
    )
    parser.add_argument(
        "--image",
        help="Path to input .txt image (default: inferred from results or data/words.txt)",
    )
    parser.add_argument(
        "--output",
        default=str(FIGURES_DIR / "original_vs_kernels.png"),
        help="Output figure path (default: figures/original_vs_kernels.png)",
    )
    parser.add_argument("--show", action="store_true", help="Display the figure window.")
    args = parser.parse_args()

    plt = get_plt(show=args.show)
    orig_path = resolve_original_image(args.image)
    orig_img = load_text_image(orig_path)
    orig_shape = orig_img.shape
    stem = orig_path.stem

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes_flat = axes.ravel()

    # Panel 0: Original input image.
    ax0 = axes_flat[0]
    ax0.imshow(orig_img, cmap="gray", vmin=0, vmax=255)
    ax0.set_title(f"Original Image ({stem}, {orig_shape[1]}x{orig_shape[0]})", fontsize=12, fontweight="bold")
    ax0.axis("off")

    # Panels 1..5: Blur Baseline, Basic, Shared, Shared Halo, Register Reuse.
    for idx, kernel in enumerate(KERNEL_ORDER, start=1):
        ax = axes_flat[idx]
        title = KERNEL_TITLES[kernel]
        out_path = find_kernel_output(kernel, stem)

        if out_path is None:
            ax.text(
                0.5,
                0.5,
                f"Output not found:\nresult/{KERNEL_DIRS[kernel]}/",
                ha="center",
                va="center",
                fontsize=10,
                color="#555555",
                transform=ax.transAxes,
            )
            ax.set_title(title, fontsize=12, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])
            continue

        img = load_text_image(out_path)
        if img.shape != orig_shape:
            ax.text(
                0.5,
                0.5,
                f"Size mismatch\n({img.shape[1]}x{img.shape[0]} vs {orig_shape[1]}x{orig_shape[0]})",
                ha="center",
                va="center",
                fontsize=10,
                color="#b91c1c",
                transform=ax.transAxes,
            )
            ax.set_title(title, fontsize=12, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])
            continue

        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.axis("off")

    fig.suptitle(
        f"Original Image vs. Blur Baseline & Stencil Kernels ({orig_path.name})",
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    out_fig = Path(args.output)
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, dpi=200)
    print(f"Saved image comparison figure to {out_fig}")

    if args.show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
