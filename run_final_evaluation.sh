#!/usr/bin/env bash
# Final CS 535 evaluation: same GPU, three image sizes, three independent trials.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
ARCH="${ARCH:-sm_86}"
REPEATS="${REPEATS:-200}"
TRIALS="${TRIALS:-3}"
for n in "$REPEATS" "$TRIALS"; do
    if ! [[ "$n" =~ ^[1-9][0-9]*$ ]]; then
        echo "REPEATS and TRIALS must be positive integers." >&2
        exit 2
    fi
done

# Never overwrite results from an earlier evaluation run.
RUN_DIR="${RUN_DIR:-result/final/$(date +%Y%m%d_%H%M%S)}"
if [[ -e "$RUN_DIR" ]]; then
    echo "Output directory already exists: $RUN_DIR" >&2
    exit 2
fi
mkdir -p "$RUN_DIR"

{
    echo "UTC date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "Git commit: $(git rev-parse HEAD 2>/dev/null || echo unknown)"
    echo "Architecture: $ARCH"
    echo "Kernel repetitions per trial: $REPEATS"
    echo "Independent trials: $TRIALS"
    if command -v nvcc >/dev/null 2>&1; then nvcc --version | tail -n 1; fi
    if command -v nvidia-smi >/dev/null 2>&1; then nvidia-smi -L; fi
    echo "Git working tree:"
    git status --short 2>/dev/null || true
} > "$RUN_DIR/environment.txt"

# Run the core correctness suites before collecting timings.
printf '\n=== Final CUDA stencil evaluation ===\n'
printf 'GPU target: %s | Independent trials: %s | Kernel repetitions per trial: %s\n' \
  "$ARCH" "$TRIALS" "$REPEATS"
printf 'Results folder: %s\n\n' "$RUN_DIR"
printf '[Setup] Building the CUDA stencil executable...\n'
make ARCH="$ARCH" stencil
printf '[Correctness 1/2] Checking CPU reference and main CUDA kernels...\n'
make ARCH="$ARCH" test > "$RUN_DIR/basic_correctness.log"
printf '  PASS (full output: %s/basic_correctness.log)\n' "$RUN_DIR"
printf '[Correctness 2/2] Checking shared-memory tile sizes and boundaries...\n'
make ARCH="$ARCH" shared-test > "$RUN_DIR/tile_correctness.log"
printf '  PASS (full output: %s/tile_correctness.log)\n' "$RUN_DIR"

# Real image input, identical hardware/launch procedure for the team comparison.
SIZES=(512 1024 2048)
IMAGES=(data/words.txt data/1024_image.txt data/2048_image.txt)
for index in 0 1 2; do
    read -r width height < "${IMAGES[$index]}"
    if [[ "$width" != "${SIZES[$index]}" || "$height" != "${SIZES[$index]}" ]]; then
        echo "Input dimension mismatch: ${IMAGES[$index]} (expected ${SIZES[$index]}x${SIZES[$index]})" >&2
        exit 1
    fi
done

for ((trial=1; trial<=TRIALS; trial++)); do
    printf '\n=== Evaluation trial %d of %d ===\n' "$trial" "$TRIALS"
    printf '[Part 1/2] Real-image comparison: Blur (reference), Basic, Shared, SharedHalo, Register\n'
    rm -f result/benchmark.csv
    for index in 0 1 2; do
        printf '  Image %d/3: %dx%d (%s), %d kernel repetitions\n' \
          "$((index+1))" "${SIZES[$index]}" "${SIZES[$index]}" \
          "${IMAGES[$index]}" "$REPEATS"
        ./stencil "${SIZES[$index]}" "${IMAGES[$index]}" 0 "$REPEATS" \
          >> "$RUN_DIR/main_trial_${trial}.log"
    done
    cp result/benchmark.csv "$RUN_DIR/main_trial_${trial}.csv"
    printf '  Saved real-image timings: %s/main_trial_%d.csv\n' "$RUN_DIR" "$trial"

    # Separate shared-memory microbenchmark with its own CPU reference data.
    printf '[Part 2/2] Shared-memory optimization: 8 kernels; N=512, 513, 1024, 2048\n'
    printf '  Testing correctness and recording %d-repeat kernel timings...\n' "$REPEATS"
    make -f Makefile.shared-opt ARCH="$ARCH" shared-opt-test \
      REPEATS="$REPEATS" > "$RUN_DIR/opt_trial_${trial}.log"
    cp result/shared_opt_merged_benchmark.csv "$RUN_DIR/opt_trial_${trial}.csv"
    printf '  Saved optimization timings: %s/opt_trial_%d.csv\n' "$RUN_DIR" "$trial"
    printf 'Trial %d/%d complete: both benchmark datasets saved.\n' "$trial" "$TRIALS"
done

printf '\n[Final step] Calculating medians, speedups, and generating report/figures...\n'

# Keep analysis in this same file: no separate Python source is required.
python3 - "$RUN_DIR" <<'PY_SUMMARY'
#!/usr/bin/env python3
"""Summarize independent CUDA trials without mixing different benchmark harnesses."""

import csv
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

SIZES = (512, 1024, 2048)
MAIN = ("Blur", "Basic", "Shared", "SharedHalo", "Register")
OPT = ("Basic", "SharedHalo16", "Shared32x8", "Shared32x16",
       "Cached32x4", "Cached32x8", "Cached32x16", "Coarse32x8")


def read_trials(folder: Path, prefix: str, required: tuple[str, ...],
                time_column: str, check_column: str):
    files = sorted(folder.glob(f"{prefix}_trial_*.csv"))
    if not files:
        raise ValueError(f"No {prefix} trial CSV files in {folder}")
    grouped = defaultdict(list)
    for filename in files:
        observed = set()
        with filename.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                n = int(row["size"])
                kernel = row["kernel"].strip()
                if row[check_column].strip() != "PASS":
                    raise ValueError(f"Failed correctness check: {filename}: {n} {kernel}")
                if n not in SIZES or kernel not in required:
                    continue
                key = (n, kernel)
                if key in observed:
                    raise ValueError(f"Duplicate result for {n} {kernel} in {filename}")
                observed.add(key)
                value = float(row[time_column])
                if not math.isfinite(value) or value <= 0:
                    raise ValueError(f"Nonpositive timing for {n} {kernel} in {filename}")
                grouped[key].append(value)
        missing = {(n, kernel) for n in SIZES for kernel in required} - observed
        if missing:
            raise ValueError(f"Missing results in {filename}: {sorted(missing)}")
    return {key: statistics.median(values) for key, values in grouped.items()}, grouped, len(files)


def main():
    if len(sys.argv) != 2:
        raise SystemExit("Internal summary: this is called by run_final_evaluation.sh")
    folder = Path(sys.argv[1])
    if not folder.is_dir():
        raise SystemExit(f"Not a directory: {folder}")
    main_times, main_raw, main_trials = read_trials(
        folder, "main", MAIN, "average_ms", "matches_CPU")
    opt_times, opt_raw, opt_trials = read_trials(
        folder, "opt", OPT, "median_ms", "correct")
    if main_trials != opt_trials:
        raise ValueError("Main and optimization trial counts differ")

    lines = ["# CUDA stencil — final results", "",
             f"Independent trials: **{main_trials}**. All CSV correctness checks: **PASS**.",
             "Kernel execution times in **ms**, excluding transfers and file I/O.", "",
             "## Primary comparison (real images)", "",
             "| N×N | Basic | Shared | SharedHalo | Register | Fastest stencil |",
             "|---|---:|---:|---:|---:|---|"]
    for n in SIZES:
        names = ("Basic", "Shared", "SharedHalo", "Register")
        values = [main_times[n, k] for k in names]
        fastest = min(names, key=lambda k: main_times[n, k])
        lines.append(f"| {n}×{n} | " + " | ".join(f"{v:.5f}" for v in values)
                     + f" | {fastest} |")

    lines += ["", "## Shared-memory improvement (synthetic input; separate harness)", "",
              "| N×N | Basic | SharedHalo16 | Cached32x4 | Speedup vs Basic | Time reduction vs Halo16 |",
              "|---|---:|---:|---:|---:|---:|"]
    for n in SIZES:
        basic = opt_times[n, "Basic"]
        halo = opt_times[n, "SharedHalo16"]
        cached = opt_times[n, "Cached32x4"]
        lines.append(f"| {n}×{n} | {basic:.5f} | {halo:.5f} | {cached:.5f} | "
                     f"{basic/cached:.3f}× | {(1-cached/halo)*100:.1f}% |")

    lines += ["", "## Run-to-run variability (2048×2048)", "",
              "| Harness / kernel | Minimum (ms) | Median (ms) | Maximum (ms) |",
              "|---|---:|---:|---:|"]
    for name, grouped, kernel in (("Main / Basic", main_raw, "Basic"),
                                  ("Main / Shared", main_raw, "Shared"),
                                  ("Main / SharedHalo", main_raw, "SharedHalo"),
                                  ("Main / Register", main_raw, "Register"),
                                  ("Optimization / Basic", opt_raw, "Basic"),
                                  ("Optimization / Cached32x4", opt_raw, "Cached32x4")):
        values = grouped[2048, kernel]
        lines.append(f"| {name} | {min(values):.5f} | {statistics.median(values):.5f} | "
                     f"{max(values):.5f} |")

    # A machine-readable summary uses the same independently computed medians.
    for prefix, times, keys in (
        ("main", main_times, ("Basic", "Shared", "SharedHalo", "Register")),
        ("optimization", opt_times, ("Basic", "SharedHalo16", "Cached32x4")),
    ):
        with (folder / f"{prefix}_summary.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(("size", "kernel", "median_ms", "speedup_vs_basic"))
            for n in SIZES:
                basic = times[n, "Basic"]
                for kernel in keys:
                    writer.writerow((n, kernel, f"{times[n, kernel]:.6f}",
                                     f"{basic / times[n, kernel]:.4f}"))

    # Two uncluttered presentation charts; report generation does not depend on matplotlib.
    figures = []
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        for label, times, names, filename in (
            ("Main stencil comparison — real images", main_times,
             ("Shared", "SharedHalo", "Register"), "PRIMARY_COMPARISON.png"),
            ("Shared-memory optimization — synthetic input", opt_times,
             ("SharedHalo16", "Cached32x4"), "SHARED_OPTIMIZATION.png"),
        ):
            fig, ax = plt.subplots(figsize=(8.2, 4.7))
            ax.axhline(1.0, linestyle="--", linewidth=1.2, label="Basic GPU = 1.0×")
            for kernel in names:
                ax.plot([str(n) for n in SIZES],
                        [times[n, "Basic"] / times[n, kernel] for n in SIZES],
                        marker="o", linewidth=2, label=kernel)
            ax.set_title(label)
            ax.set_xlabel("Image size (N×N pixels)")
            ax.set_ylabel("Speedup vs Basic GPU (higher is faster)")
            ax.grid(alpha=0.3)
            ax.legend()
            fig.tight_layout()
            fig.savefig(folder / filename, dpi=180)
            plt.close(fig)
            figures.append(filename)
    except ImportError:
        print("matplotlib unavailable: report and CSVs generated without PNG charts.")

    lines += ["", "## Presentation figures", "",
              *(f"- `{name}`" for name in figures),
              "" if figures else "- Install matplotlib (see requirements.txt) to generate charts.",
              "", "## Interpretation and limitations", "",
              "- A speedup below 1.0× means the kernel is slower than the Basic GPU baseline.",
              "- The main comparison covers global-memory, shared-memory, and register-reuse stencils; blur is a separate filter/reference.",
              "- Shared-memory variants are supporting experiments, not additional primary algorithms.",
              "- Main and optimization tables use different inputs and timing harnesses; **do not combine their times into one ranking**.",
              "- Timings measure GPU kernel execution only, not host/device transfers or image file I/O.",
              "- The exact tested tile configurations and boundary sizes are recorded in `tile_correctness.log`.",
              "- CPU speedup varies by size and is recorded in the main launcher log/CSV; do not confuse blur and stencil algorithms.",
              "- Retain raw per-trial CSVs and GPU metadata in this directory for reproducibility.", ""]
    out = folder / "FINAL_RESULTS.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

PY_SUMMARY
echo "Complete: $RUN_DIR/FINAL_RESULTS.md"
echo "Note: The main launcher updates sample output files. Check 'git status'"
echo "and restore only generated tracked outputs you do not wish to keep."
