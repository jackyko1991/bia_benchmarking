"""
Generate benchmark figures from collected CSVs.

Each subplot is 4×4 inches. Figures:
  figures/batch_scaling_{hardware}.png    – throughput & memory vs batch size
  figures/gpu_scaling_{hardware}.png      – throughput & scaling efficiency vs GPU count
  figures/comparison_all.png             – GH200 vs A100 side-by-side

Run:
    python analysis/plot_results.py [--results-dir results] [--figures-dir figures]
"""

import argparse
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

SUBPLOT_SIZE = 4   # inches per subplot axis
MODELS = ["cellpose", "stardist", "noise2void", "plantseg"]
HARDWARE_ORDER = ["gh200", "a100_80gb", "a100_40gb"]

HARDWARE_LABELS = {
    "gh200":     "GH200 (144 GB HBM3e)",
    "a100_80gb": "A100 (80 GB)",
    "a100_40gb": "A100 (40 GB)",
}
HARDWARE_COLORS = {
    "gh200":     "#2ecc71",
    "a100_80gb": "#3498db",
    "a100_40gb": "#e67e22",
}
MODEL_LABELS = {
    "cellpose":   "Cellpose",
    "stardist":   "StarDist",
    "noise2void": "Noise2Void",
    "plantseg":   "PlantSeg (3D)",
}


# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────

def load_all_csvs(results_dir: Path) -> pd.DataFrame:
    frames = []
    for csv_path in results_dir.rglob("*.csv"):
        try:
            df = pd.read_csv(csv_path)
            frames.append(df)
        except Exception as e:
            log.warning(f"Could not read {csv_path}: {e}")
    if not frames:
        log.warning("No CSV files found.")
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


# ─────────────────────────────────────────────────────────────────────────────
# Batch-size scaling figure
# ─────────────────────────────────────────────────────────────────────────────

def plot_batch_scaling(df: pd.DataFrame, figures_dir: Path, hardware: str) -> None:
    sub = df[(df["hardware"] == hardware) & (df["status"] == "ok") & (df["n_gpus"] == 1)]
    if sub.empty:
        log.warning(f"No batch-scaling data for {hardware}")
        return

    n_models = len(MODELS)
    ncols = 2
    nrows = (n_models + 1) // ncols

    # Two metric panels: throughput and memory
    for metric, ylabel, fname_suffix in [
        ("throughput_img_per_sec", "Throughput (img/s)", "throughput"),
        ("peak_gpu_mem_gb",        "Peak GPU Memory (GB)", "memory"),
    ]:
        fig, axes = plt.subplots(nrows, ncols,
                                 figsize=(ncols * SUBPLOT_SIZE, nrows * SUBPLOT_SIZE))
        axes = np.array(axes).flatten()

        for idx, model in enumerate(MODELS):
            ax = axes[idx]
            mdf = sub[sub["model"] == model].copy()
            if mdf.empty:
                ax.set_visible(False)
                continue

            for mode in sorted(mdf["mode"].unique()):
                mmode = mdf[mdf["mode"] == mode].sort_values("batch_size")
                ax.plot(
                    mmode["batch_size"], mmode[metric],
                    marker="o", linewidth=2, markersize=5,
                    color=HARDWARE_COLORS.get(hardware, "steelblue"),
                    label=mode,
                )
                # Mark OOM boundary
                oom = df[(df["hardware"] == hardware) & (df["model"] == model) &
                         (df["mode"] == mode) & (df["status"] == "oom")]
                if not oom.empty:
                    ax.axvline(oom["batch_size"].iloc[0], color="red",
                               linestyle="--", alpha=0.6, label="OOM")

            ax.set_xscale("log", base=2)
            ax.set_xlabel("Batch size", fontsize=9)
            ax.set_ylabel(ylabel, fontsize=9)
            ax.set_title(MODEL_LABELS.get(model, model), fontsize=10, fontweight="bold")
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)

        # Hide unused axes
        for idx in range(len(MODELS), len(axes)):
            axes[idx].set_visible(False)

        hw_label = HARDWARE_LABELS.get(hardware, hardware)
        fig.suptitle(f"Batch-Size Scaling – {hw_label}\n{metric.replace('_', ' ').title()}",
                     fontsize=11, y=1.01)
        fig.tight_layout()
        out = figures_dir / f"batch_scaling_{hardware}_{fname_suffix}.png"
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        log.info(f"Saved {out}")


# ─────────────────────────────────────────────────────────────────────────────
# GPU-count scaling figure
# ─────────────────────────────────────────────────────────────────────────────

def plot_gpu_scaling(df: pd.DataFrame, figures_dir: Path, hardware: str) -> None:
    sub = df[(df["hardware"] == hardware) & (df["status"] == "ok")]
    if sub.empty:
        log.warning(f"No GPU-scaling data for {hardware}")
        return

    ncols = 2
    nrows = (len(MODELS) + 1) // ncols
    fig, axes = plt.subplots(nrows, ncols,
                              figsize=(ncols * SUBPLOT_SIZE, nrows * SUBPLOT_SIZE))
    axes = np.array(axes).flatten()

    for idx, model in enumerate(MODELS):
        ax = axes[idx]
        mdf = sub[sub["model"] == model].copy()
        if mdf.empty:
            ax.set_visible(False)
            continue

        gpu_counts = sorted(mdf["n_gpus"].unique())
        if len(gpu_counts) < 2:
            ax.set_visible(False)
            continue

        base = mdf[mdf["n_gpus"] == gpu_counts[0]]["throughput_img_per_sec"].mean()

        for mode in sorted(mdf["mode"].unique()):
            mmode = mdf[mdf["mode"] == mode].sort_values("n_gpus")
            efficiency = mmode["throughput_img_per_sec"] / (base * mmode["n_gpus"])
            ax.plot(
                mmode["n_gpus"], efficiency,
                marker="o", linewidth=2, markersize=6,
                color=HARDWARE_COLORS.get(hardware, "steelblue"),
                label=mode,
            )

        # Ideal scaling reference
        ax.plot(gpu_counts, [1.0] * len(gpu_counts),
                "k--", linewidth=1, alpha=0.5, label="ideal")

        ax.set_xlabel("GPU count", fontsize=9)
        ax.set_ylabel("Scaling efficiency", fontsize=9)
        ax.set_ylim(0, 1.2)
        ax.set_xticks(gpu_counts)
        ax.set_title(MODEL_LABELS.get(model, model), fontsize=10, fontweight="bold")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    for idx in range(len(MODELS), len(axes)):
        axes[idx].set_visible(False)

    hw_label = HARDWARE_LABELS.get(hardware, hardware)
    fig.suptitle(f"Multi-GPU Scaling Efficiency – {hw_label}", fontsize=11, y=1.01)
    fig.tight_layout()
    out = figures_dir / f"gpu_scaling_{hardware}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info(f"Saved {out}")


# ─────────────────────────────────────────────────────────────────────────────
# Cross-hardware comparison figure
# ─────────────────────────────────────────────────────────────────────────────

def plot_comparison(df: pd.DataFrame, figures_dir: Path) -> None:
    present_hw = [h for h in HARDWARE_ORDER if h in df["hardware"].unique()]
    if len(present_hw) < 2:
        log.info("Fewer than 2 hardware targets in results – skipping comparison plot.")
        return

    sub = df[(df["status"] == "ok") & (df["n_gpus"] == 1) & (df["mode"] == "infer")]
    if sub.empty:
        return

    ncols = 2
    nrows = (len(MODELS) + 1) // ncols
    fig, axes = plt.subplots(nrows, ncols,
                              figsize=(ncols * SUBPLOT_SIZE, nrows * SUBPLOT_SIZE))
    axes = np.array(axes).flatten()

    for idx, model in enumerate(MODELS):
        ax = axes[idx]
        mdf = sub[sub["model"] == model]
        if mdf.empty:
            ax.set_visible(False)
            continue

        for hw in present_hw:
            hdf = mdf[mdf["hardware"] == hw].sort_values("batch_size")
            if hdf.empty:
                continue
            ax.plot(
                hdf["batch_size"], hdf["throughput_img_per_sec"],
                marker="o", linewidth=2, markersize=5,
                color=HARDWARE_COLORS.get(hw, "grey"),
                label=HARDWARE_LABELS.get(hw, hw),
            )

        ax.set_xscale("log", base=2)
        ax.set_xlabel("Batch size", fontsize=9)
        ax.set_ylabel("Throughput (img/s)", fontsize=9)
        ax.set_title(MODEL_LABELS.get(model, model), fontsize=10, fontweight="bold")
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    for idx in range(len(MODELS), len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle("GH200 vs A100 – Inference Throughput Comparison",
                 fontsize=11, y=1.01)
    fig.tight_layout()
    out = figures_dir / "comparison_all.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info(f"Saved {out}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--figures-dir", default="figures")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    figures_dir = Path(args.figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    log.info(f"Loading CSVs from {results_dir} …")
    df = load_all_csvs(results_dir)
    if df.empty:
        log.error("No data found. Run benchmarks first.")
        return

    log.info(f"Loaded {len(df)} rows across hardware: {df['hardware'].unique().tolist()}")

    for hw in df["hardware"].unique():
        plot_batch_scaling(df, figures_dir, hw)
        plot_gpu_scaling(df, figures_dir, hw)

    plot_comparison(df, figures_dir)
    log.info("All plots done.")


if __name__ == "__main__":
    main()
