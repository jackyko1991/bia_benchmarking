"""
Generate benchmark figures from collected CSVs.

Each subplot is 4×4 inches. Figures:
  figures/batch_scaling_{hardware}.png         – per-hardware throughput & memory vs batch size
  figures/batch_comparison_infer.png           – GH200 vs A100, inference, all models
  figures/batch_comparison_train.png           – GH200 vs A100, training, models with train data
  figures/gpu_scaling_{hardware}_throughput.png – absolute throughput vs GPU count
  figures/gpu_scaling_{hardware}_efficiency.png – scaling efficiency vs GPU count
  figures/training_performance.png             – GH200 vs A100 training throughput comparison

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
TRAIN_MODELS = ["noise2void", "plantseg"]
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
MODE_STYLES = {
    "infer": {"linestyle": "-",  "marker": "o"},
    "train": {"linestyle": "--", "marker": "s"},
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
            name = csv_path.name
            if "batch_scale" in name:
                df["source"] = "batch_scale"
            elif "gpu_scale" in name:
                df["source"] = "gpu_scale"
            else:
                df["source"] = "unknown"
            frames.append(df)
        except Exception as e:
            log.warning(f"Could not read {csv_path}: {e}")
    if not frames:
        log.warning("No CSV files found.")
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


# ─────────────────────────────────────────────────────────────────────────────
# Per-hardware batch-size scaling figure
# ─────────────────────────────────────────────────────────────────────────────

def plot_batch_scaling(df: pd.DataFrame, figures_dir: Path, hardware: str) -> None:
    sub = df[(df["hardware"] == hardware) & (df["status"] == "ok") &
             (df["n_gpus"] == 1) & (df["source"] == "batch_scale")]
    if sub.empty:
        log.warning(f"No batch-scaling data for {hardware}")
        return

    ncols = 2
    nrows = (len(MODELS) + 1) // ncols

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
                style = MODE_STYLES.get(mode, {"linestyle": "-", "marker": "o"})
                ax.plot(
                    mmode["batch_size"], mmode[metric],
                    linewidth=2, markersize=5,
                    color=HARDWARE_COLORS.get(hardware, "steelblue"),
                    label=mode, **style,
                )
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

        for idx in range(len(MODELS), len(axes)):
            axes[idx].set_visible(False)

        hw_label = HARDWARE_LABELS.get(hardware, hardware)
        fig.suptitle(f"Batch-Size Scaling – {hw_label}",
                     fontsize=11, y=1.01)
        fig.tight_layout()
        out = figures_dir / f"batch_scaling_{hardware}_{fname_suffix}.png"
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        log.info(f"Saved {out}")


# ─────────────────────────────────────────────────────────────────────────────
# Combined GH200 vs A100 batch-scaling comparison (infer & train)
# ─────────────────────────────────────────────────────────────────────────────

def plot_batch_comparison(df: pd.DataFrame, figures_dir: Path) -> None:
    present_hw = [h for h in HARDWARE_ORDER if h in df["hardware"].unique()]
    if len(present_hw) < 2:
        log.info("Fewer than 2 hardware targets — skipping batch comparison plot.")
        return

    sub = df[(df["status"] == "ok") & (df["n_gpus"] == 1) & (df["source"] == "batch_scale")]
    if sub.empty:
        return

    for mode, model_list in [("infer", MODELS), ("train", TRAIN_MODELS)]:
        mode_sub = sub[sub["mode"] == mode]
        models_with_data = [m for m in model_list if not mode_sub[mode_sub["model"] == m].empty]
        if not models_with_data:
            continue

        ncols = 2
        nrows = max(1, (len(models_with_data) + 1) // ncols)
        fig, axes = plt.subplots(nrows, ncols,
                                  figsize=(ncols * SUBPLOT_SIZE, nrows * SUBPLOT_SIZE))
        axes = np.array(axes).flatten()

        for idx, model in enumerate(models_with_data):
            ax = axes[idx]
            mdf = mode_sub[mode_sub["model"] == model]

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
                # OOM boundary — training: A100 only; infer: both hardware
                if mode == "train" and hw != "a100_80gb":
                    continue
                oom = df[(df["hardware"] == hw) & (df["model"] == model) &
                         (df["mode"] == mode) & (df["source"] == "batch_scale") &
                         (df["status"] == "oom")]
                if not oom.empty:
                    oom_bs = oom["batch_size"].iloc[0]
                    # Both red; GH200: dotted, A100: dashed
                    oom_ls = ":" if hw == "gh200" else "--"
                    hw_short = HARDWARE_LABELS.get(hw, hw).split()[0]
                    ax.axvline(oom_bs, color="red", linestyle=oom_ls,
                               linewidth=2, alpha=0.9,
                               label=f"OOM {hw_short} (bs={oom_bs})")

            ax.set_xscale("log", base=2)
            ax.set_xlabel("Batch size", fontsize=9)
            ax.set_ylabel("Throughput (img/s)", fontsize=9)
            ax.set_title(MODEL_LABELS.get(model, model), fontsize=10, fontweight="bold")
            ax.legend(fontsize=7)
            ax.grid(True, alpha=0.3)

        for idx in range(len(models_with_data), len(axes)):
            axes[idx].set_visible(False)

        mode_label = "Inference" if mode == "infer" else "Training"
        fig.suptitle(f"GH200 vs A100 – {mode_label} Throughput vs Batch Size",
                     fontsize=11, y=1.01)
        fig.tight_layout()
        out = figures_dir / f"batch_comparison_{mode}.png"
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        log.info(f"Saved {out}")


# ─────────────────────────────────────────────────────────────────────────────
# GPU-count scaling figure
# ─────────────────────────────────────────────────────────────────────────────

def plot_gpu_scaling(df: pd.DataFrame, figures_dir: Path, hardware: str) -> None:
    sub = df[(df["hardware"] == hardware) & (df["status"] == "ok") &
             (df["source"] == "gpu_scale")]
    if sub.empty:
        log.warning(f"No GPU-scaling data for {hardware}")
        return

    ncols = 2
    nrows = (len(MODELS) + 1) // ncols

    fig_tp, axes_tp = plt.subplots(nrows, ncols,
                                    figsize=(ncols * SUBPLOT_SIZE, nrows * SUBPLOT_SIZE))
    axes_tp = np.array(axes_tp).flatten()

    fig_eff, axes_eff = plt.subplots(nrows, ncols,
                                      figsize=(ncols * SUBPLOT_SIZE, nrows * SUBPLOT_SIZE))
    axes_eff = np.array(axes_eff).flatten()

    mode_colors = {"train": "#e74c3c", "infer": "#2980b9"}
    hw_color = HARDWARE_COLORS.get(hardware, "steelblue")

    for idx, model in enumerate(MODELS):
        ax_tp  = axes_tp[idx]
        ax_eff = axes_eff[idx]
        mdf = sub[sub["model"] == model].copy()

        if mdf.empty:
            ax_tp.set_visible(False)
            ax_eff.set_visible(False)
            continue

        all_gpu_counts = sorted(mdf["n_gpus"].unique())

        has_data = False
        for mode in sorted(mdf["mode"].unique()):
            mmode = mdf[mdf["mode"] == mode].sort_values("n_gpus")
            if mmode.empty:
                continue
            has_data = True
            color = mode_colors.get(mode, hw_color)
            gpus = mmode["n_gpus"].values
            tput = mmode["throughput_img_per_sec"].values

            # Throughput plot
            ax_tp.plot(gpus, tput, marker="o", linewidth=2, markersize=7,
                       color=color, label=mode)
            for g, t in zip(gpus, tput):
                ax_tp.annotate(f"{t:.0f}", (g, t),
                               textcoords="offset points", xytext=(0, 6),
                               ha="center", fontsize=7)

            # Ideal line based on lowest available GPU count
            base_gpu = gpus[0]
            base_tput = tput[0]
            ideal_gpus = [g for g in all_gpu_counts if g >= base_gpu]
            ideal_tput = [base_tput * (g / base_gpu) for g in ideal_gpus]
            ax_tp.plot(ideal_gpus, ideal_tput, "--",
                       color=color, linewidth=1, alpha=0.4)

            # Efficiency: relative to lowest available GPU count baseline
            eff = tput / (base_tput * (gpus / base_gpu))
            ax_eff.plot(gpus, eff, marker="o", linewidth=2, markersize=7,
                        color=color, label=mode)
            for g, e in zip(gpus, eff):
                ax_eff.annotate(f"{e:.2f}", (g, e),
                                textcoords="offset points", xytext=(0, 6),
                                ha="center", fontsize=7)

        if not has_data:
            ax_tp.set_visible(False)
            ax_eff.set_visible(False)
            continue

        title = MODEL_LABELS.get(model, model)

        ax_tp.set_xlabel("GPU count", fontsize=9)
        ax_tp.set_ylabel("Throughput (img/s)", fontsize=9)
        ax_tp.set_title(title, fontsize=10, fontweight="bold")
        ax_tp.set_xticks(all_gpu_counts)
        ax_tp.legend(fontsize=8)
        ax_tp.grid(True, alpha=0.3)

        if len(all_gpu_counts) >= 2:
            ax_eff.plot(all_gpu_counts, [1.0] * len(all_gpu_counts),
                        "k--", linewidth=1, alpha=0.4, label="ideal (1.0)")
        ax_eff.set_xlabel("GPU count", fontsize=9)
        ax_eff.set_ylabel("Scaling efficiency", fontsize=9)
        ax_eff.set_ylim(0, 1.3)
        ax_eff.set_title(title, fontsize=10, fontweight="bold")
        ax_eff.set_xticks(all_gpu_counts)
        ax_eff.legend(fontsize=8)
        ax_eff.grid(True, alpha=0.3)

    for idx in range(len(MODELS), len(axes_tp)):
        axes_tp[idx].set_visible(False)
        axes_eff[idx].set_visible(False)

    hw_label = HARDWARE_LABELS.get(hardware, hardware)

    fig_tp.suptitle(f"Multi-GPU Throughput – {hw_label}", fontsize=11, y=1.01)
    fig_tp.tight_layout()
    out_tp = figures_dir / f"gpu_scaling_{hardware}_throughput.png"
    fig_tp.savefig(out_tp, dpi=150, bbox_inches="tight")
    plt.close(fig_tp)
    log.info(f"Saved {out_tp}")

    fig_eff.suptitle(f"Multi-GPU Scaling Efficiency – {hw_label}", fontsize=11, y=1.01)
    fig_eff.tight_layout()
    out_eff = figures_dir / f"gpu_scaling_{hardware}_efficiency.png"
    fig_eff.savefig(out_eff, dpi=150, bbox_inches="tight")
    plt.close(fig_eff)
    log.info(f"Saved {out_eff}")


# ─────────────────────────────────────────────────────────────────────────────
# Training performance: GH200 vs A100, train mode GPU scaling
# ─────────────────────────────────────────────────────────────────────────────

def plot_training_performance(df: pd.DataFrame, figures_dir: Path) -> None:
    """GPU-count scaling for training mode, GH200 and A100 overlaid per model."""
    present_hw = [h for h in HARDWARE_ORDER if h in df["hardware"].unique()]
    sub = df[(df["status"] == "ok") & (df["mode"] == "train") & (df["source"] == "gpu_scale")]
    models_with_data = [m for m in TRAIN_MODELS
                        if not sub[sub["model"] == m].empty]
    if not models_with_data:
        log.info("No training GPU-scaling data found — skipping training performance plot.")
        return

    ncols = len(models_with_data)
    fig_tp, axes_tp = plt.subplots(1, ncols,
                                    figsize=(ncols * SUBPLOT_SIZE, SUBPLOT_SIZE))
    if ncols == 1:
        axes_tp = [axes_tp]

    fig_eff, axes_eff = plt.subplots(1, ncols,
                                      figsize=(ncols * SUBPLOT_SIZE, SUBPLOT_SIZE))
    if ncols == 1:
        axes_eff = [axes_eff]

    for idx, model in enumerate(models_with_data):
        ax_tp  = axes_tp[idx]
        ax_eff = axes_eff[idx]
        mdf = sub[sub["model"] == model]

        for hw in present_hw:
            hdf = mdf[mdf["hardware"] == hw].sort_values("n_gpus")
            if hdf.empty:
                continue
            gpus = hdf["n_gpus"].values
            tput = hdf["throughput_img_per_sec"].values
            color = HARDWARE_COLORS.get(hw, "grey")
            label = HARDWARE_LABELS.get(hw, hw)

            # Throughput
            ax_tp.plot(gpus, tput, marker="o", linewidth=2, markersize=7,
                       color=color, label=label)
            for g, t in zip(gpus, tput):
                ax_tp.annotate(f"{t:.0f}", (g, t),
                               textcoords="offset points", xytext=(0, 6),
                               ha="center", fontsize=7)

            # Ideal line from lowest available GPU
            base_gpu, base_tput = gpus[0], tput[0]
            all_gpu = sorted(mdf["n_gpus"].unique())
            ideal_gpus = [g for g in all_gpu if g >= base_gpu]
            ax_tp.plot(ideal_gpus,
                       [base_tput * (g / base_gpu) for g in ideal_gpus],
                       "--", color=color, linewidth=1, alpha=0.4)

            # Efficiency
            eff = tput / (base_tput * (gpus / base_gpu))
            ax_eff.plot(gpus, eff, marker="o", linewidth=2, markersize=7,
                        color=color, label=label)
            for g, e in zip(gpus, eff):
                ax_eff.annotate(f"{e:.2f}", (g, e),
                                textcoords="offset points", xytext=(0, 6),
                                ha="center", fontsize=7)

        title = MODEL_LABELS.get(model, model)
        all_gpu_counts = sorted(mdf["n_gpus"].unique())

        ax_tp.set_xlabel("GPU count", fontsize=9)
        ax_tp.set_ylabel("Training throughput (img/s)", fontsize=9)
        ax_tp.set_title(title, fontsize=10, fontweight="bold")
        ax_tp.set_xticks(all_gpu_counts)
        ax_tp.legend(fontsize=7)
        ax_tp.grid(True, alpha=0.3)

        if len(all_gpu_counts) >= 2:
            ax_eff.plot(all_gpu_counts, [1.0] * len(all_gpu_counts),
                        "k--", linewidth=1, alpha=0.4, label="ideal")
        ax_eff.set_xlabel("GPU count", fontsize=9)
        ax_eff.set_ylabel("Scaling efficiency (train)", fontsize=9)
        ax_eff.set_ylim(0, 1.3)
        ax_eff.set_title(title, fontsize=10, fontweight="bold")
        ax_eff.set_xticks(all_gpu_counts)
        ax_eff.legend(fontsize=7)
        ax_eff.grid(True, alpha=0.3)

    fig_tp.suptitle("Training Throughput: GH200 vs A100", fontsize=11, y=1.01)
    fig_tp.tight_layout()
    out_tp = figures_dir / "training_performance_throughput.png"
    fig_tp.savefig(out_tp, dpi=150, bbox_inches="tight")
    plt.close(fig_tp)
    log.info(f"Saved {out_tp}")

    fig_eff.suptitle("Training Scaling Efficiency: GH200 vs A100", fontsize=11, y=1.01)
    fig_eff.tight_layout()
    out_eff = figures_dir / "training_performance_efficiency.png"
    fig_eff.savefig(out_eff, dpi=150, bbox_inches="tight")
    plt.close(fig_eff)
    log.info(f"Saved {out_eff}")


# ─────────────────────────────────────────────────────────────────────────────
# Legacy single-hardware comparison (kept for backward compat)
# ─────────────────────────────────────────────────────────────────────────────

def plot_comparison(df: pd.DataFrame, figures_dir: Path) -> None:
    """Alias: calls plot_batch_comparison."""
    plot_batch_comparison(df, figures_dir)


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

    plot_batch_comparison(df, figures_dir)
    plot_training_performance(df, figures_dir)
    log.info("All plots done.")


if __name__ == "__main__":
    main()
