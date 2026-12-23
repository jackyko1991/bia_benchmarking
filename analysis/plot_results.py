"""
Platform-agnostic benchmark report: figures + tables from results/.

Figures (PNG, --figures-dir, default figures/):
  batch_scaling_<platform>.png        throughput & memory vs batch size per model×mode;
                                      non-ok points marked by status
  peak_throughput_by_tier.png         best single-GPU throughput per platform, coloured by tier
  peak_throughput_by_archclass.png    same, grouped by arch class, coloured by vendor
  throughput_per_gb_<mem_metric>.png  peak throughput / peak memory (one figure per mem_metric)
  energy_efficiency.png               images per joule (hatched = avg_power_smoothed)
  placement_scatter.png               time-to-solution vs £/img per model×mode (planning)
  status_heatmap.png                  platform × (model, mode, batch) coloured by status
  gpu_scaling.png                     speedup and efficiency vs n_gpus, one line per platform
Tables (CSV + Markdown, <figures-dir>/tables/):
  peak_throughput, gpu_variants, planning (throughput, J/img, £/img, time to solution),
  memory_frontier (+ memory_frontier_matrix), placement (+ placement.md planning summary)

Run:
    python analysis/plot_results.py [--results-dir results] [--figures-dir figures]
                                    [--all-runs] [--include-legacy] [--costs config/costs.yaml]
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402

from analysis import costs as costmod  # noqa: E402
from analysis import tables  # noqa: E402
from analysis.load import load_platforms, load_results, load_sysinfo  # noqa: E402
from analysis.style import (PANEL_IN, ARCH_CLASS_ORDER, ENERGY_HATCH, MODE_STYLES,  # noqa: E402
                            STATUS_COLORS, STATUS_MARKERS, STATUS_MISSING_COLOR, STATUS_ORDER,
                            TIER_COLORS, TIER_LABELS, TIER_ORDER, VENDOR_COLORS,
                            VENDOR_MARKERS, model_label, panel_title,
                            model_sort_key, platform_colors)

log = logging.getLogger(__name__)

PANEL_W, PANEL_H = PANEL_IN, PANEL_IN   # inches per subplot
DPI = 150


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def model_modes(df: pd.DataFrame) -> List[Tuple[str, str]]:
    pairs = df[["model", "mode"]].drop_duplicates().itertuples(index=False)
    return sorted(((m, md) for m, md in pairs), key=lambda p: (model_sort_key(p[0]), p[1]))


def grid(n: int, ncols: int = 4):
    ncols = max(1, min(ncols, n))
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * PANEL_W, nrows * PANEL_H),
                             squeeze=False)
    flat = axes.flatten()
    for ax in flat[n:]:
        ax.set_visible(False)
    return fig, flat[:n]


def save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    log.info(f"Figure → {path}")


def series_name(row_platform: str, run_id: str, multi_run: bool, labels: Dict[str, str]) -> str:
    base = labels.get(row_platform, row_platform)
    return f"{base} [{run_id}]" if multi_run else base


def platform_order(df: pd.DataFrame) -> List[str]:
    """Platforms sorted by tier, then label."""
    meta = df.drop_duplicates("platform").set_index("platform")
    rank = {t: i for i, t in enumerate(TIER_ORDER)}
    return sorted(meta.index, key=lambda p: (rank.get(meta.at[p, "tier"], 99), meta.at[p, "label"]))


def mark_status(ax, sub: pd.DataFrame, color: str) -> set:
    """Non-ok points: drawn at the bottom of the axis at their batch size, marker per status."""
    seen = set()
    for status, g in sub[sub["status"] != "ok"].groupby("status"):
        ax.plot(g["batch_size"].astype(float), np.full(len(g), 0.04), linestyle="",
                transform=ax.get_xaxis_transform(), marker=STATUS_MARKERS.get(status, "x"),
                ms=8, color=STATUS_COLORS.get(status, "k"), markeredgecolor=color,
                markeredgewidth=1.2, zorder=5, clip_on=False)
        seen.add(status)
    return seen


def set_log2_axis(ax, values) -> None:
    """log2 x axis with plain-integer ticks at the measured values; limits cover all of them."""
    vals = sorted({int(v) for v in values if pd.notna(v) and v > 0})
    if not vals:
        return
    ax.set_xscale("log", base=2)
    ax.set_xlim(vals[0] / 1.5, vals[-1] * 1.5)
    ax.set_xticks(vals)
    ax.set_xticklabels([str(v) for v in vals], fontsize=7)
    ax.minorticks_off()


def status_handles(statuses) -> List[Line2D]:
    return [Line2D([], [], linestyle="", marker=STATUS_MARKERS.get(s, "x"), markersize=8,
                   color=STATUS_COLORS.get(s, "k"), label=s)
            for s in STATUS_ORDER if s in statuses]


# ─────────────────────────────────────────────────────────────────────────────
# 1. Per-platform batch scaling
# ─────────────────────────────────────────────────────────────────────────────

def plot_batch_scaling(df: pd.DataFrame, figures_dir: Path) -> None:
    bs = df[(df["source"] == "batch_scale") & (df["n_gpus"] == 1)]
    if bs.empty:
        log.warning("No batch_scale data — skipping batch scaling figures")
        return
    for plat, pdf in bs.groupby("platform"):
        pairs = model_modes(pdf)
        runs = sorted(pdf["run_id"].unique())
        rcol = platform_colors(runs) if len(runs) > 1 else {runs[0]: "#0072B2"}
        fig, axes = plt.subplots(len(pairs), 2, figsize=(2 * PANEL_W, len(pairs) * PANEL_H),
                                 squeeze=False)
        statuses = set()
        for (model, mode), (ax_t, ax_m) in zip(pairs, axes):
            sub = pdf[(pdf["model"] == model) & (pdf["mode"] == mode)]
            for run_id, r in sub.groupby("run_id"):
                ok = r[r["status"] == "ok"].sort_values("batch_size")
                style = MODE_STYLES.get(mode, MODE_STYLES["infer"])
                lab = run_id if len(runs) > 1 else None
                if not ok.empty:
                    ax_t.plot(ok["batch_size"].astype(float), ok["throughput_img_per_sec"],
                              color=rcol[run_id], label=lab, lw=2, ms=5, **style)
                    ax_m.plot(ok["batch_size"].astype(float), ok["peak_gpu_mem_gb"],
                              color=rcol[run_id], label=lab, lw=2, ms=5, **style)
                statuses |= mark_status(ax_t, r, rcol[run_id])
                mark_status(ax_m, r, rcol[run_id])
            metrics = ", ".join(sorted(set(sub["mem_metric"]) - {""})) or "unknown"
            for ax, ylabel in ((ax_t, "Throughput (img/s)"), (ax_m, f"Peak memory (GB)\n[{metrics}]")):
                set_log2_axis(ax, sub["batch_size"])
                ax.set_xlabel("Batch size")
                ax.set_ylabel(ylabel, fontsize=9)
                ax.set_title(panel_title(model, mode), fontsize=10)
                ax.grid(alpha=0.3)
                ax.set_ylim(bottom=0)
        label = pdf["label"].iloc[0]
        handles = status_handles(statuses)
        if len(runs) > 1:
            handles = [Line2D([], [], color=rcol[r], lw=2, label=r) for r in runs] + handles
        if handles:
            fig.legend(handles=handles, loc="upper center", ncol=min(6, len(handles)),
                       bbox_to_anchor=(0.5, 1.0), fontsize=8, frameon=False)
        fig.suptitle(f"Batch-size scaling — {label}", y=1.02, fontsize=12)
        fig.tight_layout()
        save(fig, figures_dir / f"batch_scaling_{plat}.png")


# ─────────────────────────────────────────────────────────────────────────────
# 2–4. Cross-platform bar charts
# ─────────────────────────────────────────────────────────────────────────────

def _bar_panels(pk: pd.DataFrame, value: str, ylabel: str, order_fn, color_fn, path: Path,
                title: str, legend: List, group_col: str = None, hatch_fn=None,
                note_fn=None) -> None:
    pairs = model_modes(pk)
    fig, axes = grid(len(pairs), ncols=min(4, len(pairs)))
    for (model, mode), ax in zip(pairs, axes):
        sub = pk[(pk["model"] == model) & (pk["mode"] == mode)]
        sub = sub.iloc[order_fn(sub)].reset_index(drop=True)
        x = np.arange(len(sub))
        bars = ax.bar(x, sub[value], color=[color_fn(r) for _, r in sub.iterrows()],
                      edgecolor="black", linewidth=0.5)
        if hatch_fn is not None:
            for b, (_, r) in zip(bars, sub.iterrows()):
                b.set_hatch(hatch_fn(r))
        for b, (_, r) in zip(bars, sub.iterrows()):
            v = r[value]
            txt = f"{v:,.0f}" if v >= 100 else f"{v:.3g}"
            if "batch_size" in r and pd.notna(r["batch_size"]):
                txt += f"\nbs={int(r['batch_size'])}"
            ax.annotate(txt, (b.get_x() + b.get_width() / 2, b.get_height()),
                        ha="center", va="bottom", fontsize=6.5, xytext=(0, 1),
                        textcoords="offset points")
        ax.set_xticks(x)
        ax.set_xticklabels(sub["series"], rotation=35, ha="right", fontsize=7)
        if group_col:  # group separators + group names
            groups = sub[group_col].tolist()
            for i in range(1, len(groups)):
                if groups[i] != groups[i - 1]:
                    ax.axvline(i - 0.5, color="0.5", ls=":", lw=1)
            start = 0
            for i in range(1, len(groups) + 1):
                if i == len(groups) or groups[i] != groups[start]:
                    ax.text((start + i - 1) / 2, 1.01, groups[start], ha="center", va="bottom",
                            fontsize=7, color="0.3", transform=ax.get_xaxis_transform())
                    start = i
        if note_fn is not None:
            note = note_fn(sub)
            if note:
                ax.set_xlabel(note, fontsize=7, color="#D55E00")
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_title(panel_title(model, mode), fontsize=10, pad=14 if group_col else 6)
        ax.grid(axis="y", alpha=0.3)
        ax.margins(y=0.25)
    fig.legend(handles=legend, loc="upper center", ncol=len(legend), fontsize=8,
               bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.suptitle(title, y=1.04, fontsize=12)
    fig.tight_layout()
    save(fig, path)


def _with_series(pk: pd.DataFrame) -> pd.DataFrame:
    multi = pk.groupby("platform")["run_id"].nunique().max() > 1
    pk = pk.copy()
    pk["series"] = [f"{lab} [{rid}]" if multi else lab
                    for lab, rid in zip(pk["label"], pk["run_id"])]
    return pk


def _order_by(cols_rank):
    def fn(sub: pd.DataFrame):
        keys = [tuple(rank(r) for rank in cols_rank) for _, r in sub.iterrows()]
        return sorted(range(len(sub)), key=lambda i: keys[i])
    return fn


TIER_RANK = lambda r: TIER_ORDER.index(r["tier"]) if r["tier"] in TIER_ORDER else 99  # noqa: E731
ARCH_RANK = lambda r: (ARCH_CLASS_ORDER.index(r["arch_class"])  # noqa: E731
                       if r["arch_class"] in ARCH_CLASS_ORDER else 99)


def _tier_legend(pk):
    return [Patch(facecolor=TIER_COLORS[t], edgecolor="black", label=TIER_LABELS[t])
            for t in TIER_ORDER if t in set(pk["tier"])]


def _vendor_legend(pk):
    return [Patch(facecolor=VENDOR_COLORS.get(v, "#ccc"), edgecolor="black", label=v)
            for v in sorted(set(pk["vendor"]))]


def plot_peak_throughput(df: pd.DataFrame, figures_dir: Path) -> None:
    pk = tables.peak_rows(df)
    if pk.empty:
        log.warning("No ok single-GPU rows — skipping peak throughput figures")
        return
    pk = _with_series(pk)
    _bar_panels(pk, "throughput_img_per_sec", "Peak throughput (img/s)",
                _order_by([TIER_RANK, lambda r: r["label"]]),
                lambda r: TIER_COLORS.get(r["tier"], TIER_COLORS["unknown"]),
                figures_dir / "peak_throughput_by_tier.png",
                "Peak single-GPU throughput by tier", _tier_legend(pk))
    _bar_panels(pk, "throughput_img_per_sec", "Peak throughput (img/s)",
                _order_by([ARCH_RANK, lambda r: r["vendor"], lambda r: r["label"]]),
                lambda r: VENDOR_COLORS.get(r["vendor"], VENDOR_COLORS["unknown"]),
                figures_dir / "peak_throughput_by_archclass.png",
                "Peak single-GPU throughput by architecture class", _vendor_legend(pk),
                group_col="arch_class")


def plot_throughput_per_gb(df: pd.DataFrame, figures_dir: Path) -> None:
    pk = tables.peak_rows(df)
    if pk.empty:
        return
    pk = pk[(pk["peak_gpu_mem_gb"] > 0) & (pk["mem_metric"].isin(["", "none"]) == False)]  # noqa: E712
    if pk.empty:
        log.warning("No rows with a memory metric — skipping throughput/GB")
        return
    pk = _with_series(pk)
    pk["tput_per_gb"] = pk["throughput_img_per_sec"] / pk["peak_gpu_mem_gb"]
    for metric, g in pk.groupby("mem_metric"):
        _bar_panels(g, "tput_per_gb", f"img/s per GB\n({metric})",
                    _order_by([TIER_RANK, lambda r: r["label"]]),
                    lambda r: TIER_COLORS.get(r["tier"], TIER_COLORS["unknown"]),
                    figures_dir / f"throughput_per_gb_{metric}.png",
                    f"Throughput per GB of peak memory — mem_metric = {metric} "
                    "(at peak-throughput batch)", _tier_legend(g))


def plot_energy(df: pd.DataFrame, figures_dir: Path) -> None:
    e = tables.single_gpu_ok(df)
    e = e[(e["energy_j"] > 0) & e["wall_time_s"].notna()
          & e["energy_method"].isin(["energy_counter", "avg_power_smoothed"])]
    if e.empty:
        log.info("No energy measurements — skipping energy figure")
        return
    e = e.copy()
    e["img_per_j"] = e["throughput_img_per_sec"] * e["wall_time_s"] / e["energy_j"]
    idx = e.groupby(["platform", "run_id", "model", "mode", "energy_method"])["img_per_j"].idxmax()
    best = _with_series(e.loc[idx])
    best["series"] = [s + ("*" if m == "avg_power_smoothed" else "")
                      for s, m in zip(best["series"], best["energy_method"])]

    def note(sub):
        methods = set(sub["energy_method"])
        if len(methods) > 1:
            return "MIXED methods — not directly comparable\n* / hatched = avg_power_smoothed"
        return f"method: {methods.pop()}"

    legend = _tier_legend(best) + [
        Patch(facecolor="white", edgecolor="black", hatch=ENERGY_HATCH[m], label=m)
        for m in ("energy_counter", "avg_power_smoothed") if m in set(best["energy_method"])]
    _bar_panels(best, "img_per_j", "Images per joule (best batch)",
                _order_by([lambda r: r["energy_method"], TIER_RANK, lambda r: r["label"]]),
                lambda r: TIER_COLORS.get(r["tier"], TIER_COLORS["unknown"]),
                figures_dir / "energy_efficiency.png",
                "Energy efficiency (GPU energy only)", legend,
                group_col="energy_method", hatch_fn=lambda r: ENERGY_HATCH[r["energy_method"]],
                note_fn=note)


# ─────────────────────────────────────────────────────────────────────────────
# 5. Status heatmap
# ─────────────────────────────────────────────────────────────────────────────

def plot_status_heatmap(df: pd.DataFrame, figures_dir: Path) -> None:
    bs = df[(df["source"] == "batch_scale") & (df["n_gpus"] == 1)]
    if bs.empty:
        log.warning("No batch_scale data — skipping status heatmap")
        return
    # with several runs per platform, the latest run_id's status wins in the heatmap
    bs = bs.sort_values("run_id").drop_duplicates(
        ["platform", "model", "mode", "batch_size"], keep="last")
    cols = sorted(bs[["model", "mode", "batch_size"]].drop_duplicates().itertuples(index=False),
                  key=lambda c: (model_sort_key(c[0]), c[1], int(c[2])))
    rows = platform_order(bs)
    code = {s: i + 1 for i, s in enumerate(STATUS_ORDER)}
    mat = np.zeros((len(rows), len(cols)))
    pos = {c: j for j, c in enumerate(cols)}
    rpos = {p: i for i, p in enumerate(rows)}
    for r in bs.itertuples(index=False):
        mat[rpos[r.platform], pos[(r.model, r.mode, r.batch_size)]] = code[r.status]
    cmap = ListedColormap([STATUS_MISSING_COLOR] + [STATUS_COLORS[s] for s in STATUS_ORDER])
    norm = BoundaryNorm(np.arange(-0.5, len(STATUS_ORDER) + 1.5), cmap.N)
    fig, ax = plt.subplots(figsize=(max(6, 0.28 * len(cols) + 3), 0.5 * len(rows) + 2.4))
    ax.imshow(mat, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
    labels = bs.drop_duplicates("platform").set_index("platform")["label"]
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([labels[p] for p in rows], fontsize=8)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([str(int(c[2])) for c in cols], fontsize=6, rotation=90)
    ax.set_xlabel("Batch size")
    # group separators and (model, mode) captions
    groups = [(c[0], c[1]) for c in cols]
    start = 0
    for j in range(1, len(groups) + 1):
        if j == len(groups) or groups[j] != groups[start]:
            if j < len(groups):
                ax.axvline(j - 0.5, color="white", lw=2)
            ax.text((start + j - 1) / 2, -0.6, f"{model_label(groups[start][0])}\n{groups[start][1]}",
                    ha="center", va="bottom", fontsize=7)
            start = j
    ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
    ax.grid(which="minor", axis="y", color="white", lw=1.5)
    ax.tick_params(which="minor", length=0)
    legend = [Patch(facecolor=STATUS_COLORS[s], label=s) for s in STATUS_ORDER] + \
             [Patch(facecolor=STATUS_MISSING_COLOR, edgecolor="0.7", label="not run")]
    ax.legend(handles=legend, loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8,
              frameon=False)
    ax.set_title("Run status per platform × (model, mode, batch size)", pad=34, fontsize=11)
    save(fig, figures_dir / "status_heatmap.png")


# ─────────────────────────────────────────────────────────────────────────────
# 6. GPU-count scaling
# ─────────────────────────────────────────────────────────────────────────────

def scaling_frame(df: pd.DataFrame) -> pd.DataFrame:
    """speedup = thr(n) / thr(n0) and efficiency = speedup / (n / n0), n0 = smallest ok n."""
    gs = df[(df["source"] == "gpu_scale") & (df["status"] == "ok")
            & df["throughput_img_per_sec"].notna()]
    out = []
    for _, g in gs.groupby(["platform", "run_id", "model", "mode"]):
        g = g.sort_values("n_gpus")
        n0, t0 = int(g["n_gpus"].iloc[0]), float(g["throughput_img_per_sec"].iloc[0])
        if t0 <= 0:
            continue
        g = g.copy()
        g["baseline_n"] = n0
        g["speedup"] = g["throughput_img_per_sec"] / t0
        g["efficiency"] = g["speedup"] / (g["n_gpus"].astype(float) / n0)
        out.append(g)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def plot_gpu_scaling(df: pd.DataFrame, figures_dir: Path) -> None:
    sc = scaling_frame(df)
    if sc.empty:
        log.warning("No gpu_scale data — skipping GPU scaling figure")
        return
    pairs = model_modes(sc)
    multi = sc.groupby("platform")["run_id"].nunique().max() > 1
    pcol = platform_colors(sc["platform"])
    labels = sc.drop_duplicates("platform").set_index("platform")["label"].to_dict()
    fig, axes = plt.subplots(len(pairs), 2, figsize=(2 * PANEL_W, len(pairs) * PANEL_H),
                             squeeze=False)
    handles = {}
    for (model, mode), (ax_s, ax_e) in zip(pairs, axes):
        sub = sc[(sc["model"] == model) & (sc["mode"] == mode)]
        ns = sorted(sub["n_gpus"].astype(int).unique())
        for (plat, run_id), g in sub.groupby(["platform", "run_id"]):
            name = series_name(plat, run_id, multi, labels)
            n0 = int(g["baseline_n"].iloc[0])
            if n0 != 1:
                name += f" (vs {n0} GPU)"
            style = dict(color=pcol[plat], marker="o", lw=2, ms=5,
                         ls="--" if multi and run_id == "legacy" else "-")
            ax_s.plot(g["n_gpus"].astype(float), g["speedup"], label=name, **style)
            ax_e.plot(g["n_gpus"].astype(float), g["efficiency"], label=name, **style)
            handles.setdefault(name, Line2D([], [], **style, label=name))
        ax_s.plot(ns, [n / ns[0] for n in ns], color="0.5", ls=":", lw=1)
        ax_e.axhline(1.0, color="0.5", ls=":", lw=1)
        for ax, yl in ((ax_s, "Speedup"), (ax_e, "Efficiency (speedup / n)")):
            set_log2_axis(ax, ns)
            ax.set_xlabel("Number of GPUs")
            ax.set_ylabel(yl, fontsize=9)
            ax.set_title(panel_title(model, mode), fontsize=10)
            ax.grid(alpha=0.3)
        ax_e.set_ylim(0, max(1.15, float(sub["efficiency"].max()) * 1.1))
    hl = list(handles.values()) + [Line2D([], [], color="0.5", ls=":", label="ideal")]
    fig.legend(handles=hl, loc="upper center", ncol=min(4, len(hl)), fontsize=8,
               bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.suptitle("Multi-GPU scaling", y=1.03, fontsize=12)
    fig.tight_layout()
    save(fig, figures_dir / "gpu_scaling.png")


# ─────────────────────────────────────────────────────────────────────────────
# 7. Placement scatter (capacity planning)
# ─────────────────────────────────────────────────────────────────────────────

def plot_placement(plan: pd.DataFrame, figures_dir: Path) -> None:
    if plan.empty:
        log.warning("No planning rows — skipping placement figure")
        return
    pairs = model_modes(plan)
    fig, axes = grid(len(pairs), ncols=min(3, len(pairs)))
    any_missing = False
    for (model, mode), ax in zip(pairs, axes):
        sub = plan[(plan["model"] == model) & (plan["mode"] == mode)]
        have = sub[sub["gbp_per_img"] > 0]
        miss = sub[~(sub["gbp_per_img"] > 0)]
        for _, r in have.iterrows():
            ax.scatter(r["time_to_solution_s"], r["gbp_per_img"], s=70, zorder=3,
                       color=TIER_COLORS.get(r["tier"], TIER_COLORS["unknown"]),
                       marker=VENDOR_MARKERS.get(r["vendor"], "P"), edgecolor="black")
            ax.annotate(r["label"], (r["time_to_solution_s"], r["gbp_per_img"]), fontsize=6.5,
                        xytext=(4, 3), textcoords="offset points")
        # cost missing: hollow markers in a shaded band at the bottom (not on the £ scale)
        if not miss.empty:
            any_missing = True
            ax.add_patch(Rectangle((0, 0), 1, 0.12, transform=ax.transAxes, color="0.92",
                                   zorder=0, lw=0))
        for i, (_, r) in enumerate(miss.sort_values("time_to_solution_s").iterrows()):
            ax.scatter(r["time_to_solution_s"], 0.05, s=60, zorder=3, facecolor="none",
                       transform=ax.get_xaxis_transform(), clip_on=False,
                       edgecolor=TIER_COLORS.get(r["tier"], TIER_COLORS["unknown"]),
                       marker=VENDOR_MARKERS.get(r["vendor"], "P"), linewidth=1.5)
            ax.annotate(r["label"], (r["time_to_solution_s"], 0.05),
                        xycoords=ax.get_xaxis_transform(), fontsize=6, color="0.35",
                        xytext=(5, 4 + 9 * i), textcoords="offset points")
        ax.set_xscale("log")
        if not have.empty:
            ax.set_yscale("log")
            lo, hi = have["gbp_per_img"].min(), have["gbp_per_img"].max()
            ax.set_ylim(lo / (30 if not miss.empty else 5), hi * 5)
        else:
            ax.set_yticks([])
        xs = sub["time_to_solution_s"]
        ax.set_xlim(xs.min() / 2, xs.max() * 6)
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel(f"Time to solution (s, log) — N={int(sub['reference_n'].iloc[0])}",
                      fontsize=8)
        ax.set_ylabel("£ per image (log)", fontsize=9)
        ax.set_title(panel_title(model, mode), fontsize=10)
        ax.grid(alpha=0.3, which="both")
    legend = _tier_legend(plan) + [
        Line2D([], [], linestyle="", marker=VENDOR_MARKERS.get(v, "P"), color="0.4",
               markeredgecolor="black", label=v) for v in sorted(set(plan["vendor"]))]
    if any_missing:
        legend.append(Line2D([], [], linestyle="", marker="o", markerfacecolor="none",
                             markeredgecolor="0.4", label="cost input missing (grey band)"))
    fig.legend(handles=legend, loc="upper center", ncol=len(legend), fontsize=8,
               bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.suptitle("Placement: time to solution vs cost per image (lower-left is better)",
                 y=1.04, fontsize=12)
    fig.tight_layout()
    save(fig, figures_dir / "placement_scatter.png")


def write_planning(df: pd.DataFrame, results_dir: Path, figures_dir: Path,
                   costs_path: Path = None) -> None:
    tdir = figures_dir / "tables"
    costs = costmod.load_costs(costs_path)
    measured = costmod.measured_queue_waits(results_dir)
    plan = costmod.planning_table(df, costs, measured)
    frontier = costmod.memory_frontier(df)
    ranked, sentences = costmod.placement(plan, frontier)
    plats = sorted(set(df["platform"])) if not df.empty else []
    placeholders = costmod.placeholder_platforms(costs, plats)
    qsrc = {p: costmod.queue_wait(p, costs, measured)[1] for p in plats}
    tables.write_table(plan, tdir, "planning", "Planning metrics at peak single-GPU throughput")
    tables.write_table(frontier, tdir, "memory_frontier", "Memory frontier (1 GPU)")
    tables.write_table(costmod.frontier_matrix(frontier), tdir, "memory_frontier_matrix",
                       "Memory frontier by tier")
    ranked.to_csv(tdir / "placement.csv", index=False)
    (tdir / "placement.md").write_text(costmod.placement_markdown(
        ranked, sentences, frontier, costs, placeholders, qsrc))
    log.info(f"Placement summary → {tdir / 'placement.md'}")
    plot_placement(plan, figures_dir)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

FIGURES = [plot_batch_scaling, plot_peak_throughput, plot_throughput_per_gb, plot_energy,
           plot_status_heatmap, plot_gpu_scaling]


def generate_report(results_dir: Path, figures_dir: Path, all_runs: bool = False,
                    include_legacy: bool = False, platforms=None,
                    costs_path: Path = None) -> pd.DataFrame:
    platforms = load_platforms() if platforms is None else platforms
    df = load_results(results_dir, platforms, all_runs=all_runs, include_legacy=include_legacy)
    figures_dir.mkdir(parents=True, exist_ok=True)
    tdir = figures_dir / "tables"
    tables.write_table(tables.peak_throughput_table(df), tdir, "peak_throughput",
                       "Peak single-GPU throughput")
    tables.write_table(tables.gpu_variant_table(load_sysinfo(results_dir), df, platforms), tdir,
                       "gpu_variants", "GPU variants (latest sysinfo.json per platform)")
    try:
        write_planning(df, results_dir, figures_dir, costs_path)
    except Exception:  # noqa: BLE001
        log.exception("planning tables failed")
    if df.empty:
        log.warning("No data — figures skipped")
        return df
    for fn in FIGURES:
        try:
            fn(df, figures_dir)
        except Exception:  # noqa: BLE001 — one broken figure must not stop the report
            log.exception(f"{fn.__name__} failed")
    return df


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", default="results", type=Path)
    ap.add_argument("--figures-dir", default="figures", type=Path)
    ap.add_argument("--all-runs", action="store_true",
                    help="keep every run_id instead of only the latest per platform/model/mode")
    ap.add_argument("--include-legacy", action="store_true",
                    help="keep legacy (pre-platform) rows even when newer runs exist")
    ap.add_argument("--costs", type=Path, default=None,
                    help="cost model YAML (default config/costs.yaml)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    generate_report(args.results_dir, args.figures_dir, args.all_runs, args.include_legacy,
                    costs_path=args.costs)


if __name__ == "__main__":
    main()
