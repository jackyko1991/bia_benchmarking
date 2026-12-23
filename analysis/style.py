"""Colours, markers and labels — defined once, used by every figure.

Palette: Okabe–Ito (colour-blind safe). Tier and vendor views are separate figures, so the
two mappings may reuse hues without ambiguity.
"""

from __future__ import annotations

from typing import Dict, Iterable

OKABE_ITO = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9",
             "#D55E00", "#F0E442", "#000000"]
EXTRA = ["#7F7F7F", "#8C564B", "#17BECF", "#BCBD22"]

PANEL_IN = 4.0      # every subplot is 4 x 4 inches

TIER_ORDER = ["workstation", "desktop_unified", "datacenter", "cloud", "unknown"]
TIER_COLORS = {
    "workstation": "#E69F00",
    "desktop_unified": "#56B4E9",
    "datacenter": "#0072B2",
    "cloud": "#CC79A7",
    "unknown": "#999999",
}
TIER_LABELS = {
    "workstation": "Workstation",
    "desktop_unified": "Desktop (unified)",
    "datacenter": "Datacenter",
    "cloud": "Cloud (rented)",
    "unknown": "Unknown tier",
}

VENDOR_COLORS = {
    "nvidia": "#009E73",
    "amd": "#D55E00",
    "apple": "#7F7F7F",
    "google": "#0072B2",
    "unknown": "#CCCCCC",
}

VENDOR_MARKERS = {"nvidia": "o", "amd": "s", "apple": "^", "google": "D", "unknown": "P"}

ARCH_CLASS_ORDER = ["x86 + discrete", "aarch64 + coherent", "unified SoC", "other"]

STATUS_ORDER = ["ok", "oom", "unsupported_op", "timeout", "error"]
STATUS_COLORS = {
    "ok": "#009E73",
    "oom": "#D55E00",
    "unsupported_op": "#CC79A7",
    "timeout": "#E69F00",
    "error": "#000000",
}
STATUS_MISSING_COLOR = "#EEEEEE"
# Markers for non-ok points drawn on line plots
STATUS_MARKERS = {"oom": "X", "unsupported_op": "D", "timeout": "s", "error": "^"}

MODE_STYLES = {
    "infer": {"linestyle": "-", "marker": "o"},
    "train": {"linestyle": "--", "marker": "s"},
}
MODEL_LABELS = {
    "cellpose": "Cellpose",
    "stardist": "StarDist",
    "noise2void": "Noise2Void",
    "plantseg": "PlantSeg (3D)",
    "microsam2": "μSAM2",
    "microsam2_3d": "μSAM2 (3D)",
    "instanseg": "InstanSeg",
}
MODEL_ORDER = ["cellpose", "microsam2", "instanseg", "stardist", "noise2void", "plantseg", "microsam2_3d"]

ENERGY_HATCH = {"energy_counter": "", "avg_power_smoothed": "//"}


# What limits a model when it is not the GPU: printed under its panel title.
# InstanSeg, GH200, 2026-12-23 (bs16, per image): network 4.9 ms, normalisation 0.5 ms,
# per-image post-processing inside the TorchScript model 23.7 ms (81 %); GPU busy ~26 %.
MODEL_NOTES = {
    "instanseg": "bottleneck: per-image post-processing, not the GPU",
}


def model_label(model: str) -> str:
    return MODEL_LABELS.get(model, model)


def panel_title(model: str, mode: str) -> str:
    note = MODEL_NOTES.get(model)
    return f"{model_label(model)} — {mode}" + (f"\n({note})" if note else "")


def model_sort_key(model: str):
    return (MODEL_ORDER.index(model) if model in MODEL_ORDER else len(MODEL_ORDER), model)


def platform_colors(platforms: Iterable[str]) -> Dict[str, str]:
    """Stable platform → colour mapping (sorted names, Okabe–Ito then extras)."""
    cycle = OKABE_ITO + EXTRA
    return {p: cycle[i % len(cycle)] for i, p in enumerate(sorted(set(platforms)))}
